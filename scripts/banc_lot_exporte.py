"""Un modèle exporté pour un lot de trois images : les deux modèles de la chaîne exportés pour recevoir les trois
images d'un instant dans une seule entrée, le flux des trois caméras rejoué avec chacun, et la latence mesurée image
par image (étape 16 du journal).

  python scripts/banc_lot_exporte.py exporter             # une fois : les modèles de l'étape, dans un dossier à eux
  python scripts/banc_lot_exporte.py mesurer              # les répétitions du protocole, puis la synthèse
  python scripts/banc_lot_exporte.py relire               # refait la synthèse à partir des répétitions publiées
  python scripts/banc_lot_exporte.py mesurer --limite 2   # essai : une répétition sur 2 passages, à ne pas publier

Le protocole est écrit dans configs/lot_exporte.toml, avant toute mesure : les deux exports, les trois traitements,
le nombre de répétitions, leur ordre et la grille de lecture. Le flux, la chaîne, l'arrivée des images et le
traitement une image à la fois sont ceux de l'étape 11 (configs/latence_flux.toml); les poids, les formes, le seuil
et les verdicts hors ligne sont ceux que les étapes 5 et 10 ont publiés. Ce script ne propose aucun autre réglage.

À l'étape 15, les trois images d'un instant étaient données en un seul appel à des modèles exportés pour une image,
et le lot coûtait près de trois calculs. Ici, « exporter » refait les deux modèles pour une entrée de trois images,
de deux façons : les trois images traversent le réseau ensemble, ou chacune le traverse seule, à son tour, dans le
modèle. « mesurer » rejoue le même flux avec chacun, par lots de trois images au plus, face au traitement une image
à la fois. Pour chaque image traitée, la commande relève l'attente dans la file, le calcul, et le total, de la
livraison au résultat.

Chaque traitement tourne dans un processus à lui : la commande se relance elle-même avec la sous-commande
« executer », qui ne se lance pas à la main. Les modèles ne sont exportés qu'une fois : leur empreinte est vérifiée
avant chaque répétition. Une répétition complète n'est jamais refaite. Une répétition interrompue est mise de côté
sous un autre nom et refaite en entier. Tout s'écrit dans resultats/<découpage>/lot_exporte/; les modèles, le journal
des pièces et la file de révision de chaque rejeu restent hors du dépôt. « relire » se lance partout, sans Core ML
ni jeu de données : il vérifie que chaque chiffre des rapports se recalcule à partir du détail publié.

La chaîne n'est pas présentée comme temps réel : aucune caméra n'est branchée, et les images viennent du disque.
"""
import argparse
import json
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import lot_exporte  # noqa: E402

SOUS_COMMANDES = ("exporter", "mesurer", "relire", "executer")
LECTURES = {lot_exporte.TENU: "tenu", lot_exporte.PLUS_COURT: "plus court, budget dépassé",
            lot_exporte.PAS_PLUS_COURT: "pas plus court", lot_exporte.NON_SUIVI: "non suivi",
            lot_exporte.INCOMPLETE: "incomplète"}


def _plage(valeurs):
    if not valeurs:
        return "non mesuré"
    bas, haut = f"{min(valeurs):.1f}", f"{max(valeurs):.1f}"        # à la précision des pages
    return bas if bas == haut else f"{bas} à {haut}"


def dire_la_synthese(synthese):
    """Ce que la commande affiche de la synthèse : pour chaque traitement, la plus petite et la plus grande valeur
    des répétitions; puis la lecture de chaque traitement lu, et celle de l'étape."""
    lignes = [f"De la livraison au résultat, en ms (budget par image {synthese['budget_ms_par_image']}, une image par "
              f"caméra toutes les {synthese['periode_ms']}), sur {synthese['repetitions_mesurees']} répétition(s) :"]
    for nom, c in synthese["combinaisons"].items():
        lignes.append(f"  {nom:<34} médiane {_plage(c['total']['mediane'])}, 95e centile {_plage(c['total']['p95'])}, "
                      f"calcul {_plage(c['calcul']['mediane'])}, images écartées {sum(c['images']['ecartees_tampon_plein'])}, "
                      f"répétitions aux mêmes verdicts {c['conditions']['memes_verdicts']} sur {c['mesurees']}")
    lecture = synthese["lecture"]
    for nom, lue in lecture["traitements"].items():
        lignes.append(f"Selon la grille fixée avant la mesure, {nom} face à {lecture['reference']} : "
                      f"{LECTURES[lue['lecture']]}")
    lignes.append(f"Lecture de l'étape : {LECTURES[lecture['etape']]}")
    return "\n".join(lignes)


def ce_qui_manque(etape5):
    """Raisons pour lesquelles l'export ou la mesure ne peuvent pas se faire ici : celles de l'étape 11 (Core ML,
    numpy, psutil). Liste vide si tout y est."""
    from scripts import banc_flux
    return banc_flux.ce_qui_manque(etape5)


def main(arguments=None):
    protocole, etape11, etape5, etape10 = lot_exporte.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES, help="exporter les modèles, mesurer les répétitions, ou relire "
                                                         "celles qui sont publiées (« executer » est lancée par "
                                                         "« mesurer », pas à la main)")
    ap.add_argument("--limite", type=int, help="essai : une répétition sur ce nombre de passages, écrite hors des "
                                                "mesures publiées")
    for option in ("--traitement", "--arrivee", "--etape1", "--etape2", "--sortie"):
        ap.add_argument(option, help=argparse.SUPPRESS)
    ap.add_argument("--seuil", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            synthese, verifies = lot_exporte.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
            return
        if a.limite and a.quoi == "exporter":
            sys.exit("--limite ne s'applique pas à l'export : les modèles sont exportés une fois, en entier.")
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("Les modèles ne peuvent être ni exportés ni mesurés ici : " + "; ".join(manques) + ". Installer "
                     f"l'environnement à part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. "
                     "Rien n'a été écrit.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        if a.quoi == "exporter":
            lot_exporte.exporter_les_modeles(protocole, etape5, etape11)
            return
        if a.quoi == "executer":
            if None in (a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil, a.sortie):
                sys.exit("« executer » est lancée par « mesurer », avec ses arguments : elle ne se lance pas à la main.")
            from scripts import banc_flux
            sortie = Path(a.sortie)
            brut = banc_flux.rejouer_le_flux(lot_exporte.protocole_du_flux(protocole, etape11), etape5, a.traitement,
                                             a.arrivee, a.etape1, a.etape2, a.seuil, sortie.parent, a.limite,
                                             lot_exporte.tailles_du_rejeu(protocole, etape11, etape5, a.traitement))
            sortie.write_text(json.dumps(brut, ensure_ascii=False))
            return
        faits = lot_exporte.mesurer(protocole, etape5, etape11, limite=a.limite)
        fusion = lot_exporte.protocole_du_flux(protocole, etape11)
        if a.limite:
            print("Essai : rien n'a été écrit dans les mesures publiées.")
        elif faits or lot_exporte.flux.rapports_publies(fusion, etape5):
            synthese, verifies = lot_exporte.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
    except lot_exporte.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
