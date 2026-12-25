"""Le traitement proposé dans les plis : le flux des trois caméras rejoué avec Core ML dans chacun des 4 plis
officiels, avec les modèles du pli et ses passages de test, pour la chaîne publiée puis pour le traitement proposé
(étape 21 du journal).

  python scripts/banc_traitement_plis.py mesurer              # les répétitions du protocole, pli après pli, puis la synthèse
  python scripts/banc_traitement_plis.py relire               # refait la synthèse à partir des répétitions publiées
  python scripts/banc_traitement_plis.py mesurer --limite 2   # essai : une répétition par pli sur 2 passages, à ne pas publier

Le protocole est écrit dans configs/traitement_dans_les_plis.toml, avant toute mesure : les deux exécutions, le
nombre de répétitions par pli, leur ordre, la grille de lecture et ce qui est publié à côté. Le traitement lu, une
copie des deux modèles par caméra dans trois processus, l'étape 1 à 320 px, le recadrage sur plusieurs fils, et le
rejeu qui décode après le calcul sont ceux de l'étape 20 (configs/recadrage_fils.toml); les plis, leurs passages de
test, leurs fichiers de modèles, le seuil et les verdicts hors ligne de chaque chaîne, ceux de l'étape 13
(configs/moins_de_pixels_plis.toml); le flux, la chaîne en ligne et l'arrivée des images, ceux de l'étape 11
(configs/latence_flux.toml). Ce script ne propose aucun autre réglage et n'exporte rien.

Le traitement proposé n'a été mesuré que sur les passages de test du découpage principal, avec une seule paire de
modèles. Ici, dans chaque pli, le même flux est rejoué de deux façons : la chaîne publiée, une seule copie des deux
modèles à 640 px, qui sert de référence; et le traitement proposé. Pour chaque image traitée, la commande relève
l'attente dans le tampon, le calcul et le total, de la livraison au résultat; la chaîne relève son calcul part par
part; et, pour chaque image livrée, le rejeu relève la durée de son décodage et le retard de sa livraison.

Chaque exécution tourne dans un processus à elle : la commande se relance elle-même avec la sous-commande
« executer », qui ne se lance pas à la main. Une répétition complète n'est jamais refaite. Une répétition
interrompue est mise de côté sous un autre nom et refaite en entier. Les répétitions d'un pli s'écrivent dans
resultats/<pli>/traitement_dans_les_plis/, la synthèse dans resultats/traitement_dans_les_plis/; le journal des
pièces et la file de révision de chaque rejeu vont dans le dossier de travail, hors du dépôt. Les poids des plis ne
sont pas publiés : la mesure ne se refait que sur la machine où ils sont restés. « relire » se lance partout, sans
Core ML ni jeu de données : il vérifie que chaque chiffre des rapports se recalcule à partir du détail publié.

La chaîne n'est pas présentée comme temps réel : aucune caméra n'est branchée, et les images viennent du disque.
"""
import argparse
import json
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import traitement_plis  # noqa: E402

SOUS_COMMANDES = ("mesurer", "relire", "executer")
LECTURES = {traitement_plis.CONFIRME_TENU: "confirmé, budget tenu",
            traitement_plis.CONFIRME_DEPASSE: "confirmé, budget dépassé",
            traitement_plis.NON_CONFIRME: "non confirmé", traitement_plis.INCOMPLETE: "incomplète"}


def _plage(valeurs):
    if not valeurs:
        return "non mesuré"
    bas, haut = f"{min(valeurs):.1f}", f"{max(valeurs):.1f}"        # à la précision des pages
    return bas if bas == haut else f"{bas} à {haut}"


def dire_la_synthese(synthese):
    """Ce que la commande affiche de la synthèse : pour chaque pli et chaque traitement, la plus petite et la plus
    grande valeur des répétitions, et la lecture du pli; puis la lecture de l'étape, sur les plis réunis."""
    lignes = [f"De la livraison au résultat, en ms (budget par image {synthese['budget_ms_par_image']}, une image par "
              f"caméra toutes les {synthese['periode_ms']}), {synthese['repetitions_prevues']} répétitions prévues par pli :"]
    for pli, lu in synthese["plis"].items():
        lignes.append(f"{pli}, {lu['passages']} passages, {lu['repetitions_mesurees']} répétition(s) :")
        for nom, c in lu["combinaisons"].items():
            verdicts = f"{sum(c['memes_verdicts'])} sur {lu['passages'] * c['mesurees']}"
            lignes.append(f"  {nom:<54} médiane {_plage(c['total']['mediane'])}, 95e centile {_plage(c['total']['p95'])}, "
                          f"calcul {_plage(c['calcul']['mediane'])}, verdicts attendus {verdicts}, "
                          f"images écartées {sum(c['images']['ecartees_tampon_plein'])}")
            if c.get("parts"):
                lignes.append(f"  {'':<54} aux instants complets : calcul {_plage(c['parts']['calcul'])}, "
                              f"recadrage {_plage(c['parts']['recadrage'])}")
        lignes.append(f"  lecture du pli : {LECTURES[lu['lecture']['lecture']]}")
    lecture = synthese["lecture"]
    lignes.append(f"Selon la grille fixée avant la mesure, {lecture['traitement']} face à {lecture['reference']}, sur "
                  f"les {len(synthese['plis_prevus'])} plis réunis : {LECTURES[lecture['etape']]}")
    return "\n".join(lignes)


def ce_qui_manque(etape5):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici : celles de l'étape 11 (Core ML, numpy, psutil).
    Liste vide si tout y est."""
    from scripts import banc_flux
    return banc_flux.ce_qui_manque(etape5)


def main(arguments=None):
    protocole, etape11, etape5, etape10 = traitement_plis.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES, help="mesurer les répétitions, ou relire celles qui sont publiées "
                                                         "(« executer » est lancée par « mesurer », pas à la main)")
    ap.add_argument("--limite", type=int, help="essai : une répétition par pli sur ce nombre de passages, écrite hors "
                                                "des mesures publiées")
    for option in ("--pli", "--traitement", "--arrivee", "--etape1", "--etape2", "--sortie"):
        ap.add_argument(option, help=argparse.SUPPRESS)
    ap.add_argument("--seuil", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            synthese, verifies = traitement_plis.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
            return
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("Le flux ne peut pas être mesuré ici : " + "; ".join(manques) + ". Installer l'environnement à "
                     f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        if a.quoi == "executer":
            if None in (a.pli, a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil, a.sortie):
                sys.exit("« executer » est lancée par « mesurer », avec ses arguments : elle ne se lance pas à la main.")
            from scripts import banc_flux
            sortie = Path(a.sortie)
            # les passages rejoués sont ceux du pli; les deux tailles viennent de la chaîne du traitement
            brut = banc_flux.rejouer_le_flux(traitement_plis.protocole_du_flux(protocole, etape11, a.pli),
                                             traitement_plis.etape5_du_pli(etape5, a.pli), a.traitement, a.arrivee,
                                             a.etape1, a.etape2, a.seuil, sortie.parent, a.limite,
                                             traitement_plis.tailles_du_rejeu(protocole, etape11, a.traitement))
            sortie.write_text(json.dumps(brut, ensure_ascii=False))
            return
        faits = traitement_plis.mesurer(protocole, etape5, etape11, limite=a.limite)
        if a.limite:
            print("Essai : rien n'a été écrit dans les mesures publiées.")
        elif any(faits.values()) or traitement_plis.rapports_publies(protocole, etape5, etape11):
            synthese, verifies = traitement_plis.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
    except traitement_plis.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
