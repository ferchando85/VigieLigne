"""Une copie du moteur par caméra, avec l'étape 1 à 320 px : le flux des trois caméras rejoué avec Core ML, une copie
des deux modèles par caméra dans trois processus, la chaîne publiée à 640 px puis la chaîne dont l'étape 1 reçoit
320 px, et la latence mesurée image par image (étape 18 du journal).

  python scripts/banc_copies_a_320.py mesurer              # les répétitions du protocole, puis la synthèse
  python scripts/banc_copies_a_320.py relire               # refait la synthèse à partir des répétitions publiées
  python scripts/banc_copies_a_320.py mesurer --limite 2   # essai : une répétition sur 2 passages, à ne pas publier

Le protocole est écrit dans configs/copies_a_320.toml, avant toute mesure : les deux traitements, le nombre de
répétitions, leur ordre et la grille de lecture. La copie par caméra, son tampon et la boucle qui sert le flux sont
ceux de l'étape 17 (configs/copies_du_moteur.toml); le flux, la chaîne en ligne et l'arrivée des images sont ceux de
l'étape 11 (configs/latence_flux.toml). Le fichier de l'étape 1 à 320 px, son seuil et ses verdicts hors ligne sont
ceux que l'étape 12 a publiés; ceux de la référence, ceux de l'étape 10. Ce script ne propose aucun autre réglage et
n'exporte rien.

À l'étape 17, chaque caméra a sa copie des deux modèles, et le calcul d'une image s'allonge quand les trois copies
travaillent ensemble. Ici, le même flux est rejoué deux fois avec une copie par caméra dans trois processus : la
chaîne publiée, qui sert de référence, puis la chaîne dont l'étape 1 de chaque copie reçoit 320 px, l'étape 2
restant celle des étapes 10 à 17. Pour chaque image traitée, la commande relève l'attente dans le tampon, le calcul,
et le total, de la livraison au résultat.

Chaque traitement tourne dans un processus à lui : la commande se relance elle-même avec la sous-commande
« executer », qui ne se lance pas à la main. Une répétition complète n'est jamais refaite. Une répétition
interrompue est mise de côté sous un autre nom et refaite en entier. Tout s'écrit dans
resultats/<découpage>/copies_a_320/; le journal des pièces et la file de révision de chaque rejeu vont dans le
dossier de travail, hors du dépôt. « relire » se lance partout, sans Core ML ni jeu de données : il vérifie que
chaque chiffre des rapports se recalcule à partir du détail publié.

La chaîne n'est pas présentée comme temps réel : aucune caméra n'est branchée, et les images viennent du disque.
"""
import argparse
import json
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import copies_a_320  # noqa: E402

SOUS_COMMANDES = ("mesurer", "relire", "executer")
LECTURES = {copies_a_320.TENU: "tenu", copies_a_320.PLUS_COURT: "plus court, budget dépassé",
            copies_a_320.PAS_PLUS_COURT: "pas plus court", copies_a_320.NON_SUIVI: "non suivi",
            copies_a_320.INCOMPLETE: "incomplète"}


def _plage(valeurs):
    if not valeurs:
        return "non mesuré"
    bas, haut = f"{min(valeurs):.1f}", f"{max(valeurs):.1f}"        # à la précision des pages
    return bas if bas == haut else f"{bas} à {haut}"


def dire_la_synthese(synthese):
    """Ce que la commande affiche de la synthèse : pour chaque traitement, la plus petite et la plus grande valeur
    des répétitions; puis la lecture du traitement dont l'étape 1 passe à 320 px, et celle de l'étape."""
    lignes = [f"De la livraison au résultat, en ms (budget par image {synthese['budget_ms_par_image']}, une image par "
              f"caméra toutes les {synthese['periode_ms']}), sur {synthese['repetitions_mesurees']} répétition(s) :"]
    for nom, c in synthese["combinaisons"].items():
        lignes.append(f"  {nom:<38} médiane {_plage(c['total']['mediane'])}, 95e centile {_plage(c['total']['p95'])}, "
                      f"calcul {_plage(c['calcul']['mediane'])}, images écartées {sum(c['images']['ecartees_tampon_plein'])}")
    lecture = synthese["lecture"]
    for nom, lue in lecture["traitements"].items():
        lignes.append(f"Selon la grille fixée avant la mesure, {nom} face à {lecture['reference']} : "
                      f"{LECTURES[lue['lecture']]}")
    lignes.append(f"Lecture de l'étape : {LECTURES[lecture['etape']]}")
    return "\n".join(lignes)


def ce_qui_manque(etape5):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici : celles de l'étape 11 (Core ML, numpy, psutil).
    Liste vide si tout y est."""
    from scripts import banc_flux
    return banc_flux.ce_qui_manque(etape5)


def main(arguments=None):
    protocole, etape11, etape5, etape10 = copies_a_320.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES, help="mesurer les répétitions, ou relire celles qui sont publiées "
                                                         "(« executer » est lancée par « mesurer », pas à la main)")
    ap.add_argument("--limite", type=int, help="essai : une répétition sur ce nombre de passages, écrite hors des "
                                                "mesures publiées")
    for option in ("--traitement", "--arrivee", "--etape1", "--etape2", "--sortie"):
        ap.add_argument(option, help=argparse.SUPPRESS)
    ap.add_argument("--seuil", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            synthese, verifies = copies_a_320.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
            return
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("Le flux ne peut pas être mesuré ici : " + "; ".join(manques) + ". Installer l'environnement à "
                     f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        fusion = copies_a_320.protocole_du_flux(protocole, etape11)
        if a.quoi == "executer":
            if None in (a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil, a.sortie):
                sys.exit("« executer » est lancée par « mesurer », avec ses arguments : elle ne se lance pas à la main.")
            from scripts import banc_flux
            sortie = Path(a.sortie)
            # les deux tailles de la chaîne viennent du protocole : 320 px pour l'étape 1 du traitement lu, rien
            # pour la référence, qui garde celles de l'étape 5
            brut = banc_flux.rejouer_le_flux(fusion, etape5, a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil,
                                             sortie.parent, a.limite,
                                             copies_a_320.tailles_du_rejeu(protocole, a.traitement))
            sortie.write_text(json.dumps(brut, ensure_ascii=False))
            return
        faits = copies_a_320.mesurer(protocole, etape5, etape11, limite=a.limite)
        if a.limite:
            print("Essai : rien n'a été écrit dans les mesures publiées.")
        elif faits or copies_a_320.flux.rapports_publies(fusion, etape5):
            synthese, verifies = copies_a_320.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
    except copies_a_320.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
