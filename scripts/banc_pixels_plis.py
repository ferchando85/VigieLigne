"""La chaîne à 320 px dans les plis : la chaîne la plus légère de l'étape 12, jugée par les modèles des 4 plis
officiels, face à la chaîne à 640 px (étape 13 du journal).

  python scripts/banc_pixels_plis.py exporter             # une fois : les deux étapes de chaque pli, à 640 et à 320 px
  python scripts/banc_pixels_plis.py mesurer              # dans chaque pli, les trois chaînes, puis le rapport
  python scripts/banc_pixels_plis.py relire               # refait les verdicts à partir des détections publiées
  python scripts/banc_pixels_plis.py mesurer --limite 12  # essai sur 12 vues par partition, à ne pas publier

Le protocole est écrit dans configs/moins_de_pixels_plis.toml, avant toute mesure : les trois chaînes, celle que la
grille lit, les plis, ce qui est compté et la grille de lecture. Le moteur et sa variante, la fonction d'export, les
formes et le recadrage sont ceux de l'étape 12 (configs/moins_de_pixels.toml) et de l'étape 5
(configs/latence_coreml.toml). Ce script ne propose aucun autre réglage.

Dans chaque pli, chaque chaîne passe une fois sur la validation puis sur le test, dans un processus à elle, avec la
commande d'inférence du banc (scripts/inferer_passages.py) : elle choisit son seuil sur la validation du pli, et ses
verdicts se comparent, passage par passage, à ceux de la chaîne à 640 px du même pli. Aucun modèle n'est réentraîné,
et aucune durée n'est lue : les latences de ces chaînes sont celles de l'étape 12.

« exporter » et « mesurer » demandent les poids des plis, qui ne sont pas publiés, et un Mac à puce Apple. La mesure
n'est faite qu'une fois : si le rapport existe, rien n'est refait. Tout s'écrit dans resultats/moins_de_pixels_plis/,
détections brutes comprises. « relire » se lance partout, sans Core ML ni jeu de données : il refait chaque verdict à
partir des détections brutes publiées et vérifie que le rapport s'y retrouve.

La chaîne n'est pas présentée comme temps réel : aucune caméra n'est branchée, et les images viennent du disque.
"""
import argparse
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import pixels_plis, repetitions  # noqa: E402

SOUS_COMMANDES = ("exporter", "mesurer", "relire")
LECTURES = {pixels_plis.INCOMPLETE: "incomplète", pixels_plis.NON_CONFIRMEE: "non confirmée",
            pixels_plis.CONFIRMEE: "confirmée"}


def dire_le_rapport(rapport):
    """Ce que la commande affiche du rapport : pour chaque chaîne comparée, les comptes des plis réunis; puis la
    lecture de l'étape."""
    chaines = rapport["chaines"]
    lignes = [f"Face à la chaîne {chaines['reference']}, les plis réunis :"]
    for chaine, b in rapport["bilan"].items():
        qui = "la chaîne lue" if chaine == chaines["lue"] else "montrée à côté"
        lignes.append(
            f"  {chaine} ({qui}, {b['plis']} plis) : pièces défectueuses interceptées {b['defectueuses_interceptees']} sur "
            f"{b['defectueuses_jugees']} (référence : {b['defectueuses_interceptees_reference']}), perdues "
            f"{b['defectueuses_perdues']}, gagnées {b['defectueuses_gagnees']}; pièces conformes acceptées "
            f"{b['conformes_acceptees']} sur {b['conformes']} (référence : {b['conformes_acceptees_reference']}), perdues "
            f"{b['conformes_perdues']}, rétablies {b['conformes_retablies']}")
    lecture = rapport["lecture"]
    lignes.append(f"Lecture de l'étape, selon la grille fixée avant la mesure (chaîne {lecture['chaine']}, face à "
                  f"{lecture['reference']}) : {LECTURES[lecture['etape']]}")
    return "\n".join(lignes)


def ce_qui_manque(etape5):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici : celles des étapes 5 et 10 (Core ML, numpy,
    psutil). Liste vide si tout y est."""
    from scripts import banc_coreml_repete
    return banc_coreml_repete.ce_qui_manque(etape5)


def main(arguments=None):
    protocole, etape12, etape5 = pixels_plis.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES, help="exporter les modèles des plis, mesurer les trois chaînes dans "
                                                         "chaque pli, ou relire la mesure publiée")
    ap.add_argument("--limite", type=int, help="essai : ce nombre de vues par partition, écrit hors des mesures publiées")
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            rapport, verdicts = pixels_plis.relire(protocole, etape12)
            print(f"{verdicts} verdicts se refont à partir des détections brutes publiées, et le rapport s'y retrouve")
            print(dire_le_rapport(rapport))
            return
        if a.limite and a.quoi == "exporter":
            sys.exit("--limite n'essaie que la mesure : l'export se fait une fois, en entier.")
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("La mesure ne peut pas se faire ici : " + "; ".join(manques) + ". Installer l'environnement à "
                     f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        if a.quoi == "exporter":
            pixels_plis.exporter_les_modeles(protocole, etape12, etape5)
            return
        rapport = pixels_plis.mesurer(protocole, etape12, etape5, limite=a.limite)
        print(dire_le_rapport(rapport))
        if a.limite:
            print("Essai : rien n'a été écrit dans les mesures publiées, et cette lecture ne compte pas.")
    except repetitions.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
