"""Le détecteur de défauts réentraîné à 320 px : la chaîne dont les deux étapes passent à 320 px, jugée à nouveau
face à la chaîne à 640 px, avec une étape 2 entraînée à cette taille (étape 14 du journal).

  python scripts/banc_pixels_reentraine.py entrainer            # l'étape 2 de chaque découpage, à 320 px
  python scripts/banc_pixels_reentraine.py exporter             # une fois : les modèles de chaque découpage
  python scripts/banc_pixels_reentraine.py mesurer              # dans chaque découpage, les trois chaînes, puis le rapport
  python scripts/banc_pixels_reentraine.py relire               # refait les verdicts à partir des détections publiées
  python scripts/banc_pixels_reentraine.py mesurer --limite 12  # essai sur 12 vues par partition, à ne pas publier

Le protocole est écrit dans configs/moins_de_pixels_reentraine.toml, avant tout entraînement et toute mesure : ce qui
est réentraîné et avec quelle recette, les trois chaînes, celle que la grille lit, les découpages, ce qui est compté
et la grille de lecture. Le moteur et sa variante, la fonction d'export, les formes et le recadrage sont ceux de
l'étape 12 (configs/moins_de_pixels.toml) et de l'étape 5 (configs/latence_coreml.toml); ce qui est compté et la
grille sont ceux de l'étape 13 (configs/moins_de_pixels_plis.toml). Ce script ne propose aucun autre réglage.

« entrainer » lance, pour chaque découpage, la commande d'entraînement du dépôt (scripts/entrainer.py) avec la
recette que ce découpage a publiée à 640 px, et 320 px : seule la taille change. Il tourne dans l'environnement des
entraînements (requirements.txt) et s'arrête, avant le premier entraînement, si les versions ne sont pas celles de
la recette. Un entraînement déjà fait n'est pas refait. L'étape 1 n'est pas réentraînée.

« exporter » et « mesurer » tournent dans l'environnement à part de Core ML, sur un Mac à puce Apple. Dans chaque
découpage, chaque chaîne passe une fois sur la validation puis sur le test, dans un processus à elle, avec la
commande d'inférence du banc (scripts/inferer_passages.py) : elle choisit son seuil sur la validation, et ses
verdicts se comparent, passage par passage, à ceux de la chaîne à 640 px du même découpage. La mesure n'est faite
qu'une fois : si le rapport existe, rien n'est refait.

Les trois premières sous-commandes demandent le jeu de données et les poids des découpages, dont ceux des plis ne
sont pas publiés. Tout s'écrit dans resultats/moins_de_pixels_reentraine/, détections brutes comprises, et chaque
entraînement à côté de celui de son découpage. « relire » se lance partout, sans Core ML ni jeu de données : il
refait chaque verdict à partir des détections brutes publiées et vérifie que le rapport s'y retrouve.

La chaîne n'est pas présentée comme temps réel : aucune caméra n'est branchée, et les images viennent du disque.
"""
import argparse
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import pixels_reentraine, repetitions  # noqa: E402

SOUS_COMMANDES = ("entrainer", "exporter", "mesurer", "relire")
LECTURES = {pixels_reentraine.INCOMPLETE: "incomplète", pixels_reentraine.NON_CONFIRMEE: "non confirmée",
            pixels_reentraine.CONFIRMEE: "confirmée"}


def dire_le_rapport(rapport):
    """Ce que la commande affiche du rapport : pour chaque chaîne comparée, les comptes des découpages réunis; puis
    la lecture de l'étape."""
    chaines = rapport["chaines"]
    lignes = [f"Face à la chaîne {chaines['reference']}, les découpages réunis :"]
    for chaine, b in rapport["bilan"].items():
        qui = "la chaîne lue, étape 2 réentraînée" if chaine == chaines["lue"] else "montrée à côté, sans réentraînement"
        lignes.append(
            f"  {chaine} ({qui}, {b['decoupages']} découpages) : pièces défectueuses interceptées "
            f"{b['defectueuses_interceptees']} sur {b['defectueuses_jugees']} (référence : "
            f"{b['defectueuses_interceptees_reference']}), perdues {b['defectueuses_perdues']}, gagnées "
            f"{b['defectueuses_gagnees']}; pièces conformes acceptées {b['conformes_acceptees']} sur {b['conformes']} "
            f"(référence : {b['conformes_acceptees_reference']}), perdues {b['conformes_perdues']}, rétablies "
            f"{b['conformes_retablies']}")
    lecture = rapport["lecture"]
    lignes.append(f"Lecture de l'étape, selon la grille fixée avant la mesure (chaîne {lecture['chaine']}, face à "
                  f"{lecture['reference']}) : {LECTURES[lecture['etape']]}")
    return "\n".join(lignes)


def dire_les_entrainements(faits, protocole):
    """Ce que la commande affiche après « entrainer » : un découpage par ligne."""
    taille = protocole["entrainement"]["taille"]
    lignes = [f"L'étape 2 à {taille} px, découpage par découpage :"]
    for fait in faits:
        quoi = ("déjà entraînée, rien n'a été refait" if fait["etat"] == pixels_reentraine.DEJA_FAIT
                else f"entraînée en {fait['duree_min']} min")
        lignes.append(f"  {fait['decoupage']} : {quoi}")
    return "\n".join(lignes)


def ce_qui_manque(etape5):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici : celles des étapes 5 et 10 (Core ML, numpy,
    psutil). Liste vide si tout y est."""
    from scripts import banc_coreml_repete
    return banc_coreml_repete.ce_qui_manque(etape5)


def main(arguments=None):
    protocole, etape12, etape5 = pixels_reentraine.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES,
                    help="entraîner l'étape 2 de chaque découpage à 320 px, exporter les modèles, mesurer les trois "
                         "chaînes dans chaque découpage, ou relire la mesure publiée")
    ap.add_argument("--limite", type=int, help="essai : ce nombre de vues par partition, écrit hors des mesures publiées")
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            rapport, verdicts = pixels_reentraine.relire(protocole, etape12)
            print(f"{verdicts} verdicts se refont à partir des détections brutes publiées, et le rapport s'y retrouve")
            print(dire_le_rapport(rapport))
            return
        if a.limite and a.quoi != "mesurer":
            sys.exit("--limite n'essaie que la mesure : l'entraînement et l'export se font une fois, en entier.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        if a.quoi == "entrainer":
            print(dire_les_entrainements(pixels_reentraine.entrainer(protocole), protocole))
            return
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("La mesure ne peut pas se faire ici : " + "; ".join(manques) + ". Installer l'environnement à "
                     f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
        if a.quoi == "exporter":
            pixels_reentraine.exporter_les_modeles(protocole, etape12, etape5)
            return
        rapport = pixels_reentraine.mesurer(protocole, etape12, etape5, limite=a.limite)
        print(dire_le_rapport(rapport))
        if a.limite:
            print("Essai : rien n'a été écrit dans les mesures publiées, et cette lecture ne compte pas.")
    except repetitions.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
