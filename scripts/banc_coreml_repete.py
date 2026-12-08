"""Core ML, la même mesure répétée : la latence de la chaîne sur la machine dans son état ordinaire, puis sur la
machine dédiée à la mesure (étape 10 du journal).

  python scripts/banc_coreml_repete.py exporter      # une fois : les modèles Core ML de l'étape, dans un dossier à eux
  python scripts/banc_coreml_repete.py ordinaire     # les répétitions du premier bloc, la machine telle qu'elle est
  python scripts/banc_coreml_repete.py dedie         # celles du second bloc, la machine dédiée; puis la synthèse
  python scripts/banc_coreml_repete.py relire        # refait la synthèse à partir des deux blocs publiés, sans mesurer
  python scripts/banc_coreml_repete.py ordinaire --limite 6    # essai : une répétition courte, à ne pas publier

Le protocole est écrit dans configs/latence_coreml_repetee.toml, avant toute mesure : le nombre de répétitions,
l'ordre des blocs, ce qui est relevé de la machine et la grille de lecture. Les poids, les variantes, les formes, la
référence, le budget et l'environnement sont ceux de l'étape 5 (configs/latence_coreml.toml). Ce script ne propose
aucun autre réglage.

Il ne ferme aucune application et n'en nomme aucune : préparer la machine pour le bloc « dédié » revient à la
personne qui lance la mesure. Avant chaque répétition, il relève pendant quelques secondes la part du processeur
occupée, la mémoire disponible, la charge et le nombre de processus.

Un bloc complet n'est jamais refait. Un bloc interrompu est mis de côté sous un autre nom et repart de zéro. Les
fichiers de l'étape 5 ne sont pas touchés : tout s'écrit dans resultats/<découpage>/coreml_repetitions/, et les
détections brutes de chaque répétition dans le dossier de travail, hors du dépôt. « relire » se lance partout,
sans Core ML ni jeu de données : il vérifie que chaque chiffre de latence se recalcule à partir du détail publié.
"""
import argparse
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import repetitions  # noqa: E402
from scripts import banc_coreml  # noqa: E402

SOUS_COMMANDES = ("exporter", repetitions.ORDINAIRE, repetitions.DEDIE, "relire")
LECTURES = {repetitions.PLUS_RAPIDE: "plus rapide", repetitions.PLUS_LENTE: "plus lente",
            repetitions.PAS_DE_DIFFERENCE_MESURABLE: "pas de différence mesurable", repetitions.PARTAGE: "partagé",
            repetitions.INCOMPLETE: "incomplète"}
SEPARATIONS = {repetitions.PLUS_BAS: "plus bas", repetitions.PLUS_HAUT: "plus haut",
               repetitions.PAS_DE_DIFFERENCE: "pas de différence mesurable", None: "non mesuré"}


def ce_qui_manque(etape5, systeme=None, versions=None):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici : celles du banc de l'étape 5, et le paquet qui
    relève l'état de la machine (il arrive avec Ultralytics). Liste vide si tout y est."""
    manques = banc_coreml.ce_qui_manque(etape5, systeme, versions)
    if not (versions or {"psutil": banc_coreml.version("psutil")}).get("psutil"):
        manques.append("le paquet psutil n'est pas installé")
    return manques


def dire_la_synthese(protocole, synthese):
    """Ce que la commande affiche de la synthèse : les valeurs des deux blocs pour la variante lue, et la lecture."""
    lecture = synthese["lecture"]
    lue = synthese["variantes"][lecture["variante"]]
    lignes = []
    for chiffre, nom in (("mediane", "médiane"), ("p95", "95e centile")):
        o, d = lue[chiffre][repetitions.ORDINAIRE], lue[chiffre][repetitions.DEDIE]
        lignes.append(f"{lecture['variante']}, {nom} de la chaîne en ms : ordinaire {o}, dédié {d} -> "
                      f"{SEPARATIONS[lecture[chiffre]]}")
    lignes.append(f"Lecture, selon la grille fixée avant la mesure : {LECTURES[lecture['etape']]}")
    return "\n".join(lignes)


def main(arguments=None):
    protocole, etape5 = repetitions.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES, help="exporter les modèles, mesurer un bloc, ou relire les deux")
    ap.add_argument("--limite", type=int, help="essai d'un bloc : une répétition sur ce nombre de vues par partition, "
                                                "écrite hors des mesures publiées")
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            synthese, verifies = repetitions.relire(protocole, etape5)
            print(f"{verifies} chiffres de latence des deux rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(protocole, synthese))
            return
        if a.limite and a.quoi == "exporter":
            sys.exit("--limite n'essaie qu'un bloc de répétitions : l'export se fait une fois, en entier.")
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("Core ML ne peut pas être mesuré ici : " + "; ".join(manques) + ". Installer l'environnement à "
                     f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
        import torch
        if etape5["reference"]["appareil"] == "mps" and not torch.backends.mps.is_available():
            sys.exit("Le GPU Apple (MPS) n'est pas disponible pour PyTorch : la référence du protocole ne peut pas "
                     "être mesurée. Rien n'a été écrit.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        if a.quoi == "exporter":
            repetitions.exporter_les_modeles(protocole, etape5)
            return
        rapport = repetitions.mesurer_un_bloc(protocole, etape5, a.quoi, limite=a.limite)
        if not a.limite and a.quoi == protocole["etats"]["ordre"][-1] and rapport["complet"]:
            synthese, _ = repetitions.relire(protocole, etape5)
            print(dire_la_synthese(protocole, synthese))
    except repetitions.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
