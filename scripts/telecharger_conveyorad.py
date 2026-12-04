"""Télécharge ConveyorAD (CC BY 4.0) depuis Hugging Face, à la révision utilisée pour toutes les mesures.

  python scripts/telecharger_conveyorad.py

Les aperçus `mask/*.jpg` (images annotées pour l'œil, pas une vérité terrain) sont laissés de côté :
ils doublent la taille du téléchargement et ne servent à aucun calcul.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DONNEES_BRUTES  # noqa: E402
from inspection.conveyorad import REVISION  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--destination", default=str(DONNEES_BRUTES))
    ap.add_argument("--revision", default=REVISION)
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    snapshot_download("ALeclerc/ConveyorAD", repo_type="dataset", revision=a.revision, local_dir=a.destination,
                      ignore_patterns=["*/mask/*"], max_workers=16)
    images = sum(1 for p in Path(a.destination).glob("connector/**/camera_*/*.jpg") if p.stem.isdigit())
    vues = sum(1 for _ in Path(a.destination).glob("connector/**/annotations.json"))
    print(f"{images} images et {vues} vues dans {a.destination} (attendu : 4629 images, 138 vues)")
    if (images, vues) != (4629, 138):
        sys.exit("téléchargement incomplet : relancer la commande (elle reprend où elle s'est arrêtée)")


if __name__ == "__main__":
    main()
