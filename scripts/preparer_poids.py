"""Copie les poids entraînés sans chemin personnel, pour les partager (jeu de données Kaggle, publication).

  python scripts/preparer_poids.py --sortie poids_a_partager

Ultralytics note dans chaque fichier .pt les réglages de l'entraînement, dont le chemin absolu des données, du
dossier d'exécution et, s'ils n'étaient pas dans le dossier de lancement, des poids de départ : le nom de
l'utilisateur et l'organisation de son disque s'y lisent en clair. Ce script écrit une copie où chaque chemin est
réduit à son dernier élément, puis relit le fichier pour vérifier qu'il n'en reste aucun. Les tenseurs ne sont pas
touchés : la copie donne exactement les mêmes prédictions.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, POIDS  # noqa: E402

CHEMIN_ABSOLU = re.compile(r"^(?:/|~|[A-Za-z]:\\)")
CHEMIN_PERSONNEL = re.compile(rb"(?:/Users/|/home/|[A-Za-z]:\\Users\\)[A-Za-z0-9._-]+")


def sans_chemin(valeur):
    """« /dossier/de/quelqu'un/etape1.yaml » -> « etape1.yaml »; toute autre valeur est rendue telle quelle."""
    if isinstance(valeur, str) and CHEMIN_ABSOLU.match(valeur):
        return re.split(r"[/\\]", valeur.rstrip("/\\"))[-1]
    return valeur


def nettoyer(point):
    """Retire les chemins absolus des réglages notés dans un point de contrôle Ultralytics (modifié sur place)."""
    if isinstance(point.get("train_args"), dict):
        point["train_args"] = {cle: sans_chemin(v) for cle, v in point["train_args"].items()}
    for nom in ("model", "ema"):
        reglages = getattr(point.get(nom), "args", None)
        if isinstance(reglages, dict):
            point[nom].args = {cle: sans_chemin(v) for cle, v in reglages.items()}
        # le modèle note aussi d'où venaient ses poids de départ : un chemin complet s'ils étaient dans un autre dossier
        if isinstance(getattr(point.get(nom), "pt_path", None), str):
            point[nom].pt_path = sans_chemin(point[nom].pt_path)
    if isinstance(point.get("git"), dict):
        point["git"] = {cle: None for cle in point["git"]}
    return point


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--sortie", required=True, help="dossier où écrire poids/<découpage>/*.pt")
    a = ap.parse_args()
    import torch

    source, sortie = POIDS / a.decoupage, Path(a.sortie) / "poids" / a.decoupage
    fichiers = sorted(source.glob("*.pt"))
    if not fichiers:
        sys.exit(f"aucun poids dans {source} : lancer d'abord python reproduire.py --jusqua entrainer")
    sortie.mkdir(parents=True, exist_ok=True)
    for fichier in fichiers:
        point = nettoyer(torch.load(fichier, map_location="cpu", weights_only=False))
        torch.save(point, sortie / fichier.name)
        reste = CHEMIN_PERSONNEL.search((sortie / fichier.name).read_bytes())
        if reste:
            (sortie / fichier.name).unlink()
            sys.exit(f"{fichier.name} : un chemin personnel reste dans la copie, elle a été retirée")
        print(f"{fichier.name} -> {sortie / fichier.name} ({(sortie / fichier.name).stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
