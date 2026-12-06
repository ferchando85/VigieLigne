"""Télécharge les poids entraînés publiés avec le dépôt, puis vérifie leur empreinte.

  python scripts/telecharger_poids.py

Les fichiers vont dans poids/<découpage>/, là où `python reproduire.py` les aurait écrits : on peut alors reprendre
à l'étape « inferer » sans entraîner, ou lancer l'inspection en direct. La liste des fichiers, leur taille et leur
empreinte SHA-256 sont dans configs/poids_publies.json. Un fichier téléchargé dont l'empreinte diffère est retiré.
Un fichier déjà présent n'est pas téléchargé de nouveau; s'il n'a pas l'empreinte publiée (des poids entraînés sur
place, par exemple), le script s'arrête sans y toucher, sauf avec --remplacer.

Ce sont les poids des mesures du dépôt, passés par scripts/preparer_poids.py : mêmes tenseurs, sans chemin personnel.
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import POIDS, RACINE  # noqa: E402

PUBLIES = RACINE / "configs" / "poids_publies.json"


def empreinte(chemin):
    """Empreinte SHA-256 d'un fichier, lu par morceaux."""
    condense = hashlib.sha256()
    with open(chemin, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            condense.update(morceau)
    return condense.hexdigest()


def conforme(chemin, attendu):
    """Vrai si le fichier a la taille et l'empreinte publiées."""
    return chemin.stat().st_size == attendu["octets"] and empreinte(chemin) == attendu["sha256"]


def telecharger(adresse, cible):
    with urllib.request.urlopen(adresse, timeout=60) as reponse, open(cible, "wb") as f:
        shutil.copyfileobj(reponse, f)


def recuperer(nom, attendu, dossier, adresse, remplacer=False, telecharger=telecharger):
    """Met le fichier publié `nom` dans `dossier`. Rend « présent » ou « téléchargé »; lève ValueError si un fichier
    déjà là n'est pas celui qui est publié (sans --remplacer), ou si le téléchargement n'a pas la bonne empreinte."""
    cible = Path(dossier) / nom
    if cible.exists():
        if conforme(cible, attendu):
            return "présent"
        if not remplacer:
            raise ValueError(f"{cible} existe et n'a pas l'empreinte publiée : il n'est pas remplacé (--remplacer)")
    cible.parent.mkdir(parents=True, exist_ok=True)
    partiel = cible.with_name(cible.name + ".partiel")
    telecharger(f"{adresse}/{nom}", partiel)
    if not conforme(partiel, attendu):
        partiel.unlink()
        raise ValueError(f"{nom} : le fichier téléchargé n'a pas l'empreinte publiée, il a été retiré")
    partiel.replace(cible)
    return "téléchargé"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--remplacer", action="store_true", help="écrase un fichier déjà présent qui n'est pas celui publié")
    a = ap.parse_args()
    publies = json.loads(PUBLIES.read_text())
    dossier = POIDS / publies["decoupage"]
    for nom, attendu in publies["fichiers"].items():
        try:
            etat = recuperer(nom, attendu, dossier, publies["adresse"], a.remplacer)
        except (OSError, ValueError) as erreur:
            sys.exit(f"{nom} : {erreur}" if isinstance(erreur, OSError) else str(erreur))
        print(f"{nom} : {etat}, {attendu['octets']} octets, empreinte vérifiée ({attendu['role']})")
    print(f"{len(publies['fichiers'])} fichiers de poids dans {dossier} ({publies['version']})")


if __name__ == "__main__":
    main()
