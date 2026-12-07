"""Télécharge les poids entraînés publiés avec le dépôt, puis vérifie leur empreinte.

  python scripts/telecharger_poids.py                       # toutes les versions publiées
  python scripts/telecharger_poids.py --version poids-v2    # une seule

Les poids sont joints à des versions du dépôt sur GitHub. Une version publiée ne change plus : d'autres poids
forment une nouvelle version, et les empreintes déjà publiées restent valables.
  poids-v1 : la chaîne publiée, le challenger du cycle MLOps et les ablations;
  poids-v2 : le second scénario du cycle MLOps, soit le modèle de départ et la version réentraînée par le cycle.

Les fichiers vont dans poids/<découpage>/, là où l'entraînement les aurait écrits : on peut alors reprendre
`python reproduire.py` à l'étape « inferer » sans entraîner, lancer l'inspection en direct, ou refaire les
détections du second scénario. La liste des fichiers, leur place, leur taille et leur empreinte SHA-256 sont dans
configs/poids_publies.json. Un fichier téléchargé dont l'empreinte diffère est retiré. Un fichier déjà présent
n'est pas téléchargé de nouveau; s'il n'a pas l'empreinte publiée (des poids entraînés sur place, par exemple), le
script s'arrête sans y toucher, sauf avec --remplacer.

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


def fichiers_publies(publies, version=None):
    """Les fichiers à récupérer, dans l'ordre du fichier : (version, nom, fiche du fichier, adresse de la version).
    `version` : une seule version; sans elle, toutes."""
    if version is not None and version not in publies["versions"]:
        raise ValueError(f"version inconnue : {version} (publiées : {', '.join(publies['versions'])})")
    return [(nom_version, nom, attendu, fiche["adresse"])
            for nom_version, fiche in publies["versions"].items() if version in (None, nom_version)
            for nom, attendu in fiche["fichiers"].items()]


def recuperer(nom, attendu, cible, adresse, remplacer=False, telecharger=telecharger):
    """Met le fichier publié `nom` à la place `cible`. Rend « présent » ou « téléchargé »; lève ValueError si un
    fichier déjà là n'est pas celui qui est publié (sans --remplacer), ou si le téléchargement n'a pas la bonne
    empreinte."""
    cible = Path(cible)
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
    publies = json.loads(PUBLIES.read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=list(publies["versions"]), help="une seule version (défaut : toutes)")
    ap.add_argument("--remplacer", action="store_true", help="écrase un fichier déjà présent qui n'est pas celui publié")
    a = ap.parse_args()
    fichiers = fichiers_publies(publies, a.version)
    for version, nom, attendu, adresse in fichiers:
        try:
            etat = recuperer(nom, attendu, POIDS / attendu["vers"], adresse, a.remplacer)
        except (OSError, ValueError) as erreur:
            sys.exit(f"{nom} : {erreur}" if isinstance(erreur, OSError) else str(erreur))
        print(f"{version}, {nom} -> poids/{attendu['vers']} : {etat}, {attendu['octets']} octets, empreinte vérifiée "
              f"({attendu['role']})")
    versions = list(dict.fromkeys(version for version, *_ in fichiers))
    print(f"{len(fichiers)} fichiers de poids dans {POIDS} ({', '.join(versions)})")


if __name__ == "__main__":
    main()
