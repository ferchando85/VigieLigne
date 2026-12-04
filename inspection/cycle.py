"""Cycle MLOps : réglages et enchaînement vigilance -> décision -> promotion ou retour arrière.

Les réglages viennent de configs/cycle_mlops.toml, écrit avant de lancer le scénario.
"""
import tomllib

from .chemins import RACINE

REGLAGES = RACINE / "configs" / "cycle_mlops.toml"
DOSSIER_CYCLE = "cycle"                 # sous resultats/<découpage>/ : les mesures du cycle


def charger_reglages(fichier=REGLAGES):
    with open(fichier, "rb") as f:
        return tomllib.load(f)
