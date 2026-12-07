"""Emplacements des données, des poids et des résultats.

Par défaut, tout est dans le dépôt (dossiers ignorés par git). La variable d'environnement VIGIELIGNE_TRAVAIL
déplace ce qui est lourd (jeu de données, images converties, entraînements, poids) vers un autre disque;
les résultats (petits fichiers JSON) et les médias du README restent dans le dépôt. VIGIELIGNE_RESULTATS permet
d'écrire les résultats ailleurs, pour un essai qu'on ne veut pas mélanger aux mesures publiées.
"""
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
TRAVAIL = Path(os.environ.get("VIGIELIGNE_TRAVAIL", RACINE))
DONNEES_BRUTES = TRAVAIL / "conveyorad_data"       # copie de ConveyorAD (≈ 5 Go sans les aperçus)
DONNEES_YOLO = TRAVAIL / "donnees" / "conveyorad"   # jeux YOLO produits par scripts/conveyorad_vers_yolo.py
EXECUTIONS = TRAVAIL / "executions"                 # journaux et courbes des entraînements
POIDS = TRAVAIL / "poids"                           # poids entraînés (.pt) et moteurs TensorRT (.engine)
RESULTATS = Path(os.environ.get("VIGIELIGNE_RESULTATS", RACINE / "resultats"))   # mesures (JSON) : la source
#                                                     de chaque chiffre du README
MEDIAS = RACINE / "docs" / "medias"                 # vidéos, affiches et graphiques du README
DECOUPAGES = RACINE / "configs" / "decoupages_conveyorad"
# Découpages dérivés des officiels pour le second scénario du cycle MLOps (configs/cycle_reentrainement.toml) :
# les mêmes passages, dont une partie est retenue pour « arriver » plus tard. Jamais un passage de test.
DECOUPAGES_ETAPES = RACINE / "configs" / "decoupages_etapes"
DECOUPAGE_PAR_DEFAUT = "supervised_all"
# Détecteur de défauts de la chaîne principale : la variante typée, parce que l'opérateur a besoin de savoir QUEL
# défaut regarder. Choix fait avant de regarder le test; la variante à une classe (« etape2 ») sert d'ablation.
JEU_ETAPE2 = "etape2_type"
SUFFIXE_UNE_CLASSE = "_une_classe"


def fichier_decoupage(nom):
    """Nom d'un découpage officiel (« supervised_all », « supervised_all_fold0 »...), nom d'un découpage dérivé
    (« etapes_depart ») ou chemin d'un fichier JSON. Un nom officiel passe toujours avant un nom dérivé."""
    chemin = Path(nom)
    if chemin.suffix == ".json":
        return chemin
    officiel, derive = DECOUPAGES / f"{nom}.json", DECOUPAGES_ETAPES / f"{nom}.json"
    return derive if derive.exists() and not officiel.exists() else officiel


def appareil_auto(demande="auto"):
    """« auto » -> GPU NVIDIA (CUDA) s'il y en a un, sinon GPU Apple (MPS), sinon processeur."""
    if demande != "auto":
        return demande
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def nom_appareil(appareil, unites=None):
    """Nom lisible du matériel, écrit dans chaque fichier de mesures (une latence ne se compare que sur le même).
    `unites` : ce qui calcule, quand le moteur le choisit lui-même au lieu de suivre `appareil` (Core ML)."""
    import platform

    import torch
    if appareil not in ("cpu", "mps") and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    processeur = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        import subprocess
        try:
            processeur = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                        text=True, check=True).stdout.strip() or processeur
        except (OSError, subprocess.CalledProcessError):
            pass
    return f"{processeur} ({unites or ('GPU Apple, MPS' if appareil == 'mps' else 'processeur')})"


def versions():
    """Versions des bibliothèques qui influencent une mesure."""
    import numpy
    import torch
    import ultralytics
    return {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "numpy": numpy.__version__}
