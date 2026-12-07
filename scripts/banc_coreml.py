"""Core ML sur un Mac à puce Apple : exporte les deux étapes en FP32, FP16 et « INT8 », puis mesure pour chaque
précision la latence de la chaîne ET sa justesse (mAP de chaque étape, verdicts par pièce sur le test).

  python scripts/banc_coreml.py                        # la mesure du protocole (configs/latence_coreml.toml)
  python scripts/banc_coreml.py --limite 6             # essai rapide sur 6 vues par partition, à ne pas publier

C'est le même banc que scripts/banc_onnxruntime.py et scripts/banc_tensorrt.py (inspection/quantification.py). Le
protocole de cette mesure est écrit dans configs/latence_coreml.toml, avant toute mesure : ce script en lit les
variantes, les tailles et la référence, et ne propose aucun autre réglage. Trois différences avec les deux autres
moteurs, toutes dites dans le protocole :
  - des formes d'entrée fixes : l'étape 1 est exportée à la forme que la référence donne au modèle pour les images
    des caméras, l'étape 2 à celle du recadrage carré;
  - « INT8 » sans calibration : poids sur 8 bits par palettisation, calculs en FP16, aucune image lue;
  - la référence PyTorch tourne sur le GPU Apple (MPS); Core ML choisit lui-même ses unités de calcul, et
    Ultralytics lui demande le processeur et le moteur neuronal.

Un environnement à part (requirements-coreml.txt) : l'export Core ML demande une version de numpy plus ancienne que
celle des mesures publiées. Ce script ne modifie aucun environnement : s'il manque quelque chose, il s'arrête en
le disant.

Écrit resultats/<découpage>/coreml.json et les détections brutes de chaque variante
(resultats/<découpage>/brut/*_coreml_*.json.gz). À lancer sur une machine au repos : la latence est mesurée
pendant le passage des images de test.
"""
import argparse
import os
import platform
import sys
import tomllib
from importlib import metadata
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
PROTOCOLE = RACINE / "configs" / "latence_coreml.toml"


def version(paquet):
    try:
        return metadata.version(paquet)
    except metadata.PackageNotFoundError:
        return None


def nombres(texte):
    """« 2.3.5 » -> (2, 3, 5), pour comparer deux versions sans dépendre d'un autre paquet."""
    return tuple(int(n) for n in texte.split("+")[0].split(".")[:3] if n.isdigit())


def ce_qui_manque(protocole, systeme=None, versions=None):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici; liste vide si tout y est."""
    systeme = systeme or (platform.system(), platform.machine())
    versions = versions or {paquet: version(paquet) for paquet in ("coremltools", "numpy", "scikit-learn")}
    limite = protocole["environnement"]["numpy_au_plus"]
    manques = []
    if systeme != ("Darwin", "arm64"):
        manques.append("Core ML ne s'exécute que sous macOS, et le moteur neuronal demande une puce Apple")
    for paquet in ("coremltools", "scikit-learn"):
        if not versions.get(paquet):
            manques.append(f"le paquet {paquet} n'est pas installé")
    if versions.get("numpy") and nombres(versions["numpy"]) > nombres(limite):
        manques.append(f"numpy {versions['numpy']} est installé, et l'export Core ML d'Ultralytics refuse numpy "
                       f"au-delà de {limite}")
    return manques


def main():
    protocole = tomllib.loads(PROTOCOLE.read_text())
    moteur, mesure = protocole["moteur"], protocole["mesure"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limite", type=int, help="nombre maximal de vues par partition (essai rapide, à ne pas publier)")
    a = ap.parse_args()

    manques = ce_qui_manque(protocole)
    if manques:
        sys.exit("Core ML ne peut pas être mesuré ici : " + "; ".join(manques) + ". Installer l'environnement à part "
                 f"décrit dans {protocole['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
    import torch
    appareil = protocole["reference"]["appareil"]
    if appareil == "mps" and not torch.backends.mps.is_available():
        sys.exit("Le GPU Apple (MPS) n'est pas disponible pour PyTorch : la référence du protocole ne peut pas être "
                 "mesurée. Rien n'a été écrit.")

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
    from inspection.quantification import lancer
    lancer(moteur["nom"], mesure["decoupage"], moteur["variantes"], "cpu", moteur["taille_etape1"],
           moteur["taille_etape2"], limite=a.limite, appareil_reference=appareil)


if __name__ == "__main__":
    main()
