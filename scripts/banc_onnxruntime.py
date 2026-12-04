"""ONNX Runtime sur le processeur : exporte les deux étapes en FP32, FP16 et INT8, puis mesure pour chaque
précision la latence de la chaîne ET sa justesse (mAP de chaque étape, verdicts par pièce sur le test).

  python scripts/banc_onnxruntime.py
  python scripts/banc_onnxruntime.py --precisions int8    # une seule précision

C'est le même banc que scripts/banc_tensorrt.py (inspection/quantification.py), avec un moteur qui tourne sur
n'importe quelle machine : la quantification INT8 et sa calibration se mesurent donc sans GPU NVIDIA.
INT8 sans fuite de données : la calibration ne lit QUE des images d'entraînement.

Écrit resultats/<découpage>/onnxruntime.json et les détections brutes de chaque variante
(resultats/<découpage>/brut/*_onnxruntime_*.json.gz). À lancer sur une machine au repos : la latence est mesurée
pendant le passage des images de test.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT  # noqa: E402
from inspection.quantification import QUANTIFICATION, lancer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--precisions", nargs="+", choices=sorted(QUANTIFICATION), default=["fp32", "fp16", "int8"])
    ap.add_argument("--taille-etape1", type=int, default=640)
    ap.add_argument("--taille-etape2", type=int, default=640)
    ap.add_argument("--fraction", type=float, default=0.5, help="part des images d'entraînement lues par la calibration INT8")
    ap.add_argument("--limite", type=int, help="nombre maximal de vues par partition (essai rapide, à ne pas publier)")
    a = ap.parse_args()
    lancer("onnxruntime", a.decoupage, a.precisions, "cpu", a.taille_etape1, a.taille_etape2, a.fraction, a.limite)


if __name__ == "__main__":
    main()
