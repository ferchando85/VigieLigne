"""TensorRT sur GPU NVIDIA : exporte les deux étapes en FP32, FP16 et INT8, puis mesure pour chaque précision la
latence de la chaîne ET sa justesse (mAP de chaque étape, verdicts par pièce sur le test).

  python scripts/banc_tensorrt.py                      # Kaggle T4, Colab, serveur d'usine
  python scripts/banc_tensorrt.py --precisions fp16    # une seule précision
  python scripts/banc_tensorrt.py --limite 6           # essai rapide sur 6 vues par partition, à ne pas publier

Un moteur TensorRT est lié au GPU et à la version de TensorRT qui l'ont construit : à lancer sur la machine cible.
Le banc lui-même est dans inspection/quantification.py; scripts/banc_onnxruntime.py le fait tourner sur un
processeur, sans GPU NVIDIA. INT8 sans fuite de données : la calibration ne lit QUE des images d'entraînement.

Écrit resultats/<découpage>/tensorrt.json et les détections brutes de chaque variante
(resultats/<découpage>/brut/*_tensorrt_*.json.gz). Sans GPU NVIDIA, le script s'arrête en le disant.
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

    import torch
    if not torch.cuda.is_available():
        sys.exit("Aucun GPU NVIDIA (CUDA) sur cette machine : TensorRT ne peut pas être mesuré ici. Lancer ce script "
                 "sur un GPU NVIDIA, par exemple avec notebooks/vigieligne_kaggle_t4.ipynb, ou mesurer la "
                 "quantification sur le processeur avec scripts/banc_onnxruntime.py. Rien n'a été écrit.")
    lancer("tensorrt", a.decoupage, a.precisions, 0, a.taille_etape1, a.taille_etape2, a.fraction, a.limite)


if __name__ == "__main__":
    main()
