"""Réglage du détecteur d'arrêt de ligne : de combien change une image quand le convoyeur est en marche ?

  python scripts/mesurer_mouvement.py

Pour chaque vue des passages d'entraînement et de validation (jamais le test), on compare chaque image à celle
qui la suit, puis à celle qui vient 2, 3... 6 images plus tard (ce que voit la chaîne en ligne quand le tampon
plein lui fait sauter des images). La mesure est celle du détecteur (inspection/en_ligne.py, DetecteurArret) :
le changement moyen du bloc le plus changé de la vignette. Le seuil du détecteur doit rester loin sous le plus
petit changement observé en marche. Écrit resultats/<découpage>/mouvement.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, DONNEES_BRUTES, RESULTATS, fichier_decoupage  # noqa: E402
from inspection.conveyorad import charger_decoupage, iterer_vues  # noqa: E402
from inspection.en_ligne import DetecteurArret  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--ecart-max", type=int, default=6)
    a = ap.parse_args()
    partitions, _ = charger_decoupage(fichier_decoupage(a.decoupage))
    detecteur = DetecteurArret()
    changements = {ecart: [] for ecart in range(1, a.ecart_max + 1)}
    vues = 0
    for partition in ("train", "val"):
        for vue in iterer_vues(a.racine, partitions[partition]):
            vues += 1
            vignettes = [detecteur.vignette(cv2.imread(str(img.image), cv2.IMREAD_GRAYSCALE)) for img in vue.images]
            for ecart in changements:
                changements[ecart] += [detecteur.changement(x, y) for x, y in zip(vignettes, vignettes[ecart:])]
    par_ecart = {str(ecart): {"paires": len(v), "minimum": round(min(v), 1), "centile_1": round(float(np.percentile(v, 1)), 1),
                              "mediane": round(float(np.median(v)), 1)} for ecart, v in changements.items()}
    minimum = min(v["minimum"] for v in par_ecart.values())
    rapport = {"decoupage": a.decoupage, "partitions": ["train", "val"], "vues": vues,
               "mesure": "changement moyen (niveaux de gris, 0 à 255) du bloc le plus changé de la vignette",
               "vignette": list(detecteur.taille), "bloc": detecteur.bloc,
               "par_ecart_d_images": par_ecart, "plus_petit_changement_en_marche": minimum,
               "seuil_du_detecteur": detecteur.seuil_bloc, "marge": round(minimum / detecteur.seuil_bloc, 1),
               "date": time.strftime("%Y-%m-%d %H:%M")}
    sortie = RESULTATS / a.decoupage / "mouvement.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
    print(json.dumps(rapport, indent=1, ensure_ascii=False))
    print(f"-> {sortie}")


if __name__ == "__main__":
    main()
