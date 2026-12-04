"""Petit ConveyorAD d'imitation pour les tests : même arborescence, mêmes annotations COCO, images de 320 x 240.

Une pièce (rectangle clair) traverse l'image de gauche à droite; les pièces NOK portent un défaut (carré sombre)
annoté sur les caméras 0 et 1 seulement, comme dans le vrai jeu où un défaut ne se voit pas de partout.
"""
import json

import cv2
import numpy as np

LARGEUR, HAUTEUR, IMAGES = 320, 240, 8
PASSAGES = {
    "train": ["connector/NOK/nominal/1/exp_a", "connector/OK/nominal/-/exp_c"],
    "val": ["connector/NOK/nominal/1/exp_b", "connector/OK/nominal/-/exp_d"],
    "test": ["connector/NOK/inc_speed/2/exp_e", "connector/OK/closed_shutter/-/exp_f"],
}
ATTRIBUT_VIS_MANQUANTE = "5"      # voir CLASSES_DEFAUT dans inspection/conveyorad.py


def boite_piece(rang):
    x = 20 + 30 * rang
    return [x, 80, x + 70, 180]                # xyxy


def boite_defaut(rang):
    x0, y0, _, _ = boite_piece(rang)
    return [x0 + 30, y0 + 40, x0 + 42, y0 + 52]


def fabriquer(racine):
    """Écrit le jeu d'imitation dans `racine` et renvoie le chemin du fichier de découpage."""
    from inspection.conveyorad import dossier_passage
    for cles in PASSAGES.values():
        for cle in cles:
            defectueuse = "/NOK/" in cle
            for camera in ("camera_0", "camera_1", "camera_2"):
                dossier = dossier_passage(racine, cle) / camera
                dossier.mkdir(parents=True)
                images, annotations = [], []
                for rang in range(IMAGES):
                    numero = 100 + rang             # compteur commun aux trois caméras
                    pixels = np.full((HAUTEUR, LARGEUR, 3), 60, np.uint8)
                    x0, y0, x1, y1 = boite_piece(rang)
                    cv2.rectangle(pixels, (x0, y0), (x1, y1), (200, 200, 200), -1)
                    images.append({"id": rang, "file_name": f"{numero}.jpg"})
                    annotations.append({"image_id": rang, "category_id": 1, "bbox": [x0, y0, x1 - x0, y1 - y0]})
                    if defectueuse and camera != "camera_2":
                        a0, b0, a1, b1 = boite_defaut(rang)
                        cv2.rectangle(pixels, (a0, b0), (a1, b1), (20, 20, 20), -1)
                        annotations.append({"image_id": rang, "category_id": 2, "bbox": [a0, b0, a1 - a0, b1 - b0],
                                            "attributes": {ATTRIBUT_VIS_MANQUANTE: True, "6": False}})
                    cv2.imwrite(str(dossier / f"{numero}.jpg"), pixels)
                (dossier / "annotations.json").write_text(json.dumps({"images": images, "annotations": annotations}))
    decoupage = racine / "imitation.json"
    decoupage.write_text(json.dumps({"name": "imitation", "splits": PASSAGES}))
    return decoupage


def vue_brute(cle, camera, confiances, classe=1, images=IMAGES):
    """Une vue telle que l'écrit scripts/inferer_passages.py : la pièce est détectée à chaque image, avec un
    défaut de confiance `confiances[rang]` (0 = aucun défaut détecté)."""
    enregistrements = []
    for rang in range(images):
        conf = confiances[rang] if rang < len(confiances) else 0.0
        defauts = [{"boite": boite_defaut(rang), "conf": conf, "classe": classe}] if conf else []
        defectueuse = "/NOK/" in cle and camera != "camera_2"
        enregistrements.append({"n": 100 + rang, "objet_reel": boite_piece(rang),
                                "defauts_reels": [boite_defaut(rang) + ["missing_screw"]] if defectueuse else [],
                                "detections": [{"boite": boite_piece(rang), "conf": 0.9, "defauts": defauts}]})
    etiquette, condition, piece = cle.split("/")[1:4]
    return {"cle": cle, "etiquette": etiquette, "camera": camera, "condition": condition, "piece": piece,
            "types_defaut": ["missing_screw"] if "/NOK/" in cle and camera != "camera_2" else [],
            "images": enregistrements}


def vues_brutes(partition, score_nok=0.8, score_ok=0.1):
    """Les vues d'une partition : la caméra 2 ne voit jamais le défaut, les deux autres le voient bien."""
    vues = []
    for cle in PASSAGES[partition]:
        for camera in ("camera_0", "camera_1", "camera_2"):
            vu = "/NOK/" in cle and camera != "camera_2"
            vues.append(vue_brute(cle, camera, [score_nok if vu else score_ok] * IMAGES))
    return vues
