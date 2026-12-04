"""Inférence de la chaîne complète sur les passages d'une partition de ConveyorAD, image par image, dans l'ordre
où la ligne les reçoit : étape 1 (pièce) -> recadrage -> étape 2 (défaut).

  python scripts/inferer_passages.py --partitions val test

N'enregistre QUE des détections brutes (boîtes, confiances, temps), avec la vérité terrain à côté, dans
resultats/<découpage>/brut/<partition>.json.gz. Le suivi, le vote, le seuil et les métriques se calculent
ensuite hors ligne (scripts/evaluer_passages.py, ablations.py, comparer_suiveurs.py), sans GPU.

  --mode direct : ablation sans recadrage; un seul détecteur de défauts sur l'image complète.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import ChaineInspection  # noqa: E402
from inspection.chemins import (DECOUPAGE_PAR_DEFAUT, DONNEES_BRUTES, JEU_ETAPE2, POIDS, RESULTATS,  # noqa: E402
                                appareil_auto, fichier_decoupage, nom_appareil, versions)
from inspection.conveyorad import charger_decoupage, iterer_vues  # noqa: E402


def arrondir(boite):
    return [round(float(v), 1) for v in boite]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--partitions", nargs="+", default=["val", "test"])
    ap.add_argument("--mode", choices=["deux_etapes", "direct"], default="deux_etapes")
    ap.add_argument("--etape1", help="poids ou moteur de l'étape 1 (défaut : poids/<découpage>/etape1.pt)")
    ap.add_argument("--etape2", help=f"poids ou moteur de l'étape 2 (défaut : poids/<découpage>/{JEU_ETAPE2}.pt)")
    ap.add_argument("--direct", help="poids du détecteur direct (défaut : poids/<découpage>/direct.pt)")
    ap.add_argument("--taille-etape1", type=int, default=640)
    ap.add_argument("--taille-etape2", type=int, default=640)
    ap.add_argument("--taille-direct", type=int, default=1280, help="taille d'inférence du détecteur direct")
    ap.add_argument("--echelle-recadrage", type=float, default=1.25)
    ap.add_argument("--appareil", default="auto")
    ap.add_argument("--suffixe", default="", help="ajouté au nom du fichier de sortie (ex. _fp16)")
    ap.add_argument("--limite", type=int, help="nombre maximal de vues (essai rapide)")
    a = ap.parse_args()

    appareil = appareil_auto(a.appareil)
    dossier_poids = POIDS / a.decoupage
    partitions, meta = charger_decoupage(fichier_decoupage(a.decoupage))
    if a.mode == "deux_etapes":
        poids = {"etape1": Path(a.etape1 or dossier_poids / "etape1.pt"), "etape2": Path(a.etape2 or dossier_poids / f"{JEU_ETAPE2}.pt")}
        chaine = ChaineInspection(poids["etape1"], poids["etape2"], appareil, a.taille_etape1, a.taille_etape2,
                                  a.echelle_recadrage)
    else:
        from ultralytics import YOLO
        poids = {"direct": Path(a.direct or dossier_poids / "direct.pt")}
        direct = YOLO(str(poids["direct"]), task="detect")

    for partition in a.partitions:
        vues = []
        for v in iterer_vues(a.racine, partitions[partition]):
            if a.limite and len(vues) >= a.limite:
                break
            images = []
            for img in v.images:
                t0 = time.perf_counter()
                pixels = cv2.imread(str(img.image))
                lecture = (time.perf_counter() - t0) * 1000
                enregistrement = {"n": img.numero,
                                  "objet_reel": arrondir(img.boite_objet) if img.boite_objet else None,
                                  "defauts_reels": [arrondir(b) + [nom] for b, nom in img.defauts]}
                if a.mode == "deux_etapes":
                    resultat = chaine.traiter(pixels)
                    enregistrement.update(detections=resultat["detections"], ms={"lecture": round(lecture, 2), **resultat["ms"]})
                else:
                    t1 = time.perf_counter()
                    r = direct.predict(pixels, imgsz=a.taille_direct, conf=0.01, max_det=20, device=appareil, verbose=False)[0]
                    boites, confiances = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
                    enregistrement.update(
                        defauts_directs=[{"boite": arrondir(b), "conf": round(float(c), 4), "classe": int(k)}
                                         for b, c, k in zip(boites, confiances, r.boxes.cls.cpu().numpy())],
                        ms={"lecture": round(lecture, 2), "direct": round((time.perf_counter() - t1) * 1000, 2)})
                images.append(enregistrement)
            vues.append({"cle": v.cle_passage, "etiquette": v.etiquette, "camera": v.camera, "condition": v.condition,
                         "piece": v.piece, "types_defaut": v.types_defaut(), "images": images})
            print(f"{partition} {v.cle_passage} {v.camera} {v.etiquette} : {len(images)} images", flush=True)
        sortie = RESULTATS / a.decoupage / "brut" / f"{partition}{'_direct' if a.mode == 'direct' else ''}{a.suffixe}.json.gz"
        sortie.parent.mkdir(parents=True, exist_ok=True)
        entete = {"decoupage": meta["name"], "partition": partition, "mode": a.mode,
                  "poids": {k: p.name for k, p in poids.items()}, "appareil": nom_appareil(appareil),
                  "tailles": ({"direct": a.taille_direct} if a.mode == "direct" else
                              {"etape1": a.taille_etape1, "etape2": a.taille_etape2,
                               "echelle_recadrage": a.echelle_recadrage}),
                  "noms_defaut": chaine.noms_defaut if a.mode == "deux_etapes" else [direct.names[i] for i in sorted(direct.names)],
                  "versions": versions(), "date": time.strftime("%Y-%m-%d %H:%M"),
                  "note": "temps en ms par image : lecture du fichier, étape 1, recadrage, étape 2 (lot de 1)"}
        with gzip.open(sortie, "wt", encoding="utf-8") as f:
            json.dump({"meta": entete, "vues": vues}, f, ensure_ascii=False, separators=(",", ":"))
        print(f"{len(vues)} vues -> {sortie}")


if __name__ == "__main__":
    main()
