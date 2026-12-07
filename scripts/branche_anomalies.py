"""Branche d'anomalies : mesure l'expérience décrite, avant toute mesure, dans configs/branche_anomalies.toml.

  python scripts/branche_anomalies.py                      # le découpage de base, les 4 plis, puis la conclusion
  python scripts/branche_anomalies.py --decoupages supervised_all_fold0
  python scripts/branche_anomalies.py --conclure           # relit les mesures et réécrit la conclusion, sans GPU

Pour chaque découpage, dans cet ordre : l'étape 1 de ce découpage repère et suit la pièce, comme en service; la
banque de chaque caméra est faite avec les passages conformes d'entraînement; le seuil est choisi sur la
validation; le test est noté, une fois. Aucun réglage n'est une option de cette commande : ils sont tous lus dans
le fichier du protocole. Les masques de l'auteur du jeu de données ne servent qu'à dire, après coup, si la zone la
plus anormale d'une image de la pièce visée touche l'encre.

Écrit resultats/<découpage>/branche_anomalies/branche.json (mesures) et brut.json.gz (une note par image suivie),
puis resultats/<découpage de base>/branche_anomalies/conclusion.json (la grille de lecture du protocole).
"""
import argparse
import gzip
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.anomalie import (Descripteur, auroc_des_pixels, construire_banque, cote_de_fenetre, decouper,  # noqa: E402
                                 noter, pixels_par_zone, rectangle_de_zone, zones_de_la_piece, zones_notees)
from inspection.branche_anomalies import (PRINCIPALE, PROTOCOLE, SECONDAIRE, bilan, charger_protocole,  # noqa: E402
                                          groupe_du_passage, images_qui_font_le_score, juger, lire_decoupage,
                                          mesure_de_l_encre, passages_de_la_banque, resumer)
from inspection.chaine import ChaineInspection, suivre  # noqa: E402
from inspection.chemins import (DONNEES_BRUTES, POIDS, RESULTATS, TRAVAIL, appareil_auto, nom_appareil,  # noqa: E402
                                versions)
from inspection.conveyorad import CLASSES_DEFAUT, iterer_vues  # noqa: E402
from inspection.metriques import centile_95  # noqa: E402
from inspection.passage import NOK  # noqa: E402
from inspection.registre import commit_actuel  # noqa: E402
from inspection.suiveur import piste_principale  # noqa: E402

BANQUE, LOT = "banque", 8
ECHAUFFEMENT = 5                                # premières images exclues des temps, comme pour la chaîne


def reglages_de_l_etape1():
    """Taille, confiance minimale et nombre de pièces de l'étape 1 : ceux de la chaîne, lus dans son code."""
    parametres = inspect.signature(ChaineInspection.__init__).parameters
    return {nom: parametres[nom].default for nom in ("taille_etape1", "conf_etape1", "max_pieces")}


def suivre_la_piece(modele, vue, appareil):
    """{numéro d'image: boîte} de la pièce d'une vue : l'étape 1, puis le suiveur de la chaîne et sa piste principale."""
    etape1, images = reglages_de_l_etape1(), []
    for img in vue.images:
        r = modele.predict(cv2.imread(str(img.image)), imgsz=etape1["taille_etape1"], conf=etape1["conf_etape1"],
                           device=appareil, verbose=False)[0]
        boites, confiances = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        images.append({"n": img.numero, "detections": [
            {"boite": [round(float(v), 1) for v in boites[i]], "conf": round(float(confiances[i]), 4)}
            for i in np.argsort(-confiances)[:etape1["max_pieces"]]]})
    principale = piste_principale(suivre(images, "iou"))
    return dict(zip(principale.images, principale.boites)) if principale is not None else {}


def lire_l_encre(chemin_image, carte, origine, cote, zone, types):
    """Mesure seulement : l'encre du masque de l'auteur face à la carte d'anomalie d'une image. None sans masque."""
    fichier_types = chemin_image.with_name(f"{chemin_image.stem}_type.png")
    fichier_objet = chemin_image.with_name(f"{chemin_image.stem}_bg.png")
    if not fichier_types.exists() or not fichier_objet.exists():
        return None
    lus = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in (fichier_types, fichier_objet)]
    par_type, objet = (m[..., 0] if m.ndim == 3 else m for m in lus)
    encre, grille = np.isin(par_type, types), carte.shape[0]
    n_encre = pixels_par_zone(encre, origine, cote, grille)
    n_reste = pixels_par_zone((objet > 0) & ~encre, origine, cote, grille)
    visible = bool((n_encre[~np.isnan(carte)] > 0).any())
    return {"visible": visible, "touche": bool(n_encre[zone] > 0),
            "auroc": auroc_des_pixels(carte, n_encre, n_reste) if visible else None}


def unir(passages_branche, passages_chaine):
    """La chaîne et la branche ensemble : NOK si l'une des deux dit NOK, sinon le verdict de la chaîne."""
    branche = {p["cle"]: p["verdict"] for p in passages_branche}
    return [{"cle": p["cle"], "groupe": groupe_du_passage(p["cle"]), "verdict_chaine": p["verdict"],
             "verdict_branche": branche.get(p["cle"]),
             "verdict": NOK if NOK in (p["verdict"], branche.get(p["cle"])) else p["verdict"]} for p in passages_chaine]


def mesurer(protocole, nom, racine, appareil):
    """Toutes les mesures d'un découpage. Renvoie (mesures, vues notées)."""
    import torch
    from ultralytics import YOLO
    debut, decoupage = time.time(), lire_decoupage(nom)
    poids = POIDS / nom / "etape1.pt"
    if not poids.exists():
        sys.exit(f"{poids} manque : l'étape 1 de ce découpage n'est pas sur cette machine. "
                 f"L'entraîner : python scripts/entrainer.py --jeu etape1 --decoupage {nom}")
    partitions = {BANQUE: passages_de_la_banque(protocole, decoupage), "val": decoupage["splits"]["val"],
                  "test": decoupage["splits"]["test"]}
    fenetre, graine = protocole["fenetre"], protocole["branche"]["graine"]
    piece, types = protocole["controles"]["piece"], [i for i, c in CLASSES_DEFAUT.items()
                                                      if c == protocole["controles"]["classe"]]

    # 1. repérer et suivre la pièce dans chaque vue, avec l'étape 1 de ce découpage
    modele, suivies = YOLO(str(poids), task="detect"), []
    for partition, cles in partitions.items():
        for vue in iterer_vues(racine, cles):
            suivies.append((partition, vue, suivre_la_piece(modele, vue, appareil)))
        print(f"{nom} : pièce suivie dans les {len(cles)} passages « {partition} »", flush=True)
    cameras = sorted({vue.camera for _, vue, _ in suivies})
    cotes = {camera: cote_de_fenetre([b for partition, vue, boites in suivies if partition == BANQUE
                                      and vue.camera == camera for b in boites.values()],
                                     fenetre["centile"], fenetre["marge"]) for camera in cameras}

    # 2. une banque par caméra, avec les seuls passages conformes d'entraînement
    # les poids ImageNet du réseau gelé se rangent dans le dossier de travail, pas dans le dossier personnel
    os.environ.setdefault("TORCH_HOME", str(TRAVAIL / "cache" / "torch"))
    descripteur, banques, resume_banque = Descripteur(protocole["description"], appareil), {}, {}
    for camera in cameras:
        attente, zones, images = [], [], 0

        def vider():
            if attente:
                descriptions = descripteur.decrire([carre for carre, _, _ in attente])
                zones.extend(zones_notees(d, zones_de_la_piece(boite, origine, cotes[camera], d.shape[0]))
                             for d, (_, boite, origine) in zip(descriptions, attente))
                attente.clear()
        for partition, vue, boites in suivies:
            if partition != BANQUE or vue.camera != camera:
                continue
            for img in vue.images:
                if img.numero not in boites:
                    continue
                carre, origine = decouper(cv2.imread(str(img.image)), boites[img.numero], cotes[camera],
                                          fenetre["cote_reduit"])
                attente.append((carre, boites[img.numero], origine))
                images += 1
                if len(attente) == LOT:
                    vider()
        vider()
        vues_zones = torch.cat(zones)
        banques[camera] = construire_banque(vues_zones, protocole["sous_echantillon"], graine, appareil)
        resume_banque[camera] = {"cote_de_fenetre": cotes[camera], "images": images, "zones_vues": len(vues_zones),
                                 "zones_gardees": len(banques[camera])}
        print(f"{nom} {camera} : fenêtre de {cotes[camera]} px, {images} images conformes, "
              f"{len(banques[camera])} zones gardées sur {len(vues_zones)}", flush=True)

    # 3. noter la validation et le test, image par image
    vues, cartes, temps = [], {}, []
    for partition, vue, boites in suivies:
        if partition == BANQUE:
            continue
        images, cote = [], cotes[vue.camera]
        viser = partition == "test" and groupe_du_passage(vue.cle_passage) == piece
        for img in vue.images:
            if img.numero not in boites:
                continue
            image, boite = cv2.imread(str(img.image)), boites[img.numero]
            t0 = time.perf_counter()
            carre, origine = decouper(image, boite, cote, fenetre["cote_reduit"])
            description = descripteur.decrire([carre])[0]
            masque = zones_de_la_piece(boite, origine, cote, description.shape[0])
            carte, score, zone = noter(description, masque, banques[vue.camera])
            temps.append((time.perf_counter() - t0) * 1000)
            images.append({"n": img.numero, "boite": boite, "score": round(score, 4), "zone": list(zone),
                           "rectangle": rectangle_de_zone(*zone, origine, cote, carte.shape[0]),
                           "encre": lire_l_encre(img.image, carte, origine, cote, zone, types) if viser else None})
            if viser:
                cartes[(vue.cle_passage, vue.camera, img.numero)] = (carte, origine)
        vues.append({"cle": vue.cle_passage, "camera": vue.camera, "etiquette": vue.etiquette,
                     "condition": vue.condition, "piece": vue.piece, "partition": partition, "images": images})
        print(f"{nom} {partition} {vue.cle_passage} {vue.camera} : {len(images)} images notées", flush=True)

    # 4. des notes aux verdicts : les règles de la chaîne, puis la seule analyse secondaire déclarée
    juges = {analyse: juger(protocole, vues, analyse) for analyse in (PRINCIPALE, SECONDAIRE)}
    encre = mesure_de_l_encre(protocole, juges[PRINCIPALE]["passages_test"], vues)
    # la carte des images qui font le score de la pièce visée est gardée, pour pouvoir la montrer
    for p in juges[PRINCIPALE]["passages_test"]:
        for vue in vues:
            if p["groupe"] == piece and (vue["cle"], vue["camera"]) == (p["cle"], p["camera_decisive"]):
                for image in images_qui_font_le_score(protocole, vue):
                    carte, origine = cartes[(vue["cle"], vue["camera"], image["n"])]
                    image["carte"] = [[None if np.isnan(v) else round(float(v), 3) for v in ligne] for ligne in carte]
                    image["fenetre"] = {"origine": list(origine), "cote": cotes[vue["camera"]]}
    mesures = {
        "meta": {"decoupage": nom, "protocole": PROTOCOLE.name,
                 "protocole_sha256": hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest(),
                 "etape1": {"poids": poids.name, **reglages_de_l_etape1()},
                 "reseau": protocole["description"]["reseau"], "poids_du_reseau": protocole["description"]["poids"],
                 "appareil": nom_appareil(appareil), "versions": {**versions(), "torchvision": version_torchvision()},
                 "code": commit_actuel(), "date": time.strftime("%Y-%m-%d %H:%M"),
                 "duree_min": round((time.time() - debut) / 60, 1)},
        "banque": {"passages": partitions[BANQUE], "cameras": resume_banque},
        PRINCIPALE: juges[PRINCIPALE], SECONDAIRE: juges[SECONDAIRE], "encre": encre,
        "latence": resumer_les_temps(temps),
    }
    evaluation = RESULTATS / nom / "evaluation.json"
    if evaluation.exists():                     # la chaîne de ce découpage a été mesurée : les deux ensemble
        chaine = json.loads(evaluation.read_text())["passages_test"]
        for p in chaine:
            p["groupe"] = groupe_du_passage(p["cle"])
        ensemble = unir(juges[PRINCIPALE]["passages_test"], chaine)
        mesures["avec_la_chaine"] = {"chaine_seule": bilan(chaine), "ensemble": bilan(ensemble), "passages": ensemble}
    return mesures, vues


def version_torchvision():
    import torchvision
    return torchvision.__version__


def resumer_les_temps(temps):
    """Temps de la branche par image (ms) : découpe, description et distance; lecture et étape 1 exclues."""
    utiles = sorted(temps[ECHAUFFEMENT:])
    if not utiles:
        return None
    return {"images": len(utiles), "mediane": round(float(np.median(utiles)), 2), "p95": round(centile_95(utiles), 2),
            "note": "ms par image : découpe de la fenêtre, description et distance à la banque (lot de 1); "
                    "lecture du fichier et étape 1 exclues"}


def dossier_des_mesures(protocole, nom):
    return RESULTATS / nom / protocole["branche"]["dossier"]


def ecrire(protocole, nom, mesures, vues):
    dossier = dossier_des_mesures(protocole, nom)
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / "branche.json").write_text(json.dumps(mesures, indent=1, ensure_ascii=False) + "\n")
    with gzip.open(dossier / "brut.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"meta": mesures["meta"], "vues": vues}, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{nom} : mesures -> {dossier / 'branche.json'}")


def conclure_l_experience(protocole):
    """Relit les mesures de chaque découpage et écrit la conclusion : la grille de lecture du protocole."""
    base = protocole["branche"]["decoupage"]
    fichier = dossier_des_mesures(protocole, base) / "branche.json"
    if not fichier.exists():
        sys.exit(f"{fichier} manque : mesurer d'abord le découpage de base")
    plis = {}
    for nom in protocole["branche"]["plis"]:
        mesures = dossier_des_mesures(protocole, nom) / "branche.json"
        if mesures.exists():
            plis[nom] = json.loads(mesures.read_text())
    resume = resumer(protocole, json.loads(fichier.read_text()), plis)
    conclusion = {"protocole_sha256": hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest(), "decoupage": base,
                  "plis_mesures": sorted(plis), "date": time.strftime("%Y-%m-%d %H:%M"), **resume}
    sortie = dossier_des_mesures(protocole, base) / "conclusion.json"
    sortie.write_text(json.dumps(conclusion, indent=1, ensure_ascii=False) + "\n")
    p = resume[PRINCIPALE]
    print(f"conclusion : {p['conclusion']} (pièce {protocole['controles']['piece']} : {p['interceptes']} sur "
          f"{p['passages_de_la_piece']} rejetés; conformes du test rejetées : {p['conformes_du_test_rejetees']} sur "
          f"{p['conformes_du_test']}) -> {sortie}")
    return conclusion


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupages", nargs="+", help="défaut : le découpage de base et les plis du protocole")
    ap.add_argument("--conclure", action="store_true", help="ne rien mesurer : relire les mesures et conclure")
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--appareil", default="auto")
    a = ap.parse_args()
    protocole = charger_protocole()
    connus = [protocole["branche"]["decoupage"], *protocole["branche"]["plis"]]
    if not a.conclure:
        for nom in a.decoupages or connus:
            if nom not in connus:
                sys.exit(f"« {nom} » n'est pas un découpage du protocole ({', '.join(connus)})")
            ecrire(protocole, nom, *mesurer(protocole, nom, a.racine, appareil_auto(a.appareil)))
    conclure_l_experience(protocole)


if __name__ == "__main__":
    main()
