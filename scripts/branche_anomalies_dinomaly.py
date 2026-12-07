"""Branche d'anomalies, seconde expérience (Dinomaly) : mesure l'expérience décrite, avant toute mesure, dans
configs/branche_anomalies_dinomaly.toml.

  python scripts/branche_anomalies_dinomaly.py             # le découpage principal, les plis si le protocole y mène,
                                                           # puis la conclusion
  python scripts/branche_anomalies_dinomaly.py --conclure  # relit les mesures et réécrit la conclusion, sans GPU
  python scripts/branche_anomalies_dinomaly.py --essai 20  # essai rapide, 20 itérations par modèle, à ne pas publier

Pour chaque découpage, dans cet ordre : l'étape 1 de ce découpage repère et suit la pièce, comme en service; un
décodeur par caméra apprend à redonner les descriptions des passages conformes d'entraînement; le seuil est choisi
sur la validation; le test est noté, une fois. Aucun réglage n'est une option de cette commande : ils sont tous lus
dans le fichier du protocole. Les masques de l'auteur du jeu de données ne servent qu'à dire, après coup, si le
point le plus anormal d'une image de la pièce visée est sur l'encre.

L'ordre des mesures est celui du protocole : le découpage principal d'abord, et les plis seulement si ses trois
conditions sont remplies. Sinon la lecture est déjà fixée, et la commande s'arrête en le disant.

Un apprentissage dure près de deux heures sur la machine de développement. Les poids appris de chaque caméra sont
gardés dans le dossier de travail (poids/<découpage>/dinomaly_<caméra>.pt) : une commande interrompue reprend après
le dernier modèle terminé, sans le refaire.

Écrit resultats/<découpage>/branche_anomalies_dinomaly/branche.json (mesures) et brut.json.gz (une note par image
suivie), puis resultats/<découpage principal>/branche_anomalies_dinomaly/conclusion.json (la grille de lecture).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.anomalie import (appareil_torch, auroc_des_pixels, cote_de_fenetre, decouper, pixels_par_zone,  # noqa: E402
                                 rectangle_de_zone, zones_de_la_piece)
from inspection.branche_anomalies import (PRINCIPALE, SECONDAIRE, bilan, charger_protocole,  # noqa: E402
                                          groupe_du_passage, images_qui_font_le_score, juger, lire_decoupage,
                                          mesure_de_l_encre, passages_de_la_banque, resumer_dans_l_ordre)
from inspection.chemins import (DONNEES_BRUTES, POIDS, RACINE, RESULTATS, TRAVAIL, appareil_auto,  # noqa: E402
                                nom_appareil, versions)
from inspection.conveyorad import CLASSES_DEFAUT, iterer_vues  # noqa: E402
from inspection.metriques import centile_95  # noqa: E402
from inspection.registre import commit_actuel  # noqa: E402
from scripts.branche_anomalies import (BANQUE, ECHAUFFEMENT, dossier_des_mesures, ecrire,  # noqa: E402
                                       reglages_de_l_etape1, suivre_la_piece, unir)

PROTOCOLE = RACINE / "configs" / "branche_anomalies_dinomaly.toml"
LOT = 16                                         # images décrites à la fois par l'encodeur, avant l'apprentissage


def empreinte_du_protocole():
    return hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()


def lire_l_encre(chemin_image, note, origine, cote, types):
    """Mesure seulement : l'encre du masque de l'auteur face à la carte d'une image. None sans masque."""
    fichier_types = chemin_image.with_name(f"{chemin_image.stem}_type.png")
    fichier_objet = chemin_image.with_name(f"{chemin_image.stem}_bg.png")
    if not fichier_types.exists() or not fichier_objet.exists():
        return None
    lus = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in (fichier_types, fichier_objet)]
    par_type, objet = (m[..., 0] if m.ndim == 3 else m for m in lus)
    encre, carte, points = np.isin(par_type, types), note["carte_des_zones"], note["points_du_score"]
    n_encre = pixels_par_zone(encre, origine, cote, carte.shape[0])
    n_reste = pixels_par_zone((objet > 0) & ~encre, origine, cote, carte.shape[0])
    visible = bool((n_encre[~np.isnan(carte)] > 0).any())
    return {"visible": visible, "touche": bool(n_encre[note["zone"]] > 0),
            "auroc": auroc_des_pixels(carte, n_encre, n_reste) if visible else None,
            "part_des_points_du_score": round(float(points[n_encre > 0].sum() / points.sum()), 4)}


def part_des_points_sur_l_encre(protocole, passages_test, vues):
    """Rapportée à côté de la grille (contrôle b) : sur les images qui font le score de la pièce visée, la part
    moyenne des points du score situés dans une zone qui touche l'encre. None si aucune image n'a pu être lue."""
    piece, parts = protocole["controles"]["piece"], []
    par_vue = {(v["cle"], v["camera"]): v for v in vues if v["partition"] == "test"}
    for p in passages_test:
        vue = par_vue.get((p["cle"], p["camera_decisive"])) if p["groupe"] == piece else None
        parts.extend(image["encre"]["part_des_points_du_score"]
                     for image in (images_qui_font_le_score(protocole, vue) if vue else []) if image["encre"])
    return round(sum(parts) / len(parts), 4) if parts else None


def resumer_les_temps(temps):
    """Temps de la branche par image (ms); lecture du fichier et étape 1 exclues."""
    utiles = sorted(temps[ECHAUFFEMENT:])
    if not utiles:
        return None
    return {"images": len(utiles), "mediane": round(float(np.median(utiles)), 2), "p95": round(centile_95(utiles), 2),
            "note": "ms par image : découpe de la fenêtre, encodeur, décodeur, carte et score (lot de 1); "
                    "lecture du fichier et étape 1 exclues"}


def apprendre_la_camera(protocole, encodeur, carres, fichier, identite, appareil, essai):
    """Le modèle d'une caméra : repris du dossier de travail s'il a déjà été appris pour ce protocole et ces images,
    sinon appris, puis gardé. Renvoie (modèle, résumé de l'apprentissage)."""
    import torch
    from inspection import dinomaly as dm
    reglages = dict(protocole["apprentissage"], **({"iterations": essai} if essai else {}))
    torch.manual_seed(protocole["branche"]["graine"])      # les poids de départ du décodeur
    modele = dm.Dinomaly(encodeur, protocole["encodeur"]["couches"], protocole["encodeur"]["groupes"],
                         blocs=protocole["decodeur"]["blocs"], abandon=protocole["decodeur"]["abandon_du_goulot"])
    modele.to(appareil)
    identite = dict(identite, images=len(carres), iterations=reglages["iterations"])
    if fichier.exists():
        garde = torch.load(fichier, map_location="cpu", weights_only=True)
        if garde["identite"] == identite:
            modele.appris().load_state_dict(garde["poids"])
            modele.to(appareil)
            return modele, dict(garde["apprentissage"], repris=True)
    condenses = None
    for debut in range(0, len(carres), LOT):               # l'encodeur gelé décrit chaque image une seule fois
        lot = dm.preparer(carres[debut:debut + LOT], protocole["encodeur"]).to(appareil)
        sorties = [c.cpu() for c in modele.condenser(modele.decrire(lot))]
        condenses = sorties if condenses is None else [torch.cat(paire) for paire in zip(condenses, sorties)]
    resume = dm.apprendre(modele, condenses, reglages, protocole["branche"]["graine"], appareil,
                          suivre=lambda i, p: print(f"  {identite['camera']} : itération {i}, perte {p:.4f}", flush=True))
    fichier.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"identite": identite, "apprentissage": resume,
                "poids": {cle: valeur.cpu() for cle, valeur in modele.appris().state_dict().items()}}, fichier)
    return modele, dict(resume, repris=False)


def mesurer(protocole, nom, racine, appareil, essai=None):
    """Toutes les mesures d'un découpage. Renvoie (mesures, vues notées)."""
    os.environ.setdefault("HF_HOME", str(TRAVAIL / "cache" / "huggingface"))    # les poids de l'encodeur gelé
    import timm
    import torch
    from ultralytics import YOLO
    from inspection import dinomaly as dm
    debut, decoupage, torche = time.time(), lire_decoupage(nom), appareil_torch(appareil)
    poids = POIDS / Path(nom).stem / "etape1.pt"
    if not poids.exists():
        sys.exit(f"{poids} manque : l'étape 1 de ce découpage n'est pas sur cette machine. "
                 f"L'entraîner : python scripts/entrainer.py --jeu etape1 --decoupage {nom}")
    partitions = {BANQUE: passages_de_la_banque(protocole, decoupage), "val": decoupage["splits"]["val"],
                  "test": decoupage["splits"]["test"]}
    fenetre, carte_, grille = protocole["fenetre"], protocole["carte"], protocole["carte"]["grille_des_zones"]
    piece, types = protocole["controles"]["piece"], [i for i, c in CLASSES_DEFAUT.items()
                                                      if c == protocole["controles"]["classe"]]

    # 1. repérer et suivre la pièce dans chaque vue, avec l'étape 1 de ce découpage
    etape1, suivies = YOLO(str(poids), task="detect"), []
    for partition, cles in partitions.items():
        for vue in iterer_vues(racine, cles):
            suivies.append((partition, vue, suivre_la_piece(etape1, vue, appareil)))
        print(f"{nom} : pièce suivie dans les {len(cles)} passages « {partition} »", flush=True)
    cameras = sorted({vue.camera for _, vue, _ in suivies})
    cotes = {camera: cote_de_fenetre([b for partition, vue, boites in suivies if partition == BANQUE
                                      and vue.camera == camera for b in boites.values()],
                                     fenetre["centile"], fenetre["marge"]) for camera in cameras}

    # 2. un modèle par caméra, appris avec les seuls passages conformes d'entraînement
    encodeur = dm.charger_encodeur(protocole["encodeur"], fenetre["cote_reduit"]).to(torche).eval()
    identite = {"protocole_sha256": empreinte_du_protocole(), "decoupage": Path(nom).stem,
                "etape1_sha256": hashlib.sha256(poids.read_bytes()).hexdigest()}
    modeles, resume_banque = {}, {}
    for camera in cameras:
        carres = [decouper(cv2.imread(str(img.image)), boites[img.numero], cotes[camera], fenetre["cote_reduit"])[0]
                  for partition, vue, boites in suivies if partition == BANQUE and vue.camera == camera
                  for img in vue.images if img.numero in boites]
        print(f"{nom} {camera} : fenêtre de {cotes[camera]} px, {len(carres)} images conformes", flush=True)
        modeles[camera], appris = apprendre_la_camera(
            protocole, encodeur, carres, poids.with_name(f"dinomaly_{camera}.pt"), dict(identite, camera=camera),
            torche, essai)
        resume_banque[camera] = {"cote_de_fenetre": cotes[camera], "images": len(carres), "apprentissage": appris}
        print(f"{nom} {camera} : " + ("modèle repris du dossier de travail" if appris["repris"] else
                                      f"modèle appris en {appris['duree_min']} min"), flush=True)

    # 3. noter la validation et le test, image par image
    lissage, vues, cartes, temps = {"noyau": carte_["noyau"], "ecart_type": carte_["ecart_type"]}, [], {}, []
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
            with torch.no_grad():
                entree = dm.preparer([carre], protocole["encodeur"]).to(torche)
                carte = dm.carte_d_anomalie(*modeles[vue.camera](entree), fenetre["cote_reduit"], carte_["cote"],
                                            lissage)[0].cpu().numpy()
            note = dm.noter_la_piece(carte, zones_de_la_piece(boite, origine, cote, carte_["cote"]),
                                     protocole["score"]["part_des_points"], grille)
            temps.append((time.perf_counter() - t0) * 1000)
            images.append({"n": img.numero, "boite": boite, "score": round(note["score"], 4),
                           "zone": list(note["zone"]), "rectangle": rectangle_de_zone(*note["zone"], origine, cote, grille),
                           "encre": lire_l_encre(img.image, note, origine, cote, types) if viser else None})
            if viser:
                cartes[(vue.cle_passage, vue.camera, img.numero)] = (note["carte_des_zones"], origine)
        vues.append({"cle": vue.cle_passage, "camera": vue.camera, "etiquette": vue.etiquette,
                     "condition": vue.condition, "piece": vue.piece, "partition": partition, "images": images})
        print(f"{nom} {partition} {vue.cle_passage} {vue.camera} : {len(images)} images notées", flush=True)

    # 4. des notes aux verdicts : les règles de la chaîne, puis la seule analyse secondaire déclarée
    juges = {analyse: juger(protocole, vues, analyse) for analyse in (PRINCIPALE, SECONDAIRE)}
    encre = mesure_de_l_encre(protocole, juges[PRINCIPALE]["passages_test"], vues)
    encre["part_des_points_du_score_sur_l_encre"] = part_des_points_sur_l_encre(
        protocole, juges[PRINCIPALE]["passages_test"], vues)
    # la carte des images qui font le score de la pièce visée est gardée, pour pouvoir la montrer
    for p in juges[PRINCIPALE]["passages_test"]:
        for vue in vues:
            if p["groupe"] == piece and (vue["cle"], vue["camera"]) == (p["cle"], p["camera_decisive"]):
                for image in images_qui_font_le_score(protocole, vue):
                    carte, origine = cartes[(vue["cle"], vue["camera"], image["n"])]
                    image["carte"] = [[None if np.isnan(v) else round(float(v), 4) for v in ligne] for ligne in carte]
                    image["fenetre"] = {"origine": list(origine), "cote": cotes[vue["camera"]]}
    mesures = {
        "meta": {"decoupage": Path(nom).stem, "protocole": PROTOCOLE.name, "protocole_sha256": empreinte_du_protocole(),
                 "etape1": {"poids": poids.name, **reglages_de_l_etape1()},
                 "methode": "Dinomaly", "encodeur": protocole["encodeur"]["modele"],
                 "appareil": nom_appareil(appareil),
                 "versions": {**versions(), "torchvision": metadata.version("torchvision"), "timm": timm.__version__},
                 "code": commit_actuel(), "date": time.strftime("%Y-%m-%d %H:%M"),
                 "duree_min": round((time.time() - debut) / 60, 1)},
        "banque": {"passages": partitions[BANQUE], "cameras": resume_banque},
        PRINCIPALE: juges[PRINCIPALE], SECONDAIRE: juges[SECONDAIRE], "encre": encre,
        "latence": resumer_les_temps(temps),
    }
    if essai:
        mesures["meta"]["essai"] = essai          # essai rapide : pas une mesure à publier
    evaluation = RESULTATS / Path(nom).stem / "evaluation.json"
    if evaluation.exists():                     # la chaîne de ce découpage a été mesurée : les deux ensemble
        chaine = json.loads(evaluation.read_text())["passages_test"]
        for p in chaine:
            p["groupe"] = groupe_du_passage(p["cle"])
        ensemble = unir(juges[PRINCIPALE]["passages_test"], chaine)
        mesures["avec_la_chaine"] = {"chaine_seule": bilan(chaine), "ensemble": bilan(ensemble), "passages": ensemble}
    return mesures, vues


def conclure_l_experience(protocole):
    """Relit les mesures et écrit la conclusion : la grille de lecture, dans l'ordre que fixe le protocole."""
    base = protocole["branche"]["decoupage"]
    fichier = dossier_des_mesures(protocole, base) / "branche.json"
    if not fichier.exists():
        sys.exit(f"{fichier} manque : mesurer d'abord le découpage principal")
    mesures_de_base, plis = json.loads(fichier.read_text()), {}
    for nom in protocole["branche"]["plis"]:
        mesures = dossier_des_mesures(protocole, nom) / "branche.json"
        if mesures.exists():
            plis[nom] = json.loads(mesures.read_text())
    resume = resumer_dans_l_ordre(protocole, mesures_de_base, plis)
    conclusion = {"protocole_sha256": empreinte_du_protocole(), "decoupage": base, "plis_mesures": sorted(plis),
                  "date": time.strftime("%Y-%m-%d %H:%M"), **resume}
    essais = [m["meta"]["essai"] for m in (mesures_de_base, *plis.values()) if m["meta"].get("essai")]
    if essais:
        conclusion["essai"] = max(essais)       # essai rapide : pas une conclusion à publier
    sortie = dossier_des_mesures(protocole, base) / "conclusion.json"
    sortie.write_text(json.dumps(conclusion, indent=1, ensure_ascii=False) + "\n")
    p = resume[PRINCIPALE]
    suite = ("les plis décident : à mesurer" if p["plis_a_mesurer"] else
             p["conclusion"] + ("" if p["plis_mesures"] else f" ({p['raison']})"))
    print(f"conclusion : {suite} (pièce {protocole['controles']['piece']} : {p['interceptes']} sur "
          f"{p['passages_de_la_piece']} rejetés; conformes du test rejetées : {p['conformes_du_test_rejetees']} sur "
          f"{p['conformes_du_test']}; part sur l'encre : {p['part_sur_l_encre']}) -> {sortie}")
    return conclusion


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupages", nargs="+", help="défaut : l'ordre du protocole (le découpage principal, puis les "
                                                    "plis s'ils peuvent encore changer la lecture)")
    ap.add_argument("--conclure", action="store_true", help="ne rien mesurer : relire les mesures et conclure")
    ap.add_argument("--essai", type=int, metavar="N", help="essai rapide : N itérations par modèle, à ne pas publier")
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--appareil", default="auto")
    a = ap.parse_args()
    protocole = charger_protocole(PROTOCOLE)
    base, plis = protocole["branche"]["decoupage"], protocole["branche"]["plis"]

    def mesurer_et_ecrire(nom):
        if nom not in (base, *plis):
            sys.exit(f"« {nom} » n'est pas un découpage du protocole ({', '.join((base, *plis))})")
        ecrire(protocole, nom, *mesurer(protocole, nom, a.racine, appareil_auto(a.appareil), a.essai))
    if not a.conclure:
        for nom in a.decoupages or [base]:
            mesurer_et_ecrire(nom)
    conclusion = conclure_l_experience(protocole)
    if not a.conclure and not a.decoupages and conclusion[PRINCIPALE]["plis_a_mesurer"]:
        for nom in plis:                        # les trois conditions du découpage principal sont remplies
            if not (dossier_des_mesures(protocole, nom) / "branche.json").exists():
                mesurer_et_ecrire(nom)
        conclure_l_experience(protocole)


if __name__ == "__main__":
    main()
