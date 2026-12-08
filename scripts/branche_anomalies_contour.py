"""Étape 8 du journal : la seconde branche d'anomalies (Dinomaly) ne note que la pièce, pas toute sa boîte.

  python scripts/branche_anomalies_contour.py              # la mesure : les modèles de l'étape 6, sur cette machine
  python scripts/branche_anomalies_contour.py --relire     # refait le rapport à partir des notes déjà écrites

Protocole : configs/branche_anomalies_contour.toml, écrit avant toute mesure. Rien n'est réappris. La commande relit
les boîtes publiées de l'étape 6, puis renote chaque image de la validation et du test avec les modèles de
l'étape 6 : une fois avec la boîte, où elle doit retrouver l'étape 6 (sinon elle s'arrête sans rien écrire), et une
fois avec le contour de la pièce, le masque d'objet de l'auteur du jeu de données. Elle applique ensuite la grille
de lecture du protocole. Ce contour est une annotation : la mesure est un diagnostic, pas une branche à installer.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import tomllib
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.anomalie import appareil_torch, decouper, points_sur_l_objet, rectangle_de_zone, zones_de_la_piece  # noqa: E402
from inspection.branche_anomalies import groupe_du_passage, juger, mediane, mesure_de_l_encre  # noqa: E402
from inspection.chemins import (DONNEES_BRUTES, POIDS, RACINE, RESULTATS, TRAVAIL, appareil_auto,  # noqa: E402
                                nom_appareil, versions)
from inspection.conveyorad import CLASSES_DEFAUT, iterer_vues  # noqa: E402
from inspection.passage import NOK, OK  # noqa: E402
from inspection.registre import commit_actuel  # noqa: E402

PROTOCOLE = RACINE / "configs" / "branche_anomalies_contour.toml"
BOITE, CONTOUR = "boite", "contour"
NOTE = {BOITE: "score_boite", CONTOUR: "score"}    # dans une image notée : la note de chaque variante
CONFIRMEE, COUTE, NON_CONFIRMEE = "confirmee", "coute", "non_confirmee"


def charger_protocole(chemin=PROTOCOLE):
    return tomllib.loads(Path(chemin).read_text())


def empreinte(chemin):
    return hashlib.sha256(Path(chemin).read_bytes()).hexdigest()


def protocole_de_depart(protocole):
    """Le protocole de l'étape 6 : la fenêtre, la carte, la note, les règles de verdict et le seuil viennent de là."""
    return tomllib.loads((RACINE / protocole["depart"]["protocole"]).read_text())


def lire_le_depart(protocole, racine=None):
    """Les mesures publiées de l'étape 6 : (mesures, notes image par image)."""
    dossier = Path(racine or RESULTATS) / protocole["mesure"]["decoupage"] / protocole["depart"]["dossier"]
    return (json.loads((dossier / protocole["depart"]["mesures"]).read_text()),
            json.loads(gzip.decompress((dossier / protocole["depart"]["notes"]).read_bytes())))


# ---------------------------------------------------------------- des notes aux verdicts, et à la lecture
# Une vue notée : {"cle", "camera", "etiquette", "condition", "piece", "partition", "images": [{"n", "boite",
# "score_boite", "score" (avec le contour; None si l'image n'a aucun point sur la pièce), "zone", "rectangle",
# "part_sur_la_piece", "encre"}]}. Rien de ce qui suit ne dépend du réseau ni des images.
def vues_d_une_variante(vues, variante):
    """Les vues telles que les règles de l'étape 6 les lisent, avec les notes d'une variante. Une image sans note
    n'y est pas : avec le contour, c'est une image sans aucun point sur la pièce."""
    return [dict(vue, images=[dict(image, score=image[NOTE[variante]]) for image in vue["images"]
                              if image[NOTE[variante]] is not None]) for vue in vues]


def _arrondi(x):
    return None if x is None else round(x, 4)


def _ligne(boite, contour):
    """Un passage, avec la boîte puis avec le contour."""
    return {"cle": boite["cle"], "verite": boite["verite"], "groupe": boite["groupe"], "condition": boite["condition"],
            "piece": boite["piece"], "verdict_boite": boite["verdict"], "score_boite": _arrondi(boite["score"]),
            "camera_decisive_boite": boite["camera_decisive"], "verdict": contour["verdict"],
            "score": _arrondi(contour["score"]), "camera_decisive": contour["camera_decisive"],
            "scores_cameras": {camera: _arrondi(s) for camera, s in contour["scores_cameras"].items()}}


def comparer(protocole, depart, vues):
    """La boîte et le contour, jugés par les mêmes règles (celles de l'étape 6), le seuil étant rechoisi sur la
    validation pour chacun. Renvoie ce que le protocole compte (point 7) et ce qu'il rapporte à côté (point 8)."""
    juges = {variante: juger(depart, vues_d_une_variante(vues, variante)) for variante in (BOITE, CONTOUR)}
    lignes = {}
    for partition in ("val", "test"):
        contour = {p["cle"]: p for p in juges[CONTOUR][f"passages_{partition}"]}
        lignes[partition] = [_ligne(p, contour[p["cle"]]) for p in juges[BOITE][f"passages_{partition}"]]
    test = lignes["test"]
    connu = next(p for p in test if p["cle"] == protocole["connu"]["passage"])
    seuil = juges[CONTOUR]["seuil"]["seuil"]
    images = {partition: {"suivies": 0, "notees": 0, "sans_point_sur_la_piece": 0} for partition in ("val", "test")}
    parts = {}
    for vue in vues:
        compte = images[vue["partition"]]
        compte["suivies"] += len(vue["images"])
        compte["notees"] += sum(image["score"] is not None for image in vue["images"])
        compte["sans_point_sur_la_piece"] += sum(image["score"] is None for image in vue["images"])
        parts.setdefault(vue["camera"], []).extend(image["part_sur_la_piece"] for image in vue["images"])
    encre = mesure_de_l_encre(depart, juges[CONTOUR]["passages_test"], vues_d_une_variante(vues, CONTOUR))
    return {
        "seuil": {variante: juges[variante]["seuil"] for variante in juges},
        "bilan": {variante: juges[variante]["bilan"] for variante in juges},
        "passages_test": test, "passages_val": lignes["val"],
        "defectueux_perdus": [p for p in test if p["verite"] == NOK and p["verdict_boite"] == NOK and p["verdict"] != NOK],
        "defectueux_gagnes": [p for p in test if p["verite"] == NOK and p["verdict_boite"] != NOK and p["verdict"] == NOK],
        "conformes_perdus": [p for p in test if p["verite"] == OK and p["verdict_boite"] == OK and p["verdict"] != OK],
        "connu": dict(connu, seuil=_arrondi(seuil),
                      ecart_au_seuil=None if connu["score"] is None else _arrondi(seuil - connu["score"])),
        "images": images,
        "part_de_la_boite_sur_la_piece": {camera: {"images": len(valeurs), "mediane": round(mediane(valeurs), 3)}
                                          for camera, valeurs in sorted(parts.items())},
        "encre": {"images": encre["images"], "sur_l_encre": encre["sur_l_encre"],
                  "part_sur_l_encre": encre["part_sur_l_encre"], "passages": encre["passages"]},
    }


def lire_la_grille(protocole, comparaison):
    """La grille du protocole (point 9), telle quelle. Un verdict non concluant n'est pas une acceptation."""
    grille = protocole["lecture"]
    if comparaison["connu"]["verdict"] != OK:
        return NON_CONFIRMEE
    if (len(comparaison["defectueux_perdus"]) > grille["passages_defectueux_perdus_au_plus"]
            or len(comparaison["conformes_perdus"]) > grille["passages_conformes_perdus_au_plus"]):
        return COUTE
    return CONFIRMEE


def verifier_le_depart(protocole, vues, comparaison, mesures_publiees, notes_publiees):
    """Avec la boîte, la commande doit retrouver l'étape 6 : chaque note publiée, à la tolérance du protocole près,
    et chaque verdict. Sinon elle s'arrête. Renvoie ce qu'elle a comparé."""
    tolerance = protocole["depart"]["ecart_de_note_au_plus"]
    publiees = {(v["cle"], v["camera"], image["n"]): image["score"] for v in notes_publiees["vues"] for image in v["images"]}
    renotees = {(v["cle"], v["camera"], image["n"]): image["score_boite"] for v in vues for image in v["images"]}
    if set(publiees) != set(renotees):
        sys.exit(f"étape 6 non retrouvée : {len(set(publiees) ^ set(renotees))} images ne sont pas dans les deux mesures")
    ecart = max(abs(renotees[cle] - publiees[cle]) for cle in publiees)
    if ecart > tolerance:
        sys.exit(f"étape 6 non retrouvée : une note renotée avec la boîte s'écarte de {ecart:.4f} de la note publiée "
                 f"(tolérance du protocole : {tolerance})")
    for partition in ("val", "test"):
        publies = {p["cle"]: p["verdict"] for p in mesures_publiees["principale"][f"passages_{partition}"]}
        retrouves = {p["cle"]: p["verdict_boite"] for p in comparaison[f"passages_{partition}"]}
        if publies != retrouves:
            sys.exit(f"étape 6 non retrouvée : avec la boîte, les verdicts de la partition « {partition} » ne sont "
                     "pas ceux publiés")
    return {"notes_comparees": len(publiees), "ecart_de_note_le_plus_grand": round(ecart, 4), "tolerance": tolerance,
            "verdicts_retrouves": True,
            "seuil_publie": _arrondi(mesures_publiees["principale"]["seuil"]["seuil"])}


def faire_le_rapport(protocole, depart, vues, mesures_publiees, notes_publiees):
    """Tout ce que le rapport dit des notes : le départ retrouvé, la comparaison, la lecture."""
    comparaison = comparer(protocole, depart, vues)
    retrouve = verifier_le_depart(protocole, vues, comparaison, mesures_publiees, notes_publiees)
    return {"depart": retrouve, **comparaison, "lecture": lire_la_grille(protocole, comparaison)}


# ---------------------------------------------------------------- la mesure : les modèles de l'étape 6 et les images
def lire_l_objet(chemin_image, suffixe, forme):
    """Le masque d'objet de l'auteur pour une image (booléen, image entière), ou None s'il n'y en a pas."""
    fichier = chemin_image.with_name(f"{chemin_image.stem}{suffixe}")
    if not fichier.exists():
        return None
    masque = cv2.imread(str(fichier), cv2.IMREAD_UNCHANGED)
    masque = masque[..., 0] if masque.ndim == 3 else masque
    if masque.shape[:2] != tuple(forme):
        sys.exit(f"{fichier} : le masque ({masque.shape[:2]}) n'a pas la taille de l'image ({tuple(forme)})")
    return masque > 0


def charger_le_modele(depart, encodeur, fichier, attendu, appareil):
    """Le modèle d'une caméra appris à l'étape 6, relu du dossier de travail. Rien n'est réappris."""
    import torch
    from inspection import dinomaly as dm
    if not fichier.exists():
        sys.exit(f"{fichier} manque : les modèles de l'étape 6 ne sont pas sur cette machine")
    garde = torch.load(fichier, map_location="cpu", weights_only=True)
    if any(garde["identite"].get(cle) != valeur for cle, valeur in attendu.items()):
        sys.exit(f"{fichier} n'est pas le modèle de l'étape 6 attendu : {garde['identite']}")
    modele = dm.Dinomaly(encodeur, depart["encodeur"]["couches"], depart["encodeur"]["groupes"],
                         blocs=depart["decodeur"]["blocs"], abandon=depart["decodeur"]["abandon_du_goulot"])
    modele.appris().load_state_dict(garde["poids"])
    return modele.to(appareil).eval()


def noter_les_vues(protocole, depart, mesures_publiees, notes_publiees, racine, appareil):
    """Chaque image suivie à l'étape 6, renotée avec la boîte puis avec le contour. Renvoie les vues notées."""
    os.environ.setdefault("HF_HOME", str(TRAVAIL / "cache" / "huggingface"))    # les poids de l'encodeur gelé
    import torch
    from inspection import dinomaly as dm
    from scripts.branche_anomalies_dinomaly import lire_l_encre
    nom, torche = protocole["mesure"]["decoupage"], appareil_torch(appareil)
    fenetre, carte_, grille = depart["fenetre"], depart["carte"], depart["carte"]["grille_des_zones"]
    part, lissage = depart["score"]["part_des_points"], {"noyau": carte_["noyau"], "ecart_type": carte_["ecart_type"]}
    piece, types = depart["controles"]["piece"], [i for i, c in CLASSES_DEFAUT.items()
                                                  if c == depart["controles"]["classe"]]
    cotes = {camera: c["cote_de_fenetre"] for camera, c in mesures_publiees["banque"]["cameras"].items()}
    encodeur = dm.charger_encodeur(depart["encodeur"], fenetre["cote_reduit"]).to(torche).eval()
    attendu = {"protocole_sha256": empreinte(RACINE / protocole["depart"]["protocole"]), "decoupage": nom}
    modeles = {camera: charger_le_modele(depart, encodeur, POIDS / nom / f"dinomaly_{camera}.pt",
                                         dict(attendu, camera=camera), torche) for camera in sorted(cotes)}
    chemins = {(vue.cle_passage, vue.camera): {img.numero: img.image for img in vue.images}
               for vue in iterer_vues(racine, sorted({v["cle"] for v in notes_publiees["vues"]}))}
    vues = []
    for publiee in notes_publiees["vues"]:
        camera, images = publiee["camera"], []
        viser = publiee["partition"] == "test" and groupe_du_passage(publiee["cle"]) == piece
        for p in publiee["images"]:
            chemin, boite, cote = chemins[(publiee["cle"], camera)][p["n"]], p["boite"], cotes[camera]
            image = cv2.imread(str(chemin))
            carre, origine = decouper(image, boite, cote, fenetre["cote_reduit"])
            with torch.no_grad():
                entree = dm.preparer([carre], depart["encodeur"]).to(torche)
                carte = dm.carte_d_anomalie(*modeles[camera](entree), fenetre["cote_reduit"], carte_["cote"],
                                            lissage)[0].cpu().numpy()
            dans_la_boite = zones_de_la_piece(boite, origine, cote, carte_["cote"])
            objet = lire_l_objet(chemin, protocole["contour"]["fichier"], image.shape[:2])
            sur_la_piece = dans_la_boite & (points_sur_l_objet(objet, origine, cote, carte_["cote"])
                                            if objet is not None else False)
            notee = {"n": p["n"], "boite": boite,
                     "score_boite": round(dm.noter_la_piece(carte, dans_la_boite, part, grille)["score"], 4),
                     "score": None, "zone": None, "rectangle": None,
                     "part_sur_la_piece": round(float(sur_la_piece.sum() / dans_la_boite.sum()), 3), "encre": None}
            if sur_la_piece.any():
                note = dm.noter_la_piece(carte, sur_la_piece, part, grille)
                notee.update(score=round(note["score"], 4), zone=list(note["zone"]),
                             rectangle=rectangle_de_zone(*note["zone"], origine, cote, grille),
                             encre=lire_l_encre(chemin, note, origine, cote, types) if viser else None)
            images.append(notee)
        vues.append({**{cle: publiee[cle] for cle in ("cle", "camera", "etiquette", "condition", "piece", "partition")},
                     "images": images})
        print(f"{nom} {publiee['partition']} {publiee['cle']} {camera} : {len(images)} images renotées", flush=True)
    return vues


def dossier_des_mesures(protocole, racine=None):
    return Path(racine or RESULTATS) / protocole["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def main(arguments=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--relire", action="store_true", help="ne rien noter : refaire le rapport à partir des notes écrites")
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--appareil", default="auto")
    a = ap.parse_args(arguments)
    protocole = charger_protocole()
    depart, (mesures_publiees, notes_publiees) = protocole_de_depart(protocole), lire_le_depart(protocole)
    dossier = dossier_des_mesures(protocole)
    fichier_notes, fichier_rapport = dossier / protocole["mesure"]["notes"], dossier / protocole["mesure"]["rapport"]
    if a.relire:
        notes = json.loads(gzip.decompress(fichier_notes.read_bytes()))
        meta, vues = json.loads(fichier_rapport.read_text())["meta"], notes["vues"]
    else:
        import timm
        debut, appareil = time.time(), appareil_auto(a.appareil)
        vues = noter_les_vues(protocole, depart, mesures_publiees, notes_publiees, a.racine, appareil)
        meta = {"decoupage": protocole["mesure"]["decoupage"], "protocole": PROTOCOLE.name,
                "protocole_sha256": empreinte(PROTOCOLE), "depart": protocole["depart"]["protocole"],
                "depart_sha256": empreinte(RACINE / protocole["depart"]["protocole"]),
                "contour": protocole["contour"]["source"], "commande": protocole["mesure"]["commande"],
                "methode": "Dinomaly", "modeles": "ceux de l'étape 6, relus sans réapprentissage",
                "appareil": nom_appareil(appareil),
                "versions": {**versions(), "torchvision": metadata.version("torchvision"), "timm": timm.__version__},
                "code": commit_actuel(), "date": time.strftime("%Y-%m-%d %H:%M"),
                "duree_min": round((time.time() - debut) / 60, 1)}
    rapport = {"meta": meta, **faire_le_rapport(protocole, depart, vues, mesures_publiees, notes_publiees)}
    if not a.relire:                             # le départ est retrouvé : les notes peuvent être écrites
        dossier.mkdir(parents=True, exist_ok=True)
        fichier_notes.write_bytes(gzip.compress(
            json.dumps({"meta": meta, "vues": vues}, ensure_ascii=False).encode(), mtime=0))
    fichier_rapport.write_text(json.dumps(rapport, indent=1, ensure_ascii=False) + "\n")
    connu = rapport["connu"]
    print(f"lecture : {rapport['lecture']} (passage conforme connu : {connu['verdict_boite']} avec la boîte, "
          f"{connu['verdict']} avec le contour; {len(rapport['defectueux_perdus'])} passage défectueux perdu; "
          f"{len(rapport['conformes_perdus'])} passage conforme perdu) -> {fichier_rapport}")


if __name__ == "__main__":
    main()
