"""Branche d'anomalies : le protocole de l'expérience (configs/branche_anomalies.toml), écrit avant toute mesure,
puis ce qui mène des images notées aux verdicts et à la conclusion.

La première partie dit quels passages servent à quoi et comment les mesures sont lues. Elle est entrée dans le dépôt
avec le protocole, avant le code qui mesure, pour qu'il soit vérifiable (tests/test_branche_anomalies.py) avant
qu'un résultat existe. La seconde ne dépend ni du réseau ni des images : des vues déjà notées aux verdicts, avec les
règles de la chaîne, puis la grille de lecture. La description des images et la banque sont dans anomalie.py; la
commande qui mesure est scripts/branche_anomalies.py."""
import json
import tomllib
from pathlib import Path

from .chemins import RACINE, fichier_decoupage
from . import passage
from .conveyorad import decomposer_cle, groupe_physique
from .passage import NOK, NON_CONCLUANT, OK, fusionner_cameras, score_vue, verdict_piece

PROTOCOLE = RACINE / "configs" / "branche_anomalies.toml"
N_INTERCEPTE_PAS, VOIT, PARTAGE = "n_intercepte_pas", "voit_la_marque", "partage"


def charger_protocole(fichier=PROTOCOLE):
    return tomllib.loads(Path(fichier).read_text())


def lire_decoupage(nom):
    return json.loads(fichier_decoupage(nom).read_text())


def passages_de_la_banque(protocole, decoupage):
    """Les passages que la branche apprend dans un découpage : la partition et l'étiquette du protocole, rien d'autre."""
    regle = protocole["banque"]
    return [cle for cle in decoupage["splits"][regle["partition"]] if decomposer_cle(cle)["etiquette"] == regle["etiquette"]]


def passages_de_la_piece(protocole, decoupage, partition="test"):
    """Les passages de la pièce que l'expérience vise (les numéros 7 et 8 sont le même connecteur)."""
    piece = protocole["controles"]["piece"]
    return [cle for cle in decoupage["splits"][partition]
            if decomposer_cle(cle)["etiquette"] == NOK and groupe_physique(cle) == piece]


def conformes_jamais_vus(pli):
    """Les passages conformes de test d'un pli : leur connecteur n'est ni dans l'entraînement ni dans la validation."""
    connecteur, ecartes = pli["cv"]["ok_connectors"], set(pli["cv"]["test_connectors"])
    return [cle for cle in pli["splits"]["test"] if connecteur.get(cle) in ecartes]


def conclure(protocole, interceptes, conformes_du_test_rejetees, conformes_jamais_vues_rejetees, part_sur_l_encre):
    """La grille de lecture du protocole, appliquée telle quelle aux quatre mesures de l'analyse principale.

    interceptes : passages de la pièce visée rejetés sur le test; conformes_du_test_rejetees : passages conformes du
    test rejetés par la branche; conformes_jamais_vues_rejetees : passages conformes jamais vus rejetés dans les
    plis; part_sur_l_encre : sur le test, part des images qui font le score de la pièce visée (les 3 plus suspectes
    de la caméra décisive de chaque passage) dont la zone la plus anormale touche l'encre; None si aucune image
    n'a pu être lue. Renvoie la conclusion et, si elle est partagée, les conditions qui manquent."""
    grille = protocole["lecture"]
    if interceptes <= grille["n_intercepte_pas_au_plus"]:
        return {"conclusion": N_INTERCEPTE_PAS, "manque": []}
    manque = []
    if interceptes < grille["voit_au_moins"]:
        manque.append("passages interceptés")
    if conformes_du_test_rejetees > grille["conformes_du_test_rejetees_au_plus"]:
        manque.append("pièces conformes du test rejetées")
    if conformes_jamais_vues_rejetees > grille["conformes_jamais_vues_rejetees_au_plus"]:
        manque.append("pièces conformes jamais vues rejetées")
    if part_sur_l_encre is None or part_sur_l_encre < grille["part_des_images_sur_l_encre_au_moins"]:
        manque.append("zone la plus anormale sur l'encre")
    return {"conclusion": PARTAGE if manque else VOIT, "manque": manque}


# ---------------------------------------------------------------- des images notées aux verdicts
# Ce qui suit ne dépend ni du réseau ni des images : des vues déjà notées (une note par image suivie) aux verdicts,
# avec les règles de la chaîne. Une vue : {"cle", "camera", "etiquette", "condition", "piece", "partition",
# "images": [{"n", "score", "zone", "rectangle", "encre": {"visible", "touche", "auroc"} ou None}]}.
PRINCIPALE, SECONDAIRE = "principale", "secondaire"
CONFORMES = "conformes"
COMPTE = {NOK: "rejetes", OK: "acceptes", NON_CONCLUANT: "non_concluants"}


def groupe_du_passage(cle):
    """La pièce physique d'un passage défectueux, ou « conformes »."""
    return groupe_physique(cle) if decomposer_cle(cle)["etiquette"] == NOK else CONFORMES


def score_de_la_vue(protocole, analyse, scores):
    """Score d'une caméra. Analyse principale : la règle de la chaîne. Analyse secondaire : la moyenne de toutes
    les images. Dans les deux cas, None si la pièce a été suivie sur trop peu d'images."""
    regle = protocole["score"]
    if analyse == PRINCIPALE:
        return score_vue(scores, k=regle["images_retenues"], min_images=regle["images_minimum"])
    return sum(scores) / len(scores) if len(scores) >= max(1, regle["images_minimum"]) else None


def regle_des_cameras(protocole, analyse):
    return protocole["score"]["cameras"] if analyse == PRINCIPALE else protocole[SECONDAIRE]["cameras"]


def juger(protocole, vues, analyse=PRINCIPALE):
    """Le seuil, choisi sur la validation par la règle de la chaîne, puis le verdict de chaque passage."""
    regle, requises = regle_des_cameras(protocole, analyse), protocole["score"]["cameras_requises"]
    scores = {}
    for vue in vues:
        notes = [image["score"] for image in vue["images"]]
        scores.setdefault(vue["partition"], {}).setdefault(vue["cle"], {})[vue["camera"]] = score_de_la_vue(
            protocole, analyse, notes)
    validation = scores.get(protocole["seuil"]["partition"], {})
    seuil = getattr(passage, protocole["seuil"]["regle"])(
        {cle: fusionner_cameras(par_camera, regle) for cle, par_camera in validation.items()},
        {cle: decomposer_cle(cle)["etiquette"] for cle in validation})
    resultat = {"seuil": seuil}
    for partition, passages in sorted(scores.items()):
        resultat[f"passages_{partition}"] = [
            {"cle": cle, "verite": decomposer_cle(cle)["etiquette"],
             **verdict_piece(par_camera, seuil["seuil"], cameras_requises=requises, regle=regle),
             "scores_cameras": par_camera, "condition": decomposer_cle(cle)["condition"],
             "piece": decomposer_cle(cle)["piece"], "groupe": groupe_du_passage(cle)}
            for cle, par_camera in sorted(passages.items())]
    resultat["bilan"] = bilan(resultat.get("passages_test", []))
    return resultat


def bilan(passages):
    """Par pièce physique (et pour les pièces conformes) : passages, rejetés, acceptés, non concluants."""
    groupes = {}
    for p in passages:
        groupe = groupes.setdefault(p["groupe"], {"passages": 0, "rejetes": 0, "acceptes": 0, "non_concluants": 0})
        groupe["passages"] += 1
        groupe[COMPTE[p["verdict"]]] += 1
    return dict(sorted(groupes.items()))


def images_qui_font_le_score(protocole, vue):
    """Les images les plus suspectes d'une vue, celles dont la moyenne fait son score dans l'analyse principale."""
    return sorted(vue["images"], key=lambda image: -image["score"])[:protocole["score"]["images_retenues"]]


def mesure_de_l_encre(protocole, passages_test, vues):
    """Contrôle b du protocole, sur le test : pour chaque passage de la pièce visée, les images qui font le score
    (caméra décisive) et si leur zone la plus anormale touche l'encre; et, pour toutes les images où de l'encre
    est visible, l'AUROC des pixels dans l'image, par caméra."""
    piece = protocole["controles"]["piece"]
    par_vue = {(v["cle"], v["camera"]): v for v in vues if v["partition"] == "test"}
    passages, sur_l_encre, total = [], 0, 0
    for p in passages_test:
        if p["groupe"] != piece:
            continue
        vue = par_vue.get((p["cle"], p["camera_decisive"]))
        images = [{"n": image["n"], "score": image["score"], "rectangle": image["rectangle"],
                   "encre_visible": bool(image["encre"] and image["encre"]["visible"]),
                   "sur_l_encre": bool(image["encre"] and image["encre"]["touche"])}
                  for image in (images_qui_font_le_score(protocole, vue) if vue else [])]
        sur_l_encre += sum(image["sur_l_encre"] for image in images)
        total += len(images)
        passages.append({"cle": p["cle"], "piece": p["piece"], "condition": p["condition"], "verdict": p["verdict"],
                         "camera_decisive": p["camera_decisive"], "images": images})
    aurocs = {}
    for (cle, camera), vue in sorted(par_vue.items()):
        if groupe_du_passage(cle) == piece:
            aurocs.setdefault(camera, []).extend(image["encre"]["auroc"] for image in vue["images"]
                                                 if image["encre"] and image["encre"]["auroc"] is not None)
    return {"passages": passages, "images": total, "sur_l_encre": sur_l_encre,
            "part_sur_l_encre": sur_l_encre / total if total else None,
            "auroc_des_pixels": {camera: {"images": len(valeurs), "mediane": mediane(valeurs)}
                                 for camera, valeurs in aurocs.items()}}


def mediane(valeurs):
    triees = sorted(valeurs)
    if not triees:
        return None
    milieu = len(triees) // 2
    return triees[milieu] if len(triees) % 2 else (triees[milieu - 1] + triees[milieu]) / 2


def resumer(protocole, base, plis):
    """Les quatre mesures de la grille de lecture et la conclusion, à partir des mesures du découpage de base et
    de celles des plis ({nom: mesures}). Sans tous les plis du protocole, pas de conclusion : la grille ne se lit
    pas à moitié."""
    piece, noms = protocole["controles"]["piece"], protocole["branche"]["plis"]
    resume = {}
    for analyse in (PRINCIPALE, SECONDAIRE):
        test = base[analyse]["bilan"]
        mesures = {"interceptes": test.get(piece, {}).get("rejetes", 0), "passages_de_la_piece": test.get(piece, {}).get("passages", 0),
                   "conformes_du_test_rejetees": test.get(CONFORMES, {}).get("rejetes", 0),
                   "conformes_du_test": test.get(CONFORMES, {}).get("passages", 0),
                   "part_sur_l_encre": base["encre"]["part_sur_l_encre"] if analyse == PRINCIPALE else None,
                   "plis": {nom: {"conformes_jamais_vus": plis[nom][analyse]["bilan"].get(CONFORMES, {}).get("passages", 0),
                                  "conformes_jamais_vus_rejetes": plis[nom][analyse]["bilan"].get(CONFORMES, {}).get("rejetes", 0),
                                  "piece_rejetee": plis[nom][analyse]["bilan"].get(piece, {}).get("rejetes", 0),
                                  "passages_de_la_piece": plis[nom][analyse]["bilan"].get(piece, {}).get("passages", 0)}
                            for nom in noms if nom in plis}}
        complet = all(nom in plis for nom in noms)
        mesures["conformes_jamais_vus"] = sum(p["conformes_jamais_vus"] for p in mesures["plis"].values())
        mesures["conformes_jamais_vues_rejetees"] = (sum(p["conformes_jamais_vus_rejetes"] for p in mesures["plis"].values())
                                                     if complet else None)
        if analyse == PRINCIPALE:                 # la grille ne se lit que sur l'analyse principale
            mesures.update(conclure(protocole, mesures["interceptes"], mesures["conformes_du_test_rejetees"],
                                    mesures["conformes_jamais_vues_rejetees"], mesures["part_sur_l_encre"])
                           if complet else {"conclusion": None, "manque": ["plis non mesurés : " + ", ".join(
                               nom for nom in noms if nom not in plis)]})
        resume[analyse] = mesures
    return resume


def resumer_dans_l_ordre(protocole, base, plis):
    """Comme `resumer`, pour un protocole qui fixe l'ordre des mesures (section « ordre ») : le découpage principal
    d'abord, les plis seulement s'ils peuvent encore changer la lecture.

    Tous les plis mesurés : la grille se lit en entier. Sinon, la grille est lue sans eux, en leur supposant le
    meilleur résultat possible : si la lecture n'est pas « voit la marque » même ainsi, aucun résultat des plis ne
    peut la changer, et elle est rendue telle quelle, le contrôle des pièces conformes jamais vues étant dit non
    mesuré. Si elle l'est, les trois conditions lisibles sur le découpage principal sont remplies : ce sont les
    plis qui décident, et il n'y a pas encore de conclusion."""
    resume = resumer(protocole, base, plis)
    principale = resume[PRINCIPALE]
    if principale["conclusion"] is not None:
        principale.update(plis_mesures=True, plis_a_mesurer=False)
        return resume
    sans_les_plis = conclure(protocole, principale["interceptes"], principale["conformes_du_test_rejetees"], 0,
                             principale["part_sur_l_encre"])
    if sans_les_plis["conclusion"] == VOIT:
        principale.update(plis_mesures=False, plis_a_mesurer=True)
    else:
        principale.update(sans_les_plis, plis_mesures=False, plis_a_mesurer=False, raison=protocole["ordre"]["sinon"])
    return resume
