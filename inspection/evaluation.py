"""Évaluation par passage à partir des détections brutes de scripts/inferer_passages.py. Aucun GPU.

Règle de base : le seuil est choisi sur la VALIDATION seulement, puis appliqué tel quel au test. Tout ce qui est
compté ici l'est en nombres entiers d'abord (pièces, vues, images) : avec 20 pièces défectueuses et 5 bonnes
pièces de test, un pourcentage seul ne veut rien dire.
"""
import gzip
import json
from pathlib import Path

from .chaine import resumer_latences, scores_par_passage
from .chemins import RESULTATS
from .conveyorad import groupe_physique
from .metriques import agreger_suivi, metriques_suivi_vue
from .passage import (INFINI, NOK, NON_CONCLUANT, OK, auroc, choisir_seuil, fusionner_cameras,
                      intervalle_bootstrap_auroc, metriques_passages, verdict_piece)
from .suiveur import matrice_iou

CADENCE = 15                                # images par seconde et par caméra dans ConveyorAD
NB_CAMERAS = 3
BUDGET_MS = 1000 / (CADENCE * NB_CAMERAS)   # temps par image pour suivre 3 caméras avec un seul GPU, en série
SANS_ANNOTATION = "aucun défaut annoté"


def charger_brut(decoupage, partition, suffixe="", racine=RESULTATS):
    """Relit resultats/<découpage>/brut/<partition><suffixe>.json.gz -> {"meta": ..., "vues": [...]}."""
    chemin = Path(racine) / decoupage / "brut" / f"{partition}{suffixe}.json.gz"
    with gzip.open(chemin, "rt", encoding="utf-8") as f:
        return json.load(f)


def verite_passages(vues):
    return {v["cle"]: v["etiquette"] for v in vues}


def filtrer_cameras(vues, cameras):
    return vues if not cameras else [v for v in vues if v["camera"] in cameras]


def decider(scores, seuil, regle="max", cameras_requises=NB_CAMERAS):
    """{clé: {caméra: score}} -> {clé: verdict}."""
    return {cle: verdict_piece(s, seuil, cameras_requises, regle) for cle, s in scores.items()}


def evaluer_scores(scores_val, verite_val, scores_test, verite_test, regle="max", cameras_requises=NB_CAMERAS,
                   seuil=None):
    """Même chose qu'`evaluer`, à partir de scores par caméra déjà calculés ({clé: {caméra: score ou None}})."""
    if seuil is None:
        choix = choisir_seuil({c: fusionner_cameras(s, regle) for c, s in scores_val.items()}, verite_val)
    else:
        choix = {"seuil": seuil, "impose": True}
    verdicts_val = decider(scores_val, choix["seuil"], regle, cameras_requises)
    verdicts_test = decider(scores_test, choix["seuil"], regle, cameras_requises)
    return {"seuil": choix, "regle": regle,
            "validation": metriques_passages(verdicts_val, verite_val),
            "test": metriques_passages(verdicts_test, verite_test),
            "verdicts_val": verdicts_val, "verdicts_test": verdicts_test}


def evaluer(vues_val, vues_test, cameras=None, regle="max", seuil=None, **options):
    """Seuil choisi sur la validation -> verdicts et métriques du test.

    cameras : sous-ensemble de caméras (ablation); une pièce n'est alors déclarée OK que si TOUTES les caméras
    gardées l'ont vue. options : celles de chaine.analyser_vue (suiveur, k, min_images...)."""
    vues_val, vues_test = filtrer_cameras(vues_val, cameras), filtrer_cameras(vues_test, cameras)
    requises = len({v["camera"] for v in vues_test})
    scores_val, details_val = scores_par_passage(vues_val, **options)
    scores_test, details_test = scores_par_passage(vues_test, **options)
    r = evaluer_scores(scores_val, verite_passages(vues_val), scores_test, verite_passages(vues_test), regle,
                       requises, seuil)
    r.update(cameras=sorted({v["camera"] for v in vues_test}), scores_val=scores_val, details_val=details_val,
             scores_test=scores_test, details_test=details_test)
    return r


def resume_court(r):
    """Les chiffres d'une variante (ablation, suiveur, pli) : seuil, puis comptes sur le test."""
    t = r["test"]
    return {"seuil": round(r["seuil"]["seuil"], 4),
            "ok_validation_rejetees": r["validation"]["bonnes_pieces_rejetees"],
            "nok": t["nok"], "nok_detectees": t["matrice_confusion"][NOK][NOK],
            "nok_acceptees": t["pieces_defectueuses_acceptees"], "nok_non_concluantes": t["matrice_confusion"][NOK][NON_CONCLUANT],
            "ok": t["ok"], "ok_acceptees": t["matrice_confusion"][OK][OK], "ok_rejetees": t["bonnes_pieces_rejetees"],
            "ok_non_concluantes": t["matrice_confusion"][OK][NON_CONCLUANT], "auroc": t["auroc"]}


def _arrondi(x, chiffres=4):
    return None if x is None else round(x, chiffres)


def lignes_passages(vues, verdicts, scores, details, noms_defaut=None):
    """Une ligne par passage : vérité, verdict, score de chaque caméra, condition, pièce, type de défaut."""
    par_cle = {}
    for v in vues:
        par_cle.setdefault(v["cle"], []).append(v)
    lignes = []
    for cle in sorted(par_cle):
        vs, r = par_cle[cle], verdicts[cle]
        decisive = r["camera_decisive"]
        classe = details[(cle, decisive)]["classe_votee"] if decisive else None
        nomme = r["verdict"] == NOK and classe is not None and noms_defaut and len(noms_defaut) > 1
        lignes.append({
            "cle": cle, "verite": vs[0]["etiquette"], "verdict": r["verdict"], "score": _arrondi(r["score"]),
            "scores_cameras": {cam: _arrondi(s) for cam, s in sorted(scores[cle].items())},
            "camera_decisive": decisive, "cameras_concluantes": r["cameras_concluantes"],
            "condition": vs[0]["condition"], "piece": vs[0]["piece"],
            "groupe": groupe_physique(cle) if vs[0]["etiquette"] == NOK else "-",
            "types_defaut": sorted({t for v in vs for t in v["types_defaut"]}),
            "cameras_avec_defaut_annote": sorted(v["camera"] for v in vs
                                                 if any(img["defauts_reels"] for img in v["images"])),
            "type_predit": noms_defaut[classe] if nomme else None})
    return lignes


def ventiler(lignes, champ):
    """Compte les verdicts par valeur de `champ` (« condition », « groupe », « types_defaut »)."""
    table = {}
    for ligne in lignes:
        valeurs = ligne[champ] if isinstance(ligne[champ], list) else [ligne[champ]]
        if champ == "types_defaut" and ligne["verite"] == OK:
            continue
        for valeur in valeurs or [SANS_ANNOTATION]:
            t = table.setdefault(valeur, {"nok": 0, "nok_detectees": 0, "nok_acceptees": 0, "nok_non_concluantes": 0,
                                          "ok": 0, "ok_acceptees": 0, "ok_rejetees": 0, "ok_non_concluantes": 0})
            prefixe = "nok" if ligne["verite"] == NOK else "ok"
            t[prefixe] += 1
            if ligne["verdict"] == NON_CONCLUANT:
                t[f"{prefixe}_non_concluantes"] += 1
            elif ligne["verdict"] == NOK:
                t["nok_detectees" if prefixe == "nok" else "ok_rejetees"] += 1
            else:
                t[f"{prefixe}_acceptees"] += 1
    return dict(sorted(table.items()))


def matrice_par_type(lignes, noms_defaut, noms_reels):
    """Matrice de confusion par pièce, avec le type du défaut : {type réel: {verdict ou type prédit: nombre}}.

    noms_reels : {nom du jeu de données: nom de la classe du modèle}. Colonnes : OK, les types du modèle,
    « defaut » si le modèle n'a qu'une classe, NON_CONCLUANT."""
    colonnes = [OK] + (list(noms_defaut) if len(noms_defaut) > 1 else ["defaut"]) + [NON_CONCLUANT]
    matrice = {}
    for ligne in lignes:
        if ligne["verite"] == OK:
            reel = OK
        else:
            reel = noms_reels.get(ligne["types_defaut"][0]) if ligne["types_defaut"] else SANS_ANNOTATION
        if ligne["verdict"] == NOK:
            predit = ligne["type_predit"] or "defaut"
        else:
            predit = ligne["verdict"]
        matrice.setdefault(reel, {c: 0 for c in colonnes})[predit] += 1
    return matrice


def metriques_vues(vues, details, seuil):
    """Niveau vue (une caméra d'un passage). Positive = la vue montre au moins un défaut annoté.

    Une vue non concluante (pièce pas assez suivie) est classée comme la plus suspecte."""
    y, s = [], []
    compte = {"vues": 0, "avec_defaut_annote": 0, "non_concluantes": 0,
              "defaut_annote_et_signale": 0, "defaut_annote_non_signale": 0,
              "sans_defaut_annote": 0, "sans_defaut_mais_signalee": 0}
    for v in vues:
        score = details[(v["cle"], v["camera"])]["score"]
        visible = any(img["defauts_reels"] for img in v["images"])
        signalee = score is None or score >= seuil
        compte["vues"] += 1
        compte["non_concluantes"] += score is None
        if visible:
            compte["avec_defaut_annote"] += 1
            compte["defaut_annote_et_signale" if signalee else "defaut_annote_non_signale"] += 1
        else:
            compte["sans_defaut_annote"] += 1
            compte["sans_defaut_mais_signalee"] += signalee
        y.append(int(visible))
        s.append(INFINI if score is None else score)
    a = auroc(s, y)
    compte["auroc"] = _arrondi(a, 3)
    compte["auroc_ic95"] = None if a is None else intervalle_bootstrap_auroc(s, y)
    return compte


def _touche(boite, reelles, iou_min=0.1):
    """Vrai si la boîte prédite recouvre un défaut annoté (IoU >= iou_min) ou si son centre tombe dedans."""
    cx, cy = (boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2
    for r in reelles:
        if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]:
            return True
    return bool(len(reelles)) and float(matrice_iou([boite], [r[:4] for r in reelles]).max()) >= iou_min


def metriques_images(vues, details, seuil):
    """Niveau image : la confiance de défaut sépare-t-elle les images qui montrent un défaut annoté des autres?
    Et le défaut le plus confiant est-il au bon endroit (localisation)?"""
    y, s = [], []
    loc = {"images_avec_defaut_annote": 0, "piece_suivie": 0, "defaut_signale": 0, "defaut_signale_au_bon_endroit": 0}
    for v in vues:
        a = details[(v["cle"], v["camera"])]
        suivi = {n: (conf, defaut) for n, conf, defaut in zip(a["images_suivies"], a["confiances"], a["defauts_suivis"])}
        for img in v["images"]:
            conf, defaut = suivi.get(img["n"], (0.0, None))
            y.append(int(bool(img["defauts_reels"])))
            s.append(conf)
            if img["defauts_reels"]:
                loc["images_avec_defaut_annote"] += 1
                loc["piece_suivie"] += img["n"] in suivi
                if defaut is not None and conf >= seuil:
                    loc["defaut_signale"] += 1
                    loc["defaut_signale_au_bon_endroit"] += _touche(defaut["boite"], img["defauts_reels"])
    a = auroc(s, y)
    return {"images": len(y), "avec_defaut_annote": sum(y), "auroc": _arrondi(a, 3), "localisation": loc}


def metriques_suivi(vues, details):
    """Suivi de la pièce par vue (une pièce réelle par vue), au total, par condition et par caméra."""
    par_vue = []
    for v in vues:
        reelles = {img["n"]: img["objet_reel"] for img in v["images"] if img["objet_reel"]}
        if reelles:
            par_vue.append((v, metriques_suivi_vue(details[(v["cle"], v["camera"])]["pistes"], reelles)))

    def groupe(champ):
        valeurs = sorted({v[champ] for v, _ in par_vue})
        return {val: agreger_suivi([m for v, m in par_vue if v[champ] == val]) for val in valeurs}

    return {"ensemble": agreger_suivi([m for _, m in par_vue]), "par_condition": groupe("condition"),
            "par_camera": groupe("camera")}


def courbe_seuil(lignes, pas=0.01):
    """Pour chaque seuil possible : pièces défectueuses acceptées et bonnes pièces rejetées sur ces passages.
    Sert à LIRE le compromis, pas à choisir le seuil (il vient de la validation)."""
    points = []
    notees = [l for l in lignes if l["score"] is not None]
    for i in range(int(1 / pas) + 1):
        t = round(i * pas, 4)
        points.append({"seuil": t,
                       "nok_acceptees": sum(l["verite"] == NOK and l["score"] < t for l in notees),
                       "ok_rejetees": sum(l["verite"] == OK and l["score"] >= t for l in notees)})
    return points


def latence(vues):
    """Latence par image et comparaison au budget de cadence (3 caméras à 15 images/s sur un seul GPU)."""
    resume = resumer_latences(vues)
    if resume is None:
        return None
    resume["budget_ms_par_image"] = round(BUDGET_MS, 1)
    resume["tient_le_budget_p95"] = resume["chaine_sans_lecture"]["p95"] <= BUDGET_MS
    resume["images_par_seconde_mediane"] = round(1000 / resume["chaine_sans_lecture"]["mediane"], 1)
    return resume
