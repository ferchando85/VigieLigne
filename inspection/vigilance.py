"""Vigilance du modèle en service : ce qu'une ligne peut mesurer, par fenêtre de pièces.

Sans étiquette (tout de suite, sur chaque fenêtre), comparé à une référence fixe :
  - l'entrée     : luminosité, contraste et netteté de chaque image;
  - la géométrie : taille et position de la boîte de la pièce suivie;
  - les sorties  : confiance de la pièce (étape 1), confiance du défaut (étape 2), score de la pièce;
  - les verdicts : part de pièces NOK, part de pièces non concluantes;
  - le service   : latence de la chaîne par image.
Avec étiquettes tardives (quand l'inspecteur a confirmé ou corrigé le verdict) : part de pièces défectueuses
acceptées et part de bonnes pièces rejetées, sur une fenêtre mobile de pièces étiquetées.

Ce module ne lit jamais la vérité terrain pour les mesures sans étiquette : mesurer_piece ne reçoit que les
détections brutes, les temps et les statistiques d'image d'un passage.
"""
import re
from collections import Counter

import numpy as np

from .chaine import analyser_vue
from .conveyorad import HAUTEUR_NATIVE, LARGEUR_NATIVE
from .derive import (ALARME, AVERTISSEMENT, HAUSSE, INCONNU, bornes_des_classes, comparer_distribution,
                     comparer_echantillon, comparer_proportion, effectifs, pire)
from .passage import NOK, NON_CONCLUANT, OK, verdict_piece

RODAGE = "rodage"                     # « méthode » d'un signal qui n'est comparé à rien : la référence se constitue
# signaux par image (comparés par PSI), rangés par famille
FAMILLES = {"entree": ("luminosite", "contraste", "nettete"),
            "geometrie": ("aire_boite", "centre_x", "centre_y"),
            "sorties": ("confiance_piece", "confiance_defaut"),
            "service": ("latence_ms",)}
SIGNAUX_IMAGE = tuple(nom for famille in FAMILLES.values() for nom in famille)
SCORE_PIECE, PART_NOK, PART_NON_CONCLUANT = "score_piece", "part_nok", "part_non_concluant"
NOK_ACCEPTEES, OK_REJETEES = "nok_acceptees", "ok_rejetees"
# une « dérive forte » : un de ces signaux en alarme (la latence et la part de NOK sont suivies à part)
SIGNAUX_DE_DERIVE = (*FAMILLES["entree"], *FAMILLES["geometrie"], *FAMILLES["sorties"], SCORE_PIECE)
LIBELLES_SIGNAL = {
    "luminosite": "luminosité", "contraste": "contraste", "nettete": "netteté", "aire_boite": "taille de la boîte",
    "centre_x": "position horizontale de la boîte", "centre_y": "position verticale de la boîte",
    "confiance_piece": "confiance de la pièce (étape 1)", "confiance_defaut": "confiance du défaut (étape 2)",
    "latence_ms": "latence par image", SCORE_PIECE: "score de la pièce", PART_NOK: "part de pièces NOK",
    PART_NON_CONCLUANT: "part de pièces non concluantes", NOK_ACCEPTEES: "pièces défectueuses acceptées",
    OK_REJETEES: "bonnes pièces rejetées"}
_NOMS_DE_SIGNAL = re.compile(r"\b(" + "|".join(sorted(LIBELLES_SIGNAL, key=len, reverse=True)) + r")\b")


def lisible(texte):
    """Un motif du journal avec les noms de signaux écrits en clair (« nettete » -> « netteté »)."""
    return _NOMS_DE_SIGNAL.sub(lambda trouve: LIBELLES_SIGNAL[trouve.group(1)], texte)


def mesurer_piece(vues, seuil, k=3, min_images=5, cameras_requises=3, **options):
    """Les vues d'un passage (une par caméra) -> verdict de la pièce et signaux par image.

    Mêmes règles que l'évaluation : suiveur IoU, moyenne des k images les plus suspectes, maximum des caméras.
    options : les réglages d'une autre version de la chaîne (chaine.reglages_de_la_version), aucun pour la première."""
    scores, suivies = {}, {}
    signaux = {nom: [] for nom in SIGNAUX_IMAGE}
    for vue in vues:
        analyse = analyser_vue(vue, k=k, min_images=min_images, **options)
        scores[vue["camera"]], suivies[vue["camera"]] = analyse["score"], len(analyse["images_suivies"])
        boites = dict(zip(analyse["images_suivies"], analyse["boites_suivies"]))
        confiances = dict(zip(analyse["images_suivies"], analyse["confiances"]))
        for image in vue["images"]:
            for nom in FAMILLES["entree"]:
                signaux[nom].append(image["stats"][nom])
            signaux["latence_ms"].append(round(sum(image["ms"].get(c, 0.0) for c in ("etape1", "recadrage", "etape2")), 2))
            signaux["confiance_piece"].append(max((d["conf"] for d in image["detections"]), default=0.0))
            if image["n"] in boites:
                x0, y0, x1, y1 = boites[image["n"]]
                signaux["aire_boite"].append(round((x1 - x0) * (y1 - y0) / (LARGEUR_NATIVE * HAUTEUR_NATIVE), 5))
                signaux["centre_x"].append(round((x0 + x1) / 2 / LARGEUR_NATIVE, 4))
                signaux["centre_y"].append(round((y0 + y1) / 2 / HAUTEUR_NATIVE, 4))
                signaux["confiance_defaut"].append(confiances[image["n"]])
    v = verdict_piece(scores, seuil, cameras_requises)
    return {"verdict": v["verdict"], "score": None if v["score"] is None else round(v["score"], 4),
            "scores": {c: (None if s is None else round(s, 4)) for c, s in sorted(scores.items())},
            "camera_decisive": v["camera_decisive"], "images": sum(len(vue["images"]) for vue in vues),
            "images_recues": {vue["camera"]: len(vue["images"]) for vue in vues}, "images_suivies": suivies,
            "signaux": signaux}


def _rassembler(pieces):
    signaux = {nom: np.array([x for p in pieces for x in p["signaux"][nom]], dtype=float) for nom in SIGNAUX_IMAGE}
    scores = [p["score"] for p in pieces if p["score"] is not None]
    return signaux, scores, Counter(p["verdict"] for p in pieces)


class Reference:
    """La période de rodage, figée : pour chaque signal, les classes et leur répartition; les scores des pièces;
    les verdicts; et, quand les étiquettes de cette période sont arrivées, les comptes de pièces mal jugées."""

    def __init__(self, pieces, classes=10):
        signaux, self.scores, self.verdicts = _rassembler(pieces)
        self.pieces, self.images = len(pieces), int(sum(p["images"] for p in pieces))
        self.bornes = {nom: bornes_des_classes(valeurs, classes) for nom, valeurs in signaux.items()}
        self.effectifs = {nom: effectifs(valeurs, self.bornes[nom]) for nom, valeurs in signaux.items()}
        self.medianes = {nom: round(float(np.median(valeurs)), 4) for nom, valeurs in signaux.items()}
        self.etiquettes = None

    def resume(self):
        return {"pieces": self.pieces, "images": self.images, "verdicts": dict(self.verdicts),
                "medianes": self.medianes, "classes": {nom: len(b) + 1 for nom, b in self.bornes.items()},
                "etiquettes": self.etiquettes}


def mesurer_fenetre(pieces, reference, niveaux):
    """Signaux sans étiquette d'une fenêtre de pièces, chacun comparé à la référence : {signal: comparaison}."""
    signaux, scores, verdicts = _rassembler(pieces)
    mesures = {nom: {**comparer_distribution(reference.effectifs[nom], reference.bornes[nom], signaux[nom], niveaux),
                     "mediane": round(float(np.median(signaux[nom])), 4) if len(signaux[nom]) else None}
               for nom in SIGNAUX_IMAGE}
    mesures[SCORE_PIECE] = comparer_echantillon(reference.scores, scores, niveaux)
    mesures[PART_NOK] = comparer_proportion(reference.verdicts[NOK], reference.pieces, verdicts[NOK], len(pieces), niveaux)
    mesures[PART_NON_CONCLUANT] = comparer_proportion(reference.verdicts[NON_CONCLUANT], reference.pieces,
                                                      verdicts[NON_CONCLUANT], len(pieces), niveaux, sens=HAUSSE)
    return mesures


def signaux_en_rodage(pieces):
    """Les signaux sans étiquette d'une fenêtre jugée pendant qu'une nouvelle référence se constitue : ils ne sont
    comparés à rien. Chaque signal est noté « rodage », sans valeur d'écart et avec un niveau inconnu; la médiane
    des signaux d'image reste notée, pour les graphiques."""
    signaux, scores, _ = _rassembler(pieces)
    mesures = {nom: {"methode": RODAGE, "valeur": None, "mesures": len(signaux[nom]), "niveau": INCONNU,
                     "mediane": round(float(np.median(signaux[nom])), 4) if len(signaux[nom]) else None}
               for nom in SIGNAUX_IMAGE}
    mesures[SCORE_PIECE] = {"methode": RODAGE, "valeur": None, "mesures": len(scores), "niveau": INCONNU}
    for nom in (PART_NOK, PART_NON_CONCLUANT):
        mesures[nom] = {"methode": RODAGE, "valeur": None, "mesures": len(pieces), "niveau": INCONNU}
    return mesures


def compter_etiquetees(paires):
    """paires : [(verdict du système, décision de l'inspecteur « OK » ou « NOK »)] -> comptes par pièce.
    Une pièce non concluante n'est pas acceptée : elle part au contrôle manuel."""
    nok, ok = [v for v, reel in paires if reel == NOK], [v for v, reel in paires if reel == OK]
    return {"pieces": len(paires), "nok": len(nok), NOK_ACCEPTEES: sum(v == OK for v in nok),
            "nok_non_concluantes": sum(v == NON_CONCLUANT for v in nok),
            "ok": len(ok), OK_REJETEES: sum(v == NOK for v in ok),
            "ok_non_concluantes": sum(v == NON_CONCLUANT for v in ok)}


def mesurer_etiquettes(comptes, reference, niveaux, minimum):
    """Mesures réelles d'une fenêtre mobile de pièces étiquetées, comparées à celles de la période de rodage.
    Seule une dégradation compte : plus de pièces défectueuses acceptées, plus de bonnes pièces rejetées."""
    assez = comptes["pieces"] >= minimum
    return {nom: comparer_proportion(reference[nom], reference[total], comptes[nom], comptes[total], niveaux,
                                     sens=HAUSSE, minimum=1 if assez else comptes[total] + 1)
            for nom, total in ((NOK_ACCEPTEES, "nok"), (OK_REJETEES, "ok"))}


def constater(signaux, etiquettes):
    """Résume une fenêtre pour la décision : y a-t-il une dérive forte, un saut de « non concluant », une
    dégradation mesurée avec étiquettes, au moins un avertissement ?"""
    tous = {**signaux, **(etiquettes or {})}
    en_alarme = sorted(nom for nom, m in tous.items() if m["niveau"] == ALARME)
    en_avertissement = sorted(nom for nom, m in tous.items() if m["niveau"] == AVERTISSEMENT)
    return {"derive_forte": any(nom in en_alarme for nom in SIGNAUX_DE_DERIVE),
            "saut_non_concluant": PART_NON_CONCLUANT in en_alarme,
            "etiquettes_en_alarme": any(nom in en_alarme for nom in (NOK_ACCEPTEES, OK_REJETEES)),
            "avertissement": bool(en_alarme or en_avertissement),
            "en_alarme": en_alarme, "en_avertissement": en_avertissement,
            "niveau": pire(m["niveau"] for m in tous.values())}
