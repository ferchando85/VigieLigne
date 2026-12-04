"""Verdict par PIÈCE en combinant les images et les caméras (la question que se pose une inspection en ligne).

Une image d'une pièce défectueuse peut ne rien montrer : le défaut regarde une autre caméra, ou la pièce est floue.
Donc on ne décide pas sur une image :
  score d'une vue (caméra) = moyenne des k plus fortes confiances de défaut sur les images de la pièce suivie;
  score de la pièce        = maximum sur les caméras (une seule caméra qui voit le défaut suffit);
  verdict                  = NOK si le score atteint le seuil;
                             OK seulement si toutes les caméras attendues ont suivi la pièce assez longtemps;
                             NON CONCLUANT sinon : on ne déclare pas conforme ce qu'on n'a pas vu.
"""
import random

from .metriques import intervalle_wilson

OK, NOK, NON_CONCLUANT = "OK", "NOK", "NON_CONCLUANT"
INFINI = float("inf")


def score_vue(confiances, k=3, min_images=5):
    """confiances : pour chaque image où la pièce est suivie, la plus forte confiance de défaut (0 si aucun).

    Renvoie None si la pièce a été suivie sur moins de `min_images` images : la vue n'est pas concluante."""
    if len(confiances) < max(1, min_images):
        return None
    meilleures = sorted(confiances, reverse=True)[:k]
    return sum(meilleures) / k


def fusionner_cameras(scores_cameras, regle="max"):
    """{caméra: score ou None} -> score de la pièce (None si aucune caméra n'est concluante)."""
    vus = [s for s in scores_cameras.values() if s is not None]
    if not vus:
        return None
    return max(vus) if regle == "max" else sum(vus) / len(vus)


def verdict_piece(scores_cameras, seuil, cameras_requises=3, regle="max"):
    """Verdict d'une pièce à partir du score de chaque caméra.

    Un défaut vu par une caméra suffit pour NOK. Pour OK, il faut que `cameras_requises` caméras aient été
    concluantes : chacune regarde une face différente, et une face non vue n'est pas une face conforme."""
    concluantes = sorted(c for c, s in scores_cameras.items() if s is not None)
    score = fusionner_cameras(scores_cameras, regle)
    if score is not None and score >= seuil:
        verdict = NOK
    elif len(concluantes) >= cameras_requises:
        verdict = OK
    else:
        verdict = NON_CONCLUANT
    decisive = max(concluantes, key=lambda c: scores_cameras[c]) if concluantes else None
    return {"verdict": verdict, "score": score, "cameras_concluantes": concluantes, "camera_decisive": decisive}


def score_de_classement(verdict):
    """Score utilisé pour l'AUROC : une pièce non concluante est classée comme la plus suspecte."""
    if verdict["verdict"] == NON_CONCLUANT or verdict["score"] is None:
        return INFINI
    return verdict["score"]


def auroc(scores, etiquettes):
    """AUROC par rangs (etiquettes : 1 = défectueuse). Ex aequo comptés pour moitié."""
    positifs = [s for s, y in zip(scores, etiquettes) if y == 1]
    negatifs = [s for s, y in zip(scores, etiquettes) if y == 0]
    if not positifs or not negatifs:
        return None
    gains = sum((p > n) + 0.5 * (p == n) for p in positifs for n in negatifs)
    return gains / (len(positifs) * len(negatifs))


def intervalle_bootstrap_auroc(scores, etiquettes, tirages=2000, graine=0):
    """Intervalle à 95 % de l'AUROC en rééchantillonnant les PASSAGES (pas les images).

    Optimiste : les passages d'une même pièce physique ne sont pas indépendants, et il y a trop peu de pièces
    physiques pour les rééchantillonner."""
    alea, n, valeurs = random.Random(graine), len(scores), []
    for _ in range(tirages):
        tirage = [alea.randrange(n) for _ in range(n)]
        a = auroc([scores[i] for i in tirage], [etiquettes[i] for i in tirage])
        if a is not None:
            valeurs.append(a)
    if not valeurs:
        return None
    valeurs.sort()
    return [round(valeurs[int(0.025 * (len(valeurs) - 1))], 3), round(valeurs[int(0.975 * (len(valeurs) - 1))], 3)]


def choisir_seuil(scores, verite):
    """Seuil choisi sur la VALIDATION seulement, puis appliqué tel quel au test.

    Règle : ne laisser passer aucune pièce défectueuse de validation, et se placer à mi-chemin entre la pièce
    défectueuse la moins bien notée et la bonne pièce la mieux notée située en dessous (marge maximale).
    scores : {clé: score ou None}; verite : {clé: "OK"|"NOK"}. Les pièces sans score sont ignorées."""
    nok = [scores[c] for c in verite if verite[c] == NOK and scores.get(c) is not None]
    ok = [scores[c] for c in verite if verite[c] == OK and scores.get(c) is not None]
    if not nok:
        raise ValueError("la validation ne contient aucune pièce défectueuse notée : impossible de choisir un seuil")
    plus_basse_nok = min(nok)
    dessous = [s for s in ok if s < plus_basse_nok]
    borne = max(dessous) if dessous else 0.0
    return {"seuil": (plus_basse_nok + borne) / 2, "plus_basse_nok": plus_basse_nok, "plus_haute_ok_dessous": borne,
            "ok_au_dessus_du_seuil": sum(s >= (plus_basse_nok + borne) / 2 for s in ok),
            "passages_ok": len(ok), "passages_nok": len(nok)}


def metriques_passages(verdicts, verite):
    """verdicts : {clé: résultat de verdict_piece}; verite : {clé: "OK"|"NOK"}. Le défaut est la classe positive.

    Chiffre principal : les pièces défectueuses ACCEPTÉES (vérité NOK, verdict OK). Une pièce non concluante
    n'est pas acceptée : elle part en contrôle manuel, et elle est comptée à part."""
    cles = sorted(verite)
    matrice = {reel: {v: 0 for v in (OK, NOK, NON_CONCLUANT)} for reel in (OK, NOK)}
    for c in cles:
        matrice[verite[c]][verdicts[c]["verdict"]] += 1
    nb_nok, nb_ok = sum(matrice[NOK].values()), sum(matrice[OK].values())
    vp, fn, fp = matrice[NOK][NOK], matrice[NOK][OK], matrice[OK][NOK]
    interceptees = vp + matrice[NOK][NON_CONCLUANT]
    y = [1 if verite[c] == NOK else 0 for c in cles]
    s = [score_de_classement(verdicts[c]) for c in cles]
    a = auroc(s, y)
    return {
        "passages": len(cles), "nok": nb_nok, "ok": nb_ok,
        "matrice_confusion": matrice,              # {vérité: {verdict: nombre}}
        "pieces_defectueuses_acceptees": fn,
        "bonnes_pieces_rejetees": fp,
        "non_concluantes": matrice[OK][NON_CONCLUANT] + matrice[NOK][NON_CONCLUANT],
        "rappel_nok": round(vp / nb_nok, 3) if nb_nok else None,
        "rappel_nok_ic95": intervalle_wilson(vp, nb_nok),
        "interception_nok": round(interceptees / nb_nok, 3) if nb_nok else None,
        "precision_nok": round(vp / (vp + fp), 3) if vp + fp else None,
        "taux_rejet_ok": round(fp / nb_ok, 3) if nb_ok else None,
        "taux_rejet_ok_ic95": intervalle_wilson(fp, nb_ok),
        "auroc": None if a is None else round(a, 3),
        "auroc_ic95": None if a is None else intervalle_bootstrap_auroc(s, y),
    }
