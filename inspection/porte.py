"""Porte de qualité : un challenger ne devient champion que s'il fait au moins aussi bien que le champion sur les
MÊMES passages de validation, et s'il respecte le budget de latence. Sinon il est refusé, avec le motif.

Ce que la porte regarde, par pièce, sur la validation :
  - les pièces défectueuses acceptées, les bonnes pièces rejetées, les pièces non concluantes;
  - l'AUROC par pièce;
  - la marge de séparation : l'écart entre la pièce défectueuse la moins bien notée et la bonne pièce la mieux
    notée. Le seuil de chaque version est choisi sur cette même validation : aucune pièce défectueuse n'y est donc
    acceptée, par construction, et c'est la marge qui dit si le modèle sépare bien les deux familles.
Les latences comparées doivent venir de la même machine et des mêmes passages. Les seuils sont dans
configs/cycle_mlops.toml; ce module ne lit ni le test ni le flux de production.
"""
from .chaine import resumer_latences
from .evaluation import evaluer, verite_passages
from .passage import INFINI, NOK, OK


def decimales(nom):
    """Chiffres après la virgule d'un contrôle, les mêmes dans le motif d'un refus, dans les pages et dans le tableau
    de bord : une latence à 0,1 ms près, un AUROC à 0,01 près, une marge de séparation à 0,001 près."""
    return 1 if "latence" in nom else 2 if "AUROC" in nom else 3


def ecrire(nom, x):
    """La valeur ou la limite d'un contrôle, à la française; un compte de pièces reste un entier."""
    if x is None:
        return "non mesurable"
    return str(x) if isinstance(x, int) else f"{x:.{decimales(nom)}f}".replace(".", ",")


def mesurer_candidat(vues_validation, k=3, min_images=5, seuil=None, **options):
    """Les mesures d'une version sur la validation : seuil, marge, AUROC, pièces mal jugées, latence par image.
    seuil=None : choisi sur la validation par la règle du dépôt; sinon, le seuil que la version impose. Il est
    rendu tel quel, sans arrondi : c'est celui qui jugera les pièces du flux.
    Une version qui ne note aucune pièce défectueuse de validation n'a ni seuil ni marge : elle est mesurée quand
    même (toutes ses pièces sont non concluantes), et c'est la porte qui la refuse.
    options : les réglages d'une autre version de la chaîne (chaine.reglages_de_la_version), aucun pour la première."""
    try:
        r = evaluer(vues_validation, vues_validation, k=k, min_images=min_images, seuil=seuil, **options)
    except ValueError:
        r = evaluer(vues_validation, vues_validation, k=k, min_images=min_images, seuil=INFINI, **options)
    verite, scores = verite_passages(vues_validation), {c: v["score"] for c, v in r["verdicts_test"].items()}
    nok = [scores[c] for c in verite if verite[c] == NOK and scores[c] is not None]
    ok = [scores[c] for c in verite if verite[c] == OK and scores[c] is not None]
    t, latence = r["test"], resumer_latences(vues_validation)["chaine_sans_lecture"]
    choisi = r["seuil"]["seuil"]
    return {"passages": sorted(verite), "seuil": None if choisi == INFINI else choisi,
            "seuil_impose": seuil is not None, "marge": round(min(nok) - max(ok, default=0.0), 4) if nok else None,
            "auroc": t["auroc"], "nok_acceptees": t["pieces_defectueuses_acceptees"],
            "ok_rejetees": t["bonnes_pieces_rejetees"], "non_concluantes": t["non_concluantes"],
            "latence_mediane_ms": latence["mediane"], "latence_p95_ms": latence["p95"]}


def _controle(nom, valeur, limite, au_moins, regle):
    passe = valeur is not None and limite is not None and (valeur >= limite if au_moins else valeur <= limite)
    return {"nom": nom, "valeur": valeur, "limite": limite, "sens": "au moins" if au_moins else "au plus",
            "regle": regle, "passe": bool(passe)}


def juger(candidat, champion, reglages):
    """Le challenger passe-t-il la porte ? champion=None : premier champion, jugé sur des minimums absolus.
    Renvoie {"accepte", "controles": [...], "motifs": [raisons du refus]}."""
    budget = reglages["budget_latence_p95_ms"]
    if champion is None:
        minimums = reglages["premier_champion"]
        controles = [
            _controle("pièces défectueuses acceptées", candidat["nok_acceptees"], 0, False, "aucune sur la validation"),
            _controle("pièces non concluantes", candidat["non_concluantes"], 0, False, "aucune sur la validation"),
            _controle("AUROC par pièce", candidat["auroc"], minimums["auroc_minimal"], True, "minimum absolu"),
            _controle("marge de séparation", candidat["marge"], minimums["marge_minimale"], True, "minimum absolu")]
    else:
        if candidat["passages"] != champion["passages"]:
            return {"accepte": False, "controles": [],
                    "motifs": ["les deux versions n'ont pas été mesurées sur les mêmes passages de validation"]}
        controles = [
            _controle("pièces défectueuses acceptées", candidat["nok_acceptees"], champion["nok_acceptees"], False,
                      "pas plus que le champion"),
            _controle("bonnes pièces rejetées", candidat["ok_rejetees"], champion["ok_rejetees"], False,
                      "pas plus que le champion"),
            _controle("pièces non concluantes", candidat["non_concluantes"], champion["non_concluantes"], False,
                      "pas plus que le champion"),
            _controle("AUROC par pièce", candidat["auroc"], round(champion["auroc"] - reglages["tolerance_auroc"], 4), True,
                      "celui du champion, moins la tolérance"),
            _controle("marge de séparation", candidat["marge"], round(champion["marge"] - reglages["tolerance_marge"], 4),
                      True, "celle du champion, moins la tolérance"),
            _controle("latence médiane par image (ms)", candidat["latence_mediane_ms"],
                      round(champion["latence_mediane_ms"] * (1 + reglages["hausse_latence_max"]), 2), False,
                      "celle du champion, plus la hausse permise")]
    controles.append(_controle("latence au 95e centile par image (ms)", candidat["latence_p95_ms"], budget, False,
                               "budget de latence"))
    motifs = [f"{c['nom']} : {ecrire(c['nom'], c['valeur'])}, limite {c['sens']} {ecrire(c['nom'], c['limite'])} ({c['regle']})"
              for c in controles if not c["passe"]]
    return {"accepte": not motifs, "controles": controles, "motifs": motifs}
