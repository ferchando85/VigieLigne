"""Porte de qualité : un challenger ne passe que s'il fait au moins aussi bien que le champion, sur les mêmes
passages de validation, dans le budget de latence. Sinon il est refusé, et le motif est noté."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.cycle import charger_reglages
from inspection.porte import decimales, ecrire, juger, mesurer_candidat
from tests.imitation import PASSAGES_CYCLE, lot_de_cycle, validation_de_cycle

PORTE = charger_reglages()["porte"]                    # les seuils du dépôt : la porte est essayée telle qu'elle sert


def mesures(nok=0.8, ok=0.1, ms=10.0):
    return mesurer_candidat(validation_de_cycle(nok, ok, ms)["vues"])


def test_les_mesures_d_un_candidat_viennent_de_la_validation_seule():
    m = mesures()
    assert m["passages"] == sorted(PASSAGES_CYCLE["val"])
    assert abs(m["seuil"] - 0.45) < 1e-9 and m["seuil_impose"] is False     # mi-chemin entre 0,1 (OK) et 0,8 (NOK)
    assert m["marge"] == 0.7 and m["auroc"] == 1.0
    assert (m["nok_acceptees"], m["ok_rejetees"], m["non_concluantes"]) == (0, 0, 0)
    assert m["latence_mediane_ms"] == 10.0 and m["latence_p95_ms"] == 10.0
    # un seuil imposé (une version mal configurée) : la marge ne change pas, mais les pièces défectueuses passent
    impose = mesurer_candidat(validation_de_cycle()["vues"], seuil=0.95)
    assert impose["seuil"] == 0.95 and impose["seuil_impose"] is True and impose["nok_acceptees"] == 2
    assert impose["marge"] == 0.7


def test_chaque_controle_s_ecrit_avec_une_seule_precision():
    # la même dans le motif d'un refus, dans les pages et dans le tableau de bord
    assert (decimales("latence médiane par image (ms)"), decimales("AUROC par pièce"), decimales("marge de séparation")) == (1, 2, 3)
    assert ecrire("latence au 95e centile par image (ms)", 66.7) == "66,7" and ecrire("AUROC par pièce", 1.0) == "1,00"
    assert ecrire("marge de séparation", 0.2) == "0,200" and ecrire("marge de séparation", None) == "non mesurable"
    assert ecrire("pièces défectueuses acceptées", 2) == "2"


def test_le_premier_champion_doit_respecter_les_minimums_absolus():
    bon = juger(mesures(), None, PORTE)
    assert bon["accepte"] and bon["motifs"] == [] and all(c["passe"] for c in bon["controles"])
    # marge de 0,15 : sous le minimum de 0,20
    juste = juger(mesures(nok=0.50, ok=0.35), None, PORTE)
    assert not juste["accepte"] and len(juste["motifs"]) == 1
    assert juste["motifs"][0].startswith("marge de séparation : 0,150, limite au moins 0,200")
    # une bonne pièce mieux notée qu'une pièce défectueuse : l'AUROC n'est plus de 1
    vues = validation_de_cycle()["vues"]
    for vue in vues:
        if vue["cle"].endswith("val_c"):
            for image in vue["images"]:
                image["detections"][0]["defauts"] = [{"boite": [50, 120, 62, 132], "conf": 0.9, "classe": 1}]
    assert any(m.startswith("AUROC par pièce") for m in juger(mesurer_candidat(vues), None, PORTE)["motifs"])


def test_un_challenger_egal_ou_meilleur_passe():
    champion = mesures()
    assert juger(mesures(), champion, PORTE)["accepte"]                       # égal
    assert juger(mesures(nok=0.9, ok=0.05, ms=9.0), champion, PORTE)["accepte"]     # mieux séparé et plus rapide
    # un peu moins bien séparé, mais dans la tolérance de 0,05 sur la marge
    assert juger(mesures(nok=0.76), champion, PORTE)["accepte"]
    assert [c["nom"] for c in juger(mesures(), champion, PORTE)["controles"]] == [
        "pièces défectueuses acceptées", "bonnes pièces rejetées", "pièces non concluantes", "AUROC par pièce",
        "marge de séparation", "latence médiane par image (ms)", "latence au 95e centile par image (ms)"]


def test_un_challenger_moins_bon_est_refuse_avec_le_motif():
    champion = mesures()
    marge = juger(mesures(nok=0.6), champion, PORTE)                  # marge 0,5 : plus de 0,05 sous celle du champion
    assert not marge["accepte"]
    assert marge["motifs"] == ["marge de séparation : 0,500, limite au moins 0,650 (celle du champion, moins la tolérance)"]
    # une version réglée avec un seuil trop haut laisse passer les pièces défectueuses de validation
    deregle = juger(mesurer_candidat(validation_de_cycle()["vues"], seuil=0.95), champion, PORTE)
    assert not deregle["accepte"]
    assert deregle["motifs"] == ["pièces défectueuses acceptées : 2, limite au plus 0 (pas plus que le champion)"]
    # une caméra qui ne voit plus la pièce : des pièces non concluantes que le champion n'avait pas
    vues = validation_de_cycle()["vues"]
    for vue in vues:
        if vue["camera"] == "camera_2":
            for image in vue["images"]:
                image["detections"] = []
    aveugle = juger(mesurer_candidat(vues), champion, PORTE)
    assert not aveugle["accepte"] and any(m.startswith("pièces non concluantes : 2") for m in aveugle["motifs"])


def test_la_latence_fait_partie_de_la_porte():
    champion = mesures(ms=10.0)
    assert juger(mesures(ms=10.9), champion, PORTE)["accepte"]                # + 9 % : dans la hausse permise de 10 %
    lent = juger(mesures(ms=11.5), champion, PORTE)
    assert not lent["accepte"] and lent["motifs"][0].startswith("latence médiane par image (ms) : 11,5, limite au plus 11,0")
    # le budget au 95e centile vaut aussi pour le premier champion
    hors_budget = juger(mesures(ms=PORTE["budget_latence_p95_ms"] + 5), None, PORTE)
    assert not hors_budget["accepte"] and hors_budget["motifs"][0].startswith("latence au 95e centile par image (ms)")
    reglages = copy.deepcopy(PORTE)
    reglages["budget_latence_p95_ms"] = 5.0                                   # le budget vient des réglages
    assert not juger(mesures(), champion, reglages)["accepte"]


def test_deux_versions_ne_se_comparent_que_sur_les_memes_passages():
    champion = mesures()
    ailleurs = mesurer_candidat(lot_de_cycle(PASSAGES_CYCLE["val"][1:])["vues"])
    refus = juger(ailleurs, champion, PORTE)
    assert not refus["accepte"] and refus["controles"] == []
    assert refus["motifs"] == ["les deux versions n'ont pas été mesurées sur les mêmes passages de validation"]


def test_une_version_qui_ne_voit_aucun_defaut_est_mesuree_puis_refusee():
    """Aucune pièce de validation n'est notée : pas de seuil, pas de marge. La porte refuse; elle ne plante pas."""
    vues = validation_de_cycle()["vues"]
    for vue in vues:
        for image in vue["images"]:
            image["detections"] = []
    m = mesurer_candidat(vues)
    assert m["seuil"] is None and m["marge"] is None and m["non_concluantes"] == 4
    for champion in (None, mesures()):
        refus = juger(m, champion, PORTE)
        assert not refus["accepte"]
        assert any(motif.startswith("marge de séparation : non mesurable") for motif in refus["motifs"])
        assert any(motif.startswith("pièces non concluantes : 4") for motif in refus["motifs"])
