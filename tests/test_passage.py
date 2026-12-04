import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.conveyorad import dossier_passage, groupe_physique
from inspection.passage import (NOK, NON_CONCLUANT, OK, auroc, choisir_seuil, fusionner_cameras, metriques_passages,
                                score_vue, verdict_piece)
from inspection.recadrage import boite_recadrage, ligne_yolo, vers_image


def test_score_de_vue_moyenne_des_k_meilleures_et_vue_trop_courte():
    assert abs(score_vue([0.9, 0.1, 0.8, 0.7, 0.0], k=3) - 0.8) < 1e-9
    assert score_vue([], k=3) is None
    assert score_vue([0.9, 0.9], k=3, min_images=5) is None      # suivie sur 2 images seulement : non concluante
    assert abs(score_vue([0.9, 0.0, 0.0, 0.0, 0.0], k=3) - 0.3) < 1e-9   # une seule image positive pèse peu


def test_une_camera_qui_voit_le_defaut_suffit():
    assert fusionner_cameras({"c0": 0.0, "c1": 0.9, "c2": 0.1}) == 0.9
    assert fusionner_cameras({"c0": None, "c1": None}) is None
    v = verdict_piece({"c0": 0.0, "c1": 0.9, "c2": 0.1}, seuil=0.5)
    assert v["verdict"] == NOK and v["camera_decisive"] == "c1"


def test_piece_non_vue_n_est_jamais_declaree_conforme():
    assert verdict_piece({"c0": None, "c1": None, "c2": None}, seuil=0.5)["verdict"] == NON_CONCLUANT
    # deux caméras ne voient rien d'anormal, la troisième n'a pas suivi la pièce : une face n'a pas été inspectée
    assert verdict_piece({"c0": 0.0, "c1": 0.1, "c2": None}, seuil=0.5)["verdict"] == NON_CONCLUANT
    assert verdict_piece({"c0": 0.0, "c1": 0.1, "c2": 0.0}, seuil=0.5)["verdict"] == OK
    # un défaut vu reste un défaut, même si une caméra manque
    assert verdict_piece({"c0": 0.8, "c1": None, "c2": None}, seuil=0.5)["verdict"] == NOK


def test_metriques_par_piece_et_matrice_de_confusion():
    verite = {"p1": NOK, "p2": NOK, "p3": OK, "p4": OK, "p5": NOK}
    scores = {"p1": {"c": 0.9}, "p2": {"c": 0.2}, "p3": {"c": 0.6}, "p4": {"c": 0.1}, "p5": {"c": None}}
    verdicts = {c: verdict_piece(s, seuil=0.5, cameras_requises=1) for c, s in scores.items()}
    m = metriques_passages(verdicts, verite)
    assert m["matrice_confusion"] == {OK: {OK: 1, NOK: 1, NON_CONCLUANT: 0}, NOK: {OK: 1, NOK: 1, NON_CONCLUANT: 1}}
    assert (m["pieces_defectueuses_acceptees"], m["bonnes_pieces_rejetees"], m["non_concluantes"]) == (1, 1, 1)
    assert m["rappel_nok"] == round(1 / 3, 3) and m["interception_nok"] == round(2 / 3, 3)
    assert m["precision_nok"] == 0.5 and m["taux_rejet_ok"] == 0.5


def test_auroc_par_rangs():
    assert auroc([0.9, 0.2, 0.6, 0.1], [1, 1, 0, 0]) == 0.75
    assert auroc([0.9, 0.8], [1, 1]) is None                      # une seule classe : non défini


def test_seuil_choisi_a_mi_marge_sans_laisser_passer_de_defaut():
    verite = {"a": NOK, "b": NOK, "c": OK, "d": OK}
    s = choisir_seuil({"a": 0.8, "b": 0.6, "c": 0.1, "d": 0.2}, verite)
    assert abs(s["seuil"] - 0.4) < 1e-9 and s["ok_au_dessus_du_seuil"] == 0
    # validation non séparable : le seuil reste sous la pièce défectueuse la moins bien notée
    s = choisir_seuil({"a": 0.8, "b": 0.3, "c": 0.1, "d": 0.5}, verite)
    assert abs(s["seuil"] - 0.2) < 1e-9 and s["ok_au_dessus_du_seuil"] == 1


def test_dossier_de_passage_ok_sans_niveau_piece():
    assert dossier_passage("/r", "connector/OK/nominal/-/exp_1").as_posix() == "/r/connector/OK/nominal/exp_1"
    assert dossier_passage("/r", "connector/NOK/nominal/7/exp_1").as_posix() == "/r/connector/NOK/nominal/7/exp_1"
    assert groupe_physique("connector/NOK/nominal/7/exp_1") == groupe_physique("connector/NOK/inc_speed/8/exp_2") == "7+8"


def test_recadrage_reste_dans_l_image_et_les_boites_font_l_aller_retour():
    x0, y0, cote = boite_recadrage((2400, 1800, 2450, 1840), 1.25, 2456, 1842)
    assert x0 + cote <= 2456 and y0 + cote <= 1842 and x0 >= 0 and y0 >= 0
    assert ligne_yolo(0, (100, 100, 200, 200), 0, 0, 640, 640, 2.0, 2.0) == "0 0.468750 0.468750 0.312500 0.312500"
    assert ligne_yolo(0, (900, 900, 950, 950), 0, 0, 640, 640, 1.0, 1.0) is None      # hors du recadrage
    assert vers_image([0, 0, 640, 640], (100, 200, 320), 640) == [100.0, 200.0, 420.0, 520.0]
