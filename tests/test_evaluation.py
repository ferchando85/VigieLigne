import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.evaluation import (charger_brut, courbe_seuil, evaluer, lignes_passages, matrice_par_type,
                                   metriques_images, metriques_suivi, metriques_vues, resume_court, ventiler)
from inspection.passage import NOK, NON_CONCLUANT, OK
from tests.imitation import IMAGES, PASSAGES, vue_brute, vues_brutes

NOMS = ["fente_brisee", "vis_manquante", "marque_encre"]
NOMS_REELS = {"broken_terminal_slot": "fente_brisee", "missing_screw": "vis_manquante", "ink_mark": "marque_encre"}


def test_le_seuil_vient_de_la_validation_et_s_applique_tel_quel_au_test():
    r = evaluer(vues_brutes("val", 0.8, 0.1), vues_brutes("test", 0.6, 0.2))
    assert abs(r["seuil"]["seuil"] - 0.45) < 1e-6                 # mi-chemin entre 0,1 (OK) et 0,8 (NOK) de validation
    nok, ok = PASSAGES["test"]
    assert r["verdicts_test"][nok]["verdict"] == NOK and r["verdicts_test"][ok]["verdict"] == OK
    # mêmes scores de test, validation plus exigeante : le seuil monte à 0,65 et la pièce défectueuse passe
    r = evaluer(vues_brutes("val", 0.9, 0.4), vues_brutes("test", 0.6, 0.2))
    assert r["verdicts_test"][nok]["verdict"] == OK
    assert resume_court(r)["nok_acceptees"] == 1 and resume_court(r)["ok_acceptees"] == 1


def test_une_seule_camera_qui_voit_le_defaut_suffit_mais_pas_si_on_l_enleve():
    val, test = vues_brutes("val"), vues_brutes("test")
    for v in test:                                               # seule la caméra 1 voit le défaut du test
        if "/NOK/" in v["cle"] and v["camera"] == "camera_0":
            for img in v["images"]:
                img["detections"][0]["defauts"] = []
    nok = PASSAGES["test"][0]
    r = evaluer(val, test)
    assert r["verdicts_test"][nok]["verdict"] == NOK and r["verdicts_test"][nok]["camera_decisive"] == "camera_1"
    sans = evaluer(val, test, cameras=["camera_0", "camera_2"])
    assert sans["cameras"] == ["camera_0", "camera_2"] and sans["verdicts_test"][nok]["verdict"] == OK


def test_piece_mal_vue_non_concluante_sauf_si_un_defaut_est_vu():
    val, test = vues_brutes("val"), vues_brutes("test")
    nok, ok = PASSAGES["test"]
    test = [v for v in test if v["camera"] != "camera_2"]
    test.append(vue_brute(ok, "camera_2", [0.1] * 3, images=3))      # bonne pièce vue 3 images par la caméra 2
    test.append(vue_brute(nok, "camera_2", [0.0] * 3, images=3))     # pièce défectueuse : les 2 autres la voient
    r = evaluer(val, test)
    assert r["verdicts_test"][ok]["verdict"] == NON_CONCLUANT        # jamais « conforme » sans l'avoir vue
    assert r["verdicts_test"][nok]["verdict"] == NOK                 # un défaut vu suffit à rejeter
    assert r["test"]["non_concluantes"] == 1


def test_lignes_par_passage_type_predit_et_ventilations():
    val, test = vues_brutes("val"), vues_brutes("test")
    r = evaluer(val, test)
    lignes = lignes_passages(test, r["verdicts_test"], r["scores_test"], r["details_test"], NOMS)
    par_cle = {ligne["cle"]: ligne for ligne in lignes}
    nok, ok = PASSAGES["test"]
    assert par_cle[nok]["type_predit"] == "vis_manquante" and par_cle[ok]["type_predit"] is None
    assert par_cle[nok]["cameras_avec_defaut_annote"] == ["camera_0", "camera_1"]
    assert par_cle[nok]["condition"] == "inc_speed" and par_cle[nok]["groupe"] == "2"
    assert ventiler(lignes, "condition")["inc_speed"]["nok_detectees"] == 1
    assert ventiler(lignes, "types_defaut") == {"missing_screw": {
        "nok": 1, "nok_detectees": 1, "nok_acceptees": 0, "nok_non_concluantes": 0,
        "ok": 0, "ok_acceptees": 0, "ok_rejetees": 0, "ok_non_concluantes": 0}}
    matrice = matrice_par_type(lignes, NOMS, NOMS_REELS)
    assert matrice["vis_manquante"]["vis_manquante"] == 1 and matrice["OK"]["OK"] == 1
    courbe = courbe_seuil(lignes)
    assert courbe[0] == {"seuil": 0.0, "nok_acceptees": 0, "ok_rejetees": 1}
    assert courbe[-1]["nok_acceptees"] == 1 and courbe[-1]["ok_rejetees"] == 0


def test_niveaux_vue_image_et_suivi():
    val, test = vues_brutes("val"), vues_brutes("test")
    r = evaluer(val, test)
    seuil = r["seuil"]["seuil"]
    vues = metriques_vues(test, r["details_test"], seuil)
    assert (vues["vues"], vues["avec_defaut_annote"], vues["defaut_annote_et_signale"]) == (6, 2, 2)
    assert vues["sans_defaut_mais_signalee"] == 0
    images = metriques_images(test, r["details_test"], seuil)
    assert images["images"] == 6 * IMAGES and images["avec_defaut_annote"] == 2 * IMAGES
    assert images["localisation"]["defaut_signale_au_bon_endroit"] == 2 * IMAGES
    suivi = metriques_suivi(test, r["details_test"])["ensemble"]
    assert (suivi["vues"], suivi["pieces_trouvees"], suivi["id_en_trop"], suivi["fausses_pistes"]) == (6, 6, 0, 0)


def test_les_detections_brutes_se_relisent(tmp_path):
    import gzip
    import json
    dossier = tmp_path / "imitation" / "brut"
    dossier.mkdir(parents=True)
    with gzip.open(dossier / "test_variante.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"meta": {"noms_defaut": NOMS}, "vues": vues_brutes("test")}, f)
    brut = charger_brut("imitation", "test", "_variante", racine=tmp_path)
    assert len(brut["vues"]) == 6 and brut["meta"]["noms_defaut"] == NOMS
