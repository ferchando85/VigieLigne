"""Le protocole de la branche d'anomalies, tel qu'il est écrit avant toute mesure : la banque n'apprend que des
pièces conformes d'entraînement, le test ne sert qu'à mesurer, les contrôles portent sur des pièces conformes
jamais vues, les règles sont celles de la chaîne, et la grille de lecture rend une conclusion dans chaque cas."""
import inspect
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import passage
from inspection.branche_anomalies import (N_INTERCEPTE_PAS, PARTAGE, VOIT, charger_protocole, conclure,
                                          conformes_jamais_vus, lire_decoupage, passages_de_la_banque,
                                          passages_de_la_piece)
from inspection.chemins import DECOUPAGES
from inspection.conveyorad import decomposer_cle


@pytest.fixture(scope="module")
def protocole():
    return charger_protocole()


def tous_les_decoupages(protocole):
    return [protocole["branche"]["decoupage"], *protocole["branche"]["plis"]]


def test_la_banque_n_apprend_que_des_pieces_conformes_d_entrainement(protocole):
    for nom in tous_les_decoupages(protocole):
        decoupage = lire_decoupage(nom)
        banque = passages_de_la_banque(protocole, decoupage)
        assert banque and all(decomposer_cle(cle)["etiquette"] == "OK" for cle in banque), nom
        assert set(banque) <= set(decoupage["splits"]["train"]), nom
        assert not set(banque) & (set(decoupage["splits"]["val"]) | set(decoupage["splits"]["test"])), nom
    # sur le découpage de base, ce sont les passages d'entraînement du découpage à une classe de l'auteur
    une_classe = json.loads((DECOUPAGES / "one_class_all_conditions.json").read_text())
    base = lire_decoupage(protocole["branche"]["decoupage"])
    assert sorted(passages_de_la_banque(protocole, base)) == sorted(une_classe["splits"]["train"])
    assert len(passages_de_la_banque(protocole, base)) == 7
    assert base["splits"]["test"] == une_classe["splits"]["test"]             # le même test que celui de l'auteur


def test_le_seuil_se_choisit_sur_une_validation_qui_a_des_pieces_conformes_et_defectueuses(protocole):
    assert protocole["seuil"]["partition"] == "val" and hasattr(passage, protocole["seuil"]["regle"])
    for nom in tous_les_decoupages(protocole):
        decoupage = lire_decoupage(nom)
        etiquettes = {decomposer_cle(cle)["etiquette"] for cle in decoupage["splits"]["val"]}
        assert etiquettes == {"OK", "NOK"}, nom
        assert not set(decoupage["splits"]["val"]) & set(decoupage["splits"]["test"]), nom


def test_la_piece_visee_est_dans_le_test_et_sa_classe_n_est_dans_aucun_entrainement(protocole):
    for nom in tous_les_decoupages(protocole):
        decoupage = lire_decoupage(nom)
        assert len(passages_de_la_piece(protocole, decoupage)) == 6, nom
        assert not passages_de_la_piece(protocole, decoupage, "train"), nom
        assert not passages_de_la_piece(protocole, decoupage, "val"), nom
        assert protocole["controles"]["classe"] in decoupage["novel_defect_classes_in_test"], nom
    base = lire_decoupage(protocole["branche"]["decoupage"])
    numeros = sorted(decomposer_cle(cle)["piece"] for cle in passages_de_la_piece(protocole, base))
    assert numeros == ["7", "7", "8", "8", "8", "8"]                           # 2 passages de la 7, 4 de la 8


def test_les_plis_ecartent_des_connecteurs_conformes_entiers(protocole):
    vus = []
    for nom in protocole["branche"]["plis"]:
        pli = lire_decoupage(nom)
        jamais_vus, connecteur = conformes_jamais_vus(pli), pli["cv"]["ok_connectors"]
        assert jamais_vus and all(decomposer_cle(cle)["etiquette"] == "OK" for cle in jamais_vus), nom
        ecartes = {connecteur[cle] for cle in jamais_vus}
        appris = set(passages_de_la_banque(protocole, pli)) | set(pli["splits"]["val"])
        assert not ecartes & {connecteur[cle] for cle in appris if cle in connecteur}, nom
        # tous les passages conformes de test du pli sont de ces connecteurs écartés
        assert sorted(jamais_vus) == sorted(c for c in pli["splits"]["test"] if decomposer_cle(c)["etiquette"] == "OK")
        vus += jamais_vus
    assert len(vus) == len(set(vus)) == protocole["controles"]["conformes_jamais_vus"] == 14     # chacun une fois


def test_les_regles_sont_celles_de_la_chaine(protocole):
    score, vue = protocole["score"], inspect.signature(passage.score_vue).parameters
    assert score["images_retenues"] == vue["k"].default and score["images_minimum"] == vue["min_images"].default
    verdict = inspect.signature(passage.verdict_piece).parameters
    assert score["cameras"] == verdict["regle"].default == "max"
    assert score["cameras_requises"] == verdict["cameras_requises"].default
    assert protocole["secondaire"]["cameras"] != score["cameras"]              # une seule analyse secondaire
    assert score["voisins"] == 1 and score["image"] == protocole["secondaire"]["image"]


def test_les_reglages_de_la_description_se_tiennent(protocole):
    fenetre, description, part = protocole["fenetre"], protocole["description"], protocole["sous_echantillon"]["part"]
    assert fenetre["cote_reduit"] % 32 == 0 and fenetre["marge"] >= 1 and 50 < fenetre["centile"] <= 100
    assert description["couches"] == ["layer2", "layer3"] and description["voisinage"] % 2 == 1
    assert 0 < part <= 1 and protocole["sous_echantillon"]["dimension_projection"] > 0
    assert protocole["banque"]["une_par_camera"] is True and protocole["branche"]["graine"] == 0


def test_la_grille_de_lecture_rend_une_conclusion_dans_chaque_cas(protocole):
    assert conclure(protocole, 0, 0, 0, None) == {"conclusion": N_INTERCEPTE_PAS, "manque": []}
    assert conclure(protocole, 2, 3, 9, 0.0)["conclusion"] == N_INTERCEPTE_PAS  # peu importe le reste
    assert conclure(protocole, 6, 0, 0, 0.9) == {"conclusion": VOIT, "manque": []}
    assert conclure(protocole, 5, 0, 2, 0.5)["conclusion"] == VOIT              # les bornes sont incluses
    # rejeter la pièce sans que la zone la plus anormale soit sur l'encre : une pièce inconnue, pas un défaut vu
    assert conclure(protocole, 6, 0, 0, 0.2) == {"conclusion": PARTAGE, "manque": ["zone la plus anormale sur l'encre"]}
    assert conclure(protocole, 6, 0, 5, 0.9)["manque"] == ["pièces conformes jamais vues rejetées"]
    assert conclure(protocole, 6, 1, 0, 0.9)["manque"] == ["pièces conformes du test rejetées"]
    assert conclure(protocole, 4, 0, 0, 0.9) == {"conclusion": PARTAGE, "manque": ["passages interceptés"]}
    assert len(conclure(protocole, 3, 2, 14, None)["manque"]) == 4
    grille = protocole["lecture"]
    assert grille["n_intercepte_pas_au_plus"] < grille["voit_au_moins"] <= 6


# ---------------------------------------------------------------- des images notées aux verdicts (vues fabriquées)
from inspection.branche_anomalies import (CONFORMES, PRINCIPALE, SECONDAIRE, bilan, juger, mediane,  # noqa: E402
                                          mesure_de_l_encre, resumer)

CAMERAS = ("camera_0", "camera_1", "camera_2")


def vue(cle, camera, partition, notes, encre=None):
    """Une vue notée : une note par image suivie. `encre` : {numéro d'image: (touche, auroc)} pour les images où
    de l'encre est visible."""
    images = []
    for n, note in enumerate(notes):
        visible = encre is not None and n in encre
        images.append({"n": n, "score": note, "zone": [0, 0], "rectangle": [0, 0, 10, 10],
                       "encre": None if encre is None else {"visible": visible, "touche": visible and encre[n][0],
                                                            "auroc": encre[n][1] if visible else None}})
    return {"cle": cle, "camera": camera, "etiquette": cle.split("/")[1], "condition": cle.split("/")[2],
            "piece": cle.split("/")[3], "partition": partition, "images": images}


def passage_fabrique(cle, partition, par_camera, encre=None):
    return [vue(cle, camera, partition, notes, (encre or {}).get(camera) if cle.split("/")[1] == "NOK" else None)
            for camera, notes in zip(CAMERAS, par_camera)]


def vues_fabriquees():
    calme, fort = [1.0] * 6, [1.0, 1.0, 1.0, 3.0, 3.0, 3.0]
    vues = passage_fabrique("connector/OK/nominal/-/val_ok", "val", [calme] * 3)
    vues += passage_fabrique("connector/NOK/nominal/1/val_nok", "val", [calme, fort, calme])       # seuil : 2,0
    vues += passage_fabrique("connector/OK/nominal/-/ok_a", "test", [calme] * 3)
    vues += passage_fabrique("connector/OK/nominal/-/ok_b", "test", [calme, [1.0, 1.0, 1.0, 2.4, 2.4, 2.4], calme])
    vues += passage_fabrique("connector/OK/nominal/-/ok_c", "test", [calme, calme, [1.0] * 4])      # caméra trop courte
    vues += passage_fabrique("connector/NOK/nominal/2/vis", "test", [fort, fort, fort])
    # pièce 7 : rejetée, et la zone la plus anormale est sur l'encre pour 2 des 3 images qui font le score
    vues += passage_fabrique("connector/NOK/nominal/7/p7", "test", [calme, [1.0, 1.0, 1.0, 2.6, 2.5, 2.4], calme],
                             {"camera_1": {3: (True, 0.9), 4: (True, 0.8), 5: (False, 0.6), 0: (False, 0.5)}})
    # pièce 8 : acceptée; l'encre est visible mais ne fait pas le score
    vues += passage_fabrique("connector/NOK/nominal/8/p8", "test", [[1.2] * 6, calme, calme],
                             {"camera_0": {0: (False, 0.7)}, "camera_1": {1: (True, 0.4)}})
    return vues


def test_le_seuil_vient_de_la_validation_et_les_verdicts_suivent_les_regles_de_la_chaine(protocole):
    juge = juger(protocole, vues_fabriquees())
    assert juge["seuil"]["seuil"] == pytest.approx(2.0) and len(juge["passages_val"]) == 2
    verdicts = {p["cle"].split("/")[-1]: p["verdict"] for p in juge["passages_test"]}
    assert verdicts == {"ok_a": "OK", "ok_b": "NOK", "ok_c": "NON_CONCLUANT", "vis": "NOK", "p7": "NOK", "p8": "OK"}
    p7 = next(p for p in juge["passages_test"] if p["cle"].endswith("p7"))
    assert p7["camera_decisive"] == "camera_1" and p7["score"] == pytest.approx(2.5) and p7["groupe"] == "7+8"
    assert juge["bilan"] == {"2": {"passages": 1, "rejetes": 1, "acceptes": 0, "non_concluants": 0},
                             "7+8": {"passages": 2, "rejetes": 1, "acceptes": 1, "non_concluants": 0},
                             CONFORMES: {"passages": 3, "rejetes": 1, "acceptes": 1, "non_concluants": 1}}
    assert bilan([]) == {}


def test_l_analyse_secondaire_prend_la_moyenne_des_images_puis_des_cameras(protocole):
    juge = juger(protocole, vues_fabriquees(), SECONDAIRE)
    # validation : la pièce défectueuse a (1 + 2 + 1) / 3, la pièce conforme 1 -> seuil au milieu
    assert juge["seuil"]["seuil"] == pytest.approx((4 / 3 + 1) / 2)
    verdicts = {p["cle"].split("/")[-1]: p["verdict"] for p in juge["passages_test"]}
    assert verdicts["vis"] == "NOK" and verdicts["ok_a"] == "OK" and verdicts["ok_c"] == "NON_CONCLUANT"
    assert verdicts["ok_b"] == "NOK"                    # (1 + 1,7 + 1) / 3 = 1,23 : au-dessus du seuil 1,17


def test_le_controle_de_l_encre_regarde_les_images_qui_font_le_score(protocole):
    vues = vues_fabriquees()
    encre = mesure_de_l_encre(protocole, juger(protocole, vues)["passages_test"], vues)
    assert [p["cle"].split("/")[-1] for p in encre["passages"]] == ["p7", "p8"]
    p7, p8 = encre["passages"]
    assert [image["n"] for image in p7["images"]] == [3, 4, 5] and [i["sur_l_encre"] for i in p7["images"]] == [True, True, False]
    assert p8["camera_decisive"] == "camera_0" and [i["sur_l_encre"] for i in p8["images"]] == [False] * 3
    assert encre["images"] == 6 and encre["sur_l_encre"] == 2 and encre["part_sur_l_encre"] == pytest.approx(1 / 3)
    assert encre["auroc_des_pixels"]["camera_1"] == {"images": 5, "mediane": 0.6}      # 0,9 0,8 0,6 0,5 et 0,4
    assert encre["auroc_des_pixels"]["camera_0"] == {"images": 1, "mediane": 0.7}
    assert encre["auroc_des_pixels"]["camera_2"] == {"images": 0, "mediane": None}
    assert mediane([]) is None and mediane([3, 1]) == 2


def test_la_conclusion_demande_tous_les_plis(protocole):
    def mesures(vues):
        juges = {analyse: juger(protocole, vues, analyse) for analyse in (PRINCIPALE, SECONDAIRE)}
        return {**juges, "encre": mesure_de_l_encre(protocole, juges[PRINCIPALE]["passages_test"], vues)}
    base = mesures(vues_fabriquees())
    plis = {nom: mesures(vues_fabriquees()) for nom in protocole["branche"]["plis"]}
    resume = resumer(protocole, base, plis)
    principale = resume[PRINCIPALE]
    assert principale["interceptes"] == 1 and principale["passages_de_la_piece"] == 2
    assert principale["conformes_du_test_rejetees"] == 1 and principale["conformes_du_test"] == 3
    assert principale["conformes_jamais_vus"] == 12 and principale["conformes_jamais_vues_rejetees"] == 4
    assert principale["part_sur_l_encre"] == pytest.approx(1 / 3) and principale["conclusion"] == N_INTERCEPTE_PAS
    assert "conclusion" not in resume[SECONDAIRE] and resume[SECONDAIRE]["part_sur_l_encre"] is None
    incomplet = resumer(protocole, base, {nom: plis[nom] for nom in protocole["branche"]["plis"][:2]})
    assert incomplet[PRINCIPALE]["conclusion"] is None and incomplet[PRINCIPALE]["conformes_jamais_vues_rejetees"] is None
    assert incomplet[PRINCIPALE]["manque"] == ["plis non mesurés : supervised_all_fold2, supervised_all_fold3"]
