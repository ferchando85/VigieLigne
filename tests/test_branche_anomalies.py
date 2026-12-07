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
