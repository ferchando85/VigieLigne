"""Le protocole de la seconde expérience de la branche d'anomalies (Dinomaly, étape 6 du journal), tel qu'il est écrit
avant toute mesure : seule la méthode change, ses réglages sont ceux du script de ses auteurs, la grille de lecture
et les contrôles sont ceux de la première expérience, et l'ordre des mesures ne peut pas changer la lecture."""
import itertools
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.branche_anomalies import conclure, groupe_du_passage
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, DECOUPAGES, RACINE
from inspection.evaluation import BUDGET_MS

PROTOCOLE = RACINE / "configs" / "branche_anomalies_dinomaly.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def premiere(protocole):
    return tomllib.loads((RACINE / protocole["branche"]["premiere_experience"]).read_text())


def test_seule_la_methode_change_le_reste_est_celui_de_la_premiere_experience(protocole, premiere):
    # les données apprises, la fenêtre, le seuil, les contrôles et la grille de lecture : recopiés tels quels
    for section in ("banque", "seuil", "controles", "lecture"):
        assert protocole[section] == premiere[section], section
    assert {cle: protocole["fenetre"][cle] for cle in ("centile", "marge")} == {
        cle: premiere["fenetre"][cle] for cle in ("centile", "marge")}
    for cle in ("decoupage", "plis", "graine"):
        assert protocole["branche"][cle] == premiere["branche"][cle], cle
    assert protocole["branche"]["decoupage"] == DECOUPAGE_PAR_DEFAUT
    assert all((DECOUPAGES / f"{pli}.json").exists() for pli in protocole["branche"]["plis"])
    # les règles de la chaîne, de la caméra à la pièce; seul le score d'une image est celui de la méthode
    chaine = ("images_retenues", "images_minimum", "cameras", "cameras_requises")
    assert {cle: protocole["score"][cle] for cle in chaine} == {cle: premiere["score"][cle] for cle in chaine}
    assert protocole["score"]["image"] != premiere["score"]["image"]
    assert protocole["score"]["part_des_points"] == 0.01
    # la seule analyse secondaire : la même règle, de la vue à la pièce
    for cle in ("vue", "cameras"):
        assert protocole["secondaire"][cle] == premiere["secondaire"][cle], cle
    assert protocole["secondaire"]["image"] == protocole["score"]["image"]
    # les mesures s'écrivent dans un dossier à elles, à côté de celles de la première expérience
    assert protocole["branche"]["dossier"] != premiere["branche"]["dossier"]


def test_les_reglages_sont_ceux_du_script_des_auteurs(protocole):
    encodeur, decodeur, a, carte = (protocole[s] for s in ("encodeur", "decodeur", "apprentissage", "carte"))
    assert encodeur["modele"] == "vit_base_patch14_reg4_dinov2.lvd142m"
    assert encodeur["couches"] == list(range(2, 10)) and encodeur["groupes"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert (encodeur["moyenne"], encodeur["ecart_type"]) == ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    assert decodeur == {"abandon_du_goulot": 0.2, "blocs": 8}
    assert (a["iterations"], a["lot"], a["augmentation"]) == (5000, 16, "aucune")
    assert (a["pas"], a["pas_final"], a["echauffement"]) == (2e-3, 2e-4, 100)
    assert (a["betas"], a["recul_des_poids"], a["epsilon"]) == ([0.9, 0.999], 1e-4, 1e-8)
    assert a["norme_maximale_du_gradient"] == 0.1
    assert (a["part_des_zones_faciles"], a["montee"], a["facteur_des_zones_faciles"]) == (0.9, 1000, 0.1)
    assert (carte["cote"], carte["noyau"], carte["ecart_type"]) == (256, 5, 4)
    # la fenêtre est réduite à la taille d'entrée du script, et la grille des zones est celle de l'encodeur
    assert protocole["fenetre"]["cote_reduit"] == 392 == carte["grille_des_zones"] * 14


def test_l_ordre_des_mesures_ne_peut_pas_changer_la_lecture(protocole):
    """Les plis ne sont mesurés que si les trois conditions lisibles sur le découpage principal sont remplies. Sur
    toute la grille : dès qu'une de ces conditions manque, la lecture est la même quel que soit le résultat des
    plis; et quand elles sont toutes remplies, ce sont bien les plis qui décident."""
    ordre, grille, controles = protocole["ordre"], protocole["lecture"], protocole["controles"]
    assert ordre["d_abord"] == protocole["branche"]["decoupage"]
    test = json.loads((DECOUPAGES / f"{ordre['d_abord']}.json").read_text())["splits"]["test"]
    visee = [cle for cle in test if groupe_du_passage(cle) == controles["piece"]]
    assert len(visee) > grille["voit_au_moins"] > grille["n_intercepte_pas_au_plus"]
    plis = range(controles["conformes_jamais_vus"] + 1)
    parts = (None, 0.0, grille["part_des_images_sur_l_encre_au_moins"] - 0.01,
             grille["part_des_images_sur_l_encre_au_moins"], 1.0)
    decides_par_les_plis = 0
    for interceptes, conformes, part in itertools.product(range(len(visee) + 1), range(4), parts):
        lectures = [conclure(protocole, interceptes, conformes, n, part) for n in plis]
        # ce que le découpage principal dit seul : les conditions qui manquent, hors celle des plis
        base = conclure(protocole, interceptes, conformes, 0, part)["manque"]
        assert set(base) <= set(ordre["plis_seulement_si"])
        tranche = interceptes <= grille["n_intercepte_pas_au_plus"] or bool(base)
        if tranche:        # les plis ne seraient pas mesurés : aucune de leurs valeurs ne change la conclusion
            assert len({lecture["conclusion"] for lecture in lectures}) == 1, (interceptes, conformes, part)
            assert lectures[0]["conclusion"] != conclure(protocole, len(visee), 0, 0, 1.0)["conclusion"]
        else:              # les plis sont mesurés, et eux seuls séparent « voit » de « partagé »
            assert len({lecture["conclusion"] for lecture in lectures}) == 2, (interceptes, conformes, part)
            decides_par_les_plis += 1
    assert decides_par_les_plis > 0
    assert "non mesuré" in ordre["sinon"]


def test_le_protocole_dit_ce_qu_il_coute_et_ce_qu_il_ne_promet_pas(protocole):
    texte = PROTOCOLE.read_text()
    assert protocole["branche"]["etape_du_journal"] == 6
    # le budget de cadence cité est celui des pages, et le protocole dit d'avance que la méthode le dépasse
    assert f"{round(BUDGET_MS, 1)}".replace(".", ",") + " ms par image" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "une seconde lecture « partagé » est le" in texte
    assert protocole["apprentissage"]["sorties_de_l_encodeur"] == "calculées une fois par image"
