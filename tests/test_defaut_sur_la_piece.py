"""Le protocole de l'étape 7 (un défaut ne compte que s'il est sur la pièce), tel qu'il est écrit avant toute
mesure : la règle est celle du code, sans réglage; elle est jugée dans les 4 plis officiels, pas sur le test qui l'a
fait remarquer; ce qui était connu d'avance se retrouve dans les fichiers publiés; et la grille de lecture n'admet
aucune pièce perdue."""
import inspect
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import chaine
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, DECOUPAGES, RACINE, RESULTATS
from inspection.passage import NOK, OK

PROTOCOLE = RACINE / "configs" / "defaut_sur_la_piece.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


def test_la_regle_est_celle_du_code_sans_reglage(protocole):
    regle = protocole["regle"]
    # l'option existe dans la chaîne, éteinte par défaut : la chaîne publiée ne l'applique pas
    assert inspect.signature(chaine.analyser_vue).parameters[regle["option"]].default is False
    assert inspect.signature(chaine.resumer_vue).parameters[regle["option"]].default is False
    # la tolérance du protocole est celle du code, et le protocole dit qu'il ne la règle pas
    assert inspect.signature(chaine._dans).parameters["tolerance"].default == regle["tolerance"] == 0.05
    texte = PROTOCOLE.read_text()
    assert "aucune autre\n#     valeur ne sera essayée" in texte and "rechoisi sur la validation" in regle["seuil"]


def test_la_regle_est_jugee_dans_les_plis_officiels_pas_sur_le_test_qui_l_a_fait_remarquer(protocole):
    mesure, connu = protocole["mesure"], protocole["connu"]
    assert mesure["decoupage"] == DECOUPAGE_PAR_DEFAUT and mesure["etape_du_journal"] == 7
    assert mesure["plis"] == [f"{DECOUPAGE_PAR_DEFAUT}_fold{i}" for i in range(4)]
    decoupages = {nom: json.loads((DECOUPAGES / f"{nom}.json").read_text())["splits"] for nom in mesure["plis"]}
    # les détections brutes de chaque pli sont publiées : la mesure se refait sans GPU et sans image
    for nom in mesure["plis"]:
        assert all((RESULTATS / nom / "brut" / f"{partition}.json.gz").exists() for partition in ("val", "test")), nom
    # le côté défectueux est le même dans chaque pli; chaque passage conforme n'est testé que dans un pli
    defectueux = [sorted(c for c in d["test"] if f"/{NOK}/" in c) for d in decoupages.values()]
    assert all(d == defectueux[0] for d in defectueux) and len(defectueux[0]) == connu["passages_defectueux_par_pli"]
    conformes = [c for d in decoupages.values() for c in d["test"] if f"/{OK}/" in c]
    assert len(conformes) == len(set(conformes)) == connu["passages_conformes_des_plis"]
    # le passage à corriger n'y paraît qu'une fois, et c'est un passage du test du découpage principal
    assert [nom for nom, d in decoupages.items() if connu["passage"] in d["test"]] == [connu["pli_du_passage"]]
    principal = json.loads((DECOUPAGES / f"{mesure['decoupage']}.json").read_text())["splits"]
    assert connu["passage"] in principal["test"]


def test_ce_qui_etait_connu_d_avance_est_dans_les_fichiers_publies(protocole):
    mesure, connu = protocole["mesure"], protocole["connu"]
    # 1a : la variante d'ablation, mesurée à l'étape 0 sur le test du découpage principal
    ablations = json.loads((RESULTATS / mesure["decoupage"] / "ablations.json").read_text())["groupes"]["position"]
    reference = next(v for v in ablations if v["reference"])
    variante = next(v for v in ablations if v["variante"] == connu["ablation"])
    assert variante["nok_detectees"] == reference["nok_detectees"] and variante["ok_rejetees"] == 0
    assert (reference["ok_rejetees"], reference["ok"]) == (1, 5)
    # le passage rejeté par la chaîne publiée, sur le test et dans son pli : le même enregistrement
    for nom in (mesure["decoupage"], connu["pli_du_passage"]):
        passages = json.loads((RESULTATS / nom / "evaluation.json").read_text())["passages_test"]
        rejetes = [p["cle"] for p in passages if p["verite"] == OK and p["verdict"] != OK]
        assert rejetes == [connu["passage"]], nom
    # 1c : dans les autres plis, la chaîne publiée ne rejette aucun passage conforme
    for nom in mesure["plis"]:
        passages = json.loads((RESULTATS / nom / "evaluation.json").read_text())["passages_test"]
        if nom != connu["pli_du_passage"]:
            assert all(p["verdict"] == OK for p in passages if p["verite"] == OK), nom


def test_la_grille_de_lecture_n_admet_aucune_piece_perdue(protocole):
    lecture = protocole["lecture"]
    assert lecture["pieces_defectueuses_perdues_au_plus"] == lecture["pieces_conformes_perdues_au_plus"] == 0
    assert {"confirmee", "sans_effet", "non_confirmee"} <= set(lecture)
    texte = PROTOCOLE.read_text()
    # écrit d'avance : la chaîne publiée ne change pas dans cette étape, quelle que soit la lecture
    assert "la chaîne publiée et ses chiffres ne changent pas" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
