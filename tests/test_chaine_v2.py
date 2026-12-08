"""Le protocole de l'étape 9 (la chaîne, version 2), tel qu'il est écrit avant toute mesure : la version 2 ne change
qu'un réglage, celui que l'étape 7 a jugé; ce qui était connu d'avance se retrouve dans les fichiers publiés; chaque
mesure refaite part de fichiers déjà publiés, et de ce que la version 1 y fait; la grille de lecture n'admet aucune
pièce perdue; et le point de départ ne bouge pas."""
import inspect
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import chaine
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, RACINE, RESULTATS
from inspection.cycle import SCENARIOS, charger_reglages, dossier_du_scenario
from inspection.passage import OK

PROTOCOLE = RACINE / "configs" / "chaine_v2.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


def test_la_version_2_ne_change_qu_un_reglage_celui_que_l_etape_7_a_juge(protocole):
    mesure, version = protocole["mesure"], protocole["version"]
    assert mesure["etape_du_journal"] == 9 and mesure["decoupage"] == DECOUPAGE_PAR_DEFAUT
    assert mesure["plis"] == [f"{DECOUPAGE_PAR_DEFAUT}_fold{i}" for i in range(4)]
    assert (version["numero"], version["part_de"]) == (2, 1)
    # l'option existe dans la chaîne, éteinte par défaut : la version 1 ne l'applique pas
    assert inspect.signature(chaine.analyser_vue).parameters[version["option"]].default is False
    assert inspect.signature(chaine.resumer_vue).parameters[version["option"]].default is False
    # la règle et sa tolérance sont celles de l'étape 7, qui sont celles du code : rien n'est réglé ici
    etape7 = tomllib.loads((RACINE / "configs" / "defaut_sur_la_piece.toml").read_text())["regle"]
    assert (version["option"], version["tolerance"]) == (etape7["option"], etape7["tolerance"])
    assert inspect.signature(chaine._dans).parameters["tolerance"].default == version["tolerance"]
    # les poids sont ceux de la version 1, déjà publiés : rien n'est réappris
    publies = json.loads((RACINE / "configs" / "poids_publies.json").read_text())["versions"]
    assert version["poids"] in publies and "rechoisi sur la validation" in version["seuil"]
    texte = PROTOCOLE.read_text()
    assert "aucune autre valeur ne sera\n#     essayée" in texte and "Aucun entraînement n'est lancé" in texte


def test_ce_qui_etait_connu_d_avance_est_dans_les_fichiers_publies(protocole):
    mesure, connu = protocole["mesure"], protocole["connu"]
    etape7 = json.loads((RESULTATS / mesure["decoupage"] / connu["rapport"]).read_text())
    assert etape7["lecture"] == "confirmee"         # la décision d'adopter vient après cette lecture
    bilan, rappel = etape7["bilan"], etape7["rappel"]
    # 1a : les plis, avec et sans la règle
    assert bilan["defectueuses_interceptees_sans"] == connu["defectueuses_interceptees_des_plis"]
    assert (bilan["defectueuses_perdues"], bilan["defectueuses_gagnees"], bilan["conformes_perdues"]) == (0, 0, 0)
    assert bilan["conformes_acceptees_avec"] == bilan["conformes"] == connu["conformes_acceptees_des_plis"]
    seuils = [pli["seuil"] for pli in etape7["plis"].values()]
    assert sum(s["sans"] != s["avec"] for s in seuils) == 3 and len(seuils) == 4
    # 1a : le test du découpage principal
    sans, avec = rappel["sans"], rappel["avec"]
    assert sans["nok_detectees"] == avec["nok_detectees"] == connu["defectueuses_interceptees_du_test"]
    assert (sans["ok_acceptees"], avec["ok_acceptees"], avec["ok"]) == (4, connu["conformes_acceptees_du_test"], 5)
    assert sans["seuil"] == avec["seuil"] == 0.4275 and (sans["auroc"], avec["auroc"]) == (0.86, 0.84)
    retabli, = rappel["conformes_retablies"]
    assert retabli["cle"] == connu["passage"] and retabli["score_avec"] == 0.4197
    # 1b : la même variante dans les ablations de l'étape 0
    position = json.loads((RESULTATS / mesure["decoupage"] / "ablations.json").read_text())["groupes"]["position"]
    variante, = [v for v in position if not v["reference"]]
    assert {c: variante[c] for c in avec} == avec
    # 1c : ce que le protocole dit n'avoir jamais calculé avec la règle est bien ce que la commande refera
    assert set(connu["jamais_calcule_avec_la_regle"]) == set(protocole["refait"]) - {"evaluation", "plis"}
    # 1d : le passage à corriger est dans le flux du premier scénario du cycle, pas dans celui du second
    passages = json.loads((RESULTATS / mesure["decoupage"] / "evaluation.json").read_text())["passages_test"]
    assert [p["cle"] for p in passages if p["verite"] == OK and p["verdict"] != OK] == [connu["passage"]]
    reentrainement = charger_reglages(SCENARIOS["reentrainement"])
    assert all(r.get("conditions", ["nominal"]) == ["nominal"] for r in reentrainement["reservoirs"].values()
               if r["source"] == "test")


def test_chaque_mesure_refaite_part_de_fichiers_deja_publies(protocole):
    mesure, refait = protocole["mesure"], protocole["refait"]
    principal = RESULTATS / mesure["decoupage"]
    for nom in ("evaluation", "ablations", "suiveurs", "en_ligne"):
        assert (principal / refait[nom]["depart"]).exists(), nom
        assert all((principal / fichier).exists() for fichier in refait[nom]["detections"]), nom
    for pli in mesure["plis"]:
        assert (RESULTATS / pli / refait["plis"]["depart"]).exists(), pli
        assert all((RESULTATS / pli / fichier).exists() for fichier in refait["plis"]["detections"]), pli
    # les moteurs : les détections de chaque variante et de la référence de son banc sont publiées, et sans la
    # règle chaque variante rend le verdict de sa référence pour tous les passages du test
    moteurs = refait["moteurs"]
    for fichier in moteurs["depart"]:
        banc = json.loads((principal / fichier).read_text())
        exportees = {nom: v for nom, v in banc["variantes"].items() if "accord_avec_la_reference" in v}
        assert sorted(exportees) == sorted(f"{banc['moteur']}_{p}" for p in moteurs["precisions"]), fichier
        for nom, variante in exportees.items():
            accord = variante["accord_avec_la_reference"]
            assert accord["verdicts_identiques"] == accord["passages"] == moteurs["passages_identiques_sans_la_regle"], nom
        for suffixe in ["reference", *moteurs["precisions"]]:
            for partition in ("val", "test"):
                assert (principal / "brut" / f"{partition}_{banc['moteur']}_{suffixe}.json.gz").exists(), (fichier, suffixe)
    # l'inspection en ligne rejouée : sans la règle, le verdict de l'évaluation pour chaque passage du test
    accord = json.loads((principal / refait["en_ligne"]["depart"]).read_text())["accord_hors_ligne"]
    assert accord["memes_verdicts"] == accord["pieces_comparees"] == refait["en_ligne"]["passages_identiques_sans_la_regle"]
    assert accord["differences"] == []
    # le cycle : les deux scénarios du dépôt, leurs mesures publiées et les détections qu'ils rejouent
    cycle = refait["cycle"]
    assert cycle["scenarios"] == list(SCENARIOS)
    for scenario in cycle["scenarios"]:
        dossier = principal / dossier_du_scenario(charger_reglages(SCENARIOS[scenario]))
        assert all((dossier / fichier).exists() for fichier in cycle["depart"]), scenario
        assert list((dossier / "brut").glob("*_flux.json.gz")) and list((dossier / "brut").glob("*_val.json.gz")), scenario
        evenements = json.loads((dossier / "scenario.json").read_text())["evenements"]
        # ce qui est comparé d'un évènement existe dans les évènements publiés, et ne porte aucun score
        assert {"type", "fenetre"} <= set(cycle["compare"]) and not {"mesures", "motif", "date"} & set(cycle["compare"])
        assert all(set(e) - {"mesures", "motif", "date"} <= set(cycle["compare"]) for e in evenements)


def test_la_grille_de_lecture_n_admet_aucune_piece_perdue(protocole):
    lecture = protocole["lecture"]
    assert lecture["pieces_perdues_au_plus"] == 0
    assert {"tenue", "tenue_pour_la_chaine", "non_tenue"} <= set(lecture)
    texte = PROTOCOLE.read_text()
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    # une pièce perdue sur un passage que le jeu de données fournit tel quel écarte la version 2, quel que soit le reste
    assert "une pièce perdue sur un passage non perturbé" in lecture["non_tenue"]
    assert "verdict de l'évaluation" in lecture["non_tenue"]
    # un passage de validation n'est jamais compté : le seuil y est choisi
    assert "Un passage de validation n'est jamais compté" in texte


def test_le_point_de_depart_ne_bouge_pas(protocole):
    mesure = protocole["mesure"]
    texte = PROTOCOLE.read_text()
    assert "La version 1 reste celle que les commandes lancent sans option" in texte
    assert "les mesures de la version 1 restent publiées telles\n#     quelles" in texte
    # les mesures de la version 2 vont dans un dossier à part : aucun fichier publié de la version 1 n'y est
    assert mesure["dossier"] not in {"brut", "courbes", "cycle", "cycle_reentrainement", "defaut_sur_la_piece"}
    assert not (RESULTATS / mesure["decoupage"] / mesure["dossier"]).is_file()
    assert mesure["rapport"] != mesure["evaluation"]
