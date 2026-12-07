"""Le protocole de l'étape 5 (le budget de cadence avec Core ML), tel qu'il est écrit avant toute mesure : les poids
sont ceux de la chaîne publiée, les variantes sont fixées, le budget est celui des pages, et la grille de lecture
demande à la fois le 95e centile et tous les verdicts de la référence."""
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, DECOUPAGES, JEU_ETAPE2, RACINE
from inspection.evaluation import BUDGET_MS, CADENCE, NB_CAMERAS
from inspection.quantification import QUANTIFICATION

PROTOCOLE = RACINE / "configs" / "latence_coreml.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


def test_seul_le_moteur_change_les_poids_sont_ceux_de_la_chaine_publiee(protocole):
    poids, mesure = protocole["poids"], protocole["mesure"]
    assert (poids["etape1"], poids["etape2"]) == ("etape1.pt", f"{JEU_ETAPE2}.pt")
    assert mesure["decoupage"] == DECOUPAGE_PAR_DEFAUT
    # la version citée est bien une version publiée, et elle contient ces deux fichiers
    publies = (RACINE / "configs" / "poids_publies.json").read_text()
    assert all(f'"{nom}"' in publies for nom in (poids["version"], poids["etape1"], poids["etape2"]))
    # le rapport s'écrit à côté des mesures de l'étape 0, dans un fichier à lui
    assert mesure["rapport"] == "coreml.json"


def test_les_variantes_et_la_reference_sont_fixees_d_avance(protocole):
    moteur, reference = protocole["moteur"], protocole["reference"]
    assert moteur["variantes"] == ["fp32", "fp16", "int8"] and set(moteur["variantes"]) <= set(QUANTIFICATION)
    assert moteur["formes"] == "fixes" and (moteur["taille_etape1"], moteur["taille_etape2"]) == (640, 640)
    # l'« INT8 » de Core ML est dit pour ce qu'il est : des poids sur 8 bits, sans image de calibration
    assert "palettisation" in moteur["int8"] and "aucune image" in moteur["int8"]
    assert reference == {"moteur": "PyTorch", "appareil": "mps", "meme_execution": True}
    # un environnement à part, pour ne pas toucher à celui des mesures publiées
    publiees = (RACINE / "requirements.txt").read_text()
    limite = tuple(int(n) for n in protocole["environnement"]["numpy_au_plus"].split("."))
    version = next(ligne.split("==")[1].split()[0] for ligne in publiees.splitlines() if ligne.startswith("numpy=="))
    assert tuple(int(n) for n in version.split(".")) > limite


def test_le_budget_est_celui_des_pages(protocole):
    budget = protocole["budget"]
    assert (budget["cameras"], budget["images_par_seconde"]) == (NB_CAMERAS, CADENCE)
    assert budget["ms_par_image"] == round(BUDGET_MS, 1)


def test_la_grille_de_lecture_demande_le_95e_centile_et_tous_les_verdicts(protocole):
    lecture = protocole["lecture"]
    test = json.loads((DECOUPAGES / f"{protocole['mesure']['decoupage']}.json").read_text())["splits"]["test"]
    assert lecture["centile"] == 95
    assert lecture["passages_de_test"] == lecture["memes_verdicts_requis"] == len(test)
    # trois lectures, qui couvrent tous les cas et ne se recouvrent pas
    assert {"tenu", "partage", "non_tenu"} <= set(lecture)
    assert "tous les verdicts" in lecture["tenu"] and "aucune de celles-là" in lecture["partage"]
    assert lecture["non_tenu"].startswith("aucune variante sous le budget")


def test_le_protocole_ne_promet_pas_plus_que_la_mesure():
    texte = PROTOCOLE.read_text()
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "n'est pas présentée comme temps\n#     réel" in texte and texte.count("temps") == 1
    for point in ("Ce qui sera publié, quoi qu'il arrive", "Ce que la mesure ne dira pas", "Une seule exécution complète"):
        assert point in texte, point
