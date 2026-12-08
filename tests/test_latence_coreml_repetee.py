"""Le protocole de l'étape 10 (la latence avec Core ML, répétée sur la machine ordinaire puis sur la machine dédiée),
tel qu'il est écrit avant toute mesure : il ne redéfinit rien de l'étape 5, le nombre de répétitions et l'ordre des
blocs sont fixés, et la grille ne dit « plus rapide » que si les deux blocs se séparent complètement."""
import json
import math
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import RACINE, RESULTATS
from inspection.quantification import lecture_du_budget

PROTOCOLE = RACINE / "configs" / "latence_coreml_repetee.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape5(protocole):
    return tomllib.loads((RACINE / "configs" / protocole["etape_5"]["protocole"]).read_text())


def test_le_protocole_ne_redefinit_rien_de_l_etape_5(protocole, etape5):
    # les poids, les variantes, les formes, la référence, le budget et l'environnement se lisent dans l'étape 5
    assert not {"poids", "moteur", "reference", "budget", "environnement"} & set(protocole)
    ordre = protocole["repetitions"]["ordre_des_moteurs"]
    assert ordre[0] == "reference" and ordre[1:] == etape5["moteur"]["variantes"]       # la référence d'abord, comme le banc
    assert protocole["repetitions"]["partitions"] == ["val", "test"]
    # la variante lue est celle que la grille de l'étape 5 cite dans sa mesure publiée
    publie = json.loads((RESULTATS / etape5["mesure"]["decoupage"] / protocole["etape_5"]["rapport"]).read_text())
    citee = lecture_du_budget(publie)["variante_citee"]
    assert citee == f"coreml_{protocole['etape_5']['variante_citee']}" == f"coreml_{protocole['lecture']['variante']}"
    # tout s'écrit dans un dossier à part : le rapport de l'étape 5 n'est pas une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == "coreml_repetitions" and mesure["etape_du_journal"] == 10
    sorties = {mesure[cle].format(etat=etat) for cle in ("rapport", "detail") for etat in protocole["etats"]["ordre"]}
    assert sorties == {"ordinaire.json", "dedie.json", "detail_ordinaire.json.gz", "detail_dedie.json.gz"}
    assert protocole["etape_5"]["rapport"] not in sorties | {mesure["modeles"], mesure["synthese"]}


def test_le_nombre_de_repetitions_l_ordre_et_les_releves_sont_fixes_d_avance(protocole):
    assert protocole["repetitions"]["par_etat"] == 5
    assert protocole["etats"]["ordre"] == ["ordinaire", "dedie"] and set(protocole["etats"]) == {"ordre", "ordinaire", "dedie"}
    etat = protocole["etat_de_la_machine"]
    assert etat["fenetre_s"] == 10 and etat["noms_de_processus"] is False
    assert etat["releves"] == ["processeur_occupe_pct", "memoire_disponible_pct", "charge_1_min", "processus"]
    # la grille : une séparation complète, dont le hasard seul donne 2 rangements sur 252
    lecture, n = protocole["lecture"], protocole["repetitions"]["par_etat"]
    assert lecture["rangements"] == math.comb(2 * n, n) == 252 and lecture["separations_completes"] == 2
    assert lecture["chiffres"] == ["mediane", "p95"] and lecture["precision_ms"] == 0.1
    assert {"plus_bas", "plus_haut", "pas_de_difference", "plus_rapide", "plus_lente", "pas_de_difference_mesurable",
            "partage", "incomplete"} <= set(lecture)
    assert "toutes sous" in lecture["plus_bas"] and "toutes au-dessus" in lecture["plus_haut"]


def test_le_protocole_ne_promet_pas_plus_que_la_mesure():
    texte = PROTOCOLE.read_text()
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "n'est pas présentée comme\n#     temps réel" in texte and texte.count("temps") == 1
    for point in ("Ce qui sera publié, quoi qu'il arrive", "Ce que la mesure ne dira pas", "aucune n'est écartée",
                  "n'est donc pas tiré au sort", "la température n'est pas\n#     mesurée",
                  "Aucun nom de processus n'est relevé ni publié", "n'est pas réécrite", "moins d'une fois sur\n#     cent"):
        assert point in texte, point
