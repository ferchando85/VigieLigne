"""L'étape 17 du journal (une copie du moteur par caméra) : son protocole, tel qu'il est écrit avant toute mesure. Il
ne redéfinit rien des étapes 5, 10 et 11, deux façons de tenir une copie par caméra s'ajoutent avec les mêmes
fichiers de modèles, les répétitions et leur ordre sont fixés, la grille de l'étape 15 se lit pour chacune, et ce
qu'il dit connu d'avance se retrouve dans les mesures publiées de l'étape 15."""
import json
import math
import random
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import flux
from inspection.chemins import RACINE, RESULTATS
from scripts import remplir_readme as pages
from tests.test_un_seul_appel import a_plat

PROTOCOLE = RACINE / "configs" / "copies_du_moteur.toml"
LECTURES = {"tenu", "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"}
REFERENCE, FILS, PROCESSUS = "coreml_int8", "coreml_int8_fils", "coreml_int8_processus"
LUS = (FILS, PROCESSUS)


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    """Le protocole de l'étape 11, que celui-ci lit sans rien en redéfinir."""
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_11"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape15():
    return tomllib.loads((PROTOCOLE.parent / "un_seul_appel.toml").read_text())


@pytest.fixture(scope="module")
def etape5(etape11):
    return tomllib.loads((PROTOCOLE.parent / etape11["etape_5"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape10(etape11):
    return tomllib.loads((PROTOCOLE.parent / etape11["etape_10"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def publie(etape5):
    """Le dossier des mesures publiées du découpage de l'étape 5."""
    return RESULTATS / etape5["mesure"]["decoupage"]


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_5_10_et_11(protocole, etape11, etape15, publie):
    assert set(protocole) == {"mesure", "etape_11", "etape_15", "traitements", "copies", "repetitions", "ordre", "lecture",
                              "instants_complets"}
    e11, mesure11 = protocole["etape_11"], etape11["mesure"]
    assert e11["protocole"] == flux.PROTOCOLE.name == "latence_flux.toml"
    assert (e11["dossier"], e11["synthese"]) == (mesure11["dossier"], mesure11["synthese"])
    assert (e11["traitement"], e11["arrivee"]) == (etape11["lecture"]["traitement"], etape11["lecture"]["arrivee"])
    assert (publie / e11["dossier"] / e11["synthese"]).exists()
    # l'étape 15 est rappelée à côté : son dossier, sa synthèse et son traitement par lots sont ceux qu'elle a publiés
    e15, mesure15 = protocole["etape_15"], etape15["mesure"]
    assert (e15["dossier"], e15["synthese"]) == (mesure15["dossier"], mesure15["synthese"])
    assert e15["traitement"] == etape15["traitements"]["lu"] and (publie / e15["dossier"] / e15["synthese"]).exists()
    # tout s'écrit dans un dossier à part : aucun fichier des étapes 0, 5, 10, 11, 15 et 16 n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == "copies_du_moteur" and mesure["etape_du_journal"] == 17
    assert mesure["dossier"] not in (mesure11["dossier"], mesure15["dossier"], etape11["etape_10"]["dossier"], "lot_exporte")
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)} | {mesure["synthese"]}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz", "synthese.json"}
    assert mesure["commande"] == "python scripts/banc_copies_du_moteur.py"
    texte = a_plat(PROTOCOLE.read_text())
    assert "ce fichier les lit dans configs/latence_flux.toml et n'en redéfinit aucun" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte
    assert "tableau du journal ne change pas dans cette étape" in texte
    assert "Le résumé du README n'est pas modifié dans cette étape." in texte


def test_deux_facons_de_tenir_une_copie_par_camera_avec_les_memes_fichiers_de_modeles(protocole, etape11, publie):
    t, flux11 = protocole["traitements"], etape11["flux"]
    assert set(t) == {"reference", "lus", *LUS} and (t["reference"], t["lus"]) == (REFERENCE, list(LUS))
    assert t["lus"] == protocole["lecture"]["traitements"]
    # la référence n'est pas réécrite ici : une seule copie, une image à la fois, telle que l'étape 11 la fixe
    reference = etape11["traitements"][REFERENCE]
    assert t["reference"] == protocole["etape_11"]["traitement"] and reference["lot_max"] == 1
    # les deux traitements gardent les fichiers de modèles de la référence : rien n'est exporté
    for nom, genre in zip(LUS, ("fils", "processus")):
        assert t[nom] == {"moteur": reference["moteur"], "copies": genre, "lot_max": 1, "regroupement_ms": 0.0}
    texte = a_plat(PROTOCOLE.read_text())
    assert "rien n'est exporté ici" in texte and "Aucun lot n'est formé et la boucle n'attend rien pour regrouper." in texte
    # une copie par caméra, et le tampon de l'étape 11 partagé entre les caméras
    assert protocole["copies"] == {"nombre": flux11["cameras"], "tampon_par_camera": flux11["tampon"] // flux11["cameras"]}
    assert (flux11["cameras"], flux11["tampon"], protocole["copies"]["tampon_par_camera"]) == (3, 6, 2)
    assert ("le tampon de 6 images de l'étape 11 est partagé entre les trois caméras : chacune a un tampon de 2 images "
            "qui, plein, écarte la plus vieille") in texte
    assert "Le nombre de copies est celui des caméras; aucun autre n'est essayé." in texte
    assert "ni la priorité des fils ou des processus, ni le nombre de fils de calcul de la bibliothèque" in texte
    # la chaîne en ligne reste seule : elle tient l'état de la pièce et reçoit les résultats des trois copies
    assert "La chaîne en ligne, elle, reste seule et ne change pas" in texte
    # pourquoi deux façons, et ce que les processus paient en échange
    assert "dans un processus Python, un seul fil exécute du code Python à la fois" in texte
    assert "Les processus paient en échange la remise de l'image, qui est comptée dans le calcul." in texte
    # une seule arrivée : celle de caméras qui regardent la même pièce
    assert protocole["etape_11"]["arrivee"] == protocole["lecture"]["arrivee"] == "simultanee"
    # ce qui a été vu avant la mesure est dit, sans durée
    assert ("trois copies des deux modèles se chargent et calculent en même temps, dans trois fils d'un même processus "
            "puis dans trois processus, et que chacune rend pour son image les détections de l'image traitée seule") in texte
    assert "Aucune durée n'a été relevée à cette occasion." in texte
    # les modèles sont ceux de la fiche de l'étape 10, publiée
    e10 = etape11["etape_10"]
    assert REFERENCE in json.loads((publie / e10["dossier"] / e10["modeles"]).read_text())["modeles"]


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole, etape11):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    t, arrivee = protocole["traitements"], protocole["etape_11"]["arrivee"]
    noms = [t["reference"], *t["lus"]]
    assert noms == [REFERENCE, FILS, PROCESSUS]
    assert nombre == 5 == etape11["repetitions"]["nombre"] == len(ordre["repetitions"])
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    # chaque répétition rejoue les trois traitements, une fois chacun
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # l'ordre de la première répétition est celui du tirage annoncé; chaque suivante commence un cran plus loin
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 17 and "random.Random(17).sample(traitements, 3)" in ordre["tirage"]
    assert ordre["repetitions"] == [[f"{premiere[(rang + cran) % 3]}/{arrivee}" for rang in range(3)]
                                    for cran in range(nombre)]
    # aucun traitement n'est toujours rejoué à la même place
    for place in range(3):
        assert {repetition[place] for repetition in ordre["repetitions"]} == {f"{nom}/{arrivee}" for nom in noms}


def test_la_grille_est_celle_de_l_etape_15_lue_pour_chaque_facon_de_tenir_les_copies(protocole, etape15):
    lecture, lecture15 = protocole["lecture"], etape15["lecture"]
    assert (lecture["traitements"], lecture["reference"]) == (list(LUS), REFERENCE)
    assert (lecture["duree"], lecture["centile"]) == (lecture15["duree"], lecture15["centile"]) == ("total", 95)
    assert lecture["conditions"] == lecture15["conditions"] == [*flux.CONDITIONS, "plus_court"]
    assert set(lecture) == {"traitements", "reference", "arrivee", "duree", "centile", "conditions", "etape",
                            *lecture["conditions"], *LECTURES}
    # les mots de l'étape 15, sans « par lots »; chaque caméra a son tampon
    for cle in ("memes_verdicts", "avant_l_image_suivante", "budget_par_image", "tenu", "plus_court_budget_depasse",
                "pas_plus_court"):
        assert lecture[cle] == lecture15[cle]
    assert lecture["aucune_image_perdue"] == "aucun tampon n'a écarté d'image"
    assert lecture["plus_court"] == lecture15["plus_court"].replace("du traitement par lots", "du traitement")
    assert lecture["non_suivi"] == lecture15["non_suivi"].replace("du traitement par lots", "du traitement")
    assert "incomplète si la lecture d'un des deux traitements l'est; sinon la meilleure des deux" in lecture["etape"]
    a_cote = protocole["instants_complets"]
    assert a_cote["images"] == 3 and a_cote["plus_court"] == "sur les seules images des instants complets, " + lecture["plus_court"]
    texte = a_plat(PROTOCOLE.read_text())
    assert math.comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "il suffit qu'une façon de tenir les copies le fasse, et le journal dira laquelle" in texte
    assert "cette fois, l'arithmétique n'écarte pas la lecture « tenu ». Rien ne la garantit non plus." in texte
    assert "La machine n'a qu'un moteur neuronal, que les trois copies se partagent" in texte
    assert "La part de chacun dans les 15,2 ms n'est pas connue : aucune étape ne l'a mesurée." in texte


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, publie):
    e15, texte, plage = protocole["etape_15"], a_plat(PROTOCOLE.read_text()), pages._flux_plage
    s = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())
    arrivee, budget = protocole["etape_11"]["arrivee"], pages.nombre(s["budget_ms_par_image"], 1)
    seule, lots = (s["combinaisons"][f"{nom}/{arrivee}"] for nom in (REFERENCE, e15["traitement"]))
    rangs = seule["total_par_rang_de_service"]
    # la question : ce qu'une seule copie donne aujourd'hui, une image à la fois puis en un seul appel
    assert (f"la première image servie sort {plage(rangs['1'])} après sa livraison, la deuxième {plage(rangs['2'])} et la "
            f"troisième {plage(rangs['3'])}, à la médiane; le 95e centile du total est de {plage(seule['total']['p95'])}, "
            f"pour un budget de {budget} ms.") in texte
    assert (f"les trois images coûtent presque trois calculs, {plage(lots['calcul']['mediane'])}, et le 95e centile reste de "
            f"{plage(lots['total']['p95'])}.") in texte
    assert all(2.8 < a / b < 3.0 for a, b in zip(lots["calcul"]["mediane"], seule["calcul"]["mediane"]))
    # l'arithmétique : la première image servie tient dans le budget, et c'est ce que trois copies sans gêne donneraient
    assert (f"Avec une seule copie, le calcul d'une image prend {plage(seule['calcul']['mediane'])} à la médiane (étape "
            "15).") in texte
    assert ("chaque image sortirait comme la première servie aujourd'hui, environ 17 ms après sa livraison") in texte
    assert all(round(valeur) == 17 for valeur in rangs["1"]) and max(rangs["1"]) < s["budget_ms_par_image"]
    # les instants du test sans une image de chaque caméra, d'après le détail publié de l'étape 15
    incomplets, complets = (lots["instants"][groupe]["instants"] for groupe in ("incomplets", "complets"))
    assert set(incomplets) == {213} and {a + b for a, b in zip(incomplets, complets)} == {926}
    assert "213 instants sur 926 n'ont pas une image de chaque caméra (détail publié de l'étape 15)" in texte
    assert "Rien de tout cela n'est une mesure de cette étape." in texte
