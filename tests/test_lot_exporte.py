"""L'étape 16 du journal (un modèle exporté pour un lot de trois images) : son protocole, tel qu'il est écrit avant
toute mesure. Il ne redéfinit rien des étapes 5, 10 et 11, deux exports s'ajoutent et leurs traitements gardent le
lot et l'attente de l'étape 15, les répétitions et leur ordre sont fixés, la grille de l'étape 15 se lit pour chaque
export, et ce qu'il dit connu d'avance se retrouve dans les mesures publiées de l'étape 15."""
import json
import math
import random
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import flux
from inspection import repetitions as rep
from inspection.chemins import RACINE, RESULTATS
from scripts import remplir_readme as pages
from tests.test_un_seul_appel import a_plat

PROTOCOLE = RACINE / "configs" / "lot_exporte.toml"
LECTURES = {"tenu", "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"}
REFERENCE, LOT3, TOURS3 = "coreml_int8", "coreml_int8_lot3", "coreml_int8_tours3"
EXPORTS = (LOT3, TOURS3)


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
    assert set(protocole) == {"mesure", "etape_11", "etape_15", "export", "traitements", "repetitions", "ordre", "lecture",
                              "instants_complets"}
    e11, mesure11 = protocole["etape_11"], etape11["mesure"]
    assert e11["protocole"] == flux.PROTOCOLE.name == "latence_flux.toml"
    assert (e11["dossier"], e11["synthese"]) == (mesure11["dossier"], mesure11["synthese"])
    assert (e11["traitement"], e11["arrivee"]) == (etape11["lecture"]["traitement"], etape11["lecture"]["arrivee"])
    assert (publie / e11["dossier"] / e11["synthese"]).exists()
    # l'étape 15 est rappelée à côté : son dossier, sa synthèse et son traitement par lots sont ceux qu'elle a publiés
    e15, mesure15 = protocole["etape_15"], etape15["mesure"]
    assert (e15["dossier"], e15["synthese"], e15["detail"]) == (mesure15["dossier"], mesure15["synthese"], mesure15["detail"])
    assert e15["traitement"] == etape15["traitements"]["lu"] and (publie / e15["dossier"] / e15["synthese"]).exists()
    # tout s'écrit dans un dossier à part : aucun fichier des étapes 0, 5, 10, 11 et 15 n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == "lot_exporte" and mesure["etape_du_journal"] == 16
    assert mesure["dossier"] not in (mesure11["dossier"], mesure15["dossier"], etape11["etape_10"]["dossier"])
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)} | {
        mesure["synthese"], mesure["modeles"]}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz", "synthese.json",
                       "modeles.json"}
    assert mesure["commande"] == "python scripts/banc_lot_exporte.py"
    texte = a_plat(PROTOCOLE.read_text())
    assert "ce fichier les lit dans configs/latence_flux.toml et n'en redéfinit aucun" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte
    assert "le tableau du journal ne change pas dans cette étape" in texte
    assert "Le résumé du README n'est pas modifié dans cette étape." in texte


def test_deux_exports_et_un_traitement_par_export_avec_le_lot_et_l_attente_de_l_etape_15(protocole, etape11, etape15,
                                                                                        etape5, publie):
    t, export = protocole["traitements"], protocole["export"]
    assert set(t) == {"reference", "lus", *EXPORTS} and (t["reference"], t["lus"]) == (REFERENCE, list(EXPORTS))
    assert export["noms"] == t["lus"] == protocole["lecture"]["traitements"]
    # la référence n'est pas réécrite ici : une image à la fois, telle que le protocole de l'étape 11 la fixe
    reference = etape11["traitements"][REFERENCE]
    assert t["reference"] == protocole["etape_11"]["traitement"] and reference["lot_max"] == 1
    # l'export reprend le moteur et la précision de la référence, et rien d'autre que le lot ne s'y règle
    assert (export["moteur"], export["precision"]) == (etape5["moteur"]["nom"], "int8")
    assert f"{export['moteur']}_{export['precision']}" == reference["moteur"] == REFERENCE
    assert set(export) == {"moteur", "precision", "lot", "dossier_des_modeles", "noms", *EXPORTS}
    assert export["lot"] == etape11["flux"]["cameras"] == 3
    assert [export[nom] for nom in EXPORTS] == [{"passage": "ensemble", "suffixe": "lot3"},
                                                {"passage": "a_tour_de_role", "suffixe": "tours3"}]
    # les modèles s'exportent hors du dépôt, dans un dossier à eux, à côté de ceux de l'étape 10
    assert export["dossier_des_modeles"] != rep.DOSSIER_DES_MODELES
    # le lot et son attente sont ceux de l'étape 15, donc de l'inspection en direct publiée à l'étape 0
    lots15 = etape15["traitements"][etape15["traitements"]["lu"]]
    for nom in EXPORTS:
        assert set(t[nom]) == {"moteur", "lot_max", "regroupement_ms", "lot_fixe"} and t[nom]["moteur"] == nom
        assert (t[nom]["lot_max"], t[nom]["regroupement_ms"]) == (lots15["lot_max"], lots15["regroupement_ms"]) == (3, 10.0)
        assert t[nom]["lot_fixe"] == export["lot"]
    texte = a_plat(PROTOCOLE.read_text())
    assert "ils ne sont pas ajustés pour cette mesure, et aucune autre valeur n'est essayée" in texte
    assert "est complété par des images noires, dont le résultat est jeté : il coûte un lot entier" in texte
    # la forme des modèles est celle de la fiche de l'étape 10, et les sorties sont celles des modèles publiés
    e10 = etape11["etape_10"]
    formes = json.loads((publie / e10["dossier"] / e10["modeles"]).read_text())["formes_fixes"]
    assert (formes["etape1"], formes["etape2"]) == ([480, 640], [640, 640])
    assert "Comme les modèles publiés, ils rendent les sorties brutes du réseau" in texte
    assert "une entrée de forme (3, 3, hauteur, largeur) au lieu de dimensions libres, et rien d'autre n'est changé" in texte
    # ce que le protocole rappelle de l'étape 15 y est écrit
    assert "Ce n'est pas un modèle exporté pour un tenseur de trois images" in a_plat(
        (PROTOCOLE.parent / "un_seul_appel.toml").read_text())
    assert "L'étape 15 l'écrivait : un modèle exporté pour un lot n'était pas essayé." in texte
    # une seule arrivée : celle de caméras qui regardent la même pièce
    assert protocole["etape_11"]["arrivee"] == protocole["lecture"]["arrivee"] == "simultanee"
    # ce qui a été vu avant la mesure est dit, sans durée : un export rend les détections publiées, l'autre non
    assert "l'export « tours3 » rend, pour chaque image, les détections des modèles publiés" in texte
    assert "L'export « lot3 » ne les rend pas toutes" in texte and "« lot3 » est mesuré quand même, tel quel" in texte
    assert "il est lu « non suivi » et n'est pas proposé, quelle que soit sa durée" in texte
    assert "Aucune durée n'a été relevée à cette occasion." in texte


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole, etape11):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    t, arrivee = protocole["traitements"], protocole["etape_11"]["arrivee"]
    noms = [t["reference"], *t["lus"]]
    assert noms == [REFERENCE, LOT3, TOURS3]
    assert nombre == 5 == etape11["repetitions"]["nombre"] == len(ordre["repetitions"])
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    # chaque répétition rejoue les trois traitements, une fois chacun
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # l'ordre de la première répétition est celui du tirage annoncé; chaque suivante commence un cran plus loin
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 16 and "random.Random(16).sample(traitements, 3)" in ordre["tirage"]
    assert ordre["repetitions"] == [[f"{premiere[(rang + cran) % 3]}/{arrivee}" for rang in range(3)]
                                    for cran in range(nombre)]
    # aucun traitement n'est toujours rejoué à la même place
    for place in range(3):
        assert {repetition[place] for repetition in ordre["repetitions"]} == {f"{nom}/{arrivee}" for nom in noms}


def test_la_grille_est_celle_de_l_etape_15_lue_pour_chaque_export(protocole, etape11, etape15):
    lecture, lecture15 = protocole["lecture"], etape15["lecture"]
    assert (lecture["traitements"], lecture["reference"]) == (list(EXPORTS), REFERENCE)
    assert (lecture["duree"], lecture["centile"]) == (lecture15["duree"], lecture15["centile"]) == ("total", 95)
    assert lecture["conditions"] == lecture15["conditions"] == [*flux.CONDITIONS, "plus_court"]
    assert set(lecture) == {"traitements", "reference", "arrivee", "duree", "centile", "conditions", "etape",
                            *lecture["conditions"], *LECTURES}
    # les mots de l'étape 15, sans « par lots » : chaque export se lit face à la référence
    for cle in ("aucune_image_perdue", "memes_verdicts", "avant_l_image_suivante", "budget_par_image", "tenu",
                "plus_court_budget_depasse", "pas_plus_court"):
        assert lecture[cle] == lecture15[cle]
    assert lecture["plus_court"] == lecture15["plus_court"].replace("du traitement par lots", "du traitement")
    assert lecture["non_suivi"] == lecture15["non_suivi"].replace("du traitement par lots", "du traitement")
    assert "incomplète si la lecture d'un des deux exports l'est; sinon la meilleure des deux" in lecture["etape"]
    a_cote = protocole["instants_complets"]
    assert a_cote["images"] == 3 and a_cote["plus_court"] == "sur les seules images des instants complets, " + lecture["plus_court"]
    texte = a_plat(PROTOCOLE.read_text())
    assert math.comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "il suffit qu'un export le fasse sans changer les verdicts" in texte
    assert "La lecture « tenu » n'est donc pas attendue" in texte
    assert "Rien ne garantit qu'un modèle exporté pour trois images coûte moins que trois calculs" in texte
    assert "La lecture de l'étape ne se fait pas sur ce constat." in texte
    assert "Aucune évaluation hors ligne n'est refaite avec eux" in texte


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, etape11, publie):
    e15, texte, plage = protocole["etape_15"], a_plat(PROTOCOLE.read_text()), pages._flux_plage
    s = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())
    arrivee, budget = protocole["etape_11"]["arrivee"], pages.nombre(s["budget_ms_par_image"], 1)
    seule, lots = (s["combinaisons"][f"{nom}/{arrivee}"] for nom in (REFERENCE, e15["traitement"]))
    # la question : ce que l'étape 15 a mesuré pour le lot donné aux modèles exportés pour une image
    assert (f"le lot coûtait près de trois calculs, {plage(lots['calcul']['mediane'])} à la médiane contre "
            f"{plage(seule['calcul']['mediane'])} pour une image. Le 95e centile du total restait de "
            f"{plage(lots['total']['p95'])}, contre {plage(seule['total']['p95'])} une image à la fois, pour un budget de "
            f"{budget} ms.") in texte
    assert all(2.8 < a / b < 3.0 for a, b in zip(lots["calcul"]["mediane"], seule["calcul"]["mediane"]))
    # l'arithmétique du budget : le lot entier en 22 ms environ, soit 7 ms par image, quand une image en prend 15
    assert (f"Une image à la fois, le calcul prend {plage(seule['calcul']['mediane'])} à la médiane : pour que le 95e "
            f"centile du total tienne dans {budget} ms, il faudrait le lot entier en 22 ms environ, soit 7 ms par "
            "image") in texte
    assert int(s["budget_ms_par_image"]) == 22 and int(s["budget_ms_par_image"] / 3) == 7
    # les instants du test : complets ou non, d'après le détail publié de l'étape 15
    complets, incomplets = (lots["instants"][groupe] for groupe in ("complets", "incomplets"))
    assert set(complets["instants"]) == {713} and set(incomplets["instants"]) == {926 - 713}
    assert set(incomplets["images"]) == {283} and set(lots["images"]["traitees"]) == {2422}
    assert ("713 instants sur 926 en ont trois, soit 283 images sur 2 422 dans un instant incomplet") in texte
    assert "Rien de tout cela n'est une mesure de cette étape." in texte
