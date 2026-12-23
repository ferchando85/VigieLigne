"""L'étape 20 du journal (le recadrage sur plusieurs fils).

Son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 11 et 19; seul change le
nombre de fils dont OpenCV se sert dans chaque copie; les répétitions et leur ordre sont fixés; la grille lit d'abord
si les résultats sortent plus tôt; ce qui est relevé à côté est fixé d'avance; et ce qu'il dit connu d'avance se
retrouve dans les mesures publiées de l'étape 19."""
import json
import math
import random
import re
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import copies_du_moteur, flux, parts_du_calcul, repetitions, un_seul_appel
from inspection.chemins import RACINE, RESULTATS
from scripts import remplir_readme as pages
from tests.test_un_seul_appel import a_plat

PROTOCOLE = RACINE / "configs" / "recadrage_fils.toml"
LECTURES = {"plus_court_budget_tenu", "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"}
REFERENCE, LU = "coreml_int8_processus_320_decodage_decale", "coreml_int8_processus_320_recadrage_fils"
MOTEUR, CHAINE = "coreml_int8_320", "320_640"
SEULE_A_L_ETAPE_19 = "coreml_int8_320_une_copie"
COLONNES = ["chaine", "etape1", "etape1_preparation", "etape1_moteur", "etape1_suite", "recadrage", "etape2",
            "etape2_preparation", "etape2_moteur", "etape2_suite", "appels_etape2"]
TITRE = "### Étape 20 : le recadrage sur plusieurs fils\n"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    """Le protocole de l'étape 11, que celui-ci lit à travers celui de l'étape 19 sans rien en redéfinir."""
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_11"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape19(protocole):
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_19"]["protocole"]).read_text())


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


def synthese_publiee(publie, declaration):
    return json.loads((publie / declaration["dossier"] / declaration["synthese"]).read_text())


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_11_et_19(protocole, etape11, etape19, publie):
    assert set(protocole) == {"mesure", "etape_11", "etape_19", "traitements", "recadrage", "repetitions", "ordre",
                              "lecture", "instants_complets", "parts", "livraisons"}
    # le flux et l'arrivée : ceux que l'étape 19 lit dans le protocole de l'étape 11
    e11 = protocole["etape_11"]
    assert e11 == {"protocole": flux.PROTOCOLE.name, "arrivee": etape11["lecture"]["arrivee"]} == etape19["etape_11"]
    # l'étape 19 : le traitement qu'elle a lu, et que sa lecture retient, est la référence de cette étape
    e19, mesure19 = protocole["etape_19"], etape19["mesure"]
    assert e19["protocole"] == parts_du_calcul.PROTOCOLE.name == "parts_du_calcul.toml"
    assert (e19["dossier"], e19["synthese"]) == (mesure19["dossier"], mesure19["synthese"])
    assert e19["traitement"] == etape19["traitements"]["lus"][0] == etape19["lecture"]["traitements"][0] == REFERENCE
    synthese19 = synthese_publiee(publie, e19)
    assert synthese19["lecture"]["etape"] == un_seul_appel.TENU and synthese19["lecture"]["retenus"] == [REFERENCE]
    # tout s'écrit dans un dossier à part : aucun fichier des autres étapes n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == mesure["nom"] == "recadrage_fils" and mesure["etape_du_journal"] == 20
    assert mesure["dossier"] not in (mesure19["dossier"], etape11["mesure"]["dossier"], etape11["etape_10"]["dossier"],
                                     "copies_a_320", "copies_du_moteur", "moins_de_pixels", "lot_exporte", "un_seul_appel")
    assert not (publie / mesure["dossier"]).exists() or (publie / mesure["dossier"] / mesure["synthese"]).exists()
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)} | {mesure["synthese"]}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz", "synthese.json"}
    assert mesure["commande"] == "python scripts/banc_recadrage_fils.py"
    texte = a_plat(PROTOCOLE.read_text())
    assert "ce fichier les lit dans configs/parts_du_calcul.toml et n'en redéfinit aucun" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "Rien n'est exporté ni réentraîné ici." in texte
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte
    assert "le tableau du journal ne change pas dans cette étape" in texte
    assert "Le résumé du README n'est pas modifié dans cette étape." in texte
    assert "Les mesures des étapes 0, 5, 10 à 12 et 15 à 19 ne sont pas réécrites : tout s'écrit dans un dossier à part." in texte
    # le rejeu qui décode après le calcul sert aux deux exécutions, sans être adopté par cette étape
    assert ("c'est le rejeu que l'étape 19 propose pour les prochaines mesures. S'en servir ici ne l'adopte pas : les "
            "mesures des étapes 11 à 19 ne sont pas réécrites, et la référence est rejouée dans les mêmes répétitions") in texte
    assert ("Le rejeu qui décode après le calcul est alors proposé pour les prochaines mesures de l'inspection en "
            "direct") in a_plat((PROTOCOLE.parent / e19["protocole"]).read_text())


def test_seul_change_le_nombre_de_fils_d_opencv_dans_chaque_copie(protocole, etape11, etape19):
    t, texte = protocole["traitements"], a_plat(PROTOCOLE.read_text())
    assert set(t) == {"reference", "lus", LU} and (t["reference"], t["lus"]) == (REFERENCE, [LU])
    assert t["lus"] == protocole["lecture"]["traitements"] and protocole["lecture"]["reference"] == REFERENCE
    # la référence n'est pas réécrite ici : c'est le traitement que l'étape 19 a lu, le rejeu décodant après le calcul
    de_reference = etape19["traitements"][REFERENCE]
    assert de_reference == {"moteur": MOTEUR, "chaine": CHAINE, "copies": copies_du_moteur.PROCESSUS, "lot_max": 1,
                            "regroupement_ms": 0.0, "decodage_apres_periodes": 0.5}
    # le traitement lu : le même, sauf les fils d'OpenCV dans chaque copie
    assert t[LU] == {**de_reference, "recadrage": "fils"}
    recadrage = protocole["recadrage"]
    assert set(recadrage) == {"chaine", "fils", "image", "reste"}
    assert recadrage["chaine"] == "inspection.recadrage_fils:ChaineAuRecadrageEnFils" != protocole["parts"]["releve"]
    assert "octet pour octet" in recadrage["image"] and "octet pour octet" in recadrage["reste"]
    assert "une fois les deux modèles chargés, pour tout le processus de la copie" in recadrage["fils"]
    # le recadrage publié : un appel à OpenCV, dont l'interpolation ne change pas
    source = (RACINE / "inspection" / "recadrage.py").read_text()
    assert source.count("cv2.resize(") >= 1 and set(re.findall(r"interpolation=cv2\.(\w+)", source)) == {"INTER_AREA"}
    assert "La chaîne publiée recadre en un appel à OpenCV (inspection/recadrage.py, recadrer), sur un seul fil." in texte
    assert ("Dans le traitement lu, chaque copie rend à OpenCV ses fils une fois ses deux modèles chargés. Le réglage "
            "vaut pour le processus entier : il est fait une fois, au chargement de la copie, et non autour de chaque "
            "recadrage.") in texte
    assert ("Deux calculs de la chaîne passent par OpenCV : le recadrage, et la mise à l'échelle de l'image que la "
            "bibliothèque fait avant chaque appel d'un modèle. Les deux se calculent alors sur plusieurs fils.") in texte
    assert ("Le carré recadré est le même, octet pour octet : OpenCV découpe l'image de sortie en bandes de lignes, "
            "chaque bande est calculée par la même fonction, et aucune ne dépend d'une autre; l'image mise à l'échelle "
            "est la même, elle aussi. Les deux modèles reçoivent donc les mêmes images et rendent les mêmes détections : "
            "ni le seuil ni les verdicts hors ligne ne sont rejugés.") in texte
    # ce qui n'est pas essayé : tout ce qui changerait les pixels que l'étape 2 reçoit
    assert ("Aucune autre façon de recadrer n'est essayée : une autre interpolation ou un carré d'une autre taille "
            "changerait les pixels que l'étape 2 reçoit, donc peut-être les verdicts; ce serait une autre étape, jugée "
            "d'abord hors ligne.") in texte
    assert ("Ce qui n'est pas rejoué : une seule copie du moteur, la chaîne à 640 px, et le rejeu qui décode pendant le "
            "calcul.") in texte
    assert ("ni la priorité des processus, ni le nombre de fils. OpenCV prend ceux qu'il se donne lui-même, et Core ML "
            "choisit les siens.") in texte
    # une seule arrivée : celle de caméras qui regardent la même pièce
    assert protocole["etape_11"]["arrivee"] == protocole["lecture"]["arrivee"] == "simultanee"
    # ce qui a été vu avant la mesure est dit, sans durée
    assert ("qu'OpenCV y est construit avec de quoi calculer sur plusieurs fils, et qu'il n'en utilise qu'un une fois "
            "Ultralytics chargé; que, sur des images du test, le carré recadré et l'image mise à l'échelle par la "
            "bibliothèque sont les mêmes, octet pour octet, sur un fil et sur plusieurs; et que trois processus chargeant "
            "la chaîne au recadrage sur plusieurs fils rendent, pour chaque image, les détections de la chaîne "
            "publiée") in texte
    assert "Aucune durée n'a été relevée à cette occasion." in texte
    # ce que la mesure ne dira pas : elle dépend des cœurs libres de la machine
    assert ("Ce que plusieurs fils donnent dépend des cœurs libres : sur une machine qui en a moins, ou sur un poste dont "
            "les cœurs sont pris par autre chose, la mesure serait à refaire.") in texte


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole, etape11):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    noms, arrivee = [REFERENCE, LU], protocole["etape_11"]["arrivee"]
    assert nombre == 5 == etape11["repetitions"]["nombre"] == len(ordre["repetitions"])
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    # chaque répétition rejoue les deux exécutions, une fois chacune
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # l'ordre de la première répétition est celui du tirage annoncé; chaque suivante commence par l'autre traitement
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 20 and "random.Random(20).sample(traitements, 2)" in ordre["tirage"]
    assert ordre["repetitions"] == [[f"{premiere[(rang + cran) % 2]}/{arrivee}" for rang in range(2)]
                                    for cran in range(nombre)]
    # aucune exécution n'est toujours rejouée à la même place
    for place in range(2):
        assert {repetition[place] for repetition in ordre["repetitions"]} == {f"{nom}/{arrivee}" for nom in noms}
    assert "chaque répétition suivante commence par l'autre traitement" in a_plat(PROTOCOLE.read_text())


def test_la_grille_lit_d_abord_si_les_resultats_sortent_plus_tot(protocole, etape19, publie):
    lecture, lecture19 = protocole["lecture"], etape19["lecture"]
    assert (lecture["traitements"], lecture["reference"]) == ([LU], REFERENCE)
    assert (lecture["duree"], lecture["centile"]) == ("total", 95)
    assert lecture["conditions"] == lecture19["conditions"] == [*flux.CONDITIONS, "plus_court"]
    assert set(lecture) == {"traitements", "reference", "arrivee", "duree", "centile", "conditions", "etape",
                            *lecture["conditions"], *LECTURES}
    # les conditions sont celles de l'étape 19, mot pour mot; les lectures, non : « tenu » seul n'en est plus une
    for cle in (*lecture["conditions"], "arrivee", "duree", "centile", "etape", "plus_court_budget_depasse", "non_suivi",
                "incomplete"):
        assert lecture[cle] == lecture19[cle], cle
    assert "tenu" in lecture19 and "tenu" not in lecture
    assert lecture["plus_court_budget_tenu"] == (
        "aucune image perdue, les mêmes verdicts et le budget par image, à chacune des 5 répétitions; et les 5 95e "
        "centiles du total tous sous les 5 de la référence")
    assert lecture["pas_plus_court"] == lecture19["pas_plus_court"] + ", que le budget soit tenu ou non"
    # pourquoi une autre grille : à l'étape 19, le traitement qui sert ici de référence tient déjà le budget
    s19 = synthese_publiee(publie, protocole["etape_19"])
    reference = s19["combinaisons"][f"{REFERENCE}/simultanee"]
    assert reference["lecture"] == flux.TENU and max(reference["total"]["p95"]) < s19["budget_ms_par_image"]
    texte = a_plat(PROTOCOLE.read_text())
    assert ("À l'étape 19, le traitement qui sert ici de référence tient déjà le budget : la grille des étapes 15 à 19, "
            "qui lit « tenu » dès que le budget l'est, ne dirait rien du recadrage. Celle-ci lit donc d'abord si les "
            "résultats sortent plus tôt") in texte
    assert ("« Pas plus court » : (a), (b) et (c) à chacune des 5 répétitions, et (e) ne tient pas, que le budget soit "
            "tenu ou non. « Plus court, budget tenu » : (a), (b) et (d) à chacune, et (e) tient. « Plus court, budget "
            "dépassé » : (a), (b) et (c) à chacune, (e) tient, et (d) ne tient pas à chacune.") in texte
    # un seul traitement lu : la lecture de l'étape est la sienne
    assert lecture["etape"] == "celle du traitement lu"
    assert protocole["instants_complets"] == etape19["instants_complets"]
    assert math.comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "La lecture de l'étape est celle de ce traitement." in texte
    # ce qui suivra : rien n'est adopté dans cette étape, et la chaîne publiée garde son recadrage
    assert ("le recadrage sur plusieurs fils est proposé avec la copie par caméra dont l'étape 1 passe à 320 px, sans "
            "être adopté. Adopter ce traitement reste une étape à elle, décidée à part : la chaîne dont l'étape 1 passe à "
            "320 px n'est pas jugée dans les plis officiels, et le rejeu qui décode après le calcul n'est pas adopté non "
            "plus. La chaîne publiée garde son recadrage sur un fil.") in texte
    assert ("« Pas plus court » ou « non suivi » : l'hypothèse est écartée et reste écrite, avec sa mesure, et le "
            "recadrage reste sur un fil partout.") in texte


def test_ce_qui_est_releve_a_cote_est_fixe_d_avance(protocole, etape19):
    parts, livraisons, texte = protocole["parts"], protocole["livraisons"], a_plat(PROTOCOLE.read_text())
    parts19, livraisons19 = etape19["parts"], etape19["livraisons"]
    # les parts et les familles sont celles de l'étape 19, relevées par la même chaîne pour la référence
    assert parts["colonnes"] == COLONNES == parts19["colonnes"] and parts["familles"] == ["moteur", "autour", "remise"]
    assert parts["releve"] == parts19["releve"] == "inspection.parts_du_calcul:ChaineChronometree"
    for cle in ("familles", "moteur", "autour", "remise", "images", "chiffre"):
        assert parts[cle] == parts19[cle], cle
    assert (parts["images"], parts["chiffre"]) == ("instants_complets", "mediane")
    assert set(parts) == {"releve", "colonnes", "familles", "images", "chiffre", "retire", "par_camera", "regle",
                          *parts["familles"]}
    assert "allongement" in parts19 and "allongement" not in parts        # aucune seule copie n'est rejouée ici
    assert "la médiane de la référence moins la médiane avec le recadrage sur plusieurs fils" in parts["retire"]
    assert parts["par_camera"] == "pour chaque caméra, la médiane du recadrage sur les images des instants complets"
    assert {cle: livraisons[cle] for cle in ("colonnes", "decodage", "retard", "ecart")} == {
        cle: livraisons19[cle] for cle in ("colonnes", "decodage", "retard", "ecart")}
    assert set(livraisons) == {"colonnes", "decodage", "retard", "ecart", "regle"}
    # aucune règle ne se lit sur ces chiffres : la grille ne lit que le 95e centile du total
    assert parts["regle"].startswith("aucune") and livraisons["regle"].startswith("aucune")
    assert ("Aucune règle ne se lit sur ces chiffres : ils disent si le recadrage raccourcit, et si les autres parts "
            "s'allongent pendant que ses fils tournent.") in texte
    assert "Les médianes des parts ne s'additionnent pas exactement : le journal donne chacune telle qu'elle est." in texte
    # ce que le recadrage relevé compte, pour le traitement lu
    assert ("La chaîne au recadrage sur plusieurs fils relève ses parts comme celle de la référence : le recadrage y "
            "est relevé à part de la préparation de chaque appel, qui passe elle aussi par OpenCV.") in texte
    assert ("Si, avec le recadrage sur plusieurs fils, les trois caméras ne livrent plus ensemble comme avec la "
            "référence, le journal l'écrit à côté de la lecture.") in texte
    assert ("la médiane du calcul, de chaque famille et de chaque part; ce que le recadrage sur plusieurs fils retire à "
            "chacune; et la médiane du recadrage pour chaque caméra") in texte


def connu_d_avance(protocole, publie):
    """Ce que les mesures publiées de l'étape 19 disent déjà du recadrage, recalculé à partir de sa synthèse et de
    ses détails : pour le traitement qui sert ici de référence, aux instants complets, le calcul, le recadrage et
    l'appel au moteur de l'étape 2, puis le recadrage et cet appel caméra par caméra; et le recadrage avec une seule
    copie."""
    e19 = protocole["etape_19"]
    s19 = synthese_publiee(publie, e19)
    reference, seule = (s19["combinaisons"][f"{nom}/simultanee"] for nom in (REFERENCE, SEULE_A_L_ETAPE_19))
    connu = {"budget": s19["budget_ms_par_image"], "reference": reference, "seule": seule, "recadrage": {}, "moteur2": {}}
    rangs = {colonne: COLONNES.index(colonne) for colonne in ("recadrage", "etape2_moteur")}
    for numero in range(1, 6):
        detail = repetitions.lire_le_detail(publie / e19["dossier"] / f"detail_{numero}.json.gz")
        execution = next(e for e in detail["executions"] if e["traitement"] == REFERENCE)
        complets, series = parts_du_calcul._instants_complets(execution["images"], 3), {}
        for image, ligne in zip(execution["images"], execution["parts"]["images"]):
            if image[0] in complets:
                series.setdefault(image[1], []).append(ligne)
        for camera, lignes in series.items():
            for cle, colonne in (("recadrage", "recadrage"), ("moteur2", "etape2_moteur")):
                connu[cle].setdefault(camera, []).append(
                    flux.resumer([ligne[rangs[colonne]] for ligne in lignes])["mediane"])
    return connu


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, publie):
    texte, plage, connu = a_plat(PROTOCOLE.read_text()), pages._flux_plage, connu_d_avance(protocole, publie)
    parts, recadrage, moteur2 = connu["reference"]["parts"], connu["recadrage"], connu["moteur2"]
    assert sorted(recadrage) == sorted(moteur2) == [0, 1, 2] and all(len(valeurs) == 5 for valeurs in recadrage.values())
    # la question : ce que l'étape 19 a relevé pour le recadrage, avec une copie par caméra et le rejeu décodant après
    assert (f"ce recadrage prend {plage(parts['recadrage'])} à la médiane, sur un calcul de {plage(parts['calcul'])} : "
            "c'est la plus grosse part du calcul hors des appels au moteur") in texte
    hors_des_appels = ("etape1_preparation", "etape1_suite", "etape2_preparation", "etape2_suite", "remise")
    assert all(min(parts["recadrage"]) > max(parts[part]) for part in hors_des_appels)
    # une des trois caméras : son recadrage prend plus de temps que son appel au moteur de l'étape 2
    lente = max(recadrage, key=lambda camera: min(recadrage[camera]))
    assert (f"Pour une des trois caméras, il prend {plage(recadrage[lente])}, plus que l'appel au moteur de l'étape "
            "2.") in texte
    assert min(recadrage[lente]) > max(moteur2[lente])
    assert all(max(recadrage[camera]) < min(moteur2[camera]) for camera in recadrage if camera != lente)
    # ce qui était connu avant la mesure : les mêmes chiffres, et le recadrage caméra par caméra
    assert (f"un calcul de {plage(parts['calcul'])}, dont {plage(parts['recadrage'])} pour le recadrage et "
            f"{plage(parts['etape2_moteur'])} pour l'appel au moteur de l'étape 2; par caméra, un recadrage de "
            f"{plage(recadrage[0])}, de {plage(recadrage[1])} et de {plage(recadrage[2])}; et un 95e centile du total de "
            f"{plage(connu['reference']['total']['p95'])}, sous le budget à chaque répétition") in texte
    assert max(connu["reference"]["total"]["p95"]) < connu["budget"]
    # avec une seule copie, le recadrage prend à peu près le même temps
    de_la_seule = connu["seule"]["parts"]["recadrage"]
    assert (f"Avec une seule copie, le recadrage prend {plage(de_la_seule)} : il ne s'allonge presque pas quand trois "
            "copies calculent ensemble.") in texte
    assert 0 < max(parts["recadrage"]) - min(de_la_seule) < 0.2
    # la borne, qui n'est pas une prévision, et ce que l'arithmétique ne dit pas
    assert ("Même si le recadrage ne prenait plus rien, le calcul ne perdrait à la médiane que ce que le recadrage y "
            "prend : c'est une borne, pas une prévision.") in texte
    assert ("Rien ne dit ce que plusieurs fils donnent pendant que trois copies calculent : ils partagent les cœurs de la "
            "machine avec elles et avec ce qui y tourne déjà, et ils peuvent allonger les autres parts. L'arithmétique "
            "n'annonce aucune lecture.") in texte
    assert "Rien de tout cela n'est une mesure de cette étape." in texte
