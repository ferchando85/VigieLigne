"""L'étape 20 du journal (le recadrage sur plusieurs fils).

D'abord son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 11 et 19; seul change
le nombre de fils dont OpenCV se sert dans chaque copie; les répétitions et leur ordre sont fixés; la grille lit
d'abord si les résultats sortent plus tôt; ce qui est relevé à côté est fixé d'avance; et ce qu'il dit connu d'avance
se retrouve dans les mesures publiées de l'étape 19.

Puis le code, sans Core ML ni jeu de données : OpenCV retrouve ses fils une fois pour toutes; le carré recadré est le
même, octet pour octet, sur un fil ou sur plusieurs; la chaîne au recadrage sur plusieurs fils fait les mêmes appels
que la chaîne publiée, avec les mêmes images, et trois copies d'un même processus calculent ensemble; ce que l'étape
relit de l'étape 19; les répétitions avec des rejeux d'imitation (l'ordre, la reprise, l'échec, l'essai), la synthèse,
le calcul part par part, le recadrage par caméra et chaque lecture de la grille; la commande; un rejeu avec de vrais
processus sur un jeu d'imitation; et ce que les pages en écriront, avant la mesure comme après, sans adoucir aucune
lecture.

Enfin la mesure publiée : elle se relit à partir de son détail, et ce que le journal en écrit à la main se retrouve
dans les fichiers publiés."""
import functools
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import tomllib
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import copies_a_320, copies_du_moteur, flux, lot_exporte, parts_du_calcul, recadrage, repetitions
from inspection import recadrage_fils as etape
from inspection import un_seul_appel
from inspection.chaine import ChaineInspection
from inspection.chemins import RACINE, RESULTATS
from scripts import banc_flux
from scripts import banc_recadrage_fils as commande
from scripts import remplir_readme as pages
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures
from tests.imitation import PASSAGES, fabriquer
from tests.test_latence_flux import releve, sans_verifier
from tests.test_parts_du_calcul import IMITATION, FauxModele
from tests.test_parts_du_calcul import preparer as preparer_l_etape_19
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


# ------------------------------------------------------------------ les fils d'OpenCV, et le recadrage sur plusieurs fils
BOITES = ([400, 300, 1500, 1400], [0, 0, 700, 500], [1800, 1200, 2456, 1842], [1000, 100, 1300, 1700])
ARGUMENTS = ("etape1.mlpackage", "etape2.mlpackage", "cpu", 320, 640)      # comme le rejeu construit chaque copie


@functools.cache
def image_d_essai():
    """Une image de la taille de celles des caméras, dont aucun pixel ne se déduit de ses voisins."""
    return np.random.default_rng(20).integers(0, 256, (1842, 2456, 3), dtype=np.uint8)


@pytest.fixture()
def un_seul_fil(monkeypatch):
    """OpenCV réglé comme Ultralytics le règle en se chargeant : un seul fil. Rend les réglages demandés à OpenCV
    pendant le test, le nombre de fils qu'OpenCV avait à chaque réduction, et le nombre de fils qu'il se donne
    lui-même sur cette machine. Après le test, OpenCV retrouve le réglage qu'il avait avant."""
    avant, regler, reduire = cv2.getNumThreads(), cv2.setNumThreads, cv2.resize
    regler(-1)
    disponibles = cv2.getNumThreads()
    regler(0)
    reglages, fils = [], []
    monkeypatch.setattr(cv2, "setNumThreads", lambda nombre: reglages.append(nombre) or regler(nombre))
    monkeypatch.setattr(cv2, "resize", lambda *a, **o: fils.append(cv2.getNumThreads()) or reduire(*a, **o))
    yield types.SimpleNamespace(reglages=reglages, fils=fils, disponibles=disponibles)
    regler(avant)


def test_opencv_retrouve_ses_fils_une_fois_pour_toutes(protocole, un_seul_fil, monkeypatch):
    o = un_seul_fil
    # la chaîne que le protocole nomme pour le traitement lu est celle qui règle OpenCV à son chargement
    module, nom = protocole["recadrage"]["chaine"].split(":")
    assert getattr(sys.modules[module], nom) is etape.ChaineAuRecadrageEnFils
    assert "rendre_ses_fils_a_opencv()" in Path(etape.__file__).read_text().split("class ChaineAuRecadrageEnFils")[1]
    assert cv2.getNumThreads() == 1 and o.disponibles >= 1
    # du réglage d'Ultralytics aux fils que la machine donne : un seul réglage, celui qu'OpenCV se donne lui-même
    assert etape.rendre_ses_fils_a_opencv() == (1, o.disponibles) and o.reglages == [-1]
    assert cv2.getNumThreads() == o.disponibles
    # si OpenCV a déjà ses fils, rien n'est touché : une seconde copie du même processus ne règle plus rien
    monkeypatch.setattr(cv2, "getNumThreads", lambda: 4)
    assert etape.rendre_ses_fils_a_opencv() == (4, 4) and o.reglages == [-1]
    # rien ne retire ses fils à OpenCV ensuite, et le code publié des étapes d'avant ne les règle nulle part
    source = Path(etape.__file__).read_text()
    assert source.count("cv2.setNumThreads(") == 1 == source.count("cv2.setNumThreads(-1)")
    for module in (recadrage, parts_du_calcul, copies_du_moteur, sys.modules[ChaineInspection.__module__]):
        assert "setNumThreads" not in Path(module.__file__).read_text()


def test_le_carre_recadre_est_le_meme_octet_pour_octet_sur_un_fil_ou_sur_plusieurs(un_seul_fil):
    o = un_seul_fil
    image = image_d_essai()
    sur_un_fil = [recadrage.recadrer(image, boite, 1.25, 640) for boite in BOITES]
    assert (o.reglages, o.fils) == ([], [1] * 4)                    # le recadrage publié ne règle rien
    assert len({carre.tobytes() for carre, _ in sur_un_fil}) == 4
    etape.rendre_ses_fils_a_opencv()
    for (attendu, fenetre), boite in zip(sur_un_fil, BOITES):
        for _ in range(3):
            rendu, la_meme = recadrage.recadrer(image, boite, 1.25, 640)
            assert la_meme == fenetre and fenetre[2] > 640 and rendu.shape == attendu.shape == (640, 640, 3)
            assert rendu.dtype == attendu.dtype == np.uint8 and rendu.tobytes() == attendu.tobytes()
    # la réduction a tourné avec les fils de la machine, sans qu'aucun réglage change d'une image à l'autre
    assert o.fils[4:] == [o.disponibles] * 12 and o.reglages == [-1]
    # le recadrage est celui qui est publié : un appel à OpenCV, la même interpolation
    source = Path(recadrage.__file__).read_text()
    assert source.count("cv2.resize(") == 1 and "interpolation=cv2.INTER_AREA" in source


class ModeleQuiGardeSesImages(FauxModele):
    """Le modèle d'imitation de l'étape 19, qui repère deux pièces dans une image de caméra et garde l'empreinte de
    chaque image reçue."""

    def __init__(self, fichier, task=None):
        super().__init__(fichier, task)
        self.recues = []
        if "etape1" in self.fichier:
            self.boites = [[400, 300, 1500, 1400, 0.9, 0], [1700, 900, 2400, 1800, 0.6, 0]]

    def predict(self, image, **options):
        self.recues.append(hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest())
        return super().predict(image, **options)


@pytest.fixture()
def modeles_d_imitation(monkeypatch):
    """Les chaînes se construisent comme le rejeu les construit, avec des modèles d'imitation à la place de ceux de
    la bibliothèque."""
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=ModeleQuiGardeSesImages))


def test_la_chaine_au_recadrage_sur_plusieurs_fils_fait_les_memes_appels_avec_les_memes_images(modeles_d_imitation,
                                                                                               un_seul_fil):
    o = un_seul_fil
    publiee, chronometree = ChaineInspection(*ARGUMENTS), parts_du_calcul.ChaineChronometree(*ARGUMENTS)
    image = image_d_essai()
    attendu, releve_19 = publiee.traiter(image), chronometree.traiter(image)
    # les chaînes publiées ne règlent pas OpenCV : deux recadrages par image, sur un fil
    assert (o.reglages, o.fils) == ([], [1] * 4) and cv2.getNumThreads() == 1
    # celle de l'étape rend ses fils à OpenCV en se chargeant, une fois, et garde ce qu'elle a trouvé et laissé
    en_fils = etape.ChaineAuRecadrageEnFils(*ARGUMENTS)
    assert o.reglages == [-1] and en_fils.fils_d_opencv == (1, o.disponibles) == (1, cv2.getNumThreads())
    assert etape.ChaineAuRecadrageEnFils.__mro__[1:3] == (parts_du_calcul.ChaineChronometree, ChaineInspection)
    # elle ne redéfinit que son chargement : le recadrage, les appels aux modèles et le relevé des parts sont publiés
    assert {nom for nom, valeur in vars(etape.ChaineAuRecadrageEnFils).items() if callable(valeur)} == {"__init__"}
    rendu = en_fils.traiter(image)
    assert o.reglages == [-1] and o.fils[4:] == [o.disponibles] * 2 and cv2.getNumThreads() == o.disponibles
    # les mêmes détections, les mêmes appels aux deux modèles, et les mêmes images, octet pour octet
    assert rendu["detections"] == attendu["detections"] == releve_19["detections"] and len(rendu["detections"]) == 2
    for nom in etape.ETAPES:
        le_publie, le_releve, le_sien = (getattr(chaine, nom) for chaine in (publiee, chronometree, en_fils))
        assert le_publie.appels == le_releve.appels == le_sien.appels and le_publie is not le_sien
        assert le_publie.recues == le_releve.recues == le_sien.recues
    assert len(en_fils.etape1.recues) == 1 and len(set(en_fils.etape2.recues)) == 2
    assert [forme for forme, _ in en_fils.etape2.appels] == [(640, 640, 3)] * 2
    assert [options for _, options in en_fils.etape2.appels] == [
        {"imgsz": 640, "conf": publiee.conf2, "device": "cpu", "verbose": False}] * 2
    # elle relève ses parts comme la chaîne de l'étape 19, le recadrage à part
    assert set(rendu["ms"]) == set(releve_19["ms"]) == {*attendu["ms"], "parts"}
    parts = rendu["ms"]["parts"]
    assert list(parts) == COLONNES == list(etape.COLONNES) and parts["appels_etape2"] == 2
    assert parts["recadrage"] == rendu["ms"]["recadrage"] > 0
    assert parts["chaine"] + 0.02 >= parts["etape1"] + parts["recadrage"] + parts["etape2"]
    # une image sans pièce : aucun recadrage, et OpenCV n'est pas réglé de nouveau
    o.fils.clear()
    assert en_fils.traiter(np.zeros((240, 320, 3), dtype=np.uint8))["detections"] == [] and (o.reglages, o.fils) == ([-1], [])


def test_trois_copies_d_un_meme_processus_calculent_ensemble_sans_rien_regler(modeles_d_imitation, un_seul_fil):
    """Le réglage d'OpenCV vaut pour tout le processus : trois copies qui le partagent, chacune dans son fil, ne le
    changent pas pendant qu'une autre calcule."""
    o = un_seul_fil
    image = image_d_essai()
    attendu = ChaineInspection(*ARGUMENTS).traiter(image)["detections"]
    o.fils.clear()
    depart = threading.Barrier(3)

    def une_copie(_):
        chaine = etape.ChaineAuRecadrageEnFils(*ARGUMENTS)
        depart.wait(timeout=30)
        return [chaine.traiter(image)["detections"] for _ in range(4)], chaine.etape2.recues

    with ThreadPoolExecutor(3) as fils_des_copies:
        rendus = list(fils_des_copies.map(une_copie, range(3)))
    # un seul réglage pour les trois copies (une machine qui ne donne qu'un fil est réglée autant de fois, sans effet)
    assert set(o.reglages) == {-1} and (len(o.reglages) == 1 or o.disponibles == 1)
    assert o.fils == [o.disponibles] * 24 and cv2.getNumThreads() == o.disponibles
    for detections, recues in rendus:
        assert detections == [attendu] * 4 and len(recues) == 8 and len(set(recues)) == 2
    assert len({tuple(recues) for _, recues in rendus}) == 1


# ------------------------------------------------------------------ la commande, avec des rejeux d'imitation
INSTANTS = 12                       # instants par passage dans le rejeu d'imitation : dix à trois images, un à deux, un à une
IMAGES = 10 * 3 + 2 + 1             # images par passage
CALCUL = {REFERENCE: 14.0, LU: 12.5}                            # le calcul d'une image, en ms
RECADRAGES = {REFERENCE: (4.6, 3.3, 5.5), LU: (2.7, 2.0, 3.4)}  # le recadrage de chaque caméra, en ms
REMISE = 0.4                        # ce que la remise prend au calcul, avec une copie par caméra
BOUCLE = 0.3                        # ce que la boucle ajoute au calcul, en ms
FILE = 0.26                         # ce qu'une image attend dans le tampon de sa caméra
DECODAGE = {REFERENCE: 13.4, LU: 13.6}                          # la durée d'un décodage par le rejeu
PREMIER_PASSAGE_DEFECTUEUX = "connector/NOK/closed_shutter/2/exp_20250812_154632"


@functools.cache
def verdicts_hors_ligne():
    """{passage: verdict hors ligne} de la chaîne, tels que l'étape les relit dans les mesures publiées."""
    protocole, etape11, etape5, _ = etape.charger_protocoles()
    return etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5)["verdicts"][MOTEUR]


def parts_d_imitation(une, recadrage_ms):
    """Les parts d'une image d'imitation dont le calcul prend `une` ms et le recadrage `recadrage_ms`, dans l'ordre
    des colonnes : l'étape 1 ne change pas, et l'étape 2 porte le reste."""
    chaine = une - REMISE
    etape1 = 1.0 + 3.0 + 0.5 + 0.2
    etape2 = chaine - etape1 - recadrage_ms - 0.1
    return [round(valeur, 3) for valeur in (chaine, etape1, 1.0, 3.0, 0.5, recadrage_ms, etape2, 0.8,
                                            etape2 - 0.8 - 0.6 - 0.2, 0.6)] + [1]


def faux_rejeu(calcul=None, echecs=(), ecartees=None, verdicts=None, retards=None, recus=None):
    """Un remplaçant de recadrage_fils.executer_dans_un_processus : ce qu'un rejeu relèverait si le calcul d'une
    image prenait `calcul[traitement]` ms (plus 0,01 ms par répétition), avec une copie par caméra : aucune image
    n'attend le calcul d'une autre. Le recadrage de chaque caméra est celui de RECADRAGES. echecs, ecartees,
    verdicts, retards : par (traitement, rang de la répétition). `recus` : la liste où noter les fichiers de modèles
    et le seuil donnés à chaque rejeu."""
    calcul, appels = {**CALCUL, **(calcul or {})}, {}

    def executer(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
        rang = appels[traitement] = appels.get(traitement, 0) + 1
        if recus is not None:
            recus.append((traitement, modeles, seuil))
        if (traitement, rang) in echecs:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        reglage, attendus = protocole["traitements"][traitement], verdicts_hors_ligne()
        cles, une, par_image, parts, livraisons, tic = sorted(attendus)[:limite], calcul[traitement] + 0.01 * rang, [], [], [], 0
        for _ in cles:
            for instant in range(INSTANTS):
                tic += 1
                for camera in range(min(3, INSTANTS - instant)):  # les deux derniers instants : deux images, puis une
                    par_image.append([tic, camera, FILE, une, FILE + une + BOUCLE])
                    parts.append(parts_d_imitation(une, RECADRAGES[traitement][camera]))
                    livraisons.append([tic, camera, DECODAGE[traitement] + 0.1 * camera, 0.05 + 0.02 * camera])
            # la ligne s'arrête : la dernière image est relivrée, sans être décodée ni traitée
            livraisons.append([tic + 1, 0, 0.0, 0.05])
            tic += 15
        change = (verdicts or {}).get((traitement, rang), {})
        pieces = [{"numero": numero, "sources": [cle], "verdict": change.get(cle, attendus[cle]), "score": 0.5,
                   "scores": {}, "camera_decisive": None, "alerte_apres_ms": 310.0 if attendus[cle] == "NOK" else None,
                   "delai_verdict_ms": 512.0 + rang} for numero, cle in enumerate(cles, 1)]
        perdues = (ecartees or {}).get((traitement, rang), 0)
        return {"traitement": traitement, "arrivee": arrivee, "moteur": reglage["moteur"],
                "materiel": "Imitation (processeur et moteur neuronal)", "seuil": seuil, "debut": "2026-12-22 21:00:00",
                "flux_s": 86.4, "passages": cles,
                "images": {"livrees": len(par_image) + perdues, "ecartees_tampon_plein": perdues,
                           "livrees_en_retard": (retards or {}).get((traitement, rang), 0),
                           "recues": len(par_image), "traitees": len(par_image), "immobiles": 0, "hors_ordre": 0,
                           "convoyeur_vide": 9},
                "par_image": par_image, "pieces": pieces, "parts": {"colonnes": list(COLONNES), "images": parts},
                "livraisons": livraisons, "copies": {"nombre": 3, "dans": reglage["copies"]},
                "decodage_apres_periodes": reglage["decodage_apres_periodes"]}
    return executer


def attendu(traitement, rang, calcul=None):
    """Ce que le rejeu d'imitation donne à la répétition `rang` : le 95e centile du total de toutes les images, qui
    est aussi celui des seules images des instants complets."""
    return round(FILE + {**CALCUL, **(calcul or {})}[traitement] + 0.01 * rang + BOUCLE, 2)


def medianes_d_imitation(traitement, rang):
    """{part: médiane} du rejeu d'imitation à la répétition `rang`, aux instants complets : les trois caméras y ont
    autant d'images, la médiane est donc la valeur du milieu des trois."""
    une = round(CALCUL[traitement] + 0.01 * rang, 2)
    lignes = [dict(zip(COLONNES, (round(v, 2) for v in parts_d_imitation(CALCUL[traitement] + 0.01 * rang, recadrage_ms))))
              for recadrage_ms in RECADRAGES[traitement]]
    series = {"calcul": [une] * 3, "moteur": [ligne["etape1_moteur"] + ligne["etape2_moteur"] for ligne in lignes],
              "remise": [une - ligne["chaine"] for ligne in lignes],
              **{colonne: [ligne[colonne] for ligne in lignes] for colonne in COLONNES[:-1]}}
    series["autour"] = [ligne["chaine"] - moteur for ligne, moteur in zip(lignes, series["moteur"])]
    return {part: round(sorted(valeurs)[1], 2) for part, valeurs in series.items()}


def preparer(protocole, etape11, etape5, racine):
    """Ce que l'étape relit des étapes 10, 12, 17, 18 et 19, copié dans `racine` : rend le dossier où la mesure
    s'écrira."""
    preparer_l_etape_19(etape.protocole_lu(protocole), etape11, etape5, racine)
    decoupage, e19 = etape5["mesure"]["decoupage"], protocole["etape_19"]
    (racine / decoupage / e19["dossier"]).mkdir(parents=True, exist_ok=True)
    shutil.copy(RESULTATS / decoupage / e19["dossier"] / e19["synthese"], racine / decoupage / e19["dossier"] / e19["synthese"])
    return etape.dossier_des_mesures(protocole, etape5, racine)


def mesurer(protocole, etape11, etape5, racine, executer=None, **options):
    return etape.mesurer(protocole, etape5, etape11, racine, travail=racine / "travail", executer=executer or faux_rejeu(),
                         relever=releve(), verifier_la_chaine=sans_verifier, **options)


@pytest.fixture()
def mesure_faite(protocole, etape11, etape5, etape10, tmp_path):
    """Les 5 répétitions d'imitation, et leur synthèse."""
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path)
    synthese, verifies = etape.relire(protocole, etape5, etape10, etape11, tmp_path)
    return tmp_path, dossier, synthese, verifies


def test_les_fonctions_de_l_etape_11_lisent_son_protocole_et_deux_executions(protocole, etape11, etape19, etape5, etape10):
    assert etape.charger_protocoles() == (protocole, etape11, etape5, etape10) and etape.PROTOCOLE == PROTOCOLE
    assert etape.protocole_lu(protocole) == etape19 and etape.traitements(protocole) == (REFERENCE, LU)
    fusion, de_l_etape_19 = etape.protocole_du_flux(protocole, etape11), parts_du_calcul.protocole_du_flux(etape19, etape11)
    # de l'étape 11, tels quels, à travers l'étape 19 : le flux, la chaîne, les étapes 5 et 10, l'état de la machine
    for cle in ("flux", "etape_5", "etape_10", "etat_de_la_machine"):
        assert fusion[cle] is etape11[cle]
    assert fusion == {**de_l_etape_19, **{cle: fusion[cle] for cle in ("mesure", "traitements", "repetitions", "ordre",
                                                                      "lecture")}}
    assert fusion["lecture"] == {"traitement": LU, "arrivee": "simultanee", "precision_ms": 0.1}
    assert fusion["mesure"] is protocole["mesure"] and fusion["ordre"] is protocole["ordre"]
    # les deux exécutions : la référence est le traitement que l'étape 19 a lu, sans rien y changer
    t = fusion["traitements"]
    assert t["noms"] == [REFERENCE, LU] and set(t) == {"noms", REFERENCE, LU}
    assert t[REFERENCE] == de_l_etape_19["traitements"][REFERENCE] and t[REFERENCE]["parts"] == protocole["parts"]["releve"]
    # le traitement lu : le même, sauf les fils du recadrage, donc la chaîne que chaque copie charge
    assert t[LU] == {**t[REFERENCE], "recadrage": "fils", "parts": protocole["recadrage"]["chaine"]}
    assert copies_du_moteur._fabrique(t[REFERENCE]["parts"]) is parts_du_calcul.ChaineChronometree
    assert copies_du_moteur._fabrique(t[LU]["parts"]) is etape.ChaineAuRecadrageEnFils
    assert flux.combinaisons(fusion) == [f"{nom}/simultanee" for nom in (REFERENCE, LU)]
    assert fusion["arrivees"]["decalage_en_periodes"] == {"simultanee": [0.0, 0.0, 0.0]}
    assert [etape.tailles_du_rejeu(protocole, etape11, nom) for nom in (REFERENCE, LU)] == [(320, 640)] * 2

    def change(section, **valeurs):
        return {**protocole, section: {**protocole[section], **valeurs}}

    def traitement(nom, **valeurs):
        return change("traitements", **{nom: {**protocole["traitements"][nom], **valeurs}})
    with pytest.raises(etape.Arret, match="ne sont pas ceux que l'étape 19 lit dans le protocole de l'étape 11"):
        etape.protocole_du_flux(change("etape_11", arrivee="decalee"), etape11)
    for autre in ("coreml_int8_processus_320", "coreml_int8_320_une_copie", LU):
        with pytest.raises(etape.Arret, match="n'est pas le traitement que l'étape 19 a lu"):
            etape.protocole_du_flux(change("traitements", reference=autre), etape11)
    with pytest.raises(etape.Arret, match="n'est pas le traitement que l'étape 19 a lu"):
        etape.protocole_du_flux(change("etape_19", traitement="coreml_int8_processus_320"), etape11)
    with pytest.raises(etape.Arret, match="lit un seul traitement face à la référence"):
        etape.protocole_du_flux(change("traitements", lus=[LU, REFERENCE]), etape11)
    for reglage in ({"copies": "fils"}, {"lot_max": 3}, {"regroupement_ms": 10.0}, {"moteur": "coreml_int8"},
                    {"chaine": "320_320"}, {"decodage_apres_periodes": 0.0}):
        with pytest.raises(etape.Arret, match="ne tient pas ses copies, sa chaîne ou son rejeu comme la référence"):
            etape.protocole_du_flux(traitement(LU, **reglage), etape11)
    sans_fils = {cle: valeur for cle, valeur in protocole["traitements"][LU].items() if cle != "recadrage"}
    for reglages in ({**sans_fils, "recadrage": "un_fil"}, sans_fils):
        with pytest.raises(etape.Arret, match="ne dit pas que son recadrage est calculé sur plusieurs fils"):
            etape.protocole_du_flux(change("traitements", **{LU: reglages}), etape11)
    for abime in (change("parts", colonnes=COLONNES[:-1]), change("parts", familles=["moteur", "autour"]),
                  change("livraisons", colonnes=["instant", "camera"])):
        with pytest.raises(etape.Arret, match="ne sont pas celles que la commande relève"):
            etape.protocole_du_flux(abime, etape11)
    for abime in (change("parts", releve="inspection.chaine:ChaineInspection"),
                  change("recadrage", chaine=protocole["parts"]["releve"])):
        with pytest.raises(etape.Arret, match="ou le traitement lu ne nomme pas la sienne"):
            etape.protocole_du_flux(abime, etape11)
    # tout s'écrit dans un dossier à part, et le travail hors du dépôt publié
    assert etape.dossier_des_mesures(protocole, etape5) == RESULTATS / etape5["mesure"]["decoupage"] / "recadrage_fils"
    assert etape.dossier_de_travail().name == "recadrage_fils" != parts_du_calcul.dossier_de_travail().name
    # la règle « plus court » et les durées par instant sont celles des étapes 15 à 19; la grille est celle de l'étape
    assert etape.plus_court is un_seul_appel.plus_court and set(etape.LECTURES) == LECTURES
    assert etape.lire_plusieurs_traitements is lot_exporte.lire_plusieurs_traitements
    assert etape.LECTURES != lot_exporte.LECTURES and etape.PLUS_COURT_TENU not in lot_exporte.LECTURES


def test_le_seuil_les_verdicts_et_les_fichiers_sont_ceux_que_l_etape_19_gardait(protocole, etape11, etape19, etape5,
                                                                              tmp_path):
    lus = etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5)
    # un seul moteur pour les deux exécutions : les deux fichiers de la chaîne, son seuil et ses 25 verdicts
    assert lus == parts_du_calcul.lire_les_modeles_et_les_verdicts(etape19, etape11, etape5)
    assert list(lus["fiche"]["modeles"]) == list(lus["seuils"]) == list(lus["verdicts"]) == [MOTEUR]
    assert len(lus["verdicts"][MOTEUR]) == 25
    # les vérifications de l'étape 19 sont refaites : un fichier publié qui manque arrête, sans rien mesurer
    preparer(protocole, etape11, etape5, tmp_path)
    e12 = parts_du_calcul.protocole_lu(etape19)["etape_12"]
    (tmp_path / etape5["mesure"]["decoupage"] / e12["dossier"] / e12["modeles"]).unlink()
    with pytest.raises(etape.Arret, match="manque dans les mesures publiées de l'étape 12"):
        etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, tmp_path)
    with pytest.raises(etape.Arret, match="manque dans les mesures publiées de l'étape 12"):
        mesurer(protocole, etape11, etape5, tmp_path)
    assert not etape.dossier_des_mesures(protocole, etape5, tmp_path).exists()


def test_les_repetitions_suivent_l_ordre_ecrit_et_le_detail_porte_les_parts_et_les_livraisons(protocole, etape11, etape5,
                                                                                            tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    publie = {f: f.read_bytes() for f in (tmp_path / etape5["mesure"]["decoupage"]).rglob("*") if f.is_file()}
    recus = []
    faits = mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(recus=recus))
    assert [r["numero"] for r in faits] == [1, 2, 3, 4, 5] and all(r["complete"] for r in faits)
    lus = etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, tmp_path)
    for rapport in faits:
        ordre = protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["ordre"] == ordre == [f"{e['traitement']}/{e['arrivee']}" for e in rapport["executions"]]
        assert [e["rang"] for e in rapport["executions"]] == [1, 2] and "limite_passages" not in rapport
        # les deux exécutions chargent les mêmes deux fichiers, avec le même seuil
        assert {e["moteur"] for e in rapport["executions"]} == {MOTEUR} == set(rapport["modeles"])
        assert rapport["modeles"][MOTEUR] == {e: modele["sha256"] for e, modele in lus["fiche"]["modeles"][MOTEUR].items()}
        assert {e["seuil"] for e in rapport["executions"]} == {lus["seuils"][MOTEUR]}
        assert rapport["meta"]["commande"] == "python scripts/banc_recadrage_fils.py mesurer"
        assert rapport["meta"]["protocole"] == PROTOCOLE.name and "materiel_de_la_reference" not in rapport
        assert rapport["budget_ms_par_image"] == 22.2 and rapport["periode_ms"] == 66.7
    # ce que chaque rejeu a reçu : l'étape 1 à 320 px et l'étape 2 à 640 px de l'étape 12, vérifiées avant la répétition
    assert len(recus) == 10 and {(tuple(sorted(modeles.items())), seuil) for _, modeles, seuil in recus} == {
        ((("etape1", "etape1_320"), ("etape2", "etape2_640")), lus["seuils"][MOTEUR])}
    par_traitement = {e["traitement"]: e for e in faits[0]["executions"]}
    for nom, execution in par_traitement.items():
        assert execution["images"]["traitees"] == 25 * IMAGES == execution["total_ms"]["mesures"]
        assert all(execution["conditions"][cle] for cle in ("aucune_image_perdue", "memes_verdicts", "budget_par_image"))
        # le rapport dit combien de copies ont servi le flux, et que le rejeu a décodé après la livraison
        assert execution["copies"] == {"nombre": 3, "dans": "processus"} and execution["decodage_apres_periodes"] == 0.5
        assert execution["total_ms"]["p95"] == attendu(nom, 1)
    # le détail publié : pour chaque image traitée, ses trois durées et ses parts; pour chaque image livrée, son décodage
    detail = repetitions.lire_le_detail(dossier / "detail_1.json.gz")
    assert [d["traitement"] for d in detail["executions"]] == [REFERENCE, LU]
    assert [d["traitement"] for d in repetitions.lire_le_detail(dossier / "detail_2.json.gz")["executions"]] == [LU, REFERENCE]
    for publiee in detail["executions"]:
        nom = publiee["traitement"]
        assert set(publiee) == {"rang", "traitement", "arrivee", "passages", "images", "pieces", "parts", "livraisons"}
        assert publiee["parts"]["colonnes"] == COLONNES and len(publiee["parts"]["images"]) == len(publiee["images"]) == 825
        assert publiee["parts"]["images"][:3] == [[round(v, 2) for v in parts_d_imitation(CALCUL[nom] + 0.01, recadrage_ms)]
                                                  for recadrage_ms in RECADRAGES[nom]]
        assert publiee["livraisons"]["colonnes"] == ["instant", "camera", "decodage", "retard"]
        assert len(publiee["livraisons"]["images"]) == 825 + 25 and publiee["livraisons"]["images"][0] == [
            1, 0, DECODAGE[nom], 0.05]
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        [f"repetition_{n}.json" for n in range(1, 6)] + [f"detail_{n}.json.gz" for n in range(1, 6)])
    # relancée, la commande ne refait aucune répétition complète, quoi que le rejeu donnerait cette fois
    avant = {f.name: f.read_bytes() for f in dossier.iterdir()}
    assert mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(calcul={LU: 5.0})) == []
    assert {f.name: f.read_bytes() for f in dossier.iterdir()} == avant
    # aucun fichier des étapes 10, 12 et 17 à 19 n'est réécrit
    assert all(f.read_bytes() == contenu for f, contenu in publie.items())


def test_une_repetition_interrompue_est_refaite_et_un_essai_s_ecrit_hors_des_mesures(protocole, etape11, etape5, etape10,
                                                                                   tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    # un essai ne compte pas comme une répétition : il s'écrit dans le dossier de travail
    faits = mesurer(protocole, etape11, etape5, tmp_path, limite=2)
    assert len(faits) == 1 and faits[0]["limite_passages"] == 2 and len(faits[0]["executions"]) == 2
    assert not dossier.exists() and (tmp_path / "travail" / "essai" / "repetition_1.json").exists()
    appels, complet = {"n": 0}, faux_rejeu()

    def panne(*arguments, **options):
        appels["n"] += 1
        if appels["n"] > 2 * 2 + 1:                     # la machine est reprise pendant la troisième répétition
            raise KeyboardInterrupt
        return complet(*arguments, **options)
    with pytest.raises(KeyboardInterrupt):
        mesurer(protocole, etape11, etape5, tmp_path, executer=panne)
    interrompue = json.loads((dossier / "repetition_3.json").read_text())
    assert not interrompue["complete"] and len(interrompue["executions"]) == 1
    synthese, _ = etape.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["repetitions_mesurees"] == 2 and synthese["lecture"]["etape"] == etape.INCOMPLETE
    assert synthese["lecture"]["retenus"] == []
    assert [r["numero"] for r in mesurer(protocole, etape11, etape5, tmp_path)] == [3, 4, 5]
    # rien n'est effacé : le rapport de la répétition abandonnée reste à côté
    assert json.loads((dossier / "repetition_3_abandonnee_1.json").read_text()) == interrompue
    synthese, _ = etape.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["repetitions_mesurees"] == 5 and synthese["lecture"]["etape"] == etape.PLUS_COURT_TENU


def test_la_synthese_lit_le_recadrage_sur_plusieurs_fils_et_donne_le_calcul_part_par_part(protocole, etape11, etape5, etape10,
                                                                                        mesure_faite, publie):
    racine, dossier, synthese, verifies = mesure_faite
    assert synthese["lecture"] == {
        "reference": REFERENCE, "arrivee": "simultanee", "precision_ms": 0.1,
        "selon_la_grille_de_l_etape_11": {REFERENCE: flux.TENU, LU: flux.TENU},
        "traitements": {LU: {"plus_court": True, "lecture": etape.PLUS_COURT_TENU}},
        "etape": etape.PLUS_COURT_TENU, "retenus": [LU]}
    assert list(synthese["combinaisons"]) == [f"{nom}/simultanee" for nom in (REFERENCE, LU)]
    combinaisons = dict(zip((REFERENCE, LU), synthese["combinaisons"].values()))
    for nom, c in combinaisons.items():
        assert c["total"]["p95"] == [attendu(nom, rang) for rang in range(1, 6)]
        assert (c["mesurees"], c["echecs"]) == (5, 0) and "lots" not in c
        complets, incomplets = c["instants"]["complets"], c["instants"]["incomplets"]
        assert (complets["instants"], complets["images"]) == ([250] * 5, [750] * 5)
        assert (incomplets["instants"], incomplets["images"]) == ([50] * 5, [75] * 5)
        assert complets["total"]["p95"] == [attendu(nom, rang) for rang in range(1, 6)]
        # pour chaque exécution : le nombre de copies, les deux tailles, le moment du décodage et les fils du recadrage
        assert c["copies"] == {"nombre": 3, "dans": "processus"} and c["tailles"] == {"etape1": 320, "etape2": 640}
        assert c["decodage_apres_periodes"] == 0.5 and c["recadrage"] == {"fils": nom == LU} and c["moteur"] == MOTEUR
    assert synthese["instants_complets"]["plus_court"] == {LU: True}
    assert (synthese["repetitions_prevues"], synthese["repetitions_mesurees"], synthese["memes_modeles"]) == (5, 5, True)
    assert synthese["meta"]["commande"] == "python scripts/banc_recadrage_fils.py relire"
    assert "materiel_de_la_reference" not in synthese and "etape_0" not in synthese and "etape_10" not in synthese
    # à côté, hors de la grille : la médiane de chaque part aux instants complets, une valeur par répétition
    for nom, c in combinaisons.items():
        imitation = [medianes_d_imitation(nom, rang) for rang in range(1, 6)]
        parts = c["parts"]
        assert set(parts) == {"repetitions", "images", *etape.PARTS} and parts["repetitions"] == [1, 2, 3, 4, 5]
        assert parts["images"] == [750] * 5 and parts["calcul"] == [round(CALCUL[nom] + 0.01 * rang, 2) for rang in range(1, 6)]
        for part in etape.PARTS:
            assert parts[part] == pytest.approx([medianes[part] for medianes in imitation], abs=0.011), part
        assert parts["recadrage"] == [RECADRAGES[nom][0]] * 5 and parts["remise"] == [REMISE] * 5
        # le recadrage de chaque caméra, tel que le détail le porte
        assert c["recadrage_par_camera"] == {str(camera): [RECADRAGES[nom][camera]] * 5 for camera in range(3)}
        # et ce que le rejeu a relevé en livrant : les images relivrées, non décodées, ne comptent pas dans le décodage
        livraisons = c["livraisons"]
        assert (livraisons["livrees"], livraisons["decodees"]) == ([850] * 5, [825] * 5)
        assert livraisons["decodage"]["mediane"] == [round(DECODAGE[nom] + 0.1, 2)] * 5
        assert livraisons["retard"]["max"] == [0.09] * 5 and livraisons["ecart"]["mediane"] == [0.04] * 5
    # ce que le recadrage sur plusieurs fils retire à chaque part, répétition par répétition : le calcul perd moins
    # que le recadrage quand une autre part s'allonge, et la synthèse le garde avec son signe
    parts = synthese["parts"]
    assert set(parts) == {"note", "parts", "familles", "reference", "fils", "retire"}
    assert (parts["reference"], parts["fils"]) == (REFERENCE, LU)
    assert parts["parts"] == list(etape.PARTS) and parts["familles"] == ["moteur", "autour", "remise"]
    assert "aucune règle ne se lit sur ces chiffres" in parts["note"]
    retire = parts["retire"]
    assert retire["repetitions"] == [1, 2, 3, 4, 5] and set(retire) == {"repetitions", *etape.PARTS}
    assert retire["calcul"] == [1.5] * 5 and retire["recadrage"] == [1.9] * 5 and retire["autour"] == [1.9] * 5
    assert retire["etape2"] == retire["etape2_moteur"] == retire["moteur"] == [-0.4] * 5
    assert retire["remise"] == retire["etape1"] == retire["etape1_moteur"] == [0.0] * 5
    # à côté, sans la réécrire : ce que l'étape 19 a publié pour le traitement qui sert ici de référence
    c19 = synthese_publiee(publie, protocole["etape_19"])["combinaisons"][f"{REFERENCE}/simultanee"]
    rappel = synthese["etape_19"]
    assert {cle: rappel[cle] for cle in ("fichier", "traitement", "arrivee", "repetitions")} == {
        "fichier": "parts_du_calcul/synthese.json", "traitement": REFERENCE, "arrivee": "simultanee", "repetitions": 5}
    assert rappel["total"] == {cle: {"min": min(c19["total"][cle]), "max": max(c19["total"][cle])}
                               for cle in ("mediane", "p95")} and "n'est pas réécrite" in rappel["note"]
    assert rappel["calcul"] == {"mediane": {"min": min(c19["calcul"]["mediane"]), "max": max(c19["calcul"]["mediane"])}}
    assert rappel["parts"] == {part: {"min": min(c19["parts"][part]), "max": max(c19["parts"][part])}
                               for part in ("calcul", "recadrage")}
    # relue, la synthèse redonne le même fichier; chaque chiffre des rapports se recalcule à partir du détail publié
    avant = (dossier / "synthese.json").read_bytes()
    assert etape.relire(protocole, etape5, etape10, etape11, racine) == (synthese, verifies) and verifies > 5 * 2 * 30
    assert (dossier / "synthese.json").read_bytes() == avant
    rapport = json.loads((dossier / "repetition_2.json").read_text())
    rapport["executions"][0]["total_ms"]["p95"] -= 0.5
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    with pytest.raises(etape.Arret, match="le détail publié ne redonne pas le rapport : répétition 2"):
        etape.relire(protocole, etape5, etape10, etape11, racine)


def test_le_recadrage_de_chaque_camera_se_tire_du_detail():
    # deux instants complets (1 et 2), un instant à deux images (3) : seules les images des instants complets comptent
    images = [[1, 0, 0.2, 14.0, 14.5], [1, 1, 0.2, 13.0, 13.5], [1, 2, 0.2, 17.0, 17.5],
              [2, 0, 0.2, 14.2, 14.7], [2, 1, 0.2, 13.2, 13.7], [2, 2, 0.2, 17.4, 17.9],
              [3, 0, 0.2, 90.0, 90.5], [3, 1, 0.2, 95.0, 95.5]]
    recadrages = [4.6, 3.3, 7.6, 4.8, 3.4, 7.8, 50.0, 60.0]
    lignes = [[calcul - 0.4, 4.7, 1.0, 3.0, 0.5, recadrage_ms, 4.0, 0.8, 2.4, 0.6, 1]
              for (_, _, _, calcul, _), recadrage_ms in zip(images, recadrages)]
    detail = {"images": images, "parts": {"colonnes": COLONNES, "images": lignes}}
    assert etape.recadrage_par_camera(detail, 3) == {"0": 4.7, "1": 3.35, "2": 7.7}
    assert etape.COLONNES.index(etape.RECADRAGE) == 5 and etape.RECADRAGE in etape.PARTS
    # sans parts, sans image ou sans instant complet : rien à donner
    assert etape.recadrage_par_camera({"images": images}, 3) is None
    assert etape.recadrage_par_camera({"images": [], "parts": {"colonnes": COLONNES, "images": []}}, 3) is None
    assert etape.recadrage_par_camera({"images": images[6:], "parts": {"colonnes": COLONNES, "images": lignes[6:]}}, 3) is None


@pytest.mark.parametrize("imitation, lecture", [
    # la référence tient le budget, comme à l'étape 19 : la grille lit d'abord si les résultats sortent plus tôt
    ({}, etape.PLUS_COURT_TENU),
    # pas plus court, alors que le budget est tenu : la grille des étapes 15 à 19 aurait lu « tenu »
    ({"calcul": {LU: 14.0}}, etape.PAS_PLUS_COURT),
    ({"calcul": {LU: 15.0}}, etape.PAS_PLUS_COURT),
    # deux valeurs égales à 0,1 ms se chevauchent : pas plus court
    ({"calcul": {LU: 13.95}}, etape.PAS_PLUS_COURT),
    # plus court, et le budget est dépassé à chaque répétition, ou à une seule
    ({"calcul": {REFERENCE: 24.0, LU: 23.0}}, etape.PLUS_COURT),
    ({"calcul": {REFERENCE: 24.0, LU: 21.7}}, etape.PLUS_COURT),
    # la référence dépasse le budget, le recadrage sur plusieurs fils le tient à chaque répétition
    ({"calcul": {REFERENCE: 24.0, LU: 21.0}}, etape.PLUS_COURT_TENU),
    ({"calcul": {REFERENCE: 24.0, LU: 24.5}}, etape.PAS_PLUS_COURT),
    # un verdict changé à une répétition, des images perdues, ou la période dépassée : le flux n'est pas suivi
    ({"verdicts": {(LU, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, etape.NON_SUIVI),
    ({"ecartees": {(LU, 2): 3}}, etape.NON_SUIVI),
    ({"calcul": {LU: 70.0}}, etape.NON_SUIVI),
    # un traitement sans ses 5 répétitions : aucune lecture n'est donnée
    ({"echecs": {(LU, 3)}}, etape.INCOMPLETE),
    ({"echecs": {(REFERENCE, 5)}}, etape.INCOMPLETE),
])
def test_chaque_lecture_de_la_grille(protocole, etape11, etape5, etape10, tmp_path, imitation, lecture):
    preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(**imitation))
    synthese, _ = etape.relire(protocole, etape5, etape10, etape11, tmp_path)
    lue = synthese["lecture"]
    # un seul traitement lu : la lecture de l'étape est la sienne, et il n'est retenu que s'il est plus court
    assert lue["traitements"][LU]["lecture"] == lue["etape"] == lecture
    assert lue["retenus"] == ([LU] if lecture in (etape.PLUS_COURT_TENU, etape.PLUS_COURT) else [])
    if lecture == etape.PAS_PLUS_COURT and REFERENCE not in imitation["calcul"]:
        # le budget est tenu à chaque répétition, et la lecture ne le dit pas « tenu » pour autant
        assert lue["selon_la_grille_de_l_etape_11"][LU] == flux.TENU
    if "echecs" in imitation:
        # sans l'une des deux exécutions à une répétition, l'écart se donne pour les quatre autres
        assert synthese["parts"]["retire"]["repetitions"] == [n for n in range(1, 6) if n != next(iter(imitation["echecs"]))[1]]


def test_la_grille_se_lit_sur_les_95e_centiles_arrondis():
    def traitement(p95, lecture=flux.TENU, mesurees=5):
        return {"mesurees": mesurees, "lecture": lecture, "total": {"p95": p95}}
    reference = traitement([20.49, 20.53, 20.43, 20.47, 20.23])
    lire = functools.partial(etape.lecture, reference=reference, prevues=5)
    assert lire(traitement([19.9, 20.0, 20.1, 20.14, 19.8])) == etape.PLUS_COURT_TENU
    assert lire(traitement([19.9, 20.0, 20.1, 20.14, 19.8], flux.SUIVI)) == etape.PLUS_COURT
    # 20,2 ms à une répétition, comme la plus petite valeur de la référence : pas plus court, budget tenu ou non
    assert lire(traitement([19.9, 20.0, 20.1, 20.2, 19.8])) == lire(traitement([19.9, 20.0, 20.1, 20.2, 19.8], flux.SUIVI)) \
        == etape.PAS_PLUS_COURT
    assert lire(traitement([19.0] * 5, flux.NON_SUIVI)) == etape.NON_SUIVI
    assert lire(traitement([19.0] * 4, mesurees=4)) == etape.INCOMPLETE
    assert etape.lecture(traitement([19.0] * 5), traitement([20.4] * 4, mesurees=4), 5) == etape.INCOMPLETE
    assert etape.LECTURES == (etape.PLUS_COURT_TENU, etape.PLUS_COURT, etape.PAS_PLUS_COURT, etape.NON_SUIVI, etape.INCOMPLETE)


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, monkeypatch):
    assert commande.SOUS_COMMANDES == ("mesurer", "relire", "executer")
    assert set(commande.LECTURES) == set(etape.LECTURES) == LECTURES
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court; les arguments du rejeu sont ceux que « mesurer » passe à « executer »
    assert source.count('ap.add_argument("--') == 2 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    assert source.count("argparse.SUPPRESS") == 2 and "n'exporte rien" in commande.__doc__
    assert commande.__doc__.count("temps réel") == 1 and "n'est pas présentée comme temps réel" in commande.__doc__
    assert "temps réel" not in etape.__doc__ and "Aucun fichier des étapes 10 à 19 n'est réécrit" in " ".join(etape.__doc__.split())
    assert etape.COMMANDE == Path(commande.__file__)
    assert protocole["mesure"]["commande"] == "python scripts/banc_recadrage_fils.py"
    assert set(commande.PARTS) == {etape.CALCUL, etape.RECADRAGE, *etape.FAMILLES}
    # hors de l'environnement du protocole, elle le dit au lieu de mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("mesurer", "executer"):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    with pytest.raises(SystemExit, match="ne se lance pas à la main"):
        commande.main(["executer", "--traitement", LU])
    monkeypatch.undo()
    vus = []
    monkeypatch.setattr(banc_flux, "ce_qui_manque", lambda e5: vus.append(e5) or ["psutil n'est pas installé"])
    assert commande.ce_qui_manque({"e": 5}) == ["psutil n'est pas installé"] and vus == [{"e": 5}]


def test_mesurer_et_relire_s_enchainent(protocole, etape11, etape5, tmp_path, monkeypatch, capsys):
    preparer(protocole, etape11, etape5, tmp_path)
    relire, la_mesure = etape.relire, etape.mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(etape, "mesurer", lambda p, e5, e11, limite=None: la_mesure(
        p, e5, e11, tmp_path, limite, tmp_path / "travail", executer=faux_rejeu(), relever=releve(),
        verifier_la_chaine=sans_verifier))
    monkeypatch.setattr(etape, "relire", lambda p, e5, e10, e11: relire(p, e5, e10, e11, tmp_path))
    commande.main(["mesurer", "--limite", "2"])
    assert capsys.readouterr().out.strip().endswith("Essai : rien n'a été écrit dans les mesures publiées.")
    commande.main(["mesurer"])
    sortie = capsys.readouterr().out
    assert "chiffres des rapports se recalculent à partir du détail publié" in sortie
    assert ("Selon la grille fixée avant la mesure, coreml_int8_processus_320_recadrage_fils face à "
            "coreml_int8_processus_320_decodage_decale : plus court, budget tenu\nLecture de l'étape : plus court, budget "
            "tenu") in sortie
    # à côté, la commande dit le calcul part par part : un fil, plusieurs fils, puis ce que plusieurs fils changent
    assert "recadrage sur un fil, sur plusieurs fils; puis ce que plusieurs fils changent" in sortie
    lignes = {ligne.split("  ")[1].strip(): ligne for ligne in sortie.splitlines() if " | " in ligne}
    assert lignes["calcul d'une image"].endswith("14.0 à 14.1 | 12.5 à 12.6 | -1.5")
    assert lignes["recadrage"].endswith("4.6 | 2.7 | -1.9") and lignes["remise"].endswith("0.4 | 0.4 | 0.0")
    # une part qui s'allonge pendant que les fils du recadrage tournent est dite avec son signe
    assert lignes["appels au moteur"].endswith("5.6 à 5.7 | 6.0 | +0.4")
    assert [lignes[f"recadrage, caméra {camera}"].split("  ")[-1].strip() for camera in range(3)] == [
        "4.6 | 2.7", "3.3 | 2.0", "5.5 | 3.4"]
    assert len(lignes) == len(commande.PARTS) + 3 == 8
    assert sortie.strip().endswith(
        "  coreml_int8_processus_320_recadrage_fils : décodage d'une image 13.7 à la médiane, retard d'une livraison 0.1 "
        "au 95e centile, écart entre caméras 0.0 au 95e centile")
    assert len(list(etape.dossier_des_mesures(protocole, etape5, tmp_path).glob("repetition_*.json"))) == 5
    # « relire » se lance partout, et dit la même lecture
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert ("  coreml_int8_processus_320_recadrage_fils/simultanee    médiane 13.1, 95e centile 13.1, calcul 12.5 à 12.6, "
            "images écartées 0") in sortie
    assert "Lecture de l'étape : plus court, budget tenu" in sortie
    for fichier in etape.dossier_des_mesures(protocole, etape5, tmp_path).glob("repetition_*.json"):
        fichier.rename(fichier.with_suffix(".ailleurs"))
    with pytest.raises(SystemExit, match="Arrêt : aucune répétition complète n'est mesurée"):
        commande.main(["relire"])


def test_le_rejeu_lance_la_commande_de_l_etape_dans_un_processus_a_lui(protocole, etape11, etape5, tmp_path, monkeypatch):
    lancees = []

    def faux_processus(arguments, timeout=None):
        lancees.append((arguments, timeout))
        sortie = Path(arguments[arguments.index("--sortie") + 1])
        sortie.write_text(json.dumps({"traitement": arguments[arguments.index("--traitement") + 1]}))
        return type("Fini", (), {"returncode": 0})()
    monkeypatch.setattr(etape.subprocess, "run", faux_processus)
    fusion = etape.protocole_du_flux(protocole, etape11)
    modeles = {"etape1": tmp_path / "etape1_int8_320.mlpackage", "etape2": tmp_path / "etape2_type_int8.mlpackage"}
    seuil = 0.44348333333333334
    brut = etape.executer_dans_un_processus(fusion, etape5, LU, "simultanee", modeles, seuil, tmp_path / "t", 2)
    arguments, delai = lancees[0]
    assert brut == {"traitement": LU} and delai == flux.DELAI_D_UNE_EXECUTION_S
    # c'est la commande de cette étape qui se relance : elle seule connaît la chaîne au recadrage sur plusieurs fils
    assert arguments[:3] == [sys.executable, str(etape.COMMANDE), "executer"]
    assert etape.COMMANDE not in (flux.COMMANDE, copies_du_moteur.COMMANDE, copies_a_320.COMMANDE, parts_du_calcul.COMMANDE)
    # le seuil passe sans arrondi, tel que l'étape 12 l'a publié
    assert arguments[3:] == ["--traitement", LU, "--arrivee", "simultanee", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--seuil", "0.44348333333333334", "--sortie",
                             str(tmp_path / "t" / "execution.json"), "--limite", "2"]
    assert float(arguments[arguments.index("--seuil") + 1]) == seuil
    # un rejeu qui échoue arrête la répétition, sans rien inventer
    monkeypatch.setattr(etape.subprocess, "run", lambda arguments, timeout=None: type("Fini", (), {"returncode": 3})())
    with pytest.raises(RuntimeError, match=r"le rejeu du flux a échoué \(code 3\)"):
        etape.executer_dans_un_processus(fusion, etape5, LU, "simultanee", modeles, seuil, tmp_path / "t")
    # « executer » rejoue le flux avec le protocole de l'étape et les deux tailles de la chaîne, pour les deux exécutions
    recus = []
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(banc_flux, "rejouer_le_flux", lambda *arguments: recus.append(arguments) or {"traitement": arguments[2]})
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    sortie = tmp_path / "execution.json"
    for traitement in (LU, REFERENCE):
        commande.main(["executer", "--traitement", traitement, "--arrivee", "simultanee", "--etape1", "a.mlpackage",
                       "--etape2", "b.mlpackage", "--seuil", "0.44348333333333334", "--sortie", str(sortie), "--limite", "2"])
        assert json.loads(sortie.read_text()) == {"traitement": traitement}
    assert recus == [(fusion, etape5, traitement, "simultanee", "a.mlpackage", "b.mlpackage", seuil, tmp_path, 2, (320, 640))
                     for traitement in (LU, REFERENCE)]
    assert os.environ["YOLO_AUTOINSTALL"] == "false"            # la bibliothèque n'installe ni ne remplace rien ici


# ------------------------------------------------------------------ un rejeu avec de vrais processus, sur un jeu d'imitation

@pytest.mark.parametrize("traitement", [REFERENCE, LU])
def test_le_rejeu_sert_les_deux_executions_avec_une_copie_par_camera(protocole, etape11, etape5, tmp_path, monkeypatch,
                                                                    traitement):
    from inspection import chemins
    decoupage = fabriquer(tmp_path / "jeu")
    monkeypatch.setattr(chemins, "DONNEES_BRUTES", tmp_path / "jeu")
    monkeypatch.setattr(chemins, "fichier_decoupage", lambda nom: decoupage)
    monkeypatch.setattr(chemins, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    fusion = etape.protocole_du_flux(protocole, etape11)
    # un processus neuf charge l'imitation de l'étape 19 par son nom, là où le protocole nomme la chaîne de la copie
    reglage = {**fusion["traitements"][traitement], "parts": IMITATION}
    fusion = {**fusion, "traitements": {**fusion["traitements"], traitement: reglage}}
    brut = banc_flux.rejouer_le_flux(fusion, etape5, traitement, "simultanee", "etape1", "etape2", 0.5, tmp_path / "travail",
                                     None, etape.tailles_du_rejeu(protocole, etape11, traitement))
    compte = brut["images"]
    assert compte["traitees"] == len(brut["par_image"]) == compte["recues"] - compte["immobiles"] and compte["traitees"] > 30
    assert sorted(brut["passages"]) == sorted(PASSAGES["test"]) and {ligne[1] for ligne in brut["par_image"]} == {0, 1, 2}
    # les deux exécutions : une copie par caméra dans trois processus, le rejeu décodant après le calcul
    assert brut["copies"] == {"nombre": 3, "dans": "processus"} and brut["decodage_apres_periodes"] == 0.5
    # une ligne de parts par image traitée, dans les colonnes du protocole, et une ligne par image livrée
    assert brut["parts"]["colonnes"] == COLONNES and len(brut["parts"]["images"]) == len(brut["par_image"])
    assert len(brut["livraisons"]) == compte["livrees"] and brut["livraisons"] == sorted(brut["livraisons"])
    # le rapport et son détail les gardent; les parts, le recadrage par caméra et les livraisons s'en tirent
    attendus = {cle: "NOK" if "/NOK/" in cle else "OK" for cle in PASSAGES["test"]}
    execution, detail = flux.execution_du_rapport(brut, attendus, flux.budget_ms(etape5), flux.periode_ms(fusion))
    assert execution["decodage_apres_periodes"] == 0.5 and "recadrage" not in execution
    parts, par_camera = etape.parts_d_une_execution(detail, 3), etape.recadrage_par_camera(detail, 3)
    assert parts["images"] > 20 and parts["calcul"] >= parts["chaine"] > 0
    assert sorted(par_camera) == ["0", "1", "2"] and all(valeur >= 0 for valeur in par_camera.values())
    assert etape.livraisons_d_une_execution(detail, 3)["livrees"] == compte["livrees"]


# ------------------------------------------------------------------ ce que les pages en écriront

A_MESURER = ("*À mesurer : la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, quand le "
             "recadrage entre les deux modèles est calculé sur plusieurs fils.*")
FICHE_A_MESURER = ("*À mesurer : la latence de la livraison au résultat quand le recadrage entre les deux modèles est "
                   "calculé sur plusieurs fils.*")
NOMS = {REFERENCE: "Une copie par caméra, recadrage sur un fil", LU: "Une copie par caméra, recadrage sur plusieurs fils"}
GRILLE = "Lecture, selon la grille fixée avant la mesure : "
SUIVI = ("aucune image n'est perdue, les verdicts sont ceux que la référence rend hors ligne et ce 95e centile reste sous "
         "la période d'une caméra (66,7 ms) à chacune des 5 répétitions; ")
DEPASSE = "il dépasse le budget de 22,2 ms par image à chacune des 5 répétitions."
TENU = "il reste dans le budget de 22,2 ms par image à chacune des 5 répétitions."


def mesures_des_pages(racine):
    """Les mesures publiées (sans les détections brutes, les détails ni celles de cette étape), copiées dans `racine` :
    les pages s'y remplissent comme dans le dépôt, avec en plus ce que le test y dépose."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "recadrage_fils"))
    return Mesures(resultats=cible)


def deposer(protocole, etape11, etape5, etape10, racine, **imitation):
    """Une mesure d'imitation et sa synthèse, déposées parmi les mesures publiées : (synthèse, mesures des pages)."""
    cible = racine / "resultats"
    mesures_des_pages(racine)
    preparer(protocole, etape11, etape5, cible)
    mesurer(protocole, etape11, etape5, cible, executer=faux_rejeu(**imitation))
    return etape.relire(protocole, etape5, etape10, etape11, cible)[0], mesures_des_pages(racine)


def test_avant_la_mesure_les_pages_disent_a_mesurer(protocole, etape11, etape5, tmp_path):
    mesures, commande_ecrite = mesures_des_pages(tmp_path), f"`{protocole['mesure']['commande']} mesurer`"
    texte, fiche = pages.bloc_journal(mesures, "recadrage_fils"), pages.bloc_avancees(mesures, "etape20")
    assert texte == f"{A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert fiche == f"{FICHE_A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert "recadrage_fils" in SECTIONS_JOURNAL and pages._av_recadrage_fils(mesures) is None
    assert pages.COMMANDES_AVANCEES[20] == f"{protocole['mesure']['commande']} mesurer"
    provenance = pages.bloc_provenance(mesures)
    assert "recadrage_fils/modeles.json" not in provenance          # rien n'est exporté : aucune fiche de modèles
    for numero in range(1, 6):
        fichiers = (f"`resultats/supervised_all/recadrage_fils/repetition_{numero}.json, "
                    f"resultats/supervised_all/recadrage_fils/detail_{numero}.json.gz"
                    + (", resultats/supervised_all/recadrage_fils/synthese.json`" if numero == 5 else "`"))
        assert f"| {fichiers} | {commande_ecrite} | à mesurer |" in provenance
    # des répétitions sans leur synthèse ne suffisent pas : les pages ne changent pas
    preparer(protocole, etape11, etape5, tmp_path / "resultats")
    mesurer(protocole, etape11, etape5, tmp_path / "resultats")
    mesures = mesures_des_pages(tmp_path)
    assert pages.bloc_journal(mesures, "recadrage_fils") == texte and pages.bloc_avancees(mesures, "etape20") == fiche


def test_une_mesure_s_ecrit_avec_le_calcul_part_par_part_et_le_recadrage_par_camera(protocole, etape11, etape5, etape10,
                                                                                  publie, tmp_path):
    tableau_du_journal = pages.bloc_journal(mesures_des_pages(tmp_path))
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path)
    texte, plage = pages.bloc_journal(mesures, "recadrage_fils"), pages._flux_plage
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']}, 5 répétitions, toutes avec les mêmes fichiers de "
                            "modèles. Chacune rejoue les 25 passages de test comme le flux de trois caméras qui livrent "
                            "au même instant, une fois avec chaque traitement. De la livraison de l'image au résultat, "
                            "budget de 22,2 ms par image, une image par caméra toutes les 66,7 ms;")
    # la grille : la référence rejouée dans les mêmes répétitions, puis le recadrage sur plusieurs fils, avec sa lecture
    assert (f"| {NOMS[REFERENCE]} | 0,3 ms | 14,0 à 14,1 ms | 14,6 ms | 14,6 ms | aucune | 5 sur 5 | tenu | référence |\n"
            f"| **{NOMS[LU]}** | 0,3 ms | 12,5 à 12,6 ms | 13,1 ms | **13,1 ms** | aucune | 5 sur 5 | tenu | plus court, "
            "budget tenu |\n\n") in texte
    assert ("Les deux traitements tiennent une copie du moteur par caméra dans trois processus, chargent la chaîne dont "
            "l'étape 1 reçoit 320 px et décodent l'image suivante après le calcul, comme le traitement que l'étape 19 a "
            "lu : mêmes fichiers, même seuil, mêmes verdicts hors ligne. Seul change le nombre de fils dont OpenCV se sert "
            "dans chaque copie. Pour la référence, le recadrage entre les deux modèles est calculé sur un seul fil, comme "
            "dans la chaîne publiée : en se chargeant, Ultralytics demande à OpenCV de n'en utiliser qu'un. Pour l'autre "
            "traitement, chaque copie rend à OpenCV ses fils une fois ses modèles chargés : le recadrage se calcule sur "
            "plusieurs fils, comme la mise à l'échelle de l'image que la bibliothèque fait avant chaque appel d'un modèle. "
            "Le carré recadré est le même, octet pour octet : les deux modèles reçoivent les mêmes images.") in texte
    assert protocole["traitements"][LU]["recadrage"] == "fils" and "Rien n'est exporté" not in texte
    # à côté, hors de la grille : le calcul part par part dans les deux exécutions, et ce que plusieurs fils changent,
    # avec son signe : une part qui s'allonge est écrite comme telle
    assert ("**À côté, hors de la grille : le calcul d'une image, part par part.** Dans les deux exécutions, chaque copie "
            "relève elle-même ce que prend chaque part de son calcul; le rejeu relève le calcul entier, de la remise de "
            "l'image à la copie au retour du résultat. Médianes sur les images des instants complets (750 par "
            "répétition), la plus petite et la plus grande valeur des répétitions; la dernière colonne compare les "
            "médianes d'une même répétition :\n\n"
            "| Part du calcul, médiane | Recadrage sur un fil | Recadrage sur plusieurs fils | Ce que changent plusieurs "
            "fils |\n"
            "| --- | --- | --- | --- |\n"
            "| **Calcul d'une image** | 14,0 à 14,1 ms | 12,5 à 12,6 ms | −1,5 ms |\n"
            "| **Appels au moteur**, les deux étapes | 5,6 à 5,7 ms | 6,0 ms | +0,4 ms |\n"
            "| **Autour des appels**, dans la copie | 8,0 ms | 6,1 ms | −1,9 ms |\n"
            "| **Remise** de l'image et retour du résultat | 0,4 ms | 0,4 ms | 0,0 ms |\n"
            "| Chaîne entière, dans la copie | 13,6 à 13,7 ms | 12,1 à 12,2 ms | −1,5 ms |\n") in texte
    assert "| Recadrage | 4,6 ms | 2,7 ms | −1,9 ms |\n" in texte
    assert "| Étape 2 : appel au moteur | 2,6 ms | 3,0 ms | +0,4 ms |\n" in texte
    # une ligne par part de la synthèse, dans son ordre
    lignes = texte.split("| Part du calcul, médiane |")[1].split("\n\n")[0].splitlines()[2:]
    assert len(lignes) == len(etape.PARTS) == len(pages.PARTS_DU_CALCUL) == 14
    assert [part for part, _ in pages.PARTS_DU_CALCUL] == list(etape.PARTS) == synthese["parts"]["parts"]
    # ce que le recadrage relevé compte, et ce que ces chiffres ne permettent pas de lire
    assert ("Pour le second traitement, OpenCV a ses fils dans chaque copie : le recadrage se calcule sur plusieurs fils, "
            "et aussi la mise à l'échelle que la bibliothèque fait avant chaque appel d'un modèle, comptée dans ce qui "
            "entoure les appels au moteur. "
            "Les appels au moteur sont ce que la bibliothèque relève pour l'inférence de chaque appel; ce qui les "
            "entoure est le reste de la chaîne dans la copie, recadrage compris; la remise est le calcul relevé par le "
            "rejeu moins la chaîne relevée dans la copie. Les médianes des parts ne s'additionnent pas exactement, et "
            "aucune règle ne se lit sur ces chiffres.") in texte
    # le recadrage caméra par caméra, puis ce que le rejeu a relevé en livrant
    assert ("Le recadrage par caméra, à la médiane, sur un fil puis sur plusieurs : première caméra, 4,6 ms puis 2,7 ms; "
            "deuxième, 3,3 ms puis 2,0 ms; troisième, 5,5 ms puis 3,4 ms. Dans les deux exécutions, le rejeu décode "
            "l'image suivante après le calcul : une image en 13,5 ms à la médiane, puis en 13,7 ms. Retard d'une "
            "livraison sur l'instant prévu, au 95e centile : 0,1 ms, puis 0,1 ms. Temps entre la première et la dernière "
            "livraison d'un même instant, au 95e centile : 0,0 ms, puis 0,0 ms.") in texte
    assert (f"{NOMS[REFERENCE]} : première servie, 14,6 ms; deuxième, 14,6 ms; troisième, 14,6 ms. {NOMS[LU]} : première "
            "servie, 13,1 ms; deuxième, 13,1 ms; troisième, 13,1 ms.") in texte
    # le rappel de l'étape 19 vient de sa synthèse publiée, pas de cette mesure
    c19 = synthese_publiee(publie, protocole["etape_19"])["combinaisons"][f"{REFERENCE}/simultanee"]
    assert ("À l'étape 19, le même traitement que la référence donnait "
            f"{plage(c19['total']['p95'])} au 95e centile du total et {plage(c19['total']['mediane'])} à la médiane, pour "
            f"un calcul de {plage(c19['calcul']['mediane'])} à la médiane, dont un recadrage de "
            f"{plage(c19['parts']['recadrage'])} aux instants complets.") in texte
    assert "À l'étape 18, " not in texte and "À l'étape 17, " not in texte
    assert ("Aux instants complets, ceux dont les 3 caméras ont une image traitée (250 instants sur 300), le total est de "
            f"14,6 ms à la médiane et de 14,6 ms au 95e centile pour la référence. {NOMS[LU]} : 13,1 ms et 13,1 ms; sur ces "
            "seules images, ses 5 95e centiles sont tous sous les 5 de la référence.") in texte
    assert (texte.index("| **Une copie par caméra, recadrage sur plusieurs") < texte.index("**À côté, hors de la grille : le calcul")
            < texte.index("Le recadrage par caméra, à la médiane") < texte.index("À l'étape 19, ") < texte.index(GRILLE))
    assert texte.endswith(
        f"{GRILLE}**plus court avec le recadrage sur plusieurs fils, budget tenu**. {NOMS[LU]} : **plus court, budget "
        "tenu**, les 5 95e centiles du total (13,1 ms) sont tous sous les 5 de la référence (14,6 ms), mesurés dans les "
        "mêmes répétitions, et restent dans le budget de 22,2 ms à chacune; aucune image n'est perdue et les verdicts sont "
        "ceux que la référence rend hors ligne.")
    # la fiche du README : la référence, le traitement avec sa lecture, le recadrage et le calcul, puis la lecture
    fiche = pages.bloc_avancees(mesures, "etape20")
    assert fiche.endswith(
        "**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 "
        f"ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. {NOMS[REFERENCE]} : 14,6 ms, "
        f"puis 14,6 ms. {NOMS[LU]} : 13,1 ms, puis 13,1 ms (**plus court, budget tenu**). Aucune image perdue. Aux "
        "instants où les 3 caméras ont livré une image, hors de la grille, 95e centile : 14,6 ms pour la référence, puis "
        "13,1 ms. Hors de la grille aussi, à ces instants, à la médiane : le recadrage prend 4,6 ms sur un fil, 2,7 ms sur "
        "plusieurs; le calcul d'une image, 14,0 à 14,1 ms puis 12,5 à 12,6 ms. "
        f"{GRILLE}**plus court avec le recadrage sur plusieurs fils, budget tenu**.")
    assert "temps réel" not in texte + fiche
    # le tableau du journal ne change pas dans cette étape
    assert pages.bloc_journal(mesures) == tableau_du_journal


def test_sans_l_une_des_deux_executions_les_pages_ne_donnent_pas_le_calcul_part_par_part(protocole, etape11, etape5,
                                                                                       etape10, tmp_path):
    # le traitement lu échoue partout : la lecture est incomplète, et le tableau des parts n'est pas donné
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, echecs={(LU, rang) for rang in range(1, 6)})
    texte, fiche = pages.bloc_journal(mesures, "recadrage_fils"), pages.bloc_avancees(mesures, "etape20")
    assert synthese["lecture"]["etape"] == etape.INCOMPLETE and "parts" not in synthese
    assert "Part du calcul, médiane" not in texte and fiche.startswith(FICHE_A_MESURER)
    assert ("Le calcul d'une image part par part, relevé à côté, n'est pas donné : il lui faut les deux "
            "exécutions.") in texte
    assert texte.endswith(f"{GRILLE}**lecture incomplète**. {NOMS[LU]} : **incomplète**, 0 sur 5 répétitions sont mesurées "
                          "pour ce traitement et 5 sur 5 pour la référence : la grille ne se lit pas.")


@pytest.mark.parametrize("imitation, lecture, phrase, etat", [
    ({}, etape.PLUS_COURT_TENU,
     "**plus court, budget tenu**, les 5 95e centiles du total (13,1 ms) sont tous sous les 5 de la référence (14,6 ms), "
     "mesurés dans les mêmes répétitions, et restent dans le budget de 22,2 ms à chacune; aucune image n'est perdue et les "
     "verdicts sont ceux que la référence rend hors ligne.", pages.BON),
    ({"calcul": {REFERENCE: 24.0, LU: 23.0}}, etape.PLUS_COURT,
     "**plus court, budget dépassé**, les 5 95e centiles du total (23,6 ms) sont tous sous les 5 de la référence (24,6 ms), "
     f"mesurés dans les mêmes répétitions; {SUIVI}{DEPASSE}", pages.ATTENTION),
    # juste au-dessus du budget : la page ne dit pas « budget tenu »
    ({"calcul": {REFERENCE: 24.0, LU: 21.7}}, etape.PLUS_COURT,
     "**plus court, budget dépassé**, les 5 95e centiles du total (22,3 ms) sont tous sous les 5 de la référence (24,6 ms), "
     f"mesurés dans les mêmes répétitions; {SUIVI}{DEPASSE}", pages.ATTENTION),
    # le budget est tenu, mais les résultats ne sortent pas plus tôt : la page ne le donne pas pour un gain
    ({"calcul": {LU: 14.0}}, etape.PAS_PLUS_COURT,
     "**pas plus court**, les 5 95e centiles du total (14,6 ms) ne sont pas tous sous les 5 de la référence (14,6 ms), "
     f"mesurés dans les mêmes répétitions et lus à 0,1 ms; {SUIVI}{TENU}", pages.CRITIQUE),
    ({"calcul": {LU: 15.0}}, etape.PAS_PLUS_COURT,
     "**pas plus court**, les 5 95e centiles du total (15,6 ms) ne sont pas tous sous les 5 de la référence (14,6 ms), "
     f"mesurés dans les mêmes répétitions et lus à 0,1 ms; {SUIVI}{TENU}", pages.CRITIQUE),
    ({"calcul": {REFERENCE: 24.0, LU: 24.5}}, etape.PAS_PLUS_COURT,
     "**pas plus court**, les 5 95e centiles du total (25,1 ms) ne sont pas tous sous les 5 de la référence (24,6 ms), "
     f"mesurés dans les mêmes répétitions et lus à 0,1 ms; {SUIVI}{DEPASSE}", pages.CRITIQUE),
    # un verdict changé : le traitement n'est pas suivi, et la page dit sa durée sans la donner pour un gain
    ({"verdicts": {(LU, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, etape.NON_SUIVI,
     "**non suivi**, les verdicts ne sont pas ceux que la référence rend hors ligne à 1 sur 5 répétitions; son 95e centile "
     "du total est de 13,1 ms, contre 14,6 ms.", pages.CRITIQUE),
    ({"ecartees": {(LU, 2): 3}}, etape.NON_SUIVI,
     "**non suivi**, des images sont perdues à 1 sur 5 répétitions; son 95e centile du total est de 13,1 ms, contre 14,6 "
     "ms.", pages.CRITIQUE),
    ({"calcul": {LU: 70.0}}, etape.NON_SUIVI,
     "**non suivi**, le 95e centile du total (70,6 ms) dépasse la période d'une caméra (66,7 ms) à 5 sur 5 répétitions; "
     "son 95e centile du total est de 70,6 ms, contre 14,6 ms.", pages.CRITIQUE),
    ({"echecs": {(LU, 3)}}, etape.INCOMPLETE,
     "**incomplète**, 4 sur 5 répétitions sont mesurées pour ce traitement et 5 sur 5 pour la référence : la grille ne se "
     "lit pas.", None),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocole, etape11, etape5, etape10, tmp_path, imitation, lecture, phrase,
                                                  etat):
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, **imitation)
    assert synthese["lecture"]["etape"] == lecture
    texte, fiche = pages.bloc_journal(mesures, "recadrage_fils"), pages.bloc_avancees(mesures, "etape20")
    libelle = pages.ETAPE_20["libelles"][lecture]
    assert texte.endswith(f"{GRILLE}**{libelle}**. {NOMS[LU]} : {phrase}"), texte[-900:]
    faits = pages._av_recadrage_fils(mesures)
    assert set(pages.ETAPE_20["libelles"]) == set(pages.RECADRAGE_FILS_EN_BREF) == set(pages.AV_RECADRAGE_FILS) == set(etape.LECTURES)
    assert pages.ETAPE_20["noms"] == NOMS and pages.PLUSIEURS[20] is pages.ETAPE_20
    # « budget tenu » ne s'écrit que pour la lecture « plus court, budget tenu », et jamais « tenu » tout seul
    assert ("budget tenu" in libelle) == (lecture == etape.PLUS_COURT_TENU)
    assert ("**plus court, budget tenu**" in texte) == (lecture == etape.PLUS_COURT_TENU) and "**tenu**" not in texte + fiche
    # quelle que soit la lecture, le calcul part par part et le recadrage par caméra restent donnés à côté
    assert "**À côté, hors de la grille : le calcul d'une image, part par part.**" in texte
    assert "| Recadrage | 4,6 ms | 2,7 ms |" in texte and "première caméra, 4,6 ms puis 2,7 ms" in texte
    if lecture == etape.INCOMPLETE:
        # une lecture incomplète ne donne ni fiche ni figure : l'étape reste « à mesurer » dans le README
        assert faits is None and fiche.startswith(FICHE_A_MESURER)
        assert ("Exécutions qui ont échoué, publiées avec leur échec : une copie par caméra, recadrage sur plusieurs fils "
                "(1 échec).") in texte
        return
    assert (faits["etat"], faits["lecture"]) == (etat, libelle) and fiche.endswith(f"{GRILLE}**{libelle}**.")
    assert [(t["lecture"], t["etat"]) for t in faits["traitements"]] == [(pages.RECADRAGE_FILS_EN_BREF[lecture], etat)]
    perdues = sum((imitation.get("ecartees") or {}).values())
    assert (f" {perdues} images perdues." if perdues else " Aucune image perdue.") in fiche
    # la fiche donne le recadrage sur un fil puis sur plusieurs, qui ne dépend pas de la lecture
    assert "le recadrage prend 4,6 ms sur un fil, 2,7 ms sur plusieurs" in fiche
    if "verdicts" in imitation:
        # le passage dont le verdict change est compté, et la fiche le dit à côté de la durée
        assert ("Passages où le verdict du flux est celui que la référence rend hors ligne, selon la répétition : une copie "
                "par caméra, recadrage sur plusieurs fils, 24 à 25 sur 25.") in texte
        assert "ms (**non suivi**, verdicts changés)." in fiche
        assert [t["memes_verdicts"] for t in faits["traitements"]] == [4]


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(protocole, etape11, etape5, etape10, tmp_path):
    from scripts import tracer_journal
    _, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path)
    faits = json.loads(json.dumps(pages._av_recadrage_fils(mesures)))
    assert {cle: faits[cle] for cle in ("etat", "lecture", "nom", "repetitions", "budget", "cameras")} == {
        "etat": pages.BON, "lecture": "plus court avec le recadrage sur plusieurs fils, budget tenu", "nom": "Core ML INT8",
        "repetitions": 5, "budget": 22.2, "cameras": 3}
    assert faits["reference"]["titre"] == NOMS[REFERENCE] and [t["titre"] for t in faits["traitements"]] == [NOMS[LU]]
    assert [(t["lecture"], t["etat"], t["plus_court"]) for t in faits["traitements"]] == [
        ("plus court, budget tenu", pages.BON, True)]
    for nom, chiffres in ((REFERENCE, faits["reference"]), (LU, faits["traitements"][0])):
        assert chiffres["p95"] == chiffres["complets_p95"] == [attendu(nom, rang) for rang in range(1, 6)]
    # le panneau du calcul : les deux exécutions, avec le calcul, le recadrage et les appels au moteur, et l'écart
    parts = faits["parts"]
    assert set(parts) == {"reference", "fils", "retire"}
    assert all(set(valeurs) == {"calcul", "recadrage", "moteur"} for valeurs in parts.values())
    assert tuple(pages.RECADRAGE_FILS_FAITS) == ("calcul", "recadrage", "moteur")
    assert parts["reference"]["recadrage"] == [4.6] * 5 and parts["fils"]["recadrage"] == [2.7] * 5
    assert parts["retire"]["recadrage"] == [1.9] * 5 and parts["retire"]["calcul"] == [1.5] * 5
    tailles = {}
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape20"](faits, theme).enregistrer(tmp_path, "etape20", theme)
        tailles[theme] = fichier.stat().st_size
        assert tailles[theme] > 10_000
        # sans les parts, la figure reste celle des étapes à plusieurs traitements, plus petite
        sans = {cle: valeur for cle, valeur in faits.items() if cle != "parts"}
        court = tmp_path / tracer_journal.FIGURES["etape20"](sans, theme).enregistrer(tmp_path, "etape20_sans", theme)
        assert 10_000 < court.stat().st_size < tailles[theme]
    assert pages.TITRES_AVANCEES[20] == "Le recadrage sur plusieurs fils" and 20 in pages.GRILLE_AVANT_LA_MESURE
    assert pages.FAITS_AVANCEES[20] is pages._av_recadrage_fils and pages.TEXTES_AVANCEES[20] is pages._av_texte_20
    assert set(tracer_journal.FIGURES) == {"bilan", *(f"etape{numero}" for numero in pages.FAITS_AVANCEES)}


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape11, etape19, etape5, publie):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    lisezmoi = (RACINE / "README.md").read_text()
    dossier = etape.dossier_des_mesures(protocole, etape5)
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    fiche = lisezmoi.split(TITRE)[1].split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    assert f"(../configs/{PROTOCOLE.name})" in journal and "<!-- debut:avancees etape20 -->" in fiche
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal recadrage_fils -->" in suite) == (not mesuree) == (20 not in ETAPES_JOURNAL)
    assert journal.count("<!-- debut:journal recadrage_fils -->") == 1
    if not mesuree:
        assert "L'étape 20 est déclarée : le recadrage sur plusieurs fils." in suite and A_MESURER in suite
        assert f"`{mesure['commande']} mesurer`" in suite
        assert FICHE_A_MESURER in fiche and "(docs/amelioration_continue.md#la-suite)" in fiche
        assert re.search(r"^\*Déclarée le 2[23] décembre 2026\.\* \*\*La question\.\*\*", fiche.strip())
        # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
        # des deux pistes que l'étape 19 laissait écrites, l'étape mesure la seconde, et la première reste sans étape
        assert ("Deux pistes restaient écrites : mesurer ce que la réception d'une image coûte sur une ligne, là où le "
                "banc décodait un fichier, ce qui demande des caméras; et alléger le recadrage, la plus grosse part du "
                "calcul hors des appels au moteur, à condition que les verdicts ne changent pas. L'étape 20 mesure la "
                "seconde, d'une seule façon : le même recadrage, calculé sur plusieurs fils. La première n'est pas "
                "déclarée, et rien ne dit qu'elles suffisent sur une ligne.") in suite
        # ce que l'étape 19 a publié du recadrage, avec le traitement qui sert ici de référence
        connu = connu_d_avance(protocole, publie)
        parts, par_camera, moteur2 = connu["reference"]["parts"], connu["recadrage"], connu["moteur2"]
        hors_des_appels = ("etape1_preparation", "etape1_suite", "etape2_preparation", "etape2_suite", "remise")
        assert all(min(parts["recadrage"]) > max(parts[part]) for part in hors_des_appels)
        assert sum(min(par_camera[camera]) > max(moteur2[camera]) for camera in par_camera) == 1
        assert ("à l'étape 19, c'est la plus grosse part du calcul d'une image hors des appels au moteur, et pour une des "
                "trois caméras ce recadrage prend plus de temps que l'appel au moteur de l'étape 2.") in suite
        en_bref = " ".join(fiche.split())
        assert ("Entre les deux modèles, la chaîne recadre un carré autour de la pièce : c'est la plus grosse part du "
                "calcul d'une image hors des appels au moteur, et elle est calculée sur un seul fil.") in en_bref
        # le recadrage publié est calculé sur un fil : la bibliothèque le demande à OpenCV en se chargeant
        bibliotheque = importlib.util.find_spec("ultralytics")
        if bibliotheque:
            assert "cv2.setNumThreads(0)" in (Path(bibliotheque.origin).parent / "utils" / "__init__.py").read_text()
        assert ("Il est calculé sur un seul fil : en se chargeant, Ultralytics demande à OpenCV de n'en utiliser "
                "qu'un.") in suite
        # les deux exécutions citées sont celles du protocole
        fusion = etape.protocole_du_flux(protocole, etape11)["traitements"]
        assert protocole["etape_19"]["traitement"] == REFERENCE == etape19["traitements"]["lus"][0]
        assert {(fusion[nom]["copies"], fusion[nom]["chaine"], fusion[nom]["decodage_apres_periodes"])
                for nom in (REFERENCE, LU)} == {("processus", CHAINE, 0.5)}
        assert ("L'étape rejoue le même flux de deux façons, avec les mêmes fichiers de modèles, une copie par caméra dans "
                "trois processus, la chaîne dont l'étape 1 reçoit 320 px et le rejeu qui décode après le calcul : le "
                "traitement que l'étape 19 a lu, qui sert de référence; et le même, chaque copie rendant à OpenCV ses fils "
                "une fois ses modèles chargés, de sorte que le recadrage se calcule sur plusieurs fils, comme la mise à "
                "l'échelle de l'image que la bibliothèque fait avant chaque appel d'un modèle.") in suite
        assert fusion[LU] == {**fusion[REFERENCE], "recadrage": "fils", "parts": protocole["recadrage"]["chaine"]}
        assert ("Rien d'autre ne change : le carré recadré est le même, octet pour octet, les deux modèles reçoivent les "
                "mêmes images, et ni le seuil ni les verdicts hors ligne ne sont rejugés. Aucune autre façon de recadrer "
                "n'est essayée : une autre interpolation ou un carré d'une autre taille changerait les pixels que l'étape "
                "2 reçoit.") in suite
        assert ("Le carré recadré est le même, octet pour octet : les verdicts ne peuvent pas changer. Rien ne garantit "
                "que les résultats sortent plus tôt.") in en_bref
        # le rejeu qui décode après le calcul sert aux deux exécutions, sans être adopté
        assert ("Se servir du rejeu qui décode après le calcul ne l'adopte pas : la référence est rejouée dans les mêmes "
                "répétitions, et les mesures des étapes 11 à 19 ne sont pas réécrites.") in suite
        ordre = protocole["ordre"]["repetitions"]
        assert protocole["repetitions"]["nombre"] == 5 and all(b == a[::-1] for a, b in zip(ordre, ordre[1:]))
        assert ("Cinq répétitions rejouent les deux exécutions, en commençant tour à tour par l'une et par "
                "l'autre.") in suite
        # la grille de l'étape : elle lit d'abord si les résultats sortent plus tôt, puis le budget
        s19 = synthese_publiee(publie, protocole["etape_19"])
        assert s19["combinaisons"][f"{REFERENCE}/simultanee"]["lecture"] == flux.TENU
        assert "tenu" not in protocole["lecture"] and LECTURES <= set(protocole["lecture"])
        assert ("La grille n'est pas celle des étapes 15 à 19 : la référence tient déjà le budget, et une grille qui lit "
                "« tenu » dès que le budget l'est ne dirait rien du recadrage. Celle-ci lit d'abord, sur le 95e centile du "
                "total, si les 5 valeurs du traitement sont toutes sous les 5 de la référence : pas plus court, sinon, que "
                "le budget soit tenu ou non; plus court, budget tenu, ou plus court, budget dépassé, selon que le budget "
                "tient ou non à chaque répétition; flux non suivi, si une image est perdue, un verdict changé ou un "
                "résultat rendu après l'image suivante.") in suite
        # ce qui est relevé à côté, et ce qui ne s'y lit pas
        assert set(protocole["parts"]) >= {"retire", "par_camera"} and protocole["livraisons"]["regle"].startswith("aucune")
        assert ("À côté, hors de la grille et fixé d'avance : le calcul part par part dans les deux exécutions, ce que "
                "plusieurs fils retirent à chaque part, le recadrage par caméra, et ce que le rejeu relève en livrant. "
                "Aucune règle ne se lit sur ces chiffres : ils disent si le recadrage raccourcit, et si les autres parts "
                "s'allongent pendant que ses fils tournent.") in suite
        # ce qui a été vu avant la mesure, sans durée, et ce qui est connu d'avance : une borne, aucune lecture annoncée
        assert ("Ce qui a été vérifié avant, sans rien chronométrer : OpenCV est construit sur cette machine avec de quoi "
                "calculer sur plusieurs fils, et n'en utilise qu'un une fois Ultralytics chargé; sur des images du test, "
                "le carré recadré et l'image mise à l'échelle par la bibliothèque sont les mêmes, octet pour octet, sur "
                "un fil et sur plusieurs; et trois processus chargeant la chaîne au recadrage sur plusieurs fils rendent, "
                "pour chaque image, les détections de la chaîne publiée.") in suite
        assert ("Ce qui est connu d'avance : même si le recadrage ne prenait plus rien, le calcul ne perdrait à la médiane "
                "que ce que le recadrage y prend; et rien ne dit ce que plusieurs fils donnent pendant que trois copies "
                "calculent, puisqu'ils partagent les cœurs de la machine avec elles et peuvent allonger les autres parts. "
                "L'arithmétique n'annonce aucune lecture.") in suite
        # ce que la mesure ne dira pas, et ce qu'elle ne changera pas
        assert ("Ce que la mesure ne dira pas : ce que plusieurs fils donneraient sur une machine qui a moins de cœurs "
                "libres, ni ce que la réception d'une image coûte sur une ligne.") in suite
        assert ("Le tableau ne change pas dans cette étape : si le traitement raccourcit le 95e centile sans changer les "
                "verdicts, le recadrage sur plusieurs fils sera proposé avec la copie par caméra dont l'étape 1 passe à "
                "320 px, sans être adopté, et la chaîne publiée gardera son recadrage sur un fil. Sinon, l'hypothèse sera "
                "écartée et restera écrite.") in suite
    assert "temps réel" not in suite and "temps réel" not in fiche
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == protocole["repetitions"]["nombre"]
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()


# ------------------------------------------------------------------ la mesure publiée, et ce que le journal en écrit

def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape11, etape5, publie):
    mesure, dossier = protocole["mesure"], etape.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 20 pas encore mesurée")
    fusion = etape.protocole_du_flux(protocole, etape11)
    publies = flux.rapports_publies(fusion, etape5)
    prevues = protocole["repetitions"]["nombre"]
    assert [rapport["numero"] for rapport, _ in publies] == list(range(1, prevues + 1))
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        [f"repetition_{n}.json" for n in range(1, prevues + 1)] + [f"detail_{n}.json.gz" for n in range(1, prevues + 1)]
        + [mesure["synthese"]])
    lus = etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5)
    budget, periode, decimales = flux.budget_ms(etape5), flux.periode_ms(fusion), flux.decimales_de_la_grille(fusion)
    for rapport, detail in publies:
        ecarts, _ = flux.ecarts_avec_le_detail(rapport, detail, lus["verdicts"], budget, periode, decimales)
        assert ecarts == [], rapport["numero"]
        assert rapport["complete"] and "limite_passages" not in rapport and not rapport["meta"]["code"]["modifie"]
        assert rapport["ordre"] == protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        assert rapport["meta"]["commande"] == f"{mesure['commande']} mesurer"
        # les deux exécutions chargent les deux fichiers de la même chaîne : l'étape 1 à 320 px, l'étape 2 de l'étape 10
        assert rapport["modeles"] == {moteur: {e: modele["sha256"] for e, modele in etapes.items()}
                                      for moteur, etapes in lus["fiche"]["modeles"].items()}
        assert [f"{execution['traitement']}/{execution['arrivee']}" for execution in rapport["executions"]] \
            == rapport["ordre"]
        for execution, publiee in zip(rapport["executions"], detail["executions"], strict=True):
            assert execution["moteur"] == MOTEUR and execution["seuil"] == lus["seuils"][MOTEUR]
            assert execution["copies"] == {"nombre": 3, "dans": "processus"}
            assert execution["decodage_apres_periodes"] == 0.5
            # le détail porte une ligne de parts par image traitée et une livraison par image livrée
            assert publiee["traitement"] == execution["traitement"] and publiee["parts"]["colonnes"] == COLONNES
            assert len(publiee["parts"]["images"]) == len(publiee["images"]) == execution["images"]["traitees"]
            assert publiee["livraisons"]["colonnes"] == list(etape.LIVRAISONS)
            assert len(publiee["livraisons"]["images"]) == execution["images"]["livrees"]
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *fusion["etat_de_la_machine"]["releves"]}
        assert "/Users/" not in json.dumps(rapport)
    attendue = etape.synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                              synthese_publiee(publie, protocole["etape_19"]), [detail for _, detail in publies])
    assert json.loads((dossier / mesure["synthese"]).read_text()) == attendue


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etape11, etape19,
                                                                                           etape5, publie):
    """« Planifier », « Réaliser », « Agir », « La suite » et la fiche du README sont écrits à la main, sans durée
    mesurée : chaque constat qu'ils donnent se relit ici dans la synthèse, les rapports et le détail publiés."""
    import statistics
    from collections import Counter
    from datetime import date, timedelta

    from inspection.un_seul_appel import COMPLETS, INCOMPLETS
    mesure, dossier = protocole["mesure"], etape.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 20 pas encore mesurée")
    s = json.loads((dossier / mesure["synthese"]).read_text())
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count('<a id="{0}" name="{0}"></a>'.format(ETAPES_JOURNAL[20])) == 1
    section = journal.split(TITRE)[1].split("\n## ")[0].split('\n<a id="')[0]
    planifier = section.split("**Planifier.**")[1].split("**Réaliser.**")[0]
    realiser = section.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = section.split("<!-- debut:journal recadrage_fils -->")[1].split("<!-- fin:journal -->")[0]
    agir = section.split("**Agir.**")[1].split("\nCommits : ")[0]
    commits = section.split("\nCommits : ")[1].split(". Détail")[0]
    suite = journal[journal.index("## La suite"):]
    fiche = (RACINE / "README.md").read_text().split(TITRE)[1]
    fiche = fiche.split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    question, decision = fiche.split("**La question.**")[1].split("<!--")[0], fiche.split("**La décision.**")[1]
    regles = a_plat(PROTOCOLE.read_text())
    prevues, budget, periode = s["repetitions_prevues"], s["budget_ms_par_image"], s["periode_ms"]
    ref, lu = (s["combinaisons"][f"{nom}/{s['lecture']['arrivee']}"] for nom in (REFERENCE, LU))
    fusion = etape.protocole_du_flux(protocole, etape11)
    publies = flux.rapports_publies(fusion, etape5)
    details = [detail for _, detail in publies]
    s19 = synthese_publiee(publie, protocole["etape_19"])

    def execution(detail, traitement):
        return next(e for e in detail["executions"] if e["traitement"] == traitement)

    def pieces(detail, traitement):
        return {tuple(p["sources"]): (p["verdict"], p["score"]) for p in execution(detail, traitement)["pieces"]}

    def lues(valeurs):                                                          # les durées se lisent à 0,1 ms
        return [round(x, 1) for x in valeurs]

    def chacune(condition, *series):
        return all(condition(*valeurs) for valeurs in zip(*series, strict=True))

    def premiers_instants(publiee):                 # le compteur des instants saute pendant la pause entre deux passages
        instants = sorted({image[0] for image in publiee["images"]})
        return {instants[0], *(b for a, b in zip(instants, instants[1:]) if b - a > 1)}

    def aux_instants_complets(publiee, valeur):
        """{caméra: [valeur(image, ses parts)]} sur les images des instants où les trois caméras ont une image traitée."""
        tailles, series = Counter(image[0] for image in publiee["images"]), {}
        for image, ligne in zip(publiee["images"], publiee["parts"]["images"], strict=True):
            if tailles[image[0]] == 3:
                series.setdefault(image[1], []).append(valeur(image, ligne))
        return series

    # ---- la lecture, telle quelle : plus court que la référence à chaque répétition, et dans le budget
    libelle = "plus court avec le recadrage sur plusieurs fils, budget tenu"
    assert s["lecture"]["etape"] == etape.PLUS_COURT_TENU and s["lecture"]["retenus"] == [LU]
    assert s["lecture"]["traitements"][LU] == {"plus_court": True, "lecture": etape.PLUS_COURT_TENU}
    assert agir.strip().startswith("Plus court, budget tenu.")
    assert f"**{libelle}**" in verifier and f"**{libelle}**" in fiche
    assert lu["conditions"]["budget_par_image"] == ref["conditions"]["budget_par_image"] == prevues
    assert max(lues(lu["total"]["p95"])) < min(lues(ref["total"]["p95"])) and max(lues(ref["total"]["p95"])) <= budget
    assert ("le 95e centile du total est plus court à chacune des cinq répétitions quand OpenCV a ses fils dans chaque "
            "copie") in agir
    assert chacune(lambda a, b: 5.0 < b - a < 6.0 and 0.22 < (b - a) / b < 0.29, lu["total"]["p95"], ref["total"]["p95"])
    assert ("les cinq valeurs sont toutes sous les cinq de la référence, rejouée dans les mêmes répétitions, de plus de "
            "cinq millisecondes, le quart environ du 95e centile de la référence") in agir
    rappel = s["etape_19"]
    assert rappel["traitement"] == REFERENCE == protocole["etape_19"]["traitement"]
    s19_ref = s19["combinaisons"][f"{REFERENCE}/{s['lecture']['arrivee']}"]
    assert all(1.5 < budget - p95 < 2.0 for p95 in ref["total"]["p95"] + s19_ref["total"]["p95"])
    assert all(6.5 < budget - p95 < 7.5 for p95 in lu["total"]["p95"])
    assert ("Le budget tient à chaque répétition avec les deux traitements : la référence passe dessous d'un peu moins de "
            "deux millisecondes, comme à l'étape 19, et le recadrage sur plusieurs fils de sept millisecondes "
            "environ") in agir
    # ---- c'est le calcul de la chaîne qui raccourcit : seuls les fils d'OpenCV séparent les deux traitements
    assert fusion["traitements"][LU] == {**fusion["traitements"][REFERENCE], "recadrage": "fils",
                                         "parts": protocole["recadrage"]["chaine"]}
    assert lu["moteur"] == ref["moteur"] == MOTEUR and s["memes_modeles"] is True
    assert lu["copies"] == ref["copies"] == {"nombre": 3, "dans": "processus"}
    assert lu["decodage_apres_periodes"] == ref["decodage_apres_periodes"] == 0.5
    assert (ref["recadrage"], lu["recadrage"]) == ({"fils": False}, {"fils": True})
    for detail in details:
        rendus = {nom: pieces(detail, nom) for nom in (REFERENCE, LU)}
        assert rendus[REFERENCE] == rendus[LU] and len(rendus[LU]) == s["passages"] == 25
    assert "cette fois, c'est le calcul de la chaîne qui raccourcit, et non le banc qui pèse moins" in agir
    assert ("Les fichiers de modèles, le seuil, les copies et le rejeu sont les mêmes dans les deux traitements; seul "
            "change le nombre de fils dont OpenCV se sert dans chaque copie") in agir
    assert ("pour chaque pièce, les deux traitements rendent le même verdict et le même score, à chaque "
            "répétition") in agir
    assert "le carré recadré restant le même, octet pour octet" in decision
    # le code publié de l'inspection n'est pas touché : seule la chaîne de cette étape règle les fils d'OpenCV
    sources = {chemin.name: chemin.read_text() for chemin in (RACINE / "inspection").glob("*.py")}
    assert [nom for nom, texte in sorted(sources.items()) if "setNumThreads" in texte] == ["recadrage_fils.py"]
    assert issubclass(etape.ChaineAuRecadrageEnFils, parts_du_calcul.ChaineChronometree)
    assert ("Le code publié de l'inspection n'a pas été touché : la chaîne de cette étape charge la chaîne qui relève "
            "ses parts, celle de l'étape 19, puis rend à OpenCV ses fils, une fois, pour tout le processus de la "
            "copie") in realiser
    assert "La chaîne publiée garde son recadrage sur un fil." in regles + agir
    # ---- le flux est suivi; à la médiane et par image
    for copie in (ref, lu):
        conditions = copie["conditions"]
        assert copie["mesurees"] == prevues and copie["echecs"] == 0
        assert conditions["aucune_image_perdue"] == conditions["memes_verdicts"] == prevues
        assert conditions["avant_l_image_suivante"] == prevues
    assert ref["lecture"] == lu["lecture"] == flux.TENU
    assert ("Le flux est suivi avec les deux traitements : aucune image n'est perdue, et pour chaque pièce le verdict "
            "est celui que la chaîne rend hors ligne") in agir
    assert chacune(lambda a, b: 2.0 < b - a < 2.5, lu["total"]["mediane"], ref["total"]["mediane"])
    assert "À la médiane, le total baisse d'un peu plus de deux millisecondes à chaque répétition" in agir
    assert chacune(lambda dedans, traitees: dedans / traitees > 0.98, ref["images_sous_le_budget"], ref["images"]["traitees"])
    assert chacune(lambda fils, fil, traitees: 0 < fils - fil < 0.01 * traitees,
                   lu["images_sous_le_budget"], ref["images_sous_le_budget"], lu["images"]["traitees"])
    assert ("Plus de quatre-vingt-dix-huit images sur cent sortaient déjà dans le budget avec la référence, et il en "
            "sort à peine plus avec le recadrage sur plusieurs fils") in agir
    # ---- le constat à côté dit la même chose que la grille; la référence retrouve l'étape 19, mesurée la veille
    assert s["instants_complets"]["plus_court"] == {LU: True}
    complets = {nom: copie["instants"][COMPLETS]["total"]["p95"] for nom, copie in ((REFERENCE, ref), (LU, lu))}
    assert max(complets[LU]) < min(complets[REFERENCE]) and max(lues(complets[REFERENCE])) <= budget
    assert ("sur les seuls instants complets, les cinq 95e centiles sont tous sous ceux de la référence, et tous dans "
            "le budget") in agir
    for duree in ("mediane", "p95"):
        assert (rappel["total"][duree]["min"], rappel["total"][duree]["max"]) == (min(s19_ref["total"][duree]),
                                                                                  max(s19_ref["total"][duree]))
        assert max(ref["total"][duree]) - rappel["total"][duree]["min"] < 0.5
        assert rappel["total"][duree]["max"] - min(ref["total"][duree]) < 0.5
    jours = {meta["date"][:10] for meta in s["meta"]["repetitions"].values()}
    jours_19 = {meta["date"][:10] for meta in s19["meta"]["repetitions"].values()}
    assert len(jours) == len(jours_19) == 1
    assert date.fromisoformat(min(jours)) - date.fromisoformat(min(jours_19)) == timedelta(days=1)
    assert s["materiel"] == s19["materiel"]
    assert ("La référence retrouve à moins d'une demi-milliseconde la médiane et le 95e centile que l'étape 19 a "
            "publiés pour le même traitement, la veille") in agir
    assert min(jours) == "2026-12-22" and "*22 décembre 2026*" in section
    assert re.search(r"^\*22 décembre 2026\.\* \*\*La question\.\*\*", fiche.strip())
    # ---- pourquoi le 95e centile baisse plus que la médiane : il tenait à la caméra dont le recadrage est le plus long
    rang_recadrage, lentes = COLONNES.index("recadrage"), set()
    for detail in details:
        publiees = {nom: execution(detail, nom) for nom in (REFERENCE, LU)}
        recadrages = {nom: aux_instants_complets(publiee, lambda image, ligne: ligne[rang_recadrage])
                      for nom, publiee in publiees.items()}
        totaux = {nom: aux_instants_complets(publiee, lambda image, ligne: image[4]) for nom, publiee in publiees.items()}
        recadrage = {nom: {camera: statistics.median(valeurs) for camera, valeurs in series.items()}
                     for nom, series in recadrages.items()}
        mediane = {nom: {camera: statistics.median(valeurs) for camera, valeurs in series.items()}
                   for nom, series in totaux.items()}
        lente = max(recadrage[REFERENCE], key=recadrage[REFERENCE].get)
        autres = [camera for camera in recadrage[REFERENCE] if camera != lente]
        lentes.add(lente)
        assert len(autres) == 2
        des_trois = statistics.median(valeur for valeurs in recadrages[REFERENCE].values() for valeur in valeurs)
        assert 1.8 < recadrage[REFERENCE][lente] / des_trois < 2.0
        assert all(mediane[REFERENCE][lente] - mediane[REFERENCE][camera] > 3.0 for camera in autres)
        toutes = [valeur for valeurs in totaux[REFERENCE].values() for valeur in valeurs]
        centile = flux.resumer(toutes)["p95"]
        au_dessus = {camera: sum(valeur > centile for valeur in valeurs) for camera, valeurs in totaux[REFERENCE].items()}
        assert au_dessus[lente] > 0.8 * sum(au_dessus.values())
        assert 5.5 < recadrage[REFERENCE][lente] - recadrage[LU][lente] < 6.5
        gain = {camera: mediane[REFERENCE][camera] - mediane[LU][camera] for camera in mediane[REFERENCE]}
        assert 5.0 < gain[lente] < 5.5 and all(gain[lente] > gain[camera] + 2.0 > 2.0 for camera in autres)
        assert max(mediane[LU].values()) - min(mediane[LU].values()) < 1.0
    assert len(lentes) == 1
    par_camera = {nom: copie["recadrage_par_camera"] for nom, copie in ((REFERENCE, ref), (LU, lu))}
    assert max(par_camera[REFERENCE], key=lambda camera: min(par_camera[REFERENCE][camera])) == str(lentes.pop())
    assert ("Avec la référence, le recadrage de l'une des trois est près de deux fois plus long que la médiane des "
            "trois, et ses images sortent, à la médiane, plus de trois millisecondes après celles de chacune des deux "
            "autres : aux instants complets, c'est elle qui porte le 95e centile, plus de huit sur dix des images "
            "au-dessus étant les siennes") in agir
    assert ("Avec le recadrage sur plusieurs fils, son recadrage perd six millisecondes environ, son total un peu plus "
            "de cinq à la médiane, et les trois caméras sortent à moins d'une milliseconde l'une de l'autre") in agir
    assert "Le gain vient surtout de la caméra au recadrage le plus long." in decision
    rangs_ref, rangs_lu = ref["total_par_rang_de_service"], lu["total_par_rang_de_service"]
    assert chacune(lambda un, deux, trois: un < deux < trois, rangs_lu["1"], rangs_lu["2"], rangs_lu["3"])
    assert chacune(lambda fils, fil: 4.8 < fil - fils < 5.4, rangs_lu["3"], rangs_ref["3"])
    assert chacune(lambda fils, fil: 1.0 < fil - fils < 1.5, rangs_lu["1"], rangs_ref["1"])
    assert ("la troisième image servie d'un instant, la plus lente des trois, sort cinq millisecondes environ plus tôt "
            "à la médiane, la première un peu plus d'une milliseconde") in agir
    # ---- où le gain se loge, et ce que les appels au moteur en reprennent
    parts = s["parts"]
    assert (parts["reference"], parts["fils"]) == (REFERENCE, LU)
    retire = parts["retire"]
    assert chacune(lambda fils, fil: fils / fil < 0.25, lu["parts"]["recadrage"], ref["parts"]["recadrage"])
    assert all(3.0 < x < 3.3 for x in retire["recadrage"]) and len(par_camera[REFERENCE]) == 3
    for camera in par_camera[REFERENCE]:
        assert chacune(lambda fil, fils: 4.6 < fil / fils < 5.4, par_camera[REFERENCE][camera], par_camera[LU][camera])
    assert ("le recadrage prend à la médiane moins du quart de ce qu'il prenait sur un fil : il perd un peu plus de "
            "trois millisecondes à chaque répétition, et il est près de cinq fois plus court pour chacune des trois "
            "caméras") in agir
    assert all(2.0 < x < 2.6 for x in retire["calcul"]) and all(-0.7 < x < -0.3 for x in retire["moteur"])
    assert chacune(lambda un, deux: deux < 3 * un < 0, retire["etape1_moteur"], retire["etape2_moteur"])
    assert ("Le calcul d'une image, lui, ne perd qu'un peu plus de deux millisecondes : les appels au moteur reprennent "
            "une part du gain. Ils s'allongent d'une demi-milliseconde environ à chaque répétition, surtout celui de "
            "l'étape 2") in agir
    assert ("ils partagent les cœurs de la machine avec elles et avec ce qui y tourne déjà, et ils peuvent allonger "
            "les autres parts") in regles
    assert "La mesure ne dit pas si cet allongement vient de ce partage ou d'autre chose" in agir
    for part in ("etape1_preparation", "etape2_preparation"):
        assert all(-0.06 < x < 0 for x in retire[part])
    assert ("La mise à l'échelle que la bibliothèque fait avant chaque appel, calculée elle aussi sur plusieurs fils, "
            "ne raccourcit pas : la préparation de chaque appel prend quelques centièmes de milliseconde de plus, à "
            "chaque répétition") in agir
    assert all(2.7 < x < 3.0 for x in retire["autour"]) and all(abs(x) < 0.05 for x in retire["remise"])
    assert ("Ce qui entoure les appels perd près de trois millisecondes, et la remise de l'image d'un processus à "
            "l'autre ne change pas") in agir
    # la borne connue d'avance tient : à la médiane, le calcul perd moins que ce que le recadrage y prenait
    assert chacune(lambda perdu, recadrage: perdu < recadrage, retire["calcul"], ref["parts"]["recadrage"])
    assert ("même si le recadrage ne prenait plus rien, le calcul ne perdrait à la médiane que ce que le recadrage y "
            "prend") in planifier
    # ---- ce qui ne raccourcit pas : le total le plus long, celui d'une image du premier instant d'un passage
    assert all(37.0 < x < 41.0 for x in lu["total"]["max"])
    assert sum(37.0 < x < 41.0 for x in ref["total"]["max"]) == prevues - 1
    assert ("Le total le plus long d'une répétition ne baisse pas : avec le recadrage sur plusieurs fils, il reste "
            "proche de quarante millisecondes à chaque répétition, comme celui de la référence à quatre répétitions "
            "sur cinq") in agir
    for (rapport, detail), le_plus_long in zip(publies, ref["total"]["max"], strict=True):
        for nom in (REFERENCE, LU):
            publiee = execution(detail, nom)
            premiers, tailles = premiers_instants(publiee), Counter(image[0] for image in publiee["images"])
            assert len(premiers) == s["passages"]
            premieres = [image for image in publiee["images"] if image[0] in premiers]
            assert sum(tailles[image[0]] < 3 for image in premieres) > 0.85 * len(premieres)
            if nom == LU or le_plus_long < 41.0:
                assert max(publiee["images"], key=lambda image: image[4])[0] in premiers
            hors = [image for image in publiee["images"] if round(image[4], 1) > budget]
            traitees = next(e for e in rapport["executions"] if e["traitement"] == nom)["images"]["traitees"]
            sous = (lu if nom == LU else ref)["images_sous_le_budget"][rapport["numero"] - 1]
            assert len(hors) == traitees - sous
            if nom == LU:
                assert len(hors) < 30 and sum(image[0] in premiers for image in hors) > 0.8 * len(hors)
    assert ("C'est à chaque fois celui d'une image du premier instant d'un passage, après la pause pendant laquelle le "
            "rejeu ne livre rien, comme à l'étape 19") in agir
    assert ("avec le recadrage sur plusieurs fils, il en reste moins de trente par répétition, dont plus de huit sur "
            "dix au premier instant d'un passage") in agir
    incomplets = {nom: copie["instants"][INCOMPLETS]["total"]["p95"] for nom, copie in ((REFERENCE, ref), (LU, lu))}
    assert min(incomplets[REFERENCE] + incomplets[LU]) > budget
    assert ("Les instants incomplets, qui comptent presque toutes ces premières images, gardent un 95e centile "
            "au-dessus du budget avec les deux traitements; il tient à peu d'images, et la grille ne le lit pas") in agir
    assert "La mesure ne dit pas pourquoi la première image d'un passage est plus lente" in agir
    # ---- ce que le rejeu relève en livrant : les caméras livrent de la même façon; le décodage; l'accroc de la référence
    for duree in ("retard", "ecart"):
        for chiffre in ("mediane", "p95"):
            assert chacune(lambda fil, fils: abs(fil - fils) < 1.0, ref["livraisons"][duree][chiffre],
                           lu["livraisons"][duree][chiffre])
    assert ("Si, avec le recadrage sur plusieurs fils, les trois caméras ne livrent plus ensemble comme avec la "
            "référence, le journal l'écrit à côté de la lecture") in regles
    assert ("le retard d'une livraison sur l'instant prévu et l'écart entre la première et la dernière livraison d'un "
            "instant se tiennent à moins d'une milliseconde d'un traitement à l'autre, à la médiane comme au 95e "
            "centile, et la réserve que le protocole prévoyait n'a pas à jouer") in agir
    assert chacune(lambda fil, fils: 0.5 < fils - fil < 1.0, ref["livraisons"]["decodage"]["mediane"],
                   lu["livraisons"]["decodage"]["mediane"])
    assert lu["decodage_apres_periodes"] == 0.5
    assert ("Le décodage d'une image prend un peu plus de temps avec le recadrage sur plusieurs fils, plus d'une "
            "demi-milliseconde à la médiane, à chaque répétition; il tombe hors du calcul, une demi-période après la "
            "livraison, et la mesure ne dit pas pourquoi") in agir
    assert ref["images"]["livrees_en_retard"] == [0, 4, 0, 0, 0] and lu["images"]["livrees_en_retard"] == [0] * prevues
    assert ref["images"]["ecartees_tampon_plein"] == lu["images"]["ecartees_tampon_plein"] == [0] * prevues
    publiee = execution(details[1], REFERENCE)
    tard = [livraison for livraison in publiee["livraisons"]["images"] if livraison[3] > periode / 2]
    (accroc, trois), (suivant, une) = Counter(livraison[0] for livraison in tard).most_common()
    assert len(tard) == 4 and (trois, une) == (3, 1) and suivant == accroc + 1
    habituel = statistics.median(livraison[2] for livraison in publiee["livraisons"]["images"])
    assert all(livraison[2] > 4 * habituel for livraison in tard if livraison[0] == accroc)
    plus_longs = sorted(publiee["images"], key=lambda image: image[4])[-3:]
    assert {image[0] for image in plus_longs} == {accroc} and len({image[1] for image in plus_longs}) == 3
    assert "ont livré 4 images plus d'une demi-période après l'instant prévu" in verifier
    assert ("À la répétition 2, pendant l'exécution de la référence, des images ont été livrées avec plus d'une "
            "demi-période de retard, ce qu'aucune autre exécution de cette mesure ne montre") in realiser
    assert ("À la répétition 2, la référence a eu un accroc à un seul instant : les trois décodages y ont pris plus de "
            "quatre fois leur durée habituelle, les trois images ont été livrées avec plus d'une demi-période de "
            "retard, et leurs totaux sont les trois plus longs de cette exécution; une quatrième image, à l'instant "
            "suivant, a été livrée en retard elle aussi") in agir
    assert 4.5 < min(ref["total"]["p95"]) - max(lu["total"]["p95"]) < 5.0
    assert ("La lecture ne tient pas à cette répétition : les cinq 95e centiles du recadrage sur plusieurs fils sont "
            "tous sous le plus court des cinq de la référence, de près de cinq millisecondes") in agir
    # ---- ce qui suit la mesure, comme le protocole le fixait : un traitement proposé, rien d'adopté, rien de réécrit
    suite_fixee = ("le recadrage sur plusieurs fils est proposé avec la copie par caméra dont l'étape 1 passe à 320 px, "
                   "sans être adopté. Adopter ce traitement reste une étape à elle, décidée à part : la chaîne dont "
                   "l'étape 1 passe à 320 px n'est pas jugée dans les plis officiels, et le rejeu qui décode après le "
                   "calcul n'est pas adopté non plus. La chaîne publiée garde son recadrage sur un fil.")
    assert suite_fixee in regles and f"Ce qui suit, comme le protocole le fixait : {suite_fixee}" in agir
    assert "le tableau du journal ne change pas dans cette étape" in regles
    assert ("le tableau du journal ne changent pas dans cette étape, et les mesures des étapes 11 à 19 ne sont pas "
            "réécrites") in agir
    assert "Le résumé du README n'est pas modifié dans cette étape" in regles
    assert "Ce traitement est proposé, sans être adopté : la chaîne publiée garde son recadrage sur un fil." in decision
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[20]})" in decision and "#la-suite" not in fiche
    assert "Sur plusieurs fils, les résultats sortent-ils plus tôt?" in question
    # ---- ce que l'étape ne dit pas est dit, et la chaîne n'est dite temps réel nulle part
    assert "Ce que plusieurs fils donnent dépend des cœurs libres" in regles
    assert ("ce que plusieurs fils donneraient sur une machine qui a moins de cœurs, ou sur un poste dont les cœurs "
            "sont pris par autre chose") in agir
    assert ("ce que la réception d'une image coûte au poste sur une ligne, ni si elle occupe des cœurs que le recadrage "
            "prend ici") in agir
    assert "ce qui se passe à l'intérieur d'un appel au moteur, où Core ML choisit lui-même ses unités de calcul" in agir
    compares = "Les deux traitements sont comparés dans les mêmes répétitions, pas dans la même exécution."
    assert compares in regles and compares in agir and "Aucune caméra n'est branchée" in agir
    assert agir.count("temps réel") == 1 and "La chaîne n'est pas présentée comme temps réel." in agir
    assert "temps réel" not in planifier + realiser + verifier + suite + fiche
    # ---- « Planifier » : ce que le protocole fixait, au passé
    assert protocole["etape_19"]["traitement"] == REFERENCE == etape19["traitements"]["lus"][0]
    assert {(fusion["traitements"][nom]["copies"], fusion["traitements"][nom]["chaine"],
             fusion["traitements"][nom]["decodage_apres_periodes"]) for nom in (REFERENCE, LU)} == {("processus", CHAINE, 0.5)}
    assert "L'étape 19 laissait deux pistes écrites, et celle-ci mesure la seconde" in planifier
    assert ("le même flux est rejoué de deux façons, avec les mêmes fichiers de modèles, une copie par caméra dans "
            "trois processus, la chaîne dont l'étape 1 reçoit 320 px et le rejeu qui décode après le calcul : le "
            "traitement que l'étape 19 a lu, qui sert de référence; et le même, chaque copie rendant à OpenCV ses fils "
            "une fois ses modèles chargés") in planifier
    ordre = protocole["ordre"]["repetitions"]
    assert protocole["repetitions"]["nombre"] == 5 and all(b == a[::-1] for a, b in zip(ordre, ordre[1:]))
    assert "Cinq répétitions rejouent les deux exécutions, en commençant tour à tour par l'une et par l'autre." in planifier
    assert "La grille n'est pas celle des étapes 15 à 19" in planifier
    assert "Aucune règle ne se lit sur ces chiffres" in planifier and f"(../configs/{PROTOCOLE.name})" in planifier
    # ---- « Réaliser » : l'ordre écrit, dix exécutions, aucune interrompue ni en échec, le commit noté par les rapports
    assert [rapport["ordre"] for rapport, _ in publies] == ordre
    assert sum(len(rapport["executions"]) for rapport, _ in publies) == 10
    assert all(rapport["complete"] and not rapport["meta"]["code"]["modifie"] for rapport, _ in publies)
    code = {rapport["meta"]["code"]["commit"] for rapport, _ in publies}
    assert len(code) == 1 and f"code [`{code.pop()[:7]}`]" in commits and "protocole [`" in commits
    assert "chaque rapport note le commit du code, celui de la commande publiée, sans modification" in realiser
    assert "les dix exécutions ont suivi l'ordre écrit dans le protocole" in realiser
    assert s["repetitions_mesurees"] == prevues and len(list(dossier.iterdir())) == 2 * prevues + 1
    assert "Aucune répétition n'a été interrompue et aucune exécution n'a échoué." in realiser
    assert f"`{mesure['commande']} relire`" in realiser
    assert "Un essai court (`--limite`) est permis avant" in regles
    assert "Cet essai court de la commande, permis par le protocole, a tourné une fois" in realiser
    assert "aucune lecture n'en est tirée" in realiser
    assert all(etat["max"] < 10 for cle, etat in s["etat_de_la_machine"].items() if cle == "processeur_occupe_pct")
    assert "La machine était dans son état ordinaire" in realiser and "aucun calcul lourd lancé" in realiser
    # ---- « La suite » ne déclare plus cette étape : ce qu'elle a trouvé, ce qui reste proposé, ce qui manque
    assert "L'étape 20 est déclarée" not in suite and "<!-- debut:journal recadrage_fils -->" not in suite
    assert suite.split("\n\n")[1].startswith("Aucune étape n'est déclarée pour l'instant.")
    assert "L'étape 20 a mesuré la seconde, d'une seule façon : le même recadrage, calculé sur plusieurs fils." in suite
    assert ("les résultats sortent plus tôt à chaque répétition, dans le budget, avec les mêmes verdicts, et cette "
            "fois c'est le calcul de la chaîne qui raccourcit") in suite
    assert ("Le recadrage sur plusieurs fils est proposé avec cette copie par caméra, sans être adopté : la chaîne "
            "publiée garde son recadrage sur un fil.") in suite
    assert ("Ce qui manque pour adopter ce traitement reste écrit : juger dans les plis officiels la chaîne dont "
            "l'étape 1 passe à 320 px, et décider du rejeu qui décode après le calcul.") in suite
    assert "La première n'est pas déclarée, et rien ne dit qu'elles suffisent sur une ligne." in suite
