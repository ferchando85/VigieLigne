"""Le protocole de l'étape 15 (les trois images d'un instant en un seul appel), tel qu'il est écrit avant toute
mesure : il ne redéfinit rien des étapes 5, 10 et 11, un seul traitement s'ajoute et ses réglages sont ceux que le
dépôt publie déjà, les répétitions et leur ordre sont fixés, la grille se lit sur le 95e centile du total, et ce
qu'il dit connu d'avance se retrouve dans les mesures publiées de l'étape 11."""
import json
import math
import random
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import flux
from inspection import repetitions as rep
from inspection.chemins import RACINE, RESULTATS
from scripts import remplir_readme as pages

PROTOCOLE = RACINE / "configs" / "un_seul_appel.toml"
LECTURES = {"tenu", "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"}


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    """Le protocole de l'étape 11, que celui-ci lit sans rien en redéfinir."""
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_11"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape5(etape11):
    return tomllib.loads((PROTOCOLE.parent / etape11["etape_5"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def publie(etape5):
    """Le dossier des mesures publiées du découpage de l'étape 5."""
    return RESULTATS / etape5["mesure"]["decoupage"]


def a_plat(texte):
    """Les commentaires d'un protocole sur une seule ligne : une phrase s'y retrouve où qu'elle soit coupée."""
    return re.sub(r"\s+", " ", " ".join(ligne.lstrip("#") for ligne in texte.splitlines() if ligne.startswith("#")))


def par_instant(images, cameras=3):
    """(images des instants complets, images des autres instants) : un instant est complet quand chaque caméra y a
    une image traitée. `images` : les lignes du détail publié, [instant, caméra, file, calcul, total]."""
    tailles = Counter(image[0] for image in images)
    return ([image for image in images if tailles[image[0]] == cameras],
            [image for image in images if tailles[image[0]] != cameras])


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_5_10_et_11(protocole, etape11, etape5, publie):
    # le flux, la chaîne, les poids, les formes, le budget, l'état de la machine et la précision se lisent ailleurs
    assert set(protocole) == {"mesure", "etape_11", "traitements", "repetitions", "ordre", "lecture", "instants_complets"}
    e11, mesure11 = protocole["etape_11"], etape11["mesure"]
    assert e11["protocole"] == flux.PROTOCOLE.name == "latence_flux.toml"
    assert (e11["dossier"], e11["synthese"], e11["detail"]) == (mesure11["dossier"], mesure11["synthese"], mesure11["detail"])
    # la référence est le traitement et l'arrivée que la grille de l'étape 11 lisait
    assert (e11["traitement"], e11["arrivee"]) == (etape11["lecture"]["traitement"], etape11["lecture"]["arrivee"])
    assert (publie / e11["dossier"] / e11["synthese"]).exists()
    assert all((publie / e11["dossier"] / e11["detail"].format(numero=n)).exists() for n in range(1, 6))
    # tout s'écrit dans un dossier à part : aucun fichier des étapes 0, 5, 10 et 11 n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == "un_seul_appel" and mesure["etape_du_journal"] == 15
    assert mesure["dossier"] not in (mesure11["dossier"], etape11["etape_10"]["dossier"])
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)} | {mesure["synthese"]}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz", "synthese.json"}
    assert mesure["commande"] == "python scripts/banc_un_seul_appel.py"
    texte = a_plat(PROTOCOLE.read_text())
    assert "ce fichier les lit dans configs/latence_flux.toml et n'en redéfinit aucun" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte


def test_un_seul_traitement_s_ajoute_et_ses_reglages_sont_ceux_que_le_depot_publie_deja(protocole, etape11, publie):
    t, e11 = protocole["traitements"], protocole["etape_11"]
    assert set(t) == {"reference", "lu", t["lu"]} and (t["reference"], t["lu"]) == ("coreml_int8", "coreml_int8_lots")
    # la référence n'est pas réécrite ici : une image à la fois, telle que le protocole de l'étape 11 la fixe
    reference = etape11["traitements"][t["reference"]]
    assert t["reference"] == e11["traitement"] and (reference["lot_max"], reference["regroupement_ms"]) == (1, 0.0)
    # le traitement lu charge les mêmes fichiers de modèles : rien n'est exporté
    lu = t[t["lu"]]
    assert set(lu) == {"moteur", "lot_max", "regroupement_ms"} and lu["moteur"] == reference["moteur"] == "coreml_int8"
    fiche = json.loads((publie / etape11["etape_10"]["dossier"] / etape11["etape_10"]["modeles"]).read_text())
    assert set(fiche["modeles"][lu["moteur"]]) == {"etape1", "etape2"}
    assert all(len(modele["sha256"]) == 64 for modele in fiche["modeles"][lu["moteur"]].values())
    # le lot et son attente sont ceux de l'inspection en direct publiée à l'étape 0 et du lot de l'étape 11
    lots11 = etape11["traitements"][e11["traitement_par_lots"]]
    reglages = json.loads((publie / flux.PUBLICATION_ETAPE_0).read_text())["reglages"]
    assert (lu["lot_max"], lu["regroupement_ms"]) == (lots11["lot_max"], lots11["regroupement_ms"]) == (
        reglages["lot_max"], reglages["regroupement_ms"]) == (3, 10.0)
    assert lu["lot_max"] == etape11["flux"]["cameras"] == reglages["cameras"]
    texte = a_plat(PROTOCOLE.read_text())
    assert "ils ne sont pas ajustés pour cette mesure, et aucune autre valeur n'est essayée" in texte
    # une seule arrivée : celle de caméras qui regardent la même pièce; le contrôle simulé de l'étape 11 n'est pas rejoué
    assert e11["arrivee"] == protocole["lecture"]["arrivee"] == "simultanee"
    assert etape11["arrivees"]["decalage_en_periodes"][e11["arrivee"]] == [0.0, 0.0, 0.0]
    assert "simulé" in etape11["arrivees"]["decalee"]
    assert "L'arrivée décalée de l'étape 11 était un contrôle simulé : elle n'est pas rejouée." in texte
    # ce que le protocole rappelle de l'étape 11 y est écrit : aucun lot n'y était essayé avec Core ML
    assert "aucun lot n'est essayé avec eux" in a_plat((PROTOCOLE.parent / e11["protocole"]).read_text())
    assert "L'étape 11 l'écrivait : aucun lot n'a été essayé avec Core ML." in texte
    # ni modèle exporté pour un lot, ni autre moteur, ni chaîne à 320 px : dits d'avance
    assert "Ce n'est pas un modèle exporté pour un tenseur de trois images" in texte
    assert "la chaîne à 320 px, que les étapes 13 et 14 n'ont pas confirmée, n'est pas combinée au lot" in texte


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole, etape11):
    t, ordre, nombre = protocole["traitements"], protocole["ordre"], protocole["repetitions"]["nombre"]
    noms, arrivee = [t["reference"], t["lu"]], protocole["etape_11"]["arrivee"]
    assert nombre == 5 == etape11["repetitions"]["nombre"] == len(ordre["repetitions"])
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    # chaque répétition rejoue les deux traitements, une fois chacun
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # le traitement qui ouvre la première répétition est celui du tirage annoncé; l'ordre alterne ensuite
    premier = random.Random(ordre["graine"]).choice(noms)
    assert ordre["graine"] == 15 and "random.Random(15).choice(traitements)" in ordre["tirage"]
    assert [repetition[0].split("/")[0] for repetition in ordre["repetitions"]] == [
        premier if rang % 2 == 0 else next(nom for nom in noms if nom != premier) for rang in range(nombre)]
    # aucun des deux n'est toujours rejoué en second
    assert {repetition[1] for repetition in ordre["repetitions"]} == {f"{nom}/{arrivee}" for nom in noms}


def test_la_grille_se_lit_sur_le_95e_centile_du_total_face_a_la_reference(protocole, etape11):
    t, lecture = protocole["traitements"], protocole["lecture"]
    assert (lecture["traitement"], lecture["reference"]) == (t["lu"], t["reference"])
    assert (lecture["duree"], lecture["centile"]) == (etape11["lecture"]["duree"], etape11["lecture"]["centile"]) == ("total", 95)
    # les quatre conditions de l'étape 11, mot pour mot, et une cinquième entre les deux traitements
    assert lecture["conditions"] == [*flux.CONDITIONS, "plus_court"]
    assert all(lecture[condition] == etape11["lecture"][condition] for condition in flux.CONDITIONS)
    assert set(lecture) == {"traitement", "reference", "arrivee", "duree", "centile", "conditions",
                            *lecture["conditions"], *LECTURES}
    assert lecture["tenu"] == etape11["lecture"]["tenu"]                       # « tenu » garde son sens : le budget
    assert "tous sous les 5 de la référence" in lecture["plus_court"] and "précision des pages" in lecture["plus_court"]
    assert "mais pas le budget par image à chacune" in lecture["plus_court_budget_depasse"]
    assert "ne sont pas tous sous les 5 de la référence" in lecture["pas_plus_court"]
    assert "du traitement par lots" in lecture["non_suivi"] and "l'un des deux traitements" in lecture["incomplete"]
    texte = a_plat(PROTOCOLE.read_text())
    # la règle de séparation est celle de l'étape 10 : 5 valeurs toutes sous 5 autres, 1 rangement sur 252
    assert math.comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    # la lecture ne promet rien : « tenu » n'est pas attendu, et la médiane peut monter
    assert "La lecture « tenu » n'est donc pas attendue" in texte
    assert "La médiane du total peut donc monter même si le 95e centile baisse" in texte
    assert "Rien ne garantit qu'un lot de trois coûte moins que trois appels" in texte
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte
    # le tableau du journal et le résumé du README ne changent pas dans cette étape
    assert "le tableau du journal ne change pas dans cette étape" in texte
    assert "Le résumé du README n'est pas modifié dans cette étape." in texte


def test_le_constat_sur_les_instants_complets_est_fixe_d_avance_et_reste_hors_de_la_grille(protocole, etape11):
    a_cote, lecture = protocole["instants_complets"], protocole["lecture"]
    assert set(a_cote) == {"images", "duree", "centile", "plus_court", "pourquoi"}
    assert a_cote["images"] == etape11["flux"]["cameras"] == 3
    assert (a_cote["duree"], a_cote["centile"]) == (lecture["duree"], lecture["centile"])
    # la même règle que (e), sur les seules images des instants complets
    assert a_cote["plus_court"] == "sur les seules images des instants complets, " + lecture["plus_court"]
    assert "instants_complets" not in lecture["conditions"] and not any("instants complets" in lecture[cle] for cle in LECTURES)
    texte = a_plat(PROTOCOLE.read_text())
    assert "À côté, hors de la grille et fixé d'avance lui aussi" in texte
    assert "La lecture de l'étape ne se fait pas sur ce constat." in texte
    assert "la grille, elle, se lit sur toutes les images, comme à l'étape 11" in texte
    assert "rien n'est proposé au-delà de ce que la grille dit" in texte


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, etape11, etape5, publie):
    e11, texte, plage = protocole["etape_11"], a_plat(PROTOCOLE.read_text()), pages._flux_plage
    s = json.loads((publie / e11["dossier"] / e11["synthese"]).read_text())
    budget, c = pages.nombre(s["budget_ms_par_image"], 1), s["combinaisons"]
    # la question : ce que l'étape 11 a mesuré pour le traitement de référence
    lue = c[f"{e11['traitement']}/{e11['arrivee']}"]
    rangs = lue["total_par_rang_de_service"]
    assert (f"la première image servie sort {plage(rangs['1'])} après sa livraison, la deuxième {plage(rangs['2'])} et la "
            f"troisième {plage(rangs['3'])}, à la médiane; le 95e centile du total est de {plage(lue['total']['p95'])}, "
            f"pour un budget de {budget} ms") in texte
    assert f"la première image servie ne peut plus sortir {round(min(rangs['1']))} ms après sa livraison" in texte
    # le lot mesuré à l'étape 11, avec les poids PyTorch, à côté des mêmes poids une image à la fois
    traitements = etape11["traitements"]
    par_lots = traitements[e11["traitement_par_lots"]]
    serie = next(nom for nom in traitements["noms"]
                 if traitements[nom]["moteur"] == par_lots["moteur"] and traitements[nom]["lot_max"] == 1)
    lots, seule = c[f"{e11['traitement_par_lots']}/{e11['arrivee']}"], c[f"{serie}/{e11['arrivee']}"]
    assert (f"Avec les poids PyTorch, l'étape 11 a mesuré un lot : {plage(lots['calcul']['mediane'])} de calcul à la "
            f"médiane, contre {plage(seule['calcul']['mediane'])} pour une image seule, soit un total de "
            f"{plage(lots['total']['mediane'])} à la médiane et de {plage(lots['total']['p95'])} au 95e centile.") in texte
    # l'arithmétique du budget : le lot entier en 22 ms environ, soit 7 ms par image, quand une image en prend 15
    assert (f"une image à la fois, le calcul prend {plage(lue['calcul']['mediane'])} à la médiane : pour que le 95e "
            f"centile du total tienne dans {budget} ms, il faudrait le lot entier en 22 ms environ, soit 7 ms par "
            "image") in texte
    assert int(s["budget_ms_par_image"]) == 22 and int(s["budget_ms_par_image"] / 3) == 7
    assert min(lue["calcul"]["mediane"]) > 2 * s["budget_ms_par_image"] / 3
    # les instants du test : complets ou non, d'après le détail publié, les mêmes à chaque répétition
    cameras = etape11["flux"]["cameras"]
    files, totaux = {"complets": [], "incomplets": []}, {"complets": [], "incomplets": []}
    for numero in range(1, s["repetitions_mesurees"] + 1):
        detail = rep.lire_le_detail(publie / e11["dossier"] / e11["detail"].format(numero=numero))
        par_cle = {(e["traitement"], e["arrivee"]): e for e in detail["executions"]}
        for traitement in (e11["traitement"], e11["traitement_par_lots"]):
            images = par_cle[(traitement, e11["arrivee"])]["images"]
            tailles = Counter(Counter(image[0] for image in images).values())
            assert tailles == {3: 713, 2: 70, 1: 143} and sum(tailles.values()) == 926
            complets, incomplets = par_instant(images, cameras)
            assert (len(incomplets), len(images)) == (283, 2422) and len(complets) == 3 * 713
        # par lots, chaque lot est un instant : les lots incomplets sont les instants incomplets
        execution = par_cle[(e11["traitement_par_lots"], e11["arrivee"])]
        assert Counter(execution["lots"]) == {3: 713, 2: 70, 1: 143}
        for nom, groupe in zip(("complets", "incomplets"), par_instant(execution["images"], cameras)):
            files[nom].append(flux.resumer([image[2] for image in groupe])["mediane"])
            totaux[nom].append(flux.resumer([image[4] for image in groupe])["p95"])
    assert ("713 instants sur 926 en ont trois, 70 en ont deux et 143 une seule, soit 283 images sur 2 422 dans un "
            "instant incomplet") in texte
    assert (f"ces images ont attendu {plage(files['incomplets'])} dans la file à la médiane, contre "
            f"{plage(files['complets'])} pour les autres, et le 95e centile de leur total, {plage(totaux['incomplets'])}, "
            f"dépasse celui des instants complets, {plage(totaux['complets'])}") in texte
    assert min(totaux["incomplets"]) > max(totaux["complets"]) and min(files["incomplets"]) > etape11["traitements"][
        e11["traitement_par_lots"]]["regroupement_ms"]
    assert 283 / 2422 > 0.05 and "Elles comptent pour plus de 5 images sur 100" in texte
    assert "Rien de tout cela n'est une mesure de cette étape." in texte
