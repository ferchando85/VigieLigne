"""L'étape 18 du journal (une copie du moteur par caméra, avec l'étape 1 à 320 px) : son protocole, tel qu'il est
écrit avant toute mesure. Il ne redéfinit rien des étapes 5, 10, 11, 12 et 17, seule change la taille de l'image que
reçoit l'étape 1 de chaque copie, les répétitions et leur ordre sont fixés, la grille des étapes 15 à 17 se lit pour ce
traitement, le seuil et les verdicts de la chaîne sont ceux que l'étape 12 a publiés, et ce qu'il dit connu d'avance se
retrouve dans les mesures publiées des étapes 12 et 17."""
import gzip
import json
import math
import random
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import copies_du_moteur, flux, pixels
from inspection.chemins import RACINE, RESULTATS
from scripts import remplir_readme as pages
from tests.test_un_seul_appel import a_plat

PROTOCOLE = RACINE / "configs" / "copies_a_320.toml"
LECTURES = {"tenu", "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"}
REFERENCE, LU = "coreml_int8_processus", "coreml_int8_processus_320"
MOTEUR, MOTEUR_LU, CHAINE, PUBLIEE = "coreml_int8", "coreml_int8_320", "320_640", "640_640"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    """Le protocole de l'étape 11, que celui-ci lit à travers celui de l'étape 17 sans rien en redéfinir."""
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_11"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape17(protocole):
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_17"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape12(protocole):
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_12"]["protocole"]).read_text())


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

def test_le_protocole_ne_redefinit_rien_des_etapes_5_10_11_12_et_17(protocole, etape11, etape12, etape17, publie):
    assert set(protocole) == {"mesure", "etape_11", "etape_17", "etape_12", "traitements", "repetitions", "ordre",
                              "lecture", "instants_complets"}
    # le flux et l'arrivée : ceux que l'étape 17 lit dans le protocole de l'étape 11
    e11 = protocole["etape_11"]
    assert e11 == {"protocole": flux.PROTOCOLE.name, "arrivee": etape11["lecture"]["arrivee"]}
    assert (e11["protocole"], e11["arrivee"]) == (etape17["etape_11"]["protocole"], etape17["etape_11"]["arrivee"])
    # l'étape 17 : sa copie par caméra dans trois processus est la référence; le reste est rappelé à côté
    e17, mesure17, t17 = protocole["etape_17"], etape17["mesure"], etape17["traitements"]
    assert e17["protocole"] == copies_du_moteur.PROTOCOLE.name == "copies_du_moteur.toml"
    assert (e17["dossier"], e17["synthese"]) == (mesure17["dossier"], mesure17["synthese"])
    assert (e17["une_copie"], [e17["fils"], e17["traitement"]]) == (t17["reference"], t17["lus"])
    assert (t17[e17["fils"]]["copies"], t17[e17["traitement"]]["copies"]) == ("fils", "processus")
    assert (publie / e17["dossier"] / e17["synthese"]).exists()
    # l'étape 12 : sa chaîne dont l'étape 1 passe à 320 px, celle que sa grille lisait, et ce qu'elle en a publié
    e12, mesure12 = protocole["etape_12"], etape12["mesure"]
    assert e12["protocole"] == pixels.PROTOCOLE.name == "moins_de_pixels.toml"
    assert all(e12[cle] == mesure12[cle] for cle in ("dossier", "modeles", "detail", "synthese"))
    assert e12["chaine"] == etape12["lecture"]["chaine"] == CHAINE and CHAINE in etape12["chaines"]["flux"]
    assert e12["reference"] == etape12["chaines"]["reference"] == PUBLIEE
    for fichier in (e12["modeles"], e12["synthese"], *(e12["detail"].format(numero=n) for n in range(1, 6))):
        assert (publie / e12["dossier"] / fichier).exists()
    assert etape12["repetitions"]["nombre"] == 5
    # tout s'écrit dans un dossier à part : aucun fichier des autres étapes n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == "copies_a_320" and mesure["etape_du_journal"] == 18
    assert mesure["dossier"] not in (mesure17["dossier"], mesure12["dossier"], etape11["mesure"]["dossier"],
                                     etape11["etape_10"]["dossier"], "lot_exporte", "un_seul_appel")
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)} | {mesure["synthese"]}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz", "synthese.json"}
    assert mesure["commande"] == "python scripts/banc_copies_a_320.py"
    texte = a_plat(PROTOCOLE.read_text())
    assert "ce fichier les lit dans configs/copies_du_moteur.toml et n'en redéfinit aucun" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte
    assert "tableau du journal ne change pas dans cette étape" in texte
    assert "Le résumé du README n'est pas modifié dans cette étape." in texte


def test_seule_change_la_taille_de_l_image_que_recoit_l_etape_1_de_chaque_copie(protocole, etape11, etape12, etape17,
                                                                               publie):
    t = protocole["traitements"]
    assert set(t) == {"reference", "lus", LU} and (t["reference"], t["lus"]) == (REFERENCE, [LU])
    assert t["lus"] == protocole["lecture"]["traitements"] and protocole["lecture"]["reference"] == REFERENCE
    # la référence n'est pas réécrite ici; le traitement lu tient ses copies comme elle, et nomme sa chaîne
    reference = etape17["traitements"][REFERENCE]
    assert reference == {"moteur": MOTEUR, "copies": "processus", "lot_max": 1, "regroupement_ms": 0.0}
    assert t[LU] == {**reference, "moteur": MOTEUR_LU, "chaine": CHAINE}
    assert pixels.tailles(CHAINE) == (320, 640) and pixels.tailles(PUBLIEE) == (640, 640)
    texte = a_plat(PROTOCOLE.read_text())
    # les deux fichiers de la chaîne sont publiés : l'étape 1 exportée à l'étape 12, l'étape 2 de l'étape 10
    e12, e10 = protocole["etape_12"], etape11["etape_10"]
    fiche = json.loads((publie / e12["dossier"] / e12["modeles"]).read_text())["modeles"]
    fiche_10 = json.loads((publie / e10["dossier"] / e10["modeles"]).read_text())["modeles"][MOTEUR]
    formes = etape12["pixels"]["forme_de_l_etape1"]
    assert (fiche["320"]["etape1"]["forme"], fiche["640"]["etape1"]["forme"]) == (formes["320"], formes["640"]) == (
        [256, 320], [480, 640])
    assert "320 px au lieu de 640 px (256 x 320 px au lieu de 480 x 640 px, hauteur puis largeur)" in texte
    assert fiche["320"]["etape1"]["dossier"].endswith(e12["dossier"]) and "origine" not in fiche["320"]["etape1"]
    assert fiche["640"]["etape2"]["sha256"] == fiche_10["etape2"]["sha256"]
    assert fiche["320"]["etape1"]["sha256"] != fiche_10["etape1"]["sha256"] == fiche["640"]["etape1"]["sha256"]
    assert "Rien n'est exporté ni réentraîné ici." in texte
    assert "le défaut arrive donc à l'étape 2 avec les pixels qu'il a aujourd'hui" in texte
    assert "ni la priorité des processus, ni le nombre de fils de calcul de la bibliothèque" in texte
    # ce qui n'est pas rejoué, et pourquoi : les fils, plus lents à l'étape 17 que les processus à chaque répétition
    s17, e17 = synthese_publiee(publie, protocole["etape_17"]), protocole["etape_17"]
    fils, processus = (s17["combinaisons"][f"{e17[cle]}/simultanee"]["total"]["p95"] for cle in ("fils", "traitement"))
    assert min(fils) > max(processus)
    assert (f"leurs 5 95e centiles du total, {pages._flux_plage(fils)}, sont tous au-dessus des 5 des trois "
            "processus") in texte
    # la chaîne dont les deux étapes passent à 320 px n'est confirmée ni à l'étape 13 ni à l'étape 14
    for dossier, chaine in (("moins_de_pixels_plis", "320_320"), ("moins_de_pixels_reentraine", "320_320r")):
        lecture = json.loads((RESULTATS / dossier / "rapport.json").read_text())["lecture"]
        assert lecture == {"chaine": chaine, "reference": PUBLIEE, "etape": "non_confirmee"}
    assert "les étapes 13 et 14 ne l'ont pas confirmée dans les plis, et elle n'est pas proposée" in texte
    # la limite de la chaîne lue : jugée sur le test du découpage principal, pas dans les plis
    assert json.loads((RESULTATS / "moins_de_pixels_plis" / "rapport.json").read_text())["lecture"]["chaine"] != CHAINE
    assert ("La chaîne dont l'étape 1 passe à 320 px n'a été jugée que sur les 25 passages de test du découpage "
            "principal, à l'étape 12 : elle n'a pas été jugée dans les plis officiels") in texte
    assert "elle demanderait d'abord de juger la chaîne dont l'étape 1 passe à 320 px dans les plis officiels" in texte
    # une seule arrivée : celle de caméras qui regardent la même pièce
    assert protocole["etape_11"]["arrivee"] == protocole["lecture"]["arrivee"] == "simultanee"
    # ce qui a été vu avant la mesure est dit, sans durée
    assert ("que le fichier de l'étape 1 à 320 px exporté à l'étape 12 est toujours là, avec l'empreinte publiée; que "
            "trois processus chargent chacun l'étape 1 à 320 px et l'étape 2 inchangée et calculent en même temps; et "
            "que chacun rend pour son image les détections de la même chaîne traitant l'image seule") in texte
    assert "Aucune durée n'a été relevée à cette occasion." in texte


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole, etape11):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    noms, arrivee = [REFERENCE, LU], protocole["etape_11"]["arrivee"]
    assert nombre == 5 == etape11["repetitions"]["nombre"] == len(ordre["repetitions"])
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    # chaque répétition rejoue les deux traitements, une fois chacun
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # l'ordre de la première répétition est celui du tirage annoncé; chaque suivante commence par l'autre traitement
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 18 and "random.Random(18).sample(traitements, 2)" in ordre["tirage"]
    assert ordre["repetitions"] == [[f"{premiere[(rang + cran) % 2]}/{arrivee}" for rang in range(2)]
                                    for cran in range(nombre)]
    # aucun traitement n'est toujours rejoué à la même place
    for place in range(2):
        assert {repetition[place] for repetition in ordre["repetitions"]} == {f"{nom}/{arrivee}" for nom in noms}
    assert "chaque répétition suivante commence par l'autre traitement" in a_plat(PROTOCOLE.read_text())


def test_la_grille_est_celle_des_etapes_15_a_17_lue_pour_l_etape_1_a_320_px(protocole, etape17):
    lecture, lecture17 = protocole["lecture"], etape17["lecture"]
    assert (lecture["traitements"], lecture["reference"]) == ([LU], REFERENCE)
    assert (lecture["duree"], lecture["centile"]) == (lecture17["duree"], lecture17["centile"]) == ("total", 95)
    assert lecture["conditions"] == lecture17["conditions"] == [*flux.CONDITIONS, "plus_court"]
    assert set(lecture) == set(lecture17) == {"traitements", "reference", "arrivee", "duree", "centile", "conditions",
                                             "etape", *lecture["conditions"], *LECTURES}
    # les mots de l'étape 17, sauf pour les verdicts : chaque chaîne se compare à ce qu'elle rend hors ligne
    for cle in ("aucune_image_perdue", "avant_l_image_suivante", "budget_par_image", "plus_court", "tenu",
                "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"):
        assert lecture[cle] == lecture17[cle]
    assert lecture["memes_verdicts"] == ("une pièce rendue par passage, et pour chacun des 25 passages le verdict que la "
                                         "même chaîne rend hors ligne (étape 10 pour la référence, étape 12 pour l'étape "
                                         "1 à 320 px)")
    # un seul traitement lu : la lecture de l'étape est la sienne
    assert lecture["etape"] == "celle du traitement lu"
    assert protocole["instants_complets"] == etape17["instants_complets"]
    texte = a_plat(PROTOCOLE.read_text())
    assert math.comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "La lecture de l'étape est celle de ce traitement." in texte
    assert "l'arithmétique n'annonce pas la lecture « tenu ». Elle ne l'écarte pas non plus." in texte


def test_le_seuil_et_les_verdicts_de_la_chaine_sont_ceux_que_l_etape_12_a_publies(protocole, etape11, publie):
    e12, e10, texte = protocole["etape_12"], etape11["etape_10"], a_plat(PROTOCOLE.read_text())
    seuils, verdicts = [], []
    for numero in range(1, 6):
        with gzip.open(publie / e12["dossier"] / e12["detail"].format(numero=numero), "rt", encoding="utf-8") as f:
            chaine = json.load(f)["chaines"][CHAINE]
        seuils.append(chaine["seuil"])
        verdicts.append({p["cle"]: p["verdict"] for p in chaine["passages"]})
    # l'étape 12 a refait ce choix à chacune de ses 5 répétitions : le même seuil, les mêmes 25 verdicts
    assert len(set(seuils)) == 1 and all(v == verdicts[0] for v in verdicts) and len(verdicts[0]) == 25
    assert "que les 5 donnent le même seuil et les mêmes 25 verdicts" in texte
    # et ces verdicts sont ceux que la référence rend hors ligne à l'étape 10, passage par passage
    with gzip.open(publie / e10["dossier"] / e10["detail"], "rt", encoding="utf-8") as f:
        lue = next(r for r in json.load(f)["repetitions"] if r["numero"] == e10["repetition_lue"])
    assert verdicts[0] == {p["cle"]: p["verdict"] for p in lue["variantes"][MOTEUR]["passages"]}
    assert "et que ces verdicts sont ceux de la référence, passage par passage" in texte
    assert synthese_publiee(publie, e12)["lecture"]["memes_verdicts"] is True
    assert "c'est ce que l'étape 12 lisait « mêmes verdicts »" in texte
    assert "aucune évaluation hors ligne n'est refaite" in texte
    assert "Si ce n'est pas le cas, elle s'arrête sans rien mesurer." in texte


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, publie):
    e12, e17, texte, plage = protocole["etape_12"], protocole["etape_17"], a_plat(PROTOCOLE.read_text()), pages._flux_plage
    s17, s12 = synthese_publiee(publie, e17), synthese_publiee(publie, e12)
    budget = s17["budget_ms_par_image"]
    seule, processus = (s17["combinaisons"][f"{e17[cle]}/simultanee"] for cle in ("une_copie", "traitement"))
    publiee, legere = s12["flux"][e12["reference"]], s12["flux"][e12["chaine"]]
    # la question : ce que l'étape 17 a mesuré avec une copie par caméra, ce que l'étape 12 a mesuré avec une seule
    assert (f"le 95e centile du total passe de {plage(seule['total']['p95'])} à {plage(processus['total']['p95'])}, avec "
            f"les mêmes verdicts, pour un budget de {pages.nombre(budget, 1)} ms.") in texte
    assert processus["conditions"]["memes_verdicts"] == seule["conditions"]["memes_verdicts"] == 5
    assert (f"{plage(processus['calcul']['mediane'])} à la médiane quand les trois copies travaillent ensemble, contre "
            f"{plage(seule['calcul']['mediane'])} avec une seule copie.") in texte
    assert (f"calcule une image du flux en {plage(legere['calcul']['mediane'])} à la médiane, contre "
            f"{plage(publiee['calcul']['mediane'])}.") in texte
    assert s12["lecture"]["chaine"] == CHAINE and legere["conditions"]["memes_verdicts"] == 5
    # une image à la fois, ce que l'étape 1 prend à 640 px et à 320 px
    etape1 = [s12["chaines"][chaine]["parties"]["etape1"]["mediane"] for chaine in (e12["reference"], e12["chaine"])]
    assert (f"l'étape 1 prend {plage(etape1[0])} à la médiane à 640 px et {plage(etape1[1])} à 320 px (étape 12)") in texte
    # dans le flux, avec une seule copie : ce que l'étape 1 à 320 px retire au calcul, lu à la précision des pages
    def a_la_precision(valeurs):
        return [round(valeur, 1) for valeur in valeurs]
    lourd, leger = a_la_precision(publiee["calcul"]["mediane"]), a_la_precision(legere["calcul"]["mediane"])
    gain = (round(min(lourd) - max(leger), 1), round(max(lourd) - min(leger), 1))
    assert (f"l'étape 1 à 320 px retire {pages.nombre(gain[0], 1)} à {pages.nombre(gain[1], 1)} ms au calcul d'une "
            "image, à la médiane") in texte
    assert (f"le 95e centile du total passe de {plage(publiee['total']['p95'])} à {plage(legere['total']['p95'])} (étape "
            "12)") in texte
    # avec une copie par caméra : ce qui sépare le 95e centile du budget
    p95 = a_la_precision(processus["total"]["p95"])
    depassement = (round(min(p95) - budget, 1), round(max(p95) - budget, 1))
    assert (f"le 95e centile du total dépasse le budget de {pages.nombre(depassement[0], 1)} à "
            f"{pages.nombre(depassement[1], 1)} ms (étape 17)") in texte
    # l'arithmétique : le gain d'une seule copie, reporté tel quel, ne suffit pas
    assert gain[1] < depassement[0]
    assert ("Si le gain d'une seule copie se reportait tel quel, le 95e centile resterait au-dessus du budget : "
            "l'arithmétique n'annonce pas la lecture « tenu ».") in texte
    assert "Avec trois copies, le calcul d'une image s'allonge, et aucune étape n'a mesuré pourquoi" in texte
    assert min(processus["calcul"]["mediane"]) > max(seule["calcul"]["mediane"])
    fiche = json.loads((publie / e12["dossier"] / e12["modeles"]).read_text())["modeles"]
    grande, petite = (math.prod(fiche[taille]["etape1"]["forme"]) for taille in ("640", "320"))
    assert 3.5 < grande / petite < 4 and "quand l'étape 1 reçoit près de quatre fois moins de pixels" in texte
    assert "Rien de tout cela n'est une mesure de cette étape." in texte
