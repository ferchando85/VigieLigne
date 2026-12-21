"""L'étape 18 du journal (une copie du moteur par caméra, avec l'étape 1 à 320 px).

D'abord son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 5, 10, 11, 12 et 17,
seule change la taille de l'image que reçoit l'étape 1 de chaque copie, les répétitions et leur ordre sont fixés, la
grille des étapes 15 à 17 se lit pour ce traitement, le seuil et les verdicts de la chaîne sont ceux que l'étape 12 a
publiés, et ce qu'il dit connu d'avance se retrouve dans les mesures publiées des étapes 12 et 17.

Puis la commande, sans Core ML ni jeu de données : ce que l'étape relit des étapes 10 et 12; les répétitions avec des
rejeux d'imitation (l'ordre, la reprise, l'échec, l'essai), la synthèse et chaque lecture de la grille; un rejeu avec
de vrais processus sur un jeu d'imitation, où chaque copie reçoit les deux tailles de sa chaîne; et ce que les pages
en écriront, avant la mesure comme après, sans adoucir aucune lecture."""
import functools
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import copies_a_320 as etape
from inspection import copies_du_moteur, flux, pixels
from inspection.chemins import RACINE, RESULTATS
from scripts import banc_copies_a_320 as commande
from scripts import banc_flux
from scripts import remplir_readme as pages
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures
from tests.imitation import PASSAGES, fabriquer
from tests.test_latence_flux import ChaineDImitation, releve, sans_verifier
from tests.test_un_seul_appel import a_plat

PROTOCOLE = RACINE / "configs" / "copies_a_320.toml"
LECTURES = {"tenu", "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"}
REFERENCE, LU = "coreml_int8_processus", "coreml_int8_processus_320"
MOTEUR, MOTEUR_LU, CHAINE, PUBLIEE = "coreml_int8", "coreml_int8_320", "320_640", "640_640"
TITRE = "### Étape 18 : une copie du moteur par caméra, avec l'étape 1 à 320 px\n"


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


# ------------------------------------------------------------------ la commande, avec des rejeux d'imitation
INSTANTS = 12                       # instants par passage dans le rejeu d'imitation : dix à trois images, un à deux, un à une
IMAGES = 10 * 3 + 2 + 1             # images par passage
CALCUL = {REFERENCE: 26.0, LU: 23.0}        # le calcul d'une image quand les trois copies travaillent, à 640 px puis à 320 px
BOUCLE = 0.3                        # ce que la boucle ajoute au calcul, en ms
FILE = 0.26                         # ce qu'une image attend dans le tampon de sa caméra
PREMIER_PASSAGE_DEFECTUEUX = "connector/NOK/closed_shutter/2/exp_20250812_154632"


@functools.cache
def verdicts_hors_ligne():
    """{moteur: {passage: verdict hors ligne}}, tels que l'étape les relit dans les mesures publiées des étapes 10 et 12."""
    protocole, etape11, etape5, _ = etape.charger_protocoles()
    return etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5)["verdicts"]


def faux_rejeu(calcul=None, echecs=(), ecartees=None, verdicts=None, retards=None, recus=None):
    """Un remplaçant de copies_a_320.executer_dans_un_processus : ce qu'un rejeu relèverait si le calcul d'une image
    prenait `calcul[traitement]` ms (plus 0,01 ms par répétition). Les deux traitements tiennent une copie par
    caméra : aucune image n'attend celles des autres caméras. echecs, ecartees, verdicts, retards : par (traitement,
    rang de la répétition). `recus` : la liste où noter les fichiers de modèles et le seuil donnés à chaque rejeu."""
    calcul, appels = {**CALCUL, **(calcul or {})}, {}

    def executer(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
        rang = appels[traitement] = appels.get(traitement, 0) + 1
        if recus is not None:
            recus.append((traitement, modeles, seuil))
        if (traitement, rang) in echecs:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        reglage = protocole["traitements"][traitement]
        attendus = verdicts_hors_ligne()[reglage["moteur"]]
        cles, une, par_image, tic = sorted(attendus)[:limite], calcul[traitement] + 0.01 * rang, [], 0
        for _ in cles:
            for instant in range(INSTANTS):
                tic += 1
                taille = min(3, INSTANTS - instant)            # les deux derniers instants : deux images, puis une
                par_image += [[tic, camera, FILE, une, FILE + une + BOUCLE] for camera in range(taille)]
            tic += 15
        change = (verdicts or {}).get((traitement, rang), {})
        pieces = [{"numero": numero, "sources": [cle], "verdict": change.get(cle, attendus[cle]), "score": 0.5,
                   "scores": {}, "camera_decisive": None, "alerte_apres_ms": 310.0 if attendus[cle] == "NOK" else None,
                   "delai_verdict_ms": 512.0 + rang} for numero, cle in enumerate(cles, 1)]
        perdues = (ecartees or {}).get((traitement, rang), 0)
        return {"traitement": traitement, "arrivee": arrivee, "moteur": reglage["moteur"],
                "materiel": "Imitation (processeur et moteur neuronal)", "seuil": seuil, "debut": "2026-12-21 21:00:00",
                "flux_s": 86.4, "passages": cles,
                "images": {"livrees": len(par_image) + perdues, "ecartees_tampon_plein": perdues,
                           "livrees_en_retard": (retards or {}).get((traitement, rang), 0),
                           "recues": len(par_image), "traitees": len(par_image), "immobiles": 0, "hors_ordre": 0,
                           "convoyeur_vide": 9},
                "par_image": par_image, "pieces": pieces, "copies": {"nombre": 3, "dans": reglage["copies"]}}
    return executer


def attendu(traitement, rang, calcul=None):
    """Ce que le rejeu d'imitation donne à la répétition `rang` : le 95e centile du total de toutes les images, qui
    est aussi celui des seules images des instants complets."""
    return round(FILE + {**CALCUL, **(calcul or {})}[traitement] + 0.01 * rang + BOUCLE, 2)


def preparer(protocole, etape11, etape5, racine):
    """Ce que l'étape relit des étapes 10, 12 et 17, copié dans `racine` : rend le dossier où la mesure s'écrira."""
    decoupage, e10, e12, e17 = etape5["mesure"]["decoupage"], etape11["etape_10"], protocole["etape_12"], protocole["etape_17"]
    for dossier, fichiers in (
            (e10["dossier"], (e10["modeles"], e10["seuils_et_verdicts"], e10["detail"], "synthese.json")),
            (e12["dossier"], (e12["modeles"], e12["synthese"], *(e12["detail"].format(numero=n) for n in range(1, 6)))),
            (e17["dossier"], (e17["synthese"],))):
        (racine / decoupage / dossier).mkdir(parents=True, exist_ok=True)
        for fichier in fichiers:
            shutil.copy(RESULTATS / decoupage / dossier / fichier, racine / decoupage / dossier / fichier)
    return etape.dossier_des_mesures(protocole, etape5, racine)


def mesurer(protocole, etape11, etape5, racine, executer=None, **options):
    return etape.mesurer(protocole, etape5, etape11, racine, travail=racine / "travail", executer=executer or faux_rejeu(),
                         relever=releve(), verifier=sans_verifier, verifier_la_chaine=sans_verifier, **options)


@pytest.fixture()
def mesure_faite(protocole, etape11, etape5, etape10, tmp_path):
    """Les 5 répétitions d'imitation, et leur synthèse."""
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path)
    synthese, verifies = etape.relire(protocole, etape5, etape10, etape11, tmp_path)
    return tmp_path, dossier, synthese, verifies


def test_les_fonctions_de_l_etape_11_lisent_son_protocole_et_deux_traitements_a_une_copie_par_camera(
        protocole, etape11, etape12, etape17, etape5, etape10):
    from inspection import lot_exporte
    assert etape.charger_protocoles() == (protocole, etape11, etape5, etape10) and etape.PROTOCOLE == PROTOCOLE
    assert etape.protocoles_lus(protocole) == (etape17, etape12)
    assert etape.traitements(protocole) == [REFERENCE, LU] and etape.traitement_lu(protocole) == LU
    fusion = etape.protocole_du_flux(protocole, etape11)
    # de l'étape 11, tels quels, à travers l'étape 17 : le flux, la chaîne, les étapes 5 et 10, l'état de la machine
    for cle in ("flux", "etape_5", "etape_10", "etat_de_la_machine"):
        assert fusion[cle] is etape11[cle]
    assert fusion["lecture"] == {"traitement": LU, "arrivee": "simultanee", "precision_ms": 0.1}
    assert etape11["lecture"]["precision_ms"] == 0.1
    # de l'étape 17 : son traitement à une copie par caméra dans trois processus, la référence, sans rien y changer
    assert fusion["traitements"][REFERENCE] == etape17["traitements"][REFERENCE]
    assert fusion == {**copies_du_moteur.protocole_du_flux(etape17, etape11), **{
        cle: fusion[cle] for cle in ("mesure", "traitements", "repetitions", "ordre", "lecture")}}
    # de cette étape : le dossier des mesures, le traitement dont l'étape 1 passe à 320 px, les répétitions et leur ordre
    assert fusion["mesure"] is protocole["mesure"] and fusion["ordre"] is protocole["ordre"]
    assert fusion["repetitions"] is protocole["repetitions"] and fusion["traitements"][LU] is protocole["traitements"][LU]
    assert fusion["traitements"]["noms"] == [REFERENCE, LU] and set(fusion["traitements"]) == {"noms", REFERENCE, LU}
    assert flux.combinaisons(fusion) == [etape.combinaison(protocole, nom) for nom in etape.traitements(protocole)] == [
        f"{nom}/simultanee" for nom in (REFERENCE, LU)]
    assert fusion["arrivees"]["decalage_en_periodes"] == {"simultanee": [0.0, 0.0, 0.0]}
    # chaque traitement nomme ses fichiers de modèles; seul celui qui est lu donne ses tailles au rejeu
    assert [fusion["traitements"][nom]["moteur"] for nom in (REFERENCE, LU)] == [MOTEUR, MOTEUR_LU]
    assert etape.tailles_du_rejeu(protocole, LU) == (320, 640) and etape.tailles_du_rejeu(protocole, REFERENCE) is None
    assert (etape5["moteur"]["taille_etape1"], etape5["moteur"]["taille_etape2"]) == (640, 640)

    def change(section, **valeurs):
        return {**protocole, section: {**protocole[section], **valeurs}}

    def traitement(**valeurs):
        return change("traitements", **{LU: {**protocole["traitements"][LU], **valeurs}})
    with pytest.raises(etape.Arret, match="ne sont pas ceux que l'étape 17 lit dans le protocole de l'étape 11"):
        etape.protocole_du_flux(change("etape_11", arrivee="decalee"), etape11)
    for autre in ("coreml_int8_fils", MOTEUR, "coreml_fp16"):
        with pytest.raises(etape.Arret, match="n'est pas le traitement à une copie par caméra dans trois processus"):
            etape.protocole_du_flux(change("traitements", reference=autre), etape11)
    with pytest.raises(etape.Arret, match="cette étape lit un seul traitement face à la référence"):
        etape.protocole_du_flux(change("traitements", lus=[LU, "coreml_int8_fils"]), etape11)
    for reglage in ({"copies": "fils"}, {"lot_max": 3}, {"regroupement_ms": 10.0}):
        with pytest.raises(etape.Arret, match="ne tient pas ses copies comme la référence"):
            etape.protocole_du_flux(traitement(**reglage), etape11)
    with pytest.raises(etape.Arret, match="ne nomme pas ses propres fichiers de modèles"):
        etape.protocole_du_flux(traitement(moteur=MOTEUR), etape11)
    for chaine in ("320_320", "640_640", None):
        with pytest.raises(etape.Arret, match="n'est pas celle que la grille de l'étape 12 lisait dans le flux"):
            etape.protocole_du_flux(traitement(chaine=chaine), etape11)
    with pytest.raises(etape.Arret, match="ne garde pas l'étape 2 de la chaîne publiée"):
        etape.protocole_du_flux(change("etape_12", reference="480_480"), etape11)
    # tout s'écrit dans un dossier à part, et le travail hors du dépôt publié
    assert etape.dossier_des_mesures(protocole, etape5) == RESULTATS / etape5["mesure"]["decoupage"] / "copies_a_320"
    assert etape.dossier_de_travail().name == "copies_a_320" != copies_du_moteur.dossier_de_travail().name
    # la grille et la lecture d'un traitement face à la référence sont celles des étapes 15 à 17
    assert etape.LECTURES is lot_exporte.LECTURES and set(etape.LECTURES) == LECTURES
    assert etape.lire_plusieurs_traitements is lot_exporte.lire_plusieurs_traitements


def reecrire(fichier, changer):
    """Réécrit un fichier publié copié pour le test, après `changer(contenu)`."""
    ouvrir = gzip.open if fichier.suffix == ".gz" else open
    with ouvrir(fichier, "rt", encoding="utf-8") as f:
        contenu = json.load(f)
    changer(contenu)
    with ouvrir(fichier, "wt", encoding="utf-8") as f:
        json.dump(contenu, f)


def test_le_seuil_les_verdicts_et_les_fichiers_de_la_chaine_se_relisent_dans_l_etape_12(protocole, etape11, etape5, publie,
                                                                                        tmp_path):
    preparer(protocole, etape11, etape5, tmp_path)
    e12, e10 = protocole["etape_12"], etape11["etape_10"]
    dossier = tmp_path / etape5["mesure"]["decoupage"] / e12["dossier"]
    fiche = json.loads((publie / e12["dossier"] / e12["modeles"]).read_text())
    lue = etape.lire_l_etape_12(protocole, etape5, tmp_path)
    assert set(lue) == {"fiche", "modeles", "seuil", "verdicts"}
    # la fiche ne garde que les deux fichiers de la chaîne : l'étape 1 à 320 px, l'étape 2 à 640 px
    assert lue["modeles"] == {"etape1": fiche["modeles"]["320"]["etape1"], "etape2": fiche["modeles"]["640"]["etape2"]}
    assert lue["fiche"] == {**fiche, "modeles": {"320": {"etape1": lue["modeles"]["etape1"]},
                                                 "640": {"etape2": lue["modeles"]["etape2"]}}}
    assert [lue["modeles"][e]["fichier"] for e in etape.ETAPES] == ["etape1_int8_320.mlpackage", "etape2_type_int8.mlpackage"]
    # le seuil est celui du détail, sans arrondi : arrondi, il pourrait faire basculer un passage au bord
    with gzip.open(dossier / e12["detail"].format(numero=1), "rt", encoding="utf-8") as f:
        assert lue["seuil"] == json.load(f)["chaines"][CHAINE]["seuil"] != round(lue["seuil"], 4)
    assert len(lue["verdicts"]) == 25 and set(lue["verdicts"].values()) == {"OK", "NOK"}
    # avec la référence : chaque moteur a sa fiche, son seuil et ses verdicts; l'étape 2 est le même fichier
    tout = etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, tmp_path)
    de_reference = json.loads((publie / e10["dossier"] / e10["modeles"]).read_text())["modeles"][MOTEUR]
    assert set(tout) == {"fiche", "seuils", "verdicts"} and tout["fiche"]["modeles"] == {
        MOTEUR: de_reference, MOTEUR_LU: {e: {cle: lue["modeles"][e][cle] for cle in ("fichier", "sha256")}
                                          for e in etape.ETAPES}}
    assert tout["fiche"]["modeles"][MOTEUR_LU]["etape2"] == {cle: de_reference["etape2"][cle] for cle in ("fichier", "sha256")}
    assert tout["seuils"][MOTEUR_LU] == lue["seuil"] != tout["seuils"][MOTEUR] and set(tout["seuils"]) == {MOTEUR, MOTEUR_LU}
    assert tout["verdicts"] == {MOTEUR: lue["verdicts"], MOTEUR_LU: lue["verdicts"]}

    def arret(message, fichier, changer=None, lire=etape.lire_l_etape_12):
        preparer(protocole, etape11, etape5, tmp_path)                    # chaque cas repart des fichiers publiés
        if changer:
            reecrire(dossier / fichier, changer)
        else:
            (dossier / fichier).unlink()
        with pytest.raises(etape.Arret, match=message):
            lire(*((protocole, etape5, tmp_path) if lire is etape.lire_l_etape_12 else (protocole, etape11, etape5, tmp_path)))

    def autre_verdict(detail):
        passage = detail["chaines"][CHAINE]["passages"][0]
        passage["verdict"] = "OK" if passage["verdict"] == "NOK" else "NOK"
    # un fichier de l'étape 12 qui manque : rien n'est exporté ni réévalué ici
    arret("modeles.json manque dans les mesures publiées de l'étape 12", e12["modeles"])
    arret("detail_3.json.gz manque dans les mesures publiées de l'étape 12", e12["detail"].format(numero=3))
    arret("ne porte pas les deux fichiers de la chaîne « 320_640 »", e12["modeles"], lambda f: f["modeles"].pop("320"))
    arret("n'a pas publié le seuil et les verdicts de la chaîne « 320_640 » à sa répétition 4",
          e12["detail"].format(numero=4), lambda d: d["chaines"].pop(CHAINE))
    # des répétitions de l'étape 12 qui ne s'accordent pas : cette étape ne saurait lesquelles garder
    arret("les 5 répétitions de l'étape 12 ne donnent pas le même seuil et les mêmes verdicts",
          e12["detail"].format(numero=2), autre_verdict)
    arret("les 5 répétitions de l'étape 12 ne donnent pas le même seuil et les mêmes verdicts",
          e12["detail"].format(numero=5), lambda d: d["chaines"][CHAINE].update(seuil=0.5))
    # une étape 2 qui n'est pas le fichier de la référence : la mesure ne changerait plus seulement l'étape 1
    arret("l'étape 2 de la chaîne « 320_640 » n'est pas le fichier de la référence", e12["modeles"],
          lambda f: f["modeles"]["640"]["etape2"].update(sha256="0" * 64), etape.lire_les_modeles_et_les_verdicts)
    # des verdicts hors ligne qui ne sont pas ceux de la référence : « mêmes verdicts » ne se lirait plus de la même façon
    preparer(protocole, etape11, etape5, tmp_path)
    for numero in range(1, 6):
        reecrire(dossier / e12["detail"].format(numero=numero), autre_verdict)
    assert etape.lire_l_etape_12(protocole, etape5, tmp_path)["verdicts"] != lue["verdicts"]
    with pytest.raises(etape.Arret, match="ne sont pas ceux de la référence .étape 10., passage par passage"):
        etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, tmp_path)
    with pytest.raises(etape.Arret, match="ne sont pas ceux de la référence"):
        mesurer(protocole, etape11, etape5, tmp_path)
    assert not etape.dossier_des_mesures(protocole, etape5, tmp_path).exists()         # arrêt sans rien mesurer


def test_les_repetitions_suivent_l_ordre_ecrit_avec_les_fichiers_et_le_seuil_de_chaque_chaine(protocole, etape11, etape5,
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
        # chaque traitement charge les deux fichiers de sa chaîne : seule l'étape 1 change de l'un à l'autre
        assert {e["traitement"]: e["moteur"] for e in rapport["executions"]} == {REFERENCE: MOTEUR, LU: MOTEUR_LU}
        assert rapport["modeles"] == {moteur: {e: modele["sha256"] for e, modele in etapes.items()}
                                      for moteur, etapes in lus["fiche"]["modeles"].items()}
        assert set(rapport["modeles"]) == {MOTEUR, MOTEUR_LU}
        assert rapport["modeles"][MOTEUR]["etape2"] == rapport["modeles"][MOTEUR_LU]["etape2"]
        assert rapport["modeles"][MOTEUR]["etape1"] != rapport["modeles"][MOTEUR_LU]["etape1"]
        # et garde le seuil de sa chaîne : celui de l'étape 10 pour la référence, celui de l'étape 12 pour l'autre
        assert {e["traitement"]: e["seuil"] for e in rapport["executions"]} == {
            REFERENCE: lus["seuils"][MOTEUR], LU: lus["seuils"][MOTEUR_LU]}
        assert rapport["meta"]["commande"] == "python scripts/banc_copies_a_320.py mesurer"
        assert rapport["meta"]["protocole"] == PROTOCOLE.name and "materiel_de_la_reference" not in rapport
        assert rapport["budget_ms_par_image"] == 22.2 and rapport["periode_ms"] == 66.7
    # ce que chaque rejeu a reçu : les fichiers vérifiés avant la répétition, ceux de l'étape 10 pour la référence, l'étape
    # 1 à 320 px et l'étape 2 à 640 px de l'étape 12 pour l'autre traitement
    assert len(recus) == 10 and {(nom, tuple(sorted(modeles.items())), seuil) for nom, modeles, seuil in recus} == {
        (REFERENCE, (("etape1", f"etape1_{MOTEUR}"), ("etape2", f"etape2_{MOTEUR}")), lus["seuils"][MOTEUR]),
        (LU, (("etape1", "etape1_320"), ("etape2", "etape2_640")), lus["seuils"][MOTEUR_LU])}
    par_traitement = {e["traitement"]: e for e in faits[0]["executions"]}
    for nom, execution in par_traitement.items():
        assert execution["images"]["traitees"] == 25 * IMAGES == execution["total_ms"]["mesures"]
        assert execution["total_ms"]["p95"] == attendu(nom, 1) and "lots" not in execution
        assert execution["conditions"] == {"aucune_image_perdue": True, "memes_verdicts": True,
                                           "avant_l_image_suivante": True, "budget_par_image": False}
        # le rapport dit combien de copies ont servi le flux, et comment elles étaient tenues
        assert execution["copies"] == {"nombre": 3, "dans": "processus"}
        # avec une copie par caméra, aucune image n'attend les autres : les trois rangs de service sortent ensemble
        assert len(set(execution["total_par_rang_de_service"][rang]["mediane"] for rang in ("1", "2", "3"))) == 1
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        [f"repetition_{n}.json" for n in range(1, 6)] + [f"detail_{n}.json.gz" for n in range(1, 6)])
    # relancée, la commande ne refait aucune répétition complète, quoi que le rejeu donnerait cette fois
    avant = {f.name: f.read_bytes() for f in dossier.iterdir()}
    assert mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(calcul={LU: 5.0})) == []
    assert {f.name: f.read_bytes() for f in dossier.iterdir()} == avant
    # aucun fichier des étapes 10, 12 et 17 n'est réécrit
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
    assert [r["numero"] for r in mesurer(protocole, etape11, etape5, tmp_path)] == [3, 4, 5]
    # rien n'est effacé : le rapport de la répétition abandonnée reste à côté
    assert json.loads((dossier / "repetition_3_abandonnee_1.json").read_text()) == interrompue
    synthese, _ = etape.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["repetitions_mesurees"] == 5 and synthese["lecture"]["etape"] == etape.PLUS_COURT


def test_la_synthese_met_les_deux_traitements_cote_a_cote_et_lit_l_etape_1_a_320_px(protocole, etape11, etape5, etape10,
                                                                                  mesure_faite, publie):
    racine, dossier, synthese, verifies = mesure_faite
    assert synthese["lecture"] == {
        "reference": REFERENCE, "arrivee": "simultanee", "precision_ms": 0.1,
        "selon_la_grille_de_l_etape_11": {REFERENCE: flux.SUIVI, LU: flux.SUIVI},
        "traitements": {LU: {"plus_court": True, "lecture": etape.PLUS_COURT}},
        "etape": etape.PLUS_COURT, "retenus": [LU]}
    assert list(synthese["combinaisons"]) == [f"{nom}/simultanee" for nom in (REFERENCE, LU)]
    for nom, c in zip((REFERENCE, LU), synthese["combinaisons"].values()):
        assert c["total"]["p95"] == [attendu(nom, rang) for rang in range(1, 6)]
        assert (c["mesurees"], c["echecs"]) == (5, 0) and "lots" not in c
        complets, incomplets = c["instants"]["complets"], c["instants"]["incomplets"]
        assert (complets["instants"], complets["images"]) == ([250] * 5, [750] * 5)
        assert (incomplets["instants"], incomplets["images"]) == ([50] * 5, [75] * 5)
        assert complets["total"]["p95"] == [attendu(nom, rang) for rang in range(1, 6)]
    # pour chaque traitement : le nombre de copies, la façon de les tenir, et les deux tailles de sa chaîne
    assert [c["copies"] for c in synthese["combinaisons"].values()] == [{"nombre": 3, "dans": "processus"}] * 2
    assert [c["tailles"] for c in synthese["combinaisons"].values()] == [{"etape1": 640, "etape2": 640},
                                                                        {"etape1": 320, "etape2": 640}]
    assert [c["moteur"] for c in synthese["combinaisons"].values()] == [MOTEUR, MOTEUR_LU]
    # à côté, hors de la grille : la règle « plus court » sur les seuls instants complets
    assert synthese["instants_complets"]["plus_court"] == {LU: True}
    assert "hors de la grille" in synthese["instants_complets"]["note"]
    assert (synthese["repetitions_prevues"], synthese["repetitions_mesurees"], synthese["memes_modeles"]) == (5, 5, True)
    assert synthese["meta"]["commande"] == "python scripts/banc_copies_a_320.py relire"
    assert "materiel_de_la_reference" not in synthese and "etape_0" not in synthese and "modeles" not in synthese
    # à côté, sans les réécrire : ce que les étapes 17 et 12 ont publié
    e17, e12 = protocole["etape_17"], protocole["etape_12"]
    s17, s12 = synthese_publiee(publie, e17), synthese_publiee(publie, e12)
    rappel = synthese["etape_17"]
    assert {cle: rappel[cle] for cle in ("fichier", "arrivee", "une_copie", "fils", "processus")} == {
        "fichier": "copies_du_moteur/synthese.json", "arrivee": "simultanee", "une_copie": "coreml_int8",
        "fils": "coreml_int8_fils", "processus": REFERENCE}
    assert list(rappel["traitements"]) == ["coreml_int8", "coreml_int8_fils", REFERENCE]
    for nom, chiffres in rappel["traitements"].items():
        c = s17["combinaisons"][f"{nom}/simultanee"]
        assert chiffres == {"repetitions": 5,
                            "total": {cle: {"min": min(c["total"][cle]), "max": max(c["total"][cle])}
                                      for cle in ("mediane", "p95")},
                            "calcul": {"mediane": {"min": min(c["calcul"]["mediane"]), "max": max(c["calcul"]["mediane"])}},
                            "images_sous_le_budget": {"min": min(c["images_sous_le_budget"]),
                                                      "max": max(c["images_sous_le_budget"])}}
    rappel = synthese["etape_12"]
    assert {cle: rappel[cle] for cle in ("fichier", "reference", "chaine")} == {
        "fichier": "moins_de_pixels/synthese.json", "reference": PUBLIEE, "chaine": CHAINE}
    for nom, chiffres in rappel["chaines"].items():
        c = s12["flux"][nom]
        assert chiffres == {"repetitions": 5,
                            "total": {cle: {"min": min(c["total"][cle]), "max": max(c["total"][cle])}
                                      for cle in ("mediane", "p95")},
                            "calcul": {"mediane": {"min": min(c["calcul"]["mediane"]), "max": max(c["calcul"]["mediane"])}}}
    assert list(rappel["chaines"]) == [PUBLIEE, CHAINE] and all("n'est pas réécrite" in synthese[cle]["note"]
                                                                for cle in ("etape_12", "etape_17"))
    # relue, la synthèse redonne le même fichier; chaque chiffre des rapports se recalcule à partir du détail publié
    avant = (dossier / "synthese.json").read_bytes()
    assert etape.relire(protocole, etape5, etape10, etape11, racine) == (synthese, verifies) and verifies > 5 * 2 * 30
    assert (dossier / "synthese.json").read_bytes() == avant
    rapport = json.loads((dossier / "repetition_2.json").read_text())
    rapport["executions"][0]["total_ms"]["p95"] -= 0.5
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    with pytest.raises(etape.Arret, match="le détail publié ne redonne pas le rapport : répétition 2"):
        etape.relire(protocole, etape5, etape10, etape11, racine)


@pytest.mark.parametrize("imitation, lecture", [
    ({}, etape.PLUS_COURT),
    # le budget tient à chaque répétition avec l'étape 1 à 320 px
    ({"calcul": {LU: 21.0}}, etape.TENU),
    # le 95e centile reste juste au-dessus du budget à chaque répétition : pas « tenu »
    ({"calcul": {LU: 21.7}}, etape.PLUS_COURT),
    # l'étape 1 à 320 px ne raccourcit rien, ou allonge : pas plus court
    ({"calcul": {LU: 26.0}}, etape.PAS_PLUS_COURT),
    ({"calcul": {LU: 29.0}}, etape.PAS_PLUS_COURT),
    # un verdict changé à une répétition, des images perdues, ou la période dépassée : le flux n'est pas suivi
    ({"calcul": {LU: 21.0}, "verdicts": {(LU, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, etape.NON_SUIVI),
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
    # un seul traitement lu : la lecture de l'étape est la sienne
    assert lue["traitements"][LU]["lecture"] == lue["etape"] == lecture and lue["retenus"] == [LU]


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, monkeypatch):
    assert commande.SOUS_COMMANDES == ("mesurer", "relire", "executer")
    assert set(commande.LECTURES) == set(etape.LECTURES) == LECTURES
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court; les arguments du rejeu sont ceux que « mesurer » passe à « executer »
    assert source.count('ap.add_argument("--') == 2 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    assert source.count("argparse.SUPPRESS") == 2 and "n'exporte rien" in commande.__doc__
    assert commande.__doc__.count("temps réel") == 1 and "n'est pas présentée comme temps réel" in commande.__doc__
    assert "temps réel" not in etape.__doc__ and "Rien n'est exporté" in " ".join(etape.__doc__.split())
    assert etape.COMMANDE == Path(commande.__file__)
    assert protocole["mesure"]["commande"] == "python scripts/banc_copies_a_320.py"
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
        p, e5, e11, tmp_path, limite, tmp_path / "travail", executer=faux_rejeu(), relever=releve(), verifier=sans_verifier,
        verifier_la_chaine=sans_verifier))
    monkeypatch.setattr(etape, "relire", lambda p, e5, e10, e11: relire(p, e5, e10, e11, tmp_path))
    commande.main(["mesurer", "--limite", "2"])
    assert capsys.readouterr().out.strip().endswith("Essai : rien n'a été écrit dans les mesures publiées.")
    commande.main(["mesurer"])
    sortie = capsys.readouterr().out
    assert "chiffres des rapports se recalculent à partir du détail publié" in sortie
    assert sortie.strip().endswith(
        "Selon la grille fixée avant la mesure, coreml_int8_processus_320 face à coreml_int8_processus : plus court, "
        "budget dépassé\nLecture de l'étape : plus court, budget dépassé")
    assert len(list(etape.dossier_des_mesures(protocole, etape5, tmp_path).glob("repetition_*.json"))) == 5
    # « relire » se lance partout, et dit la même lecture
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert ("  coreml_int8_processus_320/simultanee   médiane 23.6, 95e centile 23.6, calcul 23.0 à 23.1, images écartées "
            "0") in sortie
    assert sortie.strip().endswith("Lecture de l'étape : plus court, budget dépassé")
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
    # c'est la commande de cette étape qui se relance : elle seule connaît le traitement ajouté et ses deux tailles
    assert arguments[:3] == [sys.executable, str(etape.COMMANDE), "executer"]
    assert etape.COMMANDE not in (flux.COMMANDE, copies_du_moteur.COMMANDE)
    # le seuil passe sans arrondi, tel que l'étape 12 l'a publié
    assert arguments[3:] == ["--traitement", LU, "--arrivee", "simultanee", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--seuil", "0.44348333333333334", "--sortie",
                             str(tmp_path / "t" / "execution.json"), "--limite", "2"]
    assert float(arguments[arguments.index("--seuil") + 1]) == seuil
    # « executer » rejoue le flux avec une copie par caméra : l'étape 1 à 320 px pour le traitement lu, et pour la
    # référence les tailles de l'étape 5, comme à l'étape 17
    recus = []
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(banc_flux, "rejouer_le_flux", lambda *arguments: recus.append(arguments) or {"traitement": arguments[2]})
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    sortie = tmp_path / "execution.json"
    for traitement in (LU, REFERENCE):
        commande.main(["executer", "--traitement", traitement, "--arrivee", "simultanee", "--etape1", "a.mlpackage",
                       "--etape2", "b.mlpackage", "--seuil", "0.44348333333333334", "--sortie", str(sortie), "--limite", "2"])
        assert json.loads(sortie.read_text()) == {"traitement": traitement}
    assert recus == [(fusion, etape5, LU, "simultanee", "a.mlpackage", "b.mlpackage", seuil, tmp_path, 2, (320, 640)),
                     (fusion, etape5, REFERENCE, "simultanee", "a.mlpackage", "b.mlpackage", seuil, tmp_path, 2, None)]
    assert fusion["traitements"][LU] == {"moteur": MOTEUR_LU, "chaine": CHAINE, "copies": "processus", "lot_max": 1,
                                         "regroupement_ms": 0.0}
    assert os.environ["YOLO_AUTOINSTALL"] == "false"            # la bibliothèque n'installe ni ne remplace rien ici


# ------------------------------------------------------------------ un rejeu avec de vrais processus, sur un jeu d'imitation
IMITATION = "tests.test_copies_a_320:ChaineQuiDitSesTailles"


class ChaineQuiDitSesTailles(ChaineDImitation):
    """L'imitation des deux modèles, qui redit dans les noms qu'elle rend les deux tailles reçues à sa construction :
    le test les lit ainsi depuis le processus de chaque copie."""

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.noms_defaut = [f"etape1_a_{self.construite_avec[3]}_px", f"etape2_a_{self.construite_avec[4]}_px"]


@pytest.mark.parametrize("traitement", [LU, REFERENCE])
def test_le_rejeu_donne_a_chaque_copie_les_deux_tailles_de_sa_chaine(protocole, etape11, etape5, tmp_path, monkeypatch,
                                                                    traitement):
    from inspection import chemins
    decoupage = fabriquer(tmp_path / "jeu")
    monkeypatch.setattr(chemins, "DONNEES_BRUTES", tmp_path / "jeu")
    monkeypatch.setattr(chemins, "fichier_decoupage", lambda nom: decoupage)
    monkeypatch.setattr(chemins, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    monkeypatch.setattr(copies_du_moteur, "CHAINE", IMITATION)     # un processus neuf charge l'imitation par son nom
    construites, les_copies = [], copies_du_moteur.Copies

    def construire(genre, nombre, arguments):
        construites.append((genre, nombre, arguments, les_copies(genre, nombre, arguments)))
        return construites[-1][3]
    monkeypatch.setattr(copies_du_moteur, "Copies", construire)
    fusion = etape.protocole_du_flux(protocole, etape11)
    brut = banc_flux.rejouer_le_flux(fusion, etape5, traitement, "simultanee", "etape1", "etape2", 0.5, tmp_path / "travail",
                                     None, etape.tailles_du_rejeu(protocole, traitement))
    # que trois processus suivent le flux sans perdre d'image est vérifié avec la boucle de l'étape 17
    # (tests/test_copies_du_moteur.py) : ici, ce que chaque copie reçoit, et que les trois caméras sont servies
    compte = brut["images"]
    assert compte["traitees"] == len(brut["par_image"]) == compte["recues"] - compte["immobiles"] and compte["traitees"] > 30
    assert "lots" not in brut and sorted(brut["passages"]) == sorted(PASSAGES["test"])
    attendus = {cle: "NOK" if "/NOK/" in cle else "OK" for cle in PASSAGES["test"]}
    execution, _ = flux.execution_du_rapport(brut, attendus, flux.budget_ms(etape5), flux.periode_ms(fusion))
    # les deux traitements tiennent une copie par caméra, dans trois processus
    assert brut["copies"] == execution["copies"] == {"nombre": 3, "dans": "processus"}
    assert {ligne[1] for ligne in brut["par_image"]} == {0, 1, 2}
    # seule change la taille que reçoit l'étape 1 : 320 px pour le traitement lu, celle de l'étape 5 pour la référence
    tailles = (320, 640) if traitement == LU else (etape5["moteur"]["taille_etape1"], etape5["moteur"]["taille_etape2"])
    (genre, nombre, arguments, copies), = construites
    assert (genre, nombre, arguments) == ("processus", 3, ("etape1", "etape2", "cpu", *tailles))
    # et chaque processus a construit sa chaîne avec ces deux tailles : il les redit dans les noms qu'il rend
    assert copies.noms_defaut == [f"etape1_a_{tailles[0]}_px", f"etape2_a_{tailles[1]}_px"] and len(copies) == 3
    assert min(ligne[3] for ligne in brut["par_image"]) >= 0.9 * ChaineDImitation.DUREE_S * 1000


# ------------------------------------------------------------------ ce que les pages en écriront

A_MESURER = ("*À mesurer : la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, avec "
             "une copie du moteur par caméra et l'étape 1 à 320 px.*")
FICHE_A_MESURER = ("*À mesurer : la latence de la livraison au résultat quand chaque caméra a sa copie des deux modèles et "
                   "que l'étape 1 reçoit 320 px.*")
NOMS = {REFERENCE: "Une copie par caméra, chaîne à 640 px", LU: "Une copie par caméra, étape 1 à 320 px"}
GRILLE = "Lecture, selon la grille fixée avant la mesure : "
SUIVI = ("aucune image n'est perdue, les verdicts sont ceux que la référence rend hors ligne et ce 95e centile reste sous "
         "la période d'une caméra (66,7 ms) à chacune des 5 répétitions; il dépasse le budget de 22,2 ms par image à ")


def mesures_des_pages(racine):
    """Les mesures publiées (sans les détections brutes, les détails ni celles de cette étape), copiées dans `racine` :
    les pages s'y remplissent comme dans le dépôt, avec en plus ce que le test y dépose."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "copies_a_320"))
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
    texte, fiche = pages.bloc_journal(mesures, "copies_a_320"), pages.bloc_avancees(mesures, "etape18")
    assert texte == f"{A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert fiche == f"{FICHE_A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert "copies_a_320" in SECTIONS_JOURNAL and pages._av_copies_a_320(mesures) is None
    assert pages.COMMANDES_AVANCEES[18] == f"{protocole['mesure']['commande']} mesurer"
    provenance = pages.bloc_provenance(mesures)
    assert "copies_a_320/modeles.json" not in provenance            # rien n'est exporté : aucune fiche de modèles
    for numero in range(1, 6):
        fichiers = (f"`resultats/supervised_all/copies_a_320/repetition_{numero}.json, "
                    f"resultats/supervised_all/copies_a_320/detail_{numero}.json.gz"
                    + (", resultats/supervised_all/copies_a_320/synthese.json`" if numero == 5 else "`"))
        assert f"| {fichiers} | {commande_ecrite} | à mesurer |" in provenance
    # des répétitions sans leur synthèse ne suffisent pas : les pages ne changent pas
    preparer(protocole, etape11, etape5, tmp_path / "resultats")
    mesurer(protocole, etape11, etape5, tmp_path / "resultats")
    mesures = mesures_des_pages(tmp_path)
    assert pages.bloc_journal(mesures, "copies_a_320") == texte and pages.bloc_avancees(mesures, "etape18") == fiche


def test_une_mesure_s_ecrit_avec_les_deux_traitements_cote_a_cote(protocole, etape11, etape5, etape10, publie, tmp_path):
    tableau_du_journal = pages.bloc_journal(mesures_des_pages(tmp_path))
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path)
    texte, plage = pages.bloc_journal(mesures, "copies_a_320"), pages._flux_plage
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']}, 5 répétitions, toutes avec les mêmes fichiers de "
                            "modèles. Chacune rejoue les 25 passages de test comme le flux de trois caméras qui livrent "
                            "au même instant, une fois avec chaque traitement. De la livraison de l'image au résultat, "
                            "budget de 22,2 ms par image, une image par caméra toutes les 66,7 ms;")
    # la référence rejouée dans les mêmes répétitions d'abord, puis l'étape 1 à 320 px, avec sa lecture
    assert (f"| {NOMS[REFERENCE]} | 0,3 ms | 26,0 à 26,1 ms | 26,6 ms | 26,6 ms | aucune | 5 sur 5 | suivi | référence |\n"
            f"| **{NOMS[LU]}** | 0,3 ms | 23,0 à 23,1 ms | 23,6 ms | **23,6 ms** | aucune | 5 sur 5 | suivi | plus court, "
            "budget dépassé |") in texte
    assert ("Les deux traitements tiennent une copie du moteur par caméra dans trois processus, comme à l'étape 17 : chaque "
            "caméra a son tampon, son fil et sa copie des deux modèles, et l'image est remise à la copie par une mémoire "
            "partagée. Seule change la taille de l'image que reçoit l'étape 1 de chaque copie : 640 px pour la référence, "
            "320 px pour l'autre traitement, avec le fichier que l'étape 12 a exporté.") in texte
    assert "Rien n'est exporté ni réentraîné." in texte and "Lots de chaque répétition" not in texte
    # la colonne des verdicts et la lecture disent « ceux de la référence » : chaque chaîne se compare à ce qu'elle rend
    # hors ligne, et la commande s'arrête si ce ne sont pas les mêmes verdicts pour les 25 passages
    assert ("Chaque traitement garde le seuil de sa chaîne, et ses verdicts se comparent à ceux que la même chaîne rend "
            "hors ligne, à l'étape 10 pour la référence et à l'étape 12 pour l'étape 1 à 320 px : pour les 25 passages, ce "
            "sont les mêmes verdicts.") in texte
    hors_ligne = verdicts_hors_ligne()
    assert hors_ligne[MOTEUR] == hors_ligne[MOTEUR_LU] and len(hors_ligne[MOTEUR]) == synthese["passages"] == 25
    assert (f"{NOMS[REFERENCE]} : première servie, 26,6 ms; deuxième, 26,6 ms; troisième, 26,6 ms. {NOMS[LU]} : première "
            "servie, 23,6 ms; deuxième, 23,6 ms; troisième, 23,6 ms.") in texte
    assert ("Images dont le total reste dans le budget, sur 825 traitées : une copie par caméra, chaîne à 640 px, 0; une "
            "copie par caméra, étape 1 à 320 px, 0.") in texte
    # les rappels des étapes 17 et 12 viennent de leurs synthèses publiées, pas de cette mesure
    e17, e12 = protocole["etape_17"], protocole["etape_12"]
    s17, s12 = synthese_publiee(publie, e17), synthese_publiee(publie, e12)
    seule, fils, processus = (s17["combinaisons"][f"{e17[cle]}/simultanee"] for cle in ("une_copie", "fils", "traitement"))
    assert ("À l'étape 17, avec la chaîne à 640 px, au 95e centile du total puis pour le calcul d'une image à la médiane : "
            f"une seule copie du moteur, {plage(seule['total']['p95'])} et {plage(seule['calcul']['mediane'])}; trois "
            f"copies dans trois fils, {plage(fils['total']['p95'])} et {plage(fils['calcul']['mediane'])}; trois copies "
            f"dans trois processus, {plage(processus['total']['p95'])} et {plage(processus['calcul']['mediane'])}.") in texte
    publiee, legere = s12["flux"][e12["reference"]], s12["flux"][e12["chaine"]]
    assert ("À l'étape 12, avec une seule copie du moteur, l'étape 1 à 320 px donnait "
            f"{plage(legere['total']['p95'])} au 95e centile du total, contre {plage(publiee['total']['p95'])} à 640 px, "
            f"pour un calcul de {plage(legere['calcul']['mediane'])} à la médiane, contre "
            f"{plage(publiee['calcul']['mediane'])}.") in texte
    assert "À l'étape 11, " not in texte and "À l'étape 15, " not in texte
    # à côté, hors de la grille, puis la lecture : celle de l'étape, et celle du traitement
    assert ("Aux instants complets, ceux dont les 3 caméras ont une image traitée (250 instants sur 300), le total est de "
            f"26,6 ms à la médiane et de 26,6 ms au 95e centile pour la référence. {NOMS[LU]} : 23,6 ms et 23,6 ms; sur ces "
            "seules images, ses 5 95e centiles sont tous sous les 5 de la référence.") in texte
    assert texte.index("À l'étape 17, ") < texte.index("À l'étape 12, ") < texte.index("À côté, hors de la grille")
    assert texte.index("À côté, hors de la grille") < texte.index(GRILLE)
    assert texte.endswith(
        f"{GRILLE}**plus court avec l'étape 1 à 320 px, budget dépassé**. {NOMS[LU]} : **plus court, budget dépassé**, les "
        "5 95e centiles du total (23,6 ms) sont tous sous les 5 de la référence (26,6 ms), mesurés dans les mêmes "
        f"répétitions; {SUIVI}chacune des 5 répétitions.")
    # la fiche du README : la référence, le traitement avec sa lecture, puis la lecture de l'étape
    fiche = pages.bloc_avancees(mesures, "etape18")
    assert fiche.endswith(
        "**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 "
        f"ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. {NOMS[REFERENCE]} : 26,6 ms, "
        f"puis 26,6 ms. {NOMS[LU]} : 23,6 ms, puis 23,6 ms (**plus court, budget dépassé**). Aucune image perdue. Aux "
        "instants où les 3 caméras ont livré une image, hors de la grille, 95e centile : 26,6 ms pour la référence, puis "
        f"23,6 ms. {GRILLE}**plus court avec l'étape 1 à 320 px, budget dépassé**.")
    assert "temps réel" not in texte + fiche
    # le tableau du journal ne change pas dans cette étape
    assert pages.bloc_journal(mesures) == tableau_du_journal


@pytest.mark.parametrize("imitation, lecture, phrase, etat", [
    ({"calcul": {LU: 21.0}}, etape.TENU,
     "**tenu**, le 95e centile du total (21,6 ms) reste dans le budget de 22,2 ms à chacune des 5 répétitions, aucune image "
     "n'est perdue et les verdicts sont ceux que la référence rend hors ligne; la référence, dans les mêmes répétitions : "
     "26,6 ms.", pages.BON),
    # juste au-dessus du budget : la page ne dit pas « tenu »
    ({"calcul": {LU: 21.7}}, etape.PLUS_COURT,
     "**plus court, budget dépassé**, les 5 95e centiles du total (22,3 ms) sont tous sous les 5 de la référence (26,6 ms), "
     f"mesurés dans les mêmes répétitions; {SUIVI}chacune des 5 répétitions.", pages.ATTENTION),
    ({"calcul": {LU: 26.0}}, etape.PAS_PLUS_COURT,
     "**pas plus court**, les 5 95e centiles du total (26,6 ms) ne sont pas tous sous les 5 de la référence (26,6 ms), "
     f"mesurés dans les mêmes répétitions et lus à 0,1 ms; {SUIVI}chacune des 5 répétitions.", pages.CRITIQUE),
    # un verdict changé : le traitement n'est pas suivi, et la page dit sa durée sans la donner pour un gain
    ({"calcul": {LU: 21.0}, "verdicts": {(LU, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, etape.NON_SUIVI,
     "**non suivi**, les verdicts ne sont pas ceux que la référence rend hors ligne à 1 sur 5 répétitions; son 95e centile "
     "du total est de 21,6 ms, contre 26,6 ms.", pages.CRITIQUE),
    ({"ecartees": {(LU, 2): 3}}, etape.NON_SUIVI,
     "**non suivi**, des images sont perdues à 1 sur 5 répétitions; son 95e centile du total est de 23,6 ms, contre 26,6 "
     "ms.", pages.CRITIQUE),
    ({"calcul": {LU: 70.0}}, etape.NON_SUIVI,
     "**non suivi**, le 95e centile du total (70,6 ms) dépasse la période d'une caméra (66,7 ms) à 5 sur 5 répétitions; "
     "son 95e centile du total est de 70,6 ms, contre 26,6 ms.", pages.CRITIQUE),
    ({"echecs": {(LU, 3)}}, etape.INCOMPLETE,
     "**incomplète**, 4 sur 5 répétitions sont mesurées pour ce traitement et 5 sur 5 pour la référence : la grille ne se "
     "lit pas.", None),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocole, etape11, etape5, etape10, tmp_path, imitation, lecture, phrase,
                                                  etat):
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, **imitation)
    assert synthese["lecture"]["etape"] == lecture
    texte, fiche = pages.bloc_journal(mesures, "copies_a_320"), pages.bloc_avancees(mesures, "etape18")
    libelle = pages.ETAPE_18["libelles"][lecture]
    assert texte.endswith(f"{GRILLE}**{libelle}**. {NOMS[LU]} : {phrase}"), texte[-900:]
    faits = pages._av_copies_a_320(mesures)
    assert set(pages.ETAPE_18["libelles"]) == set(pages.ETAPE_17["libelles"]) == set(etape.LECTURES)
    assert pages.ETAPE_18["noms"] == NOMS and pages.PLUSIEURS[18] is pages.ETAPE_18
    # « tenu » ne s'écrit que pour la lecture « tenu »
    assert ("budget tenu" in libelle) == (lecture == etape.TENU) and ("**tenu**" in texte) == (lecture == etape.TENU)
    if lecture == etape.INCOMPLETE:
        # une lecture incomplète ne donne ni fiche ni figure : l'étape reste « à mesurer » dans le README
        assert faits is None and fiche.startswith(FICHE_A_MESURER)
        assert ("Exécutions qui ont échoué, publiées avec leur échec : une copie par caméra, étape 1 à 320 px (1 "
                "échec).") in texte
        return
    assert (faits["etat"], faits["lecture"]) == (etat, libelle) and fiche.endswith(f"{GRILLE}**{libelle}**.")
    perdues = sum((imitation.get("ecartees") or {}).values())
    assert (f" {perdues} images perdues." if perdues else " Aucune image perdue.") in fiche
    if "verdicts" in imitation:
        # le passage dont le verdict change est compté, et la fiche le dit à côté de la durée
        assert ("Passages où le verdict du flux est celui que la référence rend hors ligne, selon la répétition : une copie "
                "par caméra, étape 1 à 320 px, 24 à 25 sur 25.") in texte
        assert "ms (**non suivi**, verdicts changés)." in fiche
        assert [t["memes_verdicts"] for t in faits["traitements"]] == [4]


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(protocole, etape11, etape5, etape10, tmp_path):
    from scripts import tracer_journal
    _, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, calcul={LU: 21.0})
    faits = json.loads(json.dumps(pages._av_copies_a_320(mesures)))
    assert {cle: faits[cle] for cle in ("etat", "lecture", "nom", "repetitions", "budget", "cameras")} == {
        "etat": pages.BON, "lecture": "budget tenu avec une copie par caméra et l'étape 1 à 320 px", "nom": "Core ML INT8",
        "repetitions": 5, "budget": 22.2, "cameras": 3}
    assert faits["reference"]["titre"] == NOMS[REFERENCE] and [t["titre"] for t in faits["traitements"]] == [NOMS[LU]]
    assert [(t["lecture"], t["etat"], t["plus_court"]) for t in faits["traitements"]] == [("tenu", pages.BON, True)]
    for nom, chiffres in ((REFERENCE, faits["reference"]), (LU, faits["traitements"][0])):
        valeurs = [attendu(nom, rang, {LU: 21.0}) for rang in range(1, 6)]
        assert chiffres["p95"] == chiffres["complets_p95"] == valeurs
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape18"](faits, theme).enregistrer(tmp_path, "etape18", theme)
        assert fichier.stat().st_size > 10_000
    assert pages.TITRES_AVANCEES[18] == "Une copie par caméra, l'étape 1 à 320 px" and 18 in pages.GRILLE_AVANT_LA_MESURE
    assert pages.FAITS_AVANCEES[18] is pages._av_copies_a_320 and pages.TEXTES_AVANCEES[18] is pages.TEXTES_AVANCEES[17]
    assert set(tracer_journal.FIGURES) == {"bilan", *(f"etape{numero}" for numero in pages.FAITS_AVANCEES)}


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape11, etape17, etape5, publie):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    lisezmoi = (RACINE / "README.md").read_text()
    dossier = etape.dossier_des_mesures(protocole, etape5)
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    fiche = lisezmoi.split(TITRE)[1].split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    assert f"(../configs/{PROTOCOLE.name})" in journal and "<!-- debut:avancees etape18 -->" in fiche
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal copies_a_320 -->" in suite) == (not mesuree) == (18 not in ETAPES_JOURNAL)
    assert journal.count("<!-- debut:journal copies_a_320 -->") == 1
    if not mesuree:
        assert "L'étape 18 est déclarée" in suite and A_MESURER in suite and f"`{mesure['commande']} mesurer`" in suite
        assert FICHE_A_MESURER in fiche and "(docs/amelioration_continue.md#la-suite)" in fiche
        # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
        # ce que la déclaration écrit à la main des étapes déjà mesurées se retrouve dans leurs fichiers publiés
        e17, e12 = protocole["etape_17"], protocole["etape_12"]
        s17, s12 = synthese_publiee(publie, e17), synthese_publiee(publie, e12)
        seule, processus = (s17["combinaisons"][f"{e17[cle]}/simultanee"] for cle in ("une_copie", "traitement"))
        publiee, legere = s12["flux"][e12["reference"]], s12["flux"][e12["chaine"]]
        # étape 17 : avec une copie par caméra, les résultats sortent plus tôt, et le calcul d'une image s'allonge
        assert max(processus["total"]["p95"]) < min(seule["total"]["p95"])
        assert max(processus["total"]["mediane"]) < min(seule["total"]["mediane"])
        assert min(processus["calcul"]["mediane"]) > max(seule["calcul"]["mediane"])
        assert s17["lecture"]["traitements"][REFERENCE]["plus_court"] is True
        assert ("chaque caméra a sa copie des deux modèles, dans un processus à elle : les résultats sortent plus tôt, "
                "mais le calcul d'une image s'allonge quand les trois copies travaillent ensemble") in suite
        assert ("Avec une copie du moteur par caméra, les résultats sortent plus tôt, mais le calcul d'une image "
                "s'allonge.") in fiche
        # étape 12 : avec une seule copie, l'étape 1 à 320 px rend les mêmes verdicts et calcule plus vite
        assert max(legere["calcul"]["mediane"]) < min(publiee["calcul"]["mediane"])
        assert s12["lecture"]["memes_verdicts"] is True and legere["conditions"]["memes_verdicts"] == legere["mesurees"] == 5
        assert ("avec une seule copie, la chaîne dont l'étape 1 reçoit 320 px au lieu de 640 px rend les mêmes verdicts "
                "et calcule plus vite") in suite
        assert "Avec une seule copie, l'étape 1 à 320 px calcule plus vite, avec les mêmes verdicts." in fiche
        # les réglages cités sont ceux du protocole
        assert [etape.protocole_du_flux(protocole, etape11)["traitements"][nom]["copies"] for nom in (REFERENCE, LU)] == [
            "processus", "processus"]
        assert ("chaque fois avec une copie par caméra dans trois processus : la chaîne publiée à 640 px, qui sert de "
                "référence, puis la chaîne dont l'étape 1 de chaque copie reçoit 320 px") in suite
        assert etape.traitements(protocole) == [REFERENCE, LU] and REFERENCE not in (e17["une_copie"], e17["fils"])
        assert ("Les trois copies dans trois fils et la copie unique ne sont pas rejouées : leurs mesures publiées sont "
                "rappelées à côté.") in suite
        hors_ligne = verdicts_hors_ligne()
        assert hors_ligne[MOTEUR] == hors_ligne[MOTEUR_LU] and len(hors_ligne[MOTEUR_LU]) == 25
        assert ("ceux de l'étape 12 pour l'étape 1 à 320 px, qui sont ceux de la référence pour les 25 passages") in suite
        ordre = protocole["ordre"]["repetitions"]
        assert protocole["repetitions"]["nombre"] == 5 and all(a[0] != b[0] for a, b in zip(ordre, ordre[1:]))
        assert ("Cinq répétitions rejouent les deux traitements, dans un ordre qui alterne d'une répétition à "
                "l'autre.") in suite
        assert protocole["lecture"]["conditions"] == etape17["lecture"]["conditions"]
        assert "La grille est celle des étapes 15 à 17, lue sur le 95e centile du total face à la référence" in suite
        assert "Rien n'est exporté ni réentraîné" in suite and "Rien n'est exporté ni réentraîné" in fiche
        # ce qui est connu d'avance : le gain d'une seule copie est plus petit que ce qui sépare du budget
        gain = max(publiee["calcul"]["mediane"]) - min(legere["calcul"]["mediane"])
        assert gain < min(processus["total"]["p95"]) - s17["budget_ms_par_image"]
        assert ("ce que l'étape 1 à 320 px retire au calcul d'une image est plus petit que ce qui sépare du budget le "
                "95e centile d'une copie par caméra; si ce gain se reportait tel quel, le budget ne serait pas tenu, et "
                "l'arithmétique ne l'annonce pas. Elle ne l'écarte pas non plus") in suite
        assert "Rien ne garantit le budget" in fiche
        assert "La mesure ne dit pas ce qui allonge le calcul" in journal.split("## La suite")[0]
        assert "aucune étape n'a mesuré pourquoi le calcul s'allonge avec trois copies" in suite
        # la limite de la chaîne lue : jugée sur le test du découpage principal, pas dans les plis
        for rapport in ("moins_de_pixels_plis", "moins_de_pixels_reentraine"):
            assert json.loads((RESULTATS / rapport / "rapport.json").read_text())["lecture"]["chaine"] != CHAINE
        assert ("la chaîne dont l'étape 1 passe à 320 px n'a été jugée que sur les 25 passages de test du découpage "
                "principal, et pas dans les plis officiels") in suite
        assert "la chaîne dont l'étape 1 passe à 320 px n'a pas été jugée dans les plis" in fiche
        assert ("il sera proposé à la place de la copie par caméra à 640 px, et l'adopter serait une autre étape, qui "
                "demanderait d'abord de juger cette chaîne dans les plis") in suite
        assert "Le tableau ne change pas dans cette étape" in suite
    assert "temps réel" not in suite and "temps réel" not in fiche
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == protocole["repetitions"]["nombre"]
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()


def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape11, etape5, etape10, publie):
    mesure, dossier = protocole["mesure"], etape.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 18 pas encore mesurée")
    fusion = etape.protocole_du_flux(protocole, etape11)
    publies = flux.rapports_publies(fusion, etape5)
    assert [rapport["numero"] for rapport, _ in publies] == list(range(1, protocole["repetitions"]["nombre"] + 1))
    lus = etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5)
    budget, periode, decimales = flux.budget_ms(etape5), flux.periode_ms(fusion), flux.decimales_de_la_grille(fusion)
    for rapport, detail in publies:
        ecarts, _ = flux.ecarts_avec_le_detail(rapport, detail, lus["verdicts"], budget, periode, decimales)
        assert ecarts == [], rapport["numero"]
        assert rapport["complete"] and "limite_passages" not in rapport and not rapport["meta"]["code"]["modifie"]
        assert rapport["ordre"] == protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        # chaque traitement charge les deux fichiers de sa chaîne : ceux de l'étape 10, et l'étape 1 à 320 px de l'étape 12
        assert rapport["modeles"] == {moteur: {e: modele["sha256"] for e, modele in etapes.items()}
                                      for moteur, etapes in lus["fiche"]["modeles"].items()}
        for execution in rapport["executions"]:
            if "seuil" in execution:
                assert execution["seuil"] == lus["seuils"][execution["moteur"]]
            if execution.get("conditions"):
                assert execution["copies"] == {"nombre": 3, "dans": "processus"}
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *fusion["etat_de_la_machine"]["releves"]}
        assert "/Users/" not in json.dumps(rapport)
    attendue = etape.synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                              json.loads((publie / etape11["etape_10"]["dossier"] / etape10["mesure"]["synthese"]).read_text()),
                              synthese_publiee(publie, protocole["etape_12"]), synthese_publiee(publie, protocole["etape_17"]),
                              [detail for _, detail in publies])
    assert json.loads((dossier / mesure["synthese"]).read_text()) == attendue


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etape11, etape5,
                                                                                           publie):
    """« Réaliser », « Agir », « La suite » et la fiche du README sont écrits à la main, sans durée mesurée : chaque
    constat qu'ils donnent se relit ici dans la synthèse, les rapports et le détail publiés."""
    from datetime import date

    from inspection import lot_exporte
    from inspection.un_seul_appel import COMPLETS, INCOMPLETS
    mesure, dossier = protocole["mesure"], etape.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 18 pas encore mesurée")
    s = json.loads((dossier / mesure["synthese"]).read_text())
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count('<a id="{0}" name="{0}"></a>'.format(ETAPES_JOURNAL[18])) == 1
    section = journal.split(TITRE)[1].split("\n## ")[0].split('\n<a id="')[0]
    planifier = section.split("**Planifier.**")[1].split("**Réaliser.**")[0]
    realiser = section.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = section.split("<!-- debut:journal copies_a_320 -->")[1].split("<!-- fin:journal -->")[0]
    agir = section.split("**Agir.**")[1].split("\nCommits : ")[0]
    commits = section.split("\nCommits : ")[1].split(". Détail")[0]
    suite = journal[journal.index("## La suite"):]
    fiche = (RACINE / "README.md").read_text().split(TITRE)[1]
    fiche = fiche.split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    decision = fiche.split("**La décision.**")[1]
    regles = a_plat(PROTOCOLE.read_text())
    prevues, budget = s["repetitions_prevues"], s["budget_ms_par_image"]
    ref, lu = (s["combinaisons"][f"{nom}/{s['lecture']['arrivee']}"] for nom in (REFERENCE, LU))
    publies = flux.rapports_publies(etape.protocole_du_flux(protocole, etape11), etape5)
    details = [detail for _, detail in publies]
    e17, e12 = protocole["etape_17"], protocole["etape_12"]
    s17, s12 = synthese_publiee(publie, e17), synthese_publiee(publie, e12)

    def pieces(detail, traitement):
        execution = next(e for e in detail["executions"] if e["traitement"] == traitement)
        return {tuple(p["sources"]): (p["verdict"], round(p["score"], 2)) for p in execution["pieces"]}

    def lues(valeurs):                                                          # les durées se lisent à 0,1 ms
        return [round(x, 1) for x in valeurs]

    def chacune(condition, *series):
        return all(condition(*valeurs) for valeurs in zip(*series, strict=True))
    # la lecture, telle quelle : la grille retient le traitement dont l'étape 1 reçoit 320 px
    libelle = "plus court avec l'étape 1 à 320 px, budget dépassé"
    assert s["lecture"]["etape"] == lot_exporte.PLUS_COURT and s["lecture"]["retenus"] == [LU]
    assert s["lecture"]["traitements"][LU] == {"plus_court": True, "lecture": lot_exporte.PLUS_COURT}
    assert agir.strip().startswith("Plus court avec l'étape 1 à 320 px, budget dépassé.")
    assert f"**{libelle}**" in verifier and f"**{libelle}**" in fiche
    assert max(lues(lu["total"]["p95"])) < min(lues(ref["total"]["p95"]))
    assert "ses cinq valeurs sont toutes sous les cinq de la référence, rejouée dans les mêmes répétitions" in agir
    # « trois millisecondes environ à chaque répétition, un dixième environ du 95e centile de la référence »
    assert chacune(lambda a, b: 2.5 < b - a < 3.5, lu["total"]["p95"], ref["total"]["p95"])
    assert chacune(lambda a, b: 0.88 < a / b < 0.92, lu["total"]["p95"], ref["total"]["p95"])
    assert ("L'écart est de trois millisecondes environ à chaque répétition, un dixième environ du 95e centile de la "
            "référence") in agir
    assert "95e centile du total réduit d'un dixième environ" in decision
    # le flux est suivi avec les deux traitements; les verdicts sont les mêmes, pas les scores
    for copie in (ref, lu):
        conditions = copie["conditions"]
        assert copie["lecture"] == flux.SUIVI and copie["mesurees"] == prevues and copie["echecs"] == 0
        assert conditions["aucune_image_perdue"] == conditions["memes_verdicts"] == prevues
        assert conditions["avant_l_image_suivante"] == prevues and conditions["budget_par_image"] == 0
        assert copie["copies"] == {"nombre": 3, "dans": "processus"}
    for detail in details:
        rendus = {nom: pieces(detail, nom) for nom in (REFERENCE, LU)}
        assert set(rendus[REFERENCE]) == set(rendus[LU]) and len(rendus[LU]) == s["passages"] == 25
        assert all(rendus[REFERENCE][piece][0] == rendus[LU][piece][0] for piece in rendus[LU])
        assert 0 < sum(rendus[REFERENCE][piece][1] != rendus[LU][piece][1] for piece in rendus[LU]) < s["passages"]
    hors_ligne = verdicts_hors_ligne()
    assert hors_ligne[MOTEUR] == hors_ligne[MOTEUR_LU]
    assert "Le flux est suivi avec les deux traitements" in agir
    assert ("pour chaque pièce chaque traitement rend le verdict que sa chaîne rend hors ligne; pour les 25 passages, "
            "c'est le même verdict avec les deux") in agir
    seuils = etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5)["seuils"]
    assert seuils[MOTEUR] != seuils[MOTEUR_LU]
    assert "Les scores, eux, diffèrent d'une chaîne à l'autre pour une partie des pièces" in agir
    assert "chaque chaîne garde le seuil choisi pour elle" in agir
    assert "mêmes verdicts" in decision and "mêmes scores" not in decision
    # le budget ne tient à aucune répétition : il manque deux millisecondes et demie environ, cinq et demie avant
    assert "Le budget par image ne tient à aucune répétition" in agir
    assert all(2.2 < p95 - budget < 2.8 for p95 in lu["total"]["p95"])
    assert all(5.2 < p95 - budget < 5.8 for p95 in ref["total"]["p95"])
    assert ("le 95e centile le dépasse encore de deux millisecondes et demie environ, là où celui de la référence le "
            "dépasse de cinq et demie environ") in agir
    assert chacune(lambda a, b: 0.5 < (b - a) / (b - budget) < 0.6, lu["total"]["p95"], ref["total"]["p95"])
    assert "Un peu plus de la moitié de ce qui séparait du budget la copie par caméra à 640 px est donc retiré" in agir
    assert chacune(lambda a, b: a - budget < b - a, lu["total"]["p95"], ref["total"]["p95"])
    assert "ce qui reste est plus petit que ce que cette étape retire" in agir
    assert "Le budget n'est pas tenu" in decision
    # à la médiane : déjà sous le budget, plus de trois millisecondes de moins, plus de quatre images sur cinq dedans
    assert max(lues(ref["total"]["mediane"])) < budget
    assert chacune(lambda a, b: b - a > 3.0, lu["total"]["mediane"], ref["total"]["mediane"])
    assert chacune(lambda dedans, traitees: dedans / traitees > 0.8, lu["images_sous_le_budget"], lu["images"]["traitees"])
    assert chacune(lambda dedans, traitees: 0.57 < dedans / traitees < 0.66,
                   ref["images_sous_le_budget"], ref["images"]["traitees"])
    assert ("À la médiane, le total était déjà sous le budget avec la référence; il baisse de plus de trois "
            "millisecondes à chaque répétition, et plus de quatre images sur cinq sortent dans le budget, là où six sur "
            "dix environ y sortaient") in agir
    # l'ordre de sortie : les trois images d'un instant gagnent, et la troisième passe sous le budget à la médiane
    rangs, legers = ref["total_par_rang_de_service"], lu["total_par_rang_de_service"]
    assert chacune(lambda a, b: 3.5 < b - a < 4.5, legers["1"], rangs["1"])
    assert chacune(lambda a, b: 2.5 < b - a < 3.5, legers["2"], rangs["2"])
    assert chacune(lambda a, b: 2.2 < b - a < 3.0, legers["3"], rangs["3"])
    assert max(lues(legers["3"])) <= budget < min(lues(rangs["3"]))
    assert ("la première servie gagne quatre millisecondes environ, la deuxième trois environ et la troisième deux et "
            "demie environ, et à la médiane la troisième elle-même sort dans le budget à chaque répétition, alors "
            "qu'elle le dépassait avec la chaîne à 640 px") in agir
    # avec trois copies, l'étape 1 à 320 px retire au calcul plus qu'avec une seule copie, mesurée un autre jour
    publiee, legere = s12["flux"][e12["reference"]], s12["flux"][e12["chaine"]]
    assert chacune(lambda a, b: 2.3 < b - a < 2.9, legere["calcul"]["mediane"], publiee["calcul"]["mediane"])
    seule = max(publiee["calcul"]["mediane"]) - min(legere["calcul"]["mediane"])
    assert chacune(lambda a, b: b - a > 3.0 and b - a > seule, lu["calcul"]["mediane"], ref["calcul"]["mediane"])
    assert "le gain peut être plus grand qu'avec une seule copie" in regles
    assert ("avec trois copies, l'étape 1 à 320 px retire au calcul d'une image plus que ce qu'elle lui retirait avec "
            "une seule copie") in agir
    assert ("le calcul perd plus de trois millisecondes à chaque répétition, là où l'étape 12 en mesurait deux et demie "
            "environ avec une seule copie") in agir
    jours = {meta["date"][:10] for meta in s["meta"]["repetitions"].values()}
    assert len(jours) == 1 and jours.isdisjoint(meta["date"][:10] for meta in s12["meta"]["repetitions"].values())
    assert ("Les deux mesures n'ont pas tourné le même jour : le rapprochement reste une indication, et la mesure ne "
            "dit pas d'où vient la différence") in agir
    # trois copies se gênent toujours : un tiers de plus qu'avec une seule copie, à 320 px comme à 640 px
    assert all(1.25 < a / b < 1.4 for a in lu["calcul"]["mediane"] for b in legere["calcul"]["mediane"])
    seule17, processus17 = (s17["combinaisons"][f"{e17[cle]}/simultanee"]["calcul"]["mediane"]
                            for cle in ("une_copie", "traitement"))
    assert chacune(lambda a, b: 1.25 < a / b < 1.4, processus17, seule17)
    assert ("avec l'étape 1 à 320 px, le calcul d'une image reste plus long d'un tiers environ que celui que l'étape "
            "12 mesurait avec une seule copie, la proportion que l'étape 17 trouvait à 640 px") in agir
    # le constat à côté dit la même chose; les instants incomplets gagnent plus que les autres
    assert s["instants_complets"]["plus_court"] == {LU: True}
    assert ("sur les seuls instants complets, ceux d'une ligne dont les trois caméras livrent chacune une image, les "
            "cinq 95e centiles sont aussi tous sous ceux de la référence") in agir
    for duree in ("mediane", "p95"):
        gains = {genre: [b - a for a, b in zip(lu["instants"][genre]["total"][duree],
                                               ref["instants"][genre]["total"][duree], strict=True)]
                 for genre in (COMPLETS, INCOMPLETS)}
        assert chacune(lambda complet, incomplet: incomplet > complet > 0, gains[COMPLETS], gains[INCOMPLETS])
    assert ("Les images des instants incomplets y gagnent plus que les autres, à la médiane comme au 95e centile, à "
            "chaque répétition; la mesure ne dit pas pourquoi") in agir
    # le total le plus long d'une répétition ne raccourcit pas
    assert sum(a > b for a, b in zip(lu["total"]["max"], ref["total"]["max"], strict=True)) == 2
    assert ("Le total le plus long d'une répétition, lui, ne raccourcit pas : dans deux répétitions sur cinq, il est "
            "plus long avec l'étape 1 à 320 px") in agir
    # la référence retrouve la mesure de l'étape 17; face à une seule copie, deux jours plus tôt, plus de moitié
    rappels = s["etape_17"]["traitements"]
    for duree in ("mediane", "p95"):
        rappel = rappels[REFERENCE]["total"][duree]
        assert max(ref["total"][duree]) - rappel["min"] < 1.0 and rappel["max"] - min(ref["total"][duree]) < 1.0
    assert ("retrouve à moins d'une milliseconde la médiane et le 95e centile que l'étape 17 a publiés pour le même "
            "traitement") in agir
    assert max(lu["total"]["p95"]) < rappels[e17["une_copie"]]["total"]["p95"]["min"] / 2
    jours17 = {meta["date"][:10] for meta in s17["meta"]["repetitions"].values()}
    assert len(jours17) == 1 and (date.fromisoformat(min(jours)) - date.fromisoformat(min(jours17))).days == 2
    assert s["materiel"] == s17["materiel"]
    assert ("que l'étape 17 a mesurée deux jours plus tôt sur la même machine, le 95e centile du total est réduit de "
            "plus de moitié, sans qu'un verdict change") in agir
    # ce qui suit la mesure, comme le protocole le fixait : proposée à la place de la copie à 640 px, rien n'est adopté
    assert ("une copie du moteur par caméra avec l'étape 1 à 320 px est proposée pour l'inspection en direct avec Core "
            "ML, à la place de la copie par caméra à 640 px que l'étape 17 propose") in regles
    assert ("une copie du moteur par caméra avec l'étape 1 à 320 px est proposée pour l'inspection en direct avec Core "
            "ML, à la place de la copie par caméra à 640 px que l'étape 17 proposait") in agir
    assert ("L'adopter serait une étape à elle, décidée à part, et elle demanderait d'abord de juger dans les plis "
            "officiels la chaîne dont l'étape 1 passe à 320 px") in agir
    for rapport in ("moins_de_pixels_plis", "moins_de_pixels_reentraine"):
        lecture = json.loads((RESULTATS / rapport / "rapport.json").read_text())["lecture"]
        assert lecture["etape"] == "non_confirmee" and lecture["chaine"] != CHAINE
    assert ("cette chaîne n'a été jugée que sur les 25 passages de test du découpage principal, à l'étape 12, et les "
            "plis n'ont pas confirmé celle dont les deux étapes passent à 320 px") in agir
    assert "le tableau du journal ne changent pas dans cette étape" in agir
    assert "est proposé pour l'inspection en direct avec Core ML, à la place de la copie à 640 px" in decision
    assert "L'adopter serait une autre étape, qui jugerait d'abord cette chaîne dans les plis." in decision
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[18]})" in decision
    # les réglages cités sont ceux du protocole; ce que l'étape ne dit pas est dit
    fusion = etape.protocole_du_flux(protocole, etape11)
    assert [fusion["traitements"][nom]["copies"] for nom in (REFERENCE, LU)] == ["processus", "processus"]
    assert "chaque fois avec une copie par caméra dans trois processus" in planifier
    assert "Rien n'est exporté ni réentraîné" in planifier and "Rien n'a été exporté" in realiser
    assert "pourquoi le calcul d'une image s'allonge quand trois copies travaillent ensemble" in agir
    assert "ce que trois copies coûtent au reste du poste" in agir and "Aucune caméra n'est branchée" in agir
    assert "ici, l'image passe du processus du rejeu à celui de la copie, et ce passage est compté" in agir
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert agir.count("temps réel") == 1 and "La chaîne n'est pas présentée comme temps réel." in agir
    assert "temps réel" not in planifier + realiser + verifier + suite + fiche
    # « Réaliser » : l'ordre écrit, dix exécutions, aucune interrompue ni en échec, le commit noté par les rapports
    assert [rapport["ordre"] for rapport, _ in publies] == protocole["ordre"]["repetitions"]
    assert sum(len(rapport["executions"]) for rapport, _ in publies) == 10
    assert all(rapport["complete"] and not rapport["meta"]["code"]["modifie"] for rapport, _ in publies)
    code = {rapport["meta"]["code"]["commit"] for rapport, _ in publies}
    assert len(code) == 1 and f"code [`{code.pop()[:7]}`]" in commits and "protocole [`" in commits
    assert "chaque rapport note le commit du code, celui de la commande publiée, sans modification" in realiser
    assert "les dix exécutions ont suivi l'ordre écrit dans le protocole" in realiser
    assert s["repetitions_mesurees"] == prevues and s["memes_modeles"] is True and not list(dossier.glob("*abandonnee*"))
    assert "Aucune répétition n'a été interrompue et aucune exécution n'a échoué." in realiser
    assert f"`{mesure['commande']} relire`" in realiser
    assert (s["etat_de_la_machine"]["memoire_disponible_pct"]["max"]
            < s17["etat_de_la_machine"]["memoire_disponible_pct"]["min"])
    assert "La mémoire disponible que la commande relève avant chaque répétition est plus basse qu'à l'étape 17" in realiser
    # « La suite » ne déclare plus cette étape : deux traitements proposés, aucun adopté, le budget ne tient pas
    assert "L'étape 18 est déclarée" not in suite and "<!-- debut:journal copies_a_320 -->" not in suite
    assert "Aucune étape n'est déclarée pour l'instant" in suite
    etape16 = tomllib.loads((PROTOCOLE.parent / "lot_exporte.toml").read_text())["mesure"]
    s16 = json.loads((publie / etape16["dossier"] / etape16["synthese"]).read_text())
    assert s16["lecture"]["retenus"] == ["coreml_int8_tours3"]
    tours3 = s16["combinaisons"][f"coreml_int8_tours3/{s16['lecture']['arrivee']}"]
    assert budget < min(lu["total"]["p95"]) and max(lu["total"]["p95"]) < min(tours3["total"]["p95"])
    assert ("l'export où chaque image traverse le réseau à son tour, et une copie du moteur par caméra dans trois "
            "processus, avec l'étape 1 à 320 px depuis l'étape 18, celui des deux qui raccourcit le plus") in suite
    assert "sans qu'aucun soit adopté" in suite and "la chaîne publiée, ses mesures et le tableau ne changent pas" in suite
    assert ("cette étape jugerait d'abord dans les plis officiels la chaîne dont l'étape 1 passe à 320 px, qui ne l'a "
            "été que sur les passages de test du découpage principal") in suite
    assert "deux pistes restent de ce côté, sans qu'aucune soit déclarée" in suite
    assert "Ni l'une ni l'autre n'a été mesurée, et rien ne dit qu'elles suffisent." in suite
