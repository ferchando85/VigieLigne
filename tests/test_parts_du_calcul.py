"""L'étape 19 du journal (ce qui s'allonge quand trois copies calculent ensemble).

D'abord son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 11 et 18; seul change
le moment où le rejeu décode l'image suivante; les répétitions et leur ordre sont fixés; la grille des étapes 15 à 18
se lit pour le décodage après le calcul; ce qui est relevé à côté est fixé d'avance; et ce qu'il dit connu d'avance se
retrouve dans les mesures publiées des étapes 12, 17 et 18.

Puis la commande, sans Core ML ni jeu de données : la chaîne qui relève ses parts fait les mêmes appels que la chaîne
publiée; ce que l'étape relit de l'étape 18; les répétitions avec des rejeux d'imitation (l'ordre, la reprise,
l'échec, l'essai), la synthèse, le calcul part par part, les livraisons et chaque lecture de la grille; le fil d'une
caméra, qui ne décode après la livraison que si on le lui demande; un rejeu avec de vrais processus sur un jeu
d'imitation; et ce que les pages en écriront, avant la mesure comme après, sans adoucir aucune lecture."""
import functools
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import tomllib
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import copies_a_320, copies_du_moteur, flux, pixels, repetitions, un_seul_appel
from inspection import parts_du_calcul as etape
from inspection.chaine import ChaineInspection
from inspection.chemins import RACINE, RESULTATS
from scripts import banc_flux
from scripts import banc_parts_du_calcul as commande
from scripts import inspecter_en_direct
from scripts import remplir_readme as pages
from scripts.inspecter_en_direct import FilCamera
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures
from tests.imitation import PASSAGES, fabriquer
from tests.test_copies_a_320 import preparer as preparer_l_etape_18
from tests.test_latence_flux import ChaineDImitation, releve, sans_verifier
from tests.test_un_seul_appel import a_plat

PROTOCOLE = RACINE / "configs" / "parts_du_calcul.toml"
LECTURES = {"tenu", "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"}
REFERENCE, LU, SEULE = ("coreml_int8_processus_320", "coreml_int8_processus_320_decodage_decale",
                        "coreml_int8_320_une_copie")
MOTEUR, CHAINE = "coreml_int8_320", "320_640"
COLONNES = ["chaine", "etape1", "etape1_preparation", "etape1_moteur", "etape1_suite", "recadrage", "etape2",
            "etape2_preparation", "etape2_moteur", "etape2_suite", "appels_etape2"]
TITRE = "### Étape 19 : ce qui s'allonge quand trois copies calculent ensemble\n"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    """Le protocole de l'étape 11, que celui-ci lit à travers celui de l'étape 18 sans rien en redéfinir."""
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_11"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape18(protocole):
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_18"]["protocole"]).read_text())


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


def images_publiees(publie, dossier, traitement):
    """Pour chaque répétition publiée d'une étape, les lignes du détail d'un traitement : [instant, caméra, attente
    dans la file, calcul, total]."""
    return [next(e for e in repetitions.lire_le_detail(publie / dossier / f"detail_{numero}.json.gz")["executions"]
                 if e["traitement"] == traitement)["images"] for numero in range(1, 6)]


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_11_et_18(protocole, etape11, etape18, publie):
    assert set(protocole) == {"mesure", "etape_11", "etape_18", "traitements", "repetitions", "ordre", "lecture",
                              "instants_complets", "parts", "livraisons"}
    # le flux et l'arrivée : ceux que l'étape 18 lit dans le protocole de l'étape 11
    e11 = protocole["etape_11"]
    assert e11 == {"protocole": flux.PROTOCOLE.name, "arrivee": etape11["lecture"]["arrivee"]} == etape18["etape_11"]
    # l'étape 18 : le traitement qu'elle a lu, et que sa lecture propose, est la référence de cette étape
    e18, mesure18 = protocole["etape_18"], etape18["mesure"]
    assert e18["protocole"] == copies_a_320.PROTOCOLE.name == "copies_a_320.toml"
    assert (e18["dossier"], e18["synthese"]) == (mesure18["dossier"], mesure18["synthese"])
    assert e18["traitement"] == etape18["traitements"]["lus"][0] == etape18["lecture"]["traitements"][0] == REFERENCE
    lecture18 = synthese_publiee(publie, e18)["lecture"]
    assert lecture18["etape"] == un_seul_appel.PLUS_COURT and lecture18["retenus"] == [REFERENCE]
    # tout s'écrit dans un dossier à part : aucun fichier des autres étapes n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == mesure["nom"] == "parts_du_calcul" and mesure["etape_du_journal"] == 19
    assert mesure["dossier"] not in (mesure18["dossier"], etape11["mesure"]["dossier"], etape11["etape_10"]["dossier"],
                                     "copies_du_moteur", "moins_de_pixels", "lot_exporte", "un_seul_appel")
    assert not (publie / mesure["dossier"]).exists() or (publie / mesure["dossier"] / mesure["synthese"]).exists()
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)} | {mesure["synthese"]}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz", "synthese.json"}
    assert mesure["commande"] == "python scripts/banc_parts_du_calcul.py"
    texte = a_plat(PROTOCOLE.read_text())
    assert "ce fichier les lit dans configs/copies_a_320.toml et n'en redéfinit aucun" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "Rien n'est exporté ni réentraîné ici." in texte
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte
    assert "le tableau du journal ne change pas dans cette étape" in texte
    assert "Le résumé du README n'est pas modifié dans cette étape." in texte
    assert "Les mesures des étapes 0, 5, 10 à 12 et 15 à 18 ne sont pas réécrites : tout s'écrit dans un dossier à part." in texte


def test_seul_change_le_moment_ou_le_rejeu_decode_l_image_suivante(protocole, etape11, etape18, publie):
    t, texte = protocole["traitements"], a_plat(PROTOCOLE.read_text())
    assert set(t) == {"reference", "lus", "a_cote", LU, SEULE}
    assert (t["reference"], t["lus"], t["a_cote"]) == (REFERENCE, [LU], [SEULE])
    assert t["lus"] == protocole["lecture"]["traitements"] and protocole["lecture"]["reference"] == REFERENCE
    # la référence n'est pas réécrite ici : c'est le traitement de l'étape 18, une copie par caméra dans trois processus
    de_reference = etape18["traitements"][REFERENCE]
    assert de_reference == {"moteur": MOTEUR, "chaine": CHAINE, "copies": copies_du_moteur.PROCESSUS, "lot_max": 1,
                            "regroupement_ms": 0.0}
    # le traitement lu : le même, sauf le moment du décodage; la seule copie : la même chaîne, sans copie par caméra
    assert t[LU] == {**de_reference, "decodage_apres_periodes": 0.5}
    assert t[SEULE] == {cle: valeur for cle, valeur in de_reference.items() if cle != "copies"}
    # depuis l'étape 11, le fil d'une caméra décode en avance : c'est le rejeu publié
    assert "décode chaque image en avance" in FilCamera.__doc__
    assert ("le fil d'une caméra décode le fichier de l'image suivante aussitôt la courante livrée, puis attend l'instant "
            "prévu pour la livrer (scripts/inspecter_en_direct.py, FilCamera)") in texte
    # la demi-période, et ce qui la rend possible : à l'étape 18, le calcul est fini avant
    periode = 1000 / etape11["flux"]["images_par_seconde"]
    assert round(t[LU]["decodage_apres_periodes"] * periode, 1) == 33.3
    assert "le fil attend une demi-période après la livraison, 33,3 ms, avant de décoder l'image suivante" in texte
    p95 = synthese_publiee(publie, protocole["etape_18"])["combinaisons"][f"{REFERENCE}/simultanee"]["total"]["p95"]
    assert len(p95) == 5 and max(p95) < t[LU]["decodage_apres_periodes"] * periode
    assert "à l'étape 18, le 95e centile du total est sous cette demi-période à chaque répétition" in texte
    # ce que le traitement n'est pas : un changement de l'inspection
    assert ("Le traitement ne change rien à l'inspection : il déplace un travail du banc, qui n'existe pas sur une "
            "ligne.") in texte
    assert "Sur une ligne, aucun fichier n'est décodé." in texte
    assert ("Décaler le décodage ne rend pas le rejeu pareil à une ligne : cela retire du calcul un travail que la ligne "
            "n'a pas, sans y mettre celui qu'elle a.") in texte
    assert ("Ce qui n'est pas rejoué : la chaîne à 640 px, les trois copies dans trois fils, et une seule copie avec le "
            "décodage décalé.") in texte
    assert "ni la priorité des processus, ni le nombre de fils de calcul de la bibliothèque" in texte
    # une seule arrivée : celle de caméras qui regardent la même pièce
    assert protocole["etape_11"]["arrivee"] == protocole["lecture"]["arrivee"] == "simultanee"
    # ce qui a été vu avant la mesure est dit, sans durée
    assert ("que la bibliothèque rend bien ses trois durées pour chaque appel à un modèle Core ML; que trois processus "
            "chargeant la chaîne qui relève ses parts rendent, pour chaque image, les détections de la chaîne publiée; "
            "et que les images du test sont des fichiers JPEG de 2456 x 1842 px, que le rejeu décode") in texte
    assert "Aucune durée n'a été relevée à cette occasion." in texte


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole, etape11):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    noms, arrivee = [REFERENCE, LU, SEULE], protocole["etape_11"]["arrivee"]
    assert nombre == 5 == etape11["repetitions"]["nombre"] == len(ordre["repetitions"])
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    # chaque répétition rejoue les trois exécutions, une fois chacune
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # l'ordre de la première répétition est celui du tirage annoncé; chaque suivante commence un cran plus loin
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 19 and "random.Random(19).sample(traitements, 3)" in ordre["tirage"]
    assert ordre["repetitions"] == [[f"{premiere[(rang + cran) % 3]}/{arrivee}" for rang in range(3)]
                                    for cran in range(nombre)]
    # aucune exécution n'est toujours rejouée à la même place
    for place in range(3):
        assert {repetition[place] for repetition in ordre["repetitions"]} == {f"{nom}/{arrivee}" for nom in noms}
    assert "chaque répétition suivante commence un cran plus loin dans cet ordre" in a_plat(PROTOCOLE.read_text())


def test_la_grille_est_celle_des_etapes_15_a_18_lue_pour_le_decodage_apres_le_calcul(protocole, etape18):
    lecture, lecture18 = protocole["lecture"], etape18["lecture"]
    assert (lecture["traitements"], lecture["reference"]) == ([LU], REFERENCE)
    assert (lecture["duree"], lecture["centile"]) == ("total", 95)
    assert lecture["conditions"] == lecture18["conditions"] == [*flux.CONDITIONS, "plus_court"]
    assert set(lecture) == set(lecture18) == {"traitements", "reference", "arrivee", "duree", "centile", "conditions",
                                             "etape", *lecture["conditions"], *LECTURES}
    # les mots de l'étape 18, sauf pour les verdicts : une seule chaîne ici, celle de l'étape 12
    for cle in set(lecture) - {"traitements", "reference", "memes_verdicts"}:
        assert lecture[cle] == lecture18[cle], cle
    assert lecture["memes_verdicts"] == ("une pièce rendue par passage, et pour chacun des 25 passages le verdict que la "
                                         "chaîne rend hors ligne (étape 12)")
    # un seul traitement lu : la lecture de l'étape est la sienne; la seule copie n'entre pas dans la grille
    assert lecture["etape"] == "celle du traitement lu" and SEULE not in lecture["traitements"]
    assert protocole["instants_complets"] == etape18["instants_complets"]
    texte = a_plat(PROTOCOLE.read_text())
    assert math.comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "La lecture de l'étape est celle de ce traitement." in texte
    assert "elle est rejouée à côté, pour comparer le calcul part par part, et la grille ne la lit pas" in texte


def test_ce_qui_est_releve_a_cote_est_fixe_d_avance(protocole):
    parts, livraisons, texte = protocole["parts"], protocole["livraisons"], a_plat(PROTOCOLE.read_text())
    assert parts["colonnes"] == COLONNES and parts["familles"] == ["moteur", "autour", "remise"]
    assert parts["releve"] == "inspection.parts_du_calcul:ChaineChronometree"
    assert (parts["images"], parts["chiffre"]) == ("instants_complets", "mediane")
    assert set(parts) == {"releve", "colonnes", "familles", "images", "chiffre", "allongement", "retire", "regle",
                          *parts["familles"]}
    assert livraisons["colonnes"] == ["instant", "camera", "decodage", "retard"]
    assert set(livraisons) == {"colonnes", "decodage", "retard", "ecart", "regle"}
    # aucune règle ne se lit sur ces chiffres : la grille ne lit que le 95e centile du total
    assert parts["regle"].startswith("aucune") and livraisons["regle"].startswith("aucune")
    assert ("Aucune règle ne se lit sur ces chiffres : ils disent où l'allongement se loge, et la prochaine étape part "
            "de là.") in texte
    # les trois familles, dont la somme redonne le calcul d'une image
    assert ("Trois familles s'en tirent, dont la somme redonne le calcul de l'image : les appels au moteur, aux deux "
            "étapes; ce qui les entoure dans la copie, soit la chaîne moins ces appels; et la remise, soit le calcul "
            "moins la chaîne") in texte
    assert "Les médianes des parts ne s'additionnent pas exactement : le journal donne chacune telle qu'elle est." in texte
    # la chaîne qui relève ses parts ne change pas les appels
    assert ("La chaîne qui relève ses parts fait les mêmes appels que la chaîne publiée, avec les mêmes arguments : elle "
            "lit en plus ce que la bibliothèque a relevé, et l'horloge deux fois par image.") in texte
    assert ("Si, avec le décodage décalé, les trois caméras ne livrent plus ensemble comme avec la référence, le journal "
            "l'écrit à côté de la lecture") in texte
    # ce qui suivra : rien n'est adopté dans cette étape, et les mesures passées ne sont pas réécrites
    assert ("Le rejeu qui décode après le calcul est alors proposé pour les prochaines mesures de l'inspection en "
            "direct; l'adopter serait une étape à elle, décidée à part, qui remesurerait d'abord les références.") in texte
    assert "elles ne sont pas réécrites" in texte
    assert "l'hypothèse est écartée et reste écrite, avec sa mesure, et le rejeu reste ce qu'il est" in texte
    assert ("Elle ne dit pas ce qui se passe à l'intérieur d'un appel au moteur : Core ML choisit lui-même ses unités de "
            "calcul") in texte


def connu_d_avance(etape18, publie):
    """Ce que les mesures publiées disent déjà, recalculé à partir des détails des étapes 12, 17 et 18 : le calcul
    d'une image avec une copie par caméra, seule dans son instant puis dans un instant complet; avec une seule copie,
    le calcul de la première image servie d'un instant complet, puis de la troisième."""
    def mediane(valeurs):
        return flux.resumer(valeurs)["mediane"]
    e18, e12, e17 = etape18["mesure"], etape18["etape_12"], etape18["etape_17"]
    s18 = synthese_publiee(publie, e18)
    connu = {"budget": s18["budget_ms_par_image"], "reference": s18["combinaisons"][f"{REFERENCE}/simultanee"],
             "legere": synthese_publiee(publie, e12)["flux"][e12["chaine"]],
             "seules": [], "completes": [], "premieres": [], "troisiemes": [], "attentes": []}
    for images in images_publiees(publie, e18["dossier"], REFERENCE):
        tailles = Counter(image[0] for image in images)
        connu["seules"].append(mediane([image[3] for image in images if tailles[image[0]] == 1]))
        connu["completes"].append(mediane([image[3] for image in images if tailles[image[0]] == 3]))
    for images in images_publiees(publie, e17["dossier"], e17["une_copie"]):
        tailles, rangs = Counter(image[0] for image in images), flux.rangs_de_service(images)
        servies = {rang: [image for image, le_sien in zip(images, rangs) if tailles[image[0]] == 3 and le_sien == rang]
                   for rang in (1, 3)}
        connu["premieres"].append(mediane([image[3] for image in servies[1]]))
        connu["troisiemes"].append(mediane([image[3] for image in servies[3]]))
        connu["attentes"].append((mediane([image[2] for image in servies[1]]), mediane([image[2] for image in servies[3]])))
    connu["ecarts"] = [premiere - troisieme for premiere, troisieme in zip(connu["premieres"], connu["troisiemes"])]
    p95 = [round(valeur, 1) for valeur in connu["reference"]["total"]["p95"]]
    connu["depassement"] = (round(min(p95) - connu["budget"], 1), round(max(p95) - connu["budget"], 1))
    return connu


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, etape18, publie):
    texte, plage, connu = a_plat(PROTOCOLE.read_text()), pages._flux_plage, connu_d_avance(etape18, publie)
    budget, reference, legere = connu["budget"], connu["reference"], connu["legere"]
    assert protocole["etape_18"]["dossier"] == etape18["mesure"]["dossier"]
    # la question : ce que l'étape 18 a mesuré avec une copie par caméra, ce que l'étape 12 a mesuré avec une seule
    assert (f"le 95e centile du total est de {plage(reference['total']['p95'])}, pour un budget de "
            f"{pages.nombre(budget, 1)} ms") in texte
    assert (f"Le calcul d'une image y prend {plage(reference['calcul']['mediane'])} à la médiane, contre "
            f"{plage(legere['calcul']['mediane'])} avec une seule copie de la même chaîne, à l'étape 12") in texte
    assert etape18["etape_12"]["chaine"] == CHAINE and min(reference["calcul"]["mediane"]) > max(legere["calcul"]["mediane"])
    # étape 18, le traitement de référence : une image seule dans son instant, puis une image d'un instant complet
    seules, completes = connu["seules"], connu["completes"]
    assert (f"une image seule dans son instant est calculée en {plage(seules)} à la médiane, une image d'un instant "
            f"complet en {plage(completes)}; le calcul s'allonge donc surtout lorsque les copies travaillent en même "
            "temps") in texte
    # « surtout » : seule dans son instant, l'image reste plus longue qu'avec une seule copie, de bien moins
    assert max(seules) < min(completes) and min(seules) > max(legere["calcul"]["mediane"])
    assert max(seules) - min(legere["calcul"]["mediane"]) < min(completes) - max(seules)
    # étape 17, une seule copie à 640 px : la première image servie d'un instant complet, puis la troisième
    assert ("la première image servie, dont le calcul commence à la livraison, quand le rejeu se met à décoder, est "
            f"calculée en {plage(connu['premieres'])} à la médiane, et la troisième, servie une trentaine de millisecondes "
            f"plus tard, en {plage(connu['troisiemes'])}") in texte
    assert all(premiere < 0.5 and 28 < troisieme < 34 for premiere, troisieme in connu["attentes"])
    assert all(0.9 < ecart < 1.25 for ecart in connu["ecarts"])
    assert "L'écart est d'une milliseconde environ, à chacune des 5 répétitions" in texte
    assert "ces mesures ne disent pas s'il vient du décodage" in texte
    # ce qui sépare le 95e centile du budget, lu à la précision des pages
    depassement = connu["depassement"]
    assert (f"le 95e centile du total dépasse le budget de {pages.nombre(depassement[0], 1)} à "
            f"{pages.nombre(depassement[1], 1)} ms") in texte
    # l'arithmétique : l'écart vu sur la première image d'une seule copie ne suffirait pas
    assert max(connu["ecarts"]) < depassement[0]
    assert ("le déplacer ne suffirait pas, et l'arithmétique n'annonce pas la lecture « tenu ». Elle ne l'écarte pas non "
            "plus") in texte
    assert "aucune étape n'a mesuré ce que cela coûte" in texte
    assert "Rien de tout cela n'est une mesure de cette étape." in texte


# ------------------------------------------------------------------ la chaîne qui relève son calcul part par part

class Tenseur:
    """Ce que la bibliothèque rend pour des boîtes : le tableau s'obtient par .cpu().numpy()."""

    def __init__(self, valeurs):
        self.valeurs = np.asarray(valeurs, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.valeurs


class FauxModele:
    """À la place d'un modèle de la bibliothèque : rend les boîtes qu'on lui a données, note chaque appel, et porte
    les trois durées que la bibliothèque relève elle-même, différentes à chaque appel."""
    names = {0: "vis_manquante", 1: "fente_brisee"}

    def __init__(self, fichier, task=None):
        self.fichier, self.appels = str(fichier), []
        # l'étape 1 repère deux pièces; l'étape 2 rend un défaut par recadrage
        self.boites = ([[40, 30, 200, 180, 0.9, 0], [220, 60, 300, 170, 0.6, 0]] if "etape1" in self.fichier
                       else [[10, 12, 30, 34, 0.7, 1]])

    def predict(self, image, **options):
        self.appels.append((tuple(image.shape), options))
        rang = len(self.appels)
        boites = np.asarray(self.boites if image.any() else np.empty((0, 6)), dtype=float).reshape(-1, 6)
        resultat = types.SimpleNamespace(
            boxes=types.SimpleNamespace(xyxy=Tenseur(boites[:, :4]), conf=Tenseur(boites[:, 4]), cls=Tenseur(boites[:, 5])),
            speed={"preprocess": 1.0 + 0.1 * rang, "inference": 5.0 + rang, "postprocess": 0.4 + 0.01 * rang})
        return [resultat]


@pytest.fixture()
def deux_chaines(monkeypatch):
    """(la chaîne publiée, la chaîne qui relève ses parts), construites comme le rejeu les construit, avec des modèles
    d'imitation à la place de ceux de la bibliothèque."""
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FauxModele))
    arguments = ("etape1.mlpackage", "etape2.mlpackage", "cpu", 320, 640)
    return ChaineInspection(*arguments), etape.ChaineChronometree(*arguments)


def test_la_chaine_qui_releve_ses_parts_fait_les_memes_appels_que_la_chaine_publiee(deux_chaines):
    publiee, chronometree = deux_chaines
    assert isinstance(chronometree, ChaineInspection) and etape.ChaineChronometree.__mro__[1] is ChaineInspection
    # elle ne redéfinit que l'appel d'un modèle et le traitement d'une image : l'échauffement et le reste sont publiés
    assert set(vars(etape.ChaineChronometree)) - {"__module__", "__doc__"} == {"__init__", "_predire", "traiter"}
    image = np.full((240, 320, 3), 128, dtype=np.uint8)
    attendu, rendu = publiee.traiter(image), chronometree.traiter(image)
    # les mêmes détections, et les mêmes appels aux deux modèles, avec les mêmes arguments
    assert rendu["detections"] == attendu["detections"] and len(rendu["detections"]) == 2
    for modele, le_meme in ((publiee.etape1, chronometree.etape1), (publiee.etape2, chronometree.etape2)):
        assert modele.appels == le_meme.appels and modele is not le_meme
    assert [options for _, options in chronometree.etape1.appels] == [
        {"imgsz": 320, "conf": publiee.conf1, "device": "cpu", "verbose": False}]
    assert [options for _, options in chronometree.etape2.appels] == [
        {"imgsz": 640, "conf": publiee.conf2, "device": "cpu", "verbose": False}] * 2
    # les durées de l'image gardent leurs trois clés publiées; les parts s'y ajoutent
    assert set(attendu["ms"]) == {"etape1", "recadrage", "etape2"} and set(rendu["ms"]) == {*attendu["ms"], "parts"}
    parts = rendu["ms"]["parts"]
    assert list(parts) == COLONNES == list(etape.COLONNES)
    # l'étape 1 : les trois durées que la bibliothèque a relevées à son appel
    assert (parts["etape1_preparation"], parts["etape1_moteur"], parts["etape1_suite"]) == (1.1, 6.0, 0.41)
    # l'étape 2 : un appel par pièce repérée, dont les durées s'additionnent
    assert parts["appels_etape2"] == 2
    assert (parts["etape2_preparation"], parts["etape2_moteur"], parts["etape2_suite"]) == (
        round(1.1 + 1.2, 3), 6.0 + 7.0, round(0.41 + 0.42, 3))
    # les durées relevées autour des appels sont celles que la chaîne publiée rend déjà, et la chaîne entière les couvre
    assert all(parts[cle] == rendu["ms"][cle] for cle in ("etape1", "recadrage", "etape2"))
    assert parts["chaine"] + 0.02 >= parts["etape1"] + parts["recadrage"] + parts["etape2"]
    # une image sans pièce : un seul appel, celui de l'étape 1
    vide = chronometree.traiter(np.zeros((240, 320, 3), dtype=np.uint8))
    assert vide["detections"] == [] == publiee.traiter(np.zeros((240, 320, 3), dtype=np.uint8))["detections"]
    sans_piece = vide["ms"]["parts"]
    assert sans_piece["appels_etape2"] == 0 and sans_piece["etape1_moteur"] == 7.0
    assert all(sans_piece[cle] == 0 for cle in ("etape2_preparation", "etape2_moteur", "etape2_suite"))
    # chaque image repart de zéro : les appels d'une image ne se mêlent pas à ceux de la suivante
    assert chronometree.traiter(image)["ms"]["parts"]["appels_etape2"] == 2


def test_les_parts_d_une_image_se_tirent_de_ce_que_la_bibliotheque_releve():
    appels = [{"preprocess": 1.2, "inference": 4.5, "postprocess": 0.3},
              {"preprocess": 0.9, "inference": 6.25, "postprocess": 0.5},
              {"preprocess": 0.8, "inference": 6.0, "postprocess": 0.4}]
    parts = etape.parts_d_une_image(21.23456, {"etape1": 6.4, "recadrage": 0.35, "etape2": 14.3}, appels)
    assert parts == {"chaine": 21.235, "etape1": 6.4, "etape1_preparation": 1.2, "etape1_moteur": 4.5,
                     "etape1_suite": 0.3, "recadrage": 0.35, "etape2": 14.3, "etape2_preparation": 1.7,
                     "etape2_moteur": 12.25, "etape2_suite": 0.9, "appels_etape2": 2}
    assert etape.DE_LA_BIBLIOTHEQUE == {"preparation": "preprocess", "moteur": "inference", "suite": "postprocess"}
    assert etape.FAMILLES == ("moteur", "autour", "remise") and etape.PARTS[:4] == ("calcul", *etape.FAMILLES)
    assert etape.PARTS[4:] == tuple(COLONNES[:-1]) and etape.LIVRAISONS == ("instant", "camera", "decodage", "retard")


# ------------------------------------------------------------------ la commande, avec des rejeux d'imitation
INSTANTS = 12                       # instants par passage dans le rejeu d'imitation : dix à trois images, un à deux, un à une
IMAGES = 10 * 3 + 2 + 1             # images par passage
CALCUL = {SEULE: 13.0, REFERENCE: 24.0, LU: 23.0}     # le calcul d'une image, avec une copie puis avec trois
REMISE = 0.9                        # ce que la remise prend au calcul, avec une copie par caméra
BOUCLE = 0.3                        # ce que la boucle ajoute au calcul, en ms
FILE = 0.26                         # ce qu'une image attend dans le tampon de sa caméra
DECODAGE = {SEULE: 12.0, REFERENCE: 12.5, LU: 11.0}     # la durée d'un décodage par le rejeu
PREMIER_PASSAGE_DEFECTUEUX = "connector/NOK/closed_shutter/2/exp_20250812_154632"


@functools.cache
def verdicts_hors_ligne():
    """{passage: verdict hors ligne} de la chaîne, tels que l'étape les relit dans les mesures publiées."""
    protocole, etape11, etape5, _ = etape.charger_protocoles()
    return etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5)["verdicts"][MOTEUR]


def parts_d_imitation(une, remise):
    """Les parts d'une image d'imitation dont le calcul prend `une` ms, dans l'ordre des colonnes. Avec une copie par
    caméra (`remise` non nulle), l'appel au moteur de l'étape 1 prend 1 ms de plus, et l'étape 2 porte le reste."""
    chaine = une - remise
    moteur1 = 3.0 if remise else 2.0
    etape1 = 1.0 + moteur1 + 0.5 + 0.2
    etape2 = chaine - etape1 - 0.3 - 0.1
    return [round(valeur, 3) for valeur in (chaine, etape1, 1.0, moteur1, 0.5, 0.3, etape2, 0.8, etape2 - 0.8 - 0.6 - 0.2,
                                            0.6)] + [1]


def faux_rejeu(calcul=None, echecs=(), ecartees=None, verdicts=None, retards=None, recus=None):
    """Un remplaçant de parts_du_calcul.executer_dans_un_processus : ce qu'un rejeu relèverait si le calcul d'une image
    prenait `calcul[traitement]` ms (plus 0,01 ms par répétition). Avec une seule copie, une image attend le calcul
    de celles qui sont servies avant elle dans le même instant; avec une copie par caméra, aucune n'attend. echecs,
    ecartees, verdicts, retards : par (traitement, rang de la répétition). `recus` : la liste où noter les fichiers
    de modèles et le seuil donnés à chaque rejeu."""
    calcul, appels = {**CALCUL, **(calcul or {})}, {}

    def executer(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
        rang = appels[traitement] = appels.get(traitement, 0) + 1
        if recus is not None:
            recus.append((traitement, modeles, seuil))
        if (traitement, rang) in echecs:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        reglage, attendus = protocole["traitements"][traitement], verdicts_hors_ligne()
        copies = reglage.get("copies")
        cles, une, par_image, livraisons, tic = sorted(attendus)[:limite], calcul[traitement] + 0.01 * rang, [], [], 0
        for _ in cles:
            for instant in range(INSTANTS):
                tic += 1
                taille = min(3, INSTANTS - instant)            # les deux derniers instants : deux images, puis une
                for camera in range(taille):
                    attente = FILE if copies else FILE + camera * une
                    par_image.append([tic, camera, attente, une, attente + une + BOUCLE])
                    livraisons.append([tic, camera, DECODAGE[traitement] + 0.1 * camera, 0.05 + 0.02 * camera])
            # la ligne s'arrête : la dernière image est relivrée, sans être décodée ni traitée
            livraisons.append([tic + 1, 0, 0.0, 0.05])
            tic += 15
        change = (verdicts or {}).get((traitement, rang), {})
        pieces = [{"numero": numero, "sources": [cle], "verdict": change.get(cle, attendus[cle]), "score": 0.5,
                   "scores": {}, "camera_decisive": None, "alerte_apres_ms": 310.0 if attendus[cle] == "NOK" else None,
                   "delai_verdict_ms": 512.0 + rang} for numero, cle in enumerate(cles, 1)]
        perdues = (ecartees or {}).get((traitement, rang), 0)
        brut = {"traitement": traitement, "arrivee": arrivee, "moteur": reglage["moteur"],
                "materiel": "Imitation (processeur et moteur neuronal)", "seuil": seuil, "debut": "2026-12-21 21:00:00",
                "flux_s": 86.4, "passages": cles,
                "images": {"livrees": len(par_image) + perdues, "ecartees_tampon_plein": perdues,
                           "livrees_en_retard": (retards or {}).get((traitement, rang), 0),
                           "recues": len(par_image), "traitees": len(par_image), "immobiles": 0, "hors_ordre": 0,
                           "convoyeur_vide": 9},
                "par_image": par_image, "pieces": pieces,
                "parts": {"colonnes": list(COLONNES),
                          "images": [parts_d_imitation(une, REMISE if copies else 0.0) for _ in par_image]},
                "livraisons": livraisons}
        if copies:
            brut["copies"] = {"nombre": 3, "dans": copies}
        if reglage.get("decodage_apres_periodes"):
            brut["decodage_apres_periodes"] = reglage["decodage_apres_periodes"]
        return brut
    return executer


def attendu(traitement, rang, calcul=None):
    """Ce que le rejeu d'imitation donne à la répétition `rang` avec une copie par caméra : le 95e centile du total de
    toutes les images, qui est aussi celui des seules images des instants complets."""
    return round(FILE + {**CALCUL, **(calcul or {})}[traitement] + 0.01 * rang + BOUCLE, 2)


def preparer(protocole, etape11, etape5, racine):
    """Ce que l'étape relit des étapes 10, 12, 17 et 18, copié dans `racine` : rend le dossier où la mesure s'écrira."""
    preparer_l_etape_18(etape.protocole_lu(protocole), etape11, etape5, racine)
    decoupage, e18 = etape5["mesure"]["decoupage"], protocole["etape_18"]
    (racine / decoupage / e18["dossier"]).mkdir(parents=True, exist_ok=True)
    shutil.copy(RESULTATS / decoupage / e18["dossier"] / e18["synthese"], racine / decoupage / e18["dossier"] / e18["synthese"])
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


def test_les_fonctions_de_l_etape_11_lisent_son_protocole_et_trois_executions(protocole, etape11, etape18, etape5, etape10):
    from inspection import lot_exporte
    assert etape.charger_protocoles() == (protocole, etape11, etape5, etape10) and etape.PROTOCOLE == PROTOCOLE
    assert etape.protocole_lu(protocole) == etape18 and etape.traitements(protocole) == (REFERENCE, LU, SEULE)
    fusion, de_l_etape_18 = etape.protocole_du_flux(protocole, etape11), copies_a_320.protocole_du_flux(etape18, etape11)
    # de l'étape 11, tels quels, à travers l'étape 18 : le flux, la chaîne, les étapes 5 et 10, l'état de la machine
    for cle in ("flux", "etape_5", "etape_10", "etat_de_la_machine"):
        assert fusion[cle] is etape11[cle]
    assert fusion == {**de_l_etape_18, **{cle: fusion[cle] for cle in ("mesure", "traitements", "repetitions", "ordre",
                                                                      "lecture")}}
    assert fusion["lecture"] == {"traitement": LU, "arrivee": "simultanee", "precision_ms": 0.1}
    assert fusion["mesure"] is protocole["mesure"] and fusion["ordre"] is protocole["ordre"]
    # les trois exécutions : la référence est le traitement de l'étape 18, sans rien y changer d'autre que le relevé
    releve_des_parts = {"parts": "inspection.parts_du_calcul:ChaineChronometree"}
    t = fusion["traitements"]
    assert t["noms"] == [REFERENCE, LU, SEULE] and set(t) == {"noms", REFERENCE, LU, SEULE}
    assert t[REFERENCE] == {**de_l_etape_18["traitements"][REFERENCE], **releve_des_parts}
    assert t[LU] == {**t[REFERENCE], "decodage_apres_periodes": 0.5}
    assert t[SEULE] == {cle: valeur for cle, valeur in t[REFERENCE].items() if cle != "copies"}
    # le relevé nomme une chaîne qui existe, et qui est la chaîne publiée
    assert copies_du_moteur._fabrique(releve_des_parts["parts"]) is etape.ChaineChronometree
    assert flux.combinaisons(fusion) == [f"{nom}/simultanee" for nom in (REFERENCE, LU, SEULE)]
    assert fusion["arrivees"]["decalage_en_periodes"] == {"simultanee": [0.0, 0.0, 0.0]}
    # les trois chargent la même chaîne : les deux tailles données au rejeu sont les siennes
    assert [etape.tailles_du_rejeu(protocole, etape11, nom) for nom in (REFERENCE, LU, SEULE)] == [(320, 640)] * 3

    def change(section, **valeurs):
        return {**protocole, section: {**protocole[section], **valeurs}}

    def traitement(nom, **valeurs):
        return change("traitements", **{nom: {**protocole["traitements"][nom], **valeurs}})
    with pytest.raises(etape.Arret, match="ne sont pas ceux que l'étape 18 lit dans le protocole de l'étape 11"):
        etape.protocole_du_flux(change("etape_11", arrivee="decalee"), etape11)
    for autre in ("coreml_int8_processus", "coreml_int8", LU):
        with pytest.raises(etape.Arret, match="n'est pas le traitement que l'étape 18 a lu"):
            etape.protocole_du_flux(change("traitements", reference=autre), etape11)
    for listes in ({"lus": [LU, SEULE]}, {"a_cote": []}):
        with pytest.raises(etape.Arret, match="lit un seul traitement face à la référence, et en rejoue un seul à côté"):
            etape.protocole_du_flux(change("traitements", **listes), etape11)
    for reglage in ({"copies": "fils"}, {"lot_max": 3}, {"regroupement_ms": 10.0}, {"moteur": "coreml_int8"},
                    {"chaine": "320_320"}):
        with pytest.raises(etape.Arret, match="ne tient pas ses copies ou sa chaîne comme la référence"):
            etape.protocole_du_flux(traitement(LU, **reglage), etape11)
    for attente in (0.0, 1.0, 1.5):
        with pytest.raises(etape.Arret, match="ne dit pas quelle part de la période le rejeu attend avant de décoder"):
            etape.protocole_du_flux(traitement(LU, decodage_apres_periodes=attente), etape11)
    for reglage in ({"copies": "processus"}, {"decodage_apres_periodes": 0.5}, {"chaine": "640_640"}, {"lot_max": 3}):
        with pytest.raises(etape.Arret, match="n'est pas la chaîne de la référence avec une seule copie du moteur"):
            etape.protocole_du_flux(traitement(SEULE, **reglage), etape11)
    with pytest.raises(etape.Arret, match="ne sont pas celles que la commande relève"):
        etape.protocole_du_flux(change("parts", colonnes=COLONNES[:-1]), etape11)
    # tout s'écrit dans un dossier à part, et le travail hors du dépôt publié
    assert etape.dossier_des_mesures(protocole, etape5) == RESULTATS / etape5["mesure"]["decoupage"] / "parts_du_calcul"
    assert etape.dossier_de_travail().name == "parts_du_calcul" != copies_a_320.dossier_de_travail().name
    # la grille et la lecture d'un traitement face à la référence sont celles des étapes 15 à 18
    assert etape.LECTURES is lot_exporte.LECTURES and set(etape.LECTURES) == LECTURES
    assert etape.lire_plusieurs_traitements is lot_exporte.lire_plusieurs_traitements


def test_le_seuil_les_verdicts_et_les_fichiers_sont_ceux_que_l_etape_18_gardait(protocole, etape11, etape18, etape5,
                                                                              tmp_path):
    lus = etape.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5)
    de_l_etape_18 = copies_a_320.lire_les_modeles_et_les_verdicts(etape18, etape11, etape5)
    # un seul moteur pour les trois exécutions : les deux fichiers de la chaîne, son seuil et ses 25 verdicts
    assert list(lus["fiche"]["modeles"]) == list(lus["seuils"]) == list(lus["verdicts"]) == [MOTEUR]
    assert lus["fiche"]["modeles"][MOTEUR] == de_l_etape_18["fiche"]["modeles"][MOTEUR]
    assert lus["seuils"][MOTEUR] == de_l_etape_18["seuils"][MOTEUR] == copies_a_320.lire_l_etape_12(etape18, etape5)["seuil"]
    assert lus["verdicts"][MOTEUR] == de_l_etape_18["verdicts"][MOTEUR] and len(lus["verdicts"][MOTEUR]) == 25
    # les vérifications de l'étape 18 sont refaites : un fichier publié qui manque arrête, sans rien mesurer
    preparer(protocole, etape11, etape5, tmp_path)
    e12 = etape18["etape_12"]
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
        assert [e["rang"] for e in rapport["executions"]] == [1, 2, 3] and "limite_passages" not in rapport
        # les trois exécutions chargent les mêmes deux fichiers, avec le même seuil
        assert {e["moteur"] for e in rapport["executions"]} == {MOTEUR} == set(rapport["modeles"])
        assert rapport["modeles"][MOTEUR] == {e: modele["sha256"] for e, modele in lus["fiche"]["modeles"][MOTEUR].items()}
        assert {e["seuil"] for e in rapport["executions"]} == {lus["seuils"][MOTEUR]}
        assert rapport["meta"]["commande"] == "python scripts/banc_parts_du_calcul.py mesurer"
        assert rapport["meta"]["protocole"] == PROTOCOLE.name and "materiel_de_la_reference" not in rapport
        assert rapport["budget_ms_par_image"] == 22.2 and rapport["periode_ms"] == 66.7
    # ce que chaque rejeu a reçu : l'étape 1 à 320 px et l'étape 2 à 640 px de l'étape 12, vérifiées avant la répétition
    assert len(recus) == 15 and {(tuple(sorted(modeles.items())), seuil) for _, modeles, seuil in recus} == {
        ((("etape1", "etape1_320"), ("etape2", "etape2_640")), lus["seuils"][MOTEUR])}
    par_traitement = {e["traitement"]: e for e in faits[0]["executions"]}
    for nom, execution in par_traitement.items():
        assert execution["images"]["traitees"] == 25 * IMAGES == execution["total_ms"]["mesures"]
        assert execution["conditions"]["aucune_image_perdue"] and execution["conditions"]["memes_verdicts"]
        # le rapport dit combien de copies ont servi le flux, et si le rejeu a décodé après la livraison
        assert execution.get("copies") == (None if nom == SEULE else {"nombre": 3, "dans": "processus"})
        assert execution.get("decodage_apres_periodes") == (0.5 if nom == LU else None)
    for nom in (REFERENCE, LU):
        assert par_traitement[nom]["total_ms"]["p95"] == attendu(nom, 1)
        assert not par_traitement[nom]["conditions"]["budget_par_image"]
    # avec une seule copie, une image attend celles qui sont servies avant elle : le total grandit avec le rang
    rangs = par_traitement[SEULE]["total_par_rang_de_service"]
    assert [rangs[rang]["mediane"] for rang in ("1", "2", "3")] == [
        round(FILE + (rang + 1) * 13.01 + BOUCLE, 2) for rang in range(3)]
    # le détail publié : pour chaque image traitée, ses trois durées et ses parts; pour chaque image livrée, son décodage
    detail = repetitions.lire_le_detail(dossier / "detail_1.json.gz")
    assert [d["traitement"] for d in detail["executions"]] == [SEULE, REFERENCE, LU]
    for publiee in detail["executions"]:
        nom = publiee["traitement"]
        assert set(publiee) == {"rang", "traitement", "arrivee", "passages", "images", "pieces", "parts", "livraisons"}
        assert publiee["parts"]["colonnes"] == COLONNES and len(publiee["parts"]["images"]) == len(publiee["images"]) == 825
        une = CALCUL[nom] + 0.01
        assert publiee["parts"]["images"][0] == [round(v, 2) for v in parts_d_imitation(une, 0.0 if nom == SEULE else REMISE)]
        assert publiee["livraisons"]["colonnes"] == ["instant", "camera", "decodage", "retard"]
        assert len(publiee["livraisons"]["images"]) == 825 + 25 and publiee["livraisons"]["images"][0] == [
            1, 0, DECODAGE[nom], 0.05]
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        [f"repetition_{n}.json" for n in range(1, 6)] + [f"detail_{n}.json.gz" for n in range(1, 6)])
    # relancée, la commande ne refait aucune répétition complète, quoi que le rejeu donnerait cette fois
    avant = {f.name: f.read_bytes() for f in dossier.iterdir()}
    assert mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(calcul={LU: 5.0})) == []
    assert {f.name: f.read_bytes() for f in dossier.iterdir()} == avant
    # aucun fichier des étapes 10, 12, 17 et 18 n'est réécrit
    assert all(f.read_bytes() == contenu for f, contenu in publie.items())


def test_une_repetition_interrompue_est_refaite_et_un_essai_s_ecrit_hors_des_mesures(protocole, etape11, etape5, etape10,
                                                                                   tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    # un essai ne compte pas comme une répétition : il s'écrit dans le dossier de travail
    faits = mesurer(protocole, etape11, etape5, tmp_path, limite=2)
    assert len(faits) == 1 and faits[0]["limite_passages"] == 2 and len(faits[0]["executions"]) == 3
    assert not dossier.exists() and (tmp_path / "travail" / "essai" / "repetition_1.json").exists()
    appels, complet = {"n": 0}, faux_rejeu()

    def panne(*arguments, **options):
        appels["n"] += 1
        if appels["n"] > 2 * 3 + 1:                     # la machine est reprise pendant la troisième répétition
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


def test_la_synthese_lit_le_decodage_apres_le_calcul_et_donne_le_calcul_part_par_part(protocole, etape11, etape5, etape10,
                                                                                    mesure_faite, publie):
    racine, dossier, synthese, verifies = mesure_faite
    assert synthese["lecture"] == {
        "reference": REFERENCE, "arrivee": "simultanee", "precision_ms": 0.1,
        "selon_la_grille_de_l_etape_11": {REFERENCE: flux.SUIVI, LU: flux.SUIVI},
        "traitements": {LU: {"plus_court": True, "lecture": etape.PLUS_COURT}},
        "etape": etape.PLUS_COURT, "retenus": [LU]}
    # la seule copie est mise à côté des deux autres, sans entrer dans la grille
    assert list(synthese["combinaisons"]) == [f"{nom}/simultanee" for nom in (REFERENCE, LU, SEULE)]
    assert SEULE not in synthese["lecture"]["traitements"] and SEULE not in synthese["instants_complets"]["plus_court"]
    combinaisons = dict(zip((REFERENCE, LU, SEULE), synthese["combinaisons"].values()))
    for nom in (REFERENCE, LU):
        c = combinaisons[nom]
        assert c["total"]["p95"] == [attendu(nom, rang) for rang in range(1, 6)]
        assert (c["mesurees"], c["echecs"]) == (5, 0) and "lots" not in c
        complets, incomplets = c["instants"]["complets"], c["instants"]["incomplets"]
        assert (complets["instants"], complets["images"]) == ([250] * 5, [750] * 5)
        assert (incomplets["instants"], incomplets["images"]) == ([50] * 5, [75] * 5)
        assert complets["total"]["p95"] == [attendu(nom, rang) for rang in range(1, 6)]
    # pour chaque exécution : le nombre de copies, les deux tailles de la chaîne et le moment du décodage
    assert [c["copies"] for c in combinaisons.values()] == [{"nombre": 3, "dans": "processus"}] * 2 + [{"nombre": 1}]
    assert [c["tailles"] for c in combinaisons.values()] == [{"etape1": 320, "etape2": 640}] * 3
    assert [c["decodage_apres_periodes"] for c in combinaisons.values()] == [0.0, 0.5, 0.0]
    assert {c["moteur"] for c in combinaisons.values()} == {MOTEUR}
    assert synthese["instants_complets"]["plus_court"] == {LU: True}
    assert (synthese["repetitions_prevues"], synthese["repetitions_mesurees"], synthese["memes_modeles"]) == (5, 5, True)
    assert synthese["meta"]["commande"] == "python scripts/banc_parts_du_calcul.py relire"
    assert "materiel_de_la_reference" not in synthese and "etape_0" not in synthese and "etape_10" not in synthese
    # à côté, hors de la grille : la médiane de chaque part aux instants complets, une valeur par répétition
    for nom, c in combinaisons.items():
        remise = 0.0 if nom == SEULE else REMISE
        une = [round(CALCUL[nom] + 0.01 * rang, 2) for rang in range(1, 6)]
        imitation = [dict(zip(COLONNES, parts_d_imitation(valeur, remise))) for valeur in une]
        parts = c["parts"]
        assert set(parts) == {"repetitions", "images", *etape.PARTS} and parts["repetitions"] == [1, 2, 3, 4, 5]
        assert parts["images"] == [750] * 5 and parts["calcul"] == une
        moteur = [round(p["etape1_moteur"] + p["etape2_moteur"], 2) for p in imitation]
        assert parts["moteur"] == moteur and parts["remise"] == [remise] * 5
        assert parts["autour"] == [round(p["chaine"] - m, 2) for p, m in zip(imitation, moteur)]
        # image par image, les trois familles redonnent le calcul
        assert all(abs(parts["moteur"][n] + parts["autour"][n] + parts["remise"][n] - parts["calcul"][n]) < 0.011
                   for n in range(5))
        for colonne in COLONNES[:-1]:
            assert parts[colonne] == [round(p[colonne], 2) for p in imitation], colonne
        # et ce que le rejeu a relevé en livrant : les images relivrées, non décodées, ne comptent pas dans le décodage
        livraisons = c["livraisons"]
        assert (livraisons["livrees"], livraisons["decodees"]) == ([850] * 5, [825] * 5)
        assert livraisons["decodage"]["mediane"] == [round(DECODAGE[nom] + 0.1, 2)] * 5
        assert livraisons["retard"]["max"] == [0.09] * 5 and livraisons["ecart"]["mediane"] == [0.04] * 5
    # ce que trois copies ajoutent, et ce que le décodage après le calcul retire, répétition par répétition
    parts = synthese["parts"]
    assert (parts["une_copie"], parts["reference"], parts["decale"]) == (SEULE, REFERENCE, LU)
    assert parts["parts"] == list(etape.PARTS) and parts["familles"] == ["moteur", "autour", "remise"]
    assert "aucune règle ne se lit sur ces chiffres" in parts["note"]
    ajoute, retire = parts["allongement"], parts["retire"]
    assert ajoute["repetitions"] == retire["repetitions"] == [1, 2, 3, 4, 5]
    assert ajoute["calcul"] == [11.0] * 5 and retire["calcul"] == [1.0] * 5
    assert ajoute["remise"] == [REMISE] * 5 and retire["remise"] == [0.0] * 5
    assert ajoute["etape1_moteur"] == [1.0] * 5 and retire["etape1_moteur"] == [0.0] * 5
    assert ajoute["moteur"] == [10.1] * 5 and ajoute["autour"] == [0.0] * 5 and retire["moteur"] == [1.0] * 5
    # à côté, sans la réécrire : ce que l'étape 18 a publié pour le même traitement
    e18 = protocole["etape_18"]
    c18 = synthese_publiee(publie, e18)["combinaisons"][f"{REFERENCE}/simultanee"]
    rappel = synthese["etape_18"]
    assert {cle: rappel[cle] for cle in ("fichier", "traitement", "arrivee", "repetitions")} == {
        "fichier": "copies_a_320/synthese.json", "traitement": REFERENCE, "arrivee": "simultanee", "repetitions": 5}
    assert rappel["total"] == {cle: {"min": min(c18["total"][cle]), "max": max(c18["total"][cle])}
                               for cle in ("mediane", "p95")} and "n'est pas réécrite" in rappel["note"]
    # relue, la synthèse redonne le même fichier; chaque chiffre des rapports se recalcule à partir du détail publié
    avant = (dossier / "synthese.json").read_bytes()
    assert etape.relire(protocole, etape5, etape10, etape11, racine) == (synthese, verifies) and verifies > 5 * 3 * 30
    assert (dossier / "synthese.json").read_bytes() == avant
    rapport = json.loads((dossier / "repetition_2.json").read_text())
    rapport["executions"][0]["total_ms"]["p95"] -= 0.5
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    with pytest.raises(etape.Arret, match="le détail publié ne redonne pas le rapport : répétition 2"):
        etape.relire(protocole, etape5, etape10, etape11, racine)


def test_les_parts_et_les_livraisons_d_une_execution_se_tirent_de_son_detail():
    # deux instants complets (1 et 2), un instant à deux images (3) : seules les images des instants complets comptent
    images = [[1, 0, 0.2, 20.0, 20.5], [1, 1, 0.2, 22.0, 22.5], [1, 2, 0.2, 24.0, 24.5],
              [2, 0, 0.2, 21.0, 21.5], [2, 1, 0.2, 23.0, 23.5], [2, 2, 0.2, 25.0, 25.5],
              [3, 0, 0.2, 90.0, 90.5], [3, 1, 0.2, 95.0, 95.5]]
    lignes = [[calcul - 1.0, 5.0, 1.0, 3.0, 0.5, 0.3, calcul - 7.0, 0.8, calcul - 9.5, 0.6, 1] for _, _, _, calcul, _ in images]
    detail = {"images": images, "parts": {"colonnes": COLONNES, "images": lignes}}
    parts = etape.parts_d_une_execution(detail, 3)
    assert parts["images"] == 6 and parts["calcul"] == 22.5 and parts["remise"] == 1.0
    assert parts["moteur"] == 16.0 and parts["autour"] == 5.5 and parts["chaine"] == 21.5
    assert parts["etape1_moteur"] == 3.0 and parts["etape2_moteur"] == 13.0 and "appels_etape2" not in parts
    # sans parts, sans image ou sans instant complet : rien à donner
    assert etape.parts_d_une_execution({"images": images}, 3) is None
    assert etape.parts_d_une_execution({"images": [], "parts": {"colonnes": COLONNES, "images": []}}, 3) is None
    assert etape.parts_d_une_execution({"images": images[6:], "parts": {"colonnes": COLONNES, "images": lignes[6:]}}, 3) is None
    # un détail qui ne porte pas une ligne de parts par image, ou d'autres colonnes, arrête
    for abime in ({"colonnes": COLONNES, "images": lignes[:-1]}, {"colonnes": COLONNES[1:], "images": lignes}):
        with pytest.raises(etape.Arret, match="ne porte pas une ligne de parts par image traitée"):
            etape.parts_d_une_execution({"images": images, "parts": abime}, 3)
    # les livraisons : le décodage des seules images décodées, le retard de toutes, l'écart aux instants complets
    livrees = [[1, 0, 10.0, 0.1], [1, 1, 12.0, 0.3], [1, 2, 14.0, 0.2], [2, 0, 11.0, 0.1], [2, 1, 0.0, 0.1],
               [2, 2, 13.0, 0.6], [3, 0, 16.0, 5.0]]
    livraisons = etape.livraisons_d_une_execution({"livraisons": {"colonnes": list(etape.LIVRAISONS), "images": livrees}}, 3)
    assert (livraisons["livrees"], livraisons["decodees"]) == (7, 6)
    assert livraisons["decodage_ms"]["mediane"] == 12.5 and livraisons["decodage_ms"]["max"] == 16.0
    assert livraisons["retard_ms"]["mediane"] == 0.2 and livraisons["retard_ms"]["max"] == 5.0
    assert livraisons["ecart_ms"]["mesures"] == 2 and livraisons["ecart_ms"]["max"] == 0.5
    assert etape.livraisons_d_une_execution({"images": images}, 3) is None
    with pytest.raises(etape.Arret, match="ne porte pas les livraisons dans les colonnes du protocole"):
        etape.livraisons_d_une_execution({"livraisons": {"colonnes": ["instant", "camera"], "images": livrees}}, 3)


@pytest.mark.parametrize("imitation, lecture", [
    ({}, etape.PLUS_COURT),
    # le budget tient à chaque répétition quand le rejeu décode après le calcul
    ({"calcul": {LU: 21.0}}, etape.TENU),
    # le 95e centile reste juste au-dessus du budget à chaque répétition : pas « tenu »
    ({"calcul": {LU: 21.7}}, etape.PLUS_COURT),
    # décoder après le calcul ne raccourcit rien, ou allonge : pas plus court
    ({"calcul": {LU: 24.0}}, etape.PAS_PLUS_COURT),
    ({"calcul": {LU: 27.0}}, etape.PAS_PLUS_COURT),
    # un verdict changé à une répétition, des images perdues, ou la période dépassée : le flux n'est pas suivi
    ({"calcul": {LU: 21.0}, "verdicts": {(LU, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, etape.NON_SUIVI),
    ({"ecartees": {(LU, 2): 3}}, etape.NON_SUIVI),
    ({"calcul": {LU: 70.0}}, etape.NON_SUIVI),
    # un traitement sans ses 5 répétitions : aucune lecture n'est donnée
    ({"echecs": {(LU, 3)}}, etape.INCOMPLETE),
    ({"echecs": {(REFERENCE, 5)}}, etape.INCOMPLETE),
    # la seule copie n'entre pas dans la grille : son échec, ou un calcul très long, ne change pas la lecture
    ({"echecs": {(SEULE, 2)}}, etape.PLUS_COURT),
    ({"calcul": {SEULE: 30.0}}, etape.PLUS_COURT),
])
def test_chaque_lecture_de_la_grille(protocole, etape11, etape5, etape10, tmp_path, imitation, lecture):
    preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(**imitation))
    synthese, _ = etape.relire(protocole, etape5, etape10, etape11, tmp_path)
    lue = synthese["lecture"]
    # un seul traitement lu : la lecture de l'étape est la sienne
    assert lue["traitements"][LU]["lecture"] == lue["etape"] == lecture and lue["retenus"] == [LU]
    if (SEULE, 2) in imitation.get("echecs", ()):
        # sans la seule copie à une répétition, l'allongement se donne pour les quatre autres
        assert synthese["parts"]["allongement"]["repetitions"] == [1, 3, 4, 5]
        assert synthese["parts"]["retire"]["repetitions"] == [1, 2, 3, 4, 5]


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, monkeypatch):
    assert commande.SOUS_COMMANDES == ("mesurer", "relire", "executer")
    assert set(commande.LECTURES) == set(etape.LECTURES) == LECTURES
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court; les arguments du rejeu sont ceux que « mesurer » passe à « executer »
    assert source.count('ap.add_argument("--') == 2 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    assert source.count("argparse.SUPPRESS") == 2 and "n'exporte rien" in commande.__doc__
    assert commande.__doc__.count("temps réel") == 1 and "n'est pas présentée comme temps réel" in commande.__doc__
    assert "temps réel" not in etape.__doc__ and "Aucun fichier des étapes 10 à 18 n'est réécrit" in " ".join(etape.__doc__.split())
    assert etape.COMMANDE == Path(commande.__file__)
    assert protocole["mesure"]["commande"] == "python scripts/banc_parts_du_calcul.py"
    assert set(commande.FAMILLES) == {etape.CALCUL, *etape.FAMILLES}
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
    assert ("Selon la grille fixée avant la mesure, coreml_int8_processus_320_decodage_decale face à "
            "coreml_int8_processus_320 : plus court, budget dépassé\nLecture de l'étape : plus court, budget dépassé") in sortie
    # à côté, la commande dit le calcul part par part : une copie, trois copies, décodage décalé, puis les deux écarts
    assert "ce que trois copies ajoutent, et ce que le décodage décalé change" in sortie
    lignes = {ligne.split("  ")[1].strip(): ligne for ligne in sortie.splitlines() if " | " in ligne}
    assert lignes["calcul d'une image"].endswith("13.0 à 13.1 | 24.0 à 24.1 | 23.0 à 23.1 | +11.0 | -1.0")
    assert lignes["remise"].endswith("0.0 | 0.9 | 0.9 | +0.9 | 0.0")
    assert len(lignes) == len(commande.FAMILLES) == 4
    assert sortie.strip().endswith(
        "  coreml_int8_processus_320_decodage_decale : décodage d'une image 11.1 à la médiane, retard d'une livraison 0.1 "
        "au 95e centile, écart entre caméras 0.0 au 95e centile")
    assert len(list(etape.dossier_des_mesures(protocole, etape5, tmp_path).glob("repetition_*.json"))) == 5
    # « relire » se lance partout, et dit la même lecture
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert ("  coreml_int8_processus_320_decodage_decale/simultanee   médiane 23.6, 95e centile 23.6, calcul 23.0 à 23.1, "
            "images écartées 0") in sortie
    assert "Lecture de l'étape : plus court, budget dépassé" in sortie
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
    # c'est la commande de cette étape qui se relance : elle seule connaît ses trois exécutions
    assert arguments[:3] == [sys.executable, str(etape.COMMANDE), "executer"]
    assert etape.COMMANDE not in (flux.COMMANDE, copies_du_moteur.COMMANDE, copies_a_320.COMMANDE)
    # le seuil passe sans arrondi, tel que l'étape 12 l'a publié
    assert arguments[3:] == ["--traitement", LU, "--arrivee", "simultanee", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--seuil", "0.44348333333333334", "--sortie",
                             str(tmp_path / "t" / "execution.json"), "--limite", "2"]
    assert float(arguments[arguments.index("--seuil") + 1]) == seuil
    # « executer » rejoue le flux avec le protocole de l'étape et les deux tailles de la chaîne, pour les trois exécutions
    recus = []
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(banc_flux, "rejouer_le_flux", lambda *arguments: recus.append(arguments) or {"traitement": arguments[2]})
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    sortie = tmp_path / "execution.json"
    for traitement in (LU, REFERENCE, SEULE):
        commande.main(["executer", "--traitement", traitement, "--arrivee", "simultanee", "--etape1", "a.mlpackage",
                       "--etape2", "b.mlpackage", "--seuil", "0.44348333333333334", "--sortie", str(sortie), "--limite", "2"])
        assert json.loads(sortie.read_text()) == {"traitement": traitement}
    assert recus == [(fusion, etape5, traitement, "simultanee", "a.mlpackage", "b.mlpackage", seuil, tmp_path, 2, (320, 640))
                     for traitement in (LU, REFERENCE, SEULE)]
    assert os.environ["YOLO_AUTOINSTALL"] == "false"            # la bibliothèque n'installe ni ne remplace rien ici


# ------------------------------------------------------------------ le fil d'une caméra

class FauxTampon:
    def __init__(self):
        self.deposees = []

    def deposer(self, image):
        self.deposees.append((time.perf_counter(), image))


@pytest.mark.parametrize("apres_s", [0.0, 0.05])
def test_le_fil_d_une_camera_ne_decode_apres_la_livraison_que_si_on_le_lui_demande(monkeypatch, apres_s):
    decodes = []
    monkeypatch.setattr(inspecter_en_direct.cv2, "imread", lambda fichier: decodes.append((time.perf_counter(), fichier))
                        or np.zeros((4, 4, 3), dtype=np.uint8))
    # quatre instants, à 10 images par seconde; au troisième, la ligne est arrêtée : la même image est relivrée
    evenements = [(tic, "gauche", fichier, f"passage/{fichier}") for tic, fichier in enumerate(("a.jpg", "b.jpg", "b.jpg", "c.jpg"))]
    tampon, releves, cadence = FauxTampon(), [], 10.0
    depart = time.perf_counter() + 0.05
    fil = FilCamera("gauche", evenements, tampon, depart, cadence, *([apres_s, releves] if apres_s else []))
    fil.start()
    fil.join(5)
    assert not fil.is_alive() and [image.numero for _, image in tampon.deposees] == [0, 1, 2, 3]
    assert [fichier for _, fichier in decodes] == ["a.jpg", "b.jpg", "c.jpg"]       # l'image relivrée n'est pas relue
    livraisons = [instant for instant, _ in tampon.deposees]
    # chaque image est livrée à l'instant prévu, que le décodage attende ou non
    assert all(abs(livraison - (depart + tic / cadence)) < 0.03 for tic, livraison in enumerate(livraisons))
    assert fil.retards == 0
    apres_la_livraison = [decodes[1][0] - livraisons[0], decodes[2][0] - livraisons[2]]
    if apres_s:
        # le décodage de l'image suivante attend après la livraison : il ne tombe plus dans le calcul de la courante
        assert all(ecart >= apres_s - 0.002 for ecart in apres_la_livraison)
        # et le fil relève, pour chaque image livrée : son instant, la durée de son décodage, le retard de sa livraison
        assert [releve[0] for releve in releves] == [0, 1, 2, 3] and all(len(releve) == 3 for releve in releves)
        assert releves[2][1] == 0.0 and all(releve[1] >= 0 for releve in releves)
        assert all(-0.01 <= releve[2] < 30 for releve in releves)
    else:
        # sans autre réglage, le rejeu publié : l'image suivante est décodée aussitôt la courante livrée
        assert all(ecart < 0.025 for ecart in apres_la_livraison) and releves == []
        assert (fil.decodage_apres_s, fil.releves) == (0.0, None)


# ------------------------------------------------------------------ un rejeu avec de vrais processus, sur un jeu d'imitation
IMITATION = "tests.test_parts_du_calcul:ChaineDImitationQuiReleveSesParts"


class ChaineDImitationQuiReleveSesParts(ChaineDImitation):
    """L'imitation des deux modèles, qui rend avec chaque image des parts comme la chaîne qui les relève : la durée
    de son appel, partagée entre les deux étapes."""

    def traiter(self, pixels):
        debut = time.perf_counter()
        resultat = super().traiter(pixels)
        chaine = (time.perf_counter() - debut) * 1000
        appels = [{"preprocess": 0.1 * chaine, "inference": 0.2 * chaine, "postprocess": 0.05 * chaine},
                  {"preprocess": 0.1 * chaine, "inference": 0.3 * chaine, "postprocess": 0.05 * chaine}]
        ms = {"etape1": round(0.4 * chaine, 2), "recadrage": round(0.05 * chaine, 2), "etape2": round(0.5 * chaine, 2)}
        return {**resultat, "ms": {**ms, "parts": etape.parts_d_une_image(chaine, ms, appels)}}


@pytest.mark.parametrize("traitement", [REFERENCE, LU, SEULE])
def test_le_rejeu_rend_les_parts_de_chaque_image_et_ce_qu_il_releve_en_livrant(protocole, etape11, etape5, tmp_path,
                                                                             monkeypatch, traitement):
    from inspection import chemins
    decoupage = fabriquer(tmp_path / "jeu")
    monkeypatch.setattr(chemins, "DONNEES_BRUTES", tmp_path / "jeu")
    monkeypatch.setattr(chemins, "fichier_decoupage", lambda nom: decoupage)
    monkeypatch.setattr(chemins, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    fusion = etape.protocole_du_flux(protocole, etape11)
    # un processus neuf charge l'imitation par son nom, là où le protocole nomme la chaîne qui relève ses parts
    reglage = {**fusion["traitements"][traitement], "parts": IMITATION}
    fusion = {**fusion, "traitements": {**fusion["traitements"], traitement: reglage}}
    brut = banc_flux.rejouer_le_flux(fusion, etape5, traitement, "simultanee", "etape1", "etape2", 0.5, tmp_path / "travail",
                                     None, etape.tailles_du_rejeu(protocole, etape11, traitement))
    compte = brut["images"]
    assert compte["traitees"] == len(brut["par_image"]) == compte["recues"] - compte["immobiles"] and compte["traitees"] > 30
    assert sorted(brut["passages"]) == sorted(PASSAGES["test"]) and {ligne[1] for ligne in brut["par_image"]} == {0, 1, 2}
    assert brut.get("copies") == (None if traitement == SEULE else {"nombre": 3, "dans": "processus"})
    assert brut.get("decodage_apres_periodes") == (0.5 if traitement == LU else None)
    # une ligne de parts par image traitée, dans le même ordre et dans les colonnes du protocole
    assert brut["parts"]["colonnes"] == COLONNES and len(brut["parts"]["images"]) == len(brut["par_image"])
    for (_, _, _, calcul, _), ligne in zip(brut["par_image"], brut["parts"]["images"]):
        part = dict(zip(COLONNES, ligne))
        # la chaîne relevée dans la copie tient dans le calcul relevé par le rejeu : la différence est la remise
        assert 0.9 * ChaineDImitation.DUREE_S * 1000 <= part["chaine"] <= calcul + 0.01 and part["appels_etape2"] == 1
        assert part["etape1_moteur"] == pytest.approx(0.2 * part["chaine"], abs=0.01)
    # une ligne par image livrée : son instant, le rang de sa caméra, son décodage et son retard, dans l'ordre
    livraisons = brut["livraisons"]
    assert len(livraisons) == compte["livrees"] and livraisons == sorted(livraisons)
    assert {ligne[1] for ligne in livraisons} == {0, 1, 2} and all(ligne[2] >= 0 for ligne in livraisons)
    assert sum(ligne[2] > 0 for ligne in livraisons) >= compte["traitees"]
    # le rapport et son détail les gardent; la synthèse d'une exécution s'en tire
    attendus = {cle: "NOK" if "/NOK/" in cle else "OK" for cle in PASSAGES["test"]}
    execution, detail = flux.execution_du_rapport(brut, attendus, flux.budget_ms(etape5), flux.periode_ms(fusion))
    assert execution.get("decodage_apres_periodes") == brut.get("decodage_apres_periodes")
    assert detail["parts"]["colonnes"] == COLONNES and len(detail["parts"]["images"]) == len(detail["images"])
    assert detail["livraisons"]["colonnes"] == list(etape.LIVRAISONS) and len(detail["livraisons"]["images"]) == len(livraisons)
    parts, livrees = etape.parts_d_une_execution(detail, 3), etape.livraisons_d_une_execution(detail, 3)
    assert parts["images"] > 20 and parts["calcul"] >= parts["chaine"] > 0
    if traitement == SEULE:
        assert parts["remise"] < 0.5        # une seule copie est appelée directement, sans remise
    assert livrees["livrees"] == compte["livrees"] and livrees["ecart_ms"]["mesures"] > 5


# ------------------------------------------------------------------ ce que les pages en écriront

A_MESURER = ("*À mesurer : le calcul d'une image part par part avec une copie du moteur par caméra, et la latence de la "
             "livraison au résultat quand le rejeu décode l'image suivante après le calcul.*")
FICHE_A_MESURER = ("*À mesurer : le calcul d'une image part par part avec une copie par caméra, et la latence quand le rejeu "
                   "décode l'image suivante après le calcul.*")
NOMS = {REFERENCE: "Une copie par caméra, décodage pendant le calcul", LU: "Une copie par caméra, décodage après le calcul",
        SEULE: "Une seule copie du moteur"}
GRILLE = "Lecture, selon la grille fixée avant la mesure : "
SUIVI = ("aucune image n'est perdue, les verdicts sont ceux que la référence rend hors ligne et ce 95e centile reste sous "
         "la période d'une caméra (66,7 ms) à chacune des 5 répétitions; il dépasse le budget de 22,2 ms par image à ")


def mesures_des_pages(racine):
    """Les mesures publiées (sans les détections brutes, les détails ni celles de cette étape), copiées dans `racine` :
    les pages s'y remplissent comme dans le dépôt, avec en plus ce que le test y dépose."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "parts_du_calcul"))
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
    texte, fiche = pages.bloc_journal(mesures, "parts_du_calcul"), pages.bloc_avancees(mesures, "etape19")
    assert texte == f"{A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert fiche == f"{FICHE_A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert "parts_du_calcul" in SECTIONS_JOURNAL and pages._av_parts_du_calcul(mesures) is None
    assert pages.COMMANDES_AVANCEES[19] == f"{protocole['mesure']['commande']} mesurer"
    provenance = pages.bloc_provenance(mesures)
    assert "parts_du_calcul/modeles.json" not in provenance         # rien n'est exporté : aucune fiche de modèles
    for numero in range(1, 6):
        fichiers = (f"`resultats/supervised_all/parts_du_calcul/repetition_{numero}.json, "
                    f"resultats/supervised_all/parts_du_calcul/detail_{numero}.json.gz"
                    + (", resultats/supervised_all/parts_du_calcul/synthese.json`" if numero == 5 else "`"))
        assert f"| {fichiers} | {commande_ecrite} | à mesurer |" in provenance
    # des répétitions sans leur synthèse ne suffisent pas : les pages ne changent pas
    preparer(protocole, etape11, etape5, tmp_path / "resultats")
    mesurer(protocole, etape11, etape5, tmp_path / "resultats")
    mesures = mesures_des_pages(tmp_path)
    assert pages.bloc_journal(mesures, "parts_du_calcul") == texte and pages.bloc_avancees(mesures, "etape19") == fiche


def test_une_mesure_s_ecrit_avec_le_calcul_part_par_part(protocole, etape11, etape5, etape10, publie, tmp_path):
    tableau_du_journal = pages.bloc_journal(mesures_des_pages(tmp_path))
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path)
    texte, plage = pages.bloc_journal(mesures, "parts_du_calcul"), pages._flux_plage
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']}, 5 répétitions, toutes avec les mêmes fichiers de "
                            "modèles. Chacune rejoue les 25 passages de test comme le flux de trois caméras qui livrent "
                            "au même instant, une fois avec chaque traitement. De la livraison de l'image au résultat, "
                            "budget de 22,2 ms par image, une image par caméra toutes les 66,7 ms;")
    # la grille : la référence rejouée dans les mêmes répétitions, puis le décodage après le calcul, avec sa lecture;
    # la seule copie n'y entre pas
    assert (f"| {NOMS[REFERENCE]} | 0,3 ms | 24,0 à 24,1 ms | 24,6 ms | 24,6 ms | aucune | 5 sur 5 | suivi | référence |\n"
            f"| **{NOMS[LU]}** | 0,3 ms | 23,0 à 23,1 ms | 23,6 ms | **23,6 ms** | aucune | 5 sur 5 | suivi | plus court, "
            "budget dépassé |\n\n") in texte
    assert f"| {NOMS[SEULE]} |" not in texte and f"| **{NOMS[SEULE]}** |" not in texte
    assert ("Les deux traitements tiennent une copie du moteur par caméra dans trois processus et chargent la chaîne dont "
            "l'étape 1 reçoit 320 px, comme le traitement que l'étape 18 propose : mêmes fichiers, même seuil, mêmes "
            "verdicts hors ligne. Seul change le moment où le rejeu décode le fichier de l'image suivante. Pour la "
            "référence, le fil de chaque caméra le décode aussitôt l'image courante livrée, comme depuis l'étape 11 : "
            "trois décodages tournent pendant que les trois copies calculent. Pour l'autre traitement, il attend une "
            "demi-période après la livraison. Sur une ligne, aucun fichier n'est décodé : ce travail est celui du banc, et "
            "le déplacer ne change rien à l'inspection.") in texte
    assert protocole["traitements"][LU]["decodage_apres_periodes"] == 0.5 and "Rien n'est exporté" not in texte
    # à côté, hors de la grille : le calcul part par part dans les trois exécutions, et les deux écarts
    assert ("**À côté, hors de la grille : le calcul d'une image, part par part.** Dans les trois exécutions, chaque copie "
            "relève elle-même ce que prend chaque part de son calcul; le rejeu relève le calcul entier, de la remise de "
            "l'image à la copie au retour du résultat. Médianes sur les images des instants complets (750 par "
            "répétition), la plus petite et la plus grande valeur des répétitions; les deux dernières colonnes comparent "
            "les médianes d'une même répétition :\n\n"
            "| Part du calcul, médiane | Une seule copie | Trois copies, décodage pendant le calcul | Trois copies, "
            "décodage après le calcul | Ce que trois copies ajoutent | Ce que change le décodage après le calcul |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| **Calcul d'une image** | 13,0 à 13,1 ms | 24,0 à 24,1 ms | 23,0 à 23,1 ms | +11,0 ms | −1,0 ms |\n"
            "| **Appels au moteur**, les deux étapes | 9,3 ms | 19,4 ms | 18,4 ms | +10,1 ms | −1,0 ms |\n"
            "| **Autour des appels**, dans la copie | 3,7 ms | 3,7 ms | 3,7 ms | 0,0 ms | 0,0 ms |\n"
            "| **Remise** de l'image et retour du résultat | 0,0 ms | 0,9 ms | 0,9 ms | +0,9 ms | 0,0 ms |\n"
            "| Chaîne entière, dans la copie | 13,0 à 13,1 ms | 23,1 ms | 22,1 ms | +10,1 ms | −1,0 ms |\n") in texte
    assert "| Étape 1 : appel au moteur | 2,0 ms | 3,0 ms | 3,0 ms | +1,0 ms | 0,0 ms |\n" in texte
    assert "| Étape 2 : appel au moteur | 7,3 ms | 16,4 ms | 15,4 ms | +9,1 ms | −1,0 ms |\n" in texte
    # une ligne par part de la synthèse, dans son ordre
    lignes = texte.split("| Part du calcul, médiane |")[1].split("\n\n")[0].splitlines()[2:]
    assert len(lignes) == len(etape.PARTS) == len(pages.PARTS_DU_CALCUL) == 14
    assert [part for part, _ in pages.PARTS_DU_CALCUL] == list(etape.PARTS) == synthese["parts"]["parts"]
    # ce que chaque famille couvre, et ce que ces chiffres ne permettent pas de lire
    assert ("Les appels au moteur sont ce que la bibliothèque relève pour l'inférence de chaque appel : l'image remise à "
            "Core ML et ses sorties reprises. Ce qui les entoure est le reste de la chaîne dans la copie : la préparation "
            "de l'image, la suite de chaque appel, le recadrage et ce que la bibliothèque fait autour. La remise est le "
            "calcul relevé par le rejeu moins la chaîne relevée dans la copie : le dépôt de l'image dans la mémoire "
            "partagée, sa prise par le processus de la copie et le retour du résultat; une seule copie est appelée "
            "directement, sans remise. Les médianes des parts ne s'additionnent pas exactement, et aucune règle ne se lit "
            "sur ces chiffres.") in texte
    # la seule copie, puis ce que le rejeu a relevé en livrant
    assert ("La seule copie, rejouée à côté dans les mêmes répétitions, donne un total de 26,6 à 26,7 ms à la médiane et "
            "de 39,6 à 39,7 ms au 95e centile, sans image écartée, et rend les verdicts hors ligne à 5 sur 5 répétitions. "
            "Le rejeu décode une image en 12,6 ms à la médiane (12,7 ms au 95e centile) quand il décode pendant le "
            "calcul, et en 11,1 ms (11,2 ms) quand il décode après. Retard d'une livraison sur l'instant prévu, au 95e "
            "centile : 0,1 ms, puis 0,1 ms; avec une seule copie, 0,1 ms. Temps entre la première et la dernière "
            "livraison d'un même instant, au 95e centile : 0,0 ms, puis 0,0 ms.") in texte
    assert (f"{NOMS[REFERENCE]} : première servie, 24,6 ms; deuxième, 24,6 ms; troisième, 24,6 ms. {NOMS[LU]} : première "
            "servie, 23,6 ms; deuxième, 23,6 ms; troisième, 23,6 ms.") in texte
    # le rappel de l'étape 18 vient de sa synthèse publiée, pas de cette mesure
    c18 = synthese_publiee(publie, protocole["etape_18"])["combinaisons"][f"{REFERENCE}/simultanee"]
    assert ("À l'étape 18, le même traitement que la référence donnait "
            f"{plage(c18['total']['p95'])} au 95e centile du total et {plage(c18['total']['mediane'])} à la médiane, pour "
            f"un calcul de {plage(c18['calcul']['mediane'])} à la médiane.") in texte
    assert "À l'étape 17, " not in texte and "À l'étape 12, " not in texte
    assert ("Aux instants complets, ceux dont les 3 caméras ont une image traitée (250 instants sur 300), le total est de "
            f"24,6 ms à la médiane et de 24,6 ms au 95e centile pour la référence. {NOMS[LU]} : 23,6 ms et 23,6 ms; sur ces "
            "seules images, ses 5 95e centiles sont tous sous les 5 de la référence.") in texte
    assert (texte.index("| **Une copie par caméra, décodage après") < texte.index("**À côté, hors de la grille : le calcul")
            < texte.index("La seule copie, rejouée à côté") < texte.index("À l'étape 18, ") < texte.index(GRILLE))
    assert texte.endswith(
        f"{GRILLE}**plus court quand le rejeu décode après le calcul, budget dépassé**. {NOMS[LU]} : **plus court, budget "
        "dépassé**, les 5 95e centiles du total (23,6 ms) sont tous sous les 5 de la référence (24,6 ms), mesurés dans les "
        f"mêmes répétitions; {SUIVI}chacune des 5 répétitions.")
    # la fiche du README : la référence, le traitement avec sa lecture, le calcul part par part, puis la lecture de l'étape
    fiche = pages.bloc_avancees(mesures, "etape19")
    assert fiche.endswith(
        "**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 "
        f"ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. {NOMS[REFERENCE]} : 24,6 ms, "
        f"puis 24,6 ms. {NOMS[LU]} : 23,6 ms, puis 23,6 ms (**plus court, budget dépassé**). Aucune image perdue. Aux "
        "instants où les 3 caméras ont livré une image, hors de la grille, 95e centile : 24,6 ms pour la référence, puis "
        "23,6 ms. Hors de la grille aussi, le calcul d'une image à ces instants, à la médiane : 13,0 à 13,1 ms avec une "
        "seule copie, 24,0 à 24,1 ms avec trois. Ce que trois copies ajoutent : +10,1 ms dans les appels au moteur, 0,0 ms "
        "autour des appels, +0,9 ms pour la remise entre processus. "
        f"{GRILLE}**plus court quand le rejeu décode après le calcul, budget dépassé**.")
    assert "temps réel" not in texte + fiche
    # le tableau du journal ne change pas dans cette étape
    assert pages.bloc_journal(mesures) == tableau_du_journal


def test_un_ecart_s_ecrit_avec_son_signe():
    ecart = pages._parts_ecart
    assert ecart([3.94, 4.21]) == "+3,9 à +4,2 ms" and ecart([-0.84, -0.61]) == "−0,8 à −0,6 ms"
    assert ecart([-0.2, 0.31]) == "−0,2 à +0,3 ms" and ecart([11.0] * 5) == "+11,0 ms"
    # un écart qui s'écrit zéro n'a pas de signe, d'un côté comme de l'autre
    assert ecart([0.04, -0.04, 0.0]) == "0,0 ms" and ecart([-0.04, 0.12]) == "0,0 à +0,1 ms"
    assert ecart([]) == "non mesuré"


def test_sans_la_seule_copie_les_pages_ne_donnent_pas_le_calcul_part_par_part(protocole, etape11, etape5, etape10, tmp_path):
    # la seule copie échoue à une répétition : le tableau se donne sur les quatre autres, et l'échec est dit
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path / "une", echecs={(SEULE, 2)})
    texte = pages.bloc_journal(mesures, "parts_du_calcul")
    assert synthese["lecture"]["etape"] == etape.PLUS_COURT and "| **Calcul d'une image** | 13,0 à 13,1 ms |" in texte
    assert ("rend les verdicts hors ligne à 4 sur 4 répétitions. Elle a échoué à 1 répétition, publiée avec son "
            "échec.") in texte
    assert pages._av_parts_du_calcul(mesures)["parts"]["une_copie"]["calcul"] == [13.01, 13.03, 13.04, 13.05]
    # elle échoue partout : la grille se lit quand même, sans le tableau des parts ni son panneau dans la figure
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path / "toutes",
                                echecs={(SEULE, rang) for rang in range(1, 6)})
    texte, fiche = pages.bloc_journal(mesures, "parts_du_calcul"), pages.bloc_avancees(mesures, "etape19")
    assert synthese["lecture"]["etape"] == etape.PLUS_COURT and "parts" not in synthese
    assert "Part du calcul, médiane" not in texte and "Hors de la grille aussi" not in fiche
    assert ("La seule copie du moteur, rejouée à côté, a échoué à 5 sur 5 répétitions, publiées avec leur échec. Le "
            "calcul d'une image part par part, relevé à côté, n'est pas donné : il lui faut les trois exécutions.") in texte
    assert texte.endswith(f"{SUIVI}chacune des 5 répétitions.") and "parts" not in pages._av_parts_du_calcul(mesures)


@pytest.mark.parametrize("imitation, lecture, phrase, etat", [
    ({"calcul": {LU: 21.0}}, etape.TENU,
     "**tenu**, le 95e centile du total (21,6 ms) reste dans le budget de 22,2 ms à chacune des 5 répétitions, aucune image "
     "n'est perdue et les verdicts sont ceux que la référence rend hors ligne; la référence, dans les mêmes répétitions : "
     "24,6 ms.", pages.BON),
    # juste au-dessus du budget : la page ne dit pas « tenu »
    ({"calcul": {LU: 21.7}}, etape.PLUS_COURT,
     "**plus court, budget dépassé**, les 5 95e centiles du total (22,3 ms) sont tous sous les 5 de la référence (24,6 ms), "
     f"mesurés dans les mêmes répétitions; {SUIVI}chacune des 5 répétitions.", pages.ATTENTION),
    ({"calcul": {LU: 24.0}}, etape.PAS_PLUS_COURT,
     "**pas plus court**, les 5 95e centiles du total (24,6 ms) ne sont pas tous sous les 5 de la référence (24,6 ms), "
     f"mesurés dans les mêmes répétitions et lus à 0,1 ms; {SUIVI}chacune des 5 répétitions.", pages.CRITIQUE),
    # un verdict changé : le traitement n'est pas suivi, et la page dit sa durée sans la donner pour un gain
    ({"calcul": {LU: 21.0}, "verdicts": {(LU, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, etape.NON_SUIVI,
     "**non suivi**, les verdicts ne sont pas ceux que la référence rend hors ligne à 1 sur 5 répétitions; son 95e centile "
     "du total est de 21,6 ms, contre 24,6 ms.", pages.CRITIQUE),
    ({"ecartees": {(LU, 2): 3}}, etape.NON_SUIVI,
     "**non suivi**, des images sont perdues à 1 sur 5 répétitions; son 95e centile du total est de 23,6 ms, contre 24,6 "
     "ms.", pages.CRITIQUE),
    ({"calcul": {LU: 70.0}}, etape.NON_SUIVI,
     "**non suivi**, le 95e centile du total (70,6 ms) dépasse la période d'une caméra (66,7 ms) à 5 sur 5 répétitions; "
     "son 95e centile du total est de 70,6 ms, contre 24,6 ms.", pages.CRITIQUE),
    ({"echecs": {(LU, 3)}}, etape.INCOMPLETE,
     "**incomplète**, 4 sur 5 répétitions sont mesurées pour ce traitement et 5 sur 5 pour la référence : la grille ne se "
     "lit pas.", None),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocole, etape11, etape5, etape10, tmp_path, imitation, lecture, phrase,
                                                  etat):
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, **imitation)
    assert synthese["lecture"]["etape"] == lecture
    texte, fiche = pages.bloc_journal(mesures, "parts_du_calcul"), pages.bloc_avancees(mesures, "etape19")
    libelle = pages.ETAPE_19["libelles"][lecture]
    assert texte.endswith(f"{GRILLE}**{libelle}**. {NOMS[LU]} : {phrase}"), texte[-900:]
    faits = pages._av_parts_du_calcul(mesures)
    assert set(pages.ETAPE_19["libelles"]) == set(pages.ETAPE_18["libelles"]) == set(etape.LECTURES)
    assert pages.ETAPE_19["noms"] == NOMS and pages.PLUSIEURS[19] is pages.ETAPE_19
    # « tenu » ne s'écrit que pour la lecture « tenu »
    assert ("budget tenu" in libelle) == (lecture == etape.TENU) and ("**tenu**" in texte) == (lecture == etape.TENU)
    # quelle que soit la lecture, le calcul part par part reste donné à côté, tel qu'il est mesuré
    assert "**À côté, hors de la grille : le calcul d'une image, part par part.**" in texte
    assert "| **Calcul d'une image** | 13,0 à 13,1 ms | 24,0 à 24,1 ms |" in texte
    if lecture == etape.INCOMPLETE:
        # une lecture incomplète ne donne ni fiche ni figure : l'étape reste « à mesurer » dans le README
        assert faits is None and fiche.startswith(FICHE_A_MESURER)
        assert ("Exécutions qui ont échoué, publiées avec leur échec : une copie par caméra, décodage après le calcul (1 "
                "échec).") in texte
        return
    assert (faits["etat"], faits["lecture"]) == (etat, libelle) and fiche.endswith(f"{GRILLE}**{libelle}**.")
    perdues = sum((imitation.get("ecartees") or {}).values())
    assert (f" {perdues} images perdues." if perdues else " Aucune image perdue.") in fiche
    # la fiche donne ce que trois copies ajoutent, qui ne dépend pas de la lecture
    assert "Ce que trois copies ajoutent : +10,1 ms dans les appels au moteur" in fiche
    if "verdicts" in imitation:
        # le passage dont le verdict change est compté, et la fiche le dit à côté de la durée
        assert ("Passages où le verdict du flux est celui que la référence rend hors ligne, selon la répétition : une copie "
                "par caméra, décodage après le calcul, 24 à 25 sur 25.") in texte
        assert "ms (**non suivi**, verdicts changés)." in fiche
        assert [t["memes_verdicts"] for t in faits["traitements"]] == [4]


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(protocole, etape11, etape5, etape10, tmp_path):
    from scripts import tracer_journal
    _, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, calcul={LU: 21.0})
    faits = json.loads(json.dumps(pages._av_parts_du_calcul(mesures)))
    assert {cle: faits[cle] for cle in ("etat", "lecture", "nom", "repetitions", "budget", "cameras")} == {
        "etat": pages.BON, "lecture": "budget tenu quand le rejeu décode après le calcul", "nom": "Core ML INT8",
        "repetitions": 5, "budget": 22.2, "cameras": 3}
    assert faits["reference"]["titre"] == NOMS[REFERENCE] and [t["titre"] for t in faits["traitements"]] == [NOMS[LU]]
    assert [(t["lecture"], t["etat"], t["plus_court"]) for t in faits["traitements"]] == [("tenu", pages.BON, True)]
    for nom, chiffres in ((REFERENCE, faits["reference"]), (LU, faits["traitements"][0])):
        valeurs = [attendu(nom, rang, {LU: 21.0}) for rang in range(1, 6)]
        assert chiffres["p95"] == chiffres["complets_p95"] == valeurs
    # le panneau du calcul part par part : les trois exécutions, le calcul et ses trois familles, et les deux écarts
    parts = faits["parts"]
    assert set(parts) == {"une_copie", "reference", "decale", "allongement", "retire"}
    assert all(set(valeurs) == {"calcul", "moteur", "autour", "remise"} for valeurs in parts.values())
    assert parts["une_copie"]["calcul"] == [round(13.0 + 0.01 * rang, 2) for rang in range(1, 6)]
    assert parts["allongement"]["moteur"] == [10.1] * 5 and parts["retire"]["calcul"] == [3.0] * 5
    assert [part for part, _ in tracer_journal.PARTS_DE_LA_FIGURE] == list(etape.FAMILLES)
    tailles = {}
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape19"](faits, theme).enregistrer(tmp_path, "etape19", theme)
        tailles[theme] = fichier.stat().st_size
        assert tailles[theme] > 10_000
        # sans les parts, la figure reste celle des étapes à plusieurs traitements, plus petite
        sans = {cle: valeur for cle, valeur in faits.items() if cle != "parts"}
        court = tmp_path / tracer_journal.FIGURES["etape19"](sans, theme).enregistrer(tmp_path, "etape19_sans", theme)
        assert 10_000 < court.stat().st_size < tailles[theme]
    assert pages.TITRES_AVANCEES[19] == "Ce qui s'allonge avec trois copies" and 19 in pages.GRILLE_AVANT_LA_MESURE
    assert pages.FAITS_AVANCEES[19] is pages._av_parts_du_calcul and pages.TEXTES_AVANCEES[19] is pages._av_texte_19
    assert set(tracer_journal.FIGURES) == {"bilan", *(f"etape{numero}" for numero in pages.FAITS_AVANCEES)}


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape11, etape18, etape5, publie):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    lisezmoi = (RACINE / "README.md").read_text()
    dossier = etape.dossier_des_mesures(protocole, etape5)
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    fiche = lisezmoi.split(TITRE)[1].split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    assert f"(../configs/{PROTOCOLE.name})" in journal and "<!-- debut:avancees etape19 -->" in fiche
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal parts_du_calcul -->" in suite) == (not mesuree) == (19 not in ETAPES_JOURNAL)
    assert journal.count("<!-- debut:journal parts_du_calcul -->") == 1
    if not mesuree:
        assert "L'étape 19 est déclarée" in suite and A_MESURER in suite and f"`{mesure['commande']} mesurer`" in suite
        assert FICHE_A_MESURER in fiche and "(docs/amelioration_continue.md#la-suite)" in fiche
        # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
        # les trois exécutions citées sont celles du protocole
        fusion = etape.protocole_du_flux(protocole, etape11)["traitements"]
        assert protocole["etape_18"]["traitement"] == REFERENCE == etape18["traitements"]["lus"][0]
        assert [fusion[nom].get("copies") for nom in (REFERENCE, LU, SEULE)] == ["processus", "processus", None]
        assert {fusion[nom]["chaine"] for nom in (REFERENCE, LU, SEULE)} == {CHAINE}
        assert ("Elle rejoue le même flux de trois façons, avec les mêmes fichiers de modèles et la chaîne dont l'étape 1 "
                "reçoit 320 px : le traitement que l'étape 18 propose, une copie par caméra dans trois processus, qui sert "
                "de référence; le même traitement, le rejeu décodant l'image suivante après le calcul; et une seule copie, "
                "à côté.") in suite
        assert fusion[LU] == {**fusion[REFERENCE], "decodage_apres_periodes": 0.5}
        assert ("Dans le traitement que la grille lit, ce décodage attend une demi-période après la livraison : rien "
                "d'autre ne change, et l'inspection reste la même.") in suite
        assert "un traitement décode après le calcul, sans rien changer à l'inspection." in " ".join(fiche.split())
        # ce que chaque copie relève : les trois durées de la bibliothèque pour chacun des deux appels, et trois familles
        assert set(etape.DE_LA_BIBLIOTHEQUE) == {"preparation", "moteur", "suite"} and len(etape.FAMILLES) == 3
        assert all(f"etape{numero}_{cle}" in COLONNES for numero in (1, 2) for cle in etape.DE_LA_BIBLIOTHEQUE)
        assert ("pour chacun des deux appels aux modèles, la préparation de l'image, l'appel au moteur et la suite, telles "
                "que la bibliothèque les relève elle-même, puis le recadrage et la chaîne entière. Trois familles s'en "
                "tirent, dont la somme redonne le calcul d'une image : les appels au moteur, ce qui les entoure dans la "
                "copie, et la remise de l'image d'un processus à l'autre.") in suite
        assert "La chaîne qui relève ses parts fait les mêmes appels que la chaîne publiée, avec les mêmes arguments." in suite
        # l'habitude du banc : le fil publié décode l'image suivante aussitôt la courante livrée
        assert "décode chaque image en avance" in FilCamera.__doc__
        assert ("le fil de chaque caméra décode le fichier de l'image suivante aussitôt la courante livrée, donc pendant "
                "que les copies calculent. Sur une ligne, aucun fichier n'est décodé.") in suite
        ordre = protocole["ordre"]["repetitions"]
        assert protocole["repetitions"]["nombre"] == 5 and all(b == a[1:] + a[:1] for a, b in zip(ordre, ordre[1:]))
        assert ("Cinq répétitions rejouent les trois exécutions, dans un ordre qui tourne d'une répétition à "
                "l'autre.") in suite
        assert protocole["lecture"]["conditions"] == etape18["lecture"]["conditions"]
        assert ("La grille est celle des étapes 15 à 18, lue sur le 95e centile du total pour le décodage après le "
                "calcul, face à la référence") in suite
        assert "Aucune règle ne se lit sur ces chiffres" in suite and "Rien ne garantit le budget." in fiche
        # ce qui est connu d'avance se retrouve dans les mesures publiées des étapes 12, 17 et 18
        connu = connu_d_avance(etape18, publie)
        seules, completes, legere = connu["seules"], connu["completes"], connu["legere"]["calcul"]["mediane"]
        assert max(seules) < min(completes) and max(seules) - min(legere) < min(completes) - max(seules)
        assert min(connu["premieres"]) > max(connu["troisiemes"]) and max(connu["ecarts"]) < connu["depassement"][0]
        assert ("dans les mesures publiées, le calcul d'une image s'allonge surtout lorsque les copies travaillent en même "
                "temps, et, avec une seule copie, l'image servie pendant que le rejeu décode est calculée un peu plus "
                "lentement que celle qui est servie après; l'arithmétique n'annonce pas que le budget sera tenu, et ne "
                "l'écarte pas.") in suite
        assert min(connu["reference"]["calcul"]["mediane"]) > max(legere)
        assert ("Avec une copie du moteur par caméra, le calcul d'une image prend plus de temps qu'avec une seule "
                "copie.") in fiche
        # ce que la mesure ne dira pas, et ce qu'elle ne changera pas
        assert "ce qui se passe à l'intérieur d'un appel au moteur" in suite
        assert "Décaler le décodage ne rend pas le rejeu pareil à une ligne" in suite
        assert ("les mesures des étapes 11 à 18 ne seront pas réécrites, et le rejeu qui décode après le calcul sera "
                "proposé pour les prochaines mesures, sans être adopté") in suite
        assert "Le tableau ne change pas dans cette étape" in suite
    assert "temps réel" not in suite and "temps réel" not in fiche
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == protocole["repetitions"]["nombre"]
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()


# ------------------------------------------------------------------ la mesure publiée, et ce que le journal en écrit

def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape11, etape18, etape5, etape10, publie):
    mesure, dossier = protocole["mesure"], etape.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 19 pas encore mesurée")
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
        # les trois exécutions chargent les deux fichiers de la même chaîne : l'étape 1 à 320 px, l'étape 2 de l'étape 10
        assert rapport["modeles"] == {moteur: {e: modele["sha256"] for e, modele in etapes.items()}
                                      for moteur, etapes in lus["fiche"]["modeles"].items()}
        assert [f"{execution['traitement']}/{execution['arrivee']}" for execution in rapport["executions"]] \
            == rapport["ordre"]
        for execution, publiee in zip(rapport["executions"], detail["executions"], strict=True):
            assert execution["moteur"] == MOTEUR and execution["seuil"] == lus["seuils"][MOTEUR]
            assert execution.get("copies") == ({"nombre": 3, "dans": "processus"}
                                               if execution["traitement"] != SEULE else None)
            # le détail porte une ligne de parts par image traitée et une livraison par image livrée
            assert publiee["traitement"] == execution["traitement"] and publiee["parts"]["colonnes"] == COLONNES
            assert len(publiee["parts"]["images"]) == len(publiee["images"]) == execution["images"]["traitees"]
            assert publiee["livraisons"]["colonnes"] == list(etape.LIVRAISONS)
            assert len(publiee["livraisons"]["images"]) == execution["images"]["livrees"]
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *fusion["etat_de_la_machine"]["releves"]}
        assert "/Users/" not in json.dumps(rapport)
    attendue = etape.synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                              synthese_publiee(publie, protocole["etape_18"]), [detail for _, detail in publies])
    assert json.loads((dossier / mesure["synthese"]).read_text()) == attendue


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etape11, etape18,
                                                                                           etape5, publie):
    """« Planifier », « Réaliser », « Agir », « La suite » et la fiche du README sont écrits à la main, sans durée
    mesurée : chaque constat qu'ils donnent se relit ici dans la synthèse, les rapports et le détail publiés."""
    import inspect
    import statistics

    from inspection.un_seul_appel import COMPLETS, INCOMPLETS
    mesure, dossier = protocole["mesure"], etape.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 19 pas encore mesurée")
    s = json.loads((dossier / mesure["synthese"]).read_text())
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count('<a id="{0}" name="{0}"></a>'.format(ETAPES_JOURNAL[19])) == 1
    section = journal.split(TITRE)[1].split("\n## ")[0].split('\n<a id="')[0]
    planifier = section.split("**Planifier.**")[1].split("**Réaliser.**")[0]
    realiser = section.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = section.split("<!-- debut:journal parts_du_calcul -->")[1].split("<!-- fin:journal -->")[0]
    agir = section.split("**Agir.**")[1].split("\nCommits : ")[0]
    commits = section.split("\nCommits : ")[1].split(". Détail")[0]
    suite = journal[journal.index("## La suite"):]
    fiche = (RACINE / "README.md").read_text().split(TITRE)[1]
    fiche = fiche.split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    question, decision = fiche.split("**La question.**")[1].split("<!--")[0], fiche.split("**La décision.**")[1]
    regles = a_plat(PROTOCOLE.read_text())
    prevues, budget, periode = s["repetitions_prevues"], s["budget_ms_par_image"], s["periode_ms"]
    ref, lu, seule = (s["combinaisons"][f"{nom}/{s['lecture']['arrivee']}"] for nom in (REFERENCE, LU, SEULE))
    fusion = etape.protocole_du_flux(protocole, etape11)
    publies = flux.rapports_publies(fusion, etape5)
    details = [detail for _, detail in publies]
    s18 = synthese_publiee(publie, protocole["etape_18"])

    def execution(detail, traitement):
        return next(e for e in detail["executions"] if e["traitement"] == traitement)

    def pieces(detail, traitement):
        return {tuple(p["sources"]): (p["verdict"], p["score"]) for p in execution(detail, traitement)["pieces"]}

    def lues(valeurs):                                                          # les durées se lisent à 0,1 ms
        return [round(x, 1) for x in valeurs]

    def chacune(condition, *series):
        return all(condition(*valeurs) for valeurs in zip(*series, strict=True))

    # ---- la lecture, telle quelle : la grille lit le traitement dont le rejeu décode après le calcul
    libelle = "budget tenu quand le rejeu décode après le calcul"
    assert s["lecture"]["etape"] == etape.TENU and s["lecture"]["retenus"] == [LU]
    assert s["lecture"]["traitements"][LU] == {"plus_court": True, "lecture": etape.TENU}
    assert agir.strip().startswith("Budget tenu quand le rejeu décode après le calcul.")
    assert f"**{libelle}**" in verifier and f"**{libelle}**" in fiche
    assert lu["conditions"]["budget_par_image"] == prevues and max(lues(lu["total"]["p95"])) <= budget
    assert "le 95e centile du total reste dans le budget à chacune des cinq répétitions" in agir
    assert all(1.5 < budget - p95 < 2.0 for p95 in lu["total"]["p95"])
    assert all(2.0 < p95 - budget < 3.0 for p95 in ref["total"]["p95"]) and ref["conditions"]["budget_par_image"] == 0
    assert ("il passe sous le budget d'un peu moins de deux millisecondes, là où la référence, rejouée dans les mêmes "
            "répétitions, le dépasse de deux millisecondes et demie environ") in agir
    assert chacune(lambda a, b: 3.5 < b - a < 4.5 and 0.15 < (b - a) / b < 0.19, lu["total"]["p95"], ref["total"]["p95"])
    assert ("L'écart entre les deux est de quatre millisecondes environ à chaque répétition, un sixième environ du 95e "
            "centile de la référence") in agir
    # ---- la chaîne n'a pas changé : seul le moment du décodage sépare les deux traitements, mêmes verdicts et scores
    assert fusion["traitements"][LU] == {**fusion["traitements"][REFERENCE], "decodage_apres_periodes": 0.5}
    assert "decodage_apres_periodes" not in fusion["traitements"][SEULE]
    assert lu["moteur"] == ref["moteur"] == seule["moteur"] == MOTEUR and s["memes_modeles"] is True
    assert lu["copies"] == ref["copies"] == {"nombre": 3, "dans": "processus"} and seule["copies"]["nombre"] == 1
    for detail in details:
        rendus = {nom: pieces(detail, nom) for nom in (REFERENCE, LU, SEULE)}
        assert rendus[REFERENCE] == rendus[LU] == rendus[SEULE] and len(rendus[LU]) == s["passages"] == 25
    assert "la chaîne n'est pas devenue plus rapide" in agir and "La chaîne n'est pas plus rapide" in decision
    assert ("Les fichiers de modèles, le code de l'inspection, le seuil et les copies sont les mêmes dans les deux "
            "traitements, et ils rendent pour chaque pièce le même verdict et le même score") in agir
    assert inspect.signature(FilCamera).parameters["decodage_apres_s"].default == 0.0
    assert "décode chaque image en avance" in FilCamera.__doc__ and "aussitôt la courante livrée" in FilCamera.__doc__
    assert ("depuis l'étape 11, le fil de chaque caméra décodait le fichier de l'image suivante pendant que la chaîne "
            "calculait, et ce travail, qu'une ligne n'a pas, allongeait le calcul") in agir
    assert "une part de l'allongement venait du banc" in regles and "une part de l'allongement venait du banc" in decision
    # ---- le flux est suivi; à la médiane, par image et par rang de service
    for copie in (ref, lu):
        conditions = copie["conditions"]
        assert copie["mesurees"] == prevues and copie["echecs"] == 0
        assert conditions["aucune_image_perdue"] == conditions["memes_verdicts"] == prevues
        assert conditions["avant_l_image_suivante"] == prevues
    assert (ref["lecture"], lu["lecture"]) == (flux.SUIVI, etape.TENU)
    assert ("Le flux est suivi avec les deux traitements : aucune image n'est perdue, et pour chaque pièce le verdict "
            "est celui que la chaîne rend hors ligne") in agir
    assert chacune(lambda a, b: 3.0 < b - a < 3.6, lu["total"]["mediane"], ref["total"]["mediane"])
    assert chacune(lambda dedans, traitees: dedans / traitees > 0.98, lu["images_sous_le_budget"], lu["images"]["traitees"])
    assert chacune(lambda dedans, traitees: 0.80 < dedans / traitees < 0.86,
                   ref["images_sous_le_budget"], ref["images"]["traitees"])
    assert ("À la médiane, le total baisse d'un peu plus de trois millisecondes à chaque répétition; plus de "
            "quatre-vingt-dix-huit images sur cent sortent dans le budget, là où un peu plus de huit sur dix y "
            "sortaient") in agir
    rangs = lu["total_par_rang_de_service"]
    assert chacune(lambda un, deux, trois: un < deux < trois < budget - 3.5, rangs["1"], rangs["2"], rangs["3"])
    assert min(lues(ref["total_par_rang_de_service"]["3"])) > max(lues(rangs["3"]))
    assert ("la troisième image servie d'un instant, la plus lente des trois, sort elle-même dans le budget à la "
            "médiane, avec plus de trois millisecondes et demie de marge") in agir
    # ---- le constat à côté dit la même chose que la grille; la référence retrouve l'étape 18, mesurée le matin
    assert s["instants_complets"]["plus_court"] == {LU: True}
    complets = {nom: copie["instants"][COMPLETS]["total"]["p95"] for nom, copie in ((REFERENCE, ref), (LU, lu))}
    assert max(lues(complets[LU])) <= budget and max(complets[LU]) < min(complets[REFERENCE])
    assert ("sur les seuls instants complets, les cinq 95e centiles sont tous sous ceux de la référence, et tous dans "
            "le budget") in agir
    rappel = s["etape_18"]
    assert rappel["traitement"] == REFERENCE == protocole["etape_18"]["traitement"]
    s18_ref = s18["combinaisons"][f"{REFERENCE}/{s['lecture']['arrivee']}"]
    for duree in ("mediane", "p95"):
        assert (rappel["total"][duree]["min"], rappel["total"][duree]["max"]) == (min(s18_ref["total"][duree]),
                                                                                  max(s18_ref["total"][duree]))
        assert max(ref["total"][duree]) - rappel["total"][duree]["min"] < 0.5
        assert rappel["total"][duree]["max"] - min(ref["total"][duree]) < 0.5
    jours = {meta["date"][:10] for meta in s["meta"]["repetitions"].values()}
    assert jours == {meta["date"][:10] for meta in s18["meta"]["repetitions"].values()} and len(jours) == 1
    assert max(meta["date"][11:] for meta in s18["meta"]["repetitions"].values()) < "12:00"
    assert min(meta["date"][11:] for meta in s["meta"]["repetitions"].values()) > "18:00"
    assert s["materiel"] == s18["materiel"]
    assert ("La référence retrouve à moins d'une demi-milliseconde la médiane et le 95e centile que l'étape 18 a "
            "publiés pour le même traitement, le matin du même jour") in agir
    # ---- où l'allongement se loge : ce que trois copies ajoutent, et ce que le décodage décalé retire
    parts = s["parts"]
    assert (parts["une_copie"], parts["reference"], parts["decale"]) == (SEULE, REFERENCE, LU)
    ajoute, retire = parts["allongement"], parts["retire"]
    assert all(4.2 < x < 4.8 for x in ajoute["calcul"])
    assert all(1.6 < x < 2.3 for x in ajoute["moteur"] + ajoute["autour"]) and all(x < 0.5 for x in ajoute["remise"])
    assert chacune(lambda moteur, autour, remise: autour + remise > moteur and autour > remise,
                   ajoute["moteur"], ajoute["autour"], ajoute["remise"])
    assert ("ajoutent quatre millisecondes et demie environ au calcul d'une image, face à une seule copie rejouée dans "
            "les mêmes répétitions. Les appels au moteur et ce qui les entoure en prennent chacun deux millisecondes "
            "environ; la remise de l'image d'un processus à l'autre, moins d'une demi-milliseconde") in agir
    assert ("L'allongement n'est donc pas d'abord dans le moteur : plus de la moitié est hors des appels, dans la "
            "remise et surtout dans le travail du processeur autour d'eux") in agir
    assert all(2.8 < x < 3.3 for x in retire["calcul"])
    assert chacune(lambda r, a: 0.6 < r / a < 0.75, retire["calcul"], ajoute["calcul"])
    assert all(1.3 < x < 1.7 for x in retire["moteur"] + retire["autour"]) and all(x < 0.1 for x in retire["remise"])
    assert ("Décaler le décodage retire trois millisecondes environ au calcul, les deux tiers environ de ce que trois "
            "copies ajoutaient : une milliseconde et demie environ aux appels au moteur, autant à ce qui les entoure, "
            "et presque rien à la remise") in agir
    assert chacune(lambda a, r: 1.2 < a - r < 1.7, ajoute["calcul"], retire["calcul"])
    assert ("Il reste une milliseconde et demie environ entre trois copies dont le rejeu décode après le calcul et une "
            "seule copie") in agir
    assert "la seule copie a été rejouée avec le décodage pendant le calcul, comme le protocole le fixait" in agir
    assert chacune(lambda pendant, apres: 2.7 < pendant - apres < 3.6, ref["livraisons"]["decodage"]["mediane"],
                   lu["livraisons"]["decodage"]["mediane"])
    assert ("le décodage d'une image prend lui-même trois millisecondes de plus environ, à la médiane, quand il tombe "
            "pendant le calcul") in agir
    assert all(x < 0.5 for x in ref["parts"]["remise"] + lu["parts"]["remise"])
    assert ("donner à chaque copie l'image de sa caméra sans passer par un autre processus, que l'étape 18 laissait "
            "ouverte, ne pourrait retirer que cette remise") in agir
    assert "La remise de l'image d'un processus à l'autre, elle, prend trop peu" in suite
    # ---- hors de ce que le protocole fixait : le recadrage, la plus grosse part autour des appels
    autres = ("etape1_preparation", "etape1_suite", "etape2_preparation", "etape2_suite")
    for copie in (seule, ref, lu):
        assert all(recadrage > sum(reste) for recadrage, *reste in
                   zip(copie["parts"]["recadrage"], *(copie["parts"][part] for part in autres), strict=True))
    assert chacune(lambda recadrage, calcul, etape1: 0.28 < recadrage / calcul < 0.34 and recadrage > etape1,
                   seule["parts"]["recadrage"], seule["parts"]["calcul"], seule["parts"]["etape1"])
    assert ("Autour des appels, la plus grosse part est le recadrage, qui réduit à la taille de l'étape 2 un carré "
            "pris dans l'image d'origine : avec une seule copie, il prend à la médiane près du tiers du calcul d'une "
            "image, plus que l'appel entier de l'étape 1") in agir

    def par_camera(publiee, colonne):
        rang, series = COLONNES.index(colonne), {}
        for image, ligne in zip(publiee["images"], publiee["parts"]["images"], strict=True):
            series.setdefault(image[1], []).append(ligne[rang])
        return {camera: statistics.median(valeurs) for camera, valeurs in series.items()}
    lentes = set()
    for detail in details:
        for nom in (SEULE, REFERENCE, LU):
            publiee = execution(detail, nom)
            recadrage, moteur, chaine = (par_camera(publiee, colonne) for colonne in ("recadrage", "etape2_moteur", "chaine"))
            au_dessus = [camera for camera in recadrage if recadrage[camera] > moteur[camera]]
            assert len(recadrage) == 3 and len(au_dessus) == 1 and max(chaine, key=chaine.get) == au_dessus[0]
            lentes.add(au_dessus[0])
    assert len(lentes) == 1
    assert ("Sa durée dépend de la caméra : pour l'une des trois, il prend à la médiane plus de temps que l'appel au "
            "moteur de l'étape 2, dans les trois exécutions et à chaque répétition, et c'est la caméra dont la chaîne "
            "est la plus longue") in agir
    assert "La mesure ne dit pas ce qui, dans le recadrage, prend ce temps" in agir
    assert "alléger le recadrage, la plus grosse part du calcul hors des appels au moteur" in suite
    # ---- le total le plus long ne raccourcit pas : c'est une première image de passage, après la pause du rejeu
    assert chacune(lambda a, b: a > b, lu["total"]["max"], ref["total"]["max"])
    assert ("Le total le plus long d'une répétition, lui, ne raccourcit pas : il est plus long avec le décodage décalé "
            "à chacune des cinq répétitions") in agir

    def premiers_instants(publiee):                 # le compteur des instants saute pendant la pause entre deux passages
        instants = sorted({image[0] for image in publiee["images"]})
        return {instants[0], *(b for a, b in zip(instants, instants[1:]) if b - a > 1)}
    for detail in details:
        medianes = {}
        for nom in (REFERENCE, LU):
            publiee = execution(detail, nom)
            premiers, tailles = premiers_instants(publiee), Counter(image[0] for image in publiee["images"])
            assert len(premiers) == s["passages"]
            premieres = [image for image in publiee["images"] if image[0] in premiers]
            assert max(publiee["images"], key=lambda image: image[4])[0] in premiers
            seules = sum(tailles[image[0]] < 3 for image in premieres)
            assert seules > 0.85 * len(premieres) and len(premieres) < 0.02 * len(publiee["images"])
            medianes[nom] = statistics.median(image[3] for image in premieres)
            assert medianes[nom] > 1.2 * statistics.median(image[3] for image in publiee["images"]
                                                           if image[0] not in premiers)
        assert medianes[LU] > medianes[REFERENCE]
    assert ("ce total le plus long est celui d'une première image de passage, après la pause pendant laquelle le rejeu "
            "ne livre rien : son calcul est plus long que celui des autres images, et un peu plus encore avec le "
            "décodage décalé; la mesure ne dit pas pourquoi") in agir
    incomplets = {nom: copie["instants"][INCOMPLETS] for nom, copie in ((REFERENCE, ref), (LU, lu))}
    assert chacune(lambda a, b: a < b, incomplets[LU]["total"]["mediane"], incomplets[REFERENCE]["total"]["mediane"])
    assert chacune(lambda a, b: a > b, incomplets[LU]["total"]["p95"], incomplets[REFERENCE]["total"]["p95"])
    assert all(0.05 * images < 15 for images in incomplets[LU]["images"])
    assert ("Les instants incomplets comptent presque toutes ces premières images : leur médiane baisse, mais leur 95e "
            "centile monte, à chaque répétition. Il tient à peu d'images, et la grille ne le lit pas") in agir
    # ---- ce que le rejeu relève en livrant, et la réserve que le protocole prévoyait
    for copie in (ref, seule):
        assert all(9.5 < x < 10.5 for x in copie["livraisons"]["retard"]["mediane"])
    assert all(3.0 < x < 4.0 for x in lu["livraisons"]["retard"]["mediane"])
    assert ("de dix millisecondes environ à la médiane avec la référence comme avec la seule copie, de trois "
            "millisecondes et demie environ avec le décodage décalé") in agir
    for copie in (ref, lu, seule):
        assert copie["images"]["livrees_en_retard"] == [0] * prevues == copie["images"]["ecartees_tampon_plein"]
        assert max(copie["livraisons"]["retard"]["max"]) < periode / 2
    assert "aucune image n'est livrée avec plus d'une demi-période de retard" in agir
    etalement = {nom: copie["livraisons"]["ecart"] for nom, copie in ((REFERENCE, ref), (LU, lu))}
    assert all(x < 0.5 for x in etalement[REFERENCE]["mediane"]) and all(1.0 < x < 1.5 for x in etalement[LU]["mediane"])
    assert min(etalement[REFERENCE]["p95"]) > max(etalement[LU]["p95"])
    assert ("entre la première et la dernière livraison d'un instant, il passe à la médiane moins d'une "
            "demi-milliseconde avec la référence et un peu plus d'une milliseconde avec le décodage décalé, alors "
            "qu'au 95e centile c'est la référence qui les étale le plus") in agir
    assert ("Si, avec le décodage décalé, les trois caméras ne livrent plus ensemble comme avec la référence, le "
            "journal l'écrit à côté de la lecture, et ce qu'elle dit du décodage se prend avec cette réserve") in regles
    assert "La réserve a donc été regardée dans le détail publié" in agir

    def selon_l_etalement(publiee):
        """Les images des instants complets dont les trois livraisons tombent dans la même demi-milliseconde, puis
        celles des instants dont elles s'étalent sur plus de cinq millisecondes."""
        retards = {}
        for instant, _, _, retard in publiee["livraisons"]["images"]:
            retards.setdefault(instant, []).append(retard)
        etales = {instant: max(valeurs) - min(valeurs) for instant, valeurs in retards.items() if len(valeurs) == 3}
        ensemble = [image for image in publiee["images"] if etales.get(image[0], 1.0) <= 0.5]
        return ensemble, [image for image in publiee["images"] if etales.get(image[0], 0.0) > 5.0]
    for detail in details:
        p95 = {}
        for nom in (REFERENCE, LU):
            ensemble, etalees = selon_l_etalement(execution(detail, nom))
            assert len(ensemble) > 600 and len(etalees) > 60 and len(ensemble) % 3 == len(etalees) % 3 == 0
            p95[nom] = flux.resumer([image[4] for image in ensemble])["p95"]
            assert (statistics.median(image[3] for image in etalees)
                    < statistics.median(image[3] for image in ensemble))
        assert round(p95[LU], 1) <= budget < round(p95[REFERENCE], 1)
    assert ("Sur les seuls instants complets dont les trois livraisons tombent dans la même demi-milliseconde, le 95e "
            "centile du total reste dans le budget à chaque répétition avec le décodage décalé, et le dépasse à "
            "chacune avec la référence : l'écart entre les deux traitements n'est pas celui des livraisons") in agir
    assert ("Avec chacun des deux, les instants dont les livraisons s'étalent sur plus de cinq millisecondes sont "
            "calculés plus vite que ceux-là, à chaque répétition") in agir
    # les mesures publiées avant celle-ci ne portent pas leurs livraisons, et aucune n'a d'image livrée en retard
    anciennes = [chemin for chemin in sorted(publie.glob("*/repetition_*.json")) if chemin.parent != dossier]
    avec_flux = [chemin for chemin in anciennes if '"livrees_en_retard"' in chemin.read_text()]
    assert {chemin.parent.name for chemin in avec_flux} == {"flux_cameras", "moins_de_pixels", "un_seul_appel",
                                                             "lot_exporte", "copies_du_moteur", "copies_a_320"}
    for chemin in avec_flux:
        rapport = json.loads(chemin.read_text())
        executees = rapport.get("executions") or rapport["flux"]          # l'étape 12 range ses rejeux sous « flux »
        assert executees and all(executee["images"]["livrees_en_retard"] == 0 for executee in executees), chemin
        publiee = repetitions.lire_le_detail(chemin.with_name(chemin.name.replace("repetition", "detail") + ".gz"))
        assert all("livraisons" not in ancienne for ancienne in publiee.get("executions") or publiee["flux"]), chemin
    assert "Les étapes 11 à 18, mesurées avec le même fil, ne relevaient pas leurs livraisons" in agir
    assert ("une image a été livrée avec plus d'une demi-période de retard, ce qu'aucune exécution publiée des étapes "
            "11 à 18 ne montre") in realiser
    # ---- ce qui suit la mesure, comme le protocole le fixait : un rejeu proposé, rien d'adopté, rien de réécrit
    assert ("Le rejeu qui décode après le calcul est alors proposé pour les prochaines mesures de l'inspection en "
            "direct; l'adopter serait une étape à elle, décidée à part, qui remesurerait d'abord les références") in regles
    assert ("le rejeu qui décode après le calcul est proposé pour les prochaines mesures de l'inspection en direct; "
            "l'adopter serait une étape à elle, décidée à part, qui remesurerait d'abord les références") in agir
    assert "elles ne sont pas réécrites" in regles and "Ces mesures ne sont pas réécrites" in agir
    assert "Cette étape ne mesure ce qu'il pèse que pour un traitement" in agir
    assert ("la copie du moteur par caméra avec l'étape 1 à 320 px reste proposée, comme à l'étape 18, et elle demande "
            "toujours de juger d'abord dans les plis officiels la chaîne dont l'étape 1 passe à 320 px, qui ne l'a été "
            "que sur les 25 passages de test du découpage principal") in agir
    assert "le tableau du journal ne change pas dans cette étape" in regles
    assert "le tableau du journal ne changent pas dans cette étape" in agir
    assert "Le résumé du README n'est pas modifié dans cette étape" in regles
    assert "les mesures des étapes 11 à 18 ne sont pas réécrites" in decision
    assert "Ce rejeu est proposé pour les prochaines mesures, sans être adopté." in decision
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[19]})" in decision and "#la-suite" not in fiche
    assert ("Avec une copie du moteur par caméra, le calcul d'une image prend plus de temps qu'avec une seule "
            "copie.") in question
    assert chacune(lambda trois, une: trois > une + 4.0, ref["parts"]["calcul"], seule["parts"]["calcul"])
    # ---- ce que l'étape ne dit pas est dit, et la chaîne n'est dite temps réel nulle part
    assert "ce qui se passe à l'intérieur d'un appel au moteur, où Core ML choisit lui-même ses unités de calcul" in agir
    assert "ce que la réception d'une image coûte au poste sur une ligne" in agir
    assert "Décaler le décodage ne rend pas le rejeu pareil à une ligne" in agir and "Aucune caméra n'est branchée" in agir
    assert agir.count("temps réel") == 1 and "La chaîne n'est pas présentée comme temps réel." in agir
    assert "temps réel" not in planifier + realiser + verifier + suite + fiche
    # ---- « Planifier » : ce que le protocole fixait, au passé
    assert protocole["etape_18"]["traitement"] == REFERENCE == etape18["traitements"]["lus"][0]
    assert [fusion["traitements"][nom].get("copies") for nom in (REFERENCE, LU, SEULE)] == ["processus", "processus", None]
    assert {fusion["traitements"][nom]["chaine"] for nom in (REFERENCE, LU, SEULE)} == {CHAINE}
    assert ("le traitement que l'étape 18 propose, une copie par caméra dans trois processus, qui sert de référence; "
            "le même traitement, le rejeu décodant l'image suivante après le calcul; et une seule copie, à côté") in planifier
    assert ("Dans le traitement que la grille lit, ce décodage attend une demi-période après la livraison : rien "
            "d'autre ne change, et l'inspection reste la même.") in planifier
    ordre = protocole["ordre"]["repetitions"]
    assert protocole["repetitions"]["nombre"] == 5 and all(b == a[1:] + a[:1] for a, b in zip(ordre, ordre[1:]))
    assert "Cinq répétitions rejouent les trois exécutions, dans un ordre qui tourne d'une répétition à l'autre." in planifier
    assert protocole["lecture"]["conditions"] == etape18["lecture"]["conditions"]
    assert "La grille est celle des étapes 15 à 18, lue sur le 95e centile du total" in planifier
    assert "Aucune règle ne se lit sur ces chiffres" in planifier and f"(../configs/{PROTOCOLE.name})" in planifier
    # ---- « Réaliser » : l'ordre écrit, quinze exécutions, aucune interrompue ni en échec, le commit noté par les rapports
    assert [rapport["ordre"] for rapport, _ in publies] == ordre
    assert sum(len(rapport["executions"]) for rapport, _ in publies) == 15
    assert all(rapport["complete"] and not rapport["meta"]["code"]["modifie"] for rapport, _ in publies)
    code = {rapport["meta"]["code"]["commit"] for rapport, _ in publies}
    assert len(code) == 1 and f"code [`{code.pop()[:7]}`]" in commits and "protocole [`" in commits
    assert "chaque rapport note le commit du code, celui de la commande publiée, sans modification" in realiser
    assert "les quinze exécutions ont suivi l'ordre écrit dans le protocole" in realiser
    assert s["repetitions_mesurees"] == prevues and not list(dossier.glob("*abandonnee*"))
    assert seule["mesurees"] == prevues and seule["echecs"] == 0
    assert "Aucune répétition n'a été interrompue et aucune exécution n'a échoué." in realiser
    assert f"`{mesure['commande']} relire`" in realiser
    assert "Un essai court (`--limite`) est permis avant" in regles and "Un essai court de la commande, permis par le protocole" in realiser
    assert "aucune lecture n'est tirée de ces essais" in realiser and not list(dossier.glob("*essai*"))
    # ---- « La suite » ne déclare plus cette étape : ce qu'elle a trouvé, ce qui reste proposé, deux pistes écrites
    assert "L'étape 19 est déclarée" not in suite and "<!-- debut:journal parts_du_calcul -->" not in suite
    assert suite.split("\n\n")[1].startswith("Aucune étape n'est déclarée pour l'instant.")
    assert "L'étape 19 a mesuré la première, et elle répond aussi à la seconde" in suite
    assert ("quand le rejeu décode l'image suivante après le calcul, la copie par caméra avec l'étape 1 à 320 px tient "
            "le budget à chaque répétition, avec les mêmes verdicts, sans que la chaîne ait changé") in suite
    assert ("Ce rejeu est proposé pour les prochaines mesures, sans être adopté : l'adopter remesurerait d'abord les "
            "références, et les mesures des étapes 11 à 18 ne sont pas réécrites") in suite
    assert "sans qu'aucune soit déclarée" in suite and "rien ne dit qu'elles suffisent sur une ligne" in suite
    assert "mesurer ce que la réception d'une image coûte sur une ligne" in suite
