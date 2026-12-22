"""L'étape 19 du journal (ce qui s'allonge quand trois copies calculent ensemble) : son protocole, tel qu'il est écrit
avant toute mesure.

Il ne redéfinit rien des étapes 11 et 18; seul change le moment où le rejeu décode l'image suivante; les répétitions
et leur ordre sont fixés; la grille des étapes 15 à 18 se lit pour le décodage après le calcul; ce qui est relevé à
côté est fixé d'avance; et ce qu'il dit connu d'avance se retrouve dans les mesures publiées des étapes 12, 17 et
18."""
import json
import math
import random
import sys
import tomllib
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import copies_a_320, copies_du_moteur, flux, repetitions, un_seul_appel
from inspection.chemins import RACINE, RESULTATS
from scripts import remplir_readme as pages
from scripts.inspecter_en_direct import FilCamera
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
