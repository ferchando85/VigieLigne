"""L'étape 15 du journal (les trois images d'un instant en un seul appel).

D'abord son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 5, 10 et 11, un seul
traitement s'ajoute et ses réglages sont ceux que le dépôt publie déjà, les répétitions et leur ordre sont fixés, la
grille se lit sur le 95e centile du total, et ce qu'il dit connu d'avance se retrouve dans les mesures publiées de
l'étape 11.

Puis la commande, sans Core ML ni jeu de données : les répétitions avec des rejeux d'imitation (l'ordre, la reprise,
l'échec, l'essai), la synthèse, chaque lecture de la grille et le constat sur les instants complets, qui reste hors de
la grille; un rejeu avec de vrais fils sur un jeu d'imitation, où les images d'un instant vont au moteur en un seul
appel; et ce que les pages en écriront, avant la mesure comme après, sans adoucir aucune lecture."""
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


# ------------------------------------------------------------------ la commande, avec des rejeux d'imitation
import hashlib  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

from inspection import un_seul_appel as appel  # noqa: E402
from scripts import banc_flux  # noqa: E402
from scripts import banc_un_seul_appel as commande  # noqa: E402
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures  # noqa: E402
from tests.imitation import PASSAGES, fabriquer  # noqa: E402
from tests.test_latence_flux import ChaineDImitation, releve, sans_verifier  # noqa: E402

REFERENCE, LOTS = "coreml_int8", "coreml_int8_lots"
INSTANTS = 12                       # instants par passage dans le rejeu d'imitation : dix à trois images, un à deux, un à une
IMAGES = 10 * 3 + 2 + 1             # images par passage
CALCUL = {REFERENCE: 14.0, LOTS: 30.0}      # le calcul d'une image seule; celui d'un lot de trois images
BOUCLE = 0.3                        # ce que la boucle ajoute au calcul, en ms
ATTENTE = 15.0                      # ce qu'attend dans la file l'image d'un lot qui ne se complète pas


@pytest.fixture(scope="module")
def etape10(etape11):
    return tomllib.loads((PROTOCOLE.parent / etape11["etape_10"]["protocole"]).read_text())


def faux_rejeu(calcul=None, attente=ATTENTE, echecs=(), ecartees=None, verdicts=None, retards=None):
    """Un remplaçant de un_seul_appel.executer_dans_un_processus : ce qu'un rejeu relèverait si une image seule
    prenait `calcul[coreml_int8]` ms et un lot de trois `calcul[coreml_int8_lots]` ms (plus 0,01 ms par répétition).
    Comme dans le test, tous les instants n'ont pas trois images : par lots, les images d'un instant incomplet
    attendent `attente` ms dans la file. echecs, ecartees, verdicts, retards : par (traitement, rang de la
    répétition)."""
    calcul, appels = {**CALCUL, **(calcul or {})}, {}

    def executer(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
        rang = appels[traitement] = appels.get(traitement, 0) + 1
        if (traitement, rang) in echecs:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        reglage = protocole["traitements"][traitement]
        attendus = flux.lire_l_etape_10(protocole, etape5)["verdicts"][reglage["moteur"]]
        cles, une, par_image, lots, tic = sorted(attendus)[:limite], calcul[traitement] + 0.01 * rang, [], [], 0
        for _ in cles:
            for instant in range(INSTANTS):
                tic += 1
                taille = min(3, INSTANTS - instant)            # les deux derniers instants : deux images, puis une
                if reglage["lot_max"] > 1:                     # un seul appel pour les images de l'instant
                    file, ms = (1.0 if taille == 3 else attente), une * taille / 3
                    lots.append(taille)
                    par_image += [[tic, camera, file, ms, file + ms + BOUCLE] for camera in range(taille)]
                else:                                          # la deuxième attend la première, la troisième les deux autres
                    par_image += [[tic, camera, camera * (une + BOUCLE), une, (camera + 1) * (une + BOUCLE)]
                                  for camera in range(taille)]
            tic += 15
        change = (verdicts or {}).get((traitement, rang), {})
        pieces = [{"numero": numero, "sources": [cle], "verdict": change.get(cle, attendus[cle]), "score": 0.5,
                   "scores": {}, "camera_decisive": None, "alerte_apres_ms": 310.0 if attendus[cle] == "NOK" else None,
                   "delai_verdict_ms": 512.0 + rang} for numero, cle in enumerate(cles, 1)]
        perdues = (ecartees or {}).get((traitement, rang), 0)
        brut = {"traitement": traitement, "arrivee": arrivee, "moteur": reglage["moteur"],
                "materiel": "Imitation (processeur et moteur neuronal)", "seuil": seuil, "debut": "2026-12-18 10:00:00",
                "flux_s": 86.4, "passages": cles,
                "images": {"livrees": len(par_image) + perdues, "ecartees_tampon_plein": perdues,
                           "livrees_en_retard": (retards or {}).get((traitement, rang), 0),
                           "recues": len(par_image), "traitees": len(par_image), "immobiles": 0, "hors_ordre": 0,
                           "convoyeur_vide": 9},
                "par_image": par_image, "pieces": pieces}
        if reglage["lot_max"] > 1:
            brut["lots"] = lots
        return brut
    return executer


def attendu(traitement, rang, calcul=None, attente=ATTENTE):
    """Ce que le rejeu d'imitation donne à la répétition `rang` : le 95e centile du total de toutes les images, et
    celui des seules images des instants complets."""
    une = {**CALCUL, **(calcul or {})}[traitement] + 0.01 * rang
    if traitement == REFERENCE:                     # trois images sur dix sont servies troisièmes
        return {"p95": round(3 * (une + BOUCLE), 2), "complets": round(3 * (une + BOUCLE), 2)}
    complet, deux = 1.0 + une + BOUCLE, attente + une * 2 / 3 + BOUCLE
    return {"p95": round(max(complet, deux), 2), "complets": round(complet, 2)}   # plus de 5 images sur 100 par lots de deux


def preparer(protocole, etape11, etape5, racine):
    """Ce que l'étape relit des étapes 10 et 11, copié dans `racine` : rend le dossier où la mesure s'écrira."""
    decoupage, e10, e11 = etape5["mesure"]["decoupage"], etape11["etape_10"], protocole["etape_11"]
    for dossier, fichiers in ((e10["dossier"], (e10["modeles"], e10["seuils_et_verdicts"], e10["detail"], "synthese.json")),
                              (e11["dossier"], (e11["synthese"],))):
        (racine / decoupage / dossier).mkdir(parents=True, exist_ok=True)
        for fichier in fichiers:
            shutil.copy(RESULTATS / decoupage / dossier / fichier, racine / decoupage / dossier / fichier)
    return appel.dossier_des_mesures(protocole, etape5, racine)


def mesurer(protocole, etape11, etape5, racine, executer=None, **options):
    return appel.mesurer(protocole, etape5, etape11, racine, travail=racine / "travail",
                         executer=executer or faux_rejeu(), relever=releve(), verifier=sans_verifier, **options)


@pytest.fixture()
def mesure_faite(protocole, etape11, etape5, etape10, tmp_path):
    """Les 5 répétitions d'imitation, et leur synthèse."""
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path)
    synthese, verifies = appel.relire(protocole, etape5, etape10, etape11, tmp_path)
    return tmp_path, dossier, synthese, verifies


def test_les_fonctions_de_l_etape_11_lisent_son_protocole_et_le_seul_traitement_ajoute(protocole, etape11, etape5, etape10):
    assert appel.charger_protocoles() == (protocole, etape11, etape5, etape10)
    fusion = appel.protocole_du_flux(protocole, etape11)
    # de l'étape 11, tels quels : le flux, la chaîne, les étapes 5 et 10, l'état de la machine et la précision
    for cle in ("flux", "etape_5", "etape_10", "etat_de_la_machine"):
        assert fusion[cle] is etape11[cle]
    assert fusion["lecture"]["precision_ms"] == etape11["lecture"]["precision_ms"] == 0.1
    assert fusion["traitements"][REFERENCE] is etape11["traitements"][REFERENCE]
    # de cette étape : le dossier des mesures, le traitement par lots, les répétitions et leur ordre
    assert fusion["mesure"] is protocole["mesure"] and fusion["ordre"] is protocole["ordre"]
    assert fusion["traitements"]["noms"] == appel.traitements(protocole) == [REFERENCE, LOTS]
    assert fusion["traitements"][LOTS] is protocole["traitements"][LOTS]
    assert flux.combinaisons(fusion) == [f"{REFERENCE}/simultanee", f"{LOTS}/simultanee"] == [
        appel.combinaison(protocole, nom) for nom in appel.traitements(protocole)]
    assert fusion["arrivees"]["decalage_en_periodes"] == {"simultanee": [0.0, 0.0, 0.0]}
    assert flux.combinaison_lue(fusion) == f"{LOTS}/simultanee"
    # une référence qui ne serait pas le traitement lu à l'étape 11, ou une arrivée qu'elle ne connaît pas : arrêt
    autre = {**protocole, "traitements": {**protocole["traitements"], "reference": "coreml_fp16"}}
    with pytest.raises(appel.Arret, match="n'est pas le traitement que la grille de l'étape 11 lisait"):
        appel.protocole_du_flux(autre, etape11)
    ailleurs = {**protocole, "etape_11": {**protocole["etape_11"], "arrivee": "en_rafale"}}
    with pytest.raises(appel.Arret, match="n'est pas une arrivée de l'étape 11"):
        appel.protocole_du_flux(ailleurs, etape11)
    # tout s'écrit dans un dossier à part, et le travail hors du dépôt publié
    assert appel.dossier_des_mesures(protocole, etape5) == RESULTATS / etape5["mesure"]["decoupage"] / "un_seul_appel"
    assert appel.dossier_de_travail().name == "un_seul_appel" != flux.dossier_de_travail().name
    assert set(appel.LECTURES) == LECTURES


def test_les_repetitions_suivent_l_ordre_ecrit_et_une_repetition_complete_n_est_jamais_refaite(protocole, etape11,
                                                                                             etape5, tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    publie = {f: f.read_bytes() for f in (tmp_path / etape5["mesure"]["decoupage"]).rglob("*") if f.is_file()}
    faits = mesurer(protocole, etape11, etape5, tmp_path)
    assert [r["numero"] for r in faits] == [1, 2, 3, 4, 5] and all(r["complete"] for r in faits)
    lu = flux.lire_l_etape_10(appel.protocole_du_flux(protocole, etape11), etape5)
    for rapport in faits:
        ordre = protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["ordre"] == ordre == [f"{e['traitement']}/{e['arrivee']}" for e in rapport["executions"]]
        assert [e["rang"] for e in rapport["executions"]] == [1, 2] and "limite_passages" not in rapport
        # l'état de la machine est relevé avant la répétition, sans nom de processus
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *etape11["etat_de_la_machine"]["releves"]}
        # les deux traitements chargent les mêmes fichiers de modèles et gardent le seuil que ce moteur a choisi à l'étape 10
        assert {e["moteur"] for e in rapport["executions"]} == set(rapport["modeles"]) == {"coreml_int8"}
        assert all(e["seuil"] == lu["seuils"]["coreml_int8"] for e in rapport["executions"])
        assert rapport["modeles"]["coreml_int8"] == {etape: modele["sha256"]
                                                     for etape, modele in lu["fiche"]["modeles"]["coreml_int8"].items()}
        assert rapport["meta"]["commande"] == "python scripts/banc_un_seul_appel.py mesurer"
        assert rapport["meta"]["protocole"] == PROTOCOLE.name
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        assert rapport["budget_ms_par_image"] == 22.2 and rapport["periode_ms"] == 66.7
    par_traitement = {e["traitement"]: e for e in faits[0]["executions"]}
    seule, lots = par_traitement[REFERENCE], par_traitement[LOTS]
    assert seule["images"]["traitees"] == lots["images"]["traitees"] == 25 * IMAGES == seule["total_ms"]["mesures"]
    assert seule["total_ms"]["p95"] == attendu(REFERENCE, 1)["p95"] and lots["total_ms"]["p95"] == attendu(LOTS, 1)["p95"]
    # par lots, la taille des lots est publiée; chaque image d'un lot porte la durée du lot entier
    assert lots["lots"] == {"nombre": 25 * INSTANTS, "taille_moyenne": 2.75} and "lots" not in seule
    assert lots["calcul_ms"]["mediane"] == round(CALCUL[LOTS] + 0.01, 2)
    assert seule["conditions"] == lots["conditions"] == {"aucune_image_perdue": True, "memes_verdicts": True,
                                                         "avant_l_image_suivante": True, "budget_par_image": False}
    assert seule["pieces"] == lots["pieces"] == {"passages": 25, "pieces_rendues": 25, "une_piece_par_passage": True,
                                                 "memes_verdicts": 25, "differences": []}
    # tout s'écrit dans un dossier à part : un rapport et un détail par répétition
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        [f"repetition_{n}.json" for n in range(1, 6)] + [f"detail_{n}.json.gz" for n in range(1, 6)])
    # relancée, la commande ne refait aucune répétition complète, quoi que le rejeu donnerait cette fois
    avant = {f.name: f.read_bytes() for f in dossier.iterdir()}
    assert mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(calcul={LOTS: 5.0})) == []
    assert {f.name: f.read_bytes() for f in dossier.iterdir()} == avant
    # aucun fichier des étapes 10 et 11 n'est réécrit
    assert all(f.read_bytes() == contenu for f, contenu in publie.items())


def test_une_repetition_interrompue_est_mise_de_cote_et_refaite_en_entier(protocole, etape11, etape5, etape10, tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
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
    assert not (dossier / "repetition_4.json").exists()
    # la synthèse ne compte que les répétitions complètes : la lecture est incomplète
    synthese, _ = appel.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["repetitions_mesurees"] == 2 and synthese["lecture"]["etape"] == appel.INCOMPLETE
    faits = mesurer(protocole, etape11, etape5, tmp_path)
    assert [r["numero"] for r in faits] == [3, 4, 5]                     # les deux premières ne sont pas refaites
    assert len(json.loads((dossier / "repetition_3.json").read_text())["executions"]) == 2
    # rien n'est effacé : le rapport et le détail de la répétition abandonnée restent à côté
    assert json.loads((dossier / "repetition_3_abandonnee_1.json").read_text()) == interrompue
    assert len(rep.lire_le_detail(dossier / "detail_3_abandonnee_1.json.gz")["executions"]) == 1
    synthese, _ = appel.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["repetitions_mesurees"] == 5 and synthese["lecture"]["etape"] == appel.PLUS_COURT


@pytest.mark.parametrize("traitement", [LOTS, REFERENCE])
def test_un_traitement_qui_echoue_est_publie_avec_son_echec_et_la_lecture_est_incomplete(protocole, etape11, etape5,
                                                                                        etape10, tmp_path, traitement):
    preparer(protocole, etape11, etape5, tmp_path)
    faits = mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(echecs={(traitement, 3)}))
    troisieme = faits[2]
    echec = next(e for e in troisieme["executions"] if e["traitement"] == traitement)
    assert echec == {"rang": echec["rang"], "traitement": traitement, "arrivee": "simultanee", "moteur": "coreml_int8",
                     "echec": "RuntimeError: le rejeu du flux a échoué (code 1)"}
    assert troisieme["complete"] and sum("conditions" in e for e in troisieme["executions"]) == 1   # l'autre est mesuré
    synthese, _ = appel.relire(protocole, etape5, etape10, etape11, tmp_path)
    c = synthese["combinaisons"][f"{traitement}/simultanee"]
    assert (c["mesurees"], c["echecs"], len(c["total"]["p95"]), len(c["instants"]["complets"]["total"]["p95"])) == (4, 1, 4, 4)
    # la référence comme le traitement lu : sans ses 5 répétitions, aucune lecture n'est donnée, ni le constat à côté
    assert synthese["lecture"]["etape"] == appel.INCOMPLETE and synthese["lecture"]["plus_court"] is None
    assert synthese["instants_complets"]["plus_court"] is None


def test_un_essai_s_ecrit_hors_des_mesures_publiees(protocole, etape11, etape5, tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    faits = mesurer(protocole, etape11, etape5, tmp_path, limite=2)
    assert len(faits) == 1 and faits[0]["limite_passages"] == 2 and len(faits[0]["executions"]) == 2
    assert all(e["pieces"]["passages"] == 2 and e["pieces"]["memes_verdicts"] == 2 for e in faits[0]["executions"])
    assert not dossier.exists()
    assert (tmp_path / "travail" / "essai" / "repetition_1.json").exists()
    # un essai ne compte pas comme une répétition : la mesure part ensuite de la première
    assert [r["numero"] for r in mesurer(protocole, etape11, etape5, tmp_path)] == [1, 2, 3, 4, 5]


def test_les_durees_se_donnent_a_part_pour_les_instants_complets():
    # deux instants complets, un instant à deux images, un instant à une image
    images = [[1, 0, 0.0, 5.0, 5.0], [1, 1, 5.0, 5.0, 10.0], [1, 2, 10.0, 5.0, 15.0],
              [2, 0, 12.0, 4.0, 16.0], [2, 2, 12.0, 4.0, 16.0],
              [3, 1, 11.0, 2.0, 13.0],
              [4, 0, 0.0, 6.0, 6.0], [4, 1, 6.0, 6.0, 12.0], [4, 2, 12.0, 6.0, 18.0]]
    chiffres = appel.chiffres_par_instant(images, 3)
    assert chiffres["complets"] == {"instants": 2, "images": 6, "file_ms": flux.resumer([0.0, 5.0, 10.0, 0.0, 6.0, 12.0]),
                                    "total_ms": flux.resumer([5.0, 10.0, 15.0, 6.0, 12.0, 18.0])}
    assert chiffres["incomplets"] == {"instants": 2, "images": 3, "file_ms": flux.resumer([12.0, 12.0, 11.0]),
                                      "total_ms": flux.resumer([16.0, 16.0, 13.0])}
    assert chiffres["complets"]["total_ms"]["p95"] == 18.0 and chiffres["incomplets"]["file_ms"]["mediane"] == 12.0
    # sans instant incomplet, le groupe est vide et rien n'est inventé
    vide = appel.chiffres_par_instant(images[:3], 3)["incomplets"]
    assert vide == {"instants": 0, "images": 0, "file_ms": None, "total_ms": None}
    # la règle de séparation : toutes sous toutes, à la précision de la grille; égales, elles se chevauchent
    assert appel.tous_dessous([40.0, 41.0], [41.1, 45.0], 2) is True
    assert appel.tous_dessous([40.0, 41.04], [41.0, 45.0], 2) is False        # 41,0 et 41,0 s'écrivent pareil
    assert appel.tous_dessous([40.0], [41.1, 45.0], 2) is None and appel.tous_dessous([40.0, 41.0], [45.0], 2) is None


def test_la_synthese_met_les_deux_traitements_cote_a_cote_et_lit_la_grille(protocole, etape11, etape5, etape10,
                                                                          mesure_faite, publie):
    racine, dossier, synthese, _ = mesure_faite
    assert synthese["lecture"] == {"traitement": LOTS, "reference": REFERENCE, "arrivee": "simultanee", "precision_ms": 0.1,
                                   "selon_la_grille_de_l_etape_11": {LOTS: flux.SUIVI, REFERENCE: flux.SUIVI},
                                   "plus_court": True, "etape": appel.PLUS_COURT}
    assert list(synthese["combinaisons"]) == [f"{REFERENCE}/simultanee", f"{LOTS}/simultanee"]
    # aucun traitement de l'étape ne tourne avec les poids PyTorch : ni la synthèse ni les rapports ne nomment leur appareil
    rapports = [json.loads(fichier.read_text()) for fichier in sorted(dossier.glob("repetition_*.json"))]
    assert len(rapports) == 5 and "materiel_de_la_reference" not in synthese and synthese["materiel"]
    assert all("materiel_de_la_reference" not in rapport and rapport["materiel"] for rapport in rapports)
    seule, lots = synthese["combinaisons"].values()
    rangs = range(1, 6)
    assert seule["total"]["p95"] == [attendu(REFERENCE, rang)["p95"] for rang in rangs]
    assert lots["total"]["p95"] == [attendu(LOTS, rang)["p95"] for rang in rangs]
    assert (seule["mesurees"], seule["echecs"], lots["mesurees"], lots["echecs"]) == (5, 0, 5, 0)
    assert lots["conditions"] == {"aucune_image_perdue": 5, "memes_verdicts": 5, "avant_l_image_suivante": 5,
                                  "budget_par_image": 0}
    # la taille des lots, répétition par répétition
    assert lots["lots"] == {"nombre": [25 * INSTANTS] * 5, "taille_moyenne": [2.75] * 5,
                            "tailles": {"1": [25] * 5, "2": [25] * 5, "3": [250] * 5}} and "lots" not in seule
    # à côté : les instants complets, et les autres, pour les deux traitements
    for c, nom in ((seule, REFERENCE), (lots, LOTS)):
        complets, incomplets = c["instants"]["complets"], c["instants"]["incomplets"]
        assert (complets["instants"], complets["images"]) == ([250] * 5, [750] * 5)
        assert (incomplets["instants"], incomplets["images"]) == ([50] * 5, [75] * 5)
        assert complets["total"]["p95"] == [attendu(nom, rang)["complets"] for rang in rangs]
        assert set(complets["total"]) == set(incomplets["total"]) == set(flux.CHIFFRES)
    assert lots["instants"]["complets"]["file"]["mediane"] == [1.0] * 5
    assert lots["instants"]["incomplets"]["file"]["mediane"] == [ATTENTE] * 5
    # dans ce rejeu d'imitation, le 95e centile de toutes les images se lit sur celles des lots incomplets
    assert min(lots["total"]["p95"]) > max(lots["instants"]["complets"]["total"]["p95"])
    assert synthese["instants_complets"]["images_par_instant"] == 3 and synthese["instants_complets"]["plus_court"] is True
    assert "hors de la grille" in synthese["instants_complets"]["note"]
    assert (synthese["repetitions_prevues"], synthese["repetitions_mesurees"], synthese["memes_modeles"]) == (5, 5, True)
    assert synthese["etat_de_la_machine"]["processeur_occupe_pct"] == {"min": 11.0, "max": 11.0}
    assert (synthese["budget_ms_par_image"], synthese["periode_ms"], synthese["passages"]) == (22.2, 66.7, 25)
    assert synthese["meta"]["protocole"] == PROTOCOLE.name
    assert synthese["meta"]["commande"] == "python scripts/banc_un_seul_appel.py relire"
    # à côté, sans les réécrire : ce que l'étape 11 a publié pour la référence, et la latence image par image de l'étape 10
    e11 = protocole["etape_11"]
    s11 = json.loads((publie / e11["dossier"] / e11["synthese"]).read_text())["combinaisons"][f"{REFERENCE}/simultanee"]
    assert synthese["etape_11"]["total"] == {chiffre: {"min": min(s11["total"][chiffre]), "max": max(s11["total"][chiffre])}
                                             for chiffre in ("mediane", "p95")}
    assert (synthese["etape_11"]["repetitions"], synthese["etape_11"]["fichier"]) == (5, "flux_cameras/synthese.json")
    assert set(synthese["etape_11"]["total_par_rang_de_service"]) == {"1", "2", "3"}
    assert set(synthese["etape_10"]["moteurs"]) == {"coreml_int8"} and "etape_0" not in synthese
    # relue, la synthèse redonne le même fichier
    avant = (dossier / "synthese.json").read_bytes()
    assert appel.relire(protocole, etape5, etape10, etape11, racine)[0] == synthese
    assert (dossier / "synthese.json").read_bytes() == avant
    # sans le détail, la synthèse ne donne ni les instants ni la taille de chaque lot, et la lecture ne change pas
    rapports = [rapport for rapport, _ in flux.rapports_publies(appel.protocole_du_flux(protocole, etape11), etape5, racine)]
    sans_detail = appel.synthese(protocole, etape5, etape11, rapports)
    assert sans_detail["lecture"] == synthese["lecture"] and "instants_complets" not in sans_detail
    assert "instants" not in sans_detail["combinaisons"][f"{LOTS}/simultanee"]


def test_chaque_chiffre_du_rapport_se_recalcule_a_partir_du_detail_publie(protocole, etape11, etape5, etape10, mesure_faite):
    racine, dossier, _, verifies = mesure_faite
    assert verifies > 5 * 2 * 30
    rapport = json.loads((dossier / "repetition_2.json").read_text())
    detail = rep.lire_le_detail(dossier / "detail_2.json.gz")
    par_traitement = {e["traitement"]: e for e in detail["executions"]}
    assert set(par_traitement[LOTS]) == {"rang", "traitement", "arrivee", "passages", "images", "pieces", "lots"}
    assert set(par_traitement[REFERENCE]) == {"rang", "traitement", "arrivee", "passages", "images", "pieces"}
    assert len(par_traitement[LOTS]["images"]) == 25 * IMAGES and sum(par_traitement[LOTS]["lots"]) == 25 * IMAGES
    # un chiffre du rapport qui ne vient pas du détail arrête la relecture
    rapport["executions"][0]["total_ms"]["p95"] -= 0.5
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    with pytest.raises(appel.Arret, match="le détail publié ne redonne pas le rapport : répétition 2"):
        appel.relire(protocole, etape5, etape10, etape11, racine)
    rapport["executions"][0]["total_ms"]["p95"] += 0.5
    rapport["executions"][0]["conditions"]["budget_par_image"] = True              # une condition embellie non plus
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    with pytest.raises(appel.Arret, match="conditions"):
        appel.relire(protocole, etape5, etape10, etape11, racine)
    (dossier / "detail_2.json.gz").unlink()
    with pytest.raises(appel.Arret, match="detail_2.json.gz manque"):
        appel.relire(protocole, etape5, etape10, etape11, racine)


@pytest.mark.parametrize("imitation, lecture, selon_l_etape_11, plus_court, complets", [
    ({}, appel.PLUS_COURT, flux.SUIVI, True, True),
    # le budget tient à chaque répétition, pour toutes les images
    ({"calcul": {LOTS: 9.0}}, appel.TENU, flux.TENU, True, True),
    # il ne tient qu'à une partie des répétitions : ce n'est pas « tenu »
    ({"calcul": {LOTS: 10.4}}, appel.PLUS_COURT, flux.SUIVI, True, True),
    # le lot coûte autant que trois appels : pas plus court, ni sur toutes les images ni aux instants complets
    ({"calcul": {LOTS: 42.0}}, appel.PAS_PLUS_COURT, flux.SUIVI, False, False),
    # à 0,1 ms près, un 95e centile du lot s'écrit comme un de ceux de la référence : ils se chevauchent
    ({"calcul": {LOTS: 41.6}, "attente": 0.0}, appel.PAS_PLUS_COURT, flux.SUIVI, False, False),
    # la grille et le constat à côté peuvent ne pas dire la même chose : les lots incomplets attendent longtemps
    ({"calcul": {LOTS: 41.0}, "attente": 20.0}, appel.PAS_PLUS_COURT, flux.SUIVI, False, True),
    ({"ecartees": {(LOTS, 2): 3}}, appel.NON_SUIVI, flux.NON_SUIVI, True, True),
    ({"verdicts": {(LOTS, 4): {"connector/NOK/closed_shutter/2/exp_20250812_154632": "OK"}}}, appel.NON_SUIVI,
     flux.NON_SUIVI, True, True),
    ({"calcul": {LOTS: 70.0}}, appel.NON_SUIVI, flux.NON_SUIVI, False, False),
    # une image perdue par la référence ne change pas la lecture du traitement par lots : elle est écrite à côté
    ({"ecartees": {(REFERENCE, 1): 2}}, appel.PLUS_COURT, flux.SUIVI, True, True),
    ({"echecs": {(LOTS, 3)}}, appel.INCOMPLETE, flux.INCOMPLETE, None, None),
    ({"echecs": {(REFERENCE, 5)}}, appel.INCOMPLETE, flux.SUIVI, None, None),
])
def test_chaque_lecture_de_la_grille(protocole, etape11, etape5, etape10, tmp_path, imitation, lecture, selon_l_etape_11,
                                     plus_court, complets):
    preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(**imitation))
    synthese, _ = appel.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["lecture"]["etape"] == lecture
    assert synthese["lecture"]["selon_la_grille_de_l_etape_11"][LOTS] == selon_l_etape_11
    assert synthese["lecture"]["plus_court"] is plus_court and synthese["instants_complets"]["plus_court"] is complets
    tenues = synthese["combinaisons"][f"{LOTS}/simultanee"]["conditions"]["budget_par_image"]
    if lecture == appel.TENU:
        assert tenues == 5
    elif imitation == {"calcul": {LOTS: 10.4}}:
        assert 0 < tenues < 5


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, monkeypatch):
    assert commande.SOUS_COMMANDES == ("mesurer", "relire", "executer")
    assert set(commande.LECTURES) == set(appel.LECTURES) == LECTURES
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court; les arguments du rejeu sont ceux que « mesurer » passe à « executer »
    assert source.count('ap.add_argument("--') == 2 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    assert source.count("argparse.SUPPRESS") == 2
    assert commande.__doc__.count("temps réel") == 1 and "n'est pas présentée comme temps réel" in commande.__doc__
    assert appel.COMMANDE == Path(commande.__file__)
    assert protocole["mesure"]["commande"] == "python scripts/banc_un_seul_appel.py"
    # hors de l'environnement du protocole, elle le dit au lieu de mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("mesurer", "executer"):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    # « executer » ne se lance pas à la main
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    with pytest.raises(SystemExit, match="ne se lance pas à la main"):
        commande.main(["executer", "--traitement", LOTS])
    with pytest.raises(SystemExit):
        commande.main(["mesurer_bis"])


def test_ce_qui_manque_pour_mesurer_est_ce_qui_manquait_a_l_etape_11(etape5, monkeypatch):
    vus = []
    monkeypatch.setattr(banc_flux, "ce_qui_manque", lambda e5: vus.append(e5) or ["psutil n'est pas installé"])
    assert commande.ce_qui_manque(etape5) == ["psutil n'est pas installé"] and vus == [etape5]


def test_mesurer_enchaine_les_repetitions_et_la_synthese(protocole, etape11, etape5, tmp_path, monkeypatch, capsys):
    preparer(protocole, etape11, etape5, tmp_path)
    relire, la_mesure = appel.relire, appel.mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(appel, "mesurer", lambda p, e5, e11, limite=None: la_mesure(
        p, e5, e11, tmp_path, limite, tmp_path / "travail", executer=faux_rejeu(), relever=releve(), verifier=sans_verifier))
    monkeypatch.setattr(appel, "relire", lambda p, e5, e10, e11: relire(p, e5, e10, e11, tmp_path))
    commande.main(["mesurer", "--limite", "2"])
    assert capsys.readouterr().out.strip().endswith("Essai : rien n'a été écrit dans les mesures publiées.")
    assert not appel.dossier_des_mesures(protocole, etape5, tmp_path).exists()
    commande.main(["mesurer"])
    sortie = capsys.readouterr().out
    assert "chiffres des rapports se recalculent à partir du détail publié" in sortie
    assert sortie.strip().endswith("(coreml_int8_lots face à coreml_int8) : plus court, budget dépassé")
    assert len(list(appel.dossier_des_mesures(protocole, etape5, tmp_path).glob("repetition_*.json"))) == 5


def test_relire_se_lance_partout_et_dit_la_lecture(mesure_faite, monkeypatch, capsys):
    racine, dossier, _, verifies = mesure_faite
    relire = appel.relire
    monkeypatch.setattr(appel, "relire", lambda p, e5, e10, e11: relire(p, e5, e10, e11, racine))
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert f"{verifies} chiffres des rapports se recalculent à partir du détail publié" in sortie
    assert ("De la livraison au résultat, en ms (budget par image 22.2, une image par caméra toutes les 66.7), sur 5 "
            "répétition(s) :") in sortie
    assert "  coreml_int8/simultanee       médiane 28.6 à 28.7, 95e centile 42.9 à 43.0, images écartées 0" in sortie
    assert "  coreml_int8_lots/simultanee  médiane 31.3 à 31.4, 95e centile 35.3, images écartées 0" in sortie
    assert sortie.strip().endswith("Lecture de l'étape, selon la grille fixée avant la mesure (coreml_int8_lots face à "
                                   "coreml_int8) : plus court, budget dépassé")
    for fichier in dossier.glob("repetition_*.json"):
        fichier.rename(fichier.with_suffix(".ailleurs"))
    with pytest.raises(SystemExit, match="Arrêt : aucune répétition complète n'est mesurée"):
        commande.main(["relire"])


def test_le_rejeu_lance_la_commande_de_l_etape_dans_un_processus_a_elle(protocole, etape11, etape5, tmp_path, monkeypatch):
    lancees = []

    def faux_processus(arguments, timeout=None):
        lancees.append((arguments, timeout))
        sortie = Path(arguments[arguments.index("--sortie") + 1])
        sortie.write_text(json.dumps({"traitement": arguments[arguments.index("--traitement") + 1]}))
        return type("Fini", (), {"returncode": 0})()
    monkeypatch.setattr(appel.subprocess, "run", faux_processus)
    fusion = appel.protocole_du_flux(protocole, etape11)
    modeles = {"etape1": tmp_path / "etape1_int8.mlpackage", "etape2": tmp_path / "etape2_type_int8.mlpackage"}
    brut = appel.executer_dans_un_processus(fusion, etape5, LOTS, "simultanee", modeles, 0.4331, tmp_path / "t", 2)
    arguments, delai = lancees[0]
    assert brut == {"traitement": LOTS} and delai == flux.DELAI_D_UNE_EXECUTION_S
    # c'est la commande de cette étape qui se relance, pas celle de l'étape 11 : elle seule connaît le traitement ajouté
    assert arguments[:3] == [sys.executable, str(appel.COMMANDE), "executer"] and appel.COMMANDE != flux.COMMANDE
    assert arguments[3:] == ["--traitement", LOTS, "--arrivee", "simultanee", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--seuil", "0.4331", "--sortie",
                             str(tmp_path / "t" / "execution.json"), "--limite", "2"]
    # un rejeu qui échoue n'est pas lu à la place du suivant : le fichier du précédent est retiré d'abord
    monkeypatch.setattr(appel.subprocess, "run", lambda arguments, timeout=None: type("Fini", (), {"returncode": 1})())
    with pytest.raises(RuntimeError, match="le rejeu du flux a échoué"):
        appel.executer_dans_un_processus(fusion, etape5, LOTS, "simultanee", modeles, 0.4331, tmp_path / "t")
    assert not (tmp_path / "t" / "execution.json").exists()


def test_executer_rejoue_le_flux_avec_le_protocole_de_l_etape_11_et_le_traitement_ajoute(protocole, etape11, etape5,
                                                                                         tmp_path, monkeypatch):
    recus = []

    def faux_rejeu_du_flux(fusion, e5, traitement, arrivee, etape1, etape2, seuil, travail, limite=None):
        recus.append((fusion, e5, traitement, arrivee, etape1, etape2, seuil, travail, limite))
        return {"traitement": traitement, "arrivée": arrivee}
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(banc_flux, "rejouer_le_flux", faux_rejeu_du_flux)
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    sortie = tmp_path / "execution.json"
    commande.main(["executer", "--traitement", LOTS, "--arrivee", "simultanee", "--etape1", "a.mlpackage", "--etape2",
                   "b.mlpackage", "--seuil", "0.4331", "--sortie", str(sortie), "--limite", "2"])
    fusion = appel.protocole_du_flux(protocole, etape11)
    assert recus == [(fusion, etape5, LOTS, "simultanee", "a.mlpackage", "b.mlpackage", 0.4331, tmp_path, 2)]
    assert fusion["traitements"][LOTS] == {"moteur": "coreml_int8", "lot_max": 3, "regroupement_ms": 10.0}
    assert json.loads(sortie.read_text()) == {"traitement": LOTS, "arrivée": "simultanee"}
    assert os.environ["YOLO_AUTOINSTALL"] == "false"            # la bibliothèque n'installe ni ne remplace rien ici


# ------------------------------------------------------------------ un rejeu avec de vrais fils, sur un jeu d'imitation

@pytest.mark.parametrize("traitement", [LOTS, REFERENCE])
def test_le_rejeu_donne_les_images_d_un_instant_au_moteur_en_un_seul_appel(protocole, etape11, etape5, tmp_path,
                                                                           monkeypatch, traitement):
    from inspection import chaine, chemins
    decoupage = fabriquer(tmp_path / "jeu")
    monkeypatch.setattr(chemins, "DONNEES_BRUTES", tmp_path / "jeu")
    monkeypatch.setattr(chemins, "fichier_decoupage", lambda nom: decoupage)
    monkeypatch.setattr(chemins, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    construites = []
    monkeypatch.setattr(chaine, "ChaineInspection", lambda *a: construites.append(ChaineDImitation(*a)) or construites[-1])
    fusion = appel.protocole_du_flux(protocole, etape11)
    brut = banc_flux.rejouer_le_flux(fusion, etape5, traitement, "simultanee", "etape1", "etape2", 0.5, tmp_path / "travail")
    modeles, reglage = construites[0], fusion["traitements"][traitement]
    # les mêmes fichiers, les mêmes tailles et le même appareil pour les deux traitements : seul l'appel change
    assert modeles.construite_avec == ("etape1", "etape2", "cpu", etape5["moteur"]["taille_etape1"],
                                       etape5["moteur"]["taille_etape2"])
    assert modeles.echauffements == [reglage["lot_max"]] == [3 if traitement == LOTS else 1]    # avant le départ du flux
    assert brut["materiel"] == "Imitation (processeur et moteur neuronal)"
    passages, images = PASSAGES["test"], 3 * 8 * len(PASSAGES["test"])
    compte = brut["images"]
    assert compte["livrees"] == images == compte["recues"] + compte["ecartees_tampon_plein"]
    assert compte["traitees"] == len(brut["par_image"]) == sum(modeles.appels) == compte["recues"] - compte["immobiles"]
    attendus = {cle: "NOK" if "/NOK/" in cle else "OK" for cle in passages}
    execution, _ = flux.execution_du_rapport(brut, attendus, flux.budget_ms(etape5), flux.periode_ms(fusion))
    assert execution["conditions"]["memes_verdicts"]
    rangs, appel_ms = execution["total_par_rang_de_service"], 1000 * ChaineDImitation.DUREE_S
    if traitement == REFERENCE:
        # un appel par image : la troisième servie attend les deux autres
        assert set(modeles.appels) == {1} and "lots" not in brut
        assert rangs["3"]["mediane"] > rangs["1"]["mediane"] + appel_ms
        return
    # un appel par instant, pour chaque modèle : moins d'appels que d'images, et la taille de chaque lot est publiée
    assert brut["lots"] == modeles.appels and max(brut["lots"]) == 3 and len(brut["lots"]) < compte["traitees"]
    par_instant_ = {}
    for instant, camera, file, calcul, total in brut["par_image"]:
        par_instant_.setdefault(instant, []).append(calcul)
    # les images d'un même lot portent le calcul du lot entier, et leurs résultats sortent ensemble
    ensemble = [durees for durees in par_instant_.values() if len(durees) == 3 and len(set(durees)) == 1]
    assert len(ensemble) > len(par_instant_) / 2
    assert rangs["3"]["mediane"] - rangs["1"]["mediane"] < appel_ms


# ------------------------------------------------------------------ ce que les pages en écriront

A_MESURER = ("*À mesurer : la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, quand "
             "les images d'un même instant sont données au moteur en un seul appel.*")
FICHE_A_MESURER = ("*À mesurer : la latence de la livraison au résultat quand les trois images d'un instant sont données "
                   "au moteur en un seul appel.*")
NOM_DE_REFERENCE, NOM_DES_LOTS = "Core ML INT8, une image à la fois", "Core ML INT8, par lots de 3 images au plus"
OU = "Les trois caméras livrant au même instant"
FACE = "du traitement une image à la fois (42,9 à 43,0 ms), mesurés dans les mêmes répétitions"
SUIVI = ("Aucune image n'est perdue, les verdicts sont ceux que ce moteur rend hors ligne et ce 95e centile reste sous la "
         "période d'une caméra (66,7 ms) à chacune des 5 répétitions; il dépasse le budget de 22,2 ms par image à ")
GRILLE = "Lecture, selon la grille fixée avant la mesure : "


def mesures_des_pages(racine):
    """Les mesures publiées (sans les détections brutes, les détails ni celles de cette étape), copiées dans `racine` :
    les pages s'y remplissent comme dans le dépôt, avec en plus ce que le test y dépose."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "un_seul_appel"))
    return Mesures(resultats=cible)


def deposer(protocole, etape11, etape5, etape10, racine, **imitation):
    """Une mesure d'imitation et sa synthèse, déposées parmi les mesures publiées : (synthèse, mesures des pages)."""
    cible = racine / "resultats"
    mesures_des_pages(racine)
    preparer(protocole, etape11, etape5, cible)
    mesurer(protocole, etape11, etape5, cible, executer=faux_rejeu(**imitation))
    return appel.relire(protocole, etape5, etape10, etape11, cible)[0], mesures_des_pages(racine)


def test_avant_la_mesure_les_pages_disent_a_mesurer(protocole, etape11, etape5, tmp_path):
    mesures, commande_ecrite = mesures_des_pages(tmp_path), f"`{protocole['mesure']['commande']} mesurer`"
    texte, fiche = pages.bloc_journal(mesures, "un_seul_appel"), pages.bloc_avancees(mesures, "etape15")
    assert texte == f"{A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert fiche == f"{FICHE_A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert "un_seul_appel" in SECTIONS_JOURNAL and pages._av_un_seul_appel(mesures) is None
    assert pages.COMMANDES_AVANCEES[15] == f"{protocole['mesure']['commande']} mesurer"
    provenance = pages.bloc_provenance(mesures)
    for numero in range(1, 6):
        fichiers = (f"`resultats/supervised_all/un_seul_appel/repetition_{numero}.json, "
                    f"resultats/supervised_all/un_seul_appel/detail_{numero}.json.gz"
                    + (", resultats/supervised_all/un_seul_appel/synthese.json`" if numero == 5 else "`"))
        assert f"| {fichiers} | {commande_ecrite} | à mesurer |" in provenance
    # des répétitions sans leur synthèse ne suffisent pas : les pages ne changent pas
    preparer(protocole, etape11, etape5, tmp_path / "resultats")
    mesurer(protocole, etape11, etape5, tmp_path / "resultats")
    mesures = mesures_des_pages(tmp_path)
    assert pages.bloc_journal(mesures, "un_seul_appel") == texte and pages.bloc_avancees(mesures, "etape15") == fiche


def test_une_mesure_s_ecrit_avec_les_deux_traitements_cote_a_cote(protocole, etape11, etape5, etape10, publie, tmp_path):
    tableau_du_journal = pages.bloc_journal(mesures_des_pages(tmp_path))
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path)
    texte = pages.bloc_journal(mesures, "un_seul_appel")
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']}, 5 répétitions, toutes avec les mêmes fichiers de "
                            "modèles. Chacune rejoue les 25 passages de test comme le flux de trois caméras qui livrent "
                            "au même instant, une fois avec chaque traitement. De la livraison de l'image au résultat, "
                            "budget de 22,2 ms par image, une image par caméra toutes les 66,7 ms;")
    # le traitement lu est en gras, et la référence rejouée dans les mêmes répétitions est sur la ligne d'au-dessus
    assert (f"| {NOM_DE_REFERENCE} | 14,3 ms | 14,0 à 14,1 ms | 28,6 à 28,7 ms | 42,9 à 43,0 ms | aucune | 5 sur 5 | "
            f"suivi |\n| **{NOM_DES_LOTS}** | 1,0 ms | 30,0 à 30,1 ms | 31,3 à 31,4 ms | **35,3 ms** | aucune | 5 sur 5 | "
            "suivi |") in texte
    # ce qui est connu d'avance se voit : les trois résultats d'un instant sortent ensemble, la première servie plus tard
    assert ("Une image à la fois : première servie, 14,3 ms; deuxième, 28,6 à 28,7 ms; troisième, 42,9 à 43,0 ms. En un "
            "seul appel : première servie, 31,3 à 31,4 ms; deuxième, 31,3 à 31,4 ms; troisième, 31,3 à 31,4 ms.") in texte
    assert "Lots de chaque répétition : 300, dont 250 de 3 images, 25 de 2 images et 25 d'une seule image." in texte
    assert ("Images dont le total reste dans le budget : 0 sur 825 traitées en un seul appel, 300 sur 825 une image à la "
            "fois. Total le plus long de chaque répétition : 35,3 ms, contre 42,9 à 43,0 ms.") in texte
    # le rappel de l'étape 11 vient de sa synthèse publiée, pas de cette mesure
    e11 = protocole["etape_11"]
    lue = json.loads((publie / e11["dossier"] / e11["synthese"]).read_text())["combinaisons"][
        f"{e11['traitement']}/{e11['arrivee']}"]["total"]
    assert (f"À l'étape 11, le traitement une image à la fois donnait {pages._flux_plage(lue['mediane'])} à la médiane et "
            f"{pages._flux_plage(lue['p95'])} au 95e centile.") in texte
    assert "Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près." in texte
    assert texte.endswith(f"{GRILLE}**plus court en un seul appel, budget dépassé**. {OU}, les 5 95e centiles du total "
                          f"en un seul appel (35,3 ms) sont tous sous les 5 {FACE}. {SUIVI}chacune des 5 répétitions.")
    # la fiche du README : les deux traitements, le budget, puis la lecture
    fiche = pages.bloc_avancees(mesures, "etape15")
    assert fiche.endswith(
        "**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant. Les images d'un même "
        "instant données au moteur en un seul appel : 95e centile du total de 35,3 ms, contre 42,9 à 43,0 ms une image à "
        "la fois, dans les mêmes répétitions, pour un budget de 22,2 ms par image; médiane de 31,3 à 31,4 ms, contre 28,6 "
        "à 28,7 ms. Aucune image perdue. Aux instants où les 3 caméras ont livré une image, hors de la grille : 31,3 à "
        f"31,4 ms au 95e centile, contre 42,9 à 43,0 ms. {GRILLE}**plus court en un seul appel, budget dépassé**.")
    assert "temps réel" not in texte + fiche
    # le tableau du journal ne change pas dans cette étape
    assert pages.bloc_journal(mesures) == tableau_du_journal


@pytest.mark.parametrize("imitation, lecture, phrase, etat", [
    ({"calcul": {LOTS: 9.0}}, appel.TENU,
     f"**budget tenu en un seul appel**. {OU}, le 95e centile du total en un seul appel (21,3 ms) reste dans le budget de "
     "22,2 ms à chacune des 5 répétitions, aucune image n'est perdue et les verdicts sont ceux que ce moteur rend hors "
     "ligne. Une image à la fois, dans les mêmes répétitions : 42,9 à 43,0 ms.", pages.BON),
    # le budget tient à trois répétitions sur cinq : ce n'est pas « tenu », et la page dit à combien il est dépassé
    ({"calcul": {LOTS: 10.4}}, appel.PLUS_COURT,
     f"**plus court en un seul appel, budget dépassé**. {OU}, les 5 95e centiles du total en un seul appel (22,2 à 22,3 "
     f"ms) sont tous sous les 5 {FACE}. {SUIVI}2 sur 5 répétitions.", pages.ATTENTION),
    ({"calcul": {LOTS: 42.0}}, appel.PAS_PLUS_COURT,
     f"**pas plus court en un seul appel**. {OU}, les 5 95e centiles du total en un seul appel (43,3 à 43,4 ms) ne sont "
     f"pas tous sous les 5 {FACE} et lus à 0,1 ms. {SUIVI}chacune des 5 répétitions.", pages.CRITIQUE),
    ({"ecartees": {(LOTS, 2): 3}}, appel.NON_SUIVI,
     f"**flux non suivi en un seul appel**. {OU}, en un seul appel, des images sont perdues à 1 sur 5 répétitions.",
     pages.CRITIQUE),
    ({"verdicts": {(LOTS, 4): {"connector/NOK/closed_shutter/2/exp_20250812_154632": "OK"}}}, appel.NON_SUIVI,
     f"**flux non suivi en un seul appel**. {OU}, en un seul appel, les verdicts ne sont pas ceux que ce moteur rend hors "
     "ligne à 1 sur 5 répétitions.", pages.CRITIQUE),
    ({"calcul": {LOTS: 70.0}}, appel.NON_SUIVI,
     f"**flux non suivi en un seul appel**. {OU}, en un seul appel, le 95e centile du total (71,3 ms) dépasse la période "
     "d'une caméra (66,7 ms) à 5 sur 5 répétitions.", pages.CRITIQUE),
    ({"echecs": {(LOTS, 3)}}, appel.INCOMPLETE,
     "**lecture incomplète**. 4 sur 5 répétitions sont mesurées en un seul appel et 5 sur 5 une image à la fois : la "
     "grille ne se lit pas.", None),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocole, etape11, etape5, etape10, tmp_path, imitation, lecture,
                                                  phrase, etat):
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, **imitation)
    assert synthese["lecture"]["etape"] == lecture
    texte, fiche = pages.bloc_journal(mesures, "un_seul_appel"), pages.bloc_avancees(mesures, "etape15")
    assert texte.endswith(GRILLE + phrase), texte[-500:]
    assert f"| {NOM_DE_REFERENCE} | " in texte and f"| **{NOM_DES_LOTS}** | " in texte
    faits = pages._av_un_seul_appel(mesures)
    assert set(pages.LIBELLES_UN_SEUL_APPEL) == set(pages.AV_UN_SEUL_APPEL) == set(appel.LECTURES)
    if lecture == appel.INCOMPLETE:
        # une lecture incomplète ne donne ni fiche ni figure : l'étape reste « à mesurer » dans le README
        assert faits is None and fiche.startswith(FICHE_A_MESURER)
        assert f"Exécutions qui ont échoué, publiées avec leur échec : {NOM_DES_LOTS} (1 échec)." in texte
        return
    libelle = pages.LIBELLES_UN_SEUL_APPEL[lecture]
    assert (faits["etat"], faits["lecture"]) == (etat, libelle) and phrase.startswith(f"**{libelle}**")
    assert fiche.endswith(f"{GRILLE}**{libelle}**.")
    perdues = sum((imitation.get("ecartees") or {}).values())
    assert (f" {perdues} images perdues. " if perdues else " Aucune image perdue. ") in fiche and faits["perdues"] == perdues
    if perdues:
        assert f"| **{NOM_DES_LOTS}** | 1,0 ms | 30,0 à 30,1 ms | 31,3 à 31,4 ms | **35,3 ms** | 0 à {perdues} | " in texte


def test_le_constat_sur_les_instants_complets_s_ecrit_a_cote_et_ne_change_pas_la_lecture(protocole, etape11, etape5,
                                                                                        etape10, tmp_path):
    # les lots incomplets attendent longtemps : pas plus court sur toutes les images, plus court aux instants complets
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, calcul={LOTS: 41.0}, attente=20.0)
    assert synthese["lecture"]["plus_court"] is False and synthese["instants_complets"]["plus_court"] is True
    texte, fiche = pages.bloc_journal(mesures, "un_seul_appel"), pages.bloc_avancees(mesures, "etape15")
    assert ("À côté, hors de la grille : sur une ligne, des caméras qui filment en continu livrent chacune une image à "
            "chaque instant; dans le test, le jeu de données ne garde pas toujours les trois. Aux instants complets, ceux "
            "dont les 3 caméras ont une image traitée (250 instants sur 300), le total en un seul appel est de 42,3 à "
            "42,4 ms à la médiane et de 42,3 à 42,4 ms au 95e centile, contre 28,6 à 28,7 ms et 42,9 à 43,0 ms une image "
            "à la fois. Sur ces seules images, les 5 95e centiles du total en un seul appel sont tous sous les 5 du "
            "traitement une image à la fois. Aux autres instants, la boucle attend un lot qui ne se complète pas : en un "
            "seul appel, les images y attendent 20,0 ms dans la file à la médiane, pour un total de 47,6 à 47,7 ms à la "
            "médiane et de 47,6 à 47,7 ms au 95e centile, contre 14,3 ms et 28,6 à 28,7 ms une image à la fois. La "
            "lecture de l'étape ne se fait pas sur ce constat.") in texte
    # la lecture reste celle de la grille, sur toutes les images, et elle est écrite après le constat
    assert texte.index("À côté, hors de la grille") < texte.index(GRILLE)
    assert texte.endswith(f"{GRILLE}**pas plus court en un seul appel**. {OU}, les 5 95e centiles du total en un seul "
                          f"appel (47,6 à 47,7 ms) ne sont pas tous sous les 5 {FACE} et lus à 0,1 ms. {SUIVI}chacune des "
                          "5 répétitions.")
    assert fiche.endswith("Aux instants où les 3 caméras ont livré une image, hors de la grille : 42,3 à 42,4 ms au 95e "
                          f"centile, contre 42,9 à 43,0 ms. {GRILLE}**pas plus court en un seul appel**.")
    faits = pages._av_un_seul_appel(mesures)
    assert faits["etat"] == pages.CRITIQUE and faits["plus_court"] is False
    # quand le lot coûte autant que trois appels, le constat le dit aussi
    _, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path / "autant", calcul={LOTS: 42.0})
    assert ("Sur ces seules images, les 5 95e centiles du total en un seul appel ne sont pas tous sous les 5 du traitement "
            "une image à la fois.") in pages.bloc_journal(mesures, "un_seul_appel")


def test_un_rejeu_en_retard_est_dit(protocole, etape11, etape5, etape10, tmp_path):
    _, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, retards={(LOTS, 2): 3, (REFERENCE, 4): 9})
    texte = pages.bloc_journal(mesures, "un_seul_appel")
    assert ("Les fils de caméra ont livré 12 images plus d'une demi-période après l'instant prévu, sur l'ensemble des "
            "exécutions, dont 3 pour le traitement que la grille lit : le rejeu lui-même a pris du retard à ces "
            "moments-là.") in texte
    assert "à l'instant prévu, à moins d'une demi-période près" not in texte


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(protocole, etape11, etape5, etape10, tmp_path):
    from scripts import tracer_journal
    _, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path)
    faits = json.loads(json.dumps(pages._av_un_seul_appel(mesures)))
    assert {cle: faits[cle] for cle in ("etat", "lecture", "nom", "repetitions", "budget", "lot_max", "plus_court",
                                         "perdues")} == {
        "etat": pages.ATTENTION, "lecture": "plus court en un seul appel, budget dépassé", "nom": "Core ML INT8",
        "repetitions": 5, "budget": 22.2, "lot_max": 3, "plus_court": True, "perdues": 0}
    for traitement, nom in ((LOTS, "en_un_appel"), (REFERENCE, "une_a_la_fois")):
        assert faits[nom]["p95"] == [attendu(traitement, rang)["p95"] for rang in range(1, 6)]
        assert faits[nom]["complets_p95"] == [attendu(traitement, rang)["complets"] for rang in range(1, 6)]
        assert len(faits[nom]["mediane"]) == 5
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape15"](faits, theme).enregistrer(tmp_path, "etape15", theme)
        assert fichier.stat().st_size > 10_000
    assert pages.TITRES_AVANCEES[15] == "Trois images en un seul appel" and 15 in pages.GRILLE_AVANT_LA_MESURE
    assert set(tracer_journal.FIGURES) == {"bilan", *(f"etape{numero}" for numero in pages.FAITS_AVANCEES)}
    # une synthèse sans les durées par instant (un fichier d'avant ce constat) se trace quand même, sans la ligne à côté
    for nom in ("en_un_appel", "une_a_la_fois"):
        faits[nom]["complets_p95"] = None
    assert tracer_journal.FIGURES["etape15"](faits, "clair").enregistrer(tmp_path, "sans", "clair")


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape11, etape5, publie):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    lisezmoi = (RACINE / "README.md").read_text()
    dossier = appel.dossier_des_mesures(protocole, etape5)
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    fiche = lisezmoi.split("### Étape 15 : les trois images d'un instant en un seul appel\n")[1]
    fiche = fiche.split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]        # sans la fiche suivante
    assert f"(../configs/{PROTOCOLE.name})" in journal and "<!-- debut:avancees etape15 -->" in fiche
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal un_seul_appel -->" in suite) == (not mesuree) == (15 not in ETAPES_JOURNAL)
    assert journal.count("<!-- debut:journal un_seul_appel -->") == 1
    if not mesuree:
        assert "L'étape 15 est déclarée" in suite and A_MESURER in suite and f"`{mesure['commande']} mesurer`" in suite
        assert FICHE_A_MESURER in fiche and "(docs/amelioration_continue.md#la-suite)" in fiche
        # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
        # ce que la déclaration écrit à la main de l'étape 11 se retrouve dans ses mesures publiées
        e11 = protocole["etape_11"]
        s = json.loads((publie / e11["dossier"] / e11["synthese"]).read_text())
        lue, budget = s["combinaisons"][f"{e11['traitement']}/{e11['arrivee']}"], s["budget_ms_par_image"]
        rangs = lue["total_par_rang_de_service"]
        assert ("à la médiane, la première image servie a son résultat dans le budget, la troisième attend le calcul des "
                "deux autres, et le 95e centile du total dépasse le double du budget") in suite
        assert max(rangs["1"]) <= budget < min(rangs["2"]) < min(rangs["3"]) and min(lue["total"]["p95"]) > 2 * budget
        assert "il faudrait le lot de trois images en moins de temps que deux images n'en prennent aujourd'hui" in suite
        assert budget < 2 * min(lue["calcul"]["mediane"])
        assert "le budget n'est pas attendu" in suite and "le budget n'est pas attendu" in fiche
        assert "Dans le test, près d'un instant sur quatre n'a pas ses trois images" in suite
        detail = rep.lire_le_detail(publie / e11["dossier"] / e11["detail"].format(numero=1))
        images = next(e["images"] for e in detail["executions"]
                      if (e["traitement"], e["arrivee"]) == (e11["traitement"], e11["arrivee"]))
        tailles = Counter(Counter(image[0] for image in images).values())
        assert 0.2 < 1 - tailles[etape11["flux"]["cameras"]] / sum(tailles.values()) < 0.25
        # les réglages cités sont ceux du protocole, et le contrôle simulé de l'étape 11 n'est pas rejoué
        reglage = protocole["traitements"][LOTS]
        assert (reglage["lot_max"], reglage["regroupement_ms"]) == (3, 10.0)
        assert "Le lot, de 3 images au plus, et l'attente qui le complète, de 10 ms au plus" in suite
        assert "le contrôle décalé de l'étape 11, simulé, n'est pas rejoué" in suite
        assert "Rien n'est exporté ni réentraîné" in suite and "Rien n'est exporté ni réentraîné" in fiche
    assert "temps réel" not in suite and "temps réel" not in fiche
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == protocole["repetitions"]["nombre"]
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()


def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape11, etape5, etape10, publie):
    mesure, dossier = protocole["mesure"], appel.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 15 pas encore mesurée")
    fusion = appel.protocole_du_flux(protocole, etape11)
    publies = flux.rapports_publies(fusion, etape5)
    assert [rapport["numero"] for rapport, _ in publies] == list(range(1, protocole["repetitions"]["nombre"] + 1))
    lu = flux.lire_l_etape_10(fusion, etape5)
    budget, periode, decimales = flux.budget_ms(etape5), flux.periode_ms(fusion), flux.decimales_de_la_grille(fusion)
    for rapport, detail in publies:
        ecarts, _ = flux.ecarts_avec_le_detail(rapport, detail, lu["verdicts"], budget, periode, decimales)
        assert ecarts == [], rapport["numero"]
        assert rapport["complete"] and "limite_passages" not in rapport and not rapport["meta"]["code"]["modifie"]
        assert rapport["ordre"] == protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        # les modèles sont les fichiers de l'étape 10, les mêmes pour les deux traitements, avec le seuil qu'elle a choisi
        assert rapport["modeles"] == {moteur: {etape: modele["sha256"] for etape, modele in etapes.items()}
                                      for moteur, etapes in lu["fiche"]["modeles"].items()
                                      if moteur in {fusion["traitements"][nom]["moteur"] for nom in (REFERENCE, LOTS)}}
        assert all(e["seuil"] == lu["seuils"][e["moteur"]] for e in rapport["executions"] if "seuil" in e)
        # un lot par instant, jamais plus d'images que de caméras; aucun nom de processus, aucun chemin de la machine
        lots = next(e for e in detail["executions"] if e["traitement"] == LOTS)
        assert sum(lots["lots"]) == len(lots["images"]) and max(lots["lots"]) <= protocole["traitements"][LOTS]["lot_max"]
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *fusion["etat_de_la_machine"]["releves"]}
        assert "/Users/" not in json.dumps(rapport)
    attendue = appel.synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                              json.loads((publie / etape11["etape_10"]["dossier"]
                                          / etape10["mesure"]["synthese"]).read_text()),
                              json.loads((publie / protocole["etape_11"]["dossier"]
                                          / protocole["etape_11"]["synthese"]).read_text()),
                              [detail for _, detail in publies])
    assert json.loads((dossier / mesure["synthese"]).read_text()) == attendue


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etape11, etape5,
                                                                                           publie):
    """« Réaliser », « Agir », « La suite » et la fiche du README sont écrits à la main, sans durée mesurée : chaque
    constat qu'ils donnent se relit ici dans la synthèse, les rapports et le détail publiés."""
    mesure, dossier = protocole["mesure"], appel.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 15 pas encore mesurée")
    s = json.loads((dossier / mesure["synthese"]).read_text())
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count('<a id="{0}" name="{0}"></a>'.format(ETAPES_JOURNAL[15])) == 1
    etape = journal.split("### Étape 15 : les trois images d'un instant en un seul appel\n")[1].split("\n## ")[0]
    planifier = etape.split("**Planifier.**")[1].split("**Réaliser.**")[0]
    realiser = etape.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = etape.split("<!-- debut:journal un_seul_appel -->")[1].split("<!-- fin:journal -->")[0]
    agir = etape.split("**Agir.**")[1].split("\nCommits : ")[0]
    suite = journal[journal.index("## La suite"):]
    fiche = (RACINE / "README.md").read_text().split("### Étape 15 : les trois images d'un instant en un seul appel\n")[1]
    fiche = fiche.split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    decision = fiche.split("**La décision.**")[1]
    prevues, budget = s["repetitions_prevues"], s["budget_ms_par_image"]
    ref, lots = (s["combinaisons"][f"{nom}/{s['lecture']['arrivee']}"] for nom in (REFERENCE, LOTS))
    details = [rep.lire_le_detail(dossier / mesure["detail"].format(numero=n)) for n in range(1, prevues + 1)]

    def execution(detail, traitement):
        return next(e for e in detail["executions"] if e["traitement"] == traitement)

    def lu(valeurs):                                                            # les durées se lisent à 0,1 ms
        return [round(x, 1) for x in valeurs]
    # la lecture, telle quelle, et ce qui la fait : les deux séries se chevauchent, dans moins d'une milliseconde
    assert s["lecture"]["etape"] == appel.PAS_PLUS_COURT and s["lecture"]["plus_court"] is False
    assert agir.strip().startswith("Pas plus court en un seul appel.")
    assert "**pas plus court en un seul appel**" in verifier and "**pas plus court en un seul appel**" in fiche
    assert max(lu(lots["total"]["p95"])) >= min(lu(ref["total"]["p95"]))
    dix = ref["total"]["p95"] + lots["total"]["p95"]
    assert len(dix) == 10 and max(dix) - min(dix) < 1.0
    assert "les deux séries se chevauchent, et les dix valeurs tiennent en moins d'une milliseconde" in agir
    # « le flux est suivi des deux façons », « le budget par image ne tient ni d'une façon ni de l'autre »
    for traitement in (ref, lots):
        conditions = traitement["conditions"]
        assert traitement["lecture"] == flux.SUIVI and traitement["mesurees"] == prevues and traitement["echecs"] == 0
        assert conditions["aucune_image_perdue"] == conditions["memes_verdicts"] == prevues
        assert conditions["avant_l_image_suivante"] == prevues and conditions["budget_par_image"] == 0
    assert "Le flux est suivi des deux façons" in agir and "ni d'une façon ni de l'autre, à aucune répétition" in agir
    # « pour chaque pièce les deux traitements rendent le même verdict […] avec le même score »
    for detail in details:
        pieces = [[(p["sources"], p["verdict"], round(p["score"], 2)) for p in execution(detail, nom)["pieces"]]
                  for nom in (REFERENCE, LOTS)]
        assert pieces[0] == pieces[1] and len(pieces[0]) == s["passages"]
    assert "rendent le même verdict, celui que ce moteur rend hors ligne, avec le même score" in agir
    # « un lot de trois images coûte presque trois calculs d'une image », ici comme dans la fiche du README
    for detail in details:
        seule = sorted(image[3] for image in execution(detail, REFERENCE)["images"])
        par_lot, images = execution(detail, LOTS), iter(execution(detail, LOTS)["images"])
        de_trois = sorted(membres[0][3] for membres in ([next(images) for _ in range(taille)] for taille in par_lot["lots"])
                          if len(membres) == 3)
        assert 2.8 < de_trois[len(de_trois) // 2] / seule[len(seule) // 2] < 3.0
    assert "un lot de trois images coûte presque trois calculs d'une image" in agir
    assert "un lot de trois images coûte presque trois calculs d'une image" in decision
    # avec les poids PyTorch, à l'étape 11 : « deux calculs d'une image seule environ, et non trois »
    e11 = json.loads((publie / protocole["etape_11"]["dossier"] / protocole["etape_11"]["synthese"]).read_text())
    par_lots_11 = e11["combinaisons"][f"{protocole['etape_11']['traitement_par_lots']}/{s['lecture']['arrivee']}"]
    serie_11 = e11["combinaisons"][f"pytorch_serie/{s['lecture']['arrivee']}"]
    assert all(1.9 < a / b < 2.1 for a, b in zip(par_lots_11["calcul"]["mediane"], serie_11["calcul"]["mediane"]))
    assert all(2.8 < a / b < 3.0 for a, b in zip(lots["calcul"]["mediane"], ref["calcul"]["mediane"]))
    assert "valait deux calculs d'une image seule environ, et non trois" in agir
    # l'ordre de sortie : une image à la fois, la première dans le budget, puis chacune attend; en un seul appel, les
    # trois sortent ensemble, à moins d'une milliseconde du moment où la troisième sortait déjà
    rangs, ensemble = ref["total_par_rang_de_service"], lots["total_par_rang_de_service"]
    assert max(lu(rangs["1"])) <= budget < min(lu(rangs["2"])) < max(lu(rangs["2"])) < min(lu(rangs["3"]))
    for numero in range(prevues):
        assert all(abs(ensemble[rang][numero] - rangs["3"][numero]) < 1.0 for rang in ("1", "2", "3"))
    assert "à moins d'une milliseconde près, le moment où la troisième image servie sortait déjà" in agir
    assert "quand le troisième sortait déjà" in decision
    # « plus aucune image ne reste dans le budget, alors qu'un peu plus d'une sur trois y restait »
    assert not any(lots["images_sous_le_budget"])
    parts = [dedans / traitees for dedans, traitees in zip(ref["images_sous_le_budget"], ref["images"]["traitees"])]
    assert all(1 / 3 < part < 0.4 for part in parts)
    assert "Plus aucune image ne reste dans le budget, alors qu'un peu plus d'une sur trois y restait" in agir
    # « la médiane du total monte de moitié environ »; « deux résultats sur trois sortaient plus tôt »
    assert all(1.4 < a / b < 1.6 for a, b in zip(lots["total"]["mediane"], ref["total"]["mediane"]))
    assert "la médiane du total monte de moitié environ" in agir
    assert all(max(rangs[rang]) < min(min(ensemble[autre]) for autre in ensemble) - 10 for rang in ("1", "2"))
    assert "deux résultats sur trois sortaient plus tôt" in agir
    # le constat à côté dit la même chose, et ce n'est pas sur les instants incomplets que le 95e centile se lit
    assert s["instants_complets"]["plus_court"] is False
    complets, incomplets = lots["instants"][appel.COMPLETS], lots["instants"][appel.INCOMPLETS]
    assert max(lu(complets["total"]["p95"])) >= min(lu(ref["instants"][appel.COMPLETS]["total"]["p95"]))
    assert "ne sont pas non plus tous sous ceux de la référence" in agir
    autres = ref["instants"][appel.INCOMPLETS]
    assert min(incomplets["file"]["mediane"]) > 10 > 1 > max(autres["file"]["mediane"])
    assert min(incomplets["total"]["mediane"]) > max(autres["total"]["mediane"])
    assert min(incomplets["total"]["p95"]) > max(autres["total"]["p95"])
    assert all(a < b for a, b in zip(incomplets["total"]["p95"], complets["total"]["p95"]))
    assert "leur 95e centile reste sous celui des instants complets à chaque répétition" in agir
    assert "peut se lire sur elles" in a_plat(PROTOCOLE.read_text()) and "alors que le protocole l'envisageait" in agir
    # « plus longtemps que le réglage ne le demande, ici comme avec les poids PyTorch à l'étape 11 »; les instants
    # complets, eux, n'attendent pas, et leur constat est celui de la grille
    assert min(incomplets["file"]["mediane"]) > protocole["traitements"][LOTS]["regroupement_ms"]
    assert "ces images ont attendu 15,1 ms dans la file à la médiane" in a_plat(PROTOCOLE.read_text())
    assert max(complets["file"]["mediane"]) < 1.0
    assert "plus longtemps que le réglage ne le demande, ici comme avec les poids PyTorch à l'étape 11" in agir
    assert "la mesure ne dit pas pourquoi, et la lecture n'en dépend pas" in agir
    # « la référence […] retrouve à moins d'une milliseconde la médiane et le 95e centile que l'étape 11 a publiés »
    rappel = s["etape_11"]["total"]
    for duree in ("mediane", "p95"):
        assert max(ref["total"][duree]) - rappel[duree]["min"] < 1.0 and rappel[duree]["max"] - min(ref["total"][duree]) < 1.0
    assert "retrouve à moins d'une milliseconde la médiane et le 95e centile que l'étape 11 a publiés" in agir
    # ce qui suit la mesure, comme le protocole le fixait : rien n'est proposé, et le tableau ne change pas
    assert "l'hypothèse est écartée et reste écrite, avec sa mesure" in a_plat(PROTOCOLE.read_text())
    assert ("l'hypothèse est écartée et reste écrite, avec sa mesure : le traitement en un seul appel n'est pas "
            "proposé") in agir
    assert "Le traitement en un seul appel n'est pas proposé" in decision
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[15]})" in decision
    # les réglages cités sont ceux du protocole; ce que l'étape ne dit pas est dit
    reglage = protocole["traitements"][LOTS]
    assert (reglage["lot_max"], reglage["regroupement_ms"]) == (3, 10.0)
    assert "pour un lot de trois images au plus et une attente de dix millisecondes au plus" in agir
    assert "Le lot, de 3 images au plus, et l'attente qui le complète, de 10 ms au plus" in planifier
    assert "un modèle exporté pour un lot n'a pas été essayé, ni un autre moteur" in agir
    assert "Aucune caméra n'est branchée" in agir
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert agir.count("temps réel") == 1 and "La chaîne n'est pas présentée comme temps réel." in agir
    assert "temps réel" not in planifier + realiser + verifier + suite + fiche
    # « Réaliser » : le code publié, sans modification, l'ordre écrit, dix exécutions, aucune interrompue ni en échec
    publies = flux.rapports_publies(appel.protocole_du_flux(protocole, etape11), etape5)
    assert [rapport["ordre"] for rapport, _ in publies] == protocole["ordre"]["repetitions"]
    assert sum(len(rapport["executions"]) for rapport, _ in publies) == 10
    assert all(rapport["complete"] and not rapport["meta"]["code"]["modifie"] for rapport, _ in publies)
    commits = etape.split("\nCommits : ")[1]
    code = {rapport["meta"]["code"]["commit"] for rapport, _ in publies}
    assert len(code) == 1 and f"code [`{code.pop()[:7]}`]" in commits
    assert "chaque rapport note le commit du code, celui de la commande publiée, sans modification" in realiser
    assert "les dix exécutions ont suivi l'ordre écrit dans le protocole" in realiser
    assert s["repetitions_mesurees"] == prevues and s["memes_modeles"] is True and not list(dossier.glob("*abandonnee*"))
    assert "Aucune répétition n'a été interrompue et aucune exécution n'a échoué." in realiser
    assert f"`{mesure['commande']} relire`" in realiser
    # « La suite » ne déclare plus l'étape : elle ferme la piste des lots avec Core ML et nomme ce qui reste, non mesuré
    assert "L'étape 15 est déclarée" not in suite and "L'étape 15 ferme une piste" in suite
    assert "un traitement par lots avec Core ML" in suite and "ce traitement n'est pas proposé" in suite
    assert "un modèle exporté pour un lot de trois images" in suite and "une copie du moteur par caméra" in suite
    assert "Ni l'une ni l'autre n'a été mesurée" in suite
    assert "des dimensions libres, qui peuvent écarter le moteur neuronal" in a_plat(PROTOCOLE.read_text())
