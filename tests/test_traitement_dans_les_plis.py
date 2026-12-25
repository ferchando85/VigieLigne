"""L'étape 21 du journal (le traitement proposé dans les plis).

D'abord son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 11, 13 et 20; seuls
changent les modèles qui jugent et les passages qu'ils jugent; les répétitions et leur ordre sont fixés dans chaque
pli; la grille se lit sur les 4 plis réunis; ce qui est relevé à côté est fixé d'avance; et ce qu'il dit connu
d'avance se retrouve dans les mesures publiées des étapes 11, 13 et 20.
"""
import json
import random
import re
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RACINE = Path(__file__).resolve().parents[1]
RESULTATS = RACINE / "resultats"
PROTOCOLE = RACINE / "configs" / "traitement_dans_les_plis.toml"
LECTURES = {"confirme_budget_tenu", "confirme_budget_depasse", "non_confirme", "incomplete"}
REFERENCE, LU = "coreml_int8_decodage_decale", "coreml_int8_processus_320_recadrage_fils"
MOTEUR_REFERENCE, MOTEUR_LU = "coreml_int8", "coreml_int8_320"
CHAINE_REFERENCE, CHAINE_LUE = "640_640", "320_640"
PLIS = ["supervised_all_fold0", "supervised_all_fold1", "supervised_all_fold2", "supervised_all_fold3"]
COLONNES = ["chaine", "etape1", "etape1_preparation", "etape1_moteur", "etape1_suite", "recadrage", "etape2",
            "etape2_preparation", "etape2_moteur", "etape2_suite", "appels_etape2"]


def a_plat(texte):
    """Les commentaires du protocole sur une seule ligne : une phrase s'y retrouve où qu'elle soit coupée."""
    return re.sub(r"\s+", " ", " ".join(ligne.lstrip("#") for ligne in texte.splitlines() if ligne.startswith("#")))


def plage(valeurs):
    """La plus petite et la plus grande valeur, comme les pages les écrivent : à 0,1 ms, avec une virgule."""
    bas, haut = (f"{valeur:.1f}".replace(".", ",") for valeur in (min(valeurs), max(valeurs)))
    return bas if bas == haut else f"{bas} à {haut}"


def lire(nom):
    return tomllib.loads((RACINE / "configs" / nom).read_text())


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    return lire(protocole["etape_11"]["protocole"])


@pytest.fixture(scope="module")
def etape13(protocole):
    return lire(protocole["etape_13"]["protocole"])


@pytest.fixture(scope="module")
def etape20(protocole):
    return lire(protocole["etape_20"]["protocole"])


@pytest.fixture(scope="module")
def texte():
    return a_plat(PROTOCOLE.read_text())


# ------------------------------------------------------------------ le protocole, écrit avant la mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_11_13_et_20(protocole, etape11, etape13, etape20):
    assert protocole["mesure"]["etape_du_journal"] == 21
    assert protocole["mesure"]["commande"] == "python scripts/banc_traitement_plis.py"
    # le flux, la chaîne en ligne, l'arrivée, l'état de la machine, les plis et leurs passages se lisent ailleurs
    for section in ("flux", "arrivees", "etat_de_la_machine", "etape_5", "etape_10", "chaines", "recadrage"):
        assert section not in protocole
    assert set(protocole["plis"]) == {"ou", "modeles", "passages"}
    e11, e13, e20 = protocole["etape_11"], protocole["etape_13"], protocole["etape_20"]
    assert e11["protocole"] == "latence_flux.toml" and e11["arrivee"] in etape11["arrivees"]["noms"]
    assert (e11["protocole"], e11["arrivee"]) == (etape20["etape_11"]["protocole"], etape20["etape_11"]["arrivee"])
    assert etape13["plis"]["noms"] == PLIS and etape13["plis"]["passages_de_test"] == [24, 24, 24, 22]
    assert e13["dossier"] == etape13["mesure"]["dossier"] and e13["modeles"] == etape13["mesure"]["modeles"]
    assert e13["rapport"] == etape13["mesure"]["rapport"]
    assert (e13["reference"], e13["chaine"]) == (CHAINE_REFERENCE, CHAINE_LUE)
    assert e13["reference"] == etape13["chaines"]["reference"] and e13["chaine"] in etape13["chaines"]["a_cote"]
    assert e20["dossier"] == etape20["mesure"]["dossier"] and e20["synthese"] == etape20["mesure"]["synthese"]
    # la mesure s'écrit dans des dossiers à elle
    dossiers = {lire(chemin.name)["mesure"]["dossier"] for chemin in (RACINE / "configs").glob("*.toml")
                if chemin != PROTOCOLE and "dossier" in lire(chemin.name).get("mesure", {})}
    assert protocole["mesure"]["dossier"] == "traitement_dans_les_plis" not in dossiers


def test_seuls_changent_les_modeles_qui_jugent_et_les_passages(protocole, etape11, etape13, etape20, texte):
    t = protocole["traitements"]
    assert (t["reference"], t["lus"]) == (REFERENCE, [LU])
    # le traitement lu est celui que l'étape 20 a lu, pris dans son protocole : ce fichier ne le redéfinit pas
    assert LU not in t and etape20["traitements"]["lus"] == [LU] == [protocole["etape_20"]["traitement"]]
    du_lu = etape20["traitements"][LU]
    assert (du_lu["moteur"], du_lu["chaine"], du_lu["copies"], du_lu["recadrage"]) == (MOTEUR_LU, CHAINE_LUE, "processus", "fils")
    # la référence est la chaîne publiée de l'étape 11, une seule copie, avec le rejeu du traitement lu
    publiee = etape11["traitements"][protocole["etape_11"]["traitement"]]
    reference = t[REFERENCE]
    assert protocole["etape_11"]["traitement"] == "coreml_int8" == publiee["moteur"] == MOTEUR_REFERENCE
    assert {cle: reference[cle] for cle in publiee} == publiee and "copies" not in reference
    assert set(reference) == set(publiee) | {"chaine", "decodage_apres_periodes"}
    assert reference["chaine"] == CHAINE_REFERENCE
    assert reference["decodage_apres_periodes"] == du_lu["decodage_apres_periodes"] == 0.5
    # avec une seule copie, le décodage tombe encore pendant le calcul de la dernière image : le protocole le dit
    assert "le décodage de l'image suivante tombe encore pendant le calcul de la dernière" in texte
    assert "la grille ne lit la référence que pour la condition (e)" in texte
    assert "Rien n'est exporté ni réentraîné ici" in texte
    assert "cette étape ne dit pas si chacun tient dans les plis, elle dit si leur somme y tient" in texte


def test_les_repetitions_et_leur_ordre_sont_fixes_dans_chaque_pli(protocole, etape11, texte):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    noms, arrivee = [REFERENCE, LU], protocole["etape_11"]["arrivee"]
    assert nombre == 3 and protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    assert list(ordre["plis"]) == PLIS and "repetitions" not in ordre
    # chaque répétition de chaque pli rejoue les deux exécutions, une fois chacune
    toutes = [repetition for pli in PLIS for repetition in ordre["plis"][pli]]
    assert all(len(ordre["plis"][pli]) == nombre for pli in PLIS) and len(toutes) == 12
    for repetition in toutes:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # la première répétition du premier pli suit le tirage annoncé; chaque suivante commence par l'autre traitement
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 21 and "random.Random(21).sample(traitements, 2)" in ordre["tirage"]
    assert toutes == [[f"{premiere[(rang + cran) % 2]}/{arrivee}" for rang in range(2)] for cran in range(len(toutes))]
    # aucune exécution n'est toujours rejouée à la même place, dans aucun pli
    for pli in PLIS:
        for place in range(2):
            assert {repetition[place] for repetition in ordre["plis"][pli]} == {f"{nom}/{arrivee}" for nom in noms}
    assert "soit 12 répétitions et 24 exécutions" in texte
    assert "chaque répétition suivante, d'un pli au suivant aussi, commence par l'autre traitement" in texte
    assert "Une répétition complète n'est jamais refaite" in texte and "aucune n'est écartée, aucune n'est choisie" in texte


def test_la_grille_se_lit_sur_les_4_plis_reunis(protocole, etape11, texte):
    lecture = protocole["lecture"]
    assert LECTURES <= set(lecture) and lecture["sur"] == "les 4 plis réunis"
    assert (lecture["traitements"], lecture["reference"]) == ([LU], REFERENCE)
    assert (lecture["arrivee"], lecture["duree"], lecture["centile"]) == ("simultanee", "total", 95)
    # les quatre conditions de l'étape 11, telles quelles, puis « plus court » dans chaque pli
    assert lecture["conditions"] == [*etape11["lecture"]["conditions"], "plus_court"]
    for condition in ("aucune_image_perdue", "avant_l_image_suivante", "budget_par_image"):
        assert lecture[condition] == etape11["lecture"][condition] or condition == "aucune_image_perdue"
    assert "le verdict que la chaîne publiée rend hors ligne dans ce pli (étape 13)" in lecture["memes_verdicts"]
    assert "dans chacun des 4 plis" in lecture["confirme_budget_tenu"] and "budget par image" in lecture["confirme_budget_tenu"]
    assert "dans chacun des 4 plis" in lecture["confirme_budget_depasse"]
    assert "dans un pli au moins" in lecture["non_confirme"] and "dans un pli au moins" in lecture["incomplete"]
    # ce que le hasard seul donnerait est écrit, et se recalcule : 3 valeurs sous 3 autres, puis dans les 4 plis
    from math import comb
    assert comb(6, 3) == 20 and comb(6, 3) ** 4 > 100_000
    assert "1 fois sur 20 dans un pli, et dans les 4 plis à la fois moins d'une fois sur 100 000" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "« Incomplète » : moins de 3 répétitions mesurées dans un pli au moins" in texte
    # ce qui suit la mesure est fixé pour chaque lecture, et rien n'est adopté dans cette étape
    assert "l'adopter reste une étape à elle, décidée à part" in texte
    assert "le traitement n'est plus proposé tel quel" in texte
    assert "la chaîne publiée, ses commandes et ses mesures ne changent pas, et le tableau du journal non plus" in texte


def test_ce_qui_est_releve_a_cote_est_fixe_d_avance(protocole, etape20):
    assert protocole["parts"]["colonnes"] == COLONNES == etape20["parts"]["colonnes"]
    assert protocole["parts"]["familles"] == etape20["parts"]["familles"]
    assert protocole["parts"]["releve"] == etape20["parts"]["releve"] == "inspection.parts_du_calcul:ChaineChronometree"
    assert protocole["parts"]["a_cote"] == ["calcul", "recadrage"] and protocole["parts"]["regle"].startswith("aucune")
    assert protocole["livraisons"]["colonnes"] == etape20["livraisons"]["colonnes"]
    assert protocole["livraisons"]["regle"].startswith("aucune")
    assert protocole["instants_complets"] == {cle: etape20["instants_complets"][cle]
                                              for cle in ("images", "duree", "centile", "pourquoi")}
    assert set(protocole["a_cote"]) == {"par_pli", "reference"}


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, etape13, texte):
    e11, e13, e20 = protocole["etape_11"], protocole["etape_13"], protocole["etape_20"]
    # l'étape 13 : hors ligne, la chaîne du traitement lu rend dans les 4 plis chaque verdict de la chaîne publiée
    rapport = json.loads((RESULTATS / e13["dossier"] / e13["rapport"]).read_text())
    bilan = rapport["bilan"][e13["chaine"]]
    assert bilan["passages"] == bilan["verdicts_identiques"] == 94 == sum(etape13["plis"]["passages_de_test"])
    assert bilan["defectueuses_perdues"] == bilan["conformes_perdues"] == 0 and bilan["conformes"] == 14
    assert "pour chacun des 94 passages de test, elle rend le verdict de la chaîne à 640 px du même pli" in texte
    assert "les passages de test du pli : 24, 24, 24 et 22" in texte
    assert "leurs 20 passages défectueux sont ceux du test" in texte and "9 des 14 passages conformes" in texte
    assert all(sum(p["verite"] == "NOK" for p in rapport["plis"][pli]["chaines"][e13["chaine"]]["passages"]) == 20
               for pli in PLIS)
    # l'étape 20 : le traitement lu, sur le découpage principal
    synthese_20 = json.loads((RESULTATS / "supervised_all" / e20["dossier"] / e20["synthese"]).read_text())
    c = synthese_20["combinaisons"][f"{LU}/{e11['arrivee']}"]
    assert synthese_20["passages"] == 25 and "sur les 25 passages de test du découpage principal" in texte
    assert f"un total de {plage(c['total']['mediane'])} ms à la médiane et de {plage(c['total']['p95'])} ms au 95e centile, " \
           "aucune image perdue, les mêmes verdicts" in texte
    assert f"le 95e centile du total y est de {plage(c['total']['p95'])} ms" in texte
    assert c["lecture"] == "tenu" and sum(c["images"]["ecartees_tampon_plein"]) == 0
    assert f"pour un budget de {str(synthese_20['budget_ms_par_image']).replace('.', ',')} ms par image" in texte
    # l'étape 11 : la chaîne publiée, une seule copie
    flux_11 = lire(e11["protocole"])["mesure"]
    synthese_11 = json.loads((RESULTATS / "supervised_all" / flux_11["dossier"] / flux_11["synthese"]).read_text())
    c = synthese_11["combinaisons"][f"{e11['traitement']}/{e11['arrivee']}"]
    assert f"un total de {plage(c['total']['mediane'])} ms à la médiane et de {plage(c['total']['p95'])} ms au 95e centile, " \
           "flux suivi, budget dépassé" in texte
    assert c["lecture"] == "suivi"
    # avec une seule copie, le calcul des trois images d'un instant dépasse la demi-période
    assert 3 * min(c["calcul"]["mediane"]) > synthese_11["periode_ms"] / 2
    assert "ne dépasse pas la période d'une caméra, 66,7 ms" in texte and synthese_11["periode_ms"] == 66.7
    # ce qui n'a pas été regardé : aucun flux rejoué dans un pli
    assert "aucun flux n'a été rejoué avec les modèles d'un pli" in texte
    assert not any((RESULTATS / pli / protocole["mesure"]["dossier"]).exists() for pli in PLIS) \
        or (RESULTATS / protocole["mesure"]["dossier"] / protocole["mesure"]["synthese"]).exists()


def test_le_protocole_dit_ce_que_la_mesure_ne_dira_pas(texte):
    for phrase in ("Les plis ne jugent pas des pièces défectueuses nouvelles",
                   "Chaque pli n'a qu'un entraînement, d'une seule graine",
                   "pas avec un autre modèle", "aucune caméra n'est branchée",
                   "ce que plusieurs fils donnent dépend des cœurs libres",
                   "pas qu'il en ira de même sur d'autres pièces",
                   "Aucun nom de processus n'est relevé ni publié",
                   "Aucune évaluation hors ligne n'est refaite"):
        assert phrase in texte
    # la seule phrase qui parle de temps réel est celle qui dit que la chaîne ne l'est pas
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte


# ====================================================================== le code, sans Core ML ni jeu de données

import os  # noqa: E402
import shutil  # noqa: E402

from inspection import copies_du_moteur, flux, parts_du_calcul, pixels_plis, recadrage_fils  # noqa: E402
from inspection import traitement_plis as etape  # noqa: E402
from scripts import banc_flux  # noqa: E402
from scripts import banc_traitement_plis as commande  # noqa: E402
from tests.imitation import PASSAGES, fabriquer  # noqa: E402
from tests.test_latence_flux import releve  # noqa: E402
from tests.test_parts_du_calcul import IMITATION  # noqa: E402

INSTANTS, FILE, BOUCLE, REMISE = 12, 0.2, 0.3, 0.4      # ce que le rejeu d'imitation donne à chaque image
CALCUL = {REFERENCE: 14.0, LU: 11.0}                    # le calcul d'une image, en ms, pour chaque traitement
RECADRAGE = {REFERENCE: 4.0, LU: 0.9}


@pytest.fixture(scope="module")
def protocoles():
    return etape.charger_protocoles()


@pytest.fixture(scope="module")
def lus(protocoles):
    """Ce que l'étape relit de l'étape 13 dans les mesures publiées : fiche, seuils et verdicts de chaque pli."""
    protocole, etape11, _, _ = protocoles
    return etape.lire_l_etape_13(protocole, etape11)


def preparer(racine):
    """Ce que l'étape relit des étapes 13 et 20, mis dans `racine` sans le copier."""
    for dossier in ("moins_de_pixels_plis", "supervised_all"):
        if not (racine / dossier).exists():
            (racine / dossier).symlink_to(RESULTATS / dossier)
    return racine


def faux_verifier(protocole, etape11, etape5, dossier_poids=None, racine=None, configs=None):
    return {pli: {moteur: {etape_: f"{pli}/{etape_}_{moteur}" for etape_ in ("etape1", "etape2")}
                  for moteur in (MOTEUR_REFERENCE, MOTEUR_LU)} for pli in PLIS}


def parts_d_imitation(une, recadrage_ms):
    """Les parts d'une image d'imitation dont le calcul prend `une` ms et le recadrage `recadrage_ms`, dans l'ordre
    des colonnes."""
    chaine = une - REMISE
    etape1 = 1.0 + 3.0 + 0.5 + 0.2
    etape2 = chaine - etape1 - recadrage_ms - 0.1
    return [round(valeur, 3) for valeur in (chaine, etape1, 1.0, 3.0, 0.5, recadrage_ms, etape2, 0.8,
                                            etape2 - 0.8 - 0.6 - 0.2, 0.6)] + [1]


def faux_rejeu(lus, calcul=None, echecs=(), ecartees=None, verdicts=None, recus=None):
    """Un remplaçant de traitement_plis.executer_dans_un_processus : ce qu'un rejeu relèverait dans un pli si le
    calcul d'une image prenait `calcul[traitement]` ms (plus 0,01 ms par répétition et 0,1 ms par rang de pli). Avec
    une copie par caméra, aucune image n'attend; avec une seule copie, chaque image attend celles de son instant
    servies avant elle. echecs, ecartees, verdicts : par (pli, traitement, rang de la répétition). `recus` : la liste
    où noter le pli, les fichiers de modèles et le seuil donnés à chaque rejeu."""
    calcul, appels = {**CALCUL, **(calcul or {})}, {}

    def executer(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
        pli = etape5["mesure"]["decoupage"]
        rang = appels[(pli, traitement)] = appels.get((pli, traitement), 0) + 1
        if recus is not None:
            recus.append((pli, traitement, modeles, seuil, limite))
        if (pli, traitement, rang) in echecs:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        reglage = protocole["traitements"][traitement]
        attendus = lus[pli]["verdicts"][reglage["moteur"]]
        cles, une = sorted(attendus)[:limite], calcul[traitement] + 0.01 * rang + 0.1 * PLIS.index(pli)
        par_image, parts, livraisons, tic = [], [], [], 0
        for _ in cles:
            for instant in range(INSTANTS):
                tic += 1
                for camera in range(min(3, INSTANTS - instant)):  # les deux derniers instants : deux images, puis une
                    file = FILE if reglage.get("copies") else FILE + camera * une
                    par_image.append([tic, camera, file, une, file + une + BOUCLE])
                    parts.append(parts_d_imitation(une, RECADRAGE[traitement]))
                    livraisons.append([tic, camera, 13.0 + 0.1 * camera, 0.05 + 0.02 * camera])
            tic += 15
        change = (verdicts or {}).get((pli, traitement, rang), {})
        pieces = [{"numero": numero, "sources": [cle], "verdict": change.get(cle, attendus[cle]), "score": 0.5,
                   "scores": {}, "camera_decisive": None, "alerte_apres_ms": 310.0 if attendus[cle] == "NOK" else None,
                   "delai_verdict_ms": 512.0 + rang} for numero, cle in enumerate(cles, 1)]
        perdues = (ecartees or {}).get((pli, traitement, rang), 0)
        brut = {"traitement": traitement, "arrivee": arrivee, "moteur": reglage["moteur"],
                "materiel": "Imitation (processeur et moteur neuronal)", "seuil": seuil, "debut": "2026-12-23 09:00:00",
                "flux_s": 86.4, "passages": cles,
                "images": {"livrees": len(par_image) + perdues, "ecartees_tampon_plein": perdues, "livrees_en_retard": 0,
                           "recues": len(par_image), "traitees": len(par_image), "immobiles": 0, "hors_ordre": 0,
                           "convoyeur_vide": 9},
                "par_image": par_image, "pieces": pieces, "parts": {"colonnes": list(COLONNES), "images": parts},
                "livraisons": livraisons, "decodage_apres_periodes": reglage["decodage_apres_periodes"]}
        if reglage.get("copies"):
            brut["copies"] = {"nombre": 3, "dans": reglage["copies"]}
        return brut
    return executer


def p95_attendu(traitement, pli, rang, calcul=None):
    """Le 95e centile du total que le rejeu d'imitation donne : avec une copie par caméra, toutes les images ont le
    même total; avec une seule copie, c'est celui de la troisième image servie d'un instant."""
    une = {**CALCUL, **(calcul or {})}[traitement] + 0.01 * rang + 0.1 * PLIS.index(pli)
    return round(FILE + (1 if traitement == LU else 3) * une + BOUCLE, 2)


def mesurer(protocoles, lus, racine, executer=None, **options):
    protocole, etape11, etape5, _ = protocoles
    return etape.mesurer(protocole, etape5, etape11, preparer(racine), travail=racine / "travail",
                         executer=executer or faux_rejeu(lus), relever=releve(), verifier=faux_verifier, **options)


def relire(protocoles, racine):
    protocole, etape11, etape5, etape10 = protocoles
    return etape.relire(protocole, etape5, etape10, etape11, racine)


@pytest.fixture()
def mesure_faite(protocoles, lus, tmp_path):
    """Les 3 répétitions d'imitation de chaque pli, et leur synthèse."""
    mesurer(protocoles, lus, tmp_path)
    synthese, verifies = relire(protocoles, tmp_path)
    return tmp_path, synthese, verifies


# ------------------------------------------------------------------ le protocole que lisent les fonctions de l'étape 11

def test_les_fonctions_de_l_etape_11_lisent_son_protocole_pour_chaque_pli(protocoles, etape13, etape20):
    protocole, etape11, etape5, _ = protocoles
    de_l_etape_20 = recadrage_fils.protocole_du_flux(etape20, etape11)
    for pli, passages in zip(PLIS, etape13["plis"]["passages_de_test"]):
        fusion = etape.protocole_du_flux(protocole, etape11, pli)
        # de l'étape 20, tels quels : le flux (au nombre de passages près), l'arrivée, l'état de la machine, la précision
        assert fusion["flux"] == {**de_l_etape_20["flux"], "passages": passages}
        for section in ("arrivees", "etat_de_la_machine", "etape_5", "etape_10"):
            assert fusion[section] == de_l_etape_20[section]
        assert fusion["lecture"]["precision_ms"] == de_l_etape_20["lecture"]["precision_ms"] == 0.1
        # deux exécutions : la chaîne publiée, qui relève ses parts dans le processus du rejeu, et le traitement lu
        assert flux.combinaisons(fusion) == [f"{REFERENCE}/simultanee", f"{LU}/simultanee"]
        assert flux.combinaison_lue(fusion) == f"{LU}/simultanee"
        assert fusion["traitements"][LU] == de_l_etape_20["traitements"][LU]
        assert fusion["traitements"][LU]["parts"] == "inspection.recadrage_fils:ChaineAuRecadrageEnFils"
        assert fusion["traitements"][REFERENCE] == {"moteur": MOTEUR_REFERENCE, "chaine": CHAINE_REFERENCE, "lot_max": 1,
                                                    "regroupement_ms": 0.0, "decodage_apres_periodes": 0.5,
                                                    "parts": "inspection.parts_du_calcul:ChaineChronometree"}
        # les répétitions du pli, dans l'ordre écrit; le dossier des mesures est celui du pli
        assert fusion["repetitions"]["nombre"] == 3 and fusion["ordre"]["repetitions"] == protocole["ordre"]["plis"][pli]
        du_pli = etape.etape5_du_pli(etape5, pli)
        assert du_pli["mesure"]["decoupage"] == pli and etape5["mesure"]["decoupage"] == "supervised_all"
        assert {cle: valeur for cle, valeur in du_pli.items() if cle != "mesure"} \
            == {cle: valeur for cle, valeur in etape5.items() if cle != "mesure"}
        assert flux.dossier_des_mesures(fusion, du_pli, Path("r")) == etape.dossier_des_mesures(protocole, pli, Path("r")) \
            == Path("r") / pli / "traitement_dans_les_plis"
    assert etape.plis(protocole) == dict(zip(PLIS, [24, 24, 24, 22]))
    assert etape.tailles_du_rejeu(protocole, etape11, REFERENCE) == (640, 640)
    assert etape.tailles_du_rejeu(protocole, etape11, LU) == (320, 640)
    assert etape.dossier_de_la_synthese(protocole, Path("r")) == Path("r") / "traitement_dans_les_plis"
    assert etape.dossier_de_travail().name == "traitement_dans_les_plis"
    with pytest.raises(etape.Arret, match="n'est pas un pli de l'étape 13"):
        etape.protocole_du_flux(protocole, etape11, "supervised_all")


@pytest.mark.parametrize("retouche, raison", [
    (lambda p: p["traitements"][REFERENCE].update(copies="processus"), "n'est pas la chaîne publiée de l'étape 11"),
    (lambda p: p["traitements"][REFERENCE].update(lot_max=3), "n'est pas la chaîne publiée de l'étape 11"),
    (lambda p: p["traitements"][REFERENCE].update(decodage_apres_periodes=0.0), "n'est pas rejouée comme le traitement lu"),
    (lambda p: p["traitements"][REFERENCE].update(chaine="320_640"), "ne sont pas celles que l'étape 13 a passées"),
    (lambda p: p["traitements"].update({LU: {"moteur": MOTEUR_LU}}), "n'est pas celui que l'étape 20 a lu"),
    (lambda p: p["traitements"].update(lus=[LU, REFERENCE]), "lit un seul traitement"),
    (lambda p: p["etape_11"].update(arrivee="decalee"), "ne sont pas ceux que l'étape 20 lit"),
    (lambda p: p["parts"].update(colonnes=COLONNES[:-1]), "ne sont pas celles que la commande relève"),
    (lambda p: p["parts"].update(releve="inspection.chaine:ChaineInspection"), "ne charge pas la chaîne qui relève ses parts"),
    (lambda p: p["ordre"]["plis"].pop(PLIS[0]), "n'est pas écrit pour chacun des plis"),
])
def test_un_protocole_retouche_arrete_la_commande(protocoles, retouche, raison):
    import copy
    protocole, etape11 = copy.deepcopy(protocoles[0]), protocoles[1]
    retouche(protocole)
    with pytest.raises(etape.Arret, match=raison):
        etape.protocole_du_flux(protocole, etape11, PLIS[1])


# ------------------------------------------------------------------ ce que l'étape relit de l'étape 13

def test_le_seuil_et_les_verdicts_de_chaque_pli_se_recalculent_des_detections_publiees(protocoles, lus, etape13):
    protocole, etape11, _, _ = protocoles
    e13 = protocole["etape_13"]
    rapport = json.loads((RESULTATS / e13["dossier"] / e13["rapport"]).read_text())
    fiche = json.loads((RESULTATS / e13["dossier"] / e13["modeles"]).read_text())
    assert list(lus) == PLIS
    for pli, passages in zip(PLIS, etape13["plis"]["passages_de_test"]):
        lu = lus[pli]
        assert set(lu) == {"fiche", "seuils", "verdicts"} and set(lu["seuils"]) == {MOTEUR_REFERENCE, MOTEUR_LU}
        for moteur, chaine in ((MOTEUR_REFERENCE, CHAINE_REFERENCE), (MOTEUR_LU, CHAINE_LUE)):
            publiee = rapport["plis"][pli]["chaines"][chaine]
            # le seuil passe sans arrondi au rejeu, et s'écrit comme celui du rapport une fois arrondi
            assert round(lu["seuils"][moteur], 4) == publiee["verdicts"]["seuil"]
            assert lu["verdicts"][moteur] == {p["cle"]: p["verdict"] for p in publiee["passages"]}
            assert len(lu["verdicts"][moteur]) == passages
            taille1, taille2 = chaine.split("_")
            assert lu["fiche"]["modeles"][moteur] == {
                "etape1": {cle: fiche["plis"][pli]["modeles"][taille1]["etape1"][cle] for cle in ("fichier", "sha256")},
                "etape2": {cle: fiche["plis"][pli]["modeles"][taille2]["etape2"][cle] for cle in ("fichier", "sha256")}}
        # le verdict attendu du traitement lu est, pour chaque passage, celui de la chaîne publiée dans ce pli
        assert lu["verdicts"][MOTEUR_LU] == lu["verdicts"][MOTEUR_REFERENCE]
        assert lu["fiche"]["modeles"][MOTEUR_LU]["etape2"] == lu["fiche"]["modeles"][MOTEUR_REFERENCE]["etape2"]
        assert lu["fiche"]["modeles"][MOTEUR_LU]["etape1"] != lu["fiche"]["modeles"][MOTEUR_REFERENCE]["etape1"]
    # les deux chaînes ne choisissent pas le même seuil : chacune garde le sien
    assert all(lus[pli]["seuils"][MOTEUR_LU] != lus[pli]["seuils"][MOTEUR_REFERENCE] for pli in PLIS)


def test_ce_qui_manque_a_l_etape_13_arrete_sans_rien_mesurer(protocoles, tmp_path):
    protocole, etape11, _, _ = protocoles
    e13 = protocole["etape_13"]
    with pytest.raises(etape.Arret, match="modeles.json manque dans les mesures publiées de l'étape 13"):
        etape.lire_l_etape_13(protocole, etape11, tmp_path)
    shutil.copytree(RESULTATS / e13["dossier"], tmp_path / e13["dossier"])
    etape.lire_l_etape_13(protocole, etape11, tmp_path)             # la copie se relit comme l'original
    rapport = tmp_path / e13["dossier"] / e13["rapport"]
    publie = json.loads(rapport.read_text())
    # un rapport dont un verdict ne se retrouve pas dans les détections brutes
    retouche = json.loads(rapport.read_text())
    passage = retouche["plis"][PLIS[2]]["chaines"][CHAINE_LUE]["passages"][0]
    passage["verdict"] = "OK" if passage["verdict"] != "OK" else "NOK"
    rapport.write_text(json.dumps(retouche))
    with pytest.raises(etape.Arret, match=f"dans le pli {PLIS[2]} ne redonnent pas le seuil et les verdicts du rapport"):
        etape.lire_l_etape_13(protocole, etape11, tmp_path)
    rapport.write_text(json.dumps(publie))
    # une fiche qui ne porte plus un fichier de la chaîne
    fiche = tmp_path / e13["dossier"] / e13["modeles"]
    retouchee = json.loads(fiche.read_text())
    del retouchee["plis"][PLIS[1]]["modeles"]["320"]["etape1"]
    fiche.write_text(json.dumps(retouchee))
    with pytest.raises(etape.Arret, match=f"ne porte pas les deux fichiers de la chaîne « 320_640 » dans le pli {PLIS[1]}"):
        etape.lire_l_etape_13(protocole, etape11, tmp_path)
    # des détections brutes qui manquent
    (tmp_path / e13["dossier"] / "brut" / PLIS[0] / "val_640_640.json.gz").unlink()
    with pytest.raises(etape.Arret, match=f"n'a pas publié les détections et les verdicts de la chaîne « 640_640 » dans le pli {PLIS[0]}"):
        etape.lire_l_etape_13(protocole, etape11, tmp_path)


def test_les_fichiers_de_chaque_pli_sont_verifies_avec_la_fiche_de_l_etape_13(protocoles):
    protocole, etape11, etape5, _ = protocoles
    recus = []

    def verifier(fiche, etape13, etape5, dossier_poids):
        recus.append((fiche["meta"]["commande"], etape13["mesure"]["nom"], dossier_poids))
        return {pli: {taille: {etape_: Path(f"{pli}/{etape_}_{taille}") for etape_ in ("etape1", "etape2")}
                      for taille in ("640", "320")} for pli in PLIS}
    chemins = etape.verifier_les_modeles(protocole, etape11, etape5, "poids", verifier=verifier)
    assert recus == [("python scripts/banc_pixels_plis.py exporter", "moins_de_pixels_plis", "poids")]
    for pli in PLIS:
        assert chemins[pli] == {MOTEUR_REFERENCE: {"etape1": Path(f"{pli}/etape1_640"), "etape2": Path(f"{pli}/etape2_640")},
                                MOTEUR_LU: {"etape1": Path(f"{pli}/etape1_320"), "etape2": Path(f"{pli}/etape2_640")}}
    # sans les poids des plis, restés sur la machine de mesure, la vérification de l'étape 13 arrête
    assert etape.verifier_les_modeles.__defaults__[-1] is pixels_plis.verifier_les_modeles


# ------------------------------------------------------------------ la mesure, avec des rejeux d'imitation

def test_les_repetitions_suivent_l_ordre_ecrit_dans_chaque_pli(protocoles, lus, tmp_path):
    protocole, etape11, etape5, _ = protocoles
    recus = []
    faits = mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, recus=recus))
    assert list(faits) == PLIS and all(len(faits[pli]) == 3 for pli in PLIS)
    # pli après pli, et dans chaque pli l'ordre du protocole
    assert [(pli, traitement) for pli, traitement, *_ in recus] == [
        (pli, combinaison.split("/")[0]) for pli in PLIS for repetition in protocole["ordre"]["plis"][pli]
        for combinaison in repetition]
    # chaque rejeu reçoit les fichiers et le seuil de sa chaîne dans son pli, sans arrondi
    for pli, traitement, modeles, seuil, limite in recus:
        moteur = MOTEUR_LU if traitement == LU else MOTEUR_REFERENCE
        assert modeles == {etape_: f"{pli}/{etape_}_{moteur}" for etape_ in ("etape1", "etape2")}
        assert seuil == lus[pli]["seuils"][moteur] and limite is None
    for pli, passages in etape.plis(protocole).items():
        dossier = etape.dossier_des_mesures(protocole, pli, tmp_path)
        assert sorted(f.name for f in dossier.iterdir()) == sorted(
            f"{nom}_{numero}.{suffixe}" for numero in (1, 2, 3) for nom, suffixe in (("repetition", "json"), ("detail", "json.gz")))
        for numero in (1, 2, 3):
            rapport = json.loads((dossier / f"repetition_{numero}.json").read_text())
            assert rapport["complete"] and rapport["decoupage"] == pli and rapport["numero"] == numero
            assert rapport["ordre"] == protocole["ordre"]["plis"][pli][numero - 1]
            assert rapport["meta"]["protocole"] == PROTOCOLE.name
            assert rapport["modeles"] == {moteur: {etape_: modele["sha256"] for etape_, modele in etapes.items()}
                                          for moteur, etapes in lus[pli]["fiche"]["modeles"].items()}
            assert "materiel_de_la_reference" not in rapport
            for execution in rapport["executions"]:
                assert execution["pieces"]["passages"] == passages == execution["pieces"]["memes_verdicts"]
                assert execution["pieces"]["une_piece_par_passage"] and all(execution["conditions"][c] for c in (
                    "aucune_image_perdue", "memes_verdicts", "avant_l_image_suivante"))
                # la chaîne publiée, seule copie, dépasse le budget; le traitement lu le tient
                assert execution["conditions"]["budget_par_image"] == (execution["traitement"] == LU)
                assert execution["total_ms"]["p95"] == p95_attendu(execution["traitement"], pli, numero)
            detail = flux.repetitions.lire_le_detail(dossier / f"detail_{numero}.json.gz")
            for execution in detail["executions"]:
                assert execution["parts"]["colonnes"] == COLONNES and execution["livraisons"]["images"]
    # rien n'est écrit ailleurs que dans les dossiers des plis et dans le dossier de travail
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "travail") == sorted(
        ["moins_de_pixels_plis", "supervised_all", *PLIS])
    # relancée, la commande ne refait rien
    assert mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, recus=recus)) == {pli: [] for pli in PLIS}
    assert len(recus) == 24


def test_une_repetition_interrompue_est_refaite_et_un_essai_s_ecrit_hors_des_mesures(protocoles, lus, tmp_path):
    protocole, etape11, etape5, _ = protocoles
    # un essai : une répétition par pli, sur 2 passages, dans le dossier de travail
    recus = []
    faits = mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, recus=recus), limite=2)
    assert [(pli, limite) for pli, _, _, _, limite in recus] == [(pli, 2) for pli in PLIS for _ in range(2)]
    assert all(len(faits[pli]) == 1 and faits[pli][0]["limite_passages"] == 2 for pli in PLIS)
    assert not any((tmp_path / pli).exists() for pli in PLIS)
    assert all((tmp_path / "travail" / pli / "essai" / "repetition_1.json").exists() for pli in PLIS)
    with pytest.raises(etape.Arret, match="aucune répétition complète n'est mesurée"):
        relire(protocoles, tmp_path)
    # une répétition interrompue dans un pli : mise de côté, refaite en entier; les autres ne sont pas refaites
    mesurer(protocoles, lus, tmp_path)
    dossier = etape.dossier_des_mesures(protocole, PLIS[2], tmp_path)
    rapport = json.loads((dossier / "repetition_2.json").read_text())
    rapport["complete"], rapport["executions"] = False, rapport["executions"][:1]
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    recus = []
    faits = mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, recus=recus))
    assert {pli: len(rapports) for pli, rapports in faits.items()} == {pli: int(pli == PLIS[2]) for pli in PLIS}
    assert [(pli, traitement) for pli, traitement, *_ in recus] == [
        (PLIS[2], combinaison.split("/")[0]) for combinaison in protocole["ordre"]["plis"][PLIS[2]][1]]
    assert len(list(dossier.glob("repetition_*abandon*"))) == 1 and json.loads((dossier / "repetition_2.json").read_text())["complete"]
    # un rejeu qui échoue est publié avec son échec, et la lecture devient incomplète
    racine = tmp_path / "echec"
    racine.mkdir()
    mesurer(protocoles, lus, racine, faux_rejeu(lus, echecs={(PLIS[1], LU, 2)}))
    rapport = json.loads((etape.dossier_des_mesures(protocole, PLIS[1], racine) / "repetition_2.json").read_text())
    echec = next(e for e in rapport["executions"] if e["traitement"] == LU)
    assert rapport["complete"] and echec["echec"].startswith("RuntimeError: le rejeu du flux a échoué")
    synthese, _ = relire(protocoles, racine)
    assert synthese["lecture"]["plis"][PLIS[1]] == "incomplete" == synthese["lecture"]["etape"]


# ------------------------------------------------------------------ la synthèse et la grille

def test_la_synthese_met_les_plis_cote_a_cote_et_lit_la_grille(protocoles, lus, mesure_faite):
    protocole, etape11, etape5, _ = protocoles
    racine, synthese, verifies = mesure_faite
    assert verifies > 1000
    assert synthese["meta"]["protocole"] == PROTOCOLE.name
    assert synthese["meta"]["commande"] == "python scripts/banc_traitement_plis.py relire"
    assert list(synthese["meta"]["repetitions"]) == PLIS and list(synthese["meta"]["repetitions"][PLIS[0]]) == ["1", "2", "3"]
    assert (synthese["budget_ms_par_image"], synthese["periode_ms"]) == (22.2, 66.7)
    assert synthese["plis_prevus"] == PLIS == list(synthese["plis"]) and synthese["repetitions_prevues"] == 3
    for pli, passages in etape.plis(protocole).items():
        lu = synthese["plis"][pli]
        assert (lu["decoupage"], lu["passages"], lu["repetitions_mesurees"]) == (pli, passages, 3)
        assert "meta" not in lu and "materiel_de_la_reference" not in lu and lu["memes_modeles"]
        c_reference, c_lu = (lu["combinaisons"][f"{nom}/simultanee"] for nom in (REFERENCE, LU))
        for nom, c in ((REFERENCE, c_reference), (LU, c_lu)):
            assert c["mesurees"] == 3 and c["echecs"] == 0 and c["memes_verdicts"] == [passages] * 3
            assert c["total"]["p95"] == [p95_attendu(nom, pli, rang) for rang in (1, 2, 3)]
            # à côté : les instants complets, le calcul et le recadrage, les livraisons
            assert len(c["instants"]["complets"]["total"]["p95"]) == 3
            une = [round(CALCUL[nom] + 0.01 * rang + 0.1 * PLIS.index(pli), 2) for rang in (1, 2, 3)]
            assert c["parts"] == {"repetitions": [1, 2, 3], "images": [passages * (INSTANTS - 2) * 3] * 3,
                                  "calcul": une, "recadrage": [RECADRAGE[nom]] * 3}
            assert c["livraisons"]["repetitions"] == [1, 2, 3] and c["livraisons"]["decodage"]["mediane"] == [13.1] * 3
        assert (c_reference["tailles"], c_reference["copies"]) == ({"etape1": 640, "etape2": 640}, "une seule")
        assert (c_lu["tailles"], c_lu["copies"]) == ({"etape1": 320, "etape2": 640}, "processus")
        assert lu["lecture"] == {"selon_la_grille_de_l_etape_11": {REFERENCE: "suivi", LU: "tenu"}, "plus_court": True,
                                 "lecture": "confirme_budget_tenu"}
    assert synthese["lecture"] == {"reference": REFERENCE, "traitement": LU, "arrivee": "simultanee", "precision_ms": 0.1,
                                   "plis": {pli: "confirme_budget_tenu" for pli in PLIS}, "etape": "confirme_budget_tenu"}
    # l'ensemble : chaque chiffre toutes répétitions confondues, sur les 4 plis
    tous = [p95_attendu(LU, pli, rang) for pli in PLIS for rang in (1, 2, 3)]
    ensemble = synthese["ensemble"][LU]
    assert ensemble["total"]["p95"] == {"min": min(tous), "max": max(tous)}
    assert (ensemble["mesurees"], ensemble["echecs"], ensemble["images_ecartees"]) == (12, 0, 0)
    assert ensemble["passages"] == ensemble["memes_verdicts"] == 3 * 94
    assert ensemble["conditions"] == {condition: 12 for condition in flux.CONDITIONS}
    assert ensemble["parts"]["recadrage"] == {"min": 0.9, "max": 0.9}
    assert synthese["ensemble"][REFERENCE]["conditions"]["budget_par_image"] == 0
    assert synthese["ensemble"][REFERENCE]["parts"]["recadrage"] == {"min": 4.0, "max": 4.0}
    # à côté, sans les réécrire : ce que les étapes 13 et 20 ont publié
    assert synthese["etape_13"]["fichier"] == "moins_de_pixels_plis/rapport.json"
    assert {cle: synthese["etape_13"][cle] for cle in ("chaine", "reference", "plis", "passages", "verdicts_identiques",
                                                       "defectueuses_perdues", "conformes_perdues")} \
        == {"chaine": "320_640", "reference": "640_640", "plis": 4, "passages": 94, "verdicts_identiques": 94,
            "defectueuses_perdues": 0, "conformes_perdues": 0}
    publiee = json.loads((RESULTATS / "supervised_all" / "recadrage_fils" / "synthese.json").read_text())
    c = publiee["combinaisons"][f"{LU}/simultanee"]
    assert synthese["etape_20"]["total"]["p95"] == {"min": min(c["total"]["p95"]), "max": max(c["total"]["p95"])}
    assert (synthese["etape_20"]["traitement"], synthese["etape_20"]["decoupage"]) == (LU, "supervised_all")
    # relue, la synthèse redonne le même fichier
    fichier = etape.dossier_de_la_synthese(protocole, racine) / "synthese.json"
    avant = fichier.read_text()
    assert json.loads(avant) == synthese
    relire(protocoles, racine)
    assert fichier.read_text() == avant


UN_VERDICT = "connector/NOK/closed_shutter/2/exp_20250812_154632"      # un passage de test du pli 0


@pytest.mark.parametrize("imitation, du_pli, lecture", [
    ({}, "confirme_budget_tenu", "confirme_budget_tenu"),
    # le budget dépassé dans les 4 plis, les résultats restant plus courts qu'avec la chaîne publiée
    ({"calcul": {LU: 30.0}}, "confirme_budget_depasse", "confirme_budget_depasse"),
    # pas plus court qu'avec la chaîne publiée : non confirmé, même si le flux est suivi
    ({"calcul": {LU: 50.0}}, "non_confirme", "non_confirme"),
    # un résultat après l'image suivante
    ({"calcul": {LU: 70.0, REFERENCE: 30.0}}, "non_confirme", "non_confirme"),
    # une image perdue, à une seule répétition d'un seul pli
    ({"ecartees": {(PLIS[3], LU, 2): 1}}, {PLIS[3]: "non_confirme"}, "non_confirme"),
    # une image perdue par la référence ne change pas la lecture
    ({"ecartees": {(PLIS[3], REFERENCE, 2): 1}}, "confirme_budget_tenu", "confirme_budget_tenu"),
    # un échec de la référence : incomplète
    ({"echecs": {(PLIS[0], REFERENCE, 3)}}, {PLIS[0]: "incomplete"}, "incomplete"),
])
def test_chaque_lecture_de_la_grille(protocoles, lus, tmp_path, imitation, du_pli, lecture):
    mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, **imitation))
    synthese, _ = relire(protocoles, tmp_path)
    attendues = {pli: du_pli if isinstance(du_pli, str) else du_pli.get(pli, "confirme_budget_tenu") for pli in PLIS}
    assert synthese["lecture"]["plis"] == attendues and synthese["lecture"]["etape"] == lecture
    assert synthese["lecture"]["etape"] in LECTURES == set(etape.LECTURES)


def test_un_verdict_change_dans_un_seul_pli_suffit(protocoles, lus, tmp_path):
    attendu = lus[PLIS[0]]["verdicts"][MOTEUR_LU][UN_VERDICT]
    change = {(PLIS[0], LU, 1): {UN_VERDICT: "OK" if attendu != "OK" else "NOK"}}
    mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, verdicts=change))
    synthese, _ = relire(protocoles, tmp_path)
    c = synthese["plis"][PLIS[0]]["combinaisons"][f"{LU}/simultanee"]
    assert c["memes_verdicts"] == [23, 24, 24] and c["lecture"] == "non_suivi"
    assert synthese["lecture"]["plis"] == {**{pli: "confirme_budget_tenu" for pli in PLIS}, PLIS[0]: "non_confirme"}
    assert synthese["lecture"]["etape"] == "non_confirme"
    assert synthese["ensemble"][LU]["memes_verdicts"] == 3 * 94 - 1


def test_la_grille_se_lit_sur_les_95e_centiles_arrondis_et_sur_chaque_pli():
    def c(p95, lecture="tenu", mesurees=3):
        return {"mesurees": mesurees, "lecture": lecture, "total": {"p95": p95}}
    assert etape.lecture_d_un_pli(c([15.0, 15.1, 15.2]), c([45.0, 46.0, 47.0], "suivi"), 3) == "confirme_budget_tenu"
    assert etape.lecture_d_un_pli(c([25.0, 25.1, 25.2], "suivi"), c([45.0, 46.0, 47.0], "suivi"), 3) == "confirme_budget_depasse"
    # deux valeurs qui s'écrivent pareil à 0,1 ms se chevauchent
    assert etape.lecture_d_un_pli(c([15.0, 15.1, 20.04]), c([19.96, 46.0, 47.0], "suivi"), 3) == "non_confirme"
    assert etape.lecture_d_un_pli(c([15.0, 15.1, 19.94]), c([19.96, 46.0, 47.0], "suivi"), 3) == "confirme_budget_tenu"
    assert etape.lecture_d_un_pli(c([15.0, 15.1, 15.2], "non_suivi"), c([45.0, 46.0, 47.0], "suivi"), 3) == "non_confirme"
    assert etape.lecture_d_un_pli(c([15.0, 15.1], mesurees=2), c([45.0, 46.0, 47.0], "suivi"), 3) == "incomplete"
    assert etape.lecture_d_un_pli(c([15.0, 15.1, 15.2]), c([45.0, 46.0], "suivi", 2), 3) == "incomplete"
    # sur les plis réunis : un pli manquant ou incomplet d'abord, puis un pli non confirmé, puis le budget
    tenu, depasse, non, incomplete = "confirme_budget_tenu", "confirme_budget_depasse", "non_confirme", "incomplete"
    assert etape.lecture_de_l_etape(dict(zip(PLIS, [tenu] * 4)), PLIS) == tenu
    assert etape.lecture_de_l_etape(dict(zip(PLIS, [tenu, tenu, depasse, tenu])), PLIS) == depasse
    assert etape.lecture_de_l_etape(dict(zip(PLIS, [tenu, non, depasse, tenu])), PLIS) == non
    assert etape.lecture_de_l_etape(dict(zip(PLIS, [tenu, non, incomplete, tenu])), PLIS) == incomplete
    assert etape.lecture_de_l_etape(dict(zip(PLIS[:3], [tenu] * 3)), PLIS) == incomplete
    assert etape.lecture_de_l_etape({}, PLIS) == incomplete


def test_un_detail_qui_ne_redonne_pas_le_rapport_arrete_la_relecture(protocoles, lus, mesure_faite):
    protocole = protocoles[0]
    racine, _, _ = mesure_faite
    fichier = etape.dossier_des_mesures(protocole, PLIS[3], racine) / "repetition_1.json"
    rapport = json.loads(fichier.read_text())
    rapport["executions"][0]["total_ms"]["p95"] -= 1.0
    fichier.write_text(json.dumps(rapport))
    with pytest.raises(etape.Arret, match=f"dans le pli {PLIS[3]}, le détail publié ne redonne pas le rapport"):
        relire(protocoles, racine)


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocoles, monkeypatch, capsys):
    protocole = protocoles[0]
    assert commande.SOUS_COMMANDES == ("mesurer", "relire", "executer")
    assert set(commande.LECTURES) == LECTURES
    assert protocole["mesure"]["commande"] == f"python scripts/{Path(commande.__file__).name}"
    with pytest.raises(SystemExit):
        commande.main(["exporter"])
    for option in ("--repetitions", "--plis", "--fils", "--copies", "--seuil-commun"):
        with pytest.raises(SystemExit):
            commande.main(["mesurer", option, "1"])
    capsys.readouterr()
    # sans Core ML, rien n'est mesuré ni écrit
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["coremltools n'est pas installé"])
    with pytest.raises(SystemExit, match="Le flux ne peut pas être mesuré ici : coremltools n'est pas installé"):
        commande.main(["mesurer"])
    # « executer » ne se lance pas à la main
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    with pytest.raises(SystemExit, match="elle ne se lance pas à la main"):
        commande.main(["executer", "--traitement", LU])
    assert "n'est pas présentée comme temps réel" in commande.__doc__ and commande.__doc__.count("temps réel") == 1


def test_mesurer_et_relire_s_enchainent(protocoles, lus, tmp_path, monkeypatch, capsys):
    protocole, etape11, etape5, etape10 = protocoles
    preparer(tmp_path)
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    mesurer_ = etape.mesurer
    monkeypatch.setattr(etape, "mesurer", lambda p, e5, e11, limite=None: mesurer_(
        p, e5, e11, tmp_path, limite, tmp_path / "travail", None, faux_rejeu(lus), releve(), faux_verifier))
    relire_ = etape.relire
    monkeypatch.setattr(etape, "relire", lambda p, e5, e10, e11: relire_(p, e5, e10, e11, tmp_path))
    commande.main(["mesurer", "--limite", "2"])
    assert "Essai : rien n'a été écrit dans les mesures publiées." in capsys.readouterr().out
    commande.main(["mesurer"])
    sortie = capsys.readouterr().out
    assert "chiffres des rapports se recalculent à partir du détail publié" in sortie
    assert sortie.count("lecture du pli : confirmé, budget tenu") == 4
    assert f"Selon la grille fixée avant la mesure, {LU} face à {REFERENCE}, sur les 4 plis réunis : confirmé, budget tenu" in sortie
    assert "verdicts attendus 72 sur 72" in sortie and "verdicts attendus 66 sur 66" in sortie
    assert "aux instants complets : calcul" in sortie
    commande.main(["relire"])
    assert "sur les 4 plis réunis : confirmé, budget tenu" in capsys.readouterr().out
    # un arrêt de l'étape sort proprement
    monkeypatch.setattr(etape, "relire", lambda *a: (_ for _ in ()).throw(etape.Arret("aucune répétition complète")))
    with pytest.raises(SystemExit, match="Arrêt : aucune répétition complète."):
        commande.main(["relire"])


def test_le_rejeu_lance_la_commande_de_l_etape_pour_le_pli(protocoles, tmp_path, monkeypatch):
    protocole, etape11, etape5, _ = protocoles
    lancees = []

    def faux_processus(arguments, timeout=None):
        lancees.append((arguments, timeout))
        sortie = Path(arguments[arguments.index("--sortie") + 1])
        sortie.write_text(json.dumps({"traitement": arguments[arguments.index("--traitement") + 1]}))
        return type("Fini", (), {"returncode": 0})()
    monkeypatch.setattr(etape.subprocess, "run", faux_processus)
    pli = PLIS[3]
    fusion, du_pli = etape.protocole_du_flux(protocole, etape11, pli), etape.etape5_du_pli(etape5, pli)
    modeles = {"etape1": tmp_path / "etape1_int8_320.mlpackage", "etape2": tmp_path / "etape2_type_int8.mlpackage"}
    seuil = 0.5246833333333333
    brut = etape.executer_dans_un_processus(fusion, du_pli, LU, "simultanee", modeles, seuil, tmp_path / "t", 2)
    arguments, delai = lancees[0]
    assert brut == {"traitement": LU} and delai == flux.DELAI_D_UNE_EXECUTION_S
    # c'est la commande de cette étape qui se relance, avec le pli dont les passages sont rejoués
    assert arguments[:3] == [sys.executable, str(etape.COMMANDE), "executer"]
    assert etape.COMMANDE not in (flux.COMMANDE, copies_du_moteur.COMMANDE, parts_du_calcul.COMMANDE, recadrage_fils.COMMANDE)
    assert arguments[3:] == ["--pli", pli, "--traitement", LU, "--arrivee", "simultanee", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--seuil", "0.5246833333333333", "--sortie",
                             str(tmp_path / "t" / "execution.json"), "--limite", "2"]
    assert float(arguments[arguments.index("--seuil") + 1]) == seuil     # le seuil passe sans arrondi
    monkeypatch.setattr(etape.subprocess, "run", lambda arguments, timeout=None: type("Fini", (), {"returncode": 3})())
    with pytest.raises(RuntimeError, match=r"le rejeu du flux a échoué \(code 3\)"):
        etape.executer_dans_un_processus(fusion, du_pli, LU, "simultanee", modeles, seuil, tmp_path / "t")
    # « executer » rejoue le flux avec le protocole du pli, ses passages et les deux tailles de la chaîne
    recus = []
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(banc_flux, "rejouer_le_flux", lambda *arguments: recus.append(arguments) or {"traitement": arguments[2]})
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    sortie = tmp_path / "execution.json"
    for traitement in (LU, REFERENCE):
        commande.main(["executer", "--pli", pli, "--traitement", traitement, "--arrivee", "simultanee", "--etape1",
                       "a.mlpackage", "--etape2", "b.mlpackage", "--seuil", "0.5246833333333333", "--sortie", str(sortie),
                       "--limite", "2"])
        assert json.loads(sortie.read_text()) == {"traitement": traitement}
    assert recus == [(fusion, du_pli, traitement, "simultanee", "a.mlpackage", "b.mlpackage", seuil, tmp_path, 2, tailles)
                     for traitement, tailles in ((LU, (320, 640)), (REFERENCE, (640, 640)))]
    assert os.environ["YOLO_AUTOINSTALL"] == "false"            # la bibliothèque n'installe ni ne remplace rien ici


# ------------------------------------------------------------------ un rejeu avec de vraies copies, sur un jeu d'imitation

@pytest.mark.parametrize("traitement", [REFERENCE, LU])
def test_le_rejeu_sert_les_deux_executions_avec_les_passages_du_pli(protocoles, tmp_path, monkeypatch, traitement):
    from inspection import chemins
    protocole, etape11, etape5, _ = protocoles
    decoupage, demandes = fabriquer(tmp_path / "jeu"), []
    monkeypatch.setattr(chemins, "DONNEES_BRUTES", tmp_path / "jeu")
    monkeypatch.setattr(chemins, "fichier_decoupage", lambda nom: demandes.append(nom) or decoupage)
    monkeypatch.setattr(chemins, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    pli = PLIS[1]
    fusion = etape.protocole_du_flux(protocole, etape11, pli)
    # un processus neuf charge l'imitation de l'étape 19 par son nom, là où le protocole nomme la chaîne à charger
    reglage = {**fusion["traitements"][traitement], "parts": IMITATION}
    fusion = {**fusion, "traitements": {**fusion["traitements"], traitement: reglage}}
    brut = banc_flux.rejouer_le_flux(fusion, etape.etape5_du_pli(etape5, pli), traitement, "simultanee", "etape1", "etape2",
                                     0.5, tmp_path / "travail", None, etape.tailles_du_rejeu(protocole, etape11, traitement))
    assert demandes == [pli]                                    # les passages rejoués sont ceux du pli
    compte = brut["images"]
    assert compte["traitees"] == len(brut["par_image"]) == compte["recues"] - compte["immobiles"] and compte["traitees"] > 30
    assert sorted(brut["passages"]) == sorted(PASSAGES["test"]) and {ligne[1] for ligne in brut["par_image"]} == {0, 1, 2}
    # la référence : une seule copie, dans le processus du rejeu; le traitement lu : une copie par caméra
    assert brut.get("copies") == ({"nombre": 3, "dans": "processus"} if traitement == LU else None)
    assert brut["decodage_apres_periodes"] == 0.5
    # une ligne de parts par image traitée, dans les colonnes du protocole, et une ligne par image livrée
    assert brut["parts"]["colonnes"] == COLONNES and len(brut["parts"]["images"]) == len(brut["par_image"])
    assert len(brut["livraisons"]) == compte["livrees"] and brut["livraisons"] == sorted(brut["livraisons"])
    attendus = {cle: "NOK" if "/NOK/" in cle else "OK" for cle in PASSAGES["test"]}
    execution, detail = flux.execution_du_rapport(brut, attendus, flux.budget_ms(etape5), flux.periode_ms(fusion))
    assert execution["decodage_apres_periodes"] == 0.5
    parts = etape.parts_d_une_execution(detail, 3)
    assert parts["images"] > 20 and parts["calcul"] >= parts["chaine"] > 0
    assert etape.livraisons_d_une_execution(detail, 3)["livrees"] == compte["livrees"]


# ====================================================================== ce que les pages en écriront

from scripts import remplir_readme as pages  # noqa: E402
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures  # noqa: E402

TITRE = "### Étape 21 : le traitement proposé dans les plis\n"
A_MESURER = ("*À mesurer : la latence de la livraison de l'image au résultat et les verdicts, les trois caméras livrant "
             "ensemble, quand le traitement proposé est rejoué dans les 4 plis officiels avec les modèles de chaque pli.*")
FICHE_A_MESURER = ("*À mesurer : la latence de la livraison au résultat et les verdicts du traitement proposé, dans les 4 "
                   "plis officiels.*")
TITRES = {REFERENCE: "La chaîne publiée, une seule copie", LU: "Le traitement proposé, une copie par caméra"}
GRILLE = "Lecture, selon la grille fixée avant la mesure, sur les 4 plis réunis : "
GRILLE_DE_LA_FICHE = "Lecture, selon la grille fixée avant la mesure : "
CONFIRME = ("Dans chacun des 4 plis, les 3 95e centiles du total du traitement proposé sont tous sous les 3 de la chaîne "
            "publiée, mesurés dans les mêmes répétitions; aucune image n'est perdue, chaque passage reçoit le verdict que "
            "sa chaîne rend hors ligne dans le pli, et ce 95e centile reste ")


def mesures_des_pages(racine):
    """Les mesures publiées (sans les détails ni celles de cette étape), copiées dans `racine` : les pages s'y
    remplissent comme dans le dépôt, avec en plus ce que le test y dépose. Les détections brutes de l'étape 13, que
    l'étape relit, y sont celles du dépôt."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "traitement_dans_les_plis"))
        shutil.rmtree(cible / "moins_de_pixels_plis")
        (cible / "moins_de_pixels_plis").symlink_to(RESULTATS / "moins_de_pixels_plis")
    return Mesures(resultats=cible)


def deposer(protocoles, lus, racine, **imitation):
    """Une mesure d'imitation et sa synthèse, déposées parmi les mesures publiées : (synthèse, mesures des pages)."""
    mesures_des_pages(racine)
    mesurer(protocoles, lus, racine / "resultats", faux_rejeu(lus, **imitation))
    return relire(protocoles, racine / "resultats")[0], mesures_des_pages(racine)


def test_avant_la_mesure_les_pages_disent_a_mesurer(protocoles, lus, tmp_path):
    protocole = protocoles[0]
    mesures, commande_ecrite = mesures_des_pages(tmp_path), f"`{protocole['mesure']['commande']} mesurer`"
    texte, fiche = pages.bloc_journal(mesures, "traitement_plis"), pages.bloc_avancees(mesures, "etape21")
    assert texte == f"{A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert fiche == f"{FICHE_A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert "traitement_plis" in SECTIONS_JOURNAL and pages._av_traitement_plis(mesures) is None
    assert pages.COMMANDES_AVANCEES[21] == f"{protocole['mesure']['commande']} mesurer"
    # la provenance : dans chaque pli, un rapport et un détail par répétition; la synthèse des plis avec la dernière
    provenance = pages.bloc_provenance(mesures)
    assert "traitement_dans_les_plis/modeles.json" not in provenance          # rien n'est exporté
    for pli in PLIS:
        for numero in (1, 2, 3):
            fichiers = (f"`resultats/{pli}/traitement_dans_les_plis/repetition_{numero}.json, "
                        f"resultats/{pli}/traitement_dans_les_plis/detail_{numero}.json.gz"
                        + (", resultats/traitement_dans_les_plis/synthese.json`" if (pli, numero) == (PLIS[-1], 3) else "`"))
            assert f"| {fichiers} | {commande_ecrite} | à mesurer |" in provenance
    assert provenance.count("traitement_dans_les_plis/repetition_") == 12
    # des répétitions sans leur synthèse ne suffisent pas : les pages ne changent pas
    mesurer(protocoles, lus, tmp_path / "resultats")
    mesures = mesures_des_pages(tmp_path)
    assert pages.bloc_journal(mesures, "traitement_plis") == texte and pages.bloc_avancees(mesures, "etape21") == fiche
    # la provenance, elle, date chaque répétition dès qu'elle est écrite
    assert pages.bloc_provenance(mesures).count(f"{commande_ecrite} | à mesurer |") == 0


def test_une_mesure_s_ecrit_pli_par_pli_puis_sur_les_plis_reunis(protocoles, lus, tmp_path):
    tableau_du_journal = pages.bloc_journal(mesures_des_pages(tmp_path))
    synthese, mesures = deposer(protocoles, lus, tmp_path)
    texte = pages.bloc_journal(mesures, "traitement_plis")
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']}, dans les 4 plis officiels, 3 répétitions par pli, "
                            "toutes avec les mêmes fichiers de modèles dans un même pli. Chacune rejoue les passages de "
                            "test de son pli (24, 24, 24 et 22) comme le flux de trois caméras qui livrent au même "
                            "instant, une fois avec la chaîne publiée et une fois avec le traitement proposé, avec les "
                            "modèles du pli. De la livraison de l'image au résultat, budget de 22,2 ms par image, une "
                            "image par caméra toutes les 66,7 ms;")
    # chaque pli : la chaîne publiée, rejouée dans les mêmes répétitions, puis le traitement proposé, avec sa lecture
    assert (f"| pli 0 | {TITRES[REFERENCE]} | 14,0 ms | 28,5 à 28,6 ms | 42,5 à 42,6 ms | aucune | 72 sur 72 | suivi | "
            f"référence |\n| pli 0 | **{TITRES[LU]}** | 11,0 ms | 11,5 ms | **11,5 ms** | aucune | 72 sur 72 | tenu | "
            "confirmé, budget tenu |\n") in texte
    assert (f"| pli 3 | {TITRES[REFERENCE]} | 14,3 ms | 29,1 à 29,2 ms | 43,4 à 43,5 ms | aucune | 66 sur 66 | suivi | "
            f"référence |\n| pli 3 | **{TITRES[LU]}** | 11,3 ms | 11,8 ms | **11,8 ms** | aucune | 66 sur 66 | tenu | "
            "confirmé, budget tenu |\n") in texte
    # puis les plis réunis, toutes répétitions confondues
    assert (f"| les 4 plis | {TITRES[REFERENCE]} | 14,0 à 14,3 ms | 28,5 à 29,2 ms | 42,5 à 43,5 ms | aucune | 282 sur 282 | "
            f"— | référence |\n| les 4 plis | **{TITRES[LU]}** | 11,0 à 11,3 ms | 11,5 à 11,8 ms | **11,5 à 11,8 ms** | "
            "aucune | 282 sur 282 | — | **confirmé, budget tenu** |\n\n") in texte
    assert texte.count("\n| pli ") == 8 and texte.count("\n| les 4 plis ") == 2
    # ce que sont les deux traitements, et d'où viennent le seuil et le verdict attendu
    assert ("La chaîne publiée, la référence : une seule copie des deux modèles, les deux étapes à 640 px, le recadrage "
            "calculé sur un fil, une image à la fois. Le traitement proposé, celui que l'étape 20 a lu : une copie des "
            "deux modèles par caméra dans trois processus, l'étape 1 à 320 px, le recadrage calculé sur plusieurs fils. "
            "Dans les deux cas, le rejeu décode l'image suivante une demi-période après la livraison.") in texte
    assert ("Le verdict attendu d'un passage est celui que la même chaîne rend hors ligne dans ce pli, avec le seuil "
            "qu'elle choisit sur la validation du pli : seuils et verdicts sont recalculés à partir des détections que "
            "l'étape 13 a publiées. Les passages au verdict attendu se comptent sur toutes les répétitions.") in texte
    # à côté, hors de la grille : les instants complets, le calcul et le recadrage, les livraisons
    assert ("À côté, hors de la grille, sur les images des instants complets, ceux dont les 3 caméras ont une image "
            "traitée : le total au 95e centile est de 42,5 à 43,5 ms pour la chaîne publiée et de 11,5 à 11,8 ms pour le "
            "traitement proposé; le calcul d'une image, à la médiane, de 14,0 à 14,3 ms puis de 11,0 à 11,3 ms; le "
            "recadrage, de 4,0 ms puis de 0,9 ms. La lecture de l'étape ne se fait pas sur ces chiffres.") in texte
    assert ("Le rejeu décode une image en 13,1 ms à la médiane avec la chaîne publiée, en 13,1 ms avec le traitement "
            "proposé. Retard d'une livraison sur l'instant prévu, au 95e centile : 0,1 ms, puis 0,1 ms.") in texte
    # ce que les étapes 13 et 20 ont publié, relu dans leurs fichiers
    e13, e20 = synthese["etape_13"], synthese["etape_20"]
    assert ("À l'étape 13, hors ligne et à côté de sa grille, la chaîne dont l'étape 1 passe à 320 px rendait dans les 4 "
            f"plis le verdict de la chaîne à 640 px pour {e13['verdicts_identiques']} sur {e13['passages']} passages.") in texte
    plage = pages._traitement_plis_bornes
    assert ("À l'étape 20, sur les passages de test du découpage principal, le traitement proposé donnait "
            f"{plage(e20['total']['p95'])} au 95e centile du total et {plage(e20['total']['mediane'])} à la médiane.") in texte
    assert "Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près." in texte
    assert "Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : 11,0 %." in texte
    assert texte.endswith(f"{GRILLE}**traitement confirmé dans les plis, budget tenu**. {CONFIRME}dans le budget de 22,2 "
                          "ms par image à chaque répétition.")
    assert "temps réel" not in texte and "**tenu**" not in texte
    # la fiche du README : les plis réunis, puis chaque pli avec sa lecture
    fiche = pages.bloc_avancees(mesures, "etape21")
    assert ("**Mesuré**, dans les 4 plis officiels, 3 répétitions par pli, avec Core ML INT8 et les modèles de chaque "
            "pli, les trois caméras livrant au même instant, pour un budget de 22,2 ms par image. Total de la livraison "
            "au résultat sur les plis réunis, au 95e centile puis à la médiane. La chaîne publiée, une seule copie : 42,5 "
            "à 43,5 ms, puis 28,5 à 29,2 ms. Le traitement proposé, une copie par caméra : 11,5 à 11,8 ms, puis 11,5 à "
            "11,8 ms. Pli par pli, au 95e centile, la chaîne publiée puis le traitement proposé : pli 0, 42,5 à 42,6 ms "
            "puis 11,5 ms (**confirmé, budget tenu**); pli 1, 42,8 à 42,9 ms puis 11,6 ms (**confirmé, budget tenu**); "
            "pli 2, 43,1 à 43,2 ms puis 11,7 ms (**confirmé, budget tenu**); pli 3, 43,4 à 43,5 ms puis 11,8 ms "
            "(**confirmé, budget tenu**). Passages qui reçoivent le verdict attendu avec le traitement proposé, toutes "
            "répétitions comptées : 282 sur 282. Aucune image perdue. "
            f"{GRILLE_DE_LA_FICHE}**traitement confirmé dans les plis, budget tenu**.") in fiche
    # la provenance date chaque répétition, et le tableau du journal ne change pas, quelle que soit la lecture
    provenance = pages.bloc_provenance(mesures)
    assert provenance.count("python scripts/banc_traitement_plis.py mesurer` | à mesurer |") == 0
    assert pages.bloc_journal(mesures) == tableau_du_journal


DEPASSE = ("sous la période d'une caméra (66,7 ms); il dépasse le budget de 22,2 ms par image dans 4 plis sur 4 : pli 0, à "
           "chacune des 3 répétitions; pli 1, à chacune des 3 répétitions; pli 2, à chacune des 3 répétitions; pli 3, à "
           "chacune des 3 répétitions.")


@pytest.mark.parametrize("imitation, lecture, phrase, etat", [
    ({}, "confirme_budget_tenu", CONFIRME + "dans le budget de 22,2 ms par image à chaque répétition.", "bon"),
    ({"calcul": {LU: 30.0}}, "confirme_budget_depasse", CONFIRME + DEPASSE, "attention"),
    # pas plus court que la chaîne publiée : non confirmé, et la page donne les deux durées
    ({"calcul": {LU: 50.0}}, "non_confirme",
     "Le traitement proposé n'est pas confirmé dans 4 plis sur 4 : pli 0, les 3 95e centiles du total (50,5 ms) ne sont "
     "pas tous sous les 3 de la chaîne publiée (42,5 à 42,6 ms), lus à 0,1 ms; pli 1, les 3 95e centiles du total (50,6 "
     "ms) ne sont pas tous sous les 3 de la chaîne publiée (42,8 à 42,9 ms), lus à 0,1 ms; pli 2, les 3 95e centiles du "
     "total (50,7 ms) ne sont pas tous sous les 3 de la chaîne publiée (43,1 à 43,2 ms), lus à 0,1 ms; pli 3, les 3 95e "
     "centiles du total (50,8 ms) ne sont pas tous sous les 3 de la chaîne publiée (43,4 à 43,5 ms), lus à 0,1 ms.",
     "critique"),
    # une image perdue, à une répétition d'un seul pli
    ({"ecartees": {(PLIS[3], LU, 2): 1}}, "non_confirme",
     "Le traitement proposé n'est pas confirmé dans 1 pli sur 4 : pli 3, des images sont perdues à 1 sur 3 répétitions.",
     "critique"),
    # un verdict changé, à une répétition d'un seul pli
    ({"verdicts": {(PLIS[0], LU, 1): {UN_VERDICT: "OK"}}}, "non_confirme",
     "Le traitement proposé n'est pas confirmé dans 1 pli sur 4 : pli 0, des passages ne reçoivent pas le verdict que la "
     "chaîne rend hors ligne à 1 sur 3 répétitions.", "critique"),
    # un résultat après l'image suivante
    ({"calcul": {LU: 70.0, REFERENCE: 30.0}, "ecartees": {(PLIS[1], LU, 1): 2}}, "non_confirme",
     "Le traitement proposé n'est pas confirmé dans 4 plis sur 4 : pli 0, le 95e centile du total dépasse la période d'une "
     "caméra (66,7 ms) à 3 sur 3 répétitions; pli 1, des images sont perdues à 1 sur 3 répétitions et le 95e centile du "
     "total dépasse la période d'une caméra (66,7 ms) à 3 sur 3 répétitions; pli 2, le 95e centile du total dépasse la "
     "période d'une caméra (66,7 ms) à 3 sur 3 répétitions; pli 3, le 95e centile du total dépasse la période d'une "
     "caméra (66,7 ms) à 3 sur 3 répétitions.", "critique"),
    ({"echecs": {(PLIS[0], REFERENCE, 3)}}, "incomplete",
     "Des répétitions manquent (pli 0, 3 sur 3 répétitions mesurées pour le traitement proposé et 2 sur 3 pour la chaîne "
     "publiée) : la grille ne se lit pas.", None),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocoles, lus, tmp_path, imitation, lecture, phrase, etat):
    assert lus[PLIS[0]]["verdicts"][MOTEUR_LU][UN_VERDICT] == "NOK"
    synthese, mesures = deposer(protocoles, lus, tmp_path, **imitation)
    assert synthese["lecture"]["etape"] == lecture
    texte, fiche = pages.bloc_journal(mesures, "traitement_plis"), pages.bloc_avancees(mesures, "etape21")
    libelle = pages.LIBELLES_TRAITEMENT_PLIS[lecture]
    assert texte.endswith(f"{GRILLE}**{libelle}**. {phrase}"), texte[-1200:]
    assert set(pages.LIBELLES_TRAITEMENT_PLIS) == set(pages.TRAITEMENT_PLIS_EN_BREF) == set(pages.AV_TRAITEMENT_PLIS) == LECTURES
    # « budget tenu » ne s'écrit que pour la lecture « confirmé, budget tenu », et « confirmé » jamais sans les verdicts
    assert ("budget tenu" in libelle) == (lecture == "confirme_budget_tenu")
    assert ("traitement confirmé" in libelle) == (lecture in ("confirme_budget_tenu", "confirme_budget_depasse"))
    assert ("| **confirmé, budget tenu** |" in texte) == (lecture == "confirme_budget_tenu")
    en_bref = pages.TRAITEMENT_PLIS_EN_BREF[lecture]
    assert f"| — | **{en_bref}** |" in texte                    # la ligne des plis réunis porte la lecture de l'étape
    faits = pages._av_traitement_plis(mesures)
    if lecture == "incomplete":
        # une lecture incomplète ne donne ni fiche ni figure : l'étape reste « à mesurer » dans le README
        assert faits is None and fiche.startswith(FICHE_A_MESURER)
        assert "Exécutions qui ont échoué, publiées avec leur échec : pli 0, la chaîne publiée, une seule copie (1 échec)." in texte
        # la répétition est publiée avec son échec : elle compte comme mesurée, pas son exécution
        assert f"| pli 0 | {TITRES[REFERENCE]} | 14,0 ms | 28,5 ms | 42,5 à 42,6 ms | aucune | 48 sur 48 | incomplète | référence |" in texte
        assert "| — | **incomplète** |" in texte
        return
    assert (faits["etat"], faits["lecture"]) == (etat, libelle) and fiche.endswith(f"{GRILLE_DE_LA_FICHE}**{libelle}**.")
    assert [pli["lecture"] for pli in faits["plis"]] == [
        pages.TRAITEMENT_PLIS_EN_BREF[synthese["lecture"]["plis"][pli]] for pli in PLIS]
    perdues = sum((imitation.get("ecartees") or {}).values())
    assert (f" {perdues} image{'s' if perdues > 1 else ''} perdue{'s' if perdues > 1 else ''}." if perdues
            else " Aucune image perdue.") in fiche
    if "verdicts" in imitation:
        # le passage dont le verdict change est compté, dans le tableau comme dans la fiche
        assert f"| pli 0 | **{TITRES[LU]}** | 11,0 ms | 11,5 ms | **11,5 ms** | aucune | 71 sur 72 | non suivi | non confirmé |" in texte
        assert "| aucune | 281 sur 282 | — | **non confirmé** |" in texte
        assert "toutes répétitions comptées : 281 sur 282." in fiche
        assert "pli 0, 42,5 à 42,6 ms puis 11,5 ms (**non confirmé**); pli 1, 42,8 à 42,9 ms puis 11,6 ms (**confirmé, budget tenu**)" in fiche
    if "ecartees" in imitation and "calcul" not in imitation:
        assert f"| pli 3 | **{TITRES[LU]}** | 11,3 ms | 11,8 ms | **11,8 ms** | 0 à 1 | 66 sur 66 | non suivi | non confirmé |" in texte


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(protocoles, lus, tmp_path):
    from scripts import tracer_journal
    _, mesures = deposer(protocoles, lus, tmp_path)
    faits = json.loads(json.dumps(pages._av_traitement_plis(mesures)))
    assert {cle: faits[cle] for cle in ("etat", "lecture", "nom", "repetitions", "budget", "cameras", "titres")} == {
        "etat": pages.BON, "lecture": "traitement confirmé dans les plis, budget tenu", "nom": "Core ML INT8",
        "repetitions": 3, "budget": 22.2, "cameras": 3, "titres": {"reference": TITRES[REFERENCE], "traitement": TITRES[LU]}}
    assert [(pli["pli"], pli["passages"], pli["lecture"], pli["etat"], pli["memes_verdicts"], pli["attendus"])
            for pli in faits["plis"]] == [(f"pli {rang}", passages, "confirmé, budget tenu", pages.BON, 3 * passages, 3 * passages)
                                          for rang, passages in enumerate([24, 24, 24, 22])]
    for rang, (pli, lu) in enumerate(zip(PLIS, faits["plis"])):
        for cle, nom in (("reference", REFERENCE), ("traitement", LU)):
            assert lu[cle]["p95"] == [p95_attendu(nom, pli, numero) for numero in (1, 2, 3)]
    tous = [p95_attendu(LU, pli, numero) for pli in PLIS for numero in (1, 2, 3)]
    assert faits["ensemble"]["traitement"]["p95"] == [min(tous), max(tous)]
    assert {cle: faits["ensemble"][cle] for cle in ("passages", "memes_verdicts", "perdues")} == {
        "passages": 282, "memes_verdicts": 282, "perdues": 0}
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape21"](faits, theme).enregistrer(tmp_path, "etape21", theme)
        assert fichier.stat().st_size > 10_000
    assert pages.TITRES_AVANCEES[21] == "Le traitement proposé dans les plis" and 21 in pages.GRILLE_AVANT_LA_MESURE
    assert pages.FAITS_AVANCEES[21] is pages._av_traitement_plis and pages.TEXTES_AVANCEES[21] is pages._av_texte_21
    assert set(tracer_journal.FIGURES) == {"bilan", *(f"etape{numero}" for numero in pages.FAITS_AVANCEES)}
    # la figure d'une lecture « non confirmé » se trace aussi, avec les faits de cette mesure
    autre = tmp_path / "autre"
    autre.mkdir()
    _, mesures = deposer(protocoles, lus, autre, ecartees={(PLIS[3], LU, 2): 1})
    faits = json.loads(json.dumps(pages._av_traitement_plis(mesures)))
    assert (faits["etat"], faits["plis"][3]["etat"], faits["ensemble"]["perdues"]) == (pages.CRITIQUE, pages.CRITIQUE, 1)
    assert tracer_journal.FIGURES["etape21"](faits, "clair").enregistrer(autre, "etape21", "clair") == "etape21.png"


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape13):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    lisezmoi = (RACINE / "README.md").read_text()
    reproduire = (RACINE / "docs" / "reproduire.md").read_text()
    mesuree = (etape.dossier_de_la_synthese(protocole) / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    fiche = lisezmoi.split(TITRE)[1].split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    assert f"(../configs/{PROTOCOLE.name})" in journal and "<!-- debut:avancees etape21 -->" in fiche
    assert f"| `{mesure['commande']} relire` | Relit la mesure du traitement proposé dans les 4 plis officiels" in reproduire
    assert f"protocole de `configs/{PROTOCOLE.name}`" in reproduire
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal traitement_plis -->" in suite) == (not mesuree) == (21 not in ETAPES_JOURNAL)
    assert journal.count("<!-- debut:journal traitement_plis -->") == 1
    assert "temps réel" not in suite and "temps réel" not in fiche
    if mesuree:
        return
    assert "L'étape 21 est déclarée : le traitement proposé dans les plis." in suite and A_MESURER in suite
    assert f"`{mesure['commande']} mesurer`" in suite
    assert FICHE_A_MESURER in fiche and "(docs/amelioration_continue.md#la-suite)" in fiche
    assert re.search(r"^\*Déclarée le 2\d décembre 2026\.\* \*\*La question\.\*\*", fiche.strip())
    # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
    assert not etape.dossier_de_la_synthese(protocole).exists()
    assert not any(etape.dossier_des_mesures(protocole, pli).exists() for pli in PLIS)
    # de ce qui manquait pour adopter le traitement, l'étape mesure le premier point; le second reste sans étape
    assert ("Ce qui manque pour adopter ce traitement reste écrit : juger dans les plis officiels la chaîne dont l'étape "
            "1 passe à 320 px, et décider du rejeu qui décode après le calcul. L'étape 21 mesure la première, dans le flux "
            "des trois caméras; la seconde n'est pas déclarée, et rien ne dit qu'elles suffisent sur une ligne.") in suite
    # ce qui change et ce qui ne change pas, comme le protocole le fixe
    plis, prevues = etape.plis(protocole), protocole["repetitions"]["nombre"]
    assert (len(plis), prevues) == (4, 3)
    assert ("L'étape rejoue le flux des trois caméras dans chacun des 4 plis officiels, avec les deux modèles du pli, "
            "exportés à l'étape 13 et reconnus à leur empreinte, et les passages de test du pli.") in suite
    assert ("Chaque répétition le rejoue de deux façons : la chaîne publiée, une seule copie des deux modèles à 640 px, le "
            "recadrage sur un fil, une image à la fois, qui sert de référence; et le traitement que l'étape 20 a lu, pris "
            "tel quel.") in suite
    reference, lu = etape.traitements(protocole)
    assert protocole["traitements"][reference] == {"moteur": MOTEUR_REFERENCE, "chaine": "640_640", "lot_max": 1,
                                                   "regroupement_ms": 0.0, "decodage_apres_periodes": 0.5}
    assert lu == protocole["etape_20"]["traitement"]
    assert ("Les deux se servent du rejeu qui décode après le calcul, sans l'adopter : les mesures des étapes 11 à 20 ne "
            "sont pas réécrites.") in suite
    assert ("Rien n'est exporté ni réentraîné, et aucune évaluation hors ligne n'est refaite : dans chaque pli, chaque "
            "chaîne garde le seuil qu'elle a choisi sur la validation du pli à l'étape 13, et ses verdicts en ligne se "
            "comparent à ceux qu'elle y a rendus hors ligne, recalculés à partir des détections publiées.") in suite
    assert ("Trois répétitions par pli rejouent les deux exécutions, en commençant tour à tour par l'une et par l'autre, "
            "d'un pli au suivant aussi.") in suite
    ordre = [repetition[0].split("/")[0] for pli in PLIS for repetition in protocole["ordre"]["plis"][pli]]
    assert len(ordre) == 12 and all(a != b for a, b in zip(ordre, ordre[1:]))
    # la grille, dans les mots du protocole
    assert ("La grille se lit sur les 4 plis réunis : confirmé, budget tenu, si dans chaque pli aucune image n'est perdue, "
            "chaque passage reçoit le verdict attendu, le 95e centile du total reste dans le budget à chaque répétition "
            "et les 3 valeurs du traitement sont toutes sous les 3 de la référence; confirmé, budget dépassé, si seul le "
            "budget manque, dans un pli au moins; non confirmé, dès qu'un pli perd une image, change un verdict, rend un "
            "résultat après l'image suivante ou n'est pas plus court que la chaîne publiée; incomplète, s'il manque une "
            "répétition.") in suite
    assert set(protocole["lecture"]) >= LECTURES
    assert ("À côté, hors de la grille et fixé d'avance : la lecture de chaque pli pris seul, ce que la chaîne publiée "
            "rend en ligne dans les plis, les durées des instants complets, la médiane du calcul et celle du recadrage, "
            "et ce que le rejeu relève en livrant. Aucune règle ne se lit sur ces chiffres.") in suite
    assert protocole["parts"]["a_cote"] == ["calcul", "recadrage"]
    # ce qui a été vérifié avant, et ce qui est connu d'avance : l'étape 13 l'a publié, hors ligne
    assert ("Ce qui a été vérifié avant, sans rien chronométrer et sans rejouer aucun flux : les fichiers de modèles des 4 "
            "plis exportés à l'étape 13 sont encore sur la machine, avec l'empreinte que sa fiche publie, et les images "
            "des passages de test de chaque pli s'y lisent.") in suite
    assert ("hors ligne, l'étape 13 a montré à côté de sa grille que la chaîne dont l'étape 1 passe à 320 px rend, pour "
            "chaque passage de test de chaque pli, le verdict de la chaîne à 640 px du même pli; aucun flux n'a encore "
            "été rejoué avec les modèles d'un pli, pour aucun traitement, et rien ne dit que la chaîne en ligne y rend "
            "ces verdicts ni que le budget y tient.") in suite
    e13 = protocole["etape_13"]
    bilan = json.loads((RESULTATS / e13["dossier"] / e13["rapport"]).read_text())["bilan"][e13["chaine"]]
    assert bilan["verdicts_identiques"] == bilan["passages"] == sum(etape13["plis"]["passages_de_test"]) == sum(plis.values())
    # ce que la mesure ne dira pas
    assert ("les plis ne jugent pas des pièces défectueuses nouvelles, leurs passages défectueux sont ceux du test, les "
            "mêmes dans chaque pli; ce qui est nouveau, ce sont d'autres paires de modèles, leurs seuils et une partie "
            "des passages conformes.") in suite
    assert ("Chaque pli n'a qu'un entraînement, d'une seule graine, et ses modèles ont l'architecture des modèles "
            "publiés.") in suite
    assert ("elle vaudra pour une machine, un jour, avec Core ML INT8, sans caméra branchée. L'étape ne dit pas si chacun "
            "des écarts des étapes 17 à 20 tient dans les plis, elle dit si leur somme y tient.") in suite
    assert ("Le tableau ne change pas dans cette étape : confirmé, le traitement restera proposé, sans être adopté, et "
            "l'adopter resterait une étape à elle, qui fixerait d'abord le rejeu des mesures; non confirmé, il ne sera "
            "plus proposé tel quel, et l'hypothèse restera écrite avec sa mesure.") in suite
    # la fiche du README pose la question sans rien annoncer
    assert ("n'a été mesuré qu'avec une seule paire de modèles. Dans les 4 plis officiels, avec les modèles de "
            "chaque pli, rend-il les verdicts attendus, plus tôt que la chaîne publiée?") in fiche
    assert ("À venir : protocole et commande précèdent la mesure. Hors ligne, l'étape 13 y a vu cette chaîne rendre les "
            "verdicts de la chaîne à 640 px; rien ne dit que le flux les rend, ni que le budget tient.") in fiche


# ====================================================================== la mesure publiée

import hashlib  # noqa: E402


def test_les_mesures_publiees_de_l_etape_se_relisent(protocoles, lus):
    protocole, etape11, etape5, _ = protocoles
    mesure = protocole["mesure"]
    publiee = etape.dossier_de_la_synthese(protocole) / mesure["synthese"]
    if not publiee.exists():
        pytest.skip("étape 21 pas encore mesurée")
    prevues, plis = protocole["repetitions"]["nombre"], etape.plis(protocole)
    publies = etape.rapports_publies(protocole, etape5, etape11)
    assert list(publies) == PLIS and [f.name for f in publiee.parent.iterdir()] == [mesure["synthese"]]
    fusion = etape.protocole_du_flux(protocole, etape11)
    budget, periode, decimales = flux.budget_ms(etape5), flux.periode_ms(fusion), flux.decimales_de_la_grille(fusion)
    reglages = {nom: fusion["traitements"][nom] for nom in (REFERENCE, LU)}
    codes = set()
    for pli in PLIS:
        dossier = etape.dossier_des_mesures(protocole, pli)
        assert sorted(f.name for f in dossier.iterdir()) == sorted(
            [f"repetition_{n}.json" for n in range(1, prevues + 1)] + [f"detail_{n}.json.gz" for n in range(1, prevues + 1)])
        rapports, details = publies[pli]
        assert [rapport["numero"] for rapport in rapports] == list(range(1, prevues + 1))
        for rapport, detail in zip(rapports, details, strict=True):
            ecarts, _ = flux.ecarts_avec_le_detail(rapport, detail, lus[pli]["verdicts"], budget, periode, decimales)
            assert ecarts == [], (pli, rapport["numero"])
            assert rapport["complete"] and "limite_passages" not in rapport and not rapport["meta"]["code"]["modifie"]
            assert rapport["decoupage"] == pli
            assert rapport["ordre"] == protocole["ordre"]["plis"][pli][rapport["numero"] - 1]
            assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
            assert rapport["meta"]["commande"] == f"{mesure['commande']} mesurer"
            codes.add(rapport["meta"]["code"]["commit"])
            # chaque exécution charge les fichiers du pli, à l'empreinte de la fiche de l'étape 13
            assert rapport["modeles"] == {moteur: {e: modele["sha256"] for e, modele in etapes.items()}
                                          for moteur, etapes in lus[pli]["fiche"]["modeles"].items()}
            assert [f"{execution['traitement']}/{execution['arrivee']}" for execution in rapport["executions"]] \
                == rapport["ordre"]
            for execution, publie in zip(rapport["executions"], detail["executions"], strict=True):
                reglage = reglages[execution["traitement"]]
                assert "echec" not in execution
                assert execution["moteur"] == reglage["moteur"]
                assert execution["seuil"] == lus[pli]["seuils"][reglage["moteur"]]
                assert execution.get("copies") == ({"nombre": etape11["flux"]["cameras"], "dans": reglage["copies"]}
                                                   if "copies" in reglage else None)
                assert execution["decodage_apres_periodes"] == 0.5
                assert execution["pieces"]["passages"] == plis[pli]
                # le détail porte une ligne de parts par image traitée et une livraison par image livrée
                assert publie["traitement"] == execution["traitement"] and publie["parts"]["colonnes"] == COLONNES
                assert len(publie["parts"]["images"]) == len(publie["images"]) == execution["images"]["traitees"]
                assert publie["livraisons"]["colonnes"] == list(etape.LIVRAISONS)
                assert len(publie["livraisons"]["images"]) == execution["images"]["livrees"]
            assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *fusion["etat_de_la_machine"]["releves"]}
            assert "/Users/" not in json.dumps(rapport)
    assert len(codes) == 1                               # toute la mesure avec le même code publié
    e13, e20 = protocole["etape_13"], protocole["etape_20"]
    principal = RESULTATS / etape5["mesure"]["decoupage"] / e20["dossier"] / e20["synthese"]
    attendue = etape.synthese(protocole, etape5, etape11, publies,
                              json.loads((RESULTATS / e13["dossier"] / e13["rapport"]).read_text()),
                              json.loads(principal.read_text()))
    assert json.loads(publiee.read_text()) == attendue


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocoles, lus):
    """« Planifier », « Réaliser », « Agir », « La suite » et la fiche du README sont écrits à la main, sans durée
    mesurée : chaque constat qu'ils donnent se relit ici dans la synthèse, les rapports et le détail publiés."""
    import statistics
    from collections import Counter

    protocole, etape11, etape5, _ = protocoles
    mesure = protocole["mesure"]
    publiee = etape.dossier_de_la_synthese(protocole) / mesure["synthese"]
    if not publiee.exists():
        pytest.skip("étape 21 pas encore mesurée")
    s = json.loads(publiee.read_text())
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count('<a id="{0}" name="{0}"></a>'.format(ETAPES_JOURNAL[21])) == 1
    section = journal.split(TITRE)[1].split("\n## ")[0].split('\n<a id="')[0]
    planifier = section.split("**Planifier.**")[1].split("**Réaliser.**")[0]
    realiser = section.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = section.split("<!-- debut:journal traitement_plis -->")[1].split("<!-- fin:journal -->")[0]
    agir = section.split("**Agir.**")[1].split("\nCommits : ")[0]
    commits = section.split("\nCommits : ")[1].split(". Détail")[0]
    suite = journal[journal.index("## La suite"):]
    fiche = (RACINE / "README.md").read_text().split(TITRE)[1]
    fiche = fiche.split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    question, decision = fiche.split("**La question.**")[1].split("<!--")[0], fiche.split("**La décision.**")[1]
    regles = a_plat(PROTOCOLE.read_text())
    prevues, budget, periode = s["repetitions_prevues"], s["budget_ms_par_image"], s["periode_ms"]
    assert (prevues, list(s["plis"])) == (3, PLIS) and all(s["plis"][pli]["repetitions_mesurees"] == prevues for pli in PLIS)
    arrivee = s["lecture"]["arrivee"]
    ref = {pli: s["plis"][pli]["combinaisons"][f"{REFERENCE}/{arrivee}"] for pli in PLIS}
    lu = {pli: s["plis"][pli]["combinaisons"][f"{LU}/{arrivee}"] for pli in PLIS}
    fusion = etape.protocole_du_flux(protocole, etape11)
    publies = etape.rapports_publies(protocole, etape5, etape11)

    def toutes(copies, valeur):
        """Les valeurs des 12 exécutions d'un traitement, pli après pli."""
        return [x for pli in PLIS for x in valeur(copies[pli])]

    def chacune(condition, *series):
        return all(condition(*valeurs) for valeurs in zip(*series, strict=True))

    def executions(traitement):
        """(pli, numéro, exécution du rapport, exécution du détail) pour chaque exécution publiée d'un traitement."""
        for pli in PLIS:
            for rapport, detail in zip(*publies[pli], strict=True):
                for execution, publie in zip(rapport["executions"], detail["executions"], strict=True):
                    if execution["traitement"] == traitement:
                        yield pli, rapport["numero"], execution, publie

    def premiers_instants(publie):                  # le compteur des instants saute pendant la pause entre deux passages
        instants = sorted({image[0] for image in publie["images"]})
        return {instants[0], *(b for a, b in zip(instants, instants[1:]) if b - a > 1)}

    def par_rang(publie):
        """{rang de service: [images]} aux instants complets, de la première image servie à la troisième."""
        instants, rangs = {}, {1: [], 2: [], 3: []}
        for image in publie["images"]:
            instants.setdefault(image[0], []).append(image)
        for images in instants.values():
            if len(images) == 3:
                for rang, image in enumerate(sorted(images, key=lambda image: image[4]), 1):
                    rangs[rang].append(image)
        return rangs

    def mediane(images, colonne):
        return statistics.median(image[colonne] for image in images)

    # ---- aucune durée mesurée n'est écrite à la main
    assert not re.search(r"\d\s*ms\b", planifier + realiser + agir + question + decision + suite.split("\n\n")[1])
    # ---- la lecture, telle quelle : confirmé dans chaque pli, budget tenu
    assert s["lecture"]["etape"] == "confirme_budget_tenu" and set(s["lecture"]["plis"].values()) == {"confirme_budget_tenu"}
    assert agir.strip().startswith("Confirmé, budget tenu.")
    libelle = "**traitement confirmé dans les plis, budget tenu**"
    assert libelle in verifier and libelle in fiche
    for pli in PLIS:
        assert max(lu[pli]["total"]["p95"]) < min(ref[pli]["total"]["p95"])
        assert lu[pli]["conditions"] == dict.fromkeys(flux.CONDITIONS, prevues)
        assert lu[pli]["memes_verdicts"] == ref[pli]["memes_verdicts"] == [s["plis"][pli]["passages"]] * prevues
        for copie in (ref[pli], lu[pli]):
            assert copie["images"]["ecartees_tampon_plein"] == copie["images"]["livrees_en_retard"] == [0] * prevues
            assert copie["echecs"] == 0 and copie["mesurees"] == prevues
    assert ("le traitement proposé rend ses résultats plus tôt que la chaîne publiée à chacune des trois répétitions; "
            "aucune image n'est perdue, chaque passage reçoit le verdict que sa chaîne rend hors ligne dans le pli") in agir
    assert all(6.5 < budget - p95 < 7.5 for p95 in toutes(lu, lambda c: c["total"]["p95"]))
    assert "le 95e centile du total reste dans le budget, sept millisecondes environ dessous à chaque répétition" in agir
    # ---- d'autres paires de modèles : quatre, et aucune n'est celle du découpage principal
    paires = {json.dumps(publies[pli][0][0]["modeles"], sort_keys=True) for pli in PLIS}
    e20 = protocole["etape_20"]
    principal = RESULTATS / etape5["mesure"]["decoupage"] / e20["dossier"]
    du_principal = set(json.loads((principal / "repetition_1.json").read_text())["modeles"][MOTEUR_LU].values())
    assert len(paires) == 4 and all(
        not du_principal & set(publies[pli][0][0]["modeles"][MOTEUR_LU].values()) for pli in PLIS)
    assert ("ce que les étapes 17 à 20 avaient remarqué avec une seule paire de modèles tient avec quatre autres "
            "paires, leurs seuils et les passages de leurs plis") in agir
    # ---- le traitement donne dans les plis ce que l'étape 20 a publié sur le découpage principal
    s20 = json.loads((principal / e20["synthese"]).read_text())["combinaisons"][f"{LU}/{arrivee}"]
    for chiffre in ("mediane", "p95"):
        assert s["etape_20"]["total"][chiffre] == {"min": min(s20["total"][chiffre]), "max": max(s20["total"][chiffre])}
        assert all(abs(dans_un_pli - publie) < 0.5 for dans_un_pli in toutes(lu, lambda c: c["total"][chiffre])
                   for publie in s20["total"][chiffre])
    assert ("dans chaque pli, à chaque répétition, la médiane et le 95e centile du total sont à moins d'une "
            "demi-milliseconde de ceux qu'elle a publiés") in agir
    # ---- la chaîne publiée suit le flux sans tenir le budget, comme à l'étape 11
    e11 = etape11["mesure"]
    s11 = json.loads((RESULTATS / etape5["mesure"]["decoupage"] / e11["dossier"] / e11["synthese"]).read_text())
    assert s11["combinaisons"][f"{protocole['etape_11']['traitement']}/{arrivee}"]["lecture"] == "suivi"
    for pli in PLIS:
        assert s["plis"][pli]["lecture"]["selon_la_grille_de_l_etape_11"] == {REFERENCE: "suivi", LU: "tenu"}
        assert ref[pli]["conditions"] == {**dict.fromkeys(flux.CONDITIONS, prevues), "budget_par_image": 0}
        assert min(ref[pli]["total"]["p95"]) > 2 * budget and max(ref[pli]["total"]["p95"]) < periode
        assert all(1 - sous / traitees > 0.6 for sous, traitees in zip(ref[pli]["images_sous_le_budget"],
                                                                      ref[pli]["images"]["traitees"], strict=True))
    assert ("La chaîne publiée, elle, suit le flux dans chaque pli sans tenir le budget, comme à l'étape 11 sur le "
            "découpage principal : avec une seule copie, son 95e centile dépasse le double du budget à chaque "
            "répétition, et plus de six images sur dix sortent hors du budget") in agir
    # ---- où l'écart se loge : l'attente d'abord, puis le calcul, dont le recadrage
    for pli, numero, execution, publie in executions(REFERENCE):
        rangs = par_rang(publie)
        calcul = mediane(publie["images"], 3)
        assert abs(mediane(rangs[2], 2) - calcul) < 1.0 and abs(mediane(rangs[3], 2) - 2 * calcul) < 1.5, (pli, numero)
        assert mediane(rangs[1], 2) < 0.25
        # le décodage décalé tombe pendant le calcul de la troisième image servie, qui n'en est guère plus long
        assert mediane(rangs[2], 4) < periode / 2 < mediane(rangs[3], 4)
        assert max(mediane(rangs[3], 3) - mediane(rangs[rang], 3) for rang in (1, 2)) < 0.5, (pli, numero)
    assert ("Avec une seule copie, les trois images d'un instant passent l'une après l'autre : la deuxième servie attend "
            "un calcul, la troisième en attend deux, et son total est trois fois environ celui de la première") in agir
    assert chacune(lambda premiere, troisieme: 2.85 < troisieme / premiere < 3.05,
                   toutes(ref, lambda c: c["total_par_rang_de_service"]["1"]),
                   toutes(ref, lambda c: c["total_par_rang_de_service"]["3"]))
    assert chacune(lambda file, total: 0.45 < file / total < 0.5, toutes(ref, lambda c: c["file"]["mediane"]),
                   toutes(ref, lambda c: c["total"]["mediane"]))
    assert "À la médiane, près de la moitié du total d'une image est de l'attente" in agir
    assert max(toutes(lu, lambda c: c["file"]["p95"])) < 0.25
    assert chacune(lambda premiere, troisieme: troisieme - premiere < 2.0,
                   toutes(lu, lambda c: c["total_par_rang_de_service"]["1"]),
                   toutes(lu, lambda c: c["total_par_rang_de_service"]["3"]))
    assert ("Avec une copie par caméra, l'attente disparaît presque : au 95e centile, elle reste sous un quart de "
            "milliseconde, et les trois images d'un instant sortent à moins de deux millisecondes l'une de "
            "l'autre") in agir
    assert chacune(lambda avant, apres: 2.5 < avant - apres < 3.75, toutes(ref, lambda c: c["calcul"]["mediane"]),
                   toutes(lu, lambda c: c["calcul"]["mediane"]))
    assert chacune(lambda avant, apres: 2.3 < avant - apres < 2.5, toutes(ref, lambda c: c["parts"]["recadrage"]),
                   toutes(lu, lambda c: c["parts"]["recadrage"]))
    assert ("Le calcul d'une image, lui, perd trois millisecondes environ à la médiane; aux instants complets, le "
            "recadrage en rend près de deux et demie") in agir
    a, b = fusion["traitements"][REFERENCE], fusion["traitements"][LU]
    assert {cle for cle in a.keys() | b.keys() if a.get(cle) != b.get(cle)} == {"moteur", "chaine", "copies", "recadrage",
                                                                               "parts"}
    assert (a["chaine"], b["chaine"], b["copies"], b["recadrage"]) == (CHAINE_REFERENCE, CHAINE_LUE, "processus", "fils")
    assert ("Les deux traitements diffèrent par trois choses à la fois, les copies, la taille de l'étape 1 et les fils "
            "du recadrage : la mesure dit ce que donne leur somme dans les plis, pas ce qui revient à chacune") in agir
    # ---- ce qui ne passe pas sous le budget : le total le plus long, les premières images d'un passage
    assert min(toutes(lu, lambda c: c["total"]["max"])) > budget
    assert ("Le total le plus long d'une exécution du traitement proposé dépasse le budget dans chaque pli, à chaque "
            "répétition") in agir
    for pli, numero, execution, publie in executions(LU):
        premiers, tailles = premiers_instants(publie), Counter(image[0] for image in publie["images"])
        assert len(premiers) == s["plis"][pli]["passages"]
        hors = [image for image in publie["images"] if image[4] > budget]
        assert len(hors) < 30 and sum(image[0] in premiers for image in hors) > 0.8 * len(hors), (pli, numero)
        premieres = [image for image in publie["images"] if image[0] in premiers]
        assert sum(tailles[image[0]] < 3 for image in premieres) > 0.85 * len(premieres), (pli, numero)
    assert ("Les images qui sortent hors du budget sont peu nombreuses, moins de trente par exécution, et plus de huit "
            "sur dix sont au premier instant d'un passage, après la pause pendant laquelle le rejeu ne livre rien, comme "
            "aux étapes 19 et 20") in agir
    assert min(toutes(lu, lambda c: c["instants"]["incomplets"]["total"]["p95"])) > budget
    assert ("Les instants incomplets, qui comptent presque toutes ces premières images, gardent un 95e centile "
            "au-dessus du budget; il tient à peu d'images, et la grille ne le lit pas") in agir
    assert "La mesure ne dit pas pourquoi la première image d'un passage est plus lente" in agir
    # ---- ce que le rejeu relève en livrant : les caméras livrent ensemble, pas tout à fait de la même façon
    assert protocole["livraisons"]["regle"] == ("aucune : si les caméras ne livrent pas ensemble dans un pli, le journal "
                                                "l'écrit à côté de la lecture")
    assert ("Les caméras livrent ensemble dans chaque pli, avec les deux traitements : aucune image n'est livrée avec "
            "plus d'une demi-période de retard, et la réserve que le protocole prévoyait n'a pas à jouer") in agir
    livre = lambda duree, chiffre: (toutes(ref, lambda c: c["livraisons"][duree][chiffre]),      # noqa: E731
                                    toutes(lu, lambda c: c["livraisons"][duree][chiffre]))
    assert chacune(lambda publiee, proposee: publiee - proposee > 1.5, *livre("retard", "p95"))
    assert chacune(lambda publiee, proposee: publiee > proposee, *livre("ecart", "p95"))
    assert chacune(lambda publiee, proposee: publiee > proposee, *livre("ecart", "mediane"))
    assert chacune(lambda publiee, proposee: proposee - publiee > 2.0, *livre("decodage", "mediane"))
    assert ("Avec la chaîne publiée, le retard d'une livraison sur l'instant prévu est plus long de plus d'une "
            "milliseconde et demie au 95e centile, et les trois livraisons d'un instant s'étalent davantage; avec le "
            "traitement proposé, c'est le décodage d'une image qui prend plus de deux millisecondes de plus à la "
            "médiane") in agir
    assert "Le total part de la livraison, et aucun de ces écarts n'y entre" in agir
    assert ("le décodage décalé d'une demi-période tombe pendant le calcul de la troisième image servie d'un instant : "
            "ce calcul n'est pas plus long de plus d'une demi-milliseconde que celui des deux premières, à la "
            "médiane") in agir
    assert "La mesure ne dit pas d'où viennent ces écarts" in agir
    # ---- la première exécution de la mesure, celle de la référence dans le pli 0, est la plus longue des douze
    premier = publies[PLIS[0]][0][0]
    assert premier["executions"][0]["traitement"] == REFERENCE
    assert premier["meta"]["date"] == min(rapport["meta"]["date"] for pli in PLIS for rapport in publies[pli][0])
    for chiffre, ecart in ((lambda c: c["calcul"]["mediane"], 0.5), (lambda c: c["total"]["p95"], 1.5)):
        la_premiere, *les_autres = toutes(ref, chiffre)
        assert la_premiere - max(les_autres) > ecart
    assert ("La première exécution de la mesure, celle de la chaîne publiée dans le pli 0, est la plus longue des douze "
            "de la référence : son calcul prend à la médiane plus d'une demi-milliseconde de plus qu'à toute autre, et "
            "son 95e centile plus d'une milliseconde et demie. Elle est publiée telle quelle, et la lecture n'en dépend "
            "pas") in agir
    # ---- ce qui suit la mesure, comme le protocole le fixait : le traitement reste proposé, rien n'est adopté
    assert ("« Confirmé, budget tenu » : le traitement reste proposé, et ce qui manquait du côté des plis pour l'adopter "
            "est fait; l'adopter reste une étape à elle, décidée à part, qui fixerait d'abord le rejeu des mesures : le "
            "seuil, les commandes, les séquences publiées et toutes les latences en dépendent.") in regles
    assert "Ce qui suit, comme le protocole le fixait." in agir
    assert ("reste proposé pour l'inspection en direct avec Core ML, et ce qui manquait du côté des plis pour l'adopter "
            "est fait. Il n'est pas adopté : l'adopter reste une étape à elle, décidée à part, qui fixerait d'abord le "
            "rejeu des mesures, puisque le seuil, les commandes, les séquences publiées et toutes les latences en "
            "dépendent") in agir
    assert "la chaîne publiée, ses commandes et ses mesures ne changent pas, et le tableau du journal non plus" in regles
    assert ("La chaîne publiée, ses commandes et ses mesures ne changent pas, le tableau du journal non plus, et les "
            "mesures des étapes 11 à 20 ne sont pas réécrites") in agir
    assert "Le résumé du README n'est pas modifié dans cette étape" in regles
    assert "Le traitement reste proposé, sans être adopté : l'adopter fixerait d'abord le rejeu des mesures." in decision
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[21]})" in decision and "#la-suite" not in fiche
    assert "rend-il les verdicts attendus, plus tôt que la chaîne publiée?" in question
    assert ("Oui, dans chaque pli : verdicts attendus, aucune image perdue, budget tenu, là où la chaîne publiée, avec "
            "une seule copie, le dépasse") in decision
    assert "L'écart tient surtout à l'attente : une image n'attend plus le calcul des deux autres" in decision
    # ---- ce que l'étape ne dit pas est dit, et la chaîne n'est dite temps réel nulle part
    assert "Les modèles des plis ont l'architecture des modèles publiés" in regles
    assert ("si le traitement tient avec un autre modèle, les modèles des plis ayant l'architecture des modèles "
            "publiés") in agir
    assert "Les plis ne jugent pas des pièces défectueuses nouvelles" in regles
    assert ("s'il tient sur d'autres pièces défectueuses, les passages défectueux des plis étant ceux du test, les mêmes "
            "dans chaque pli") in agir
    assert "ce que la réception d'une image coûte au poste sur une ligne" in agir
    assert "un écart plus petit que la dispersion d'une répétition à l'autre ne se verrait pas" in regles
    assert ("Chaque pli n'a qu'un entraînement, d'une seule graine, et trois répétitions : un écart plus petit que la "
            "dispersion d'une répétition à l'autre ne se verrait pas") in agir
    assert "Les deux traitements sont comparés dans les mêmes répétitions, pas dans la même exécution." in agir
    assert ("« Confirmé » veut dire qu'aucun verdict n'a changé et qu'aucun budget n'a été dépassé ici, pas qu'il en ira "
            "de même sur d'autres pièces") in agir
    assert "ce que plusieurs fils donnent dépend des cœurs libres" in regles and "Aucune caméra n'est branchée" in agir
    assert "ce que plusieurs fils donnent dépend des cœurs libres" in agir
    assert agir.count("temps réel") == 1 and "La chaîne n'est pas présentée comme temps réel." in agir
    assert "temps réel" not in planifier + realiser + verifier + suite + fiche
    # ---- « Planifier » : ce que le protocole fixait, au passé
    assert ("L'étape 20 laissait écrit ce qui manquait pour adopter le traitement proposé, et celle-ci mesure le premier "
            "point") in planifier
    assert ("le flux des trois caméras est rejoué dans chacun des 4 plis officiels, avec les deux modèles du pli, exportés "
            "à l'étape 13 et reconnus à leur empreinte, et les passages de test du pli") in planifier
    assert ("la chaîne publiée, une seule copie des deux modèles à 640 px, le recadrage sur un fil, une image à la fois, "
            "qui sert de référence; et le traitement que l'étape 20 a lu, pris tel quel") in planifier
    ordre = [repetition for pli in PLIS for repetition in protocole["ordre"]["plis"][pli]]
    assert len(ordre) == len(PLIS) * prevues and all(b == a[::-1] for a, b in zip(ordre, ordre[1:]))
    assert ("Trois répétitions par pli rejouent les deux exécutions, en commençant tour à tour par l'une et par l'autre, "
            "d'un pli au suivant aussi.") in planifier
    assert "La grille se lit sur les 4 plis réunis : confirmé, budget tenu, si dans chaque pli" in planifier
    assert "Aucune règle ne se lit sur ces chiffres" in planifier and f"(../configs/{PROTOCOLE.name})" in planifier
    # ---- « Réaliser » : l'ordre écrit, aucune exécution interrompue ni en échec, le commit noté par les rapports
    rapports = [rapport for pli in PLIS for rapport in publies[pli][0]]
    assert [rapport["ordre"] for rapport in rapports] == ordre
    assert sum(len(rapport["executions"]) for rapport in rapports) == 2 * len(PLIS) * prevues
    assert all(rapport["complete"] and not rapport["meta"]["code"]["modifie"] for rapport in rapports)
    assert [rapport["meta"]["date"] for rapport in rapports] == sorted(rapport["meta"]["date"] for rapport in rapports)
    code = {rapport["meta"]["code"]["commit"] for rapport in rapports}
    assert len(code) == 1 and f"code [`{code.pop()[:7]}`]" in commits and "protocole [`" in commits
    assert "chaque rapport note le commit du code, celui de la commande publiée, sans modification" in realiser
    assert "les exécutions ont suivi l'ordre écrit dans le protocole, un pli après l'autre" in realiser
    assert "Aucune répétition n'a été interrompue ni refaite, et aucune exécution n'a échoué." in realiser
    assert f"`{mesure['commande']} relire`" in realiser
    assert ("Un essai court (`--limite`) est permis avant, pour vérifier que les modèles de chaque pli se chargent et "
            "que la commande tourne : il s'écrit hors des mesures publiées.") in regles
    assert ("Un essai court de la commande, permis par le protocole, a tourné une fois, avant la publication des "
            "commits, sur quelques passages de chaque pli, pour vérifier que les modèles de chaque pli se chargent et "
            "que la commande tourne. Écrit hors des mesures publiées, aucune lecture n'en est tirée.") in realiser
    assert not [f for pli in PLIS for f in etape.dossier_des_mesures(protocole, pli).glob("*essai*")]
    assert (a["parts"], b["parts"]) == ("inspection.parts_du_calcul:ChaineChronometree",
                                        "inspection.recadrage_fils:ChaineAuRecadrageEnFils")
    assert ("Le code publié de l'inspection n'a pas été touché : la référence charge la chaîne qui relève ses parts, "
            "celle de l'étape 19, et le traitement lu celle de l'étape 20, avec les fichiers du pli.") in realiser
    assert ("au lancement, la commande a recalculé le seuil et les verdicts attendus de chaque chaîne dans chaque pli, et "
            "avant chaque répétition elle a comparé l'empreinte des fichiers de modèles du pli à celle que la fiche de "
            "l'étape 13 publie") in realiser
    assert "Rien n'a été exporté ni réentraîné" in realiser
    assert "Aucun modèle n'a été chargé et aucune durée n'a été relevée" in realiser
    assert all(s["plis"][pli]["etat_de_la_machine"]["processeur_occupe_pct"]["max"] < 15 for pli in PLIS)
    assert ("La machine était dans son état ordinaire, ses applications ouvertes, sans calcul lourd étranger à ce "
            "dépôt.") in realiser
    # ---- « La suite » ne déclare plus cette étape : ce qu'elle a trouvé, ce qui reste proposé, ce qui manque encore
    assert "L'étape 21 est déclarée" not in suite and "<!-- debut:journal traitement_plis -->" not in suite
    assert suite.split("\n\n")[1].startswith("Aucune étape n'est déclarée pour l'instant.")
    assert ("Ce qui manquait pour adopter ce traitement restait écrit : juger dans les plis officiels la chaîne dont "
            "l'étape 1 passe à 320 px, et décider du rejeu qui décode après le calcul. L'étape 21 a mesuré la première, "
            "dans le flux des trois caméras : dans chacun des 4 plis officiels, avec les modèles du pli, le traitement "
            "proposé rend ses résultats plus tôt que la chaîne publiée, dans le budget, sans perdre d'image, et chaque "
            "passage reçoit le verdict attendu. Il reste proposé, sans être adopté : ce qui manquait du côté des plis "
            "est fait. La seconde n'est pas déclarée, et rien ne dit qu'elles suffisent sur une ligne.") in suite
