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
