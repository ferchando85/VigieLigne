"""L'étape 22 du journal (l'adoption du traitement).

D'abord son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 11 et 20; le rejeu
est fixé pour les trois exécutions; les deux références reprennent des traitements de l'étape 11; l'option de la
commande et ce qu'elle refuse sont écrits; les répétitions et leur ordre sont fixés; la grille n'a que trois
lectures; ce qui suit chaque lecture est fixé; et ce qu'il dit connu d'avance se retrouve dans les mesures publiées
des étapes 0, 11, 20 et 21.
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
PROTOCOLE = RACINE / "configs" / "traitement_adopte.toml"
LECTURES = {"adopte", "non_adopte", "incomplete"}
DEPART, PUBLIEE = "pytorch_lots_decodage_decale", "coreml_int8_decodage_decale"
ADOPTE = "coreml_int8_processus_320_recadrage_fils"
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


def publie(*morceaux):
    return json.loads(RESULTATS.joinpath(*morceaux).read_text())


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    return lire(protocole["etape_11"]["protocole"])


@pytest.fixture(scope="module")
def etape20(protocole):
    return lire(protocole["etape_20"]["protocole"])


@pytest.fixture(scope="module")
def texte():
    return a_plat(PROTOCOLE.read_text())


# ------------------------------------------------------------------ le protocole, écrit avant la mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_11_et_20(protocole, etape11, etape20):
    assert protocole["mesure"]["etape_du_journal"] == 22
    assert protocole["mesure"]["commande"] == "python scripts/banc_traitement_adopte.py"
    # le flux, la chaîne en ligne, l'arrivée, l'état de la machine et le traitement à adopter se lisent ailleurs
    for section in ("flux", "arrivees", "etat_de_la_machine", "etape_5", "etape_10", "chaines", "recadrage"):
        assert section not in protocole
    e11, e20, e21 = protocole["etape_11"], protocole["etape_20"], protocole["etape_21"]
    assert e11["protocole"] == "latence_flux.toml" and e11["arrivee"] in etape11["arrivees"]["noms"]
    assert (e11["protocole"], e11["arrivee"]) == (etape20["etape_11"]["protocole"], etape20["etape_11"]["arrivee"])
    assert (e11["dossier"], e11["synthese"]) == (etape11["mesure"]["dossier"], etape11["mesure"]["synthese"])
    assert (e20["dossier"], e20["synthese"]) == (etape20["mesure"]["dossier"], etape20["mesure"]["synthese"])
    etape21 = lire("traitement_dans_les_plis.toml")["mesure"]
    assert (e21["dossier"], e21["synthese"]) == (etape21["dossier"], etape21["synthese"])
    # la mesure s'écrit dans un dossier à elle
    dossiers = {lire(chemin.name)["mesure"]["dossier"] for chemin in (RACINE / "configs").glob("*.toml")
                if chemin != PROTOCOLE and "dossier" in lire(chemin.name).get("mesure", {})}
    assert protocole["mesure"]["dossier"] == "traitement_adopte" not in dossiers


def test_le_traitement_est_celui_de_l_etape_20_et_les_references_celles_de_l_etape_11(protocole, etape11, etape20,
                                                                                       texte):
    t, e11 = protocole["traitements"], protocole["etape_11"]
    assert (t["depart"], t["publiee"], t["adopte"]) == (DEPART, PUBLIEE, ADOPTE)
    # le traitement à adopter est celui que l'étape 20 a lu, pris dans son protocole : ce fichier ne le redéfinit pas
    assert ADOPTE not in t and etape20["traitements"]["lus"] == [ADOPTE] == [protocole["etape_20"]["traitement"]]
    adopte = etape20["traitements"][ADOPTE]
    assert (adopte["moteur"], adopte["chaine"], adopte["copies"], adopte["recadrage"]) \
        == ("coreml_int8_320", "320_640", "processus", "fils")
    # chaque référence reprend un traitement de l'étape 11, avec ses deux tailles et le rejeu fixé, sans copie
    for nom, de_l_etape_11 in ((DEPART, e11["depart"]), (PUBLIEE, e11["publiee"])):
        publiee, reference = etape11["traitements"][de_l_etape_11], t[nom]
        assert {cle: reference[cle] for cle in publiee} == publiee and "copies" not in reference
        assert set(reference) == set(publiee) | {"chaine", "decodage_apres_periodes"}
        assert reference["chaine"] == "640_640"
    assert (e11["depart"], e11["publiee"]) == ("pytorch_lots", "coreml_int8")
    assert e11["publiee"] == etape11["lecture"]["traitement"]        # celle que le tableau du journal lit aujourd'hui
    assert t[DEPART]["lot_max"] == 3 and t[DEPART]["moteur"] == "pytorch_fp32" and t[PUBLIEE]["lot_max"] == 1
    assert "Rien n'est exporté ni réentraîné" in texte
    assert "Le traitement lui-même ne change pas" in texte
    assert "Leurs mesures restent publiées" in texte


def test_le_rejeu_est_fixe_pour_les_trois_executions(protocole, etape20, texte):
    rejeu, t = protocole["rejeu"], protocole["traitements"]
    assert rejeu["decodage_apres_periodes"] == 0.5 == etape20["traitements"][ADOPTE]["decodage_apres_periodes"]
    assert all(t[nom]["decodage_apres_periodes"] == rejeu["decodage_apres_periodes"] for nom in (DEPART, PUBLIEE))
    for phrase in ("décode l'image suivante une demi-période après la livraison",
                   "il retire du calcul un travail que le banc ajoutait",
                   "il n'y met pas ce qu'une ligne a, la réception d'une image",
                   "le décodage de l'image suivante tombe encore pendant la fin du calcul",
                   "la grille ne lit les références que pour la condition (e)",
                   "garde le rejeu de l'étape 0, pour que son fichier publié se refasse tel qu'il a été mesuré"):
        assert phrase in texte
    assert "étape 0" in rejeu["sans_option"]


def test_l_option_de_la_commande_et_ce_qu_elle_refuse_sont_ecrits(protocole, etape20, texte):
    commande = protocole["commande"]
    assert (commande["script"], commande["option"]) == ("scripts/inspecter_en_direct.py", "--copie-par-camera")
    assert (RACINE / commande["script"]).exists()
    assert commande["chaine"] == etape20["traitements"][ADOPTE]["chaine"] and commande["executions"] == 1
    assert commande["rapport"] == "en_ligne.json" and commande["detail"].endswith(".json.gz")
    assert {"--chaine 2", "--decoupage", "--etape1", "--etape2", "--rejouer", "--afficher", "--enregistrer"} \
        <= set(commande["refuse"])
    for phrase in ("« --copie-par-camera »", "aucun fichier de l'étape 0 n'est réécrit",
                   "Sans l'option, la commande ne change pas",
                   "elle reste dans la commande quelle que soit la lecture",
                   "une seule exécution de l'inspection en direct avec l'option et rien d'autre, sur les 25 passages de test",
                   "Le contrôle n'est pas refait s'il est allé au bout, quel que soit son résultat; interrompu, il est "
                   "refait, et ce qu'il avait écrit reste à côté"):
        assert phrase in texte
    assert protocole["adoption"]["decision"] == "2026-12-25"
    assert "La décision de l'adopter a été prise le 25 décembre 2026, après la lecture de l'étape 21" in texte


def test_les_repetitions_et_leur_ordre_sont_fixes(protocole, etape11, texte):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    noms, arrivee = [DEPART, PUBLIEE, ADOPTE], protocole["etape_11"]["arrivee"]
    assert nombre == 5 == etape11["repetitions"]["nombre"]
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    assert len(ordre["repetitions"]) == nombre
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # la première répétition suit le tirage annoncé; à chaque suivante, le premier passe en dernier
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 22 and "random.Random(22).sample(traitements, 3)" in ordre["tirage"]
    assert ordre["repetitions"] == [[f"{premiere[(rang + cran) % 3]}/{arrivee}" for rang in range(3)]
                                    for cran in range(nombre)]
    # aucun traitement n'est toujours rejoué à la même place
    for nom in noms:
        assert len({repetition.index(f"{nom}/{arrivee}") for repetition in ordre["repetitions"]}) == 3
    assert "Les répétitions, fixées d'avance : 5, soit 15 exécutions" in texte
    assert "le traitement qui passait en premier passe en dernier" in texte
    assert "Une répétition complète n'est jamais refaite" in texte and "rien n'est écarté, rien n'est choisi" in texte


def test_la_grille_n_a_que_trois_lectures(protocole, etape11, texte):
    lecture = protocole["lecture"]
    assert LECTURES <= set(lecture)
    assert (lecture["traitement"], lecture["references"]) == (ADOPTE, [DEPART, PUBLIEE])
    assert (lecture["arrivee"], lecture["duree"], lecture["centile"]) == ("simultanee", "total", 95)
    # les quatre conditions de l'étape 11, telles quelles, puis « plus court » et le contrôle de la commande
    assert lecture["conditions"] == [*etape11["lecture"]["conditions"], "plus_court", "commande"]
    for condition in ("avant_l_image_suivante", "budget_par_image"):
        assert lecture[condition] == etape11["lecture"][condition]
    assert "(étape 12)" in lecture["memes_verdicts"] and "chaque référence" in lecture["plus_court"]
    assert "une pièce par passage" in lecture["commande"] and "budget de cadence" in lecture["commande"]
    assert "à chacune des 5 répétitions" in lecture["adopte"] and "le contrôle de la commande" in lecture["adopte"]
    from math import comb
    assert comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "« Incomplète » : moins de 5 répétitions mesurées pour l'un des trois traitements" in texte
    assert "Il n'y a pas de lecture intermédiaire" in texte
    assert "un budget dépassé une seule fois la défait" in texte


def test_ce_qui_suit_chaque_lecture_est_fixe_d_avance(texte):
    for phrase in ("le point de départ ne bouge pas", "les mesures des étapes 5 et 10 à 21 ne sont pas réécrites",
                   "ils restent ceux de la chaîne à 640 px avec les poids publiés",
                   "« Adopté » : le traitement est celui de l'inspection en direct avec Core ML",
                   "la ligne des trois caméras ensemble donne ses chiffres de cette étape dans la colonne « Aujourd'hui »",
                   "ce que le point de départ donne avec le rejeu fixé",
                   "Le résumé du README cite le traitement à la ligne de l'inspection en direct",
                   "Le rejeu fixé est celui des mesures du flux à partir de cette étape",
                   "« Non adopté » : le traitement reste proposé, le tableau et le résumé du README ne changent pas",
                   "l'option reste dans la commande, pour un traitement proposé",
                   "« Incomplète » : rien ne change"):
        assert phrase in texte


def test_ce_qui_est_releve_a_cote_est_fixe_d_avance(protocole, etape20):
    assert protocole["parts"]["colonnes"] == COLONNES == etape20["parts"]["colonnes"]
    assert protocole["parts"]["familles"] == etape20["parts"]["familles"]
    assert protocole["parts"]["releve"] == etape20["parts"]["releve"] == "inspection.parts_du_calcul:ChaineChronometree"
    assert protocole["parts"]["pour"] == [PUBLIEE, ADOPTE]           # le point de départ traite par lots
    assert protocole["parts"]["a_cote"] == ["calcul", "recadrage"] and protocole["parts"]["regle"].startswith("aucune")
    assert protocole["livraisons"]["colonnes"] == etape20["livraisons"]["colonnes"]
    assert protocole["livraisons"]["regle"].startswith("aucune")
    assert protocole["instants_complets"] == {cle: etape20["instants_complets"][cle]
                                              for cle in ("images", "duree", "centile", "pourquoi")}
    assert set(protocole["a_cote"]) == {"references", "rejeu"} and "aucune règle" in protocole["a_cote"]["rejeu"]


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, texte):
    e11, e20, e21 = protocole["etape_11"], protocole["etape_20"], protocole["etape_21"]
    arrivee = e11["arrivee"]
    # le point de départ : l'inspection en direct publiée à l'étape 0
    depart = publie("supervised_all", "en_ligne.json")
    l = depart["latence_ms"]
    assert f"une latence de {str(l['mediane']).replace('.', ',')} ms à la médiane et de " \
           f"{str(l['p95']).replace('.', ',')} ms au 95e centile, sans image perdue" in texte
    assert depart["images"]["ecartees_tampon_plein"] == 0 and depart["reglages"]["lot_max"] == 3
    assert depart["moteur"] == "PyTorch" and "MPS" in depart["appareil"]
    # l'étape 11 : le point de départ remesuré dans son flux, et la chaîne publiée avec Core ML
    synthese_11 = publie("supervised_all", e11["dossier"], e11["synthese"])
    c = synthese_11["combinaisons"][f"{e11['depart']}/{arrivee}"]
    assert f"un total de {plage(c['total']['mediane'])} ms à la médiane et de {plage(c['total']['p95'])} ms au 95e " \
           "centile" in texte
    c = synthese_11["combinaisons"][f"{e11['publiee']}/{arrivee}"]
    assert f"{plage(c['total']['mediane'])} ms à la médiane et {plage(c['total']['p95'])} ms au 95e centile; le flux " \
           "est suivi, le budget par image de 22,2 ms est dépassé" in texte
    assert c["lecture"] == "suivi" and synthese_11["budget_ms_par_image"] == 22.2
    assert synthese_11["lecture"]["traitement"] == e11["publiee"]
    assert "ne dépasse pas la période d'une caméra, 66,7 ms" in texte and synthese_11["periode_ms"] == 66.7
    # l'étape 20 : le traitement, sur le découpage principal
    synthese_20 = publie("supervised_all", e20["dossier"], e20["synthese"])
    c = synthese_20["combinaisons"][f"{ADOPTE}/{arrivee}"]
    assert synthese_20["passages"] == 25 and "sur les 25 passages de test du découpage principal" in texte
    assert f"un total de {plage(c['total']['mediane'])} ms à la médiane et de {plage(c['total']['p95'])} ms au 95e " \
           "centile, aucune image perdue, les mêmes verdicts" in texte
    assert c["lecture"] == "tenu" and sum(c["images"]["ecartees_tampon_plein"]) == 0
    # l'étape 21 : dans les 4 plis, le traitement et la chaîne publiée avec une seule copie, le même rejeu
    synthese_21 = publie(e21["dossier"], e21["synthese"])
    assert synthese_21["lecture"]["etape"] == "confirme_budget_tenu" and len(synthese_21["plis"]) == 4
    p95 = {nom: [valeur for pli in synthese_21["plis"].values()
                 for valeur in pli["combinaisons"][f"{nom}/{arrivee}"]["total"]["p95"]] for nom in (ADOPTE, PUBLIEE)}
    assert f"un 95e centile de {plage(p95[ADOPTE])} ms, quand la chaîne publiée avec une seule copie y a un 95e " \
           f"centile de {plage(p95[PUBLIEE])} ms avec le même rejeu" in texte
    # ce qui n'a pas été regardé
    assert "la commande d'inspection en direct n'a jamais été lancée avec le traitement : l'option n'existait pas" in texte
    assert "cette étape n'est pas une découverte, elle fait tenir une décision" in texte


def test_le_protocole_dit_ce_que_la_mesure_ne_dira_pas(texte):
    for phrase in ("Elle vaut pour cette machine, ce jour-là", "il ne tourne ni sur le GPU NVIDIA ni dans l'intégration continue",
                   "dépend des cœurs libres", "aucune caméra n'est branchée",
                   "pas dans la même exécution", "Le contrôle est une seule exécution",
                   "ne sont pas branchés sur le traitement",
                   "Aucun nom de processus n'est relevé ni publié",
                   "Aucune évaluation hors ligne n'est refaite"):
        assert phrase in texte
    # la seule phrase qui parle de temps réel est celle qui dit que la chaîne ne l'est pas
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte
