"""Le protocole de l'étape 12 (la chaîne avec moins de pixels), tel qu'il est écrit avant toute mesure : il ne
redéfinit rien des étapes 5, 10 et 11, seules les deux tailles changent, les neuf chaînes, le nombre de répétitions et
leur ordre sont fixés, la chaîne que la grille lit est nommée d'avance, et ce qu'il dit connu d'avance se retrouve
dans les mesures publiées."""
import itertools
import json
import math
import random
import re
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import RACINE, RESULTATS
from inspection.evaluation import BUDGET_MS, CADENCE, NB_CAMERAS
from inspection.quantification import forme_de_la_reference, lecture_du_budget

PROTOCOLE = RACINE / "configs" / "moins_de_pixels.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etapes(protocole):
    """Les protocoles des étapes 5, 10 et 11, que celui-ci lit sans rien en redéfinir : {numéro: protocole}."""
    return {n: tomllib.loads((PROTOCOLE.parent / protocole[f"etape_{n}"]["protocole"]).read_text()) for n in (5, 10, 11)}


@pytest.fixture(scope="module")
def publie(etapes):
    """Le dossier des mesures publiées du découpage de l'étape 5."""
    return RESULTATS / etapes[5]["mesure"]["decoupage"]


def a_plat(texte):
    """Les commentaires du protocole sur une seule ligne : une phrase s'y retrouve où qu'elle soit coupée."""
    return re.sub(r"\s+", " ", " ".join(ligne.lstrip("#") for ligne in texte.splitlines() if ligne.startswith("#")))


def fr(valeur, decimales=1):
    return f"{valeur:.{decimales}f}".replace(".", ",")


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_5_10_et_11(protocole, etapes, publie):
    # les poids, le moteur, la référence PyTorch, le budget, l'environnement, le flux et ses traitements se lisent
    # dans les protocoles des étapes 5 et 11
    assert not {"poids", "moteur", "reference", "budget", "environnement", "flux", "traitements", "arrivees"} & set(protocole)
    assert etapes[5]["budget"]["cameras"] == etapes[11]["flux"]["cameras"] == NB_CAMERAS
    assert etapes[5]["budget"]["images_par_seconde"] == etapes[11]["flux"]["images_par_seconde"] == CADENCE
    assert abs(etapes[5]["budget"]["ms_par_image"] - BUDGET_MS) < 0.05
    # la variante est celle que la mesure publiée de l'étape 5 cite, et que les grilles des étapes 10 et 11 lisent
    variante = f"{etapes[5]['moteur']['nom']}_{protocole['etape_5']['variante']}"
    mesure5 = json.loads((publie / etapes[5]["mesure"]["rapport"]).read_text())
    assert variante == lecture_du_budget(mesure5)["variante_citee"] == "coreml_int8"
    assert protocole["etape_5"]["variante"] == etapes[10]["lecture"]["variante"] in etapes[5]["moteur"]["variantes"]
    # la référence charge les fichiers de modèles de l'étape 10 : sa fiche est publiée, avec leur empreinte
    e10 = protocole["etape_10"]
    assert (e10["dossier"], e10["modeles"]) == (etapes[10]["mesure"]["dossier"], etapes[10]["mesure"]["modeles"])
    fiche = json.loads((publie / e10["dossier"] / e10["modeles"]).read_text())
    assert all(len(fiche["modeles"][variante][etape]["sha256"]) == 64 for etape in ("etape1", "etape2"))
    # le flux est celui de l'étape 11, avec le traitement et l'arrivée que sa grille lit
    e11, lecture11 = protocole["etape_11"], etapes[11]["lecture"]
    assert (e11["traitement"], e11["arrivee"]) == (lecture11["traitement"], lecture11["arrivee"])
    assert e11["dossier"] == etapes[11]["mesure"]["dossier"]
    traitement = etapes[11]["traitements"][e11["traitement"]]
    assert traitement["moteur"] == variante and traitement["lot_max"] == 1 and etapes[11]["flux"]["chaine"] == 1
    # tout s'écrit dans un dossier à part : aucun fichier des étapes 0, 5, 10 et 11 n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["etape_du_journal"] == 12 and mesure["dossier"] == "moins_de_pixels"
    assert mesure["dossier"] not in (e10["dossier"], e11["dossier"])
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz"}
    assert mesure["brut"].format(partition="test", chaine="320_640") == "brut/test_320_640.json.gz"
    assert protocole["pixels"]["dossier_des_modeles"] != "repetitions_coreml"       # celui des modèles de l'étape 10


def test_seules_les_deux_tailles_changent_et_les_neuf_chaines_sont_fixees(protocole, etapes, publie):
    pixels, chaines = protocole["pixels"], protocole["chaines"]
    assert pixels["tailles"] == [640, 480, 320] and pixels["publiee"] == 640
    # la taille publiée est celle de l'étape 5, pour les deux étapes de la chaîne
    assert etapes[5]["moteur"]["taille_etape1"] == etapes[5]["moteur"]["taille_etape2"] == pixels["publiee"]
    assert chaines["noms"] == [f"{a}_{b}" for a, b in itertools.product(pixels["tailles"], repeat=2)]
    assert len(chaines["noms"]) == 9 and chaines["reference"] == "640_640" == f"{pixels['publiee']}_{pixels['publiee']}"
    # dans le flux : la référence, la chaîne lue et la plus légère
    plus_legere = f"{min(pixels['tailles'])}_{min(pixels['tailles'])}"
    assert chaines["flux"] == [chaines["reference"], protocole["lecture"]["chaine"], plus_legere]
    assert set(chaines["flux"]) <= set(chaines["noms"]) and len(set(chaines["flux"])) == 3
    # les formes fixes de l'étape 1 sont celles que la référence PyTorch donne aux images des caméras, à chaque taille
    fiche = json.loads((publie / protocole["etape_10"]["dossier"] / protocole["etape_10"]["modeles"]).read_text())
    (hauteur, largeur), = fiche["formes_fixes"]["images_des_cameras"]
    for taille in pixels["tailles"]:
        assert pixels["forme_de_l_etape1"][str(taille)] == list(forme_de_la_reference(hauteur, largeur, taille))
    assert pixels["forme_de_l_etape1"]["640"] == fiche["formes_fixes"]["etape1"] and fiche["formes_fixes"]["etape2"] == [640, 640]
    texte = a_plat(PROTOCOLE.read_text())
    assert "384 x 480 px et 256 x 320 px, hauteur puis largeur" in texte
    assert protocole["localisation"]["iou_min"] == 0.5 and "d'au moins 0,5" in texte


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole):
    chaines, ordre, nombre = protocole["chaines"], protocole["ordre"], protocole["repetitions"]["nombre"]
    assert nombre == 5 == len(ordre["chaines"]) == len(ordre["flux"])
    assert protocole["repetitions"]["partitions"] == ["val", "test"]
    # chaque répétition fait passer les 9 chaînes une fois, puis rejoue le flux avec les 3 chaînes nommées
    for une_a_la_fois, dans_le_flux in zip(ordre["chaines"], ordre["flux"]):
        assert sorted(une_a_la_fois) == sorted(chaines["noms"]) and sorted(dans_le_flux) == sorted(chaines["flux"])
    # l'ordre écrit est bien celui du tirage annoncé : il n'a pas été choisi
    tirage, attendu = random.Random(ordre["graine"]), {"chaines": [], "flux": []}
    for _ in range(nombre):
        attendu["chaines"].append(tirage.sample(chaines["noms"], len(chaines["noms"])))
        attendu["flux"].append(tirage.sample(chaines["flux"], len(chaines["flux"])))
    assert (ordre["chaines"], ordre["flux"]) == (attendu["chaines"], attendu["flux"])
    assert len({tuple(r) for r in ordre["chaines"]}) == nombre
    etat = protocole["etat_de_la_machine"]
    assert etat["fenetre_s"] == 10 and etat["noms_de_processus"] is False
    assert etat["releves"] == ["processeur_occupe_pct", "memoire_disponible_pct", "charge_1_min", "processus"]


def test_la_chaine_lue_et_la_grille_sont_fixees_d_avance(protocole):
    lecture, chaines = protocole["lecture"], protocole["chaines"]
    # la chaîne lue ne réduit que l'étape 1 : le défaut garde ses pixels
    assert lecture["chaine"] == "320_640" and lecture["reference"] == chaines["reference"] == "640_640"
    assert lecture["chiffres"] == ["mediane", "p95"] and lecture["precision_ms"] == 0.1 and lecture["passages_de_test"] == 25
    assert lecture["rangements"] == math.comb(10, 5) == 252 and lecture["separations_dans_ce_sens"] == 1
    assert set(lecture) == {"chaine", "reference", "chiffres", "precision_ms", "passages_de_test", "memes_verdicts",
                            "plus_rapide", "rangements", "separations_dans_ce_sens", "flux", "incomplete",
                            "verdicts_changes", "pas_plus_rapide", "plus_rapide_budget_tenu", "plus_rapide_budget_depasse"}
    assert "à chacune des 5 répétitions" in lecture["memes_verdicts"] and "25 passages de test" in lecture["memes_verdicts"]
    assert "toutes sous les 5 médianes de la référence" in lecture["plus_rapide"] and "95e centiles" in lecture["plus_rapide"]
    # « budget tenu » demande la lecture « tenu » du flux; à défaut, l'étape le dit dépassé
    assert "le flux se lit « tenu »" in lecture["plus_rapide_budget_tenu"]
    assert "ne se lit pas « tenu »" in lecture["plus_rapide_budget_depasse"]
    texte = a_plat(PROTOCOLE.read_text())
    for phrase in ("La chaîne que la grille lit, fixée d'avance : « 320_640 »", "elles ne changent pas la lecture de l'étape",
                   "ne serait pas adoptée ici : ce serait la choisir en regardant le test",
                   "quel que soit le temps gagné, ce n'est plus la même chaîne", "1 fois sur 252"):
        assert phrase in texte, phrase


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, etapes, publie):
    texte = a_plat(PROTOCOLE.read_text())
    variante = f"{etapes[5]['moteur']['nom']}_{protocole['etape_5']['variante']}"
    # étape 5 : la latence de la chaîne une image à la fois, et celle de ses trois parties
    latence = json.loads((publie / etapes[5]["mesure"]["rapport"]).read_text())["variantes"][variante]["latence"]
    assert (f"{fr(latence['chaine_sans_lecture']['mediane'])} ms à la médiane : {fr(latence['etape1']['mediane'])} ms pour "
            f"l'étape 1, {fr(latence['recadrage']['mediane'])} ms pour le recadrage et {fr(latence['etape2']['mediane'])} ms "
            "pour l'étape 2") in texte
    # étape 10 : la plus petite et la plus grande valeur de ses 10 répétitions
    s10 = json.loads((publie / etapes[10]["mesure"]["dossier"] / etapes[10]["mesure"]["synthese"]).read_text())
    plages = {chiffre: [v for etat in etapes[10]["etats"]["ordre"] for v in s10["variantes"][variante][chiffre][etat]]
              for chiffre in ("mediane", "p95")}
    assert (f"{fr(min(plages['mediane']))} à {fr(max(plages['mediane']))} ms à la médiane, {fr(min(plages['p95']))} à "
            f"{fr(max(plages['p95']))} ms au 95e centile") in texte
    # étape 11 : le flux, pour le traitement et l'arrivée que sa grille lit
    e11 = protocole["etape_11"]
    s11 = json.loads((publie / e11["dossier"] / etapes[11]["mesure"]["synthese"]).read_text())
    lue = s11["combinaisons"][f"{e11['traitement']}/{e11['arrivee']}"]

    def plage(valeurs):
        return f"{fr(min(valeurs))} à {fr(max(valeurs))} ms"

    assert s11["lecture"]["etape"] == "suivi" and f"{plage(lue['total']['p95'])} au 95e centile" in texte
    assert f"la troisième image servie sort, à la médiane, {plage(lue['total_par_rang_de_service']['3'])} après" in texte
    assert f"après trois calculs de {plage(lue['calcul']['mediane'])}" in texte
    assert f"{fr(s11['budget_ms_par_image'])} ms" in texte and f"({fr(s11['periode_ms'])} ms)" in texte
    assert abs(s11["budget_ms_par_image"] / 3 - 7) < 0.5 and "soit 7 ms environ par image" in texte
    # l'augmentation d'échelle de l'entraînement est celle de la bibliothèque : le script d'entraînement n'en fixe pas
    from ultralytics.cfg import DEFAULT_CFG_DICT
    assert DEFAULT_CFG_DICT["scale"] == 0.5 and "scale" not in (RACINE / "scripts" / "entrainer.py").read_text()
    assert "l'augmentation d'échelle par défaut de la bibliothèque (0,5)" in texte


def test_le_protocole_ne_promet_pas_plus_que_la_mesure():
    brut = PROTOCOLE.read_text()
    texte = a_plat(brut)
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "la chaîne n'est pas présentée comme temps réel" in texte and texte.count("temps réel") == 1
    for point in ("Ce qui change, et rien d'autre : deux nombres", "Aucun modèle n'est réentraîné",
                  "Ce qui était connu avant la mesure", "Ce qui sera publié, quoi qu'il arrive", "Ce que la mesure ne dira pas",
                  "Ce qui suivra la mesure", "aucune n'est écartée, aucune n'est choisie", "tirés au sort une seule fois",
                  "Aucun nom de processus n'est relevé ni publié", "ne sont pas réécrites",
                  "la lecture « budget tenu de la livraison au résultat » n'est donc pas attendue",
                  "Rien de tout cela n'est une mesure de cette étape", "aucune caméra n'est branchée",
                  "rien n'est remesuré avec Core ML FP16 ni sur le GPU NVIDIA", "Les plis ne sont pas rejoués",
                  "un recadrage ajusté à la pièce plutôt que carré demanderait un modèle par forme, et n'est pas essayé",
                  "La chaîne publiée, ses commandes et ses autres mesures gardent 640 px",
                  "Le résumé du README n'est pas modifié", "Les latences se lisent à 0,1 ms"):
        assert point in texte, point
    assert max(len(ligne) for ligne in brut.splitlines() if ligne.startswith("#")) <= 118
