"""Le protocole de l'étape 12 (la chaîne avec moins de pixels), tel qu'il est écrit avant toute mesure : il ne
redéfinit rien des étapes 5, 10 et 11, seules les deux tailles changent, les neuf chaînes, le nombre de répétitions et
leur ordre sont fixés, la chaîne que la grille lit est nommée d'avance, et ce qu'il dit connu d'avance se retrouve
dans les mesures publiées. Puis la commande qui fera la mesure, avec des mesures d'imitation : les modèles (ceux de
l'étape 10 et quatre exports), l'ordre tiré au sort, une répétition complète jamais refaite, une répétition
interrompue mise de côté, l'échec d'une chaîne ou d'un rejeu, chaque lecture de la grille, et le détail qui redonne
chaque chiffre du rapport. Enfin ce que les pages en écriront, pour chaque lecture de la grille."""
import gzip
import hashlib
import itertools
import json
import math
import random
import re
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import flux, pixels
from inspection import repetitions as rep
from inspection.chemins import RACINE, RESULTATS
from inspection.evaluation import BUDGET_MS, CADENCE, NB_CAMERAS
from inspection.quantification import forme_de_la_reference, lecture_du_budget
from scripts import banc_flux
from scripts import banc_pixels as commande
from scripts import remplir_readme as pages
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures
from tests.imitation import PASSAGES, fabriquer, vue_brute, vues_brutes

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


# ------------------------------------------------------------------ les modèles : ceux de l'étape 10, et quatre exports

def faux_dossier_de_poids(protocole, etapes, racine, monkeypatch):
    """Deux fichiers de poids, les deux modèles de l'étape 10 et sa fiche, tous d'imitation; l'export est remplacé
    par une fonction qui écrit un petit fichier et note ce qu'on lui demande. Rend (dossier des poids, exports)."""
    decoupage, e10, exports = etapes[5]["mesure"]["decoupage"], protocole["etape_10"], []
    poids = racine / "poids" / decoupage
    (poids / rep.DOSSIER_DES_MODELES).mkdir(parents=True)
    chemins = {"etape1": poids / "etape1.pt", "etape2": poids / "etape2_type.pt"}
    publies = {}
    for etape, chemin in chemins.items():
        chemin.write_text(f"poids {etape}")
        modele = poids / rep.DOSSIER_DES_MODELES / f"{chemin.stem}_int8.mlpackage"
        modele.write_text(f"modèle {etape} de l'étape 10")
        publies[etape] = {"fichier": modele.name, "sha256": rep.empreinte(modele), "taille_mo": 2.7, "export_s": 16.8,
                          "unites_de_calcul": {"chargement": "CPU_AND_NE"}}
    fiche = racine / "resultats" / decoupage / e10["dossier"] / e10["modeles"]
    fiche.parent.mkdir(parents=True)
    fiche.write_text(json.dumps({"modeles": {"coreml_int8": publies, "coreml_fp16": {}}}))

    def faux_export(poids, moteur, precision, taille, calibration, fraction, cible, appareil):
        exports.append((Path(poids).name, moteur, precision, taille, calibration, fraction, Path(cible).name, appareil))
        Path(cible).write_text(f"{Path(poids).stem} à {taille}")
        return 1.5
    monkeypatch.setattr(rep, "verifier_les_poids", lambda etape5, dossier=None: chemins)
    monkeypatch.setattr(pixels, "exporter", faux_export)
    monkeypatch.setattr(pixels, "tailles_des_passages", lambda decoupage: {(1842, 2456)})
    monkeypatch.setattr(pixels, "unites_de_calcul", lambda modele: {"chargement": "CPU_AND_NE"})
    monkeypatch.setattr(pixels, "versions_moteur", lambda moteur: {"coremltools": "9.0"})
    return poids, exports


def test_la_reference_garde_les_fichiers_de_l_etape_10_et_quatre_modeles_sont_exportes(protocole, etapes, tmp_path,
                                                                                      monkeypatch):
    poids, exports = faux_dossier_de_poids(protocole, etapes, tmp_path, monkeypatch)
    racine, cible = tmp_path / "resultats", protocole["pixels"]["dossier_des_modeles"]
    fiche = pixels.exporter_les_modeles(protocole, etapes[5], racine)
    # quatre exports, avec la fonction et les réglages du banc de l'étape 5 : aucune image de calibration, le processeur
    assert exports == [
        ("etape1.pt", "coreml", "int8", (384, 480), None, 0.5, "etape1_int8_480.mlpackage", "cpu"),
        ("etape2_type.pt", "coreml", "int8", (480, 480), None, 0.5, "etape2_type_int8_480.mlpackage", "cpu"),
        ("etape1.pt", "coreml", "int8", (256, 320), None, 0.5, "etape1_int8_320.mlpackage", "cpu"),
        ("etape2_type.pt", "coreml", "int8", (320, 320), None, 0.5, "etape2_type_int8_320.mlpackage", "cpu")]
    assert sorted(f.name for f in (poids / cible).iterdir()) == sorted(e[6] for e in exports)
    # à 640 px, les deux fichiers de l'étape 10, avec l'empreinte qu'elle a publiée : rien n'en est réexporté
    publies = pixels.modeles_de_l_etape_10(protocole, etapes[5], racine)
    for etape in pixels.ETAPES:
        reference = fiche["modeles"]["640"][etape]
        assert reference["sha256"] == publies[etape]["sha256"] and reference["origine"] == pixels.ORIGINE_ETAPE_10
        assert reference["dossier"].endswith(f"/{rep.DOSSIER_DES_MODELES}")
        assert fiche["modeles"]["320"][etape]["dossier"].endswith(f"/{cible}")
    assert {taille: m["etape1"]["forme"] for taille, m in fiche["modeles"].items()} == {
        taille: forme for taille, forme in protocole["pixels"]["forme_de_l_etape1"].items()}
    assert fiche["variante"] == "coreml_int8" and fiche["images_des_cameras"] == [[1842, 2456]]
    sortie = pixels.dossier_des_mesures(protocole, etapes[5], racine) / protocole["mesure"]["modeles"]
    assert json.loads(sortie.read_text()) == fiche
    assert str(tmp_path) not in sortie.read_text()                      # aucun chemin de la machine dans la fiche
    # la fiche écrite, rien n'est refait : des répétitions mesurées ne porteraient plus sur les mêmes fichiers
    with pytest.raises(pixels.Arret, match="déjà exportés"):
        pixels.exporter_les_modeles(protocole, etapes[5], racine)
    assert len(exports) == 4
    # avant chaque répétition, les six fichiers sont ceux de la fiche
    chemins = pixels.verifier_les_modeles(fiche, etapes[5])
    assert pixels.modeles_de_la_chaine(chemins, "320_640") == {
        "etape1": poids / cible / "etape1_int8_320.mlpackage",
        "etape2": poids / rep.DOSSIER_DES_MODELES / "etape2_type_int8.mlpackage"}
    assert pixels.modeles_de_la_chaine(chemins, "640_480")["etape2"].name == "etape2_type_int8_480.mlpackage"
    (poids / cible / "etape1_int8_320.mlpackage").write_text("autre chose")
    with pytest.raises(pixels.Arret, match="etape1_int8_320.mlpackage n'est plus le fichier de la fiche"):
        pixels.verifier_les_modeles(fiche, etapes[5])


def test_l_export_s_arrete_si_un_fichier_ou_une_forme_n_est_pas_celui_du_protocole(protocole, etapes, tmp_path,
                                                                                  monkeypatch):
    poids, exports = faux_dossier_de_poids(protocole, etapes, tmp_path, monkeypatch)
    racine = tmp_path / "resultats"
    # des images d'une autre taille ne mènent pas aux formes que le protocole écrit
    monkeypatch.setattr(pixels, "tailles_des_passages", lambda decoupage: {(1000, 1000)})
    with pytest.raises(pixels.Arret, match="le protocole écrit"):
        pixels.exporter_les_modeles(protocole, etapes[5], racine)
    monkeypatch.setattr(pixels, "tailles_des_passages", lambda decoupage: {(1842, 2456)})
    # un fichier de l'étape 10 qui n'est plus celui qu'elle a publié
    (poids / rep.DOSSIER_DES_MODELES / "etape1_int8.mlpackage").write_text("réexporté")
    with pytest.raises(pixels.Arret, match="n'est plus le fichier que l'étape 10 a publié"):
        pixels.exporter_les_modeles(protocole, etapes[5], racine)
    assert not exports and not pixels.dossier_des_mesures(protocole, etapes[5], racine).exists()
    with pytest.raises(pixels.Arret, match="pas encore exportés"):
        pixels.mesurer(protocole, etapes[5], etapes[11], racine, travail=tmp_path / "travail")


# ------------------------------------------------------------------ une chaîne, une image à la fois

def test_ce_que_fait_l_etape_1_se_lit_sur_sa_detection_la_plus_confiante():
    vue = vue_brute(PASSAGES["test"][0], "camera_0", [0.8] * 8, images=5)
    x0, y0, x1, y1 = vue["images"][1]["objet_reel"]
    # image 1 : la détection la plus confiante est à côté, une autre moins confiante est sur la pièce
    vue["images"][1]["detections"] = [{"boite": [x0 + 60, y0, x1 + 60, y1], "conf": 0.9, "defauts": []},
                                      {"boite": [x0, y0, x1, y1], "conf": 0.5, "defauts": []}]
    vue["images"][2]["detections"] = []                # image 2 : rien n'est détecté
    vue["images"][3]["objet_reel"] = None              # image 3 : aucune pièce annotée, elle ne compte pas
    rapports = pixels.iou_de_l_etape1([vue])
    assert rapports == [1.0, round(10 / 130, 4), None, 1.0]
    assert pixels.localisation(rapports, 0.5) == {"images_avec_piece": 4, "sans_detection": 1, "pieces_trouvees": 2,
                                                  "iou_min": 0.5, "iou_mediane": round((rapports[1] + 1.0) / 2, 4)}
    assert pixels.localisation([], 0.5) is None


def test_une_chaine_passe_avec_la_commande_du_banc_et_ses_deux_tailles(protocole, etapes, tmp_path, monkeypatch):
    from inspection.evaluation import evaluer
    from inspection.quantification import INFERER
    lancees, decoupage = [], etapes[5]["mesure"]["decoupage"]

    def vues(partition):
        toutes = vues_brutes(partition)
        for vue in toutes:
            for image in vue["images"]:
                image["ms"] = {"lecture": 9.0, "etape1": 2.2, "recadrage": 2.9, "etape2": 3.9}
        return toutes

    def faux_processus(arguments, env=None):
        lancees.append((arguments, env))
        suffixe = arguments[arguments.index("--suffixe") + 1]
        for partition in ("val", "test"):
            fichier = Path(env["VIGIELIGNE_RESULTATS"]) / decoupage / "brut" / f"{partition}{suffixe}.json.gz"
            fichier.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(fichier, "wt", encoding="utf-8") as f:
                json.dump({"meta": {}, "vues": vues(partition)}, f)
        return type("Fini", (), {"returncode": 0})()
    monkeypatch.setattr(pixels.subprocess, "run", faux_processus)
    modeles = {"etape1": tmp_path / "etape1_int8_320.mlpackage", "etape2": tmp_path / "etape2_type_int8_480.mlpackage"}
    resultat, detail = pixels.mesurer_une_chaine(protocole, etapes[5], "320_480", modeles, tmp_path / "brut", limite=6)
    arguments, env = lancees[0]
    # la commande d'inférence du banc, avec les deux tailles de la chaîne et rien d'autre de changé
    assert arguments[:2] == [sys.executable, str(INFERER)] and env["VIGIELIGNE_RESULTATS"] == str(tmp_path / "brut")
    assert arguments[2:] == ["--decoupage", decoupage, "--partitions", "val", "test", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--taille-etape1", "320", "--taille-etape2", "480",
                             "--suffixe", "_320_480", "--appareil", "cpu", "--limite", "6"]
    bilan = evaluer(vues("val"), vues("test"))
    assert resultat["tailles"] == {"etape1": 320, "etape2": 480}
    assert resultat["latence"]["chaine_sans_lecture"]["mediane"] == 9.0 and resultat["latence"]["etape1"]["mediane"] == 2.2
    assert resultat["verdicts"]["nok_detectees"] == 1 and resultat["verdicts"]["ok_acceptees"] == 1
    assert resultat["etape1"] == {"images_avec_piece": 48, "sans_detection": 0, "pieces_trouvees": 48, "iou_min": 0.5,
                                  "iou_mediane": 1.0}
    # le détail garde de quoi tout recalculer, et le seuil tel qu'il a été choisi : c'est lui que le flux reçoit
    assert detail["seuil"] == bilan["seuil"]["seuil"] and resultat["verdicts"]["seuil"] == round(detail["seuil"], 4)
    assert rep.latence_des_durees(detail["ms"]).items() <= resultat["latence"].items()
    assert rep.empreinte_des_passages(detail["passages"]) == resultat["passages_sha256"] and len(detail["iou"]) == 48
    monkeypatch.setattr(pixels.subprocess, "run", lambda arguments, env=None: type("Fini", (), {"returncode": 3})())
    with pytest.raises(RuntimeError, match="l'inférence des passages a échoué"):
        pixels.mesurer_une_chaine(protocole, etapes[5], "320_480", modeles, tmp_path / "brut")


# ------------------------------------------------------------------ les répétitions, avec des mesures d'imitation

MS1 = {640: 5.38, 480: 3.58, 320: 2.18}     # ce que l'étape 1 d'imitation prend selon sa taille, en ms
MS2 = {640: 5.9, 480: 3.9, 320: 2.4}        # et l'étape 2
RECADRAGE, BOUCLE, IMAGES, INSTANTS = 2.9, 0.3, 40, 6


def passages_publies(protocole, etapes, publie):
    """Les 25 passages de test, avec le verdict et le score que Core ML « INT8 » leur a donnés à l'étape 10."""
    detail = rep.lire_le_detail(publie / protocole["etape_10"]["dossier"] / "detail_ordinaire.json.gz")
    return detail["repetitions"][0]["variantes"]["coreml_int8"]["passages"]


def numero_de(chemin):
    return int(re.search(r"repetition_(\d+)", str(chemin)).group(1))


class Imitation:
    """À la place des deux mesures d'une répétition. Une image à la fois : l'étape 1 prend MS1[taille] ms (plus
    0,01 ms par répétition), le recadrage 2,9 ms (7,6 ms pour deux images), l'étape 2 MS2[taille] ms; chaque chaîne
    rend les verdicts publiés de l'étape 10. Dans le flux : le calcul d'une image dure ce que la chaîne prend une
    image à la fois, sans autre attente que celle de la file. changes, lenteur, echecs, echecs_du_flux,
    verdicts_du_flux, ecartees : par (chaîne, numéro de la répétition)."""

    def __init__(self, publies, decoupage, ms1=None, ms2=None, changes=None, lenteur=None, echecs=(), echecs_du_flux=(),
                 verdicts_du_flux=None, ecartees=None, panne_apres=None):
        self.publies, self.decoupage = publies, decoupage
        self.ms1, self.ms2 = {**MS1, **(ms1 or {})}, {**MS2, **(ms2 or {})}
        self.changes, self.lenteur, self.echecs, self.echecs_du_flux = changes or {}, lenteur or {}, echecs, echecs_du_flux
        self.verdicts_du_flux, self.ecartees, self.panne_apres = verdicts_du_flux or {}, ecartees or {}, panne_apres
        self.ordre, self.recus, self.rendus = [], [], {}

    def _noter(self, quoi, chaine, numero):
        if self.panne_apres is not None and len(self.ordre) >= self.panne_apres:
            raise KeyboardInterrupt
        self.ordre.append((numero, quoi, chaine))

    def calcul(self, chaine, numero):
        taille1, taille2 = pixels.tailles(chaine)
        return round(self.ms1[taille1] + 0.01 * numero + self.lenteur.get((chaine, numero), 0.0), 2), self.ms2[taille2]

    def mesurer_une_chaine(self, protocole, etape5, chaine, modeles, racine_brut, limite=None):
        numero = numero_de(racine_brut)
        self._noter("chaine", chaine, numero)
        if (chaine, numero) in self.echecs:
            raise RuntimeError("l'inférence des passages a échoué (code 1)")
        (taille1, taille2), (etape1, etape2) = pixels.tailles(chaine), self.calcul(chaine, numero)
        ms = {"etape1": [etape1] * IMAGES, "recadrage": [RECADRAGE] * (IMAGES - 2) + [7.6, 7.6], "etape2": [etape2] * IMAGES}
        change = self.changes.get((chaine, numero), {})
        passages = [{**p, "verdict": change.get(p["cle"], p["verdict"])} for p in self.publies]
        self.rendus[(chaine, numero)] = passages
        iou = [0.95] * IMAGES if taille1 > 320 else [0.88] * (IMAGES - 2) + [0.41, None]
        nok, ok = ([p["verdict"] for p in passages if f"/{etiquette}/" in p["cle"]] for etiquette in ("NOK", "OK"))
        latence = {**rep.latence_des_durees(ms), "budget_ms_par_image": round(BUDGET_MS, 1)}
        latence["tient_le_budget_p95"] = latence["chaine_sans_lecture"]["p95"] <= BUDGET_MS
        for partition in protocole["repetitions"]["partitions"]:
            fichier = Path(racine_brut) / self.decoupage / "brut" / f"{partition}_{chaine}.json.gz"
            fichier.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(fichier, "wt", encoding="utf-8") as f:
                json.dump({"meta": {"partition": partition, "repetition": numero,
                                    "tailles": {"etape1": taille1, "etape2": taille2}}, "vues": []}, f)
        return ({"tailles": {"etape1": taille1, "etape2": taille2}, "latence": latence,
                 "verdicts": {"seuil": 0.4331, "ok_validation_rejetees": 0, "nok": len(nok),
                              "nok_detectees": nok.count("NOK"), "nok_acceptees": nok.count("OK"), "nok_non_concluantes": 0,
                              "ok": len(ok), "ok_acceptees": ok.count("OK"), "ok_rejetees": ok.count("NOK"),
                              "ok_non_concluantes": 0, "auroc": 0.88},
                 "passages_sha256": rep.empreinte_des_passages(passages),
                 "etape1": pixels.localisation(iou, protocole["localisation"]["iou_min"])},
                {"ms": ms, "passages": passages, "seuil": 0.43312345678, "iou": iou})

    def executer(self, protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None, tailles=None):
        chaine, numero = "{}_{}".format(*tailles), numero_de(travail)
        self._noter("flux", chaine, numero)
        self.recus.append({"chaine": chaine, "numero": numero, "traitement": traitement, "arrivee": arrivee,
                           "seuil": seuil, "modeles": dict(modeles), "limite": limite, "protocole": protocole["mesure"]["nom"]})
        if (chaine, numero) in self.echecs_du_flux:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        attendus = {p["cle"]: p["verdict"] for p in self.rendus[(chaine, numero)]}
        cles, ms, par_image, tic = sorted(attendus)[:limite], round(sum(self.calcul(chaine, numero)) + RECADRAGE, 2), [], 0
        for _ in cles:
            for _ in range(INSTANTS):
                tic += 1                # la deuxième image attend la première, la troisième les deux autres
                par_image += [[tic, camera, camera * (ms + BOUCLE), ms, (camera + 1) * (ms + BOUCLE)] for camera in range(3)]
            tic += 15
        change = self.verdicts_du_flux.get((chaine, numero), {})
        pieces = [{"numero": rang, "sources": [cle], "verdict": change.get(cle, attendus[cle]), "score": 0.5, "scores": {},
                   "camera_decisive": None, "alerte_apres_ms": 310.0 if attendus[cle] == "NOK" else None,
                   "delai_verdict_ms": 512.0 + numero} for rang, cle in enumerate(cles, 1)]
        perdues = self.ecartees.get((chaine, numero), 0)
        return {"traitement": traitement, "arrivee": arrivee, "moteur": protocole["traitements"][traitement]["moteur"],
                "materiel": "Imitation (processeur et moteur neuronal)", "seuil": seuil, "debut": "2026-12-16 10:00:00",
                "flux_s": 86.4, "passages": cles,
                "images": {"livrees": len(par_image) + perdues, "ecartees_tampon_plein": perdues, "livrees_en_retard": 0,
                           "recues": len(par_image), "traitees": len(par_image), "immobiles": 0, "hors_ordre": 0,
                           "convoyeur_vide": 9},
                "par_image": par_image, "pieces": pieces}


def releve(fenetre):
    return {"fenetre_s": fenetre, "processeur_occupe_pct": 3.0, "memoire_disponible_pct": 61.0, "charge_1_min": 1.8,
            "processus": 640}


def sans_verifier(fiche, etape5, dossier_poids=None):
    return {taille: {etape: f"{etape}_{taille}" for etape in pixels.ETAPES} for taille in fiche["modeles"]}


def preparer(protocole, etapes, racine):
    """La fiche des modèles, d'imitation, dans `racine` : rend le dossier où la mesure s'écrira."""
    dossier = pixels.dossier_des_mesures(protocole, etapes[5], racine)
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / protocole["mesure"]["modeles"]).write_text(json.dumps({"modeles": {
        str(taille): {etape: {"fichier": f"{etape}_{taille}.mlpackage", "dossier": "poids/imitation/modeles",
                              "sha256": f"empreinte de {etape} à {taille}"} for etape in pixels.ETAPES}
        for taille in protocole["pixels"]["tailles"]}}))
    return dossier


def imiter(protocole, etapes, publie, **options):
    return Imitation(passages_publies(protocole, etapes, publie), etapes[5]["mesure"]["decoupage"], **options)


def mesurer(protocole, etapes, racine, imitation, **options):
    return pixels.mesurer(protocole, etapes[5], etapes[11], racine, travail=racine / "travail",
                          mesurer_chaine=imitation.mesurer_une_chaine, executer=imitation.executer, relever=releve,
                          verifier=sans_verifier, **options)


@pytest.fixture()
def mesure_faite(protocole, etapes, publie, tmp_path):
    """Les 5 répétitions d'imitation, et leur synthèse."""
    dossier, imitation = preparer(protocole, etapes, tmp_path), imiter(protocole, etapes, publie)
    mesurer(protocole, etapes, tmp_path, imitation)
    synthese, verifies = pixels.relire(protocole, etapes[5], etapes[11], tmp_path)
    return tmp_path, dossier, synthese, verifies, imitation


def test_les_repetitions_suivent_l_ordre_tire_au_sort_et_une_repetition_complete_n_est_jamais_refaite(
        protocole, etapes, publie, tmp_path, capsys):
    dossier, imitation = preparer(protocole, etapes, tmp_path), imiter(protocole, etapes, publie)
    faits = mesurer(protocole, etapes, tmp_path, imitation)
    assert [r["numero"] for r in faits] == [1, 2, 3, 4, 5] and all(r["complete"] for r in faits)
    # dans chaque répétition : les 9 chaînes une image à la fois, puis les 3 rejeux du flux, dans l'ordre du protocole
    attendu = [(numero, quoi, chaine) for numero in range(1, 6)
               for quoi, cle in (("chaine", "chaines"), ("flux", "flux")) for chaine in protocole["ordre"][cle][numero - 1]]
    assert imitation.ordre == attendu and len(attendu) == 5 * (9 + 3)
    for rapport in faits:
        assert list(rapport["chaines"]) == rapport["ordre"]["chaines"] == protocole["ordre"]["chaines"][rapport["numero"] - 1]
        assert [e["chaine"] for e in rapport["flux"]] == rapport["ordre"]["flux"]
        assert [c["rang"] for c in rapport["chaines"].values()] == list(range(1, 10))
        assert rapport["etat_de_la_machine"]["processeur_occupe_pct"] == 3.0 and rapport["variante"] == "coreml_int8"
        assert set(rapport["modeles"]) == {"640", "480", "320"} and rapport["meta"]["protocole"] == PROTOCOLE.name
        # chaque chaîne est comparée à la référence de la même répétition, où que le tirage ait mis la référence
        assert all(c["accord_avec_la_reference"]["verdicts_identiques"] == 25 for c in rapport["chaines"].values())
    # dans le flux : le rejeu de l'étape 11, son traitement et son arrivée; chaque chaîne y garde le seuil qu'elle a
    # choisi une image à la fois, sans arrondi, et les deux fichiers de ses deux tailles
    assert {(r["traitement"], r["arrivee"], r["seuil"], r["protocole"]) for r in imitation.recus} == {
        ("coreml_int8", "simultanee", 0.43312345678, etapes[11]["mesure"]["nom"])}
    assert all(r["modeles"] == {"etape1": "etape1_{}".format(*pixels.tailles(r["chaine"])),
                                "etape2": "etape2_{}".format(*pixels.tailles(r["chaine"])[::-1])} for r in imitation.recus)
    rejeu = faits[0]["flux"][0]
    assert rejeu["chaine"] == "320_640" and rejeu["tailles"] == {"etape1": 320, "etape2": 640} and rejeu["rang"] == 1
    assert rejeu["pieces"]["memes_verdicts"] == 25 and rejeu["conditions"]["avant_l_image_suivante"]
    # ce qui est publié : un rapport et un détail par répétition, et les détections brutes de la première seulement
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        ["modeles.json", "brut", *(f"repetition_{n}.json" for n in range(1, 6)), *(f"detail_{n}.json.gz" for n in range(1, 6))])
    bruts = sorted(f.name for f in (dossier / "brut").iterdir())
    assert bruts == sorted(f"{partition}_{chaine}.json.gz" for partition in ("val", "test")
                           for chaine in protocole["chaines"]["noms"])
    assert all(rep.lire_le_detail(dossier / "brut" / nom)["meta"]["repetition"] == 1 for nom in bruts)
    # une répétition complète n'est jamais refaite
    capsys.readouterr()
    assert mesurer(protocole, etapes, tmp_path, imitation) == [] and len(imitation.ordre) == len(attendu)
    assert capsys.readouterr().out.count("elle n'est pas refaite") == 5


def test_une_repetition_interrompue_est_mise_de_cote_et_refaite_en_entier(protocole, etapes, publie, tmp_path):
    dossier = preparer(protocole, etapes, tmp_path)
    # la machine est reprise pendant la troisième répétition, au deuxième rejeu du flux
    with pytest.raises(KeyboardInterrupt):
        mesurer(protocole, etapes, tmp_path, imiter(protocole, etapes, publie, panne_apres=2 * 12 + 9 + 1))
    interrompue = json.loads((dossier / "repetition_3.json").read_text())
    assert not interrompue["complete"] and len(interrompue["chaines"]) == 9 and len(interrompue["flux"]) == 1
    assert not (dossier / "repetition_4.json").exists()
    # la synthèse ne compte que les répétitions complètes : la lecture est incomplète
    synthese, _ = pixels.relire(protocole, etapes[5], etapes[11], tmp_path)
    assert synthese["repetitions_mesurees"] == 2 and synthese["lecture"]["etape"] == pixels.INCOMPLETE
    faits = mesurer(protocole, etapes, tmp_path, imiter(protocole, etapes, publie))
    assert [r["numero"] for r in faits] == [3, 4, 5]                     # les deux premières ne sont pas refaites
    assert len(json.loads((dossier / "repetition_3.json").read_text())["flux"]) == 3
    # rien n'est effacé : le rapport, le détail et les détections brutes de la répétition abandonnée restent à côté
    assert json.loads((dossier / "repetition_3_abandonnee_1.json").read_text()) == interrompue
    assert len(rep.lire_le_detail(dossier / "detail_3_abandonnee_1.json.gz")["chaines"]) == 9
    assert (tmp_path / "travail" / "repetition_3_abandonnee_1").is_dir() and (tmp_path / "travail" / "repetition_3").is_dir()
    synthese, _ = pixels.relire(protocole, etapes[5], etapes[11], tmp_path)
    assert synthese["repetitions_mesurees"] == 5 and synthese["lecture"]["etape"] == pixels.PLUS_RAPIDE_BUDGET_DEPASSE


def test_une_execution_qui_echoue_est_publiee_avec_son_echec(protocole, etapes, publie, tmp_path):
    preparer(protocole, etapes, tmp_path)
    imitation = imiter(protocole, etapes, publie, echecs={("480_480", 2), ("320_320", 4)}, echecs_du_flux={("640_640", 5)})
    faits = mesurer(protocole, etapes, tmp_path, imitation)
    assert faits[1]["complete"] and faits[1]["chaines"]["480_480"] == {
        "rang": faits[1]["chaines"]["480_480"]["rang"], "tailles": {"etape1": 480, "etape2": 480},
        "echec": "RuntimeError: l'inférence des passages a échoué (code 1)"}
    assert sum("latence" in c for c in faits[1]["chaines"].values()) == 8            # les autres sont mesurées
    # une chaîne qui n'a pas passé une image à la fois n'a ni seuil ni verdicts : son rejeu est noté en échec, sans tourner
    rejeu = next(e for e in faits[3]["flux"] if e["chaine"] == "320_320")
    assert "ni seuil ni verdicts" in rejeu["echec"] and (4, "flux", "320_320") not in imitation.ordre
    assert next(e for e in faits[4]["flux"] if e["chaine"] == "640_640")["echec"].endswith("le rejeu du flux a échoué (code 1)")
    synthese, _ = pixels.relire(protocole, etapes[5], etapes[11], tmp_path)
    c = synthese["chaines"]
    assert (c["480_480"]["mesurees"], c["480_480"]["echecs"], c["480_480"]["lecture"]) == (4, 1, pixels.INCOMPLETE)
    assert c["320_320"]["lecture"] == pixels.INCOMPLETE and synthese["flux"]["320_320"]["echecs"] == 1
    assert synthese["flux"]["640_640"]["lecture"] == flux.INCOMPLETE == synthese["lecture"]["flux_de_la_reference"]
    # la chaîne lue et sa référence ont passé cinq fois, et son rejeu aussi : la lecture de l'étape se donne
    assert c["480_640"]["lecture"] == pixels.PLUS_RAPIDE
    assert synthese["lecture"]["etape"] == pixels.PLUS_RAPIDE_BUDGET_DEPASSE
    # sans le rejeu de la chaîne lue à une répétition, ou sans la référence, aucune lecture n'est donnée
    for options in ({"echecs_du_flux": {("320_640", 1)}}, {"echecs": {("640_640", 3)}}, {"echecs": {("320_640", 5)}}):
        racine = tmp_path / "-".join(sorted(options))
        racine = racine.with_name(racine.name + str(sorted(next(iter(options.values())))[0][1]))
        preparer(protocole, etapes, racine)
        mesurer(protocole, etapes, racine, imiter(protocole, etapes, publie, **options))
        assert pixels.relire(protocole, etapes[5], etapes[11], racine)[0]["lecture"]["etape"] == pixels.INCOMPLETE


def test_un_essai_s_ecrit_hors_des_mesures_publiees(protocole, etapes, publie, tmp_path):
    dossier, imitation = preparer(protocole, etapes, tmp_path), imiter(protocole, etapes, publie)
    faits = mesurer(protocole, etapes, tmp_path, imitation, limite=6)
    assert len(faits) == 1 and faits[0]["limite_vues"] == 6 and len(faits[0]["chaines"]) == 9 and len(faits[0]["flux"]) == 3
    assert {r["limite"] for r in imitation.recus} == {2}                  # 6 vues : 2 passages dans le flux
    assert [f.name for f in dossier.iterdir()] == ["modeles.json"]
    assert (tmp_path / "travail" / "essai" / "repetition_1.json").exists()
    # un essai ne compte pas comme une répétition : la mesure part ensuite de la première
    assert [r["numero"] for r in mesurer(protocole, etapes, tmp_path, imiter(protocole, etapes, publie))] == [1, 2, 3, 4, 5]


# ------------------------------------------------------------------ la lecture, fixée avant la mesure

def test_la_grille_donne_une_seule_lecture_dans_l_ordre_du_protocole():
    lire = pixels.lecture_d_une_chaine
    assert lire(False, True, True, flux.TENU) == pixels.INCOMPLETE
    assert lire(True, True, True, flux.INCOMPLETE) == pixels.INCOMPLETE
    # quel que soit le temps gagné, des verdicts changés ne sont plus la même chaîne
    assert lire(True, False, True, flux.TENU) == pixels.VERDICTS_CHANGES
    assert lire(True, True, False, flux.TENU) == pixels.PAS_PLUS_RAPIDE
    assert lire(True, True, True, flux.TENU) == pixels.PLUS_RAPIDE_BUDGET_TENU
    assert lire(True, True, True, flux.SUIVI) == lire(True, True, True, flux.NON_SUIVI) == pixels.PLUS_RAPIDE_BUDGET_DEPASSE
    assert lire(True, True, True) == pixels.PLUS_RAPIDE                # une chaîne qui ne passe pas dans le flux
    assert set(commande.LECTURES) == {pixels.INCOMPLETE, pixels.VERDICTS_CHANGES, pixels.PAS_PLUS_RAPIDE, pixels.PLUS_RAPIDE,
                                      pixels.PLUS_RAPIDE_BUDGET_TENU, pixels.PLUS_RAPIDE_BUDGET_DEPASSE}


def test_la_synthese_met_les_repetitions_cote_a_cote_et_lit_la_grille(protocole, etapes, mesure_faite):
    racine, dossier, synthese, _, _ = mesure_faite
    assert json.loads((dossier / "synthese.json").read_text()) == synthese
    assert synthese["repetitions_mesurees"] == synthese["repetitions_prevues"] == 5 and synthese["memes_modeles"]
    assert (synthese["budget_ms_par_image"], synthese["periode_ms"], synthese["passages_de_test"]) == (22.2, 66.7, 25)
    assert list(synthese["chaines"]) == protocole["chaines"]["noms"] and list(synthese["flux"]) == protocole["chaines"]["flux"]
    reference, lue = synthese["chaines"]["640_640"], synthese["chaines"]["320_640"]
    # une valeur par répétition, à la précision de la grille; la référence n'a ni séparation ni lecture
    assert reference["mediane"] == [14.2] * 5 and reference["p95"] == [18.9] * 5 and "lecture" not in reference
    assert lue["mediane"] == [11.0] * 5 and lue["p95"] == [15.7] * 5
    assert lue["parties"]["etape1"]["mediane"] == [2.19, 2.2, 2.21, 2.22, 2.23] and lue["parties"]["etape2"]["mediane"] == [5.9] * 5
    assert lue["verdicts_identiques"] == [25] * 5 and lue["memes_verdicts"] and lue["plus_rapide"]
    assert lue["separation"] == {"mediane": rep.PLUS_BAS, "p95": rep.PLUS_BAS}
    assert (lue["nok_detectees"], lue["ok_acceptees"]) == ([14] * 5, [4] * 5)
    assert lue["etape1"]["pieces_trouvees"] == [38] * 5 and lue["etape1"]["sans_detection"] == [1] * 5
    assert reference["etape1"]["pieces_trouvees"] == [40] * 5 and reference["etape1"]["iou_mediane"] == [0.95] * 5
    # dans le flux, la grille de l'étape 11 telle quelle : la troisième image servie attend les deux autres
    f = synthese["flux"]
    assert f["640_640"]["total"]["p95"] == [43.47, 43.5, 43.53, 43.56, 43.59] and f["640_640"]["lecture"] == flux.SUIVI
    assert f["320_640"]["total"]["p95"] == [33.87, 33.9, 33.93, 33.96, 33.99] and f["320_640"]["lecture"] == flux.SUIVI
    assert f["320_320"]["total"]["p95"][0] == 23.37 and f["320_320"]["conditions"]["budget_par_image"] == 0
    assert f["320_640"]["memes_verdicts"] == [25] * 5 and f["320_640"]["calcul"]["mediane"][0] == 10.99
    assert synthese["lecture"] == {"chaine": "320_640", "reference": "640_640", "precision_ms": 0.1, "memes_verdicts": True,
                                   "mediane": rep.PLUS_BAS, "p95": rep.PLUS_BAS, "flux": flux.SUIVI,
                                   "flux_de_la_reference": flux.SUIVI, "etape": pixels.PLUS_RAPIDE_BUDGET_DEPASSE}
    # les huit autres chaînes sont jugées avec les mêmes conditions, sans changer la lecture de l'étape
    assert synthese["chaines"]["480_640"]["lecture"] == pixels.PLUS_RAPIDE
    assert synthese["chaines"]["320_320"]["lecture"] == pixels.PLUS_RAPIDE_BUDGET_DEPASSE
    # relue, la synthèse redonne le même fichier
    assert pixels.relire(protocole, etapes[5], etapes[11], racine)[0] == synthese


CONFORME = "connector/OK/with_background_objects/-/exp_20250812_152527"     # la pièce conforme que la chaîne rejette


@pytest.mark.parametrize("options, lecture, des_autres", [
    # l'étape 1 à 320 px et le reste assez courts pour que trois calculs tiennent dans le budget
    ({"ms1": {320: 0.18}, "ms2": {640: 3.0}}, pixels.PLUS_RAPIDE_BUDGET_TENU, {}),
    # un seul verdict de la référence manque, à une seule répétition
    ({"changes": {("320_640", 3): {CONFORME: "OK"}}}, pixels.VERDICTS_CHANGES, {}),
    # une médiane de la chaîne retombe dans celles de la référence : les deux blocs se chevauchent
    ({"lenteur": {("320_640", 2): 3.3}}, pixels.PAS_PLUS_RAPIDE, {}),
    # deux valeurs égales à 0,1 ms se chevauchent
    ({"lenteur": {("320_640", 4): 3.16}}, pixels.PAS_PLUS_RAPIDE, {}),
    # une autre chaîne qui change un verdict ne change pas la lecture de l'étape
    ({"changes": {("320_320", 1): {CONFORME: "OK"}}}, pixels.PLUS_RAPIDE_BUDGET_DEPASSE, {"320_320": pixels.VERDICTS_CHANGES}),
])
def test_chaque_lecture_de_la_grille(protocole, etapes, publie, tmp_path, options, lecture, des_autres):
    assert CONFORME in {p["cle"] for p in passages_publies(protocole, etapes, publie)}
    preparer(protocole, etapes, tmp_path)
    mesurer(protocole, etapes, tmp_path, imiter(protocole, etapes, publie, **options))
    synthese, _ = pixels.relire(protocole, etapes[5], etapes[11], tmp_path)
    assert synthese["lecture"]["etape"] == synthese["chaines"]["320_640"]["lecture"] == lecture
    assert {chaine: synthese["chaines"][chaine]["lecture"] for chaine in des_autres} == des_autres
    if lecture == pixels.PLUS_RAPIDE_BUDGET_TENU:
        assert synthese["flux"]["320_640"]["lecture"] == flux.TENU and synthese["flux"]["640_640"]["lecture"] == flux.SUIVI
    if lecture == pixels.VERDICTS_CHANGES:
        assert synthese["chaines"]["320_640"]["verdicts_identiques"] == [25, 25, 24, 25, 25]
        assert synthese["chaines"]["320_640"]["ok_acceptees"] == [4, 4, 5, 4, 4]      # même un verdict « meilleur » compte
    if lecture == pixels.PAS_PLUS_RAPIDE:
        assert synthese["chaines"]["320_640"]["separation"]["mediane"] == rep.PAS_DE_DIFFERENCE


def test_dans_le_flux_les_verdicts_se_comparent_a_ceux_de_la_chaine_elle_meme(protocole, etapes, publie, tmp_path):
    preparer(protocole, etapes, tmp_path)
    # « 320_320 » change un verdict une image à la fois, et rend le même dans le flux : son rejeu garde ses verdicts;
    # « 320_640 » rend dans le flux un verdict qu'elle ne rend pas une image à la fois
    imitation = imiter(protocole, etapes, publie, changes={("320_320", n): {CONFORME: "OK"} for n in range(1, 6)},
                       verdicts_du_flux={("320_640", 2): {CONFORME: "OK"}}, ecartees={("320_320", 5): 4})
    mesurer(protocole, etapes, tmp_path, imitation)
    synthese, _ = pixels.relire(protocole, etapes[5], etapes[11], tmp_path)
    assert synthese["flux"]["320_320"]["memes_verdicts"] == [25] * 5
    assert synthese["flux"]["320_320"]["conditions"]["aucune_image_perdue"] == 4
    assert synthese["flux"]["320_320"]["lecture"] == flux.NON_SUIVI
    assert synthese["flux"]["320_640"]["memes_verdicts"] == [25, 24, 25, 25, 25]
    assert synthese["flux"]["320_640"]["lecture"] == flux.NON_SUIVI
    # une image à la fois, « 320_640 » garde ses verdicts et son avance : le flux ne se lit pas « tenu »
    assert synthese["lecture"]["etape"] == pixels.PLUS_RAPIDE_BUDGET_DEPASSE and synthese["lecture"]["flux"] == flux.NON_SUIVI


def test_chaque_chiffre_du_rapport_se_recalcule_a_partir_du_detail_publie(protocole, etapes, mesure_faite):
    racine, dossier, _, verifies, _ = mesure_faite
    assert verifies > 5 * (9 * 20 + 3 * 30)
    rapport, fichier = json.loads((dossier / "repetition_2.json").read_text()), dossier / "detail_2.json.gz"
    detail = rep.lire_le_detail(fichier)
    assert pixels.ecarts_avec_le_detail(protocole, etapes[5], etapes[11], rapport, detail)[0] == []
    assert set(detail["chaines"]["320_640"]) == {"ms", "passages", "seuil", "iou"} and "chemin" not in fichier.read_text("latin-1")

    def ecarts(changer_le_detail=None, changer_le_rapport=None):
        d, r = json.loads(json.dumps(detail)), json.loads(json.dumps(rapport))
        (changer_le_detail or (lambda d: None))(d)
        (changer_le_rapport or (lambda r: None))(r)
        return pixels.ecarts_avec_le_detail(protocole, etapes[5], etapes[11], r, d)[0]
    # une durée, un verdict, un rapport de l'étape 1, une image du flux : chaque retouche du détail se voit
    def une_duree(d):
        d["chaines"]["480_320"]["ms"]["etape2"] = [9.9] * IMAGES
    assert any("480_320, latence" in e for e in ecarts(une_duree))

    def un_verdict(d):
        d["chaines"]["320_640"]["passages"][0]["verdict"] = "OK"
    assert {e.split(" : ")[0] for e in ecarts(un_verdict)} >= {"répétition 2, 320_640, passages_sha256",
                                                              "répétition 2, 320_640, accord_avec_la_reference"}

    def un_rapport_de_l_etape1(d):
        d["chaines"]["320_480"]["iou"][0] = 0.2
    assert any("320_480, etape1" in e for e in ecarts(un_rapport_de_l_etape1))

    def une_image_du_flux(d):
        d["flux"][0]["images"][-1][4] = 99.0
    assert any(e.startswith(f"flux de la chaîne {detail['flux'][0]['chaine']}, répétition 2") for e in ecarts(une_image_du_flux))
    # la référence changée, l'accord de chaque chaîne avec elle ne se retrouve plus

    def la_reference(d):
        d["chaines"]["640_640"]["passages"][3]["verdict"] = "OK" if d["chaines"]["640_640"]["passages"][3]["verdict"] == "NOK" else "NOK"
    assert sum("accord_avec_la_reference" in e for e in ecarts(la_reference)) == 8

    def un_chiffre_du_rapport(r):
        r["chaines"]["640_480"]["latence"]["chaine_sans_lecture"]["p95"] = 1.0
    assert any("640_480, latence" in e for e in ecarts(None, un_chiffre_du_rapport))

    def le_detail_d_une_chaine(d):
        del d["chaines"]["480_640"]
    assert "répétition 2, 480_640 : détail absent" in ecarts(le_detail_d_une_chaine)
    # relire s'arrête sur un détail qui ne redonne pas le rapport, ou qui manque
    une_duree(detail)
    pixels.ecrire_le_detail(fichier, 2, detail["chaines"], detail["flux"])
    with pytest.raises(pixels.Arret, match="le détail publié ne redonne pas le rapport"):
        pixels.relire(protocole, etapes[5], etapes[11], racine)
    fichier.unlink()
    with pytest.raises(pixels.Arret, match="detail_2.json.gz manque"):
        pixels.relire(protocole, etapes[5], etapes[11], racine)


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, etapes, monkeypatch):
    assert commande.SOUS_COMMANDES == ("exporter", "mesurer", "relire")
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court
    assert source.count("ap.add_argument(\"--") == 1 and "\"--limite\"" in source and "YOLO_AUTOINSTALL" in source
    assert "temps réel" in commande.__doc__ and protocole["mesure"]["commande"] == "python scripts/banc_pixels.py"
    assert pixels.PROTOCOLE == PROTOCOLE and pixels.dossier_de_travail().name == protocole["mesure"]["dossier"]
    # hors de l'environnement du protocole, elle le dit au lieu de mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("exporter", "mesurer"):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    with pytest.raises(SystemExit, match="l'export se fait une fois"):
        commande.main(["exporter", "--limite", "6"])
    with pytest.raises(SystemExit):
        commande.main(["mesurer_bis"])


def test_relire_se_lance_partout_et_dit_la_lecture(protocole, etapes, mesure_faite, monkeypatch, capsys):
    racine, dossier, _, verifies, _ = mesure_faite
    relire = pixels.relire
    monkeypatch.setattr(pixels, "relire", lambda p, e5, e11: relire(p, e5, e11, racine))
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert f"{verifies} chiffres des rapports se recalculent à partir du détail publié" in sortie
    assert "  640_640  médiane 14.2, 95e centile 18.9 (la référence)" in sortie
    assert ("  320_640  médiane 11.0, 95e centile 15.7, verdicts de la référence 25 sur 25 -> plus rapide, mêmes "
            "verdicts, budget dépassé de la livraison au résultat") in sortie
    assert "  480_640  médiane 12.4, 95e centile 17.1, verdicts de la référence 25 sur 25 -> plus rapide, mêmes verdicts\n" in sortie
    assert ("  320_640  médiane 22.6 à 22.7, 95e centile 33.9 à 34.0, calcul 11.0 à la médiane, images écartées 0 "
            "-> suivi") in sortie
    assert sortie.strip().endswith("Lecture de l'étape, selon la grille fixée avant la mesure (chaîne 320_640, face à "
                                   "640_640) : plus rapide, mêmes verdicts, budget dépassé de la livraison au résultat")
    for fichier in dossier.glob("repetition_*.json"):
        fichier.rename(fichier.with_suffix(".ailleurs"))
    with pytest.raises(SystemExit, match="Arrêt : aucune répétition complète n'est mesurée"):
        commande.main(["relire"])


def test_le_rejeu_du_flux_recoit_les_deux_tailles_de_la_chaine(protocole, etapes, tmp_path, monkeypatch):
    from inspection import chaine, chemins
    from tests.test_latence_flux import ChaineDImitation
    lancees = []

    def faux_processus(arguments, timeout=None):
        lancees.append(arguments)
        Path(arguments[arguments.index("--sortie") + 1]).write_text("{}")
        return type("Fini", (), {"returncode": 0})()
    monkeypatch.setattr(flux.subprocess, "run", faux_processus)
    modeles = {"etape1": tmp_path / "etape1_int8_320.mlpackage", "etape2": tmp_path / "etape2_type_int8.mlpackage"}
    flux.executer_dans_un_processus(etapes[11], etapes[5], "coreml_int8", "simultanee", modeles, 0.43312345678,
                                    tmp_path / "t", tailles=(320, 640))
    flux.executer_dans_un_processus(etapes[11], etapes[5], "coreml_int8", "simultanee", modeles, 0.4331, tmp_path / "t")
    # le seuil passe sans arrondi; sans tailles, la commande est celle de l'étape 11, inchangée
    assert lancees[0][lancees[0].index("--seuil") + 1] == "0.43312345678"
    assert lancees[0][-4:] == ["--taille-etape1", "320", "--taille-etape2", "640"] and "--taille-etape1" not in lancees[1]
    # dans le processus du rejeu, la chaîne est construite avec ces deux tailles; sans elles, avec celles de l'étape 5
    decoupage = fabriquer(tmp_path / "jeu")
    monkeypatch.setattr(chemins, "DONNEES_BRUTES", tmp_path / "jeu")
    monkeypatch.setattr(chemins, "fichier_decoupage", lambda nom: decoupage)
    monkeypatch.setattr(chemins, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    construites = []
    monkeypatch.setattr(chaine, "ChaineInspection", lambda *a: construites.append(ChaineDImitation(*a)) or construites[-1])
    brut = banc_flux.rejouer_le_flux(etapes[11], etapes[5], "coreml_int8", "simultanee", "etape1", "etape2", 0.5,
                                     tmp_path / "travail", limite=1, tailles=(320, 480))
    assert construites[0].construite_avec == ("etape1", "etape2", "cpu", 320, 480) and len(brut["pieces"]) == 1
    banc_flux.rejouer_le_flux(etapes[11], etapes[5], "coreml_int8", "simultanee", "etape1", "etape2", 0.5,
                              tmp_path / "travail", limite=1)
    assert construites[1].construite_avec[3:] == (etapes[5]["moteur"]["taille_etape1"], etapes[5]["moteur"]["taille_etape2"])
    import torch
    monkeypatch.setattr(banc_flux, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(SystemExit, match="Les deux tailles se donnent ensemble"):
        banc_flux.main(["executer", "--traitement", "coreml_int8", "--arrivee", "simultanee", "--etape1", "a", "--etape2", "b",
                        "--seuil", "0.5", "--sortie", str(tmp_path / "s.json"), "--taille-etape1", "320"])


# ------------------------------------------------------------------ ce que les pages en écriront

LIGNE_DU_FLUX = "| De la livraison de l'image au résultat, les trois caméras ensemble : budget de 22,2 ms par image | "
QUOI = "Avec l'étape 1 à 320 px et l'étape 2 inchangée"


def mesures_des_pages(racine):
    """Les mesures publiées (sans les détections brutes, ni celles de cette étape, ni celles de l'étape 22, dont
    l'adoption réécrit la ligne des trois caméras du tableau), copiées dans `racine` : les pages s'y remplissent
    comme dans le dépôt avant cette adoption, avec en plus ce que le test y dépose."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "moins_de_pixels",
                                                                        "traitement_adopte"))
    return Mesures(resultats=cible)


def deposer(protocole, etapes, publie, racine, **options):
    mesures = mesures_des_pages(racine)
    preparer(protocole, etapes, racine / "resultats")
    mesurer(protocole, etapes, racine / "resultats", imiter(protocole, etapes, publie, **options))
    return pixels.relire(protocole, etapes[5], etapes[11], racine / "resultats")[0], mesures


def lignes_du_tableau(mesures):
    lignes = pages.bloc_journal(mesures).split("\n")
    return (next(ligne for ligne in lignes if ligne.startswith("| Cadence")),
            next(ligne for ligne in lignes if ligne.startswith(LIGNE_DU_FLUX)))


def test_avant_la_mesure_les_pages_ne_disent_rien_des_pixels(protocole, etapes, publie, tmp_path):
    mesures = mesures_des_pages(tmp_path)
    texte, tableau = pages.bloc_journal(mesures, "pixels"), lignes_du_tableau(mesures)
    assert texte.startswith("*À mesurer : les verdicts et la latence de la chaîne quand ses deux étapes reçoivent moins "
                            "de pixels")
    assert texte.endswith(f"`{protocole['mesure']['commande']} mesurer`") and "pixels" in SECTIONS_JOURNAL
    assert all("320 px" not in ligne and "étape 12" not in ligne for ligne in tableau)
    # des répétitions sans leur synthèse ne suffisent pas : la page ne change pas
    preparer(protocole, etapes, tmp_path / "resultats")
    mesurer(protocole, etapes, tmp_path / "resultats", imiter(protocole, etapes, publie))
    assert pages.bloc_journal(mesures, "pixels") == texte and lignes_du_tableau(mesures) == tableau
    provenance = pages.bloc_provenance(mesures_des_pages(tmp_path / "ailleurs"))
    dossier = "resultats/supervised_all/moins_de_pixels"
    assert f"| `{dossier}/modeles.json` | `python scripts/banc_pixels.py exporter` | à mesurer |" in provenance
    assert f"| `{dossier}/brut/` | `python scripts/banc_pixels.py mesurer` | à mesurer |" in provenance
    for numero in range(1, 6):
        fichiers = (f"`{dossier}/repetition_{numero}.json, {dossier}/detail_{numero}.json.gz"
                    + (f", {dossier}/synthese.json`" if numero == 5 else "`"))
        assert f"| {fichiers} | `python scripts/banc_pixels.py mesurer` | à mesurer |" in provenance
    # la mesure faite, chaque ligne de provenance trouve son fichier
    faite = pages.bloc_provenance(mesures)
    assert f"| `{dossier}/brut/` | `python scripts/banc_pixels.py mesurer` | présent |" in faite
    assert f"{dossier}/detail_1.json.gz` | `python scripts/banc_pixels.py mesurer` | 20" in faite


def test_une_chaine_plus_rapide_aux_memes_verdicts_est_ecrite_avec_ce_qui_depasse_encore_le_budget(protocole, etapes, publie,
                                                                                                   tmp_path):
    synthese, mesures = deposer(protocole, etapes, publie, tmp_path)
    assert synthese["lecture"]["etape"] == pixels.PLUS_RAPIDE_BUDGET_DEPASSE
    texte = pages.bloc_journal(mesures, "pixels")
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']}, avec Core ML INT8, 5 répétitions, toutes avec "
                            "les mêmes fichiers de modèles. Aucun modèle n'est réentraîné")
    lignes = texte.split("\n")
    # la chaîne que la grille lit est en gras, la référence est dite, les autres sont jugées avec les mêmes conditions
    assert ("| **320 px, 640 px** | 2,19 à 2,23 ms | 2,90 ms | 5,90 ms | 11,0 ms | 15,7 ms | 25 sur 25 | 14 sur 20; 4 sur 5 "
            "| 38 sur 40 | **plus rapide, mêmes verdicts** |") in lignes
    assert ("| 640 px, 640 px | 5,39 à 5,43 ms | 2,90 ms | 5,90 ms | 14,2 ms | 18,9 ms | la référence | 14 sur 20; 4 sur 5 "
            "| 40 sur 40 | — |") in lignes
    assert sum(ligne.startswith(("| 640 px, ", "| 480 px, ", "| 320 px, ", "| **320 px, ")) for ligne in lignes) == 9 + 3
    # dans le flux : les trois chaînes rejouées, avec les lectures de la grille de l'étape 11
    assert ("| **320 px, 640 px** | 11,3 ms | 11,0 ms | 22,6 à 22,7 ms | 33,9 à 34,0 ms | 33,9 à 34,0 ms | aucune | 5 sur 5 "
            "| **suivi** |") in lignes
    assert "| 640 px, 640 px | 14,5 ms | 14,2 ms | 29,0 à 29,1 ms | 43,5 à 43,6 ms | 43,5 à 43,6 ms | aucune | 5 sur 5 | suivi |" in lignes
    assert ("d'au moins 0,5 (médiane de ce rapport : 0,95 avec l'étape 1 à 640 px; 0,88 avec l'étape 1 à 320 px). "
            "« Plus rapide »") in texte
    assert "Répétitions mesurées du 20" in texte and "aucune n'est adoptée ici" in texte
    assert texte.endswith(
        "Lecture, selon la grille fixée avant la mesure : **plus rapide, mêmes verdicts, budget dépassé de la livraison au "
        f"résultat**. {QUOI}, la chaîne rend les 25 verdicts de la référence à chacune des 5 répétitions, et sa médiane "
        "comme son 95e centile sont sous ceux de la référence à chaque répétition : médiane 11,0 ms contre 14,2 ms pour la "
        "référence, 95e centile 15,7 ms contre 18,9 ms. Les trois caméras ensemble, le budget de 22,2 ms par image ne "
        "tient pas à chacune des 5 répétitions : le 95e centile du total va de 33,9 à 34,0 ms, contre 43,5 à 43,6 ms pour "
        "la référence rejouée dans les mêmes répétitions. Le flux est suivi : aucune image perdue, les verdicts que la "
        "chaîne rend une image à la fois, et un 95e centile sous la période d'une caméra (66,7 ms) à chaque répétition.")
    assert "temps réel" not in texte
    # le tableau du journal : la chaîne lue à côté des mesures des étapes 5, 10 et 11, qui ne sont pas réécrites
    avant = lignes_du_tableau(mesures_des_pages(tmp_path / "sans"))
    cadence, flux_ = lignes_du_tableau(mesures)
    # une fois l'étape écrite dans le journal, la dernière colonne des deux lignes y mène aussi
    lien = f", {pages._jo_etape(12)}" if 12 in ETAPES_JOURNAL else ""
    ajout = ("Avec l'étape 1 de la chaîne à 320 px à l'étape 12, 5 répétitions et les verdicts de la chaîne à 640 px à "
             "chacune, la médiane de Core ML INT8 reste à 11,0 ms et son 95e centile reste à 15,7 ms; la chaîne publiée "
             "garde 640 px")
    assert ajout in cadence and cadence.replace(f". {ajout}", "").replace(lien, "") == avant[0]
    ajout = ("Avec l'étape 1 de la chaîne à 320 px à l'étape 12, 22,6 à 22,7 ms à la médiane et 33,9 à 34,0 ms au 95e "
             "centile : budget par image encore dépassé")
    assert ajout in flux_ and flux_.replace(f". {ajout}", "").replace(lien, "") == avant[1]
    assert ("[étape 12]" in cadence) == ("[étape 12]" in flux_) == (12 in ETAPES_JOURNAL)


@pytest.mark.parametrize("options, phrase, dans_le_tableau", [
    ({"ms1": {320: 0.18}, "ms2": {640: 3.0}},
     "**plus rapide, mêmes verdicts, budget tenu de la livraison au résultat**. " + QUOI + ", la chaîne rend les 25 verdicts "
     "de la référence à chacune des 5 répétitions, et sa médiane comme son 95e centile sont sous ceux de la référence à "
     "chaque répétition : médiane 6,1 ms contre 11,3 ms pour la référence, 95e centile 10,8 ms contre 16,0 ms. Les trois "
     "caméras ensemble, le 95e centile du total (19,2 à 19,3 ms) reste dans le budget de 22,2 ms à chacune des 5 "
     "répétitions, aucune image n'est perdue et les verdicts sont ceux que la chaîne rend une image à la fois.",
     "19,2 à 19,3 ms au 95e centile : budget par image tenu, attente comprise"),
    ({"changes": {("320_640", 3): {CONFORME: "OK"}}},
     "**verdicts changés**. " + QUOI + ", la chaîne ne rend pas les 25 verdicts de la référence à 1 sur 5 répétitions "
     "(24 à 25 sur 25) : quel que soit le temps gagné (médiane 11,0 ms contre 14,2 ms pour la référence, 95e centile "
     "15,7 ms contre 18,9 ms), ce n'est plus la même chaîne.", None),
    ({"lenteur": {("320_640", 2): 3.3}},
     "**pas plus rapide**. " + QUOI + ", la chaîne rend les 25 verdicts de la référence à chacune des 5 répétitions, mais "
     "sa médiane et son 95e centile ne se séparent pas de la référence vers le bas : médiane 11,0 à 14,3 ms contre 14,2 ms "
     "pour la référence, 95e centile 15,7 à 19,0 ms contre 18,9 ms.", None),
    ({"echecs_du_flux": {("320_640", 4)}},
     "**lecture incomplète**. " + QUOI + ", la chaîne est mesurée à 5 sur 5 répétitions, sa référence à 5 sur 5 et son rejeu "
     "dans le flux à 4 sur 5 : la grille ne se lit pas.", None),
    ({"ecartees": {("320_640", 1): 7}, "verdicts_du_flux": {("320_640", 5): {CONFORME: "OK"}}},
     "Le flux n'est pas suivi : des images sont perdues à 1 sur 5 répétitions et les verdicts ne sont pas ceux que la "
     "chaîne rend une image à la fois à 1 sur 5 répétitions.", "budget par image encore dépassé"),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocole, etapes, publie, tmp_path, options, phrase, dans_le_tableau):
    _, mesures = deposer(protocole, etapes, publie, tmp_path, **options)
    texte = pages.bloc_journal(mesures, "pixels")
    assert texte.endswith(phrase), texte[-700:]
    avant, apres = lignes_du_tableau(mesures_des_pages(tmp_path / "sans")), lignes_du_tableau(mesures)
    # le tableau du journal ne change que si la grille dit « plus rapide, mêmes verdicts »
    if dans_le_tableau is None:
        assert apres == avant
    else:
        assert dans_le_tableau in apres[1] and "la chaîne publiée garde 640 px" in apres[0]
    if "echecs_du_flux" in options:
        assert "Exécutions qui ont échoué, publiées avec leur échec : le rejeu de la chaîne 320 px, 640 px (1 échec)." in texte


def test_la_phrase_du_tableau_se_lit_que_les_repetitions_different_ou_non():
    assert pages._pixels_va([11.04, 11.21, 11.1]) == "va de 11,0 à 11,2 ms"
    assert pages._pixels_va([11.04, 10.96]) == "reste à 11,0 ms"


def test_une_autre_chaine_qui_change_un_verdict_est_montree_sans_changer_la_lecture(protocole, etapes, publie, tmp_path):
    _, mesures = deposer(protocole, etapes, publie, tmp_path,
                         changes={("320_320", n): {CONFORME: "OK"} for n in (2, 4)}, echecs={("480_480", 1)})
    lignes = pages.bloc_journal(mesures, "pixels").split("\n")
    assert next(ligne for ligne in lignes if ligne.startswith("| 320 px, 320 px | 2,19")).endswith(
        "| 24 à 25 sur 25 | 14 sur 20; 4 à 5 sur 5 | 38 sur 40 | verdicts changés |")
    assert next(ligne for ligne in lignes if ligne.startswith("| 480 px, 480 px")).endswith("| incomplète |")
    assert "la chaîne 480 px, 480 px une image à la fois (1 échec)" in lignes[-1]
    assert "**plus rapide, mêmes verdicts, budget dépassé de la livraison au résultat**" in lignes[-1]


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etapes):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count("<!-- debut:journal pixels -->") == 1 and f"(../configs/{PROTOCOLE.name})" in journal
    dossier = pixels.dossier_des_mesures(protocole, etapes[5])
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal pixels -->" in suite) == (not mesuree) == (12 not in ETAPES_JOURNAL)
    if not mesuree:
        assert "L'étape 12 est déclarée" in suite and "*À mesurer : les verdicts et la latence de la chaîne" in suite
        assert f"`{mesure['commande']} mesurer`" in suite
        # ce qui est fixé et connu d'avance est écrit avant la mesure : la chaîne lue, et le budget qui n'est pas attendu
        assert "nommée d'avance : l'étape 1 à 320 px, l'étape 2 inchangée" in suite
        assert "le budget par image n'est donc pas attendu de la livraison au résultat" in suite
        assert "ne serait pas adoptée ici" in suite and "n'est pas essayé" in suite
        # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
    assert "temps réel" not in suite
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == protocole["repetitions"]["nombre"] + 1
    assert provenance.count(f"`{mesure['commande']} exporter`") == 1
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()
    assert "`scripts/banc_pixels.py`" in (RACINE / "AVIS.md").read_text()


def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etapes):
    mesure, dossier = protocole["mesure"], pixels.dossier_des_mesures(protocole, etapes[5])
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 12 pas encore mesurée")
    publies = pixels.rapports_publies(protocole, etapes[5])
    assert [rapport["numero"] for rapport, _ in publies] == list(range(1, protocole["repetitions"]["nombre"] + 1))
    # la référence garde les fichiers mêmes de l'étape 10; les quatre autres modèles ont l'empreinte écrite à l'export
    fiche = json.loads((dossier / mesure["modeles"]).read_text())
    empreintes = {taille: {etape: modele["sha256"] for etape, modele in modeles.items()}
                  for taille, modeles in fiche["modeles"].items()}
    assert sorted(empreintes, key=int) == [str(taille) for taille in sorted(protocole["pixels"]["tailles"])]
    assert empreintes[str(protocole["pixels"]["publiee"])] == {
        etape: modele["sha256"] for etape, modele in pixels.modeles_de_l_etape_10(protocole, etapes[5]).items()}
    for rapport, detail in publies:
        numero = rapport["numero"]
        assert pixels.ecarts_avec_le_detail(protocole, etapes[5], etapes[11], rapport, detail)[0] == [], numero
        assert rapport["complete"] and "limite_vues" not in rapport and not rapport["meta"]["code"]["modifie"]
        assert rapport["ordre"] == {cle: protocole["ordre"][cle][numero - 1] for cle in ("chaines", "flux")}
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        assert rapport["modeles"] == empreintes
        # aucun nom de processus, aucun chemin de la machine
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *protocole["etat_de_la_machine"]["releves"]}
        assert "/Users/" not in json.dumps(rapport)
    # les 5 répétitions ont tourné avec le même code, celui du dépôt à ce moment-là
    assert len({rapport["meta"]["code"]["commit"] for rapport, _ in publies}) == 1
    attendue = pixels.synthese(protocole, etapes[5], etapes[11], [rapport for rapport, _ in publies])
    assert json.loads((dossier / mesure["synthese"]).read_text()) == attendue
    # les détections brutes de la première répétition : un fichier par chaîne et par partition, rien d'autre
    attendus = {mesure["brut"].format(partition=partition, chaine=chaine).split("/")[-1]
                for chaine in protocole["chaines"]["noms"] for partition in protocole["repetitions"]["partitions"]}
    assert {fichier.name for fichier in (dossier / "brut").iterdir()} == attendus


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etapes, publie):
    """« Réaliser » et « Agir » de l'étape 12 sont écrits à la main, sans chiffre mesuré : chaque constat qu'ils
    donnent se relit ici dans la synthèse, les rapports, le détail et les détections brutes publiés."""
    mesure, dossier = protocole["mesure"], pixels.dossier_des_mesures(protocole, etapes[5])
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 12 pas encore mesurée")
    s = json.loads((dossier / mesure["synthese"]).read_text())
    publies = pixels.rapports_publies(protocole, etapes[5])
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    etape = journal.split("### Étape 12 : ")[1].split("\n## ")[0]
    assert etape.startswith("la chaîne avec moins de pixels\n")
    realiser = etape.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = etape.split("<!-- debut:journal pixels -->")[1].split("<!-- fin:journal -->")[0]
    agir = etape.split("**Agir.**")[1].split("\nCommits : ")[0]
    suite = journal[journal.index("## La suite"):]
    c, f, prevues, budget, periode = s["chaines"], s["flux"], s["repetitions_prevues"], s["budget_ms_par_image"], s["periode_ms"]
    nom_lue, nom_ref = s["lecture"]["chaine"], s["lecture"]["reference"]
    lue, ref, legere = c[nom_lue], c[nom_ref], "320_320"
    tailles = sorted(protocole["pixels"]["tailles"])
    assert (nom_lue, nom_ref, legere) == ("320_640", "640_640", f"{tailles[0]}_{tailles[0]}")

    def lu(valeurs):                                                            # les durées se lisent à 0,1 ms
        return [round(x, 1) for x in valeurs]

    def se_recoupent(a, b):
        return max(min(a), min(b)) <= min(max(a), max(b))
    assert s["lecture"]["etape"] == pixels.PLUS_RAPIDE_BUDGET_DEPASSE
    assert agir.strip().startswith("Plus rapide, mêmes verdicts, budget dépassé de la livraison au résultat.")
    # « le verdict de la référence pour chaque passage de test », « plus rapide à la médiane comme au 95e centile, une
    # image à la fois comme dans le flux des trois caméras »
    assert lue["verdicts_identiques"] == [s["passages_de_test"]] * prevues
    assert all(max(lu(lue[chiffre])) < min(lu(ref[chiffre])) for chiffre in ("mediane", "p95"))
    assert all(max(lu(f[nom_lue]["total"][chiffre])) < min(lu(f[nom_ref]["total"][chiffre])) for chiffre in ("mediane", "p95"))
    assert "une image à la fois comme dans le flux des trois caméras" in agir
    # « le temps de l'étape 1 est plus que divisé par deux à chaque répétition, le recadrage ne bouge pas d'un dixième de
    # milliseconde, et les valeurs de l'étape 2 se mêlent à celles de la référence »
    parties = {partie: list(zip(lue["parties"][partie]["mediane"], ref["parties"][partie]["mediane"]))
               for partie in ("etape1", "recadrage", "etape2")}
    assert all(2 * legere_ < publiee for legere_, publiee in parties["etape1"])
    assert all(abs(a - b) < 0.1 for a, b in parties["recadrage"])
    assert se_recoupent(lue["parties"]["etape2"]["mediane"], ref["parties"]["etape2"]["mediane"])
    assert "plus que divisé par deux à chaque répétition" in agir and "se mêlent à celles de la référence" in agir
    # « à 320 px, l'étape 1 situe encore la pièce dans presque toutes les images, un peu moins souvent qu'à 640 px »
    trouvees = {nom: set(c[nom]["etape1"]["pieces_trouvees"]) for nom in c}
    assert all(len(valeurs) == 1 for valeurs in trouvees.values())
    trouvees = {nom: valeurs.pop() for nom, valeurs in trouvees.items()}
    assert 0.99 * lue["etape1"]["images_avec_piece"][0] < trouvees[nom_lue] < trouvees[nom_ref]
    assert "presque toutes les images, un peu moins souvent qu'à 640 px" in agir
    # le flux : « plus du double du budget à chaque répétition », « quatre images sur dix environ restent dedans, contre
    # un peu plus d'une sur trois pour la référence », « seule la première image servie y reste à la médiane »
    assert min(f[nom_lue]["total"]["p95"]) > 2 * budget and "encore plus du double du budget à chaque répétition" in agir

    def parts(nom):
        return [dedans / traitees for dedans, traitees in zip(f[nom]["images_sous_le_budget"], f[nom]["images"]["traitees"])]
    assert all(0.39 < part < 0.42 for part in parts(nom_lue)) and all(1 / 3 < part < 0.39 for part in parts(nom_ref))
    assert "quatre images sur dix environ restent dedans, contre un peu plus d'une sur trois pour la référence" in agir
    rangs = f[nom_lue]["total_par_rang_de_service"]
    assert max(lu(rangs["1"])) <= budget < min(lu(rangs["2"])) < max(lu(rangs["2"])) < min(lu(rangs["3"]))
    assert "seule la première image servie y reste à la médiane" in agir
    # « suivi » se lit au 95e centile; l'image la plus lente dépasse la période d'une caméra dans une répétition pour la
    # chaîne lue et dans deux pour la référence, une image à chaque fois, ce qui n'arrivait pas à l'étape 11
    assert s["lecture"]["flux"] == s["lecture"]["flux_de_la_reference"] == flux.SUIVI
    au_dela = {nom: [] for nom in f}
    for rapport, _ in publies:
        for rejeu in rapport["flux"]:
            au_dela[rejeu["chaine"]].append(rejeu["images"]["traitees"] - rejeu["images_sous_la_periode"])
    assert sorted(au_dela[nom_lue]) == [0, 0, 0, 0, 1] and sorted(au_dela[nom_ref]) == [0, 0, 0, 1, 1]
    assert sum(au_dela[legere]) == 0
    assert [total > periode for total in f[nom_lue]["total"]["max"]] == [bool(n) for n in au_dela[nom_lue]]
    etape11 = json.loads((flux.dossier_des_mesures(etapes[11], etapes[5]) / etapes[11]["mesure"]["synthese"]).read_text())
    publiee_11 = etape11["combinaisons"][f"{etape11['lecture']['traitement']}/{etape11['lecture']['arrivee']}"]
    assert max(publiee_11["total"]["max"]) < periode
    assert ("une image la dépasse dans une répétition pour la chaîne lue, et une image dans deux répétitions pour la "
            "référence, alors qu'à l'étape 11 le total le plus long restait dessous à chaque répétition") in agir
    assert "Il n'est donc pas écrit ici que chaque résultat sort avant l'image suivante de la même caméra." in agir
    assert "chaque résultat sort avant l'image suivante" not in verifier
    # la référence, remesurée : parmi les valeurs de l'étape 10 une image à la fois, et elle recoupe l'étape 11 dans le flux
    etape10 = etape11["etape_10"]["moteurs"][s["variante"]]
    assert all(etape10[chiffre]["min"] <= min(lu(ref[chiffre])) and max(lu(ref[chiffre])) <= etape10[chiffre]["max"]
               for chiffre in ("mediane", "p95"))
    assert all(se_recoupent(lu(f[nom_ref]["total"][chiffre]), lu(publiee_11["total"][chiffre])) for chiffre in ("mediane", "p95"))
    assert "sont parmi les valeurs de l'étape 10, et dans le flux ils recoupent ceux de l'étape 11" in agir
    # hors de la grille : l'étape 2 à 480 px, plus rapide avec tous les verdicts, quelle que soit l'étape 1
    assert all(c[f"{t1}_480"]["lecture"] == pixels.PLUS_RAPIDE for t1 in tailles)
    assert "Les trois chaînes dont l'étape 2 passe à 480 px sont plus rapides et rendent tous les verdicts" in agir
    # l'étape 2 à 320 px : des verdicts changent, et chacun rejoint le verdict attendu du passage, à chaque répétition
    encre = json.loads((publie / "donnees.json").read_text())["types_de_defaut_absents_de_l_entrainement"]
    assert encre == ["ink_mark"]
    brut = {t1: json.loads(gzip.decompress((dossier / "brut" / f"test_{t1}_640.json.gz").read_bytes())) for t1 in tailles}
    a_l_encre = {vue["cle"] for vue in brut[640]["vues"] if set(vue["types_defaut"]) & set(encre)}
    attendu = {vue["cle"]: vue["etiquette"] for vue in brut[640]["vues"]}
    assert len(attendu) == s["passages_de_test"] and a_l_encre
    for rapport, detail in publies:
        rendus = {nom: {p["cle"]: p for p in chaine["passages"]} for nom, chaine in detail["chaines"].items()}
        reference = rendus[nom_ref]
        refuse_a_tort = [cle for cle, p in reference.items() if attendu[cle] == "OK" and p["verdict"] != "OK"]
        assert len(refuse_a_tort) == 1 and all(reference[cle]["verdict"] != "NOK" for cle in a_l_encre)
        for t1 in tailles:
            petite, grande = rendus[f"{t1}_320"], rendus[f"{t1}_640"]
            assert c[f"{t1}_320"]["lecture"] == pixels.VERDICTS_CHANGES
            changes = [cle for cle in attendu if petite[cle]["verdict"] != reference[cle]["verdict"]]
            assert changes and all(petite[cle]["verdict"] == attendu[cle] for cle in changes)
            # des passages à marque d'encre interceptés, et le passage conforme que la référence rejette accepté
            assert set(changes) - a_l_encre == set(refuse_a_tort) and set(changes) & a_l_encre
            # le score de chaque passage à marque d'encre plus haut qu'à 640 px, celui du passage conforme plus bas
            assert all(petite[cle]["score"] > grande[cle]["score"] for cle in a_l_encre)
            assert petite[refuse_a_tort[0]]["score"] < grande[refuse_a_tort[0]]["score"]
        # la chaîne la plus légère : deux passages gagnés, à quelques centièmes du seuil
        gagnes = [cle for cle in a_l_encre if rendus[legere][cle]["verdict"] == "NOK"]
        assert len(gagnes) == 2
        assert all(0 < rendus[legere][cle]["score"] - detail["chaines"][legere]["seuil"] < 0.03 for cle in gagnes)
    assert "chaque verdict changé rejoint le verdict attendu du passage" in agir
    assert "les deux passages gagnés ne dépassent le seuil que de quelques centièmes" in agir
    assert "La mesure ne dit pas pourquoi, et rien n'en est conclu" in agir
    assert "Aucune n'est adoptée : ce serait la choisir en regardant le test." in agir
    # la chaîne la plus légère suit le flux sans tenir le budget
    assert f[legere]["lecture"] == flux.SUIVI and f[legere]["conditions"]["budget_par_image"] == 0
    assert "aucune des tailles essayées ne fait tenir le budget de la livraison au résultat" in agir
    # l'étape 1 à 480 px, l'étape 2 inchangée : médiane sous celle de la référence, 95e centile au-dessus
    lente = c["480_640"]
    assert lente["lecture"] == pixels.PAS_PLUS_RAPIDE and lente["memes_verdicts"]
    assert max(lu(lente["mediane"])) < min(lu(ref["mediane"])) and min(lu(lente["p95"])) > max(lu(ref["p95"]))
    # dans les détections brutes de la première répétition : deux boîtes ou plus dans près d'une image de test sur
    # quatre à 480 px, une poignée à 640 px, quelques dizaines à 320 px; les images au-dessus du 95e centile en sont
    images = {t1: [image for vue in brut[t1]["vues"] for image in vue["images"]] for t1 in tailles}
    doubles = {t1: sum(len(image["detections"]) >= 2 for image in images[t1]) for t1 in tailles}
    assert 0.2 < doubles[480] / len(images[480]) < 0.25 and doubles[640] < 10 and 20 <= doubles[320] < 100
    durees = sorted((sum(image["ms"][partie] for partie in ("etape1", "recadrage", "etape2")), len(image["detections"]))
                    for image in images[480][5:])
    au_dessus = [boites for _, boites in durees[math.ceil(0.95 * len(durees)):]]
    assert sum(boites >= 2 for boites in au_dessus) >= 0.95 * len(au_dessus)
    assert trouvees["480_640"] < trouvees[nom_lue] < trouvees[nom_ref]
    assert ("l'étape 1 rend deux boîtes ou plus dans près d'une image de test sur quatre, contre une poignée à 640 px et "
            "quelques dizaines à 320 px") in agir
    assert "Pourquoi cette taille dédouble les boîtes n'est pas établi." in agir
    # ce qui suit la mesure, comme le protocole le fixait : deux phrases dans le tableau, et rien d'adopté. Depuis
    # que l'étape 22 est adoptée, la ligne des trois caméras cite son traitement : il reste la phrase de la cadence
    tableau = journal.split("<!-- debut:journal tableau -->")[1].split("<!-- fin:journal -->")[0]
    phrases = 1 if "avec le traitement adopté à l'étape 22" in tableau else 2
    assert tableau.count("à 320 px à l'étape 12") == phrases and "la chaîne publiée garde 640 px" in tableau
    assert "la chaîne publiée, ses commandes et ses autres mesures gardent 640 px" in agir
    assert "serait une étape à elle, décidée à part" in agir
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert agir.count("temps réel") == 1 and "La chaîne n'est pas présentée comme temps réel." in agir
    assert "temps réel" not in realiser + verifier + suite
    # « Réaliser » : aucune répétition interrompue, aucun échec
    assert s["repetitions_mesurees"] == prevues and not any(x["echecs"] for x in (*c.values(), *f.values()))
    assert not list(dossier.glob("*abandonnee*"))
    assert "aucune répétition n'a été interrompue et aucune exécution n'a échoué" in realiser
    # quatre modèles exportés une seule fois, la référence gardant les fichiers de l'étape 10
    fiche = json.loads((dossier / mesure["modeles"]).read_text())["modeles"]
    assert sum(len(modeles) for taille, modeles in fiche.items() if int(taille) != protocole["pixels"]["publiee"]) == 4
    assert "Les quatre modèles qui manquaient" in realiser
    # ce que l'application qui pilote la mesure a fait, et où : la première répétition est celle où le processeur relevé
    # est le plus occupé; la première chaîne servie, la chaîne en cours à la deuxième répétition et la dernière de la
    # troisième sont hors de la grille; la cinquième répétition commence par la chaîne lue; la latence ne compte que le test
    occupe = [rapport["etat_de_la_machine"]["processeur_occupe_pct"] for rapport, _ in publies]
    assert occupe[0] == max(occupe) and occupe.count(occupe[0]) == 1
    ordre = protocole["ordre"]["chaines"]
    assert not {ordre[0][0], ordre[1][4], ordre[2][-1]} & {nom_lue, nom_ref} and ordre[4][0] == nom_lue
    assert all(rapport["chaines"][nom_lue]["latence"]["images"] == len(images[320]) - 5 for rapport, _ in publies)
    assert "celle où le processeur relevé est le plus occupé" in realiser
    assert "pendant que la chaîne lue commençait sa passe sur la validation, dont les images ne comptent pas dans la latence" in realiser
    assert "Aucune de ces interventions n'est tombée pendant un rejeu du flux, et la quatrième répétition n'en a connu aucune." in realiser
