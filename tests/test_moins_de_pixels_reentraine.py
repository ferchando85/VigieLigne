"""Étape 14 du journal : le détecteur de défauts réentraîné à 320 px (configs/moins_de_pixels_reentraine.toml).

Le protocole est écrit avant la commande qui entraîne et qui mesure : ces tests vérifient qu'il se tient, qu'il ne
redéfinit rien de ce que fixent les étapes 5, 12 et 13, et que ce qu'il dit connu d'avance se retrouve dans les
fichiers déjà publiés. Puis ils font tourner la commande sans rien entraîner ni mesurer : l'entraînement avec un
lanceur d'imitation, l'export, l'ordre de la mesure avec des détections d'imitation, chaque lecture de la grille, la
relecture, et ce que les pages en écrivent, à la main comme par le générateur.
"""
import copy
import gzip
import hashlib
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

from inspection import pixels, pixels_plis, pixels_reentraine
from inspection.chaine import VERSIONS
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, JEU_ETAPE2, RACINE, RESULTATS, fichier_decoupage
from scripts import banc_pixels_reentraine as commande
from scripts import remplir_readme as pages
from scripts.agreger_plis import PLIS
from scripts.entrainer import REGLAGES
from scripts.remplir_readme import ETAPES_JOURNAL, FAITS_AVANCEES, SECTIONS_JOURNAL, Mesures
from tests.imitation import PASSAGES, vues_brutes

PROTOCOLE = RACINE / "configs" / "moins_de_pixels_reentraine.toml"
NOK, OK = "/NOK/", "/OK/"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape12(protocole):
    """Le protocole de l'étape 12, que celui-ci lit sans rien en redéfinir."""
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_12"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape13(protocole):
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_13"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape5(etape12):
    return tomllib.loads((PROTOCOLE.parent / etape12["etape_5"]["protocole"]).read_text())


def a_plat(texte):
    """Les commentaires du protocole sur une seule ligne : une phrase s'y retrouve où qu'elle soit coupée."""
    return re.sub(r"\s+", " ", " ".join(ligne.lstrip("#") for ligne in texte.splitlines() if ligne.startswith("#")))


def fr(valeur, decimales=1):
    return f"{valeur:.{decimales}f}".replace(".", ",")


def plage(valeurs, decimales=1):
    return f"{fr(min(valeurs), decimales)} à {fr(max(valeurs), decimales)} ms"


def passages(decoupage):
    return json.loads(fichier_decoupage(decoupage).read_text())["splits"]


def recette_publiee(protocole, decoupage):
    return json.loads((RESULTATS / decoupage / protocole["entrainement"]["recette"]).read_text())


# ------------------------------------------------------------------ le protocole, avant tout entraînement

def test_le_protocole_ne_redefinit_rien_des_etapes_5_12_et_13(protocole, etape12, etape13, etape5):
    assert protocole["mesure"]["etape_du_journal"] == 14
    # ni moteur, ni export, ni forme, ni budget : tout se lit dans les protocoles des étapes 12 et 5
    assert {section: set(reglages) for section, reglages in protocole.items()} == {
        "mesure": {"nom", "etape_du_journal", "commande", "dossier", "modeles", "rapport", "brut"},
        "etape_12": {"protocole", "dossier"}, "etape_13": {"protocole", "dossier"},
        "entrainement": {"commande", "jeu", "taille", "suffixe", "recette", "repris_de_la_recette", "memes_versions"},
        "decoupages": {"noms", "principal", "evaluation_publiee", "dossier_des_modeles", "partitions", "passages_de_test",
                       "passes"},
        "chaines": {"ordre", "reference", "lue", "a_cote", "marque_du_reentrainement"},
        "a_cote": {"version_de_la_chaine"},
        "lecture": {"sur", "defectueuse_perdue", "conforme_perdue", "incomplete", "non_confirmee", "confirmee"}}
    assert etape12["etape_5"]["variante"] == "int8" and etape5["moteur"]["nom"] == "coreml"
    assert protocole["etape_12"]["dossier"] == etape12["mesure"]["dossier"]
    assert protocole["etape_13"]["dossier"] == etape13["mesure"]["dossier"]
    assert etape13["etape_12"]["protocole"] == protocole["etape_12"]["protocole"]
    # tout s'écrit dans un dossier à part : ni celui d'un découpage, ni celui des étapes 12 et 13
    dossier = protocole["mesure"]["dossier"]
    assert dossier not in (*PLIS, DECOUPAGE_PAR_DEFAUT, etape12["mesure"]["dossier"], etape13["mesure"]["dossier"])
    assert protocole["decoupages"]["dossier_des_modeles"] not in (etape13["plis"]["dossier_des_modeles"],
                                                                  etape12["pixels"]["dossier_des_modeles"])
    assert protocole["mesure"]["brut"].count("{") == 3 and "{decoupage}" in protocole["mesure"]["brut"]
    # ce qui est compté et la grille sont ceux de l'étape 13, sur d'autres découpages
    for cle in ("defectueuse_perdue", "conforme_perdue"):
        assert protocole["lecture"][cle] == etape13["lecture"][cle]
    assert protocole["a_cote"] == etape13["a_cote"] and protocole["a_cote"]["version_de_la_chaine"] in VERSIONS
    assert protocole["decoupages"]["partitions"] == etape13["plis"]["partitions"]
    assert protocole["decoupages"]["evaluation_publiee"] == etape13["plis"]["evaluation_publiee"]
    assert protocole["decoupages"]["passes"] == etape13["plis"]["passes"] == 1


def test_la_chaine_lue_est_celle_de_l_etape_13_avec_une_etape_2_reentrainee(protocole, etape12, etape13):
    chaines, e13 = protocole["chaines"], etape13["chaines"]
    marque, taille = chaines["marque_du_reentrainement"], protocole["entrainement"]["taille"]
    assert chaines["reference"] == e13["reference"] == chaines["ordre"][0]
    # à côté, la chaîne que la grille de l'étape 13 lisait : les mêmes poids, non réentraînés
    assert chaines["a_cote"] == [e13["lue"]] == [f"{taille}_{taille}"]
    # la chaîne lue : la même, avec l'étape 2 réentraînée; la marque suit la taille de l'étape 2, pas celle de l'étape 1
    assert chaines["lue"] == e13["lue"] + marque == chaines["ordre"][-1] and marque.isalpha() and len(marque) == 1
    assert chaines["ordre"] == [chaines["reference"], *chaines["a_cote"], chaines["lue"]]
    assert taille == min(etape12["pixels"]["tailles"]) and taille != REGLAGES[JEU_ETAPE2]["taille"] == 640
    # les 4 plis officiels, puis le découpage principal, avec leurs passages de test
    decoupages = protocole["decoupages"]
    assert decoupages["noms"] == [*PLIS, DECOUPAGE_PAR_DEFAUT] and decoupages["principal"] == DECOUPAGE_PAR_DEFAUT
    assert decoupages["passages_de_test"] == [len(passages(d)["test"]) for d in decoupages["noms"]]
    assert decoupages["passages_de_test"][:4] == etape13["plis"]["passages_de_test"]
    assert all((RESULTATS / d / decoupages["evaluation_publiee"]).exists() for d in decoupages["noms"])


def test_la_recette_est_celle_que_chaque_decoupage_a_publiee_a_640_px(protocole, etape5):
    texte, e = a_plat(PROTOCOLE.read_text()), protocole["entrainement"]
    # l'étape 2 de la chaîne publiée, avec la commande d'entraînement du dépôt
    assert e["jeu"] == JEU_ETAPE2 == etape5["poids"]["etape2"].removesuffix(".pt")
    assert e["commande"] == "python scripts/entrainer.py" and (RACINE / "scripts" / "entrainer.py").exists()
    assert e["recette"] == f"entrainement_{e['jeu']}.json" and e["suffixe"] == f"_{e['taille']}"
    assert set(e["memes_versions"]) == {"ultralytics", "torch", "numpy"}
    recettes = {d: recette_publiee(protocole, d) for d in protocole["decoupages"]["noms"]}
    for decoupage, r in recettes.items():
        assert all(cle in r for cle in e["repris_de_la_recette"]), decoupage
        assert r["taille"] == 640 and r["date"].startswith("2026-12-04") and "Apple M4 Pro" in r["appareil"]
        assert (r["graine"], r["lot"], r["patience"]) == (0, 16, 25)
        assert r["epoques_demandees"] == r["epoques_faites"] == (80 if decoupage == DECOUPAGE_PAR_DEFAUT else 40)
        assert set(e["memes_versions"]) <= set(r["versions"])
    assert len({r["modele_de_depart"] for r in recettes.values()}) == 1
    assert len({json.dumps(r["versions"], sort_keys=True) for r in recettes.values()}) == 1
    for phrase in ("tous à 640 px, le 4 décembre 2026, sur la machine de mesure, à partir des mêmes poids de départ",
                   "avec la graine 0, des lots de 16 images et une patience de 25 époques",
                   "80 époques pour le découpage principal, 40 pour chaque pli",
                   "les poids de départ, le nombre d'époques, la patience, le lot et la graine"):
        assert phrase in texte, phrase
    durees = {d: r["duree_min"] for d, r in recettes.items()}
    plis = [durees[pli] for pli in PLIS]
    assert (f"Ils ont duré {fr(durees[DECOUPAGE_PAR_DEFAUT])} min pour le premier, de {fr(min(plis))} à {fr(max(plis))} "
            "min pour les plis") in texte
    # aucun détecteur de la chaîne n'a été entraîné à une autre taille que 640 px : ni dans les réglages, ni dans
    # les fichiers d'entraînement publiés avant cette étape
    assert {REGLAGES[jeu]["taille"] for jeu in ("etape1", "etape2", "etape2_type")} == {640}
    avant = [f for f in RESULTATS.glob("*/entrainement_etape*.json") if not f.stem.endswith(e["suffixe"])]
    assert len(avant) >= 10 and all(json.loads(f.read_text())["taille"] == 640 for f in avant)
    assert "aucun détecteur de la chaîne n'a été entraîné à une autre taille que 640 px" in texte
    # un entraînement à 320 px s'écrit à côté, sous un nom nouveau : rien de publié n'est remplacé
    for decoupage in protocole["decoupages"]["noms"]:
        assert f"entrainement_{e['jeu']}{e['suffixe']}.json" != e["recette"]
    assert "« etape2_type_320.pt »" in texte and f"{e['jeu']}{e['suffixe']}.pt" == "etape2_type_320.pt"


def test_la_grille_est_fixee_d_avance(protocole):
    lecture = protocole["lecture"]
    texte = a_plat(PROTOCOLE.read_text())
    for phrase in ("« Incomplète » : une des deux chaînes comparées n'a pas rendu ses verdicts dans un découpage au moins",
                   "« Non confirmée » : au moins une pièce perdue, défectueuse ou conforme, dans un découpage au moins",
                   "« Confirmée » : aucune pièce perdue, ni défectueuse ni conforme, dans aucun des 5 découpages",
                   "interceptées par la référence (verdict autre que OK), acceptées par la chaîne lue",
                   "acceptées par la référence, et qui ne le sont plus avec la chaîne lue",
                   "Les pièces gagnées et rétablies ne comptent pas dans la lecture"):
        assert phrase in texte, phrase
    assert all(lecture[cle] in texte for cle in ("incomplete", "non_confirmee", "confirmee"))
    assert lecture["sur"] == f"les {len(protocole['decoupages']['noms'])} découpages réunis" and lecture["sur"] in texte


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_fichiers_publies(protocole, etape12, etape13, etape5):
    texte = a_plat(PROTOCOLE.read_text())
    chaines = protocole["chaines"]
    reference, non_reentrainee = chaines["reference"], chaines["a_cote"][0]
    # a) l'étape 13, dans les 4 plis : ce que la chaîne non réentraînée perd et gagne face à la référence
    assert f"(resultats/{protocole['etape_13']['dossier']}/)" in texte
    r13 = json.loads((RESULTATS / protocole["etape_13"]["dossier"] / etape13["mesure"]["rapport"]).read_text())
    assert r13["lecture"] == {"chaine": non_reentrainee, "reference": reference, "etape": "non_confirmee"}
    assert r13["variante"] == "coreml_int8" and list(r13["plis"]) == list(PLIS)
    b = r13["bilan"][non_reentrainee]
    assert (b["verdicts_identiques"], b["passages"]) == (89, 94)
    assert (b["defectueuses_interceptees"], b["defectueuses_interceptees_reference"], b["defectueuses_jugees"]) == (58, 57, 80)
    assert (b["defectueuses_perdues"], b["conformes_perdues"], b["defectueuses_gagnees"], b["conformes_retablies"]) == (1, 1, 2, 1)
    for phrase in (f"face à « {reference} », la chaîne « {non_reentrainee} » rend le même verdict pour 89 des 94 passages",
                   "Elle intercepte 58 des 80 jugements de passages défectueux, contre 57",
                   "elle perd 1 pièce défectueuse et 1 passage conforme, gagne 2 pièces défectueuses et rétablit 1 passage "
                   "conforme"):
        assert phrase in texte, phrase
    changees = [p for pli in r13["plis"].values() for liste in ("defectueuses_perdues", "defectueuses_gagnees")
                for p in pli["comparaisons"][non_reentrainee][liste]]
    assert len(changees) == 3 and all(p["types_defaut"] == ["ink_mark"] for p in changees)
    assert "Les 3 pièces défectueuses dont le verdict change portent la marque d'encre" in texte
    for decoupage in protocole["decoupages"]["noms"]:
        assert "ink_mark" in json.loads(fichier_decoupage(decoupage).read_text())["novel_defect_classes_in_test"]
    assert "un défaut jamais vu à l'entraînement" in texte
    autre = next(c for c in etape13["chaines"]["a_cote"])
    assert autre == "320_640" and r13["bilan"][autre]["verdicts_identiques"] == r13["bilan"][autre]["passages"] == 94
    assert f"La chaîne « {autre} », dont seule l'étape 1 passe à 320 px, rend les 94 verdicts de la référence" in texte
    assert "à l'étape 13, la réduire à 320 px ne changeait aucun verdict" in texte
    # b) l'étape 12, sur le test du découpage principal : les comptes des deux chaînes et leur latence
    assert etape5["mesure"]["decoupage"] == DECOUPAGE_PAR_DEFAUT
    assert f"(resultats/{DECOUPAGE_PAR_DEFAUT}/{protocole['etape_12']['dossier']}/)" in texte
    s12 = json.loads((RESULTATS / DECOUPAGE_PAR_DEFAUT / protocole["etape_12"]["dossier"]
                      / etape12["mesure"]["synthese"]).read_text())
    ref12, lue12 = s12["chaines"][reference], s12["chaines"][non_reentrainee]
    assert set(lue12["nok_detectees"]) == {16} and set(lue12["ok_acceptees"]) == {5} and set(lue12["nok"]) == {20}
    assert set(ref12["nok_detectees"]) == {14} and set(ref12["ok_acceptees"]) == {4} and set(lue12["ok"]) == {5}
    assert (f"« {non_reentrainee} » intercepte 16 des 20 pièces défectueuses et accepte 5 des 5 pièces conformes; "
            f"« {reference} », 14 et 4") in texte
    assert set(lue12["verdicts_identiques"]) == {22} and s12["passages_de_test"] == 25
    assert "aucune pièce interceptée ou acceptée à 640 px n'y est perdue à 320 px" in texte
    assert len(lue12["mediane"]) == len(lue12["p95"]) == etape12["repetitions"]["nombre"] == 5 and "5 répétitions" in texte
    assert (f"{plage(lue12['mediane'])[:-3]} ms à la médiane et {plage(lue12['p95'])[:-3]} ms au 95e centile, une image à "
            f"la fois, contre {plage(ref12['mediane'])} et {plage(ref12['p95'])} pour « {reference} »") in texte
    assert all(max(lue12["mediane"]) < min(c["mediane"]) for nom, c in s12["chaines"].items() if nom != non_reentrainee)
    assert "y est la plus rapide" in texte


def test_ce_que_les_decoupages_peuvent_dire_est_compte_dans_leurs_fichiers(protocole):
    texte = a_plat(PROTOCOLE.read_text())
    principal = passages(DECOUPAGE_PAR_DEFAUT)
    defectueux_du_test = sorted(cle for cle in principal["test"] if NOK in cle)
    conformes_des_plis = []
    for decoupage in protocole["decoupages"]["noms"]:
        test = passages(decoupage)["test"]
        # les 20 passages défectueux du test sont les mêmes dans les cinq découpages
        assert sorted(cle for cle in test if NOK in cle) == defectueux_du_test and len(defectueux_du_test) == 20
        if decoupage != DECOUPAGE_PAR_DEFAUT:
            conformes_des_plis += [cle for cle in test if OK in cle]
    conformes_du_test = [cle for cle in principal["test"] if OK in cle]
    assert len(conformes_des_plis) == len(set(conformes_des_plis)) == 14
    assert len(conformes_du_test) == 5 and set(conformes_du_test) <= set(conformes_des_plis)
    assert [sum(OK in cle for cle in passages(d)["test"]) for d in protocole["decoupages"]["noms"]] == [4, 4, 4, 2, 5]
    for phrase in ("les 20 passages défectueux du test sont les mêmes dans les cinq découpages",
                   "les passages conformes sont 14 dans les plis, chacun jugé une fois, et les 5 du test principal sont de "
                   "ceux-là : le découpage principal les juge une seconde fois",
                   "son verdict pour chaque passage de test : 24, 24, 24, 22 et 25 passages",
                   "Cinq découpages, donc cinq détecteurs de défauts à réentraîner",
                   "25 exports"):
        assert phrase in texte, phrase
    # 5 découpages, 2 étapes à 2 tailles, plus l'étape 2 réentraînée
    tailles = {cle.rstrip(protocole["chaines"]["marque_du_reentrainement"]) for chaine in protocole["chaines"]["ordre"]
               for cle in chaine.split("_")}
    assert len(protocole["decoupages"]["noms"]) * (2 * len(tailles) + 1) == 25
    assert "pour vérifier que les 25 modèles se chargent" in texte


def test_le_protocole_ne_promet_pas_plus_que_la_mesure():
    brut = PROTOCOLE.read_text()
    texte = a_plat(brut)
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUT ENTRAÎNEMENT ET TOUTE MESURE" in texte
    assert "la chaîne n'est pas présentée comme temps réel" in texte and texte.count("temps réel") == 1
    for point in ("Ce qui était connu en écrivant ce protocole, le 18 décembre 2026", "Tout vient de fichiers déjà publiés",
                  "aucune image n'a été passée dans un modèle entraîné à 320 px",
                  "Ce qui change, et rien d'autre : la taille des images à l'entraînement de l'étape 2, 320 px au lieu de 640",
                  "Aucun réglage n'est cherché pour 320 px",
                  "en essayer plusieurs et garder le meilleur serait choisir en regardant le test",
                  "sinon la commande s'arrête avant d'entraîner",
                  "les recadrages déjà écrits à 640 px, que l'entraînement réduit de moitié",
                  "c'est noté ici plutôt que corrigé, pour que la taille reste le seul réglage qui bouge",
                  "L'étape 1 n'est pas réentraînée", "n'en redéfinit aucun",
                  "Le « r » nomme le modèle réentraîné : la taille reste 320 px",
                  "ce n'est pas une confirmation sur des pièces nouvelles, le jeu de données n'en a pas",
                  "ne remplacent rien", "Un entraînement fait n'est pas refait", "et un seul essai",
                  "Un entraînement interrompu avant d'avoir écrit ses poids est relancé tel quel, sans rien changer",
                  "Tant qu'un des cinq manque, rien n'est exporté ni mesuré : l'étape reste à mesurer",
                  "Les poids des plis et les poids réentraînés ne sont pas publiés",
                  "si le fichier de poids est celui de la version publiée",
                  "Rapporté à côté, hors de la grille de lecture", "Cette durée est une indication",
                  "Aucun de ces points ne change la lecture", "Ce qui suivra, fixé d'avance",
                  "le tableau du journal ne change pas dans cette étape",
                  "avec son étape 2 réentraînée, est proposée. L'adopter serait une autre étape, déclarée à son tour",
                  "elle n'est pas proposée; l'hypothèse reste écrite, avec sa mesure",
                  "sont écrits côte à côte", "pour cette recette et cette graine",
                  "Ce que la mesure ne dira pas, connu d'avance", "un autre tirage pourrait rendre d'autres verdicts",
                  "une recette faite pour 320 px pourrait faire mieux, et ce n'est pas essayé",
                  "Elle ne mesure pas la latence comme les étapes 5, 10 et 12 la mesurent",
                  "ne font pas un taux", "Ce qui sera publié, quoi qu'il arrive",
                  "Une chaîne qui échoue est publiée avec son échec", "si le rapport existe, la commande ne refait rien",
                  "une mesure interrompue avant son rapport est refaite en entier, et ce qui en était écrit est mis de côté",
                  "il s'écrit hors des mesures publiées", "Aucun fichier des étapes 0, 12 et 13 n'est réécrit"):
        assert point in texte, point
    assert max(len(ligne) for ligne in brut.splitlines() if ligne.startswith("#")) <= 118
    # aucun guillemet séparé de ce qu'il entoure par un retour à la ligne
    assert not any(ligne.rstrip().endswith("«") for ligne in brut.splitlines())


# ------------------------------------------------------------------ l'entraînement : la recette publiée, à 320 px

DECOUPAGES = (*PLIS, DECOUPAGE_PAR_DEFAUT)
REFERENCE, A_COTE, LUE = "640_640", "320_320", "320_320r"
NOK_DU_TEST, OK_DU_TEST = PASSAGES["test"]
PERD_UNE_DEFECTUEUSE = {"test": (0.3, 0.1)}       # la pièce défectueuse du test passe sous le seuil : acceptée
PERD_UNE_CONFORME = {"test": (0.8, 0.6)}          # la pièce conforme du test passe au-dessus du seuil : rejetée
# la référence rate une pièce défectueuse au pli 0 et rejette une pièce conforme au pli 2 : les autres chaînes, qui
# les jugent bien, « gagnent » l'une et « rétablissent » l'autre
LA_REFERENCE_RATE = {(PLIS[0], REFERENCE): PERD_UNE_DEFECTUEUSE, (PLIS[2], REFERENCE): PERD_UNE_CONFORME}
VERSIONS_DE_LA_RECETTE = {"ultralytics": "8.4.226", "torch": "2.15.0", "numpy": "2.5.5"}


def publier_les_recettes(racine):
    """Dans `racine`, ce que chaque découpage a publié de l'entraînement de son étape 2 à 640 px : la recette."""
    for decoupage in DECOUPAGES:
        (racine / decoupage).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RESULTATS / decoupage / "entrainement_etape2_type.json",
                        racine / decoupage / "entrainement_etape2_type.json")
    return racine


def faux_entrainement(protocole, racine, poids, decoupage, **autrement):
    """Ce que scripts/entrainer.py écrit pour un découpage : les poids réentraînés et leur fichier d'entraînement."""
    e = protocole["entrainement"]
    fait = {**json.loads((racine / decoupage / e["recette"]).read_text()), "taille": e["taille"], "suffixe": e["suffixe"],
            "duree_min": 20.5, "date": "2026-12-18 09:00", **autrement}
    pixels_reentraine.fichier_d_entrainement(protocole, decoupage, racine).write_text(json.dumps(fait))
    cible = pixels_reentraine.poids_reentraines(protocole, decoupage, poids)
    cible.parent.mkdir(parents=True, exist_ok=True)
    cible.write_text(f"poids réentraînés du découpage {decoupage}")


def faux_lanceur(protocole, racine, poids, codes=None, muets=(), **autrement):
    """La commande d'entraînement, remplacée : elle note ce qu'on lui demande et écrit ce que le vrai script écrit.
    `codes` : {découpage: code de retour}; `muets` : les découpages où elle n'écrit rien. Rend (appels, fonction)."""
    appels = []

    def lancer(arguments, env=None):
        decoupage = arguments[arguments.index("--decoupage") + 1]
        appels.append((decoupage, arguments, env))
        code = (codes or {}).get(decoupage, 0)
        if code == 0 and decoupage not in muets:
            faux_entrainement(protocole, racine, poids, decoupage, **autrement)
        return type("Fini", (), {"returncode": code})()
    return appels, lancer


def test_l_entrainement_reprend_la_recette_publiee_et_ne_change_que_la_taille(protocole, tmp_path, capsys):
    racine, poids = publier_les_recettes(tmp_path / "resultats"), tmp_path / "poids"
    appels, lancer = faux_lanceur(protocole, racine, poids)
    faits = pixels_reentraine.entrainer(protocole, racine, poids, lancer, lambda: dict(VERSIONS_DE_LA_RECETTE))
    # un entraînement par découpage, dans l'ordre du protocole : les 4 plis, puis le découpage principal
    assert [decoupage for decoupage, _, _ in appels] == list(DECOUPAGES) == [f["decoupage"] for f in faits]
    assert all(f["etat"] == pixels_reentraine.FAIT and f["duree_min"] >= 0 for f in faits)
    for decoupage, arguments, env in appels:
        # la commande d'entraînement du dépôt, pour l'étape 2, avec la recette publiée; seule la taille change
        assert arguments[:2] == [sys.executable, str(RACINE / "scripts" / "entrainer.py")]
        options = dict(zip(arguments[2::2], arguments[3::2]))
        publiee = recette_publiee(protocole, decoupage)
        assert options == {"--jeu": "etape2_type", "--decoupage": decoupage, "--taille": "320", "--suffixe": "_320",
                           "--modele": publiee["modele_de_depart"], "--epoques": str(publiee["epoques_demandees"]),
                           "--patience": str(publiee["patience"]), "--lot": str(publiee["lot"]),
                           "--graine": str(publiee["graine"])}
        assert options["--epoques"] == ("80" if decoupage == DECOUPAGE_PAR_DEFAUT else "40")
        assert env["VIGIELIGNE_RESULTATS"] == str(racine)
    # chaque option passée existe dans la commande d'entraînement, et aucune autre n'y change la recette
    source = (RACINE / "scripts" / "entrainer.py").read_text()
    assert all(f'ap.add_argument("{option}"' in source for option in dict(zip(appels[0][1][2::2], appels[0][1][3::2])))
    # rien de publié n'est remplacé : l'entraînement à 640 px de chaque découpage est toujours là, tel quel
    for decoupage in DECOUPAGES:
        assert json.loads((racine / decoupage / "entrainement_etape2_type.json").read_text()) == recette_publiee(protocole, decoupage)
        assert pixels_reentraine.etat_de_l_entrainement(protocole, decoupage, racine, poids) == pixels_reentraine.FAIT
    # un entraînement fait n'est pas refait, même dans un environnement qui n'est plus celui de la recette
    faits = pixels_reentraine.entrainer(protocole, racine, poids, lancer, lambda: {"numpy": "2.3.5"})
    assert len(appels) == 5 and [f["etat"] for f in faits] == [pixels_reentraine.DEJA_FAIT] * 5
    assert "déjà entraîné à 320 px, rien n'est refait" in capsys.readouterr().out
    assert commande.dire_les_entrainements(faits, protocole).splitlines()[1] == (
        f"  {PLIS[0]} : déjà entraînée, rien n'a été refait")


def test_l_entrainement_s_arrete_avant_de_commencer_si_l_environnement_n_est_pas_celui_de_la_recette(protocole, tmp_path):
    racine, poids = publier_les_recettes(tmp_path / "resultats"), tmp_path / "poids"
    appels, lancer = faux_lanceur(protocole, racine, poids)
    # l'environnement de Core ML a un autre numpy : rien n'est entraîné, pas même le premier découpage
    with pytest.raises(pixels_reentraine.Arret, match="numpy 2.3.5 ici, 2.5.5 pour la recette.* : rien n'est entraîné"):
        pixels_reentraine.entrainer(protocole, racine, poids, lancer, lambda: {**VERSIONS_DE_LA_RECETTE, "numpy": "2.3.5"})
    assert appels == []
    # une recette qui manque, ou qui ne dit pas tout : arrêt avant le premier entraînement aussi
    recette = racine / PLIS[3] / protocole["entrainement"]["recette"]
    publiee = json.loads(recette.read_text())
    recette.write_text(json.dumps({cle: valeur for cle, valeur in publiee.items() if cle != "graine"}))
    with pytest.raises(pixels_reentraine.Arret, match=f"du découpage {PLIS[3]} ne donne pas la recette de l'étape 2 \\(graine\\)"):
        pixels_reentraine.entrainer(protocole, racine, poids, lancer, lambda: dict(VERSIONS_DE_LA_RECETTE))
    recette.rename(recette.with_name("ailleurs.json"))
    with pytest.raises(pixels_reentraine.Arret, match=f"manque pour le découpage {PLIS[3]}"):
        pixels_reentraine.entrainer(protocole, racine, poids, lancer, lambda: dict(VERSIONS_DE_LA_RECETTE))
    assert appels == []


def test_un_entrainement_qui_echoue_arrete_la_suite_et_rien_n_est_remplace(protocole, tmp_path):
    racine, poids = publier_les_recettes(tmp_path / "resultats"), tmp_path / "poids"
    ici = lambda: dict(VERSIONS_DE_LA_RECETTE)  # noqa: E731
    appels, lancer = faux_lanceur(protocole, racine, poids, codes={PLIS[1]: 2})
    with pytest.raises(pixels_reentraine.Arret, match=f"du découpage {PLIS[1]} a échoué \\(code 2\\) : les suivants ne sont pas"):
        pixels_reentraine.entrainer(protocole, racine, poids, lancer, ici)
    assert [decoupage for decoupage, _, _ in appels] == list(PLIS[:2])
    # relancée, la commande ne refait pas le premier et reprend au second
    appels, lancer = faux_lanceur(protocole, racine, poids, muets={PLIS[2]})
    with pytest.raises(pixels_reentraine.Arret, match=f"du découpage {PLIS[2]} n'a écrit ni ses poids ni son fichier"):
        pixels_reentraine.entrainer(protocole, racine, poids, lancer, ici)
    assert [decoupage for decoupage, _, _ in appels] == list(PLIS[1:3])
    # des poids sans leur fichier d'entraînement (ou l'inverse) : rien n'est remplacé ni deviné, tout s'arrête
    orphelin = pixels_reentraine.poids_reentraines(protocole, PLIS[2], poids)
    orphelin.parent.mkdir(parents=True, exist_ok=True)
    orphelin.write_text("des poids d'on ne sait où")
    appels, lancer = faux_lanceur(protocole, racine, poids)
    with pytest.raises(pixels_reentraine.Arret, match="etape2_type_320.pt est là sans entrainement_etape2_type_320.json"):
        pixels_reentraine.entrainer(protocole, racine, poids, lancer, ici)
    assert appels == [] and orphelin.read_text() == "des poids d'on ne sait où"
    orphelin.rename(orphelin.with_name("ailleurs.pt"))
    # un entraînement qui n'a pas suivi la recette (une autre taille, un autre nombre d'époques) arrête tout
    appels, lancer = faux_lanceur(protocole, racine, poids, taille=640, epoques_demandees=10)
    with pytest.raises(pixels_reentraine.Arret, match="ne suit pas la recette publiée à 640 px : taille : 640 au lieu de 320; "
                                                      "epoques_demandees : 10 au lieu de 40"):
        pixels_reentraine.entrainer(protocole, racine, poids, lancer, ici)
    assert [decoupage for decoupage, _, _ in appels] == [PLIS[2]]
    # ou d'autres versions que celles de la recette
    fichier = pixels_reentraine.fichier_d_entrainement(protocole, PLIS[2], racine)
    fichier.write_text(json.dumps({**recette_publiee(protocole, PLIS[2]), "taille": 320,
                                   "versions": {**VERSIONS_DE_LA_RECETTE, "torch": "2.16.0"}}))
    with pytest.raises(pixels_reentraine.Arret, match="torch 2.16.0 au lieu de 2.15.0"):
        pixels_reentraine.verifier_l_entrainement(protocole, PLIS[2], racine)


# ------------------------------------------------------------------ les modèles : cinq exports par découpage

def faux_dossier_de_poids(protocole, etape5, racine, monkeypatch, cameras=(1842, 2456)):
    """Les poids d'imitation de chaque découpage, ceux de l'étape 2 réentraînée compris, et leurs fichiers
    d'entraînement; l'export est remplacé par une fonction qui écrit un petit fichier et note ce qu'on lui demande.
    Rend (dossier des poids, résultats publiés, exports)."""
    exports, publie = [], publier_les_recettes(racine / "publie")
    for decoupage in DECOUPAGES:
        (racine / "poids" / decoupage).mkdir(parents=True)
        for etape in pixels_reentraine.ETAPES:
            (racine / "poids" / decoupage / etape5["poids"][etape]).write_text(f"poids {etape} du découpage {decoupage}")
        faux_entrainement(protocole, publie, racine / "poids", decoupage)

    def faux_export(poids, moteur, precision, taille, calibration, fraction, cible, appareil):
        exports.append((Path(poids).parent.name, Path(poids).name, moteur, precision, tuple(taille), calibration, fraction,
                        Path(cible).name, appareil))
        Path(cible).write_text(f"{Path(poids).parent.name} {Path(poids).stem} à {taille}")
        return 1.5
    monkeypatch.setattr(pixels_reentraine, "exporter", faux_export)
    monkeypatch.setattr(pixels_reentraine, "tailles_des_passages", lambda decoupage: {cameras})
    monkeypatch.setattr(pixels_reentraine, "unites_de_calcul", lambda modele: {"chargement": "CPU_AND_NE"})
    monkeypatch.setattr(pixels_reentraine, "versions_moteur", lambda moteur: {"coremltools": "9.0"})
    return racine / "poids", publie, exports


def test_l_export_ecrit_l_empreinte_des_poids_de_chaque_decoupage_et_des_vingt_cinq_modeles(protocole, etape12, etape5,
                                                                                             tmp_path, monkeypatch):
    poids, publie, exports = faux_dossier_de_poids(protocole, etape5, tmp_path, monkeypatch)
    fiche = pixels_reentraine.exporter_les_modeles(protocole, etape12, etape5, tmp_path / "resultats", poids, publie)
    # par découpage : 2 étapes à 2 tailles, puis l'étape 2 réentraînée à sa taille; la fonction d'export de l'étape 5,
    # les formes de l'étape 12, sans calibration
    formes = {("etape1.pt", 640): (480, 640), ("etape1.pt", 320): (256, 320),
              ("etape2_type.pt", 640): (640, 640), ("etape2_type.pt", 320): (320, 320)}
    assert exports == [ligne for d in DECOUPAGES for ligne in (
        *[(d, nom, "coreml", "int8", formes[(nom, taille)], None, 0.5, f"{Path(nom).stem}_int8_{taille}.mlpackage", "cpu")
          for taille in (640, 320) for nom in ("etape1.pt", "etape2_type.pt")],
        (d, "etape2_type_320.pt", "coreml", "int8", (320, 320), None, 0.5, "etape2_type_320_int8_320.mlpackage", "cpu"))]
    assert len(exports) == 25
    sortie = tmp_path / "resultats" / protocole["mesure"]["dossier"] / protocole["mesure"]["modeles"]
    assert json.loads(sortie.read_text()) == fiche and list(fiche["decoupages"]) == list(DECOUPAGES)
    assert fiche["variante"] == "coreml_int8"
    assert fiche["meta"]["commande"] == "python scripts/banc_pixels_reentraine.py exporter"
    assert fiche["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
    dossier_des_modeles = protocole["decoupages"]["dossier_des_modeles"]
    for decoupage in DECOUPAGES:
        du_decoupage = fiche["decoupages"][decoupage]
        assert du_decoupage["images_des_cameras"] == [[1842, 2456]] and list(du_decoupage["modeles"]) == ["640", "320", "320r"]
        assert set(du_decoupage["modeles"]["320r"]) == {"etape2"} and set(du_decoupage["modeles"]["320"]) == {"etape1", "etape2"}
        for etape, nom in (("etape1", "etape1.pt"), ("etape2", "etape2_type.pt"), ("etape2_reentrainee", "etape2_type_320.pt")):
            assert du_decoupage["poids"][etape]["fichier"] == nom
            assert du_decoupage["poids"][etape]["sha256"] == hashlib.sha256((poids / decoupage / nom).read_bytes()).hexdigest()
        # les poids réentraînés portent l'empreinte du fichier d'entraînement qui les décrit
        reentrainee = du_decoupage["poids"]["etape2_reentrainee"]
        entrainement = publie / decoupage / "entrainement_etape2_type_320.json"
        assert reentrainee["entrainement"] == entrainement.name and "non publiés" in reentrainee["note"]
        assert reentrainee["entrainement_sha256"] == hashlib.sha256(entrainement.read_bytes()).hexdigest()
        for cle, etapes in du_decoupage["modeles"].items():
            for modele in etapes.values():
                chemin = poids / decoupage / dossier_des_modeles / modele["fichier"]
                assert modele["sha256"] == hashlib.sha256(chemin.read_bytes()).hexdigest()
                assert modele["dossier"] == f"poids/{decoupage}/{dossier_des_modeles}"
        assert du_decoupage["modeles"]["320r"]["etape2"]["forme"] == du_decoupage["modeles"]["320"]["etape2"]["forme"] == [320, 320]
    # les poids des plis ne sont pas publiés; ceux du découpage principal sont comparés à la version publiée, sans
    # rien affirmer : ici, ce ne sont pas ses fichiers
    assert all("non publiés" in fiche["decoupages"][pli]["poids"][etape]["note"] for pli in PLIS for etape in ("etape1", "etape2"))
    for etape in ("etape1", "etape2"):
        du_principal = fiche["decoupages"][DECOUPAGE_PAR_DEFAUT]["poids"][etape]
        assert du_principal["version_publiee"] is None and "empreinte différente de celle du fichier de la version" in du_principal["note"]
    # deux découpages n'ont jamais le même modèle, et l'étape 2 réentraînée n'est pas l'étape 2 réduite
    assert len({m["sha256"] for d in fiche["decoupages"].values() for t in d["modeles"].values() for m in t.values()}) == 25
    assert str(tmp_path) not in json.dumps(fiche)
    # la fiche écrite, rien n'est refait; et les fichiers sur le disque sont vérifiés avant la mesure
    with pytest.raises(pixels_reentraine.Arret, match="déjà exportés"):
        pixels_reentraine.exporter_les_modeles(protocole, etape12, etape5, tmp_path / "resultats", poids, publie)
    assert len(exports) == 25
    chemins = pixels_reentraine.verifier_les_modeles(fiche, protocole, etape5, poids, publie)
    dossier = poids / PLIS[3] / dossier_des_modeles
    assert chemins[PLIS[3]]["320r"] == {"etape2": dossier / "etape2_type_320_int8_320.mlpackage"}
    # la chaîne lue : l'étape 1 à 320 px, celle de la chaîne montrée à côté, et l'étape 2 réentraînée
    assert pixels.modeles_de_la_chaine(chemins[PLIS[3]], LUE) == {
        "etape1": dossier / "etape1_int8_320.mlpackage", "etape2": dossier / "etape2_type_320_int8_320.mlpackage"}
    assert pixels.modeles_de_la_chaine(chemins[PLIS[3]], A_COTE) == {
        "etape1": dossier / "etape1_int8_320.mlpackage", "etape2": dossier / "etape2_type_int8_320.mlpackage"}
    assert pixels.modeles_de_la_chaine(chemins[PLIS[3]], REFERENCE) == chemins[PLIS[3]]["640"]
    # un fichier d'entraînement, un modèle ou des poids qui ne sont plus ceux de la fiche arrêtent la mesure
    entrainement = publie / PLIS[0] / "entrainement_etape2_type_320.json"
    contenu = entrainement.read_text()
    entrainement.write_text(contenu + " ")
    with pytest.raises(pixels_reentraine.Arret, match=f"du découpage {PLIS[0]} n'est plus le fichier de la fiche"):
        pixels_reentraine.verifier_les_modeles(fiche, protocole, etape5, poids, publie)
    entrainement.write_text(contenu)
    chemins[PLIS[2]]["320r"]["etape2"].write_text("un autre modèle")
    with pytest.raises(pixels_reentraine.Arret, match="etape2_type_320_int8_320.mlpackage du découpage .* n'est plus le fichier"):
        pixels_reentraine.verifier_les_modeles(fiche, protocole, etape5, poids, publie)
    (poids / PLIS[1] / "etape2_type_320.pt").write_text("d'autres poids")
    with pytest.raises(pixels_reentraine.Arret, match=f"etape2_type_320.pt du découpage {PLIS[1]} ne sont plus ceux de la fiche"):
        pixels_reentraine.verifier_les_modeles(fiche, protocole, etape5, poids, publie)


def test_la_fiche_dit_si_les_poids_du_decoupage_principal_sont_ceux_de_la_version_publiee(protocole, etape12, etape5,
                                                                                         tmp_path, monkeypatch):
    poids, publie, _ = faux_dossier_de_poids(protocole, etape5, tmp_path, monkeypatch)
    empreintes = {etape: (etape5["poids"][etape], hashlib.sha256(
        (poids / DECOUPAGE_PAR_DEFAUT / etape5["poids"][etape]).read_bytes()).hexdigest()) for etape in ("etape1", "etape2")}
    # l'étape 2 est le fichier publié, l'étape 1 ne l'est pas : la fiche le dit étape par étape
    empreintes["etape1"] = (empreintes["etape1"][0], "0" * 64)
    monkeypatch.setattr(pixels_reentraine.repetitions, "_poids_publies", lambda e5: empreintes)
    fiche = pixels_reentraine.exporter_les_modeles(protocole, etape12, etape5, tmp_path / "resultats", poids, publie)
    du_principal = fiche["decoupages"][DECOUPAGE_PAR_DEFAUT]["poids"]
    version = etape5["poids"]["version"]
    assert du_principal["etape2"]["version_publiee"] == version and du_principal["etape2"]["note"] == (
        f"le fichier de la version {version} publiée")
    assert du_principal["etape1"]["version_publiee"] is None
    assert "version_publiee" not in fiche["decoupages"][PLIS[0]]["poids"]["etape2"]
    # la version publiée existe bien, avec ses deux fichiers
    publies = json.loads((RACINE / "configs" / "poids_publies.json").read_text())["versions"][version]["fichiers"]
    assert {etape5["poids"]["etape1"], etape5["poids"]["etape2"]} <= set(publies)


def test_l_export_s_arrete_avant_le_premier_modele_si_quelque_chose_manque(protocole, etape12, etape5, tmp_path, monkeypatch):
    poids, publie, exports = faux_dossier_de_poids(protocole, etape5, tmp_path, monkeypatch)

    def exporter():
        return pixels_reentraine.exporter_les_modeles(protocole, etape12, etape5, tmp_path / "resultats", poids, publie)
    # des poids réentraînés qui manquent dans le dernier découpage : aucun modèle n'est exporté
    reentraines = poids / DECOUPAGE_PAR_DEFAUT / "etape2_type_320.pt"
    reentraines.rename(reentraines.with_name("ailleurs.pt"))
    with pytest.raises(pixels_reentraine.Arret, match=f"les poids etape2_type_320.pt du découpage {DECOUPAGE_PAR_DEFAUT} manquent"):
        exporter()
    assert exports == [] and not (tmp_path / "resultats").exists()
    reentraines.with_name("ailleurs.pt").rename(reentraines)
    # un entraînement qui n'a pas suivi la recette : pas d'export non plus
    faux_entrainement(protocole, publie, poids, PLIS[3], graine=7)
    with pytest.raises(pixels_reentraine.Arret, match=f"du découpage {PLIS[3]} ne suit pas la recette publiée à 640 px : graine"):
        exporter()
    assert exports == []
    faux_entrainement(protocole, publie, poids, PLIS[3])
    # des images d'une autre taille ne mènent pas à la forme que le protocole de l'étape 12 écrit
    monkeypatch.setattr(pixels_reentraine, "tailles_des_passages", lambda decoupage: {(1000, 1000)})
    with pytest.raises(pixels_reentraine.Arret, match="mènent à la forme"):
        exporter()
    assert exports == []
    # un modèle déjà là sans sa fiche n'est pas remplacé
    monkeypatch.setattr(pixels_reentraine, "tailles_des_passages", lambda decoupage: {(1842, 2456)})
    reste = poids / PLIS[0] / protocole["decoupages"]["dossier_des_modeles"] / "etape1_int8_640.mlpackage"
    reste.parent.mkdir(parents=True, exist_ok=True)
    reste.write_text("un export d'avant")
    with pytest.raises(pixels_reentraine.Arret, match="rien n'est remplacé ici"):
        exporter()
    assert reste.read_text() == "un export d'avant"


def test_le_nom_d_une_chaine_dit_ses_tailles_et_le_modele_reentraine(protocole, tmp_path, monkeypatch):
    # la lettre nomme un autre modèle servi à cette taille, pas une autre taille; les noms des étapes 12 et 13 se
    # lisent comme avant
    assert pixels.tailles(LUE) == pixels.tailles(A_COTE) == (320, 320) and pixels.tailles("320_640") == (320, 640)
    assert pixels_reentraine.cle_reentrainee(protocole) == LUE.split("_")[1] == "320r"
    assert pixels_plis.tailles_des_modeles(protocole) == [640, 320]
    assert pixels_reentraine.nom_reentraine(protocole) == "etape2_type_320"
    # la chaîne lue passe avec la commande du banc, aux tailles de la chaîne non réentraînée, sous son propre nom
    lancees = []

    def faux_processus(arguments, env=None):
        lancees.append((arguments, env))
        return type("Fini", (), {"returncode": 0})()
    monkeypatch.setattr(pixels_plis.subprocess, "run", faux_processus)
    modeles = {"etape1": tmp_path / "etape1_int8_320.mlpackage", "etape2": tmp_path / "etape2_type_320_int8_320.mlpackage"}
    pixels_plis.mesurer_une_chaine(DECOUPAGE_PAR_DEFAUT, LUE, modeles, tmp_path / "banc", limite=12)
    arguments, env = lancees[0]

    def valeur(option):
        return arguments[arguments.index(option) + 1]
    assert valeur("--decoupage") == DECOUPAGE_PAR_DEFAUT and env["VIGIELIGNE_RESULTATS"] == str(tmp_path / "banc")
    assert (valeur("--taille-etape1"), valeur("--taille-etape2")) == ("320", "320")
    assert (valeur("--etape1"), valeur("--etape2")) == tuple(str(modeles[etape]) for etape in pixels_reentraine.ETAPES)
    assert valeur("--suffixe") == f"_{LUE}" and valeur("--appareil") == "cpu" and valeur("--limite") == "12"


# ------------------------------------------------------------------ des détections d'imitation, découpage par découpage

@pytest.fixture()
def imite(protocole):
    """Le protocole, avec le nombre de passages de test du jeu d'imitation : la grille s'y lit comme sur les découpages."""
    copie = copy.deepcopy(protocole)
    copie["decoupages"]["passages_de_test"] = [len(PASSAGES["test"])] * len(DECOUPAGES)
    return copie


def ecrire_des_vues(fichier, partition, scores, ms=None):
    fichier.parent.mkdir(parents=True, exist_ok=True)
    vues = vues_brutes(partition, *scores)
    if ms:                                          # les durées que la commande d'inférence écrit, image par image
        for vue in vues:
            for rang, image in enumerate(vue["images"]):
                image["ms"] = {"lecture": 9.0, "etape1": ms, "recadrage": 1.0, "etape2": ms + rang}
    with gzip.open(fichier, "wt", encoding="utf-8") as f:
        json.dump({"meta": {}, "vues": vues}, f)


def imiter(protocole, dossier, autrement=None, ms=None):
    """Écrit dans `dossier`, rangées comme les mesures publiées, les détections brutes de chaque chaîne dans chaque
    découpage. `autrement` : {(découpage, chaîne): {partition: (score des défectueuses, score des conformes)}}, ou
    None pour une chaîne qui n'a rien écrit. Sans rien d'autre, chaque chaîne intercepte la pièce défectueuse et
    accepte la conforme. `ms` : {chaîne: durée de chaque étape}, pour des détections qui portent leurs durées."""
    for decoupage in protocole["decoupages"]["noms"]:
        for chaine in protocole["chaines"]["ordre"]:
            reglages = (autrement or {}).get((decoupage, chaine), {})
            if reglages is None:
                continue
            for partition in protocole["decoupages"]["partitions"]:
                ecrire_des_vues(pixels_reentraine.fichier_brut(protocole, dossier, decoupage, partition, chaine), partition,
                                reglages.get(partition, (0.8, 0.1)), (ms or {}).get(chaine))


def faux_banc(protocole, autrement=None, echecs=()):
    """La commande d'inférence, remplacée : elle note ce qu'on lui demande et écrit des détections d'imitation là où
    le banc les range. Rend (appels, fonction)."""
    appels = []

    def mesurer_chaine(decoupage, chaine, modeles, racine_brut, limite=None):
        appels.append((decoupage, chaine, limite, {etape: Path(modele).name for etape, modele in modeles.items()}))
        if (decoupage, chaine) in echecs:
            raise RuntimeError("l'inférence des passages a échoué (code 1)")
        reglages = (autrement or {}).get((decoupage, chaine), {})
        for partition in protocole["decoupages"]["partitions"]:
            ecrire_des_vues(Path(racine_brut) / decoupage / "brut" / f"{partition}_{chaine}.json.gz", partition,
                            reglages.get(partition, (0.8, 0.1)))
    return appels, mesurer_chaine


def chemins_d_imitation():
    return {decoupage: {"640": {"etape1": Path("etape1_int8_640.mlpackage"), "etape2": Path("etape2_type_int8_640.mlpackage")},
                        "320": {"etape1": Path("etape1_int8_320.mlpackage"), "etape2": Path("etape2_type_int8_320.mlpackage")},
                        "320r": {"etape2": Path("etape2_type_320_int8_320.mlpackage")}} for decoupage in DECOUPAGES}


def preparer(protocole, racine):
    """Une fiche des modèles d'imitation dans les mesures publiées. Rend (dossier des mesures, fiche)."""
    fiche = {"decoupages": {decoupage: {"modeles": {cle: {etape: {"sha256": f"{decoupage}-{etape}-{cle}"} for etape in etapes}
                                                    for cle, etapes in modeles.items()}}
                            for decoupage, modeles in chemins_d_imitation().items()}}
    dossier = pixels_reentraine.dossier_des_mesures(protocole, racine)
    dossier.mkdir(parents=True)
    (dossier / protocole["mesure"]["modeles"]).write_text(json.dumps(fiche))
    return dossier, fiche


def mesurer(protocole, etape12, etape5, racine, autrement=None, echecs=(), **options):
    appels, mesurer_chaine = faux_banc(protocole, autrement, echecs)
    if not pixels_reentraine.dossier_des_mesures(protocole, racine).exists():
        preparer(protocole, racine)
    rapport = pixels_reentraine.mesurer(
        protocole, etape12, etape5, racine=racine, travail=racine.parent / "travail", mesurer_chaine=mesurer_chaine,
        verifier=lambda fiche, protocole, etape5, dossier_poids, racine_publiee: chemins_d_imitation(),
        racine_publiee=racine.parent / "rien", **options)
    return rapport, appels


# ------------------------------------------------------------------ le jugement et la grille

def test_un_decoupage_se_compte_passage_par_passage_face_a_la_reference(imite, etape12, tmp_path):
    imiter(imite, tmp_path, {(PLIS[1], LUE): PERD_UNE_DEFECTUEUSE, (DECOUPAGE_PAR_DEFAUT, LUE): PERD_UNE_CONFORME,
                             **LA_REFERENCE_RATE})
    juge = pixels_reentraine.juger(imite, etape12, tmp_path, tmp_path / "rien")
    assert juge["chaines"] == {"reference": REFERENCE, "lue": LUE, "a_cote": [A_COTE]}
    assert list(juge["decoupages"]) == list(DECOUPAGES) and "plis" not in juge
    # pli 1 : la référence intercepte la pièce défectueuse, la chaîne lue l'accepte; les écarts au seuil sont écrits
    pli1 = juge["decoupages"][PLIS[1]]
    assert pli1["comparaisons"][LUE] == {
        "passages": 2, "verdicts_identiques": 1, "conformes_perdues": [], "defectueuses_gagnees": [],
        "conformes_retablies": [],
        "defectueuses_perdues": [{"cle": NOK_DU_TEST, "condition": "inc_speed", "types_defaut": ["missing_screw"],
                                  "reference": {"verdict": "NOK", "score": 0.8, "ecart_au_seuil": 0.35},
                                  "chaine": {"verdict": "OK", "score": 0.3, "ecart_au_seuil": -0.15}}]}
    assert pli1["comparaisons"][A_COTE]["verdicts_identiques"] == 2 and pli1["passages_de_test"] == 2
    # la chaîne lue a les tailles de la chaîne montrée à côté : seul son modèle de l'étape 2 est un autre
    assert pli1["chaines"][LUE]["tailles"] == pli1["chaines"][A_COTE]["tailles"] == {"etape1": 320, "etape2": 320}
    assert pli1["chaines"][LUE]["verdicts"]["seuil"] == 0.45
    assert pli1["chaines"][LUE]["passages"] == [
        {"cle": NOK_DU_TEST, "verite": "NOK", "verdict": "OK", "score": 0.3},
        {"cle": OK_DU_TEST, "verite": "OK", "verdict": "OK", "score": 0.1}]
    assert "reference_et_evaluation_publiee" in pli1 and "reference_et_pli_publie" not in pli1
    # découpage principal : la référence accepte la pièce conforme, la chaîne lue ne l'accepte plus
    perdue = juge["decoupages"][DECOUPAGE_PAR_DEFAUT]["comparaisons"][LUE]["conformes_perdues"]
    assert [(p["cle"], p["condition"], p["types_defaut"]) for p in perdue] == [(OK_DU_TEST, "closed_shutter", [])]
    assert perdue[0]["chaine"] == {"verdict": "NOK", "score": 0.6, "ecart_au_seuil": 0.15}
    # plis 0 et 2 : ce que la référence rate et que les autres chaînes rattrapent est rapporté, dans l'autre sens
    pli0, pli2 = (juge["decoupages"][pli]["comparaisons"][LUE] for pli in (PLIS[0], PLIS[2]))
    assert [p["cle"] for p in pli0["defectueuses_gagnees"]] == [NOK_DU_TEST] and pli0["conformes_retablies"] == []
    assert [p["cle"] for p in pli2["conformes_retablies"]] == [OK_DU_TEST] and pli2["defectueuses_gagnees"] == []
    # les découpages réunis : la chaîne lue, puis la chaîne non réentraînée, qui ne perd rien ici
    assert juge["bilan"][LUE] == {
        "decoupages": 5, "passages": 10, "verdicts_identiques": 6, "defectueuses_jugees": 5,
        "defectueuses_interceptees_reference": 4, "defectueuses_interceptees": 4, "conformes": 5,
        "conformes_acceptees_reference": 4, "conformes_acceptees": 4, "defectueuses_perdues": 1, "conformes_perdues": 1,
        "defectueuses_gagnees": 1, "conformes_retablies": 1}
    assert list(juge["bilan"]) == [LUE, A_COTE]
    assert juge["bilan"][A_COTE]["defectueuses_perdues"] == juge["bilan"][A_COTE]["conformes_perdues"] == 0
    assert juge["bilan"][A_COTE]["defectueuses_gagnees"] == juge["bilan"][A_COTE]["conformes_retablies"] == 1
    assert juge["lecture"] == {"chaine": LUE, "reference": REFERENCE, "etape": pixels_reentraine.NON_CONFIRMEE}
    # la règle de la version 2, relue sur les mêmes détections : ici, chaque défaut est sur la pièce, rien ne bouge
    assert juge["bilan_version_2"] == juge["bilan"]
    # le même jugement chaque fois : une fonction des fichiers publiés
    assert pixels_reentraine.juger(imite, etape12, tmp_path, tmp_path / "rien") == juge


@pytest.mark.parametrize("autrement, lecture", [
    ({}, pixels_reentraine.CONFIRMEE),
    ({(PLIS[1], LUE): PERD_UNE_DEFECTUEUSE}, pixels_reentraine.NON_CONFIRMEE),
    ({(PLIS[3], LUE): PERD_UNE_CONFORME}, pixels_reentraine.NON_CONFIRMEE),
    # le découpage principal compte comme les plis : une pièce perdue là suffit
    ({(DECOUPAGE_PAR_DEFAUT, LUE): PERD_UNE_DEFECTUEUSE}, pixels_reentraine.NON_CONFIRMEE),
    # ce que la chaîne gagne ou rétablit ne rachète pas une pièce perdue, et ne compte pas dans la lecture
    (LA_REFERENCE_RATE, pixels_reentraine.CONFIRMEE),
    ({**LA_REFERENCE_RATE, (PLIS[3], LUE): PERD_UNE_CONFORME}, pixels_reentraine.NON_CONFIRMEE),
    # la chaîne non réentraînée, montrée à côté, ne change pas la lecture, qu'elle perde une pièce ou qu'elle manque
    ({(PLIS[2], A_COTE): PERD_UNE_DEFECTUEUSE}, pixels_reentraine.CONFIRMEE),
    ({(PLIS[2], A_COTE): None}, pixels_reentraine.CONFIRMEE),
    # une des deux chaînes comparées manque dans un découpage : aucune autre lecture n'est donnée
    ({(DECOUPAGE_PAR_DEFAUT, LUE): None}, pixels_reentraine.INCOMPLETE),
    ({(PLIS[2], REFERENCE): None, (PLIS[1], LUE): PERD_UNE_DEFECTUEUSE}, pixels_reentraine.INCOMPLETE),
    # une validation où plus aucun défaut n'est détecté : le seuil de la chaîne tombe à zéro, elle rejette tout, et
    # la pièce conforme du découpage est perdue
    ({(PLIS[0], LUE): {"val": (0.0, 0.0)}}, pixels_reentraine.NON_CONFIRMEE)])
def test_chaque_lecture_de_la_grille(imite, etape12, tmp_path, autrement, lecture):
    imiter(imite, tmp_path, autrement)
    juge = pixels_reentraine.juger(imite, etape12, tmp_path, tmp_path / "rien")
    assert juge["lecture"]["etape"] == lecture
    for (decoupage, chaine), reglages in autrement.items():
        if reglages is None:
            assert juge["decoupages"][decoupage]["chaines"][chaine] == {
                "tailles": dict(zip(pixels_reentraine.ETAPES, pixels.tailles(chaine))), "echec": pixels_plis.SANS_BRUT}


def test_des_passages_qui_manquent_donnent_une_lecture_incomplete(protocole, etape12, tmp_path):
    # avec le protocole tel quel, les découpages comptent 24, 24, 24, 22 et 25 passages : le jeu d'imitation, 2
    imiter(protocole, tmp_path)
    juge = pixels_reentraine.juger(protocole, etape12, tmp_path, tmp_path / "rien")
    assert juge["lecture"]["etape"] == pixels_reentraine.INCOMPLETE and juge["bilan"][LUE]["defectueuses_perdues"] == 0


def test_la_duree_par_image_de_chaque_chaine_est_rapportee_a_cote(imite, etape12, tmp_path):
    # des détections qui portent leurs durées, comme la commande d'inférence les écrit : 1 ms de recadrage, et pour
    # chaque étape 4 ms à 640 px, 2 ms à 320 px; l'étape 2 prend 1 ms de plus à chaque image d'un passage
    imiter(imite, tmp_path, ms={REFERENCE: 4.0, A_COTE: 2.0, LUE: 2.0})
    juge = pixels_reentraine.juger(imite, etape12, tmp_path, tmp_path / "rien")
    for decoupage in DECOUPAGES:
        durees = {chaine: juge["decoupages"][decoupage]["chaines"][chaine]["duree_par_image"] for chaine in (REFERENCE, A_COTE, LUE)}
        # 2 passages de test, 3 caméras, 8 images, moins les 5 premières; la lecture du disque ne compte pas
        assert all(d["images"] == 2 * 3 * 8 - 5 for d in durees.values())
        assert durees[REFERENCE]["mediane"] == 13.0 and durees[LUE] == durees[A_COTE] == {"images": 43, "mediane": 9.0, "p95": 12.0}
        assert set(durees[REFERENCE]) == {"images", "mediane", "p95"}
    # la durée ne change ni les comptes ni la lecture
    assert juge["lecture"]["etape"] == pixels_reentraine.CONFIRMEE
    # des détections sans durée (un essai d'avant, une imitation) : rien n'est inventé
    imiter(imite, tmp_path / "sans")
    sans = pixels_reentraine.juger(imite, etape12, tmp_path / "sans", tmp_path / "rien")
    assert sans["decoupages"][PLIS[0]]["chaines"][LUE]["duree_par_image"] is None
    assert sans["bilan"] == juge["bilan"]


def test_le_rapport_porte_ce_que_les_entrainements_ont_publie(imite, etape12, tmp_path):
    imiter(imite, tmp_path / "mesures")
    publie = publier_les_recettes(tmp_path / "publie")
    for decoupage in DECOUPAGES[:-1]:
        faux_entrainement(imite, publie, tmp_path / "poids", decoupage, validation={"map50": 0.9}, test={"map50": 0.5})
    juge = pixels_reentraine.juger(imite, etape12, tmp_path / "mesures", publie)
    assert list(juge["entrainements"]) == list(DECOUPAGES)
    du_pli = juge["entrainements"][PLIS[0]]
    publiee = recette_publiee(imite, PLIS[0])
    # la recette, telle que le pli l'a publiée à 640 px, et l'entraînement à 320 px, côte à côte
    assert du_pli["recette"] == {cle: publiee.get(cle) for cle in pixels_reentraine.RESUME_D_UN_ENTRAINEMENT}
    assert du_pli["recette"]["taille"] == 640 and du_pli["reentraine"]["taille"] == 320
    assert du_pli["reentraine"]["validation"] == {"map50": 0.9} and du_pli["reentraine"]["test"] == {"map50": 0.5}
    for cle in ("modele_de_depart", "epoques_demandees", "patience", "lot", "graine", "versions"):
        assert du_pli["reentraine"][cle] == du_pli["recette"][cle]
    assert du_pli["recette"]["test"]["par_classe"]["marque_encre"] == publiee["test"]["par_classe"]["marque_encre"]
    # un entraînement qui manque est dit tel quel
    assert juge["entrainements"][DECOUPAGE_PAR_DEFAUT]["reentraine"] is None
    assert juge["entrainements"][DECOUPAGE_PAR_DEFAUT]["recette"]["epoques_demandees"] == 80
    assert str(tmp_path) not in json.dumps(juge["entrainements"])


def test_la_reference_se_compare_aux_verdicts_que_le_decoupage_a_publies(imite, etape12, tmp_path):
    imiter(imite, tmp_path / "mesures")
    publie = tmp_path / "publie" / DECOUPAGE_PAR_DEFAUT
    publie.mkdir(parents=True)
    (publie / imite["decoupages"]["evaluation_publiee"]).write_text(json.dumps({
        "seuil": {"seuil": 0.41624}, "passages_test": [{"cle": NOK_DU_TEST, "verdict": "NOK", "score": 0.79},
                                                       {"cle": OK_DU_TEST, "verdict": "NOK", "score": 0.52}]}))
    juge = pixels_reentraine.juger(imite, etape12, tmp_path / "mesures", tmp_path / "publie")
    assert juge["decoupages"][PLIS[0]]["reference_et_evaluation_publiee"] is None
    assert juge["decoupages"][DECOUPAGE_PAR_DEFAUT]["reference_et_evaluation_publiee"] == {
        "passages": 2, "verdicts_identiques": 1, "seuil_publie": 0.4162, "seuil": 0.45,
        "differents": [{"cle": OK_DU_TEST, "publie": {"verdict": "NOK", "score": 0.52},
                        "reference": {"verdict": "OK", "score": 0.1}}]}
    # un écart sur ce point ne change pas la lecture
    assert juge["lecture"]["etape"] == pixels_reentraine.CONFIRMEE


# ------------------------------------------------------------------ la mesure, puis sa relecture

def test_la_mesure_suit_l_ordre_du_protocole_et_n_est_faite_qu_une_fois(imite, etape12, etape5, tmp_path):
    racine = tmp_path / "resultats"
    with pytest.raises(pixels_reentraine.Arret, match="lancer d'abord la sous-commande « exporter »"):
        pixels_reentraine.mesurer(imite, etape12, etape5, racine=racine, travail=tmp_path / "travail")
    rapport, appels = mesurer(imite, etape12, etape5, racine)
    # découpage après découpage : la référence, puis la chaîne non réentraînée, puis la chaîne lue; jamais d'essai
    assert [(d, chaine) for d, chaine, _, _ in appels] == [(d, chaine) for d in DECOUPAGES for chaine in (REFERENCE, A_COTE, LUE)]
    assert all(limite is None for _, _, limite, _ in appels)
    assert appels[0][3] == {"etape1": "etape1_int8_640.mlpackage", "etape2": "etape2_type_int8_640.mlpackage"}
    assert appels[1][3] == {"etape1": "etape1_int8_320.mlpackage", "etape2": "etape2_type_int8_320.mlpackage"}
    assert appels[2][3] == {"etape1": "etape1_int8_320.mlpackage", "etape2": "etape2_type_320_int8_320.mlpackage"}
    dossier = racine / imite["mesure"]["dossier"]
    assert json.loads((dossier / imite["mesure"]["rapport"]).read_text()) == rapport
    assert sorted(f.relative_to(dossier).as_posix() for f in dossier.rglob("*.gz")) == sorted(
        f"brut/{d}/{partition}_{chaine}.json.gz" for d in DECOUPAGES for chaine in (REFERENCE, A_COTE, LUE)
        for partition in ("val", "test"))
    assert rapport["lecture"]["etape"] == pixels_reentraine.CONFIRMEE and "limite_vues" not in rapport
    assert rapport["meta"]["commande"] == "python scripts/banc_pixels_reentraine.py mesurer" and rapport["variante"] == "coreml_int8"
    assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
    assert rapport["modeles"][PLIS[2]] == {
        "640": {"etape1": f"{PLIS[2]}-etape1-640", "etape2": f"{PLIS[2]}-etape2-640"},
        "320": {"etape1": f"{PLIS[2]}-etape1-320", "etape2": f"{PLIS[2]}-etape2-320"},
        "320r": {"etape2": f"{PLIS[2]}-etape2-320r"}}
    assert set(rapport) >= {"meta", "materiel", "versions", "variante", "modeles", "chaines", "decoupages", "bilan",
                            "bilan_version_2", "entrainements", "lecture"}
    assert str(tmp_path) not in json.dumps(rapport) and "/Users/" not in json.dumps(rapport)
    # la mesure n'est faite qu'une fois
    with pytest.raises(pixels_reentraine.Arret, match="la mesure est déjà faite"):
        mesurer(imite, etape12, etape5, racine)
    # la relecture refait chaque verdict à partir des détections publiées : 5 découpages, 3 chaînes, 2 passages
    relu, verdicts = pixels_reentraine.relire(imite, etape12, racine, tmp_path / "rien")
    assert relu == rapport and verdicts == 30
    # des détections qui ne sont plus celles de la mesure : le rapport ne s'y retrouve pas
    ecrire_des_vues(pixels_reentraine.fichier_brut(imite, dossier, PLIS[1], "test", LUE), "test", (0.3, 0.1))
    with pytest.raises(pixels_reentraine.Arret, match="ne redonnent pas le rapport : decoupages, bilan, bilan_version_2, lecture"):
        pixels_reentraine.relire(imite, etape12, racine, tmp_path / "rien")
    # un fichier d'entraînement qui n'est plus celui de la mesure non plus
    ecrire_des_vues(pixels_reentraine.fichier_brut(imite, dossier, PLIS[1], "test", LUE), "test", (0.8, 0.1))
    assert pixels_reentraine.relire(imite, etape12, racine, tmp_path / "rien")[0] == rapport
    with pytest.raises(pixels_reentraine.Arret, match="ne redonnent pas le rapport : entrainements"):
        pixels_reentraine.relire(imite, etape12, racine, publier_les_recettes(tmp_path / "publie"))
    with pytest.raises(pixels_reentraine.Arret, match="la mesure n'est pas faite"):
        pixels_reentraine.relire(imite, etape12, tmp_path / "ailleurs")


def test_une_chaine_qui_echoue_est_publiee_avec_son_echec(imite, etape12, etape5, tmp_path):
    racine = tmp_path / "resultats"
    rapport, appels = mesurer(imite, etape12, etape5, racine, echecs={(PLIS[2], LUE)})
    assert len(appels) == 15                                   # les autres chaînes passent quand même
    du_pli = rapport["decoupages"][PLIS[2]]
    assert du_pli["chaines"][LUE] == {"tailles": {"etape1": 320, "etape2": 320},
                                      "echec": "RuntimeError: l'inférence des passages a échoué (code 1)"}
    assert LUE not in du_pli["comparaisons"] and A_COTE in du_pli["comparaisons"]
    assert rapport["lecture"]["etape"] == pixels_reentraine.INCOMPLETE and rapport["bilan"][LUE]["decoupages"] == 4
    assert not pixels_reentraine.fichier_brut(imite, racine / imite["mesure"]["dossier"], PLIS[2], "test", LUE).exists()
    # la relecture garde l'échec tel qu'il a été publié
    relu, verdicts = pixels_reentraine.relire(imite, etape12, racine, tmp_path / "rien")
    assert relu == rapport and verdicts == 28


def test_une_mesure_interrompue_est_mise_de_cote_et_refaite_en_entier(imite, etape12, etape5, tmp_path):
    racine, travail = tmp_path / "resultats", tmp_path / "travail"
    dossier, _ = preparer(imite, racine)
    # ce qu'une mesure interrompue a laissé : des détections publiées sans rapport, et celles du banc
    ecrire_des_vues(pixels_reentraine.fichier_brut(imite, dossier, PLIS[0], "val", REFERENCE), "val", (0.2, 0.1))
    ecrire_des_vues(travail / "banc" / PLIS[0] / "brut" / f"val_{REFERENCE}.json.gz", "val", (0.2, 0.1))
    rapport, appels = mesurer(imite, etape12, etape5, racine)
    assert len(appels) == 15 and rapport["lecture"]["etape"] == pixels_reentraine.CONFIRMEE
    # rien n'est effacé : les restes sont dans le dossier de travail, hors des mesures publiées
    cote = travail / "mis_de_cote"
    assert (cote / "brut_abandonne_1" / PLIS[0] / f"val_{REFERENCE}.json.gz").exists()
    assert (cote / "banc_abandonne_1" / PLIS[0] / "brut" / f"val_{REFERENCE}.json.gz").exists()
    assert pixels_reentraine.relire(imite, etape12, racine, tmp_path / "rien")[0] == rapport


def test_un_essai_s_ecrit_hors_des_mesures_publiees(imite, etape12, etape5, tmp_path):
    racine, travail = tmp_path / "resultats", tmp_path / "travail"
    dossier, _ = preparer(imite, racine)
    for _ in range(2):                                         # un essai se refait autant de fois qu'on veut
        rapport, appels = mesurer(imite, etape12, etape5, racine, limite=12)
        assert all(limite == 12 for _, _, limite, _ in appels) and rapport["limite_vues"] == 12
    assert sorted(f.name for f in dossier.iterdir()) == [imite["mesure"]["modeles"]]
    assert json.loads((travail / "essai" / imite["mesure"]["rapport"]).read_text()) == rapport
    assert (travail / "essai" / "brut" / DECOUPAGE_PAR_DEFAUT / f"test_{LUE}.json.gz").exists()
    # l'essai ne compte pas : la mesure reste à faire, et elle se fait
    assert pixels_reentraine.rapport_publie(imite, racine) is None
    rapport, _ = mesurer(imite, etape12, etape5, racine)
    assert "limite_vues" not in rapport and pixels_reentraine.rapport_publie(imite, racine) == rapport


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, monkeypatch, capsys):
    assert commande.SOUS_COMMANDES == ("entrainer", "exporter", "mesurer", "relire")
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court : ni taille, ni époques, ni graine
    assert source.count("ap.add_argument(\"--") == 1 and "\"--limite\"" in source and "YOLO_AUTOINSTALL" in source
    assert "temps réel" in commande.__doc__ and commande.__doc__.count("temps réel") == 1
    assert protocole["mesure"]["commande"] == "python scripts/banc_pixels_reentraine.py"
    assert pixels_reentraine.PROTOCOLE == PROTOCOLE
    assert pixels_reentraine.dossier_de_travail().name == protocole["mesure"]["dossier"]
    assert set(commande.LECTURES) == {pixels_reentraine.INCOMPLETE, pixels_reentraine.NON_CONFIRMEE, pixels_reentraine.CONFIRMEE}
    # hors de l'environnement de Core ML, l'export et la mesure le disent au lieu de mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("exporter", "mesurer"):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    for quoi in ("entrainer", "exporter"):
        with pytest.raises(SystemExit, match="l'entraînement et l'export se font une fois"):
            commande.main([quoi, "--limite", "12"])
    with pytest.raises(SystemExit):
        commande.main(["mesurer_bis"])
    # l'entraînement ne demande pas Core ML : il lance les entraînements du protocole et dit ce qui est fait
    monkeypatch.setattr(pixels_reentraine, "entrainer", lambda p: [
        {"decoupage": PLIS[0], "etat": pixels_reentraine.DEJA_FAIT},
        {"decoupage": DECOUPAGE_PAR_DEFAUT, "etat": pixels_reentraine.FAIT, "duree_min": 31.2}])
    commande.main(["entrainer"])
    assert capsys.readouterr().out.splitlines() == [
        "L'étape 2 à 320 px, découpage par découpage :", f"  {PLIS[0]} : déjà entraînée, rien n'a été refait",
        f"  {DECOUPAGE_PAR_DEFAUT} : entraînée en 31.2 min"]
    # un arrêt de l'entraînement est dit en une ligne
    def arret(p):
        raise pixels_reentraine.Arret("l'environnement n'est pas celui de l'entraînement à 640 px")
    monkeypatch.setattr(pixels_reentraine, "entrainer", arret)
    with pytest.raises(SystemExit, match="Arrêt : l'environnement n'est pas celui de l'entraînement à 640 px."):
        commande.main(["entrainer"])


def test_relire_se_lance_partout_et_dit_la_lecture(imite, etape12, etape5, tmp_path, monkeypatch, capsys):
    racine = tmp_path / "resultats"
    mesurer(imite, etape12, etape5, racine, {(PLIS[1], A_COTE): PERD_UNE_DEFECTUEUSE, **LA_REFERENCE_RATE})
    relire = pixels_reentraine.relire
    monkeypatch.setattr(pixels_reentraine, "relire", lambda p, e12: relire(imite, e12, racine, tmp_path / "rien"))
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert "30 verdicts se refont à partir des détections brutes publiées, et le rapport s'y retrouve" in sortie
    assert "Face à la chaîne 640_640, les découpages réunis :" in sortie
    assert ("  320_320r (la chaîne lue, étape 2 réentraînée, 5 découpages) : pièces défectueuses interceptées 5 sur 5 "
            "(référence : 4), perdues 0, gagnées 1; pièces conformes acceptées 5 sur 5 (référence : 4), perdues 0, "
            "rétablies 1") in sortie
    assert ("  320_320 (montrée à côté, sans réentraînement, 5 découpages) : pièces défectueuses interceptées 4 sur 5 "
            "(référence : 4), perdues 1, gagnées 1") in sortie
    assert sortie.strip().endswith("Lecture de l'étape, selon la grille fixée avant la mesure (chaîne 320_320r, face à "
                                   "640_640) : confirmée")
    (racine / imite["mesure"]["dossier"] / imite["mesure"]["rapport"]).rename(racine / "ailleurs.json")
    with pytest.raises(SystemExit, match="Arrêt : la mesure n'est pas faite"):
        commande.main(["relire"])


# ------------------------------------------------------------------ les pages

def mesures_des_pages(racine):
    """Des mesures où les pages ne trouvent que ce que le test y dépose."""
    return Mesures(resultats=racine / "resultats")


def test_avant_la_mesure_les_pages_disent_a_mesurer(protocole, tmp_path):
    mesures = mesures_des_pages(tmp_path)
    texte = pages.bloc_journal(mesures, "pixels_reentraine")
    assert texte.startswith("*À mesurer : ce que la chaîne à 320 px perd ou garde face à la chaîne à 640 px, quand son "
                            "étape 2 est réentraînée à 320 px")
    assert "« entrainer » puis « exporter » d'abord" in texte
    assert texte.endswith(f"`{protocole['mesure']['commande']} mesurer`") and "pixels_reentraine" in SECTIONS_JOURNAL
    # la fiche du README : ni figure ni chiffre tant que la mesure n'est pas faite
    assert pages._av_pixels_reentraine(mesures) is None and 14 in FAITS_AVANCEES
    fiche = pages.bloc_avancees(mesures, "etape14")
    assert fiche.startswith("*À mesurer : la chaîne à 320 px face à la chaîne à 640 px, avec son étape 2 réentraînée à "
                            "320 px.*")
    assert fiche.endswith("`python scripts/banc_pixels_reentraine.py mesurer`")
    # la provenance : l'entraînement de chaque découpage, la fiche des modèles, le rapport et les détections brutes
    provenance = pages.bloc_provenance(mesures)
    commande_ = "python scripts/banc_pixels_reentraine.py"
    for decoupage in DECOUPAGES:
        assert (f"| `resultats/{decoupage}/entrainement_etape2_type_320.json` | `{commande_} entrainer` | à mesurer |"
                in provenance)
    dossier = f"resultats/{protocole['mesure']['dossier']}"
    assert f"| `{dossier}/modeles.json` | `{commande_} exporter` | à mesurer |" in provenance
    assert f"| `{dossier}/rapport.json` | `{commande_} mesurer` | à mesurer |" in provenance
    assert f"| `{dossier}/brut/` | `{commande_} mesurer` | à mesurer |" in provenance


def mesurer_pour_les_pages(imite, etape12, etape5, racine, monkeypatch, autrement=None, echecs=(), entraines=DECOUPAGES):
    """Une mesure d'imitation telle que les pages la liront : les recettes publiées, les entraînements à 320 px et le
    rapport, tous sous la même racine."""
    resultats = publier_les_recettes(racine / "resultats")
    for decoupage in entraines:
        faux_entrainement(imite, resultats, racine / "poids", decoupage,
                          validation={"map50": 0.95123, "map50_95": 0.5}, test={"map50": 0.5, "map50_95": 0.25})
    appels, mesurer_chaine = faux_banc(imite, autrement, echecs)
    preparer(imite, resultats)
    rapport = pixels_reentraine.mesurer(
        imite, etape12, etape5, racine=resultats, travail=racine / "travail", mesurer_chaine=mesurer_chaine,
        verifier=lambda *a: chemins_d_imitation(), racine_publiee=resultats)
    monkeypatch.setattr(pages.pixels_reentraine, "charger_protocoles", lambda: (imite, etape12, etape5))
    return rapport, mesures_des_pages(racine)


SANS_PERTE = ("aucune n'est perdue; 5 sur 5 jugements de passages conformes acceptés, contre 5 : aucun n'est perdu.")


@pytest.mark.parametrize("autrement, echecs, phrases, lecture", [
    ({}, (), ("Avec l'étape 2 réentraînée à 320 px : 5 sur 5 jugements de passages défectueux interceptés, contre 5 pour "
              "la référence : " + SANS_PERTE,
              "Sans réentraînement, les mêmes poids servis à 320 px : 5 sur 5 jugements de passages défectueux "
              "interceptés, contre 5 pour la référence : " + SANS_PERTE),
     "chaîne à 320 px réentraînée confirmée"),
    # la chaîne non réentraînée perd une pièce, la chaîne réentraînée n'en perd pas : les deux sont écrites côte à côte
    ({(PLIS[1], A_COTE): PERD_UNE_DEFECTUEUSE}, (),
     ("Avec l'étape 2 réentraînée à 320 px : 5 sur 5 jugements de passages défectueux interceptés, contre 5 pour la "
      "référence : aucune n'est perdue;",
      "Sans réentraînement, les mêmes poids servis à 320 px : 4 sur 5 jugements de passages défectueux interceptés, "
      "contre 5 pour la référence : 1 est perdue;",
      "Passage par passage : pièce défectueuse perdue (pli 1, pièce 2, vis manquante, condition « convoyeur 1,55 fois "
      "plus rapide ») : score de 0,80 pour un seuil de 0,45 à 640 px, de 0,30 pour un seuil de 0,45 ici."),
     "chaîne à 320 px réentraînée confirmée"),
    # la chaîne réentraînée perd une pièce défectueuse dans le découpage principal : non confirmée, sans adoucir
    ({(DECOUPAGE_PAR_DEFAUT, LUE): PERD_UNE_DEFECTUEUSE}, (),
     ("Avec l'étape 2 réentraînée à 320 px : 4 sur 5 jugements de passages défectueux interceptés, contre 5 pour la "
      "référence : 1 est perdue;",
      "Passage par passage : pièce défectueuse perdue (découpage principal, pièce 2, vis manquante, condition "
      "« convoyeur 1,55 fois plus rapide ») : score de 0,80 pour un seuil de 0,45 à 640 px, de 0,30 pour un seuil de "
      "0,45 ici."), "chaîne à 320 px réentraînée non confirmée"),
    ({(PLIS[3], LUE): PERD_UNE_CONFORME, (PLIS[2], LUE): PERD_UNE_CONFORME}, (),
     ("3 sur 5 jugements de passages conformes acceptés, contre 5 : 2 sont perdus.",
      "pièce conforme perdue (pli 3, condition « volet fermé (peu de lumière) ») : score de 0,10 pour un seuil de 0,45 à "
      "640 px, de 0,60 pour un seuil de 0,45 ici"), "chaîne à 320 px réentraînée non confirmée"),
    (LA_REFERENCE_RATE, (),
     ("Avec l'étape 2 réentraînée à 320 px : 5 sur 5 jugements de passages défectueux interceptés, contre 4 pour la "
      "référence : aucune n'est perdue, 1 de plus est interceptée; 5 sur 5 jugements de passages conformes acceptés, "
      "contre 4 : aucun n'est perdu, 1 de plus est accepté.",
      "pièce défectueuse gagnée (pli 0, pièce 2, vis manquante, condition « convoyeur 1,55 fois plus rapide »)",
      "pièce conforme rétablie (pli 2, condition « volet fermé (peu de lumière) »)"),
     "chaîne à 320 px réentraînée confirmée"),
    ({}, {(PLIS[2], LUE)}, ("La mesure est incomplète : pli 2, 320 px, 320 px réentraînée, échec. Aucune autre lecture "
                            "n'est donnée.",), "incomplète")])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(imite, etape12, etape5, tmp_path, monkeypatch, autrement, echecs, phrases,
                                                  lecture):
    _, mesures = mesurer_pour_les_pages(imite, etape12, etape5, tmp_path, monkeypatch, autrement, echecs)
    texte = pages.bloc_journal(mesures, "pixels_reentraine")
    assert texte.startswith("**Vérifier.** Sur ")
    assert ", avec Core ML INT8, dans 5 découpages, les 4 plis officiels puis le découpage principal." in texte
    assert ("L'étape 2 de chaque découpage est réentraînée à 320 px, avec la recette que ce découpage a publiée à 640 px; "
            "l'étape 1 n'est pas réentraînée.") in texte
    for phrase in phrases:
        assert phrase in texte, phrase
    assert texte.endswith(f"Lecture, selon la grille fixée avant la mesure : {lecture}.")
    assert "temps réel" not in texte
    # un tableau : une ligne par découpage et par chaîne, la chaîne lue en gras, la chaîne non réentraînée à côté
    lignes = [ligne for ligne in texte.splitlines() if ligne.startswith(("| pli ", "| découpage principal | "))]
    verdicts = [ligne for ligne in lignes if " px, " in ligne]
    assert len(verdicts) == 15 and sum("**320 px, 320 px réentraînée**" in ligne for ligne in verdicts) == 5
    assert sum("| 320 px, 320 px |" in ligne for ligne in verdicts) == 5
    assert "| pli 0 | 640 px, 640 px | 0,45 | " in texte and "| découpage principal | 640 px, 640 px | 0,45 | " in texte
    assert "une indication, dont la grille ne lit rien" in texte
    # un second tableau : ce que chaque entraînement a publié, à 640 px puis à 320 px, découpage par découpage
    entrainements = [ligne for ligne in lignes if ligne not in verdicts]
    assert len(entrainements) == 10
    publiee = recette_publiee(imite, DECOUPAGE_PAR_DEFAUT)
    assert (f"| découpage principal | 640 px | 80 sur 80 | {fr(publiee['duree_min'])} | "
            f"{fr(publiee['validation']['map50'], 3)} / {fr(publiee['validation']['map50_95'], 3)} | "
            f"{fr(publiee['test']['map50'], 3)} / {fr(publiee['test']['map50_95'], 3)} |") in texte
    assert "| découpage principal | 320 px | 80 sur 80 | 20,5 | 0,951 / 0,500 | 0,500 / 0,250 |" in texte
    assert "| pli 3 | 320 px | 40 sur 40 | 20,5 | 0,951 / 0,500 | 0,500 / 0,250 |" in texte
    assert "ce ne sont pas des verdicts de pièce, et la grille n'en lit rien" in texte
    faits = pages._av_pixels_reentraine(mesures)
    if lecture == "incomplète":
        assert "| pli 2 | **320 px, 320 px réentraînée** | échec | — | — | — | — | — | — |" in texte
        assert "Relue" not in texte and "Sans réentraînement" not in texte
        assert faits is None and pages.bloc_avancees(mesures, "etape14").startswith("*À mesurer")
        return
    assert "Relue sur les mêmes détections avec la règle de la version 2 de la chaîne, avec l'étape 2 réentraînée : " in texte
    # la fiche du README dit la même lecture, et ce qui est perdu n'y est pas adouci
    assert faits["lecture"] == lecture and (faits["decoupages"], faits["plis"]) == (5, 4) and faits["nom"] == "Core ML INT8"
    assert (faits["taille"], faits["taille_reference"]) == (320, 640)
    assert (faits["defectueuses_jugees"], faits["conformes_jugees"]) == (5, 5)
    # le jeu d'imitation n'a qu'un passage défectueux et un passage conforme, jugés dans chaque découpage
    assert (faits["passages_defectueux"], faits["passages_conformes"]) == (1, 1)
    fiche = pages._av_texte_14(json.loads(json.dumps(faits)))
    assert fiche.startswith("**Mesuré**, dans 5 découpages, les 4 plis officiels et le découpage principal, avec Core ML "
                            "INT8 : l'étape 2 y est réentraînée à 320 px, avec la recette de 640 px.")

    def perdus(chaine, reglage):
        return sum(r == reglage for (_, c), r in autrement.items() if c == chaine)
    for qui, chaine in (("reentrainee", LUE), ("sans", A_COTE)):
        assert faits[qui]["defectueuses_perdues"] == perdus(chaine, PERD_UNE_DEFECTUEUSE)
        assert faits[qui]["conformes_perdues"] == perdus(chaine, PERD_UNE_CONFORME)
    for chaine, comment in ((A_COTE, "sans réentraînement"), (LUE, "avec l'étape 2 réentraînée")):
        defectueuses = 5 - perdus(chaine, PERD_UNE_DEFECTUEUSE)
        conformes = 5 - perdus(chaine, PERD_UNE_CONFORME)
        assert (f"{defectueuses} fois {comment} "
                f"({['aucune perdue', '1 perdue'][perdus(chaine, PERD_UNE_DEFECTUEUSE)]})") in fiche
        assert (f"{conformes} fois {comment} "
                f"({['aucun perdu', '1 perdu', '2 perdus'][perdus(chaine, PERD_UNE_CONFORME)]})") in fiche
    assert faits["etat"] == (pages.BON if lecture.endswith("réentraînée confirmée") else pages.CRITIQUE)
    assert f"**{lecture}**" in pages.bloc_avancees(mesures, "etape14")


def test_la_chaine_non_reentrainee_ne_se_met_a_cote_que_si_elle_est_jugee_partout(imite, etape12, etape5, tmp_path,
                                                                                 monkeypatch):
    # la chaîne montrée à côté échoue dans un pli : la lecture ne change pas, mais ses comptes ne portent plus sur les
    # mêmes découpages, et la fiche ne les met pas à côté de ceux de la chaîne lue
    _, mesures = mesurer_pour_les_pages(imite, etape12, etape5, tmp_path, monkeypatch, echecs={(PLIS[0], A_COTE)})
    faits = json.loads(json.dumps(pages._av_pixels_reentraine(mesures)))
    assert faits["sans"] is None and faits["lecture"] == "chaîne à 320 px réentraînée confirmée"
    fiche = pages._av_texte_14(faits)
    assert "sans réentraînement" not in fiche and "à 320 px, 5 fois avec l'étape 2 réentraînée (aucune perdue)." in fiche
    texte = pages.bloc_journal(mesures, "pixels_reentraine")
    assert "| pli 0 | 320 px, 320 px | échec | — | — | — | — | — | — |" in texte
    assert "Sans réentraînement, les mêmes poids servis à 320 px : 4 sur 4 jugements de passages défectueux" in texte
    from scripts import tracer_journal
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape14"](faits, theme).enregistrer(tmp_path, "etape14", theme)
        assert fichier.stat().st_size > 10_000


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(imite, etape12, etape5, tmp_path, monkeypatch):
    from scripts import tracer_journal
    _, mesures = mesurer_pour_les_pages(imite, etape12, etape5, tmp_path, monkeypatch,
                                        {(PLIS[1], A_COTE): PERD_UNE_DEFECTUEUSE, **LA_REFERENCE_RATE})
    faits = json.loads(json.dumps(pages._av_pixels_reentraine(mesures)))
    assert faits["reference"] == {"defectueuses": 4, "conformes": 4}
    assert faits["sans"] == {"defectueuses": 4, "conformes": 5, "defectueuses_perdues": 1, "conformes_perdues": 0,
                             "defectueuses_gagnees": 1, "conformes_retablies": 1}
    assert faits["reentrainee"] == {"defectueuses": 5, "conformes": 5, "defectueuses_perdues": 0, "conformes_perdues": 0,
                                    "defectueuses_gagnees": 1, "conformes_retablies": 1}
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape14"](faits, theme).enregistrer(tmp_path, "etape14", theme)
        assert fichier.stat().st_size > 10_000
    assert pages.TITRES_AVANCEES[14] == "Le détecteur réentraîné à 320 px" and 14 in pages.GRILLE_AVANT_LA_MESURE
    assert set(tracer_journal.FIGURES) == {"bilan", *(f"etape{numero}" for numero in FAITS_AVANCEES)}
    # les mots de la figure et de la fiche pour ce qui est perdu : jamais adoucis
    assert [pages._reentraine_perdues(n) for n in (0, 1, 2)] == ["aucune perdue", "1 perdue", "2 perdues"]
    assert [pages._reentraine_perdues(n, feminin=False) for n in (0, 1, 3)] == ["aucun perdu", "1 perdu", "3 perdus"]


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape13):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count("<!-- debut:journal pixels_reentraine -->") == 1 and f"(../configs/{PROTOCOLE.name})" in journal
    dossier = pixels_reentraine.dossier_des_mesures(protocole)
    mesuree = (dossier / mesure["rapport"]).exists()
    suite = journal[journal.index("## La suite"):]
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal pixels_reentraine -->" in suite) == (not mesuree) == (14 not in ETAPES_JOURNAL)
    if not mesuree:
        assert "L'étape 14 est déclarée" in suite and "*À mesurer : ce que la chaîne à 320 px perd ou garde" in suite
        assert f"`{mesure['commande']} mesurer`" in suite
        # ce qui est fixé et connu d'avance est écrit avant la mesure : ce qui change, où la chaîne est jugée, la
        # grille, ses limites
        for phrase in ("L'étape 14 réentraîne l'étape 2 à 320 px, et rien d'autre ne change",
                       "la recette que chaque découpage a publiée à 640 px",
                       "Aucun réglage n'est cherché pour 320 px", "L'étape 1 n'est pas réentraînée",
                       "dans cinq découpages, les 4 plis officiels puis le découpage principal",
                       "la chaîne à 320 px de l'étape 13, sans réentraînement, montrée à côté",
                       "Pour une seule pièce perdue dans un seul découpage, la chaîne est dite non confirmée",
                       "ce n'est pas une confirmation sur des pièces nouvelles",
                       "Chaque découpage n'a qu'un entraînement à 320 px, d'une seule graine",
                       "c'est noté plutôt que corrigé", "une indication, pas une mesure de latence",
                       "Les poids des plis et les poids réentraînés ne sont pas publiés",
                       "la chaîne publiée garde 640 px et le tableau ne change pas dans cette étape",
                       "l'adopter serait une autre étape, déclarée à son tour", "seront écrits côte à côte"):
            assert phrase in suite, phrase
        # ce que « La suite » rappelle de l'étape 13 se retrouve dans son rapport publié
        r13 = json.loads((RESULTATS / protocole["etape_13"]["dossier"] / etape13["mesure"]["rapport"]).read_text())
        b13 = r13["bilan"][r13["chaines"]["lue"]]
        assert r13["lecture"]["etape"] == "non_confirmee" and (b13["defectueuses_perdues"], b13["conformes_perdues"]) == (1, 1)
        assert "n'est pas confirmée dans les plis : elle y perd une pièce défectueuse et un passage conforme" in suite
        autre = r13["bilan"][etape13["chaines"]["a_cote"][0]]
        assert autre["verdicts_identiques"] == autre["passages"] and "la servir à 320 px ne changeait aucun verdict" in suite
        # rien n'est entraîné ni mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
        assert not any(pixels_reentraine.fichier_d_entrainement(protocole, d).exists() for d in DECOUPAGES)
        readme = (RACINE / "README.md").read_text()
        assert "### Étape 14 : le détecteur de défauts réentraîné à 320 px\n" in readme
        assert "*Déclarée le 18 décembre 2026.*" in readme
        fiche = readme.split("### Étape 14 : ")[1].split("Les étapes à venir")[0]
        assert "(docs/amelioration_continue.md#la-suite)" in fiche and "*À mesurer : la chaîne à 320 px face" in fiche
    assert "temps réel" not in suite
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == 2
    assert provenance.count(f"`{mesure['commande']} exporter`") == 1
    assert provenance.count(f"`{mesure['commande']} entrainer`") == len(DECOUPAGES)
    reproduire = (RACINE / "docs" / "reproduire.md").read_text()
    assert f"`{mesure['commande']} relire`" in reproduire and "La sous-commande `entrainer` réentraîne l'étape 2" in reproduire


def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape12):
    mesure, dossier = protocole["mesure"], pixels_reentraine.dossier_des_mesures(protocole)
    if not (dossier / mesure["rapport"]).exists():
        pytest.skip("étape 14 pas encore mesurée")
    rapport, verdicts = pixels_reentraine.relire(protocole, etape12)
    assert verdicts == len(protocole["chaines"]["ordre"]) * sum(protocole["decoupages"]["passages_de_test"])
    assert rapport["lecture"]["etape"] in (pixels_reentraine.CONFIRMEE, pixels_reentraine.NON_CONFIRMEE)
    assert "limite_vues" not in rapport and not rapport["meta"]["code"]["modifie"]
    assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
    # la fiche des modèles : les poids de chaque découpage et ses cinq modèles, ceux que la mesure a chargés
    fiche = json.loads((dossier / mesure["modeles"]).read_text())
    assert list(fiche["decoupages"]) == list(DECOUPAGES) and not fiche["meta"]["code"]["modifie"]
    assert rapport["modeles"] == {d: {cle: {etape: modele["sha256"] for etape, modele in etapes.items()}
                                      for cle, etapes in du_decoupage["modeles"].items()}
                                  for d, du_decoupage in fiche["decoupages"].items()}
    assert len({empreinte for du_decoupage in rapport["modeles"].values() for etapes in du_decoupage.values()
                for empreinte in etapes.values()}) == 25
    # chaque entraînement à 320 px est publié, suit la recette de son découpage, et c'est le fichier que la fiche nomme
    for decoupage in DECOUPAGES:
        fait = pixels_reentraine.verifier_l_entrainement(protocole, decoupage)
        fichier = pixels_reentraine.fichier_d_entrainement(protocole, decoupage)
        reentrainee = fiche["decoupages"][decoupage]["poids"]["etape2_reentrainee"]
        assert reentrainee["entrainement_sha256"] == hashlib.sha256(fichier.read_bytes()).hexdigest()
        assert fait["suffixe"] == protocole["entrainement"]["suffixe"] and not fait["code"]["modifie"]
        assert (fichier.parent / "courbes" / f"{pixels_reentraine.nom_reentraine(protocole)}.csv").exists()
        assert rapport["entrainements"][decoupage]["reentraine"]["date"] == fait["date"]
    # aucun chemin de la machine
    assert "/Users/" not in json.dumps(rapport) and "/Users/" not in json.dumps(fiche)
    # les détections brutes : un fichier par découpage, par chaîne et par partition, rien d'autre
    attendus = {mesure["brut"].format(decoupage=d, partition=partition, chaine=chaine) for d in DECOUPAGES
                for chaine in protocole["chaines"]["ordre"] for partition in protocole["decoupages"]["partitions"]}
    assert {f.relative_to(dossier).as_posix() for f in (dossier / "brut").rglob("*") if f.is_file()} == attendus
    for fichier in attendus:
        with gzip.open(dossier / fichier, "rt", encoding="utf-8") as f:
            meta = json.load(f)["meta"]
        decoupage, nom = fichier.split("/")[1:]
        assert meta["decoupage"] == decoupage and "/Users/" not in json.dumps(meta)
        chaine = nom.removesuffix(".json.gz").split("_", 1)[1]
        assert (meta["tailles"]["etape1"], meta["tailles"]["etape2"]) == pixels.tailles(chaine)


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etape12, etape13,
                                                                                           etape5):
    mesure, dossier = protocole["mesure"], pixels_reentraine.dossier_des_mesures(protocole)
    if not (dossier / mesure["rapport"]).exists():
        pytest.skip("étape 14 pas encore mesurée")
    rapport, fiche = (json.loads((dossier / mesure[nom]).read_text()) for nom in ("rapport", "modeles"))
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    titre = "### Étape 14 : le détecteur de défauts réentraîné à 320 px\n"
    section = journal[journal.index(titre):journal.index("## La suite")]
    suite = journal[journal.index("## La suite"):]
    assert f'<a id="{ETAPES_JOURNAL[14]}" name="{ETAPES_JOURNAL[14]}"></a>\n\n{titre}' in journal
    assert journal.index("### Étape 13 : ") < journal.index(titre) and "*18 décembre 2026*" in section
    planifier, realiser, agir = (section.split(f"**{mot}.**")[1].split("\n\n")[0] for mot in ("Planifier", "Réaliser", "Agir"))
    decoupages, principal = rapport["decoupages"], protocole["decoupages"]["principal"]
    assert list(decoupages) == list(DECOUPAGES)
    bilan, sans = rapport["bilan"][LUE], rapport["bilan"][A_COTE]

    def changes(liste, chaine=LUE, comparaisons="comparaisons"):
        return [(d, passage) for d, juge in decoupages.items() for passage in juge[comparaisons][chaine][liste]]

    def passages(decoupage, chaine):
        return {p["cle"]: p for p in decoupages[decoupage]["chaines"][chaine]["passages"]}

    def seuil(decoupage, chaine):
        return decoupages[decoupage]["chaines"][chaine]["verdicts"]["seuil"]
    # la lecture, et ce qui la fait : une seule pièce défectueuse perdue, aucun passage conforme
    assert rapport["lecture"]["etape"] == pixels_reentraine.NON_CONFIRMEE
    assert agir.startswith(" Chaîne à 320 px réentraînée non confirmée.")
    assert [bilan[nom] for nom in pixels_reentraine.PERDUES] == [1, 0]
    assert "laisse encore passer une pièce défectueuse que la chaîne à 640 px intercepte : une seule suffisait" in agir
    # le passage perdu : celui de l'étape 13, dans le même pli, une marque d'encre
    r13 = json.loads((RESULTATS / protocole["etape_13"]["dossier"] / etape13["mesure"]["rapport"]).read_text())
    lue13 = r13["chaines"]["lue"]
    perdus13 = {liste: [(pli, p["cle"]) for pli, juge in r13["plis"].items() for p in juge["comparaisons"][lue13][liste]]
                for liste in pixels_reentraine.PERDUES}
    (ou, perdue), = changes("defectueuses_perdues")
    assert perdus13["defectueuses_perdues"] == [(ou, perdue["cle"])] and ou in PLIS
    assert perdue["types_defaut"] == ["ink_mark"]
    assert ("C'est le passage que la chaîne non réentraînée perdait déjà à l'étape 13, dans le même pli : une marque d'encre, "
            "le défaut qu'aucun modèle n'a vu à l'entraînement.") in agir
    # sans réentraînement, mesurées de nouveau ici : les deux pertes de l'étape 13; réentraînée, plus aucun passage conforme
    for liste in pixels_reentraine.PERDUES:
        assert [(d, p["cle"]) for d, p in changes(liste, A_COTE)] == perdus13[liste], liste
    assert ("Sans réentraînement, la chaîne à 320 px perd ce passage et un passage conforme, les deux pertes de l'étape 13; "
            "réentraînée, elle ne perd plus aucun passage conforme.") in agir
    (pli_conforme, cle_conforme), = perdus13["conformes_perdues"]
    retrouve = passages(pli_conforme, LUE)[cle_conforme]
    assert "/nominal/" in cle_conforme and retrouve["verdict"] == "OK"
    assert seuil(pli_conforme, LUE) - retrouve["score"] > 0.15
    assert "Celui qu'elle rejetait, filmé en condition nominale, repasse nettement sous le seuil." in agir
    # tous les passages conformes acceptés, dont celui de l'étape 7, que la référence rejette partout où il est jugé
    assert bilan["conformes_acceptees"] == bilan["conformes"] > bilan["conformes_acceptees_reference"]
    retablis = changes("conformes_retablies")
    etape7 = json.loads((RESULTATS / DECOUPAGE_PAR_DEFAUT / "defaut_sur_la_piece" / "confirmation.json").read_text())
    parasites = {p["cle"] for du_pli in etape7["plis"].values() for p in du_pli["conformes_retablies"]}
    assert len(parasites) == 1 and {p["cle"] for _, p in retablis} == parasites
    assert all(p["condition"] == "with_background_objects" for _, p in retablis)
    juges = [d for d in decoupages if parasites <= set(passages(d, REFERENCE))]
    assert juges == [d for d, _ in retablis] and len(juges) == 2
    assert all(passages(d, REFERENCE)[cle]["verdict"] != "OK" for d in juges for cle in parasites)
    assert ("Elle accepte même tous les passages conformes, y compris celui aux objets parasites de l'étape 7, que la "
            "référence rejette dans les deux découpages qui le jugent.") in agir
    # le défaut de chaque passage, lu dans les détections brutes publiées
    types, appris, jamais_vu = {}, {"broken_terminal_slot", "missing_screw"}, {"ink_mark"}
    for d in decoupages:
        with gzip.open(pixels_reentraine.fichier_brut(protocole, dossier, d, "test", REFERENCE), "rt", encoding="utf-8") as f:
            for vue in json.load(f)["vues"]:
                types.setdefault(vue["cle"], set()).update(vue["types_defaut"])
        assert json.loads(fichier_decoupage(d).read_text())["novel_defect_classes_in_test"] == sorted(jamais_vu)
    assert all(t <= appris or t == jamais_vu for cle, t in types.items() if NOK in cle)
    # les deux défauts appris : dans chaque découpage, les trois chaînes interceptent chacun de ces passages
    connus = [p for juge in decoupages.values() for resultat in juge["chaines"].values() for p in resultat["passages"]
              if p["verite"] == "NOK" and types[p["cle"]] <= appris]
    assert len(connus) == 3 * len(DECOUPAGES) * len({p["cle"] for p in connus}) and all(p["verdict"] != "OK" for p in connus)
    assert ("Pour les deux défauts que les modèles ont appris, la fente brisée et la vis manquante, rien ne bouge : dans "
            "chaque découpage, les trois chaînes interceptent chacun de ces passages.") in agir
    # la marque d'encre : trente jugements; un intercepté par la référence, un autre par la chaîne réentraînée, quatre sans
    encre = {chaine: [(d, p) for d in decoupages for p in passages(d, chaine).values() if types.get(p["cle"]) == jamais_vu]
             for chaine in (REFERENCE, A_COTE, LUE)}
    interceptes = {chaine: [(d, p["cle"]) for d, p in liste if p["verdict"] != "OK"] for chaine, liste in encre.items()}
    assert [len(liste) for liste in encre.values()] == [30, 30, 30]
    assert [len(interceptes[chaine]) for chaine in (REFERENCE, LUE, A_COTE)] == [1, 1, 4]
    assert interceptes[REFERENCE] != interceptes[LUE] and interceptes[REFERENCE] == [(ou, perdue["cle"])]
    assert ("Sur les trente jugements de ces passages, la référence en intercepte un seul, la chaîne réentraînée un seul "
            "aussi, qui n'est pas le même, et la chaîne non réentraînée quatre.") in agir
    # le passage perdu, jugé par les cinq modèles à 640 px : un seul le note au-dessus de son seuil
    au_dessus = [d for d in decoupages if passages(d, REFERENCE)[perdue["cle"]]["score"] >= seuil(d, REFERENCE)]
    assert au_dessus == [ou] and len(decoupages) - len(au_dessus) == 4
    assert ("Le passage perdu est justement le seul que la référence intercepte : le modèle à 640 px d'un pli le note "
            "au-dessus de son seuil, et ceux des quatre autres découpages notent ce même passage sous le leur.") in agir
    assert "on ne peut pas compter dessus, à 640 px pas plus qu'à 320 px" in agir
    # sans réentraînement, l'étape 2 note plus haut les marques d'encre et les passages conformes; réentraînée, non
    paires = {"encre": [], "conformes": []}
    for d in decoupages:
        a, b, c = (passages(d, chaine) for chaine in (REFERENCE, A_COTE, LUE))
        for cle in a:
            nom = "encre" if types.get(cle) == jamais_vu else "conformes" if a[cle]["verite"] == "OK" else None
            if nom:
                paires[nom].append((a[cle]["score"], b[cle]["score"], c[cle]["score"]))
    assert len(paires["conformes"]) == bilan["conformes"]
    for liste in paires.values():
        assert sum(sans_r > ref for ref, sans_r, _ in liste) > 0.7 * len(liste)        # ce que l'étape 13 relevait
        assert sum(avec < sans_r for _, sans_r, avec in liste) > 0.7 * len(liste)      # et que le réentraînement défait
    gagnees_sans = changes("defectueuses_gagnees", A_COTE)
    assert len(gagnees_sans) == 4 and all(p["types_defaut"] == ["ink_mark"] for _, p in gagnees_sans)
    assert all(passages(d, LUE)[p["cle"]]["verdict"] == "OK" for d, p in gagnees_sans)
    assert ("L'étape 13 relevait qu'à 320 px, sans réentraînement, l'étape 2 note plus haut les marques d'encre et les "
            "passages conformes. Réentraînée, elle ne le fait plus : pour la plupart de ces passages, son score retombe "
            "sous celui de la chaîne non réentraînée, et les quatre marques d'encre que celle-ci interceptait en plus ne le "
            "sont plus.") in agir
    assert "Des deux pertes de l'étape 13, le réentraînement en efface donc une et laisse l'autre." in agir
    # avec la règle de la version 2 : le même passage perdu, et tous les passages conformes acceptés par les deux chaînes
    cle_v2 = f"comparaisons_version_{protocole['a_cote']['version_de_la_chaine']}"
    for liste in pixels_reentraine.PERDUES:
        assert [(d, p["cle"]) for d, p in changes(liste, LUE, cle_v2)] == [(d, p["cle"]) for d, p in changes(liste)]
    v2 = rapport[f"bilan_version_{protocole['a_cote']['version_de_la_chaine']}"][LUE]
    assert v2["conformes_acceptees"] == v2["conformes_acceptees_reference"] == v2["conformes"]
    assert ("Relue avec la règle de la version 2 de la chaîne, la chaîne réentraînée perd le même passage, et les deux "
            "chaînes acceptent alors tous les passages conformes.") in agir
    # ce que chaque entraînement a mesuré : sur le test, une précision moyenne un peu plus basse à 320 px
    entrainements = rapport["entrainements"]
    for d in DECOUPAGES:
        a_640, a_320 = entrainements[d]["recette"]["test"], entrainements[d]["reentraine"]["test"]
        for mesure_ in ("map50", "map50_95"):
            assert 0 < a_640[mesure_] - a_320[mesure_] < 0.07, (d, mesure_)
    assert ("sur le test de chaque découpage, la précision moyenne du modèle entraîné à 320 px est un peu plus basse que "
            "celle du modèle entraîné à 640 px, sans qu'aucun verdict sur un défaut appris en change") in agir
    # la durée par image : une indication, moins de la moitié à la médiane, réentraînée ou non
    for d, juge in decoupages.items():
        durees = {chaine: juge["chaines"][chaine]["duree_par_image"]["mediane"] for chaine in (REFERENCE, A_COTE, LUE)}
        assert max(durees[A_COTE], durees[LUE]) < durees[REFERENCE] / 2, d
    assert ("reste une indication : à la médiane, la chaîne à 320 px y met moins de la moitié du temps de la chaîne à "
            "640 px, réentraînée ou non") in agir
    # ce qui suit, comme le protocole le fixait : rien n'est proposé, le tableau ne change pas
    assert "la chaîne à 320 px n'est pas proposée" in agir and "le tableau du journal ne change pas" in agir
    tableau = journal.split("<!-- debut:journal tableau -->")[1].split("<!-- fin:journal -->")[0]
    assert "étape 14" not in tableau and ETAPES_JOURNAL[14] not in tableau
    for phrase in ("ni avec une étape 2 réentraînée à 320 px",
                   "elle ne perd plus de passage conforme, mais elle perd encore une marque d'encre",
                   "ce qu'une autre graine changerait à ce passage, à 320 px comme à 640 px, n'a pas été mesuré"):
        assert phrase in suite, phrase
    # le déclenchement décalé des caméras sort des pistes : le protocole de l'étape 11 le disait simulé, mêmes images
    flux = tomllib.loads((RACINE / "configs" / "latence_flux.toml").read_text(encoding="utf-8"))
    assert "décalage simulé, mêmes images" in flux["arrivees"]["decalee"]
    assert "au même instant, comme celles du jeu de données" in flux["arrivees"]["simultanee"]
    assert ("Le déclenchement décalé des caméras, que le contrôle de l'étape 11 simulait en décalant des images "
            "enregistrées, n'est plus retenu comme piste : les trois caméras regardent la même pièce au même instant, "
            "et la chaîne se mesure dans ces conditions.") in suite
    # la piste du lot avec Core ML, que l'étape 11 laissait ouverte, reste écrite : ouverte, puis mesurée à l'étape 15
    assert "un traitement par lots avec Core ML" in suite
    # ce que l'étape ne dit pas
    for phrase in ("les passages défectueux sont ceux du test, les mêmes dans les cinq découpages",
                   "chaque découpage n'a qu'un entraînement à 320 px, d'une seule graine",
                   "rien ne dit ce qu'une autre graine changerait au passage perdu",
                   "La mesure vaut pour Core ML INT8 sur cette machine."):
        assert phrase in agir, phrase
    assert len({e["reentraine"]["graine"] for e in entrainements.values()}) == 1
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert agir.count("temps réel") == 1 and agir.rstrip().endswith("La chaîne n'est pas présentée comme temps réel.")
    assert "temps réel" not in planifier + realiser + suite
    # « Planifier » reprend ce que le protocole fixait avant la mesure
    for phrase in ("la taille est le seul réglage qui bouge", "Aucun réglage n'est cherché pour 320 px",
                   "L'étape 1 n'est pas réentraînée", "celle que la grille lit",
                   "une seule pièce perdue dans un seul découpage suffit à dire la chaîne non confirmée",
                   "ce n'est pas une confirmation sur des pièces nouvelles", "une indication, pas une mesure de latence",
                   f"(../configs/{PROTOCOLE.name})"):
        assert phrase in planifier, phrase
    # « Réaliser » : les entraînements, les vingt-cinq modèles, la mesure faite avec le code publié avant elle
    code = rapport["meta"]["code"]
    assert not code["modifie"] and fiche["meta"]["code"] == code
    faits = {d: entrainements[d]["reentraine"] for d in DECOUPAGES}
    fichiers = {d: json.loads(pixels_reentraine.fichier_d_entrainement(protocole, d).read_text()) for d in DECOUPAGES}
    assert all(f["code"] == code and f["taille"] == protocole["entrainement"]["taille"] for f in fichiers.values())
    assert all(faits[pli]["epoques_faites"] == faits[pli]["epoques_demandees"] for pli in PLIS)
    assert faits[principal]["epoques_faites"] < faits[principal]["epoques_demandees"]
    assert faits[principal]["epoques_demandees"] - faits[principal]["epoques_faites"] < faits[principal]["patience"]
    recette_principale = entrainements[principal]["recette"]
    assert recette_principale["epoques_faites"] == recette_principale["epoques_demandees"]
    assert ("Les quatre plis sont allés au bout de leurs époques; l'entraînement du découpage principal s'est arrêté avant "
            "la dernière, la patience de la recette écoulée, alors que celui de 640 px était allé au bout") in realiser
    assert f"[`{code['commit'][:7]}`]" in section.split("Commits : ")[1]
    empreintes = {modele["sha256"] for du_decoupage in fiche["decoupages"].values()
                  for etapes in du_decoupage["modeles"].values() for modele in etapes.values()}
    assert len(empreintes) == 25 and "vingt-cinq fichiers en tout" in realiser
    du_principal = fiche["decoupages"][principal]["poids"]
    assert all(du_principal[etape]["version_publiee"] is None for etape in pixels_reentraine.ETAPES)
    assert ("la fiche note que leur empreinte n'est pas celle des fichiers de la version publiée") in realiser
    assert 15 * 60 < rapport["meta"]["duree_s"] < 20 * 60 and "elle a duré un peu plus d'un quart d'heure" in realiser
    assert all("echec" not in resultat for juge in decoupages.values() for resultat in juge["chaines"].values())
    assert "n'a pas été interrompue, et aucune chaîne n'a échoué" in realiser
    accord = [juge["reference_et_evaluation_publiee"] for juge in decoupages.values()]
    assert all(a["verdicts_identiques"] == a["passages"] and not a["differents"] for a in accord)
    assert "rend pour chaque passage le verdict que son découpage avait publié à l'étape 0 avec PyTorch" in realiser
    assert "`python scripts/banc_pixels_reentraine.py relire`" in realiser
    # la fiche du README : le titre du journal, sa date, sa décision et le lien vers la section
    readme = (RACINE / "README.md").read_text()
    carte = readme.split(titre)[1].split("Les étapes à venir")[0].split("\n### ")[0]      # la fiche, sans la suivante
    assert carte.startswith("\n*18 décembre 2026.* **La question.**") and "Déclarée" not in carte
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[14]})" in carte and "#la-suite" not in carte
    assert "**chaîne à 320 px réentraînée non confirmée**" in carte
    for phrase in ("La chaîne à 320 px n'est pas proposée : la chaîne publiée garde 640 px.",
                   "Le réentraînement efface une des deux pertes, le passage conforme, et laisse l'autre : une marque "
                   "d'encre, jamais vue à l'entraînement.", "Les défauts appris restent tous interceptés."):
        assert phrase in carte, phrase
