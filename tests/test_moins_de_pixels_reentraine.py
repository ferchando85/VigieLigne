"""Étape 14 du journal : le détecteur de défauts réentraîné à 320 px (configs/moins_de_pixels_reentraine.toml).

Le protocole est écrit avant la commande qui entraîne et qui mesure : ces tests vérifient qu'il se tient, qu'il ne
redéfinit rien de ce que fixent les étapes 5, 12 et 13, et que ce qu'il dit connu d'avance se retrouve dans les
fichiers déjà publiés.
"""
import json
import re
import tomllib

import pytest

from inspection.chaine import VERSIONS
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, JEU_ETAPE2, RACINE, RESULTATS, fichier_decoupage
from scripts.agreger_plis import PLIS
from scripts.entrainer import REGLAGES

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
