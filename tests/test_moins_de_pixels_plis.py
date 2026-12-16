"""Étape 13 du journal : la chaîne à 320 px dans les plis (configs/moins_de_pixels_plis.toml).

Le protocole est écrit avant la commande qui mesure : ces tests vérifient qu'il se tient, qu'il ne redéfinit rien de
ce que fixent les étapes 5 et 12, et que ce qu'il dit connu d'avance se retrouve dans les fichiers déjà publiés. Puis
ils font tourner la commande avec des détections d'imitation : l'export, l'ordre de la mesure, chaque lecture de la
grille, la relecture, et ce que les pages en écrivent.
"""
import copy
import gzip
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

from inspection import pixels, pixels_plis
from inspection.chaine import VERSIONS
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, RACINE, RESULTATS, fichier_decoupage
from scripts import banc_pixels_plis as commande
from scripts import remplir_readme as pages
from scripts.agreger_plis import PLIS
from scripts.remplir_readme import ETAPES_JOURNAL, FAITS_AVANCEES, SECTIONS_JOURNAL, Mesures
from tests.imitation import PASSAGES, vue_brute, vues_brutes

PROTOCOLE = RACINE / "configs" / "moins_de_pixels_plis.toml"
NOK, OK = "/NOK/", "/OK/"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape12(protocole):
    """Le protocole de l'étape 12, que celui-ci lit sans rien en redéfinir."""
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_12"]["protocole"]).read_text())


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


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_5_et_12(protocole, etape12, etape5):
    assert set(protocole) == {"mesure", "etape_12", "plis", "chaines", "a_cote", "lecture"}
    assert protocole["mesure"]["etape_du_journal"] == 13
    # ni moteur, ni export, ni forme, ni taille, ni budget : tout se lit dans les protocoles des étapes 12 et 5
    assert {section: set(reglages) for section, reglages in protocole.items()} == {
        "mesure": {"nom", "etape_du_journal", "commande", "dossier", "modeles", "rapport", "brut"},
        "etape_12": {"protocole", "dossier"},
        "plis": {"noms", "bilan_publie", "evaluation_publiee", "dossier_des_modeles", "partitions", "passages_de_test",
                 "passes"},
        "chaines": {"ordre", "reference", "lue", "a_cote"}, "a_cote": {"version_de_la_chaine"},
        "lecture": {"sur", "defectueuse_perdue", "conforme_perdue", "incomplete", "non_confirmee", "confirmee"}}
    assert etape12["etape_5"]["variante"] == "int8" and etape5["moteur"]["nom"] == "coreml"
    # tout s'écrit dans un dossier à part : ni celui des plis de l'étape 0, ni celui de l'étape 12
    dossier = protocole["mesure"]["dossier"]
    assert dossier not in PLIS and dossier != etape12["mesure"]["dossier"] and dossier != DECOUPAGE_PAR_DEFAUT
    assert protocole["etape_12"]["dossier"] == etape12["mesure"]["dossier"]
    assert protocole["mesure"]["brut"].count("{") == 3 and "{pli}" in protocole["mesure"]["brut"]


def test_trois_chaines_de_l_etape_12_et_les_quatre_plis_officiels(protocole, etape12, etape5):
    chaines, e12 = protocole["chaines"], etape12["chaines"]
    assert set(chaines["ordre"]) <= set(e12["noms"]) and len(set(chaines["ordre"])) == 3
    assert chaines["reference"] == e12["reference"] == chaines["ordre"][0]
    # la chaîne lue est la plus légère de l'étape 12; celle que sa grille lisait est montrée à côté
    plus_petite = min(etape12["pixels"]["tailles"])
    assert chaines["lue"] == f"{plus_petite}_{plus_petite}" == chaines["ordre"][-1]
    assert chaines["a_cote"] == [etape12["lecture"]["chaine"]]
    assert set(chaines["ordre"]) == {chaines["reference"], chaines["lue"], *chaines["a_cote"]}
    assert chaines["lue"] != etape12["lecture"]["chaine"] and chaines["lue"] in e12["flux"]
    # les 4 plis officiels, ceux de l'étape 0, avec leurs passages de test
    plis = protocole["plis"]
    assert plis["noms"] == list(PLIS) and plis["partitions"] == etape12["repetitions"]["partitions"]
    assert plis["passages_de_test"] == [len(passages(pli)["test"]) for pli in PLIS]
    assert plis["passes"] == 1
    assert all((RESULTATS / pli / plis["evaluation_publiee"]).exists() for pli in PLIS)
    assert (RESULTATS / plis["bilan_publie"]).exists()
    # à côté : la règle de la version 2 de la chaîne, telle qu'elle est dans le code
    assert protocole["a_cote"]["version_de_la_chaine"] in VERSIONS and VERSIONS[protocole["a_cote"]["version_de_la_chaine"]]


def test_la_grille_est_fixee_d_avance(protocole):
    lecture = protocole["lecture"]
    assert set(lecture) == {"sur", "defectueuse_perdue", "conforme_perdue", "incomplete", "non_confirmee", "confirmee"}
    texte = a_plat(PROTOCOLE.read_text())
    for phrase in ("« Incomplète » : une des deux chaînes comparées n'a pas rendu ses verdicts dans un pli au moins",
                   "« Non confirmée » : au moins une pièce perdue, défectueuse ou conforme, dans un pli au moins",
                   "« Confirmée » : aucune pièce perdue, ni défectueuse ni conforme, dans aucun des 4 plis",
                   "interceptées par la référence (verdict autre que OK), acceptées par la chaîne lue",
                   "acceptées par la référence, et qui ne le sont plus avec la chaîne lue",
                   "Les pièces gagnées et rétablies ne comptent pas dans la lecture"):
        assert phrase in texte, phrase
    assert all(lecture[cle] in texte for cle in ("incomplete", "non_confirmee", "confirmee"))


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_fichiers_publies(protocole, etape12, etape5):
    texte = a_plat(PROTOCOLE.read_text())
    chaines = protocole["chaines"]
    reference, lue = chaines["reference"], chaines["lue"]
    principal = RESULTATS / etape5["mesure"]["decoupage"]
    assert etape5["mesure"]["decoupage"] == DECOUPAGE_PAR_DEFAUT
    assert f"(resultats/{DECOUPAGE_PAR_DEFAUT}/{protocole['etape_12']['dossier']}/)" in texte
    # a) l'étape 12, sur le test du découpage principal : les comptes des deux chaînes, aux 5 répétitions
    dossier = principal / protocole["etape_12"]["dossier"]
    s12 = json.loads((dossier / etape12["mesure"]["synthese"]).read_text())
    ref12, lue12 = s12["chaines"][reference], s12["chaines"][lue]
    assert set(lue12["nok_detectees"]) == {16} and set(lue12["ok_acceptees"]) == {5} and set(lue12["nok"]) == {20}
    assert set(ref12["nok_detectees"]) == {14} and set(ref12["ok_acceptees"]) == {4} and set(lue12["ok"]) == {5}
    assert (f"« {lue} » intercepte 16 des 20 pièces défectueuses et accepte 5 des 5 pièces conformes; la chaîne "
            f"« {reference} », 14 et 4") in texte
    assert s12["passages_de_test"] == 25 and set(lue12["verdicts_identiques"]) == {22}
    assert "pour 3 des 25 passages du test" in texte and "Les 3 verdicts qui changent vont tous vers le verdict attendu" in texte
    assert lue12["lecture"] == "verdicts_changes" and s12["lecture"]["chaine"] == chaines["a_cote"][0]
    # les passages qui changent, relus dans le détail de chacune des 5 répétitions : scores et seuil, à 0,01 près
    evaluation = json.loads((principal / "evaluation.json").read_text())
    types = {p["cle"]: p for p in evaluation["passages_test"]}
    for numero in range(1, etape12["repetitions"]["nombre"] + 1):
        with gzip.open(dossier / etape12["mesure"]["detail"].format(numero=numero), "rt", encoding="utf-8") as f:
            detail = json.load(f)["chaines"]
        avant = {p["cle"]: p for p in detail[reference]["passages"]}
        apres = {p["cle"]: p for p in detail[lue]["passages"]}
        change = sorted(cle for cle in avant if avant[cle]["verdict"] != apres[cle]["verdict"])
        defectueux, conformes = [c for c in change if NOK in c], [c for c in change if OK in c]
        assert len(defectueux) == 2 and len(conformes) == 1
        # deux passages de la pièce à marque d'encre, acceptés à 640 px, interceptés à 320 px, de peu
        assert all(types[c]["types_defaut"] == ["ink_mark"] for c in defectueux)
        assert all(avant[c]["verdict"] == "OK" and apres[c]["verdict"] == "NOK" for c in defectueux)
        assert sorted(fr(apres[c]["score"], 2) for c in defectueux) == ["0,41", "0,42"]
        assert fr(detail[lue]["seuil"], 2) == "0,40"
        # le passage conforme aux objets parasites, rejeté à 640 px, accepté à 320 px, de peu aussi
        assert "with_background_objects" in conformes[0] and types[conformes[0]]["condition"] == "with_background_objects"
        assert avant[conformes[0]]["verdict"] == "NOK" and apres[conformes[0]]["verdict"] == "OK"
        assert fr(apres[conformes[0]]["score"], 2) == "0,38"
    assert "(scores de 0,41 et de 0,42 pour un seuil de 0,40)" in texte and "(score de 0,38)" in texte
    assert "un défaut jamais vu à l'entraînement" in texte
    # b) sa latence, une image à la fois puis les trois caméras ensemble, et le budget
    assert (f"{plage(lue12['mediane'])[:-3]} ms à la médiane et {plage(lue12['p95'])[:-3]} ms au 95e centile, une image à "
            f"la fois, contre {plage(ref12['mediane'])} et {plage(ref12['p95'])} pour « {reference} »") in texte
    assert (f"{plage(s12['flux'][lue]['total']['p95'])[:-3]} ms au 95e centile du total contre "
            f"{plage(s12['flux'][reference]['total']['p95'])}, pour un budget de {fr(s12['budget_ms_par_image'])} ms par "
            "image") in texte
    assert max(s12["flux"][lue]["total"]["p95"]) > s12["budget_ms_par_image"]
    assert "est la plus rapide des neuf" in texte and len(s12["chaines"]) == 9
    assert all(max(lue12["mediane"]) < min(c["mediane"]) for nom, c in s12["chaines"].items() if nom != lue)
    # à l'étape 12, les verdicts et les scores de chaque chaîne ont été les mêmes aux 5 répétitions
    empreintes = {}
    for numero in range(1, etape12["repetitions"]["nombre"] + 1):
        rapport = json.loads((dossier / etape12["mesure"]["rapport"].format(numero=numero)).read_text())
        for chaine, resultat in rapport["chaines"].items():
            empreintes.setdefault(chaine, set()).add(resultat["passages_sha256"])
    assert len(empreintes) == 9 and all(len(e) == 1 for e in empreintes.values())
    assert "les verdicts et les scores de chacune des neuf chaînes ont été les mêmes aux 5 répétitions" in texte
    # c) les plis publiés à l'étape 0, avec PyTorch à 640 px
    plis = json.loads((RESULTATS / protocole["plis"]["bilan_publie"]).read_text())
    defectueuses, conformes = plis["pieces_defectueuses"], plis["pieces_conformes"]
    assert defectueuses["passages"] == 20 and defectueuses["detectees_par_pli"] == [14, 14, 15, 14]
    assert "14, 14, 15 et 14 sont interceptés, soit 57 jugements sur 80" in texte
    assert sum(defectueuses["detectees_par_pli"]) == 57 and 20 * len(PLIS) == 80
    encre = defectueuses["par_type_de_defaut"]["ink_mark"]
    assert sum(encre["detections_par_pli"]) == 1 and encre["passages"] * len(PLIS) == 24
    assert "la marque d'encre l'est 1 fois sur 24" in texte
    assert conformes["passages"] == 14 and conformes["acceptees"] == 13 and "Des 14 passages conformes, 13 sont acceptés" in texte
    rejets = [p for p in conformes["detail"] if p["verdict"] != "OK"]
    assert [(p["pli"], p["condition"]) for p in rejets] == [(PLIS[1], "with_background_objects")]
    assert rejets[0]["cle"] in passages(DECOUPAGE_PAR_DEFAUT)["test"] and "le rejet est au pli 1" in texte
    rejet_du_test = [p for p in evaluation["passages_test"] if p["verite"] == "OK" and p["verdict"] != "OK"]
    assert [p["cle"] for p in rejet_du_test] == [rejets[0]["cle"]]
    for pli in PLIS:
        brut = json.loads(gzip.open(RESULTATS / pli / "brut" / "test.json.gz", "rt", encoding="utf-8").read())["meta"]
        assert brut["tailles"]["etape1"] == brut["tailles"]["etape2"] == 640 and "MPS" in brut["appareil"]
    # les entraînements des plis : à part, le 4 décembre 2026, à 640 px, deux fois moins d'époques
    epoques = {}
    for decoupage in (DECOUPAGE_PAR_DEFAUT, *PLIS):
        for etape in ("etape1", "etape2"):
            jeu = etape5["poids"][etape].removesuffix(".pt")
            fiche = json.loads((RESULTATS / decoupage / f"entrainement_{jeu}.json").read_text())
            assert fiche["taille"] == 640 and fiche["date"].startswith("2026-12-04")
            epoques.setdefault(decoupage, []).append(fiche["epoques_faites"])
    assert epoques[DECOUPAGE_PAR_DEFAUT] == [30, 80] and all(epoques[pli] == [15, 40] for pli in PLIS)
    assert "entraînés à part le 4 décembre 2026, à 640 px" in texte and "(15 et 40 au lieu de 30 et 80)" in texte
    # seuls les poids du découpage principal sont publiés
    publies = json.loads((RACINE / "configs" / "poids_publies.json").read_text())["versions"]
    assert not any(pli in json.dumps(version) for version in publies.values() for pli in PLIS)
    assert "Leurs poids ne sont pas publiés : seuls ceux du découpage principal le sont" in texte
    assert "16 exports, soit 4 plis, 2 étapes et 2 tailles" in texte
    assert len({taille for chaine in chaines["ordre"] for taille in chaine.split("_")}) == 2


def test_ce_que_les_plis_peuvent_dire_est_compte_dans_les_decoupages(protocole):
    texte = a_plat(PROTOCOLE.read_text())
    principal = passages(DECOUPAGE_PAR_DEFAUT)
    tous = {cle for partition in principal.values() for cle in partition}
    defectueux_du_test = sorted(cle for cle in principal["test"] if NOK in cle)
    conformes, hors_du_test = [], []
    for pli in PLIS:
        decoupage = passages(pli)
        # les 20 passages défectueux sont ceux du test, les mêmes dans chaque pli
        assert sorted(cle for cle in decoupage["test"] if NOK in cle) == defectueux_du_test and len(defectueux_du_test) == 20
        # la validation d'un pli : 4 passages, 2 défectueux et 2 conformes
        assert [sum(etiquette in cle for cle in decoupage["val"]) for etiquette in (NOK, OK)] == [2, 2]
        # les passages défectueux hors du test servent à l'entraînement et à la validation
        autres = {cle for cle in tous if NOK in cle} - set(defectueux_du_test)
        assert autres == {cle for partition in ("train", "val") for cle in decoupage[partition] if NOK in cle}
        conformes += [cle for cle in decoupage["test"] if OK in cle]
        hors_du_test += [cle for cle in decoupage["test"] if OK in cle and cle not in principal["test"]]
    assert len(conformes) == len(set(conformes)) == 14 and len(hors_du_test) == 9
    assert len(set(conformes) & set(principal["test"])) == 5
    assert sum(NOK in cle for cle in tous) == 32 and len(autres) == 12
    assert protocole["plis"]["passages_de_test"] == [24, 24, 24, 22]
    for phrase in ("Ils jugent 14 passages conformes, chacun une seule fois, par un modèle qui n'a jamais vu son connecteur",
                   "De ces 14, 9 ne sont pas dans le test du découpage principal", "Les 5 autres sont ceux du test",
                   "Ce ne sont pas des pièces défectueuses nouvelles : les 20 passages défectueux sont ceux du test",
                   "Le jeu de données compte 32 passages défectueux; les 12 autres servent à l'entraînement et à la validation",
                   "La validation d'un pli compte 4 passages, 2 défectueux et 2 conformes",
                   "son verdict pour chaque passage de test : 24, 24, 24 et 22 passages"):
        assert phrase in texte, phrase


def test_le_protocole_ne_promet_pas_plus_que_la_mesure():
    brut = PROTOCOLE.read_text()
    texte = a_plat(brut)
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "la chaîne n'est pas présentée comme temps réel" in texte and texte.count("temps réel") == 1
    for point in ("Ce qui était connu en écrivant ce protocole, le 16 décembre 2026", "Tout vient de fichiers déjà publiés",
                  "Ce qui n'a pas été regardé : aucun modèle des plis n'a été exporté vers Core ML",
                  "Ce qui change, et rien d'autre : les deux tailles de l'étape 12", "Aucun modèle n'est réentraîné",
                  "et pas sur le test qui l'a fait remarquer", "chacun peut refaire les verdicts et la lecture, pas l'inférence",
                  "Ce que les plis peuvent dire, et ce qu'ils ne peuvent pas dire, connu d'avance",
                  "ce qui est nouveau, ce sont les modèles et les seuils, pas les pièces",
                  "un seuil choisi sur si peu peut bouger beaucoup d'une chaîne à l'autre",
                  "Rapporté à côté, hors de la grille de lecture", "Un écart sur ce dernier point ne change pas la lecture",
                  "Ce qui suivra, fixé d'avance", "le tableau du journal ne change pas dans cette étape",
                  "la chaîne à 320 px est proposée. L'adopter serait une autre étape, déclarée à son tour",
                  "la chaîne à 320 px n'est pas proposée; l'hypothèse reste écrite, avec sa mesure",
                  "Ce que la mesure ne dira pas, connu d'avance", "Elle ne remesure aucune latence",
                  "La machine n'est pas tenue au calme pour cette mesure", "Chaque pli n'a qu'un entraînement, d'une seule graine",
                  "ne font pas un taux", "Ce qui sera publié, quoi qu'il arrive",
                  "Une chaîne qui échoue est publiée avec son échec", "si le rapport existe, la commande ne refait rien",
                  "une mesure interrompue avant son rapport est refaite en entier, et ce qui en était écrit est mis de côté",
                  "il s'écrit hors des mesures publiées", "ne sont pas réécrits"):
        assert point in texte, point
    assert max(len(ligne) for ligne in brut.splitlines() if ligne.startswith("#")) <= 118
    # aucun guillemet séparé de ce qu'il entoure par un retour à la ligne
    assert not any(ligne.rstrip().endswith("«") for ligne in brut.splitlines())


# ------------------------------------------------------------------ des détections d'imitation, pli par pli

REFERENCE, A_COTE, LUE = "640_640", "320_640", "320_320"
NOK_DU_TEST, OK_DU_TEST = PASSAGES["test"]
PERD_UNE_DEFECTUEUSE = {"test": (0.3, 0.1)}       # la pièce défectueuse du test passe sous le seuil : acceptée
PERD_UNE_CONFORME = {"test": (0.8, 0.6)}          # la pièce conforme du test passe au-dessus du seuil : rejetée
# la référence rate une pièce défectueuse au pli 0 et rejette une pièce conforme au pli 2 : les autres chaînes, qui
# les jugent bien, « gagnent » l'une et « rétablissent » l'autre
LA_REFERENCE_RATE = {(PLIS[0], "640_640"): PERD_UNE_DEFECTUEUSE, (PLIS[2], "640_640"): PERD_UNE_CONFORME}


@pytest.fixture()
def imite(protocole):
    """Le protocole, avec le nombre de passages de test du jeu d'imitation : la grille s'y lit comme sur les plis."""
    copie = copy.deepcopy(protocole)
    copie["plis"]["passages_de_test"] = [len(PASSAGES["test"])] * len(PLIS)
    return copie


def ecrire_des_vues(fichier, partition, scores):
    fichier.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(fichier, "wt", encoding="utf-8") as f:
        json.dump({"meta": {}, "vues": vues_brutes(partition, *scores)}, f)


def imiter(protocole, dossier, autrement=None):
    """Écrit dans `dossier`, rangées comme les mesures publiées, les détections brutes de chaque chaîne dans chaque
    pli. `autrement` : {(pli, chaîne): {partition: (score des défectueuses, score des conformes)}}, ou None pour une
    chaîne qui n'a rien écrit. Sans rien d'autre, chaque chaîne intercepte la pièce défectueuse et accepte la conforme."""
    for pli in protocole["plis"]["noms"]:
        for chaine in protocole["chaines"]["ordre"]:
            reglages = (autrement or {}).get((pli, chaine), {})
            if reglages is None:
                continue
            for partition in protocole["plis"]["partitions"]:
                ecrire_des_vues(pixels_plis.fichier_brut(protocole, dossier, pli, partition, chaine), partition,
                                reglages.get(partition, (0.8, 0.1)))


def faux_banc(protocole, autrement=None, echecs=()):
    """La commande d'inférence, remplacée : elle note ce qu'on lui demande et écrit des détections d'imitation là où
    le banc les range. Rend (appels, fonction)."""
    appels = []

    def mesurer_chaine(pli, chaine, modeles, racine_brut, limite=None):
        appels.append((pli, chaine, limite, {etape: Path(modele).name for etape, modele in modeles.items()}))
        if (pli, chaine) in echecs:
            raise RuntimeError("l'inférence des passages a échoué (code 1)")
        reglages = (autrement or {}).get((pli, chaine), {})
        for partition in protocole["plis"]["partitions"]:
            ecrire_des_vues(Path(racine_brut) / pli / "brut" / f"{partition}_{chaine}.json.gz", partition,
                            reglages.get(partition, (0.8, 0.1)))
    return appels, mesurer_chaine


def preparer(protocole, racine):
    """Une fiche des modèles d'imitation dans les mesures publiées, et la vérification qui rend leurs chemins."""
    tailles = [str(taille) for taille in pixels_plis.tailles_des_modeles(protocole)]
    fiche = {"plis": {pli: {"modeles": {taille: {etape: {"sha256": f"{pli}-{etape}-{taille}"} for etape in pixels_plis.ETAPES}
                                        for taille in tailles}} for pli in protocole["plis"]["noms"]}}
    dossier = pixels_plis.dossier_des_mesures(protocole, racine)
    dossier.mkdir(parents=True)
    (dossier / protocole["mesure"]["modeles"]).write_text(json.dumps(fiche))
    chemins = {pli: {taille: {"etape1": Path(f"etape1_int8_{taille}.mlpackage"),
                              "etape2": Path(f"etape2_type_int8_{taille}.mlpackage")} for taille in tailles}
               for pli in protocole["plis"]["noms"]}
    return dossier, fiche, lambda fiche, protocole, etape5, dossier_poids=None: chemins


def mesurer(protocole, etape12, etape5, racine, autrement=None, echecs=(), **options):
    appels, mesurer_chaine = faux_banc(protocole, autrement, echecs)
    _, _, verifier = preparer(protocole, racine) if not pixels_plis.dossier_des_mesures(protocole, racine).exists() else (
        None, None, lambda *a, **k: preparer_chemins(protocole))
    rapport = pixels_plis.mesurer(protocole, etape12, etape5, racine=racine, travail=racine.parent / "travail",
                                  mesurer_chaine=mesurer_chaine, verifier=verifier, racine_publiee=racine.parent / "rien",
                                  **options)
    return rapport, appels


def preparer_chemins(protocole):
    tailles = [str(taille) for taille in pixels_plis.tailles_des_modeles(protocole)]
    return {pli: {taille: {"etape1": Path(f"etape1_int8_{taille}.mlpackage"),
                           "etape2": Path(f"etape2_type_int8_{taille}.mlpackage")} for taille in tailles}
            for pli in protocole["plis"]["noms"]}


# ------------------------------------------------------------------ les modèles : quatre exports par pli

def faux_dossier_de_poids(protocole, etape5, racine, monkeypatch, cameras=(1842, 2456)):
    """Les poids d'imitation de chaque pli; l'export est remplacé par une fonction qui écrit un petit fichier et note
    ce qu'on lui demande. Rend (dossier des poids, exports)."""
    exports = []
    for pli in protocole["plis"]["noms"]:
        (racine / pli).mkdir(parents=True)
        for etape in pixels_plis.ETAPES:
            (racine / pli / etape5["poids"][etape]).write_text(f"poids {etape} du pli {pli}")

    def faux_export(poids, moteur, precision, taille, calibration, fraction, cible, appareil):
        exports.append((Path(poids).parent.name, Path(poids).name, moteur, precision, tuple(taille), calibration, fraction,
                        Path(cible).name, appareil))
        Path(cible).write_text(f"{Path(poids).parent.name} {Path(poids).stem} à {taille}")
        return 1.5
    monkeypatch.setattr(pixels_plis, "exporter", faux_export)
    monkeypatch.setattr(pixels_plis, "tailles_des_passages", lambda decoupage: {cameras})
    monkeypatch.setattr(pixels_plis, "unites_de_calcul", lambda modele: {"chargement": "CPU_AND_NE"})
    monkeypatch.setattr(pixels_plis, "versions_moteur", lambda moteur: {"coremltools": "9.0"})
    return racine, exports


def test_l_export_ecrit_l_empreinte_des_poids_de_chaque_pli_et_des_seize_modeles(protocole, etape12, etape5, tmp_path,
                                                                                    monkeypatch):
    poids, exports = faux_dossier_de_poids(protocole, etape5, tmp_path / "poids", monkeypatch)
    fiche = pixels_plis.exporter_les_modeles(protocole, etape12, etape5, tmp_path / "resultats", poids)
    # 4 plis, 2 étapes, 2 tailles : la fonction d'export de l'étape 5, les formes de l'étape 12, sans calibration
    formes = {("etape1.pt", 640): (480, 640), ("etape1.pt", 320): (256, 320),
              ("etape2_type.pt", 640): (640, 640), ("etape2_type.pt", 320): (320, 320)}
    assert exports == [(pli, nom, "coreml", "int8", formes[(nom, taille)], None, 0.5,
                        f"{Path(nom).stem}_int8_{taille}.mlpackage", "cpu")
                       for pli in PLIS for taille in (640, 320) for nom in ("etape1.pt", "etape2_type.pt")]
    assert len(exports) == 16
    sortie = tmp_path / "resultats" / protocole["mesure"]["dossier"] / protocole["mesure"]["modeles"]
    assert json.loads(sortie.read_text()) == fiche and list(fiche["plis"]) == list(PLIS)
    assert fiche["variante"] == "coreml_int8" and fiche["meta"]["commande"] == "python scripts/banc_pixels_plis.py exporter"
    assert fiche["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
    for pli in PLIS:
        du_pli = fiche["plis"][pli]
        assert du_pli["images_des_cameras"] == [[1842, 2456]] and list(du_pli["modeles"]) == ["640", "320"]
        for etape in pixels_plis.ETAPES:
            fichier = poids / pli / etape5["poids"][etape]
            assert du_pli["poids"][etape]["sha256"] == hashlib.sha256(fichier.read_bytes()).hexdigest()
            assert "non publiés" in du_pli["poids"][etape]["note"]
            for taille in ("640", "320"):
                modele = du_pli["modeles"][taille][etape]
                chemin = poids / pli / protocole["plis"]["dossier_des_modeles"] / modele["fichier"]
                assert modele["sha256"] == hashlib.sha256(chemin.read_bytes()).hexdigest()
                assert modele["dossier"] == f"poids/{pli}/{protocole['plis']['dossier_des_modeles']}"
    # deux plis n'ont jamais le même modèle : chaque pli a les siens
    assert len({m["sha256"] for p in fiche["plis"].values() for t in p["modeles"].values() for m in t.values()}) == 16
    assert str(tmp_path) not in json.dumps(fiche)
    # la fiche écrite, rien n'est refait; et les fichiers sur le disque sont vérifiés avant la mesure
    with pytest.raises(pixels_plis.Arret, match="déjà exportés"):
        pixels_plis.exporter_les_modeles(protocole, etape12, etape5, tmp_path / "resultats", poids)
    assert len(exports) == 16
    chemins = pixels_plis.verifier_les_modeles(fiche, protocole, etape5, poids)
    assert chemins[PLIS[3]]["320"]["etape2"] == poids / PLIS[3] / "moins_de_pixels_plis" / "etape2_type_int8_320.mlpackage"
    assert pixels.modeles_de_la_chaine(chemins[PLIS[0]], A_COTE) == {
        "etape1": chemins[PLIS[0]]["320"]["etape1"], "etape2": chemins[PLIS[0]]["640"]["etape2"]}
    chemins[PLIS[2]]["640"]["etape1"].write_text("un autre modèle")
    with pytest.raises(pixels_plis.Arret, match="n'est plus le fichier de la fiche"):
        pixels_plis.verifier_les_modeles(fiche, protocole, etape5, poids)
    (poids / PLIS[1] / "etape1.pt").write_text("d'autres poids")
    with pytest.raises(pixels_plis.Arret, match=f"du pli {PLIS[1]} ne sont plus ceux de la fiche"):
        pixels_plis.verifier_les_modeles(fiche, protocole, etape5, poids)


def test_l_export_s_arrete_avant_le_premier_modele_si_des_poids_ou_une_forme_manquent(protocole, etape12, etape5, tmp_path,
                                                                                       monkeypatch):
    poids, exports = faux_dossier_de_poids(protocole, etape5, tmp_path / "poids", monkeypatch)
    (poids / PLIS[3] / "etape2_type.pt").rename(poids / PLIS[3] / "ailleurs.pt")
    with pytest.raises(pixels_plis.Arret, match=f"les poids etape2_type.pt du pli {PLIS[3]} manquent"):
        pixels_plis.exporter_les_modeles(protocole, etape12, etape5, tmp_path / "resultats", poids)
    assert exports == [] and not (tmp_path / "resultats").exists()
    (poids / PLIS[3] / "ailleurs.pt").rename(poids / PLIS[3] / "etape2_type.pt")
    # des images d'une autre taille ne mènent pas à la forme que le protocole de l'étape 12 écrit
    monkeypatch.setattr(pixels_plis, "tailles_des_passages", lambda decoupage: {(1000, 1000)})
    with pytest.raises(pixels_plis.Arret, match="mènent à la forme"):
        pixels_plis.exporter_les_modeles(protocole, etape12, etape5, tmp_path / "resultats", poids)
    assert exports == []
    # un modèle déjà là sans sa fiche n'est pas remplacé
    monkeypatch.setattr(pixels_plis, "tailles_des_passages", lambda decoupage: {(1842, 2456)})
    reste = poids / PLIS[0] / protocole["plis"]["dossier_des_modeles"] / "etape1_int8_640.mlpackage"
    reste.parent.mkdir(parents=True, exist_ok=True)
    reste.write_text("un export d'avant")
    with pytest.raises(pixels_plis.Arret, match="rien n'est remplacé ici"):
        pixels_plis.exporter_les_modeles(protocole, etape12, etape5, tmp_path / "resultats", poids)
    assert reste.read_text() == "un export d'avant"


def test_une_chaine_passe_avec_la_commande_du_banc_dans_son_pli(tmp_path, monkeypatch):
    from inspection.quantification import INFERER
    lancees, code = [], [0]

    def faux_processus(arguments, env=None):
        lancees.append((arguments, env))
        return type("Fini", (), {"returncode": code[0]})()
    monkeypatch.setattr(pixels_plis.subprocess, "run", faux_processus)
    modeles = {"etape1": tmp_path / "etape1_int8_320.mlpackage", "etape2": tmp_path / "etape2_type_int8_320.mlpackage"}
    pixels_plis.mesurer_une_chaine(PLIS[2], LUE, modeles, tmp_path / "banc", limite=12)
    arguments, env = lancees[0]

    def valeur(option):
        return arguments[arguments.index(option) + 1]
    # la commande d'inférence du banc, sur le découpage du pli, avec les deux tailles de la chaîne et rien d'autre
    assert arguments[:2] == [sys.executable, str(INFERER)] and env["VIGIELIGNE_RESULTATS"] == str(tmp_path / "banc")
    assert valeur("--decoupage") == PLIS[2] and arguments[arguments.index("--partitions") + 1:][:2] == ["val", "test"]
    assert (valeur("--taille-etape1"), valeur("--taille-etape2")) == ("320", "320")
    assert (valeur("--etape1"), valeur("--etape2")) == tuple(str(modeles[etape]) for etape in pixels_plis.ETAPES)
    assert valeur("--suffixe") == f"_{LUE}" and valeur("--appareil") == "cpu" and valeur("--limite") == "12"
    pixels_plis.mesurer_une_chaine(PLIS[0], REFERENCE, modeles, tmp_path / "banc")
    assert "--limite" not in lancees[1][0] and lancees[1][0][lancees[1][0].index("--taille-etape2") + 1] == "640"
    code[0] = 3
    with pytest.raises(RuntimeError, match="code 3"):
        pixels_plis.mesurer_une_chaine(PLIS[0], REFERENCE, modeles, tmp_path / "banc")


# ------------------------------------------------------------------ le jugement et la grille

def test_un_pli_se_compte_passage_par_passage_face_a_la_reference(imite, etape12, tmp_path):
    imiter(imite, tmp_path, {(PLIS[1], LUE): PERD_UNE_DEFECTUEUSE, (PLIS[3], LUE): PERD_UNE_CONFORME, **LA_REFERENCE_RATE})
    juge = pixels_plis.juger_les_plis(imite, etape12, tmp_path, tmp_path / "rien")
    assert juge["chaines"] == {"reference": REFERENCE, "lue": LUE, "a_cote": [A_COTE]}
    # pli 1 : la référence intercepte la pièce défectueuse, la chaîne lue l'accepte; les écarts au seuil sont écrits
    pli1 = juge["plis"][PLIS[1]]
    assert pli1["comparaisons"][LUE] == {
        "passages": 2, "verdicts_identiques": 1, "conformes_perdues": [], "defectueuses_gagnees": [],
        "conformes_retablies": [],
        "defectueuses_perdues": [{"cle": NOK_DU_TEST, "condition": "inc_speed", "types_defaut": ["missing_screw"],
                                  "reference": {"verdict": "NOK", "score": 0.8, "ecart_au_seuil": 0.35},
                                  "chaine": {"verdict": "OK", "score": 0.3, "ecart_au_seuil": -0.15}}]}
    assert pli1["comparaisons"][A_COTE]["verdicts_identiques"] == 2 and pli1["passages_de_test"] == 2
    assert pli1["chaines"][LUE]["verdicts"]["seuil"] == 0.45 and pli1["chaines"][LUE]["tailles"] == {"etape1": 320, "etape2": 320}
    assert pli1["chaines"][LUE]["passages"] == [
        {"cle": NOK_DU_TEST, "verite": "NOK", "verdict": "OK", "score": 0.3},
        {"cle": OK_DU_TEST, "verite": "OK", "verdict": "OK", "score": 0.1}]
    assert pli1["chaines"][LUE]["etape1"]["pieces_trouvees"] == pli1["chaines"][LUE]["etape1"]["images_avec_piece"] == 48
    # pli 3 : la référence accepte la pièce conforme, la chaîne lue ne l'accepte plus
    perdue = juge["plis"][PLIS[3]]["comparaisons"][LUE]["conformes_perdues"]
    assert [(p["cle"], p["condition"], p["types_defaut"]) for p in perdue] == [(OK_DU_TEST, "closed_shutter", [])]
    assert perdue[0]["reference"] == {"verdict": "OK", "score": 0.1, "ecart_au_seuil": -0.35}
    assert perdue[0]["chaine"] == {"verdict": "NOK", "score": 0.6, "ecart_au_seuil": 0.15}
    # plis 0 et 2 : ce que la référence rate et que la chaîne lue rattrape est rapporté, dans l'autre sens
    pli0, pli2 = (juge["plis"][pli]["comparaisons"][LUE] for pli in (PLIS[0], PLIS[2]))
    assert [p["cle"] for p in pli0["defectueuses_gagnees"]] == [NOK_DU_TEST] and pli0["conformes_retablies"] == []
    assert [p["cle"] for p in pli2["conformes_retablies"]] == [OK_DU_TEST] and pli2["defectueuses_gagnees"] == []
    assert pli0["defectueuses_gagnees"][0]["reference"] == {"verdict": "OK", "score": 0.3, "ecart_au_seuil": -0.15}
    assert pli0["defectueuses_perdues"] == pli0["conformes_perdues"] == pli2["defectueuses_perdues"] == []
    # les plis réunis
    assert juge["bilan"][LUE] == {
        "plis": 4, "passages": 8, "verdicts_identiques": 4, "defectueuses_jugees": 4,
        "defectueuses_interceptees_reference": 3, "defectueuses_interceptees": 3, "conformes": 4,
        "conformes_acceptees_reference": 3, "conformes_acceptees": 3, "defectueuses_perdues": 1, "conformes_perdues": 1,
        "defectueuses_gagnees": 1, "conformes_retablies": 1}
    assert juge["bilan"][A_COTE]["defectueuses_perdues"] == juge["bilan"][A_COTE]["conformes_perdues"] == 0
    assert juge["lecture"] == {"chaine": LUE, "reference": REFERENCE, "etape": pixels_plis.NON_CONFIRMEE}
    # la règle de la version 2, relue sur les mêmes détections : ici, chaque défaut est sur la pièce, rien ne bouge
    assert juge["bilan_version_2"] == juge["bilan"]
    assert pli1["chaines"][LUE]["version_2"] == pli1["chaines"][LUE]["verdicts"]
    # le même jugement chaque fois : une fonction des détections brutes
    assert pixels_plis.juger_les_plis(imite, etape12, tmp_path, tmp_path / "rien") == juge


@pytest.mark.parametrize("autrement, lecture", [
    ({}, pixels_plis.CONFIRMEE),
    ({(PLIS[1], LUE): PERD_UNE_DEFECTUEUSE}, pixels_plis.NON_CONFIRMEE),
    ({(PLIS[3], LUE): PERD_UNE_CONFORME}, pixels_plis.NON_CONFIRMEE),
    # ce que la chaîne gagne ou rétablit ne rachète pas une pièce perdue, et ne compte pas dans la lecture
    (LA_REFERENCE_RATE, pixels_plis.CONFIRMEE),
    ({**LA_REFERENCE_RATE, (PLIS[3], LUE): PERD_UNE_CONFORME}, pixels_plis.NON_CONFIRMEE),
    # la chaîne montrée à côté ne change pas la lecture, qu'elle perde une pièce ou qu'elle manque
    ({(PLIS[2], A_COTE): PERD_UNE_DEFECTUEUSE}, pixels_plis.CONFIRMEE),
    ({(PLIS[2], A_COTE): None}, pixels_plis.CONFIRMEE),
    # une des deux chaînes comparées manque dans un pli : aucune autre lecture n'est donnée
    ({(PLIS[2], LUE): None}, pixels_plis.INCOMPLETE),
    ({(PLIS[2], REFERENCE): None, (PLIS[1], LUE): PERD_UNE_DEFECTUEUSE}, pixels_plis.INCOMPLETE),
    # une validation où plus aucun défaut n'est détecté : le seuil de la chaîne tombe à zéro, elle rejette tout, et
    # la pièce conforme du pli est perdue
    ({(PLIS[0], LUE): {"val": (0.0, 0.0)}}, pixels_plis.NON_CONFIRMEE)])
def test_chaque_lecture_de_la_grille(imite, etape12, tmp_path, autrement, lecture):
    imiter(imite, tmp_path, autrement)
    juge = pixels_plis.juger_les_plis(imite, etape12, tmp_path, tmp_path / "rien")
    assert juge["lecture"]["etape"] == lecture
    for (pli, chaine), reglages in autrement.items():
        if reglages is None:
            assert juge["plis"][pli]["chaines"][chaine] == {
                "tailles": dict(zip(pixels_plis.ETAPES, pixels.tailles(chaine))), "echec": pixels_plis.SANS_BRUT}


def test_une_chaine_qui_ne_peut_pas_choisir_son_seuil_rend_la_mesure_incomplete(imite, etape12, tmp_path):
    imiter(imite, tmp_path)
    # la pièce défectueuse de la validation n'est plus suivie assez longtemps pour être notée : aucun seuil possible
    fichier = pixels_plis.fichier_brut(imite, tmp_path, PLIS[0], "val", LUE)
    vues = [vue_brute(cle, camera, [0.8] * 3, images=3 if "/NOK/" in cle else 8)
            for cle in PASSAGES["val"] for camera in ("camera_0", "camera_1", "camera_2")]
    with gzip.open(fichier, "wt", encoding="utf-8") as f:
        json.dump({"meta": {}, "vues": vues}, f)
    juge = pixels_plis.juger_les_plis(imite, etape12, tmp_path, tmp_path / "rien")
    assert juge["plis"][PLIS[0]]["chaines"][LUE] == {
        "tailles": {"etape1": 320, "etape2": 320},
        "echec": "ValueError: la validation ne contient aucune pièce défectueuse notée : impossible de choisir un seuil"}
    assert LUE not in juge["plis"][PLIS[0]]["comparaisons"] and juge["bilan"][LUE]["plis"] == 3
    assert juge["lecture"]["etape"] == pixels_plis.INCOMPLETE


def test_des_passages_qui_manquent_donnent_une_lecture_incomplete(protocole, etape12, tmp_path):
    # avec le protocole tel quel, les plis comptent 24, 24, 24 et 22 passages : le jeu d'imitation n'en a pas autant
    imiter(protocole, tmp_path)
    juge = pixels_plis.juger_les_plis(protocole, etape12, tmp_path, tmp_path / "rien")
    assert juge["lecture"]["etape"] == pixels_plis.INCOMPLETE and juge["bilan"][LUE]["defectueuses_perdues"] == 0


def test_la_reference_se_compare_aux_verdicts_que_le_pli_a_publies(imite, etape12, tmp_path):
    imiter(imite, tmp_path / "mesures")
    publie = tmp_path / "publie" / PLIS[1]
    publie.mkdir(parents=True)
    (publie / imite["plis"]["evaluation_publiee"]).write_text(json.dumps({
        "seuil": {"seuil": 0.41624}, "passages_test": [{"cle": NOK_DU_TEST, "verdict": "NOK", "score": 0.79},
                                                       {"cle": OK_DU_TEST, "verdict": "NOK", "score": 0.52},
                                                       {"cle": "connector/OK/nominal/-/exp_ailleurs", "verdict": "OK", "score": 0.1}]}))
    juge = pixels_plis.juger_les_plis(imite, etape12, tmp_path / "mesures", tmp_path / "publie")
    assert juge["plis"][PLIS[0]]["reference_et_pli_publie"] is None
    assert juge["plis"][PLIS[1]]["reference_et_pli_publie"] == {
        "passages": 2, "verdicts_identiques": 1, "seuil_publie": 0.4162, "seuil": 0.45,
        "differents": [{"cle": OK_DU_TEST, "publie": {"verdict": "NOK", "score": 0.52},
                        "reference": {"verdict": "OK", "score": 0.1}}]}
    # un écart sur ce point ne change pas la lecture
    assert juge["lecture"]["etape"] == pixels_plis.CONFIRMEE


# ------------------------------------------------------------------ la mesure, puis sa relecture

def test_la_mesure_suit_l_ordre_du_protocole_et_n_est_faite_qu_une_fois(imite, etape12, etape5, tmp_path):
    racine = tmp_path / "resultats"
    with pytest.raises(pixels_plis.Arret, match="lancer d'abord la sous-commande « exporter »"):
        pixels_plis.mesurer(imite, etape12, etape5, racine=racine, travail=tmp_path / "travail")
    rapport, appels = mesurer(imite, etape12, etape5, racine)
    # pli après pli, la référence d'abord, puis la chaîne montrée à côté, puis la chaîne lue; jamais d'essai
    assert [(pli, chaine) for pli, chaine, _, _ in appels] == [(pli, chaine) for pli in PLIS for chaine in (REFERENCE, A_COTE, LUE)]
    assert all(limite is None for _, _, limite, _ in appels)
    assert appels[2][3] == {"etape1": "etape1_int8_320.mlpackage", "etape2": "etape2_type_int8_320.mlpackage"}
    assert appels[1][3] == {"etape1": "etape1_int8_320.mlpackage", "etape2": "etape2_type_int8_640.mlpackage"}
    dossier = racine / imite["mesure"]["dossier"]
    assert json.loads((dossier / imite["mesure"]["rapport"]).read_text()) == rapport
    assert sorted(f.relative_to(dossier).as_posix() for f in dossier.rglob("*.gz")) == sorted(
        f"brut/{pli}/{partition}_{chaine}.json.gz" for pli in PLIS for chaine in (REFERENCE, A_COTE, LUE)
        for partition in ("val", "test"))
    assert rapport["lecture"]["etape"] == pixels_plis.CONFIRMEE and "limite_vues" not in rapport
    assert rapport["meta"]["commande"] == "python scripts/banc_pixels_plis.py mesurer" and rapport["variante"] == "coreml_int8"
    assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
    assert rapport["modeles"][PLIS[2]]["320"] == {"etape1": f"{PLIS[2]}-etape1-320", "etape2": f"{PLIS[2]}-etape2-320"}
    assert str(tmp_path) not in json.dumps(rapport) and "/Users/" not in json.dumps(rapport)
    # la mesure n'est faite qu'une fois
    with pytest.raises(pixels_plis.Arret, match="la mesure est déjà faite"):
        mesurer(imite, etape12, etape5, racine)
    # la relecture refait chaque verdict à partir des détections publiées : 4 plis, 3 chaînes, 2 passages
    relu, verdicts = pixels_plis.relire(imite, etape12, racine, tmp_path / "rien")
    assert relu == rapport and verdicts == 24
    # des détections qui ne sont plus celles de la mesure : le rapport ne s'y retrouve pas
    ecrire_des_vues(pixels_plis.fichier_brut(imite, dossier, PLIS[1], "test", LUE), "test", (0.3, 0.1))
    with pytest.raises(pixels_plis.Arret, match="ne redonnent pas le rapport : plis, bilan, bilan_version_2, lecture"):
        pixels_plis.relire(imite, etape12, racine, tmp_path / "rien")
    with pytest.raises(pixels_plis.Arret, match="la mesure n'est pas faite"):
        pixels_plis.relire(imite, etape12, tmp_path / "ailleurs")


def test_une_chaine_qui_echoue_est_publiee_avec_son_echec(imite, etape12, etape5, tmp_path):
    racine = tmp_path / "resultats"
    rapport, appels = mesurer(imite, etape12, etape5, racine, echecs={(PLIS[2], LUE)})
    assert len(appels) == 12                                   # les autres chaînes passent quand même
    du_pli = rapport["plis"][PLIS[2]]
    assert du_pli["chaines"][LUE] == {"tailles": {"etape1": 320, "etape2": 320},
                                      "echec": "RuntimeError: l'inférence des passages a échoué (code 1)"}
    assert LUE not in du_pli["comparaisons"] and A_COTE in du_pli["comparaisons"]
    assert rapport["lecture"]["etape"] == pixels_plis.INCOMPLETE and rapport["bilan"][LUE]["plis"] == 3
    assert not pixels_plis.fichier_brut(imite, racine / imite["mesure"]["dossier"], PLIS[2], "test", LUE).exists()
    # la relecture garde l'échec tel qu'il a été publié
    relu, verdicts = pixels_plis.relire(imite, etape12, racine, tmp_path / "rien")
    assert relu == rapport and verdicts == 22


def test_une_mesure_interrompue_est_mise_de_cote_et_refaite_en_entier(imite, etape12, etape5, tmp_path):
    racine, travail = tmp_path / "resultats", tmp_path / "travail"
    dossier, _, _ = preparer(imite, racine)
    # ce qu'une mesure interrompue a laissé : des détections publiées sans rapport, et celles du banc
    ecrire_des_vues(pixels_plis.fichier_brut(imite, dossier, PLIS[0], "val", REFERENCE), "val", (0.2, 0.1))
    ecrire_des_vues(travail / "banc" / PLIS[0] / "brut" / f"val_{REFERENCE}.json.gz", "val", (0.2, 0.1))
    rapport, appels = mesurer(imite, etape12, etape5, racine)
    assert len(appels) == 12 and rapport["lecture"]["etape"] == pixels_plis.CONFIRMEE
    # rien n'est effacé : les restes sont dans le dossier de travail, hors des mesures publiées
    cote = travail / "mis_de_cote"
    assert (cote / "brut_abandonne_1" / PLIS[0] / f"val_{REFERENCE}.json.gz").exists()
    assert (cote / "banc_abandonne_1" / PLIS[0] / "brut" / f"val_{REFERENCE}.json.gz").exists()
    assert pixels_plis.relire(imite, etape12, racine, tmp_path / "rien")[0] == rapport


def test_un_essai_s_ecrit_hors_des_mesures_publiees(imite, etape12, etape5, tmp_path):
    racine, travail = tmp_path / "resultats", tmp_path / "travail"
    dossier, _, _ = preparer(imite, racine)
    for _ in range(2):                                         # un essai se refait autant de fois qu'on veut
        rapport, appels = mesurer(imite, etape12, etape5, racine, limite=12)
        assert all(limite == 12 for _, _, limite, _ in appels) and rapport["limite_vues"] == 12
    assert sorted(f.name for f in dossier.iterdir()) == [imite["mesure"]["modeles"]]
    assert json.loads((travail / "essai" / imite["mesure"]["rapport"]).read_text()) == rapport
    assert (travail / "essai" / "brut" / PLIS[3] / f"test_{LUE}.json.gz").exists()
    # l'essai ne compte pas : la mesure reste à faire, et elle se fait
    assert pixels_plis.rapport_publie(imite, racine) is None
    rapport, _ = mesurer(imite, etape12, etape5, racine)
    assert "limite_vues" not in rapport and pixels_plis.rapport_publie(imite, racine) == rapport


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, monkeypatch):
    assert commande.SOUS_COMMANDES == ("exporter", "mesurer", "relire")
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court
    assert source.count("ap.add_argument(\"--") == 1 and "\"--limite\"" in source and "YOLO_AUTOINSTALL" in source
    assert "temps réel" in commande.__doc__ and protocole["mesure"]["commande"] == "python scripts/banc_pixels_plis.py"
    assert pixels_plis.PROTOCOLE == PROTOCOLE and pixels_plis.dossier_de_travail().name == protocole["mesure"]["dossier"]
    assert set(commande.LECTURES) == {pixels_plis.INCOMPLETE, pixels_plis.NON_CONFIRMEE, pixels_plis.CONFIRMEE}
    # hors de l'environnement du protocole, elle le dit au lieu de mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("exporter", "mesurer"):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    with pytest.raises(SystemExit, match="l'export se fait une fois"):
        commande.main(["exporter", "--limite", "12"])
    with pytest.raises(SystemExit):
        commande.main(["mesurer_bis"])


def test_relire_se_lance_partout_et_dit_la_lecture(imite, etape12, etape5, tmp_path, monkeypatch, capsys):
    racine = tmp_path / "resultats"
    mesurer(imite, etape12, etape5, racine, {(PLIS[1], LUE): PERD_UNE_DEFECTUEUSE, **LA_REFERENCE_RATE})
    relire = pixels_plis.relire
    monkeypatch.setattr(pixels_plis, "relire", lambda p, e12: relire(imite, e12, racine, tmp_path / "rien"))
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert "24 verdicts se refont à partir des détections brutes publiées, et le rapport s'y retrouve" in sortie
    assert ("  320_320 (la chaîne lue, 4 plis) : pièces défectueuses interceptées 3 sur 4 (référence : 3), perdues 1, "
            "gagnées 1; pièces conformes acceptées 4 sur 4 (référence : 3), perdues 0, rétablies 1") in sortie
    assert "  320_640 (montrée à côté, 4 plis) : pièces défectueuses interceptées 4 sur 4 (référence : 3), perdues 0" in sortie
    assert sortie.strip().endswith("Lecture de l'étape, selon la grille fixée avant la mesure (chaîne 320_320, face à "
                                   "640_640) : non confirmée")
    (racine / imite["mesure"]["dossier"] / imite["mesure"]["rapport"]).rename(racine / "ailleurs.json")
    with pytest.raises(SystemExit, match="Arrêt : la mesure n'est pas faite"):
        commande.main(["relire"])


# ------------------------------------------------------------------ les pages

def mesures_des_pages(racine):
    """Des mesures où les pages ne trouvent que ce que le test y dépose."""
    return Mesures(resultats=racine / "resultats")


def test_avant_la_mesure_les_pages_disent_a_mesurer(protocole, tmp_path):
    mesures = mesures_des_pages(tmp_path)
    texte = pages.bloc_journal(mesures, "pixels_plis")
    assert texte.startswith("*À mesurer : ce que la chaîne à 320 px perd ou garde face à la chaîne à 640 px, quand les "
                            "modèles des 4 plis officiels jugent")
    assert texte.endswith(f"`{protocole['mesure']['commande']} mesurer`") and "pixels_plis" in SECTIONS_JOURNAL
    # la fiche du README : ni figure ni chiffre tant que la mesure n'est pas faite
    assert pages._av_pixels_plis(mesures) is None and 13 in FAITS_AVANCEES
    fiche = pages.bloc_avancees(mesures, "etape13")
    assert fiche.startswith("*À mesurer : la chaîne à 320 px face à la chaîne à 640 px, dans les plis officiels.*")
    assert fiche.endswith("`python scripts/banc_pixels_plis.py mesurer`")
    provenance = pages.bloc_provenance(mesures)
    dossier = f"resultats/{protocole['mesure']['dossier']}"
    assert f"| `{dossier}/modeles.json` | `python scripts/banc_pixels_plis.py exporter` | à mesurer |" in provenance
    assert f"| `{dossier}/rapport.json` | `python scripts/banc_pixels_plis.py mesurer` | à mesurer |" in provenance
    assert f"| `{dossier}/brut/` | `python scripts/banc_pixels_plis.py mesurer` | à mesurer |" in provenance


@pytest.mark.parametrize("autrement, echecs, phrases, lecture", [
    ({}, (), ("avec 320 px, 320 px, 4 sur 4 jugements de passages défectueux interceptés, contre 4 pour la référence : "
              "aucune n'est perdue; 4 sur 4 passages conformes acceptés, contre 4 : aucun n'est perdu.",),
     "chaîne à 320 px confirmée"),
    ({(PLIS[1], LUE): PERD_UNE_DEFECTUEUSE}, (),
     ("3 sur 4 jugements de passages défectueux interceptés, contre 4 pour la référence : 1 est perdue;",
      "Passage par passage : pièce défectueuse perdue (pli 1, pièce 2, vis manquante, condition « convoyeur 1,55 fois plus rapide ») : score de 0,80 pour un seuil de 0,45 à "
      "640 px, de 0,30 pour un seuil de 0,45 ici."), "chaîne à 320 px non confirmée"),
    ({(PLIS[3], LUE): PERD_UNE_CONFORME, (PLIS[2], LUE): PERD_UNE_CONFORME}, (),
     ("2 sur 4 passages conformes acceptés, contre 4 : 2 sont perdus.",
      "pièce conforme perdue (pli 3, condition « volet fermé (peu de lumière) ») : score de 0,10 pour un seuil de 0,45 à 640 px, de "
      "0,60 pour un seuil de 0,45 ici"), "chaîne à 320 px non confirmée"),
    (LA_REFERENCE_RATE, (),
     ("4 sur 4 jugements de passages défectueux interceptés, contre 3 pour la référence : aucune n'est perdue, 1 de "
      "plus est interceptée; 4 sur 4 passages conformes acceptés, contre 3 : aucun n'est perdu, 1 de plus est accepté.",
      "pièce défectueuse gagnée (pli 0, pièce 2, vis manquante, condition « convoyeur 1,55 fois plus rapide »)", "pièce conforme rétablie (pli 2, condition « volet fermé (peu de lumière) »)"),
     "chaîne à 320 px confirmée"),
    ({}, {(PLIS[2], LUE)}, ("La mesure est incomplète : pli 2, 320 px, 320 px, échec. Aucune autre lecture n'est donnée.",),
     "incomplète")])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(imite, etape12, etape5, tmp_path, monkeypatch, autrement, echecs, phrases,
                                                  lecture):
    mesurer(imite, etape12, etape5, tmp_path / "resultats", autrement, echecs)
    monkeypatch.setattr(pages.pixels_plis, "charger_protocoles", lambda: (imite, etape12, etape5))
    mesures = mesures_des_pages(tmp_path)
    texte = pages.bloc_journal(mesures, "pixels_plis")
    assert texte.startswith("**Vérifier.** Sur ") and ", avec Core ML INT8, dans les 4 plis officiels" in texte
    for phrase in phrases:
        assert phrase in texte, phrase
    assert texte.endswith(f"Lecture, selon la grille fixée avant la mesure : {lecture}.")
    assert "temps réel" not in texte and "Aucun modèle n'est réentraîné, et aucune durée n'est lue." in texte
    # un tableau : une ligne par pli et par chaîne, la chaîne lue en gras
    lignes = [ligne for ligne in texte.splitlines() if ligne.startswith("| pli ")]
    assert len(lignes) == 12 and sum("**320 px, 320 px**" in ligne for ligne in lignes) == 4
    assert "| pli 0 | 640 px, 640 px | 0,45 | " in texte
    faits = pages._av_pixels_plis(mesures)
    if lecture == "incomplète":
        assert "| pli 2 | **320 px, 320 px** | échec | — | — | — | — | — |" in texte
        assert "À côté" not in texte and "Relue" not in texte
        assert faits is None and pages.bloc_avancees(mesures, "etape13").startswith("*À mesurer")
        return
    assert "À côté : avec 320 px, 640 px, " in texte
    assert "Relue sur les mêmes détections avec la règle de la version 2 de la chaîne : avec 320 px, 320 px, " in texte
    # la fiche du README dit la même lecture, et ce qui est perdu n'y est pas adouci
    assert faits["lecture"] == lecture and faits["plis"] == 4 and faits["nom"] == "Core ML INT8"
    assert faits["tailles"] == {"reference": {"etape1": 640, "etape2": 640}, "lue": {"etape1": 320, "etape2": 320}}
    fiche = pages._av_texte_13(json.loads(json.dumps(faits)))
    assert fiche.startswith("**Mesuré**, dans les 4 plis officiels, avec Core ML INT8, sans rien réentraîner")
    perdues = sum(reglages == PERD_UNE_DEFECTUEUSE for (_, chaine), reglages in autrement.items() if chaine == LUE)
    perdus = sum(reglages == PERD_UNE_CONFORME for (_, chaine), reglages in autrement.items() if chaine == LUE)
    assert (faits["defectueuses_perdues"], faits["conformes_perdues"]) == (perdues, perdus)
    assert ("aucune pièce défectueuse n'est perdue" in fiche) == (perdues == 0)
    assert ("1 pièce défectueuse est perdue" in fiche) == (perdues == 1) and ("aucun n'est perdu" in fiche) == (perdus == 0)
    gagne = autrement == LA_REFERENCE_RATE
    assert ("aucune pièce défectueuse n'est perdue, 1 de plus est interceptée." in fiche) == gagne
    assert fiche.endswith("aucun n'est perdu, 1 de plus est accepté.") == gagne
    assert faits["etat"] == (pages.BON if lecture.endswith("px confirmée") else pages.CRITIQUE)
    assert f"**{lecture}**" in pages.bloc_avancees(mesures, "etape13")


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(imite, etape12, etape5, tmp_path, monkeypatch):
    from scripts import tracer_journal
    mesurer(imite, etape12, etape5, tmp_path / "resultats", {(PLIS[1], LUE): PERD_UNE_DEFECTUEUSE})
    monkeypatch.setattr(pages.pixels_plis, "charger_protocoles", lambda: (imite, etape12, etape5))
    faits = json.loads(json.dumps(pages._av_pixels_plis(mesures_des_pages(tmp_path))))
    assert faits["defectueuses"] == [4, 3, 4] and faits["conformes"] == [4, 4, 4] and faits["passages_defectueux"] == 1
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape13"](faits, theme).enregistrer(tmp_path, "etape13", theme)
        assert fichier.stat().st_size > 10_000
    assert pages.TITRES_AVANCEES[13] == "La chaîne à 320 px dans les plis" and 13 in pages.GRILLE_AVANT_LA_MESURE


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count("<!-- debut:journal pixels_plis -->") == 1 and f"(../configs/{PROTOCOLE.name})" in journal
    dossier = pixels_plis.dossier_des_mesures(protocole)
    mesuree = (dossier / mesure["rapport"]).exists()
    suite = journal[journal.index("## La suite"):]
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal pixels_plis -->" in suite) == (not mesuree) == (13 not in ETAPES_JOURNAL)
    if not mesuree:
        assert "L'étape 13 est déclarée" in suite and "*À mesurer : ce que la chaîne à 320 px perd ou garde" in suite
        assert f"`{mesure['commande']} mesurer`" in suite
        # ce qui est fixé et connu d'avance est écrit avant la mesure : où la chaîne est jugée, la grille, ses limites
        for phrase in ("dans les 4 plis officiels, par les modèles de chaque pli",
                       "Pour une seule pièce perdue dans un seul pli, la chaîne est dite non confirmée",
                       "ce sont les modèles et les seuils qui changent, pas les pièces",
                       "une partie seulement de ces passages est hors du test du découpage principal",
                       "Aucune latence n'est remesurée", "Les poids des plis ne sont pas publiés",
                       "la chaîne publiée garde 640 px et le tableau ne change pas dans cette étape",
                       "l'adopter serait une autre étape, déclarée à son tour"):
            assert phrase in suite, phrase
        # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
        readme = (RACINE / "README.md").read_text()
        assert "### Étape 13 : la chaîne à 320 px dans les plis\n" in readme and "*Déclarée le 16 décembre 2026.*" in readme
    assert "temps réel" not in suite
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == 2
    assert provenance.count(f"`{mesure['commande']} exporter`") == 1
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()


def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape12):
    mesure, dossier = protocole["mesure"], pixels_plis.dossier_des_mesures(protocole)
    if not (dossier / mesure["rapport"]).exists():
        pytest.skip("étape 13 pas encore mesurée")
    rapport, verdicts = pixels_plis.relire(protocole, etape12)
    assert verdicts == len(protocole["chaines"]["ordre"]) * sum(protocole["plis"]["passages_de_test"])
    assert rapport["lecture"]["etape"] in (pixels_plis.CONFIRMEE, pixels_plis.NON_CONFIRMEE)
    assert "limite_vues" not in rapport and not rapport["meta"]["code"]["modifie"]
    assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
    # la fiche des modèles : les poids de chaque pli et ses quatre modèles, ceux que la mesure a chargés
    fiche = json.loads((dossier / mesure["modeles"]).read_text())
    assert list(fiche["plis"]) == list(PLIS) and not fiche["meta"]["code"]["modifie"]
    assert rapport["modeles"] == {pli: {taille: {etape: modele["sha256"] for etape, modele in etapes.items()}
                                        for taille, etapes in du_pli["modeles"].items()}
                                  for pli, du_pli in fiche["plis"].items()}
    assert len({empreinte for du_pli in rapport["modeles"].values() for etapes in du_pli.values()
                for empreinte in etapes.values()}) == 16
    # aucun chemin de la machine
    assert "/Users/" not in json.dumps(rapport) and "/Users/" not in json.dumps(fiche)
    # les détections brutes : un fichier par pli, par chaîne et par partition, rien d'autre
    attendus = {mesure["brut"].format(pli=pli, partition=partition, chaine=chaine) for pli in PLIS
                for chaine in protocole["chaines"]["ordre"] for partition in protocole["plis"]["partitions"]}
    assert {f.relative_to(dossier).as_posix() for f in (dossier / "brut").rglob("*") if f.is_file()} == attendus
    for fichier in attendus:
        with gzip.open(dossier / fichier, "rt", encoding="utf-8") as f:
            meta = json.load(f)["meta"]
        pli, nom = fichier.split("/")[1:]
        assert meta["decoupage"] == pli and "/Users/" not in json.dumps(meta)
        taille1, taille2 = nom.removesuffix(".json.gz").split("_")[1:]
        assert (meta["tailles"]["etape1"], meta["tailles"]["etape2"]) == (int(taille1), int(taille2))


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etape12, etape5):
    mesure, dossier = protocole["mesure"], pixels_plis.dossier_des_mesures(protocole)
    if not (dossier / mesure["rapport"]).exists():
        pytest.skip("étape 13 pas encore mesurée")
    rapport, fiche = (json.loads((dossier / mesure[nom]).read_text()) for nom in ("rapport", "modeles"))
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    section = journal[journal.index("### Étape 13 : la chaîne à 320 px dans les plis\n"):journal.index("## La suite")]
    suite = journal[journal.index("## La suite"):]
    planifier, realiser, agir = (section.split(f"**{mot}.**")[1].split("\n\n")[0] for mot in ("Planifier", "Réaliser", "Agir"))
    chaines, plis = rapport["chaines"], rapport["plis"]
    reference, lue, a_cote = chaines["reference"], chaines["lue"], chaines["a_cote"][0]
    bilan = rapport["bilan"][lue]

    def lus(liste, comparaisons="comparaisons"):
        return [(pli, passage) for pli, juge in plis.items() for passage in juge[comparaisons][lue][liste]]

    def passages(pli, chaine):
        return {p["cle"]: p for p in plis[pli]["chaines"][chaine]["passages"]}
    # la lecture, et ce qui la fait : une pièce défectueuse et un passage conforme perdus; à côté, ce qui est gagné
    assert rapport["lecture"]["etape"] == pixels_plis.NON_CONFIRMEE and agir.startswith(" Chaîne à 320 px non confirmée.")
    assert [bilan[nom] for nom in (*pixels_plis.PERDUES, *pixels_plis.A_COTE)] == [1, 1, 2, 1]
    assert ("laisse passer une pièce défectueuse que la chaîne à 640 px intercepte, et rejette un passage conforme que la "
            "chaîne à 640 px accepte") in agir
    assert "deux pièces défectueuses de plus et un passage conforme rétabli, ne rachète rien" in agir
    # « à peu près les mêmes totaux »
    assert abs(bilan["defectueuses_interceptees"] - bilan["defectueuses_interceptees_reference"]) <= 1
    assert bilan["conformes_acceptees"] == bilan["conformes_acceptees_reference"]
    assert "les plis donnent à peu près les mêmes totaux aux deux chaînes" in agir
    # le défaut de chaque passage, lu dans les détections brutes publiées
    types, appris, jamais_vu = {}, {"broken_terminal_slot", "missing_screw"}, {"ink_mark"}
    for pli in PLIS:
        with gzip.open(pixels_plis.fichier_brut(protocole, dossier, pli, "test", reference), "rt", encoding="utf-8") as f:
            for vue in json.load(f)["vues"]:
                types.setdefault(vue["cle"], set()).update(vue["types_defaut"])
        decoupage = json.loads(fichier_decoupage(pli).read_text())
        assert decoupage["novel_defect_classes_in_test"] == sorted(jamais_vu) and "7+8" in decoupage["test_groups"]
    assert all(t <= appris or t == jamais_vu for cle, t in types.items() if NOK in cle)
    # les deux défauts appris : dans chaque pli, les trois chaînes interceptent chacun de ces passages
    connus = [p for juge in plis.values() for resultat in juge["chaines"].values() for p in resultat["passages"]
              if p["verite"] == "NOK" and types[p["cle"]] <= appris]
    assert len(connus) == 3 * len(PLIS) * len({p["cle"] for p in connus}) and all(p["verdict"] != "OK" for p in connus)
    assert ("Pour les deux défauts que les modèles ont appris, la fente brisée et la vis manquante, rien ne bouge : dans "
            "chaque pli, les trois chaînes interceptent chacun de ces passages.") in agir
    # les pièces défectueuses dont le verdict change : la marque d'encre, sur le même connecteur
    changees = lus("defectueuses_perdues") + lus("defectueuses_gagnees")
    assert len(changees) == 3 and all(set(passage["types_defaut"]) == jamais_vu for _, passage in changees)
    assert {passage["cle"].split("/")[3] for _, passage in changees} <= set("7+8".split("+"))
    assert ("Les trois pièces défectueuses dont le verdict change, la perdue et les deux gagnées, portent toutes la marque "
            "d'encre, le défaut qu'aucun modèle n'a vu à l'entraînement, et sont des passages du même connecteur.") in agir
    # à 320 px, le score monte pour la plupart des marques d'encre et des passages conformes; à l'étape 12 aussi
    encre, conformes = [], []
    for pli in PLIS:
        avant, apres = passages(pli, reference), passages(pli, lue)
        encre += [(avant[cle], apres[cle]) for cle in avant if types.get(cle) == jamais_vu]
        conformes += [(avant[cle], apres[cle]) for cle in avant if avant[cle]["verite"] == "OK"]
    assert len(encre) == 6 * len(PLIS) and len(conformes) == bilan["conformes"]
    for paires in (encre, conformes):
        assert sum(b["score"] > a["score"] for a, b in paires) > 0.75 * len(paires)
    racine12 = pixels.dossier_des_mesures(etape12, etape5)
    with gzip.open(racine12 / "detail_1.json.gz", "rt", encoding="utf-8") as f:
        detail12 = {chaine: {p["cle"]: p for p in d["passages"]} for chaine, d in json.load(f)["chaines"].items()}
    encre12 = [cle for cle in detail12[reference] if types.get(cle) == jamais_vu]
    assert len(encre12) == 6 and all(detail12[lue][cle]["score"] > detail12[reference][cle]["score"] for cle in encre12)
    assert ("À 320 px, l'étape 2 note plus haut : le score monte pour la plupart des passages à marque d'encre, comme à "
            "l'étape 12, et pour la plupart des passages conformes.") in agir
    # deux marques d'encre passent le seuil, l'une de quelques millièmes
    gagnees = [passage for _, passage in lus("defectueuses_gagnees")]
    assert len(gagnees) == 2 and 0 < min(p["chaine"]["ecart_au_seuil"] for p in gagnees) < 0.01
    assert "C'est ce qui fait passer le seuil à deux marques d'encre, l'une de quelques millièmes seulement" in agir
    # le seul passage à marque d'encre que la référence interceptait, dans un seul pli, est celui qui est perdu
    interceptes = [(a, b) for a, b in encre if a["verdict"] != "OK"]
    (pli_perdu, perdue), = lus("defectueuses_perdues")
    assert len(interceptes) == 1 and interceptes[0][0]["cle"] == perdue["cle"]
    assert perdue["reference"]["ecart_au_seuil"] > 0.05 and perdue["chaine"]["ecart_au_seuil"] < -0.2
    assert ("le seul passage à marque d'encre que la référence interceptait, dans un seul pli, tombe à 320 px loin sous le "
            "seuil") in agir
    # le passage conforme perdu : condition nominale, presque nul à 640 px, nettement au-dessus du seuil à 320 px
    (_, conforme_perdu), = lus("conformes_perdues")
    assert conforme_perdu["condition"] == "nominal" and conforme_perdu["reference"]["score"] < 0.1
    assert conforme_perdu["chaine"]["ecart_au_seuil"] > 0.15
    assert ("Le passage conforme perdu n'est pas un cas limite : filmé en condition nominale, presque nul à 640 px, son "
            "score dépasse nettement le seuil à 320 px.") in agir
    # le passage conforme rétabli : celui de l'étape 7, et d'un millième environ
    (pli_retabli, retabli), = lus("conformes_retablies")
    etape7 = json.loads((RESULTATS / DECOUPAGE_PAR_DEFAUT / "defaut_sur_la_piece" / "confirmation.json").read_text())
    assert [p["cle"] for p in etape7["plis"][pli_retabli]["conformes_retablies"]] == [retabli["cle"]]
    assert retabli["condition"] == "with_background_objects" and -0.002 < retabli["chaine"]["ecart_au_seuil"] < 0
    assert ("Le passage conforme rétabli, celui aux objets parasites de l'étape 7, ne repasse sous le seuil que d'un "
            "millième environ.") in agir
    # avec la règle de la version 2, les deux mêmes passages sont perdus
    cle_v2 = f"comparaisons_version_{protocole['a_cote']['version_de_la_chaine']}"
    for liste in pixels_plis.PERDUES:
        assert [(pli, p["cle"]) for pli, p in lus(liste, cle_v2)] == [(pli, p["cle"]) for pli, p in lus(liste)]
    assert "Relue avec la règle de la version 2 de la chaîne, la chaîne à 320 px perd les deux mêmes passages." in agir
    # la chaîne montrée à côté rend tous les verdicts de la référence, comme à l'étape 12
    assert rapport["bilan"][a_cote]["verdicts_identiques"] == rapport["bilan"][a_cote]["passages"] == sum(
        protocole["plis"]["passages_de_test"])
    assert all(detail12[a_cote][cle]["verdict"] == p["verdict"] for cle, p in detail12[reference].items())
    assert "rend dans les 4 plis tous les verdicts de la référence" in agir
    assert "où réduire l'image de l'étape 1 ne changeait aucun verdict" in agir
    # ce qui suit, comme le protocole le fixait : rien n'est proposé, le tableau ne change pas
    assert "la chaîne à 320 px n'est pas proposée" in agir and "le tableau du journal ne change pas" in agir
    tableau = journal.split("<!-- debut:journal tableau -->")[1].split("<!-- fin:journal -->")[0]
    assert "étape 13" not in tableau and ETAPES_JOURNAL[13] not in tableau
    assert "Aucune étape n'est déclarée pour l'instant." in suite and "n'est pas confirmée dans les plis" in suite
    # ce que l'étape ne dit pas
    for phrase in ("les passages défectueux des plis sont ceux du test, les mêmes dans chaque pli",
                   "chaque pli n'a qu'un entraînement", "aucun modèle n'a été réentraîné à 320 px",
                   "La mesure vaut pour Core ML INT8 sur cette machine."):
        assert phrase in agir, phrase
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert agir.count("temps réel") == 1 and agir.rstrip().endswith("La chaîne n'est pas présentée comme temps réel.")
    assert "temps réel" not in planifier + realiser + suite
    # « Réaliser » : seize modèles, exportés et mesurés avec le code publié avant la mesure; une mesure courte, sans échec
    empreintes = {m["sha256"] for du_pli in fiche["plis"].values() for etapes in du_pli["modeles"].values()
                  for m in etapes.values()}
    assert len(empreintes) == 16 and "les seize fichiers" in realiser
    code = rapport["meta"]["code"]
    assert code == fiche["meta"]["code"] and not code["modifie"]
    commits = section.split("\nCommits : ")[1]
    assert f"code [`{code['commit'][:7]}`]" in commits and "une fois le protocole et le code dans le dépôt" in realiser
    assert rapport["meta"]["duree_s"] < 15 * 60 and "elle a duré moins d'un quart d'heure" in realiser
    assert not any("echec" in resultat for juge in plis.values() for resultat in juge["chaines"].values())
    assert "aucune chaîne n'a échoué" in realiser and "limite_vues" not in rapport
    for juge in plis.values():
        accord = juge["reference_et_pli_publie"]
        assert accord["verdicts_identiques"] == accord["passages"] == juge["passages_de_test"]
    assert "rend pour chaque passage le verdict que les plis avaient publié à l'étape 0 avec PyTorch" in realiser
    # « Planifier » : ce qui était écrit avant la mesure
    for phrase in ("une seule pièce perdue dans un seul pli suffit à la dire non confirmée",
                   "ce sont les modèles et les seuils qui changent, pas les pièces",
                   "Aucune latence n'est remesurée", "l'adopter serait une autre étape"):
        assert phrase in planifier, phrase
    # les chiffres de la mesure ne sont écrits que par le générateur : aucun n'est recopié à la main
    comptes = {str(bilan[nom]) for nom in ("defectueuses_interceptees", "defectueuses_interceptees_reference",
                                           "defectueuses_jugees", "passages", "verdicts_identiques")}
    for texte in (planifier, realiser, agir):
        assert not comptes & set(re.findall(r"\d+", texte))
    # la fiche du README dit la même décision
    readme = (RACINE / "README.md").read_text()
    carte = readme[readme.index("### Étape 13 : la chaîne à 320 px dans les plis\n"):]
    carte = carte[:carte.index("Les étapes à venir s'ajouteront ici")]
    assert "La chaîne à 320 px n'est pas proposée : la chaîne publiée garde 640 px." in carte
    assert "Les défauts appris restent tous interceptés" in carte and "*16 décembre 2026.*" in carte
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[13]})" in carte
