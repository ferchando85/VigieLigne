"""Étape 13 du journal : la chaîne à 320 px dans les plis (configs/moins_de_pixels_plis.toml).

Le protocole est écrit avant la commande qui mesure : ces tests vérifient qu'il se tient, qu'il ne redéfinit rien de
ce que fixent les étapes 5 et 12, et que ce qu'il dit connu d'avance se retrouve dans les fichiers déjà publiés.
"""
import gzip
import json
import re
import tomllib

import pytest

from inspection.chaine import VERSIONS
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, RACINE, RESULTATS, fichier_decoupage
from scripts.agreger_plis import PLIS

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
