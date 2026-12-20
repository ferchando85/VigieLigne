"""L'étape 16 du journal (un modèle exporté pour un lot de trois images).

D'abord son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 5, 10 et 11, deux
exports s'ajoutent et leurs traitements gardent le lot et l'attente de l'étape 15, les répétitions et leur ordre sont
fixés, la grille de l'étape 15 se lit pour chaque export, et ce qu'il dit connu d'avance se retrouve dans les mesures
publiées de l'étape 15.

Puis la commande, sans Core ML ni jeu de données : l'export avec une bibliothèque d'imitation (les réglages publiés,
la forme fixe de trois images, les deux façons de traverser le réseau), la fiche des modèles, les répétitions avec
des rejeux d'imitation (l'ordre, la reprise, l'échec, l'essai), la synthèse, chaque lecture de la grille pour chaque
export et la lecture de l'étape; un rejeu avec de vrais fils sur un jeu d'imitation; et ce que les pages en écriront,
avant la mesure comme après, sans adoucir aucune lecture."""
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tomllib
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import flux
from inspection import lot_exporte as lot
from inspection import repetitions as rep
from inspection.chemins import RACINE, RESULTATS
from scripts import banc_flux
from scripts import banc_lot_exporte as commande
from scripts import remplir_readme as pages
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures
from tests.imitation import PASSAGES, fabriquer
from tests.test_latence_flux import ChaineDImitation, releve, sans_verifier
from tests.test_un_seul_appel import a_plat

PROTOCOLE = RACINE / "configs" / "lot_exporte.toml"
LECTURES = {"tenu", "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"}
REFERENCE, LOT3, TOURS3 = "coreml_int8", "coreml_int8_lot3", "coreml_int8_tours3"
EXPORTS = (LOT3, TOURS3)
TITRE = "### Étape 16 : un modèle exporté pour un lot de trois images\n"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    """Le protocole de l'étape 11, que celui-ci lit sans rien en redéfinir."""
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_11"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape15():
    return tomllib.loads((PROTOCOLE.parent / "un_seul_appel.toml").read_text())


@pytest.fixture(scope="module")
def etape5(etape11):
    return tomllib.loads((PROTOCOLE.parent / etape11["etape_5"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape10(etape11):
    return tomllib.loads((PROTOCOLE.parent / etape11["etape_10"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def publie(etape5):
    """Le dossier des mesures publiées du découpage de l'étape 5."""
    return RESULTATS / etape5["mesure"]["decoupage"]


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_5_10_et_11(protocole, etape11, etape15, publie):
    assert set(protocole) == {"mesure", "etape_11", "etape_15", "export", "traitements", "repetitions", "ordre", "lecture",
                              "instants_complets"}
    e11, mesure11 = protocole["etape_11"], etape11["mesure"]
    assert e11["protocole"] == flux.PROTOCOLE.name == "latence_flux.toml"
    assert (e11["dossier"], e11["synthese"]) == (mesure11["dossier"], mesure11["synthese"])
    assert (e11["traitement"], e11["arrivee"]) == (etape11["lecture"]["traitement"], etape11["lecture"]["arrivee"])
    assert (publie / e11["dossier"] / e11["synthese"]).exists()
    # l'étape 15 est rappelée à côté : son dossier, sa synthèse et son traitement par lots sont ceux qu'elle a publiés
    e15, mesure15 = protocole["etape_15"], etape15["mesure"]
    assert (e15["dossier"], e15["synthese"], e15["detail"]) == (mesure15["dossier"], mesure15["synthese"], mesure15["detail"])
    assert e15["traitement"] == etape15["traitements"]["lu"] and (publie / e15["dossier"] / e15["synthese"]).exists()
    # tout s'écrit dans un dossier à part : aucun fichier des étapes 0, 5, 10, 11 et 15 n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == "lot_exporte" and mesure["etape_du_journal"] == 16
    assert mesure["dossier"] not in (mesure11["dossier"], mesure15["dossier"], etape11["etape_10"]["dossier"])
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)} | {
        mesure["synthese"], mesure["modeles"]}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz", "synthese.json",
                       "modeles.json"}
    assert mesure["commande"] == "python scripts/banc_lot_exporte.py"
    texte = a_plat(PROTOCOLE.read_text())
    assert "ce fichier les lit dans configs/latence_flux.toml et n'en redéfinit aucun" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte
    assert "le tableau du journal ne change pas dans cette étape" in texte
    assert "Le résumé du README n'est pas modifié dans cette étape." in texte


def test_deux_exports_et_un_traitement_par_export_avec_le_lot_et_l_attente_de_l_etape_15(protocole, etape11, etape15,
                                                                                        etape5, publie):
    t, export = protocole["traitements"], protocole["export"]
    assert set(t) == {"reference", "lus", *EXPORTS} and (t["reference"], t["lus"]) == (REFERENCE, list(EXPORTS))
    assert export["noms"] == t["lus"] == protocole["lecture"]["traitements"]
    # la référence n'est pas réécrite ici : une image à la fois, telle que le protocole de l'étape 11 la fixe
    reference = etape11["traitements"][REFERENCE]
    assert t["reference"] == protocole["etape_11"]["traitement"] and reference["lot_max"] == 1
    # l'export reprend le moteur et la précision de la référence, et rien d'autre que le lot ne s'y règle
    assert (export["moteur"], export["precision"]) == (etape5["moteur"]["nom"], "int8")
    assert f"{export['moteur']}_{export['precision']}" == reference["moteur"] == REFERENCE
    assert set(export) == {"moteur", "precision", "lot", "dossier_des_modeles", "noms", *EXPORTS}
    assert export["lot"] == etape11["flux"]["cameras"] == 3
    assert [export[nom] for nom in EXPORTS] == [{"passage": "ensemble", "suffixe": "lot3"},
                                                {"passage": "a_tour_de_role", "suffixe": "tours3"}]
    # les modèles s'exportent hors du dépôt, dans un dossier à eux, à côté de ceux de l'étape 10
    assert export["dossier_des_modeles"] != rep.DOSSIER_DES_MODELES
    # le lot et son attente sont ceux de l'étape 15, donc de l'inspection en direct publiée à l'étape 0
    lots15 = etape15["traitements"][etape15["traitements"]["lu"]]
    for nom in EXPORTS:
        assert set(t[nom]) == {"moteur", "lot_max", "regroupement_ms", "lot_fixe"} and t[nom]["moteur"] == nom
        assert (t[nom]["lot_max"], t[nom]["regroupement_ms"]) == (lots15["lot_max"], lots15["regroupement_ms"]) == (3, 10.0)
        assert t[nom]["lot_fixe"] == export["lot"]
    texte = a_plat(PROTOCOLE.read_text())
    assert "ils ne sont pas ajustés pour cette mesure, et aucune autre valeur n'est essayée" in texte
    assert "est complété par des images noires, dont le résultat est jeté : il coûte un lot entier" in texte
    # la forme des modèles est celle de la fiche de l'étape 10, et les sorties sont celles des modèles publiés
    e10 = etape11["etape_10"]
    formes = json.loads((publie / e10["dossier"] / e10["modeles"]).read_text())["formes_fixes"]
    assert (formes["etape1"], formes["etape2"]) == ([480, 640], [640, 640])
    assert "Comme les modèles publiés, ils rendent les sorties brutes du réseau" in texte
    assert "une entrée de forme (3, 3, hauteur, largeur) au lieu de dimensions libres, et rien d'autre n'est changé" in texte
    # ce que le protocole rappelle de l'étape 15 y est écrit
    assert "Ce n'est pas un modèle exporté pour un tenseur de trois images" in a_plat(
        (PROTOCOLE.parent / "un_seul_appel.toml").read_text())
    assert "L'étape 15 l'écrivait : un modèle exporté pour un lot n'était pas essayé." in texte
    # une seule arrivée : celle de caméras qui regardent la même pièce
    assert protocole["etape_11"]["arrivee"] == protocole["lecture"]["arrivee"] == "simultanee"
    # ce qui a été vu avant la mesure est dit, sans durée : un export rend les détections publiées, l'autre non
    assert "l'export « tours3 » rend, pour chaque image, les détections des modèles publiés" in texte
    assert "L'export « lot3 » ne les rend pas toutes" in texte and "« lot3 » est mesuré quand même, tel quel" in texte
    assert "il est lu « non suivi » et n'est pas proposé, quelle que soit sa durée" in texte
    assert "Aucune durée n'a été relevée à cette occasion." in texte


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole, etape11):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    t, arrivee = protocole["traitements"], protocole["etape_11"]["arrivee"]
    noms = [t["reference"], *t["lus"]]
    assert noms == [REFERENCE, LOT3, TOURS3]
    assert nombre == 5 == etape11["repetitions"]["nombre"] == len(ordre["repetitions"])
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    # chaque répétition rejoue les trois traitements, une fois chacun
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # l'ordre de la première répétition est celui du tirage annoncé; chaque suivante commence un cran plus loin
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 16 and "random.Random(16).sample(traitements, 3)" in ordre["tirage"]
    assert ordre["repetitions"] == [[f"{premiere[(rang + cran) % 3]}/{arrivee}" for rang in range(3)]
                                    for cran in range(nombre)]
    # aucun traitement n'est toujours rejoué à la même place
    for place in range(3):
        assert {repetition[place] for repetition in ordre["repetitions"]} == {f"{nom}/{arrivee}" for nom in noms}


def test_la_grille_est_celle_de_l_etape_15_lue_pour_chaque_export(protocole, etape11, etape15):
    lecture, lecture15 = protocole["lecture"], etape15["lecture"]
    assert (lecture["traitements"], lecture["reference"]) == (list(EXPORTS), REFERENCE)
    assert (lecture["duree"], lecture["centile"]) == (lecture15["duree"], lecture15["centile"]) == ("total", 95)
    assert lecture["conditions"] == lecture15["conditions"] == [*flux.CONDITIONS, "plus_court"]
    assert set(lecture) == {"traitements", "reference", "arrivee", "duree", "centile", "conditions", "etape",
                            *lecture["conditions"], *LECTURES}
    # les mots de l'étape 15, sans « par lots » : chaque export se lit face à la référence
    for cle in ("aucune_image_perdue", "memes_verdicts", "avant_l_image_suivante", "budget_par_image", "tenu",
                "plus_court_budget_depasse", "pas_plus_court"):
        assert lecture[cle] == lecture15[cle]
    assert lecture["plus_court"] == lecture15["plus_court"].replace("du traitement par lots", "du traitement")
    assert lecture["non_suivi"] == lecture15["non_suivi"].replace("du traitement par lots", "du traitement")
    assert "incomplète si la lecture d'un des deux exports l'est; sinon la meilleure des deux" in lecture["etape"]
    a_cote = protocole["instants_complets"]
    assert a_cote["images"] == 3 and a_cote["plus_court"] == "sur les seules images des instants complets, " + lecture["plus_court"]
    texte = a_plat(PROTOCOLE.read_text())
    assert math.comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "il suffit qu'un export le fasse sans changer les verdicts" in texte
    assert "La lecture « tenu » n'est donc pas attendue" in texte
    assert "Rien ne garantit qu'un modèle exporté pour trois images coûte moins que trois calculs" in texte
    assert "La lecture de l'étape ne se fait pas sur ce constat." in texte
    assert "Aucune évaluation hors ligne n'est refaite avec eux" in texte


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, etape11, publie):
    e15, texte, plage = protocole["etape_15"], a_plat(PROTOCOLE.read_text()), pages._flux_plage
    s = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())
    arrivee, budget = protocole["etape_11"]["arrivee"], pages.nombre(s["budget_ms_par_image"], 1)
    seule, lots = (s["combinaisons"][f"{nom}/{arrivee}"] for nom in (REFERENCE, e15["traitement"]))
    # la question : ce que l'étape 15 a mesuré pour le lot donné aux modèles exportés pour une image
    assert (f"le lot coûtait près de trois calculs, {plage(lots['calcul']['mediane'])} à la médiane contre "
            f"{plage(seule['calcul']['mediane'])} pour une image. Le 95e centile du total restait de "
            f"{plage(lots['total']['p95'])}, contre {plage(seule['total']['p95'])} une image à la fois, pour un budget de "
            f"{budget} ms.") in texte
    assert all(2.8 < a / b < 3.0 for a, b in zip(lots["calcul"]["mediane"], seule["calcul"]["mediane"]))
    # l'arithmétique du budget : le lot entier en 22 ms environ, soit 7 ms par image, quand une image en prend 15
    assert (f"Une image à la fois, le calcul prend {plage(seule['calcul']['mediane'])} à la médiane : pour que le 95e "
            f"centile du total tienne dans {budget} ms, il faudrait le lot entier en 22 ms environ, soit 7 ms par "
            "image") in texte
    assert int(s["budget_ms_par_image"]) == 22 and int(s["budget_ms_par_image"] / 3) == 7
    # les instants du test : complets ou non, d'après le détail publié de l'étape 15
    complets, incomplets = (lots["instants"][groupe] for groupe in ("complets", "incomplets"))
    assert set(complets["instants"]) == {713} and set(incomplets["instants"]) == {926 - 713}
    assert set(incomplets["images"]) == {283} and set(lots["images"]["traitees"]) == {2422}
    assert ("713 instants sur 926 en ont trois, soit 283 images sur 2 422 dans un instant incomplet") in texte
    assert "Rien de tout cela n'est une mesure de cette étape." in texte


# ------------------------------------------------------------------ la commande, avec des rejeux d'imitation
INSTANTS = 12                       # instants par passage dans le rejeu d'imitation : dix à trois images, un à deux, un à une
IMAGES = 10 * 3 + 2 + 1             # images par passage
CALCUL = {REFERENCE: 14.0, LOT3: 21.0, TOURS3: 30.0}     # le calcul d'une image seule; celui d'un lot, avec chaque export
BOUCLE = 0.3                        # ce que la boucle ajoute au calcul, en ms
ATTENTE = 15.0                      # ce qu'attend dans la file l'image d'un lot qui ne se complète pas
FORMES = {"etape1": [3, 3, 480, 640], "etape2": [3, 3, 640, 640]}
OPERATIONS = {LOT3: 280, TOURS3: 840}


def fiche_d_imitation(protocole):
    """La fiche des modèles qu'un export aurait écrite, sans rien exporter."""
    export = protocole["export"]
    return {"lot": export["lot"], "dossier": f"poids/supervised_all/{export['dossier_des_modeles']}",
            "formes": {"etape1": [480, 640], "etape2": [640, 640]},
            "modeles": {nom: {etape: {"fichier": f"{etape}_{nom}.mlpackage", "sha256": hashlib.sha256(
                f"{nom}/{etape}".encode()).hexdigest(), "passage": export[nom]["passage"], "entree": FORMES[etape],
                "sortie": [3, 5, 6300] if etape == "etape1" else [3, 7, 8400],
                "unites_de_calcul": {"chargement": "CPU_AND_NE", "operations": {"moteur_neuronal": OPERATIONS[nom]}}}
                for etape in lot.ETAPES} for nom in export["noms"]}}


def faux_rejeu(calcul=None, attente=ATTENTE, echecs=(), ecartees=None, verdicts=None, retards=None):
    """Un remplaçant de lot_exporte.executer_dans_un_processus : ce qu'un rejeu relèverait si une image seule prenait
    `calcul[coreml_int8]` ms et un lot de trois `calcul[<export>]` ms (plus 0,01 ms par répétition). Un lot incomplet
    est complété : il coûte un lot entier, et ses images attendent `attente` ms dans la file. echecs, ecartees,
    verdicts, retards : par (traitement, rang de la répétition)."""
    calcul, appels = {**CALCUL, **(calcul or {})}, {}

    def executer(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
        rang = appels[traitement] = appels.get(traitement, 0) + 1
        if (traitement, rang) in echecs:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        reglage = protocole["traitements"][traitement]
        attendus = lot.verdicts_hors_ligne(*PROTOCOLES, etape5)[1][reglage["moteur"]]
        cles, une, par_image, lots, tic = sorted(attendus)[:limite], calcul[traitement] + 0.01 * rang, [], [], 0
        for _ in cles:
            for instant in range(INSTANTS):
                tic += 1
                taille = min(3, INSTANTS - instant)            # les deux derniers instants : deux images, puis une
                if reglage["lot_max"] > 1:                     # un seul appel, toujours pour un lot entier
                    file = 1.0 if taille == 3 else attente
                    lots.append(taille)
                    par_image += [[tic, camera, file, une, file + une + BOUCLE] for camera in range(taille)]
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
                "materiel": "Imitation (processeur et moteur neuronal)", "seuil": seuil, "debut": "2026-12-19 20:00:00",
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


PROTOCOLES = lot.charger_protocoles()[:2]           # (protocole de l'étape 16, protocole de l'étape 11)
PREMIER_PASSAGE_DEFECTUEUX = "connector/NOK/closed_shutter/2/exp_20250812_154632"


def attendu(traitement, rang, calcul=None, attente=ATTENTE):
    """Ce que le rejeu d'imitation donne à la répétition `rang` : le 95e centile du total de toutes les images, et
    celui des seules images des instants complets."""
    une = {**CALCUL, **(calcul or {})}[traitement] + 0.01 * rang
    if traitement == REFERENCE:                     # trois images sur dix sont servies troisièmes
        return {"p95": round(3 * (une + BOUCLE), 2), "complets": round(3 * (une + BOUCLE), 2)}
    complet, incomplet = 1.0 + une + BOUCLE, attente + une + BOUCLE
    return {"p95": round(max(complet, incomplet), 2), "complets": round(complet, 2)}   # plus de 5 images sur 100 attendent


def preparer(protocole, etape11, etape5, racine, fiche=True):
    """Ce que l'étape relit des étapes 10, 11 et 15, copié dans `racine`, et la fiche des modèles d'un export
    d'imitation : rend le dossier où la mesure s'écrira."""
    decoupage, e10, e11, e15 = etape5["mesure"]["decoupage"], etape11["etape_10"], protocole["etape_11"], protocole["etape_15"]
    for dossier, fichiers in ((e10["dossier"], (e10["modeles"], e10["seuils_et_verdicts"], e10["detail"], "synthese.json")),
                              (e11["dossier"], (e11["synthese"],)), (e15["dossier"], (e15["synthese"],))):
        (racine / decoupage / dossier).mkdir(parents=True, exist_ok=True)
        for fichier in fichiers:
            shutil.copy(RESULTATS / decoupage / dossier / fichier, racine / decoupage / dossier / fichier)
    dossier = lot.dossier_des_mesures(protocole, etape5, racine)
    if fiche:
        dossier.mkdir(parents=True, exist_ok=True)
        (dossier / protocole["mesure"]["modeles"]).write_text(json.dumps(fiche_d_imitation(protocole)))
    return dossier


def mesurer(protocole, etape11, etape5, racine, executer=None, **options):
    return lot.mesurer(protocole, etape5, etape11, racine, travail=racine / "travail",
                       executer=executer or faux_rejeu(), relever=releve(), verifier=sans_verifier,
                       verifier_les_exports=sans_verifier, **options)


@pytest.fixture()
def mesure_faite(protocole, etape11, etape5, etape10, tmp_path):
    """Les 5 répétitions d'imitation, et leur synthèse."""
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path)
    synthese, verifies = lot.relire(protocole, etape5, etape10, etape11, tmp_path)
    return tmp_path, dossier, synthese, verifies


def test_les_fonctions_de_l_etape_11_lisent_son_protocole_et_un_traitement_par_export(protocole, etape11, etape5, etape10):
    assert lot.charger_protocoles() == (protocole, etape11, etape5, etape10)
    assert lot.traitements(protocole) == [REFERENCE, LOT3, TOURS3] and lot.PROTOCOLE == PROTOCOLE
    # les deux façons de traverser le réseau, le nom des fichiers exportés, la forme lue dans la fiche de l'étape 10
    assert [protocole["export"][nom]["passage"] for nom in EXPORTS] == [lot.ENSEMBLE, lot.A_TOUR_DE_ROLE] == list(lot.PASSAGES)
    assert [lot.nom_du_modele(protocole, etape5["poids"][etape], LOT3) for etape in lot.ETAPES] == [
        "etape1_int8_lot3.mlpackage", "etape2_type_int8_lot3.mlpackage"]
    assert lot.nom_du_modele(protocole, etape5["poids"]["etape1"], TOURS3) == "etape1_int8_tours3.mlpackage"
    assert lot.formes_de_l_etape_10(protocole, etape11, etape5) == {"etape1": (480, 640), "etape2": (640, 640)}
    # la grille : de la meilleure lecture à la moins bonne, puis « incomplète »
    assert lot.ORDRE_DES_LECTURES == (lot.TENU, lot.PLUS_COURT, lot.PAS_PLUS_COURT, lot.NON_SUIVI)
    assert set(lot.LECTURES) == LECTURES
    fusion = lot.protocole_du_flux(protocole, etape11)
    # de l'étape 11, tels quels : le flux, la chaîne, les étapes 5 et 10, l'état de la machine et la précision
    for cle in ("flux", "etape_5", "etape_10", "etat_de_la_machine"):
        assert fusion[cle] is etape11[cle]
    assert fusion["lecture"]["precision_ms"] == etape11["lecture"]["precision_ms"] == 0.1
    assert fusion["traitements"][REFERENCE] is etape11["traitements"][REFERENCE]
    # de cette étape : le dossier des mesures, un traitement par export, les répétitions et leur ordre
    assert fusion["mesure"] is protocole["mesure"] and fusion["ordre"] is protocole["ordre"]
    assert fusion["traitements"]["noms"] == lot.traitements(protocole) == [REFERENCE, LOT3, TOURS3]
    assert all(fusion["traitements"][nom] is protocole["traitements"][nom] for nom in EXPORTS)
    assert flux.combinaisons(fusion) == [lot.combinaison(protocole, nom) for nom in lot.traitements(protocole)] == [
        f"{nom}/simultanee" for nom in (REFERENCE, LOT3, TOURS3)]
    assert fusion["arrivees"]["decalage_en_periodes"] == {"simultanee": [0.0, 0.0, 0.0]}
    assert lot.moteur_de_la_reference(protocole, etape11) == REFERENCE
    # une référence qui ne serait pas le traitement lu à l'étape 11, une arrivée inconnue, un traitement qui ne
    # charge pas son export, un lot qui n'est pas celui de l'export : arrêt
    def change(section, **valeurs):
        return {**protocole, section: {**protocole[section], **valeurs}}
    with pytest.raises(lot.Arret, match="n'est pas le traitement que la grille de l'étape 11 lisait"):
        lot.protocole_du_flux(change("traitements", reference="coreml_fp16"), etape11)
    with pytest.raises(lot.Arret, match="n'est pas une arrivée de l'étape 11"):
        lot.protocole_du_flux(change("etape_11", arrivee="en_rafale"), etape11)
    with pytest.raises(lot.Arret, match="ne sont pas les exports du protocole"):
        lot.protocole_du_flux(change("traitements", lus=[TOURS3]), etape11)
    autre = change("traitements", **{LOT3: {**protocole["traitements"][LOT3], "moteur": REFERENCE}})
    with pytest.raises(lot.Arret, match="ne charge pas les modèles de l'export du même nom"):
        lot.protocole_du_flux(autre, etape11)
    autre = change("traitements", **{TOURS3: {**protocole["traitements"][TOURS3], "lot_fixe": 2}})
    with pytest.raises(lot.Arret, match="n'est pas celui de l'export : une image par caméra"):
        lot.protocole_du_flux(autre, etape11)
    # tout s'écrit dans un dossier à part, et le travail hors du dépôt publié
    assert lot.dossier_des_mesures(protocole, etape5) == RESULTATS / etape5["mesure"]["decoupage"] / "lot_exporte"
    assert lot.dossier_de_travail().name == "lot_exporte" != flux.dossier_de_travail().name
    # les exports gardent le seuil et les verdicts hors ligne de la référence : rien n'est réévalué
    etape10_lue, verdicts = lot.verdicts_hors_ligne(protocole, etape11, etape5)
    assert set(verdicts) == {REFERENCE, LOT3, TOURS3} and verdicts[LOT3] is verdicts[TOURS3] is verdicts[REFERENCE]
    assert set(etape10_lue["seuils"]) == {REFERENCE} and len(verdicts[REFERENCE]) == 25
    # le rejeu reçoit, pour les modèles exportés, la forme de l'étape 1 plutôt que son plus grand côté
    assert lot.tailles_du_rejeu(protocole, etape11, etape5, REFERENCE) is None
    assert lot.tailles_du_rejeu(protocole, etape11, etape5, TOURS3) == ([480, 640], 640)


@pytest.mark.parametrize("passage", lot.PASSAGES)
def test_l_export_garde_les_reglages_publies_et_fixe_la_forme_de_trois_images(tmp_path, monkeypatch, passage):
    """Avec une bibliothèque d'imitation : ce que l'export lui demande, et ce que la conversion reçoit."""
    torch = pytest.importorskip("torch")
    recus = {}

    def conversion_de_la_bibliotheque(model, inputs, im, *arguments, **options):
        recus.update(model=model, inputs=inputs, im=im)
        return "converti"

    class FauxYOLO:
        def __init__(self, poids):
            recus["poids"] = Path(poids)

        def export(self, **options):
            recus["options"] = options
            # la bibliothèque appelle sa conversion par le nom du module : c'est ce nom que l'export remplace
            im = torch.zeros(options["batch"], 3, *options["imgsz"])
            recus["rendu"] = sys.modules["ultralytics.utils.export.coreml"].torch2coreml(
                torch.nn.Identity(), ["entrée aux dimensions libres"], im)
            produit = recus["poids"].with_suffix(".mlpackage")
            produit.mkdir()
            (produit / "Manifest.json").write_text("{}")
            return str(produit)
    faux = {nom: types.ModuleType(nom) for nom in ("ultralytics", "ultralytics.utils", "ultralytics.utils.export",
                                                   "ultralytics.utils.export.coreml", "coremltools")}
    faux["ultralytics"].YOLO, faux["ultralytics"].utils = FauxYOLO, faux["ultralytics.utils"]
    faux["ultralytics.utils"].export = faux["ultralytics.utils.export"]
    faux["ultralytics.utils.export"].coreml = faux["ultralytics.utils.export.coreml"]
    faux["ultralytics.utils.export.coreml"].torch2coreml = conversion_de_la_bibliotheque
    faux["coremltools"].TensorType = lambda nom, shape: ("TensorType", nom, shape)
    for nom, module in faux.items():
        monkeypatch.setitem(sys.modules, nom, module)
    poids = tmp_path / "poids" / "etape1.pt"
    poids.parent.mkdir()
    poids.write_bytes(b"poids")
    (tmp_path / "modeles").mkdir()
    cible = tmp_path / "modeles" / "etape1_int8_x.mlpackage"
    lot.exporter_pour_trois_images(poids, (480, 640), 3, cible, passage)
    # les réglages du banc de l'étape 5, sauf le lot : la bibliothèque n'exporte un lot qu'avec « dynamic »
    publies = lot.options_export("coreml", "int8", (480, 640), None, 0.5, "cpu")
    assert recus["options"] == {**publies, "batch": 3, "dynamic": True} and publies["batch"] == 1
    assert "nms" not in recus["options"] and recus["options"]["imgsz"] == [480, 640]
    # la conversion reçoit une forme fixe de trois images à la place des dimensions libres
    assert recus["inputs"] == [("TensorType", "image", (3, 3, 480, 640))] and recus["rendu"] == "converti"
    # ensemble : le réseau tel quel; à tour de rôle : chaque image le traverse seule, et les sorties sont mises bout à bout
    images = torch.arange(3.0).reshape(3, 1, 1, 1) * torch.ones(3, 3, 4, 4)
    if passage == lot.ENSEMBLE:
        assert isinstance(recus["model"], torch.nn.Identity)
    else:
        vus = []

        class Reseau(torch.nn.Module):
            def forward(self, x):
                vus.append(tuple(x.shape))
                return x * 2
        a_tour_de_role = type(recus["model"])(Reseau())
        assert torch.equal(a_tour_de_role(images), images * 2) and vus == [(1, 3, 4, 4)] * 3
    # le modèle est rangé à sa place; l'export s'est fait sur une copie des poids, et rien ne reste à côté d'eux
    assert (cible / "Manifest.json").exists() and recus["poids"].name == "etape1.pt" and recus["poids"] != poids
    assert sorted(f.name for f in poids.parent.iterdir()) == ["etape1.pt"]
    assert sorted(f.name for f in cible.parent.iterdir()) == [cible.name]
    # la conversion de la bibliothèque est remise en place, même si l'export échoue
    assert sys.modules["ultralytics.utils.export.coreml"].torch2coreml is conversion_de_la_bibliotheque
    monkeypatch.setattr(FauxYOLO, "export", lambda self, **options: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        lot.exporter_pour_trois_images(poids, (480, 640), 3, tmp_path / "modeles" / "autre.mlpackage", passage)
    assert sys.modules["ultralytics.utils.export.coreml"].torch2coreml is conversion_de_la_bibliotheque
    assert sorted(f.name for f in cible.parent.iterdir()) == [cible.name]


def test_les_modeles_sont_exportes_une_fois_avec_leur_fiche(protocole, etape11, etape5, tmp_path, monkeypatch):
    dossier = preparer(protocole, etape11, etape5, tmp_path, fiche=False)
    poids = {etape: tmp_path / "poids" / etape5["poids"][etape] for etape in lot.ETAPES}
    poids["etape1"].parent.mkdir()
    for chemin in poids.values():
        chemin.write_bytes(chemin.name.encode())
    monkeypatch.setattr(rep, "verifier_les_poids", lambda e5, dossier_poids=None: poids)
    exportes = []

    def exporter(source, forme, taille, cible, passage, moteur, precision):
        exportes.append((Path(source).name, tuple(forme), taille, cible.name, passage, moteur, precision))
        cible.mkdir()
        (cible / "Manifest.json").write_text(cible.name)

    def decrire(modele):
        return {"entree": FORMES["etape1" if modele.name.startswith("etape1") else "etape2"], "sortie": [3, 5, 6300],
                "fiche_de_la_bibliotheque": {"batch": "3", "end2end": "False"}}

    def unites(modele):
        return {"chargement": "CPU_AND_NE", "operations": {"moteur_neuronal": 280}}
    options = dict(exporter=exporter, decrire=decrire, unites=unites)
    fiche = lot.exporter_les_modeles(protocole, etape5, etape11, tmp_path, **options)
    # deux exports, les deux étapes de la chaîne pour chacun, à la forme des modèles de l'étape 10
    assert exportes == [("etape1.pt", (480, 640), 3, "etape1_int8_lot3.mlpackage", "ensemble", "coreml", "int8"),
                        ("etape2_type.pt", (640, 640), 3, "etape2_type_int8_lot3.mlpackage", "ensemble", "coreml", "int8"),
                        ("etape1.pt", (480, 640), 3, "etape1_int8_tours3.mlpackage", "a_tour_de_role", "coreml", "int8"),
                        ("etape2_type.pt", (640, 640), 3, "etape2_type_int8_tours3.mlpackage", "a_tour_de_role", "coreml",
                         "int8")]
    assert fiche == json.loads((dossier / "modeles.json").read_text()) == lot.lire_la_fiche(protocole, etape5, tmp_path)
    assert (fiche["lot"], fiche["formes"], fiche["dossier"]) == (3, {"etape1": [480, 640], "etape2": [640, 640]},
                                                                 "poids/supervised_all/lot_exporte")
    assert fiche["meta"]["commande"] == "python scripts/banc_lot_exporte.py exporter"
    assert fiche["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
    assert fiche["int8"] == json.loads((RESULTATS / "supervised_all" / "coreml_repetitions" / "modeles.json").read_text())["int8"]
    modele = fiche["modeles"][TOURS3]["etape1"]
    assert set(modele) == {"fichier", "sha256", "taille_mo", "export_s", "passage", "entree", "sortie",
                           "fiche_de_la_bibliotheque", "unites_de_calcul"}
    assert (modele["fichier"], modele["passage"], modele["entree"]) == ("etape1_int8_tours3.mlpackage", "a_tour_de_role",
                                                                         [3, 3, 480, 640])
    assert modele["sha256"] == rep.empreinte(tmp_path / "poids" / "lot_exporte" / modele["fichier"])
    assert "/" not in json.dumps(fiche["modeles"])              # aucun chemin de la machine
    # la fiche existe : rien n'est refait, des répétitions déjà mesurées ne porteraient plus sur les mêmes fichiers
    with pytest.raises(lot.Arret, match="déjà exportés"):
        lot.exporter_les_modeles(protocole, etape5, etape11, tmp_path, **options)
    assert len(exportes) == 4
    # les fichiers sur le disque sont ceux de la fiche : un fichier changé ou manquant arrête la répétition
    chemins = lot.verifier_les_modeles(fiche, etape5)
    assert chemins[LOT3]["etape2"] == tmp_path / "poids" / "lot_exporte" / "etape2_type_int8_lot3.mlpackage"
    (chemins[LOT3]["etape2"] / "Manifest.json").write_text("autre")
    with pytest.raises(lot.Arret, match="n'est plus le fichier de la fiche"):
        lot.verifier_les_modeles(fiche, etape5)
    shutil.rmtree(chemins[LOT3]["etape2"])
    with pytest.raises(lot.Arret, match="manque : les modèles de la fiche ne sont plus tous là"):
        lot.verifier_les_modeles(fiche, etape5)
    # sans la fiche, un modèle déjà là n'est pas remplacé
    (dossier / "modeles.json").unlink()
    with pytest.raises(lot.Arret, match="existe déjà dans le dossier des modèles de cette étape, sans sa fiche"):
        lot.exporter_les_modeles(protocole, etape5, etape11, tmp_path, **options)
    # et sans fiche, rien ne se mesure
    with pytest.raises(lot.Arret, match="les modèles de cette étape ne sont pas exportés"):
        mesurer(protocole, etape11, etape5, tmp_path)


def test_un_lot_incomplet_est_complete_par_des_images_noires_dont_le_resultat_est_jete():
    from inspection.chaine import ChaineInspection
    recus = []

    class Modele:
        def predict(self, images, **options):
            recus.append(([int(image.max()) for image in images], options))
            return [f"résultat {rang}" for rang in range(len(images))]
    chaine = object.__new__(ChaineInspection)
    chaine.appareil, image = "cpu", np.full((4, 6, 3), 200, dtype=np.uint8)
    # un modèle exporté pour un lot de trois : une ou deux images sont complétées, quatre vont jusqu'à six
    chaine.lot_fixe = 3
    for nombre, complet in ((1, 3), (2, 3), (3, 3), (4, 6)):
        rendus = chaine._predire_lot(Modele(), [image] * nombre, [480, 640], 0.1)
        assert rendus == [f"résultat {rang}" for rang in range(nombre)]
        assert recus[-1][0] == [200] * nombre + [0] * (complet - nombre)
        assert recus[-1][1] == {"imgsz": [480, 640], "conf": 0.1, "device": "cpu", "verbose": False}
    # un modèle exporté pour une image : rien n'est ajouté
    chaine.lot_fixe = None
    chaine._predire_lot(Modele(), [image] * 2, 640, 0.1)
    assert recus[-1][0] == [200, 200]


def test_les_repetitions_suivent_l_ordre_ecrit_et_chaque_export_garde_le_seuil_de_la_reference(protocole, etape11,
                                                                                              etape5, tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    publie = {f: f.read_bytes() for f in (tmp_path / etape5["mesure"]["decoupage"]).rglob("*") if f.is_file()}
    faits = mesurer(protocole, etape11, etape5, tmp_path)
    assert [r["numero"] for r in faits] == [1, 2, 3, 4, 5] and all(r["complete"] for r in faits)
    lu = lot.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, tmp_path)
    fiche = fiche_d_imitation(protocole)
    for rapport in faits:
        ordre = protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["ordre"] == ordre == [f"{e['traitement']}/{e['arrivee']}" for e in rapport["executions"]]
        assert [e["rang"] for e in rapport["executions"]] == [1, 2, 3] and "limite_passages" not in rapport
        # la référence charge les fichiers de l'étape 10, chaque export les siens
        assert {e["moteur"] for e in rapport["executions"]} == set(rapport["modeles"]) == {REFERENCE, LOT3, TOURS3}
        assert rapport["modeles"][REFERENCE] == {etape: modele["sha256"]
                                                 for etape, modele in lu["fiche"]["modeles"][REFERENCE].items()}
        assert all(rapport["modeles"][nom] == {etape: modele["sha256"] for etape, modele in fiche["modeles"][nom].items()}
                   for nom in EXPORTS)
        # le seuil est celui que la référence a choisi à l'étape 10, pour les trois traitements
        assert {e["seuil"] for e in rapport["executions"]} == {lu["seuils"][REFERENCE]} == set(lu["seuils"].values())
        assert rapport["meta"]["commande"] == "python scripts/banc_lot_exporte.py mesurer"
        assert rapport["meta"]["protocole"] == PROTOCOLE.name and "materiel_de_la_reference" not in rapport
        assert rapport["budget_ms_par_image"] == 22.2 and rapport["periode_ms"] == 66.7
    par_traitement = {e["traitement"]: e for e in faits[0]["executions"]}
    seule, ensemble, tours = (par_traitement[nom] for nom in (REFERENCE, LOT3, TOURS3))
    assert seule["images"]["traitees"] == ensemble["images"]["traitees"] == 25 * IMAGES == tours["total_ms"]["mesures"]
    for nom, execution in par_traitement.items():
        assert execution["total_ms"]["p95"] == attendu(nom, 1)["p95"]
        assert execution["conditions"] == {"aucune_image_perdue": True, "memes_verdicts": True,
                                           "avant_l_image_suivante": True, "budget_par_image": False}
    # la taille des lots est publiée, avant qu'ils soient complétés; chaque image d'un lot porte la durée du lot entier
    assert ensemble["lots"] == tours["lots"] == {"nombre": 25 * INSTANTS, "taille_moyenne": 2.75} and "lots" not in seule
    assert tours["calcul_ms"]["mediane"] == round(CALCUL[TOURS3] + 0.01, 2)
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        [f"repetition_{n}.json" for n in range(1, 6)] + [f"detail_{n}.json.gz" for n in range(1, 6)] + ["modeles.json"])
    # relancée, la commande ne refait aucune répétition complète, quoi que le rejeu donnerait cette fois
    avant = {f.name: f.read_bytes() for f in dossier.iterdir()}
    assert mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(calcul={TOURS3: 5.0})) == []
    assert {f.name: f.read_bytes() for f in dossier.iterdir()} == avant
    # aucun fichier des étapes 10, 11 et 15 n'est réécrit, ni la fiche des modèles
    assert all(f.read_bytes() == contenu for f, contenu in publie.items())


def test_une_repetition_interrompue_est_refaite_et_un_essai_s_ecrit_hors_des_mesures(protocole, etape11, etape5, etape10,
                                                                                   tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    # un essai ne compte pas comme une répétition : il s'écrit dans le dossier de travail
    faits = mesurer(protocole, etape11, etape5, tmp_path, limite=2)
    assert len(faits) == 1 and faits[0]["limite_passages"] == 2 and len(faits[0]["executions"]) == 3
    assert sorted(f.name for f in dossier.iterdir()) == ["modeles.json"]
    assert (tmp_path / "travail" / "essai" / "repetition_1.json").exists()
    appels, complet = {"n": 0}, faux_rejeu()

    def panne(*arguments, **options):
        appels["n"] += 1
        if appels["n"] > 2 * 3 + 1:                     # la machine est reprise pendant la troisième répétition
            raise KeyboardInterrupt
        return complet(*arguments, **options)
    with pytest.raises(KeyboardInterrupt):
        mesurer(protocole, etape11, etape5, tmp_path, executer=panne)
    interrompue = json.loads((dossier / "repetition_3.json").read_text())
    assert not interrompue["complete"] and len(interrompue["executions"]) == 1
    synthese, _ = lot.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["repetitions_mesurees"] == 2 and synthese["lecture"]["etape"] == lot.INCOMPLETE
    assert [r["numero"] for r in mesurer(protocole, etape11, etape5, tmp_path)] == [3, 4, 5]
    # rien n'est effacé : le rapport de la répétition abandonnée reste à côté
    assert json.loads((dossier / "repetition_3_abandonnee_1.json").read_text()) == interrompue
    synthese, _ = lot.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["repetitions_mesurees"] == 5 and synthese["lecture"]["etape"] == lot.PLUS_COURT


def test_la_synthese_met_les_trois_traitements_cote_a_cote_et_lit_chaque_export(protocole, etape11, etape5, etape10,
                                                                               mesure_faite, publie):
    racine, dossier, synthese, verifies = mesure_faite
    assert synthese["lecture"] == {
        "reference": REFERENCE, "arrivee": "simultanee", "precision_ms": 0.1,
        "selon_la_grille_de_l_etape_11": {REFERENCE: flux.SUIVI, LOT3: flux.SUIVI, TOURS3: flux.SUIVI},
        "traitements": {LOT3: {"plus_court": True, "lecture": lot.PLUS_COURT},
                        TOURS3: {"plus_court": False, "lecture": lot.PAS_PLUS_COURT}},
        "etape": lot.PLUS_COURT, "retenus": [LOT3]}
    assert list(synthese["combinaisons"]) == [f"{nom}/simultanee" for nom in (REFERENCE, LOT3, TOURS3)]
    seule, ensemble, tours = synthese["combinaisons"].values()
    for nom, c in ((REFERENCE, seule), (LOT3, ensemble), (TOURS3, tours)):
        assert c["total"]["p95"] == [attendu(nom, rang)["p95"] for rang in range(1, 6)]
        assert (c["mesurees"], c["echecs"]) == (5, 0)
        complets, incomplets = c["instants"]["complets"], c["instants"]["incomplets"]
        assert (complets["instants"], complets["images"]) == ([250] * 5, [750] * 5)
        assert (incomplets["instants"], incomplets["images"]) == ([50] * 5, [75] * 5)
        assert complets["total"]["p95"] == [attendu(nom, rang)["complets"] for rang in range(1, 6)]
    for c in (ensemble, tours):
        assert c["lots"] == {"nombre": [300] * 5, "taille_moyenne": [2.75] * 5,
                             "tailles": {"1": [25] * 5, "2": [25] * 5, "3": [250] * 5}}
    assert "lots" not in seule
    # à côté, hors de la grille : la règle « plus court » sur les seuls instants complets, pour chaque export
    assert synthese["instants_complets"]["plus_court"] == {LOT3: True, TOURS3: True}
    assert "hors de la grille" in synthese["instants_complets"]["note"]
    # la fiche des modèles : la forme de l'entrée et les unités de calcul de chaque export
    assert synthese["modeles"]["fichier"] == "lot_exporte/modeles.json" and synthese["modeles"]["lot"] == 3
    assert synthese["modeles"]["exports"][TOURS3]["etape2"] == {
        "passage": "a_tour_de_role", "entree": [3, 3, 640, 640], "sortie": [3, 7, 8400],
        "unites_de_calcul": {"chargement": "CPU_AND_NE", "operations": {"moteur_neuronal": 840}}}
    assert (synthese["repetitions_prevues"], synthese["repetitions_mesurees"], synthese["memes_modeles"]) == (5, 5, True)
    assert synthese["meta"]["commande"] == "python scripts/banc_lot_exporte.py relire"
    assert "materiel_de_la_reference" not in synthese and "etape_0" not in synthese
    # à côté, sans les réécrire : ce que les étapes 11 et 15 ont publié
    e15 = protocole["etape_15"]
    s15 = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())["combinaisons"][f"{e15['traitement']}/simultanee"]
    assert synthese["etape_15"]["total"] == {chiffre: {"min": min(s15["total"][chiffre]), "max": max(s15["total"][chiffre])}
                                             for chiffre in ("mediane", "p95")}
    assert synthese["etape_15"]["calcul"] == {"mediane": {"min": min(s15["calcul"]["mediane"]),
                                                          "max": max(s15["calcul"]["mediane"])}}
    assert (synthese["etape_15"]["fichier"], synthese["etape_11"]["fichier"]) == ("un_seul_appel/synthese.json",
                                                                                   "flux_cameras/synthese.json")
    assert set(synthese["etape_10"]["moteurs"]) == {REFERENCE}
    # relue, la synthèse redonne le même fichier; chaque chiffre des rapports se recalcule à partir du détail publié
    avant = (dossier / "synthese.json").read_bytes()
    assert lot.relire(protocole, etape5, etape10, etape11, racine) == (synthese, verifies) and verifies > 5 * 3 * 30
    assert (dossier / "synthese.json").read_bytes() == avant
    rapport = json.loads((dossier / "repetition_2.json").read_text())
    rapport["executions"][0]["total_ms"]["p95"] -= 0.5
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    with pytest.raises(lot.Arret, match="le détail publié ne redonne pas le rapport : répétition 2"):
        lot.relire(protocole, etape5, etape10, etape11, racine)


@pytest.mark.parametrize("imitation, lectures, etape, retenus", [
    ({}, (lot.PLUS_COURT, lot.PAS_PLUS_COURT), lot.PLUS_COURT, [LOT3]),
    # le budget tient à chaque répétition avec un export : la lecture de l'étape est la meilleure des deux
    ({"calcul": {TOURS3: 5.0}, "attente": 1.0}, (lot.PLUS_COURT, lot.TENU), lot.TENU, [TOURS3]),
    # les deux exports coûtent autant que trois appels : pas plus court
    ({"calcul": {LOT3: 42.0, TOURS3: 42.0}}, (lot.PAS_PLUS_COURT, lot.PAS_PLUS_COURT), lot.PAS_PLUS_COURT, [LOT3, TOURS3]),
    # un verdict changé avec l'export traversé ensemble : il n'est pas suivi, quelle que soit sa durée, et l'étape se
    # lit sur l'autre
    ({"calcul": {LOT3: 5.0}, "verdicts": {(LOT3, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}},
     (lot.NON_SUIVI, lot.PAS_PLUS_COURT), lot.PAS_PLUS_COURT, [TOURS3]),
    # les deux exports perdent le flux : non suivi
    ({"ecartees": {(LOT3, 2): 3}, "calcul": {TOURS3: 70.0}}, (lot.NON_SUIVI, lot.NON_SUIVI), lot.NON_SUIVI, [LOT3, TOURS3]),
    # un export sans ses 5 répétitions : aucune lecture n'est donnée pour l'étape, même si l'autre se lit
    ({"echecs": {(TOURS3, 3)}}, (lot.PLUS_COURT, lot.INCOMPLETE), lot.INCOMPLETE, [TOURS3]),
    ({"echecs": {(REFERENCE, 5)}}, (lot.INCOMPLETE, lot.INCOMPLETE), lot.INCOMPLETE, [LOT3, TOURS3]),
])
def test_chaque_lecture_de_la_grille(protocole, etape11, etape5, etape10, tmp_path, imitation, lectures, etape, retenus):
    preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(**imitation))
    synthese, _ = lot.relire(protocole, etape5, etape10, etape11, tmp_path)
    lecture = synthese["lecture"]
    assert tuple(lecture["traitements"][nom]["lecture"] for nom in EXPORTS) == lectures
    assert (lecture["etape"], lecture["retenus"]) == (etape, retenus)
    assert lot.lecture_de_l_etape(dict(zip(EXPORTS, lectures))) == etape


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, monkeypatch):
    assert commande.SOUS_COMMANDES == ("exporter", "mesurer", "relire", "executer")
    assert set(commande.LECTURES) == set(lot.LECTURES) == LECTURES
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court; les arguments du rejeu sont ceux que « mesurer » passe à « executer »
    assert source.count('ap.add_argument("--') == 2 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    assert source.count("argparse.SUPPRESS") == 2
    assert commande.__doc__.count("temps réel") == 1 and "n'est pas présentée comme temps réel" in commande.__doc__
    assert lot.COMMANDE == Path(commande.__file__)
    assert protocole["mesure"]["commande"] == "python scripts/banc_lot_exporte.py"
    # hors de l'environnement du protocole, elle le dit au lieu d'exporter ou de mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("exporter", "mesurer", "executer"):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    with pytest.raises(SystemExit, match="ne se lance pas à la main"):
        commande.main(["executer", "--traitement", TOURS3])
    with pytest.raises(SystemExit, match="--limite ne s'applique pas à l'export"):
        commande.main(["exporter", "--limite", "2"])
    vus = []
    monkeypatch.setattr(banc_flux, "ce_qui_manque", lambda e5: vus.append(e5) or ["psutil n'est pas installé"])
    monkeypatch.undo()
    monkeypatch.setattr(banc_flux, "ce_qui_manque", lambda e5: vus.append(e5) or ["psutil n'est pas installé"])
    assert commande.ce_qui_manque({"e": 5}) == ["psutil n'est pas installé"] and vus == [{"e": 5}]


def test_exporter_mesurer_et_relire_s_enchainent(protocole, etape11, etape5, tmp_path, monkeypatch, capsys):
    preparer(protocole, etape11, etape5, tmp_path)
    relire, la_mesure, exportes = lot.relire, lot.mesurer, []
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(lot, "exporter_les_modeles", lambda p, e5, e11: exportes.append((p, e5, e11)))
    monkeypatch.setattr(lot, "mesurer", lambda p, e5, e11, limite=None: la_mesure(
        p, e5, e11, tmp_path, limite, tmp_path / "travail", executer=faux_rejeu(), relever=releve(), verifier=sans_verifier,
        verifier_les_exports=sans_verifier))
    monkeypatch.setattr(lot, "relire", lambda p, e5, e10, e11: relire(p, e5, e10, e11, tmp_path))
    commande.main(["exporter"])
    assert exportes == [(protocole, etape5, etape11)]
    commande.main(["mesurer", "--limite", "2"])
    assert capsys.readouterr().out.strip().endswith("Essai : rien n'a été écrit dans les mesures publiées.")
    commande.main(["mesurer"])
    sortie = capsys.readouterr().out
    assert "chiffres des rapports se recalculent à partir du détail publié" in sortie
    assert sortie.strip().endswith(
        "Selon la grille fixée avant la mesure, coreml_int8_lot3 face à coreml_int8 : plus court, budget dépassé\n"
        "Selon la grille fixée avant la mesure, coreml_int8_tours3 face à coreml_int8 : pas plus court\n"
        "Lecture de l'étape : plus court, budget dépassé")
    assert len(list(lot.dossier_des_mesures(protocole, etape5, tmp_path).glob("repetition_*.json"))) == 5
    # « relire » se lance partout, et dit la même lecture
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert ("  coreml_int8_tours3/simultanee      médiane 31.3 à 31.4, 95e centile 45.3 à 45.4, calcul 30.0 à 30.1, images "
            "écartées 0, répétitions aux mêmes verdicts 5 sur 5") in sortie
    assert sortie.strip().endswith("Lecture de l'étape : plus court, budget dépassé")
    for fichier in lot.dossier_des_mesures(protocole, etape5, tmp_path).glob("repetition_*.json"):
        fichier.rename(fichier.with_suffix(".ailleurs"))
    with pytest.raises(SystemExit, match="Arrêt : aucune répétition complète n'est mesurée"):
        commande.main(["relire"])


def test_le_rejeu_lance_la_commande_de_l_etape_et_lui_donne_la_forme_des_modeles(protocole, etape11, etape5, tmp_path,
                                                                                monkeypatch):
    lancees = []

    def faux_processus(arguments, timeout=None):
        lancees.append((arguments, timeout))
        sortie = Path(arguments[arguments.index("--sortie") + 1])
        sortie.write_text(json.dumps({"traitement": arguments[arguments.index("--traitement") + 1]}))
        return type("Fini", (), {"returncode": 0})()
    monkeypatch.setattr(lot.subprocess, "run", faux_processus)
    fusion = lot.protocole_du_flux(protocole, etape11)
    modeles = {"etape1": tmp_path / "etape1_int8_tours3.mlpackage", "etape2": tmp_path / "etape2_type_int8_tours3.mlpackage"}
    brut = lot.executer_dans_un_processus(fusion, etape5, TOURS3, "simultanee", modeles, 0.4331, tmp_path / "t", 2)
    arguments, delai = lancees[0]
    assert brut == {"traitement": TOURS3} and delai == flux.DELAI_D_UNE_EXECUTION_S
    # c'est la commande de cette étape qui se relance : elle seule connaît les traitements ajoutés
    assert arguments[:3] == [sys.executable, str(lot.COMMANDE), "executer"] and lot.COMMANDE != flux.COMMANDE
    assert arguments[3:] == ["--traitement", TOURS3, "--arrivee", "simultanee", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--seuil", "0.4331", "--sortie",
                             str(tmp_path / "t" / "execution.json"), "--limite", "2"]
    # « executer » rejoue le flux de l'étape 11 avec le traitement ajouté et la forme des modèles exportés
    recus = []

    def faux_rejeu_du_flux(*arguments):
        recus.append(arguments)
        return {"traitement": arguments[2]}
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(banc_flux, "rejouer_le_flux", faux_rejeu_du_flux)
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    sortie = tmp_path / "execution.json"
    for traitement, tailles in ((TOURS3, ([480, 640], 640)), (REFERENCE, None)):
        commande.main(["executer", "--traitement", traitement, "--arrivee", "simultanee", "--etape1", "a.mlpackage",
                       "--etape2", "b.mlpackage", "--seuil", "0.4331", "--sortie", str(sortie), "--limite", "2"])
        assert recus[-1] == (fusion, etape5, traitement, "simultanee", "a.mlpackage", "b.mlpackage", 0.4331, tmp_path, 2,
                             tailles)
        assert json.loads(sortie.read_text()) == {"traitement": traitement}
    assert fusion["traitements"][TOURS3] == {"moteur": TOURS3, "lot_max": 3, "regroupement_ms": 10.0, "lot_fixe": 3}
    assert os.environ["YOLO_AUTOINSTALL"] == "false"            # la bibliothèque n'installe ni ne remplace rien ici


# ------------------------------------------------------------------ un rejeu avec de vrais fils, sur un jeu d'imitation

@pytest.mark.parametrize("traitement", [TOURS3, REFERENCE])
def test_le_rejeu_donne_les_images_d_un_instant_aux_modeles_exportes_pour_un_lot(protocole, etape11, etape5, tmp_path,
                                                                                monkeypatch, traitement):
    from inspection import chaine, chemins
    decoupage = fabriquer(tmp_path / "jeu")
    monkeypatch.setattr(chemins, "DONNEES_BRUTES", tmp_path / "jeu")
    monkeypatch.setattr(chemins, "fichier_decoupage", lambda nom: decoupage)
    monkeypatch.setattr(chemins, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    construites = []

    def construire(*arguments, **options):
        construites.append((ChaineDImitation(*arguments), options))
        return construites[-1][0]
    monkeypatch.setattr(chaine, "ChaineInspection", construire)
    fusion = lot.protocole_du_flux(protocole, etape11)
    tailles = lot.tailles_du_rejeu(protocole, etape11, etape5, traitement)
    brut = banc_flux.rejouer_le_flux(fusion, etape5, traitement, "simultanee", "etape1", "etape2", 0.5, tmp_path / "travail",
                                     None, tailles)
    (modeles, options), reglage = construites[0], fusion["traitements"][traitement]
    compte = brut["images"]
    assert compte["traitees"] == len(brut["par_image"]) == sum(modeles.appels) == compte["recues"] - compte["immobiles"]
    assert modeles.echauffements == [reglage["lot_max"]]
    attendus = {cle: "NOK" if "/NOK/" in cle else "OK" for cle in PASSAGES["test"]}
    execution, _ = flux.execution_du_rapport(brut, attendus, flux.budget_ms(etape5), flux.periode_ms(fusion))
    assert execution["conditions"]["memes_verdicts"]
    if traitement == REFERENCE:
        # la référence est construite comme aux étapes 11 et 15 : rien ne lui dit de compléter un lot
        assert options == {} and set(modeles.appels) == {1} and "lots" not in brut
        assert modeles.construite_avec == ("etape1", "etape2", "cpu", etape5["moteur"]["taille_etape1"],
                                           etape5["moteur"]["taille_etape2"])
        return
    # les modèles exportés pour un lot : la chaîne sait qu'elle doit compléter les lots, et l'étape 1 reçoit sa forme
    assert options == {"lot_fixe": 3}
    assert modeles.construite_avec == ("etape1", "etape2", "cpu", [480, 640], etape5["moteur"]["taille_etape2"])
    assert brut["lots"] == modeles.appels and max(brut["lots"]) == 3 and len(brut["lots"]) < compte["traitees"]


# ------------------------------------------------------------------ ce que les pages en écriront

A_MESURER = ("*À mesurer : la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, avec "
             "des modèles exportés pour un lot de trois images.*")
FICHE_A_MESURER = ("*À mesurer : la latence de la livraison au résultat avec des modèles exportés pour recevoir les trois "
                   "images d'un instant.*")
NOMS = {REFERENCE: "Une image à la fois", LOT3: "Modèle exporté pour 3 images, traversé ensemble",
        TOURS3: "Modèle exporté pour 3 images, traversé à tour de rôle"}
GRILLE = "Lecture, selon la grille fixée avant la mesure : "
SUIVI = ("aucune image n'est perdue, les verdicts sont ceux que la référence rend hors ligne et ce 95e centile reste sous "
         "la période d'une caméra (66,7 ms) à chacune des 5 répétitions; il dépasse le budget de 22,2 ms par image à ")


def mesures_des_pages(racine):
    """Les mesures publiées (sans les détections brutes, les détails ni celles de cette étape), copiées dans `racine` :
    les pages s'y remplissent comme dans le dépôt, avec en plus ce que le test y dépose."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "lot_exporte"))
    return Mesures(resultats=cible)


def deposer(protocole, etape11, etape5, etape10, racine, **imitation):
    """Une mesure d'imitation et sa synthèse, déposées parmi les mesures publiées : (synthèse, mesures des pages)."""
    cible = racine / "resultats"
    mesures_des_pages(racine)
    preparer(protocole, etape11, etape5, cible)
    mesurer(protocole, etape11, etape5, cible, executer=faux_rejeu(**imitation))
    return lot.relire(protocole, etape5, etape10, etape11, cible)[0], mesures_des_pages(racine)


def test_avant_la_mesure_les_pages_disent_a_mesurer(protocole, etape11, etape5, tmp_path):
    mesures, commande_ecrite = mesures_des_pages(tmp_path), f"`{protocole['mesure']['commande']} mesurer`"
    texte, fiche = pages.bloc_journal(mesures, "lot_exporte"), pages.bloc_avancees(mesures, "etape16")
    assert texte == f"{A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert fiche == f"{FICHE_A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert "lot_exporte" in SECTIONS_JOURNAL and pages._av_lot_exporte(mesures) is None
    assert pages.COMMANDES_AVANCEES[16] == f"{protocole['mesure']['commande']} mesurer"
    provenance = pages.bloc_provenance(mesures)
    assert (f"| `resultats/supervised_all/lot_exporte/modeles.json` | `{protocole['mesure']['commande']} exporter` | à "
            "mesurer |") in provenance
    for numero in range(1, 6):
        fichiers = (f"`resultats/supervised_all/lot_exporte/repetition_{numero}.json, "
                    f"resultats/supervised_all/lot_exporte/detail_{numero}.json.gz"
                    + (", resultats/supervised_all/lot_exporte/synthese.json`" if numero == 5 else "`"))
        assert f"| {fichiers} | {commande_ecrite} | à mesurer |" in provenance
    # des répétitions sans leur synthèse ne suffisent pas : les pages ne changent pas
    preparer(protocole, etape11, etape5, tmp_path / "resultats")
    mesurer(protocole, etape11, etape5, tmp_path / "resultats")
    mesures = mesures_des_pages(tmp_path)
    assert pages.bloc_journal(mesures, "lot_exporte") == texte and pages.bloc_avancees(mesures, "etape16") == fiche


def test_une_mesure_s_ecrit_avec_les_trois_traitements_cote_a_cote(protocole, etape11, etape5, etape10, publie, tmp_path):
    tableau_du_journal = pages.bloc_journal(mesures_des_pages(tmp_path))
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path)
    texte = pages.bloc_journal(mesures, "lot_exporte")
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']}, 5 répétitions, toutes avec les mêmes fichiers de "
                            "modèles. Chacune rejoue les 25 passages de test comme le flux de trois caméras qui livrent "
                            "au même instant, une fois avec chaque traitement. De la livraison de l'image au résultat, "
                            "budget de 22,2 ms par image, une image par caméra toutes les 66,7 ms;")
    # la référence rejouée dans les mêmes répétitions d'abord, puis chaque export, en gras, avec sa lecture
    assert (f"| {NOMS[REFERENCE]} | 14,3 ms | 14,0 à 14,1 ms | 28,6 à 28,7 ms | 42,9 à 43,0 ms | aucune | 5 sur 5 | suivi | "
            f"référence |\n| **{NOMS[LOT3]}** | 1,0 ms | 21,0 à 21,1 ms | 22,3 à 22,4 ms | **36,3 à 36,4 ms** | aucune | 5 "
            f"sur 5 | suivi | plus court, budget dépassé |\n| **{NOMS[TOURS3]}** | 1,0 ms | 30,0 à 30,1 ms | 31,3 à 31,4 ms "
            "| **45,3 à 45,4 ms** | aucune | 5 sur 5 | suivi | pas plus court |") in texte
    assert "Un lot incomplet est complété par des images noires : il coûte un lot entier." in texte
    assert ("Les modèles exportés reçoivent 3 images dans une seule entrée, de forme 3 × 3 × 480 × 640 à l'étape 1 et 3 × "
            "3 × 640 × 640 à l'étape 2. Opérations que Core ML annonce pour le moteur neuronal, à l'étape 1 puis à "
            "l'étape 2 : modèle exporté pour 3 images, traversé ensemble, 280 sur 280 et 280 sur 280; modèle exporté pour "
            "3 images, traversé à tour de rôle, 840 sur 840 et 840 sur 840.") in texte
    assert ("Une image à la fois : première servie, 14,3 ms; deuxième, 28,6 à 28,7 ms; troisième, 42,9 à 43,0 ms. Modèle "
            "exporté pour 3 images, traversé ensemble : première servie, 22,3 à 22,4 ms; deuxième, 22,3 à 22,4 ms; "
            "troisième, 22,3 à 22,4 ms.") in texte
    assert ("Lots de chaque répétition, pour chaque export : 300, dont 250 de 3 images, 25 de 2 images et 25 d'une seule "
            "image.") in texte
    assert ("Images dont le total reste dans le budget, sur 825 traitées : une image à la fois, 300; modèle exporté pour 3 "
            "images, traversé ensemble, 0; modèle exporté pour 3 images, traversé à tour de rôle, 0.") in texte
    # les rappels des étapes 11 et 15 viennent de leurs synthèses publiées, pas de cette mesure
    e15 = protocole["etape_15"]
    lue = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())["combinaisons"][f"{e15['traitement']}/simultanee"]
    assert ("À l'étape 15, les images d'un instant données en un seul appel aux modèles exportés pour une image donnaient "
            f"{pages._flux_plage(lue['total']['mediane'])} à la médiane et {pages._flux_plage(lue['total']['p95'])} au 95e "
            f"centile, pour un calcul de {pages._flux_plage(lue['calcul']['mediane'])} à la médiane.") in texte
    assert "À l'étape 11, le traitement une image à la fois donnait " in texte
    # à côté, hors de la grille, puis la lecture : celle de l'étape, et celle de chaque export
    assert ("Aux instants complets, ceux dont les 3 caméras ont une image traitée (250 instants sur 300), le total est de "
            "28,6 à 28,7 ms à la médiane et de 42,9 à 43,0 ms au 95e centile pour la référence. Modèle exporté pour 3 "
            "images, traversé ensemble : 22,3 à 22,4 ms et 22,3 à 22,4 ms; sur ces seules images, ses 5 95e centiles sont "
            "tous sous les 5 de la référence.") in texte
    assert texte.index("À côté, hors de la grille") < texte.index(GRILLE)
    assert texte.endswith(
        f"{GRILLE}**plus court avec un modèle exporté pour trois images, budget dépassé**. {NOMS[LOT3]} : **plus court, "
        "budget dépassé**, les 5 95e centiles du total (36,3 à 36,4 ms) sont tous sous les 5 de la référence (42,9 à 43,0 "
        f"ms), mesurés dans les mêmes répétitions; {SUIVI}chacune des 5 répétitions. {NOMS[TOURS3]} : **pas plus court**, "
        "les 5 95e centiles du total (45,3 à 45,4 ms) ne sont pas tous sous les 5 de la référence (42,9 à 43,0 ms), mesurés "
        f"dans les mêmes répétitions et lus à 0,1 ms; {SUIVI}chacune des 5 répétitions.")
    # la fiche du README : la référence, chaque export avec sa lecture, puis la lecture de l'étape
    fiche = pages.bloc_avancees(mesures, "etape16")
    assert fiche.endswith(
        "**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 "
        "ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. Une image à la fois : 42,9 à "
        "43,0 ms, puis 28,6 à 28,7 ms. Modèle exporté pour 3 images, traversé ensemble : 36,3 à 36,4 ms, puis 22,3 à 22,4 "
        "ms (**plus court, budget dépassé**). Modèle exporté pour 3 images, traversé à tour de rôle : 45,3 à 45,4 ms, puis "
        "31,3 à 31,4 ms (**pas plus court**). Aucune image perdue. Aux instants où les 3 caméras ont livré une image, hors "
        "de la grille, 95e centile : 42,9 à 43,0 ms pour la référence, puis 22,3 à 22,4 ms et 31,3 à 31,4 ms. "
        f"{GRILLE}**plus court avec un modèle exporté pour trois images, budget dépassé**.")
    assert "temps réel" not in texte + fiche
    # le tableau du journal ne change pas dans cette étape
    assert pages.bloc_journal(mesures) == tableau_du_journal


@pytest.mark.parametrize("imitation, etape, phrases, etat", [
    ({"calcul": {TOURS3: 5.0}, "attente": 1.0}, lot.TENU,
     {TOURS3: "**tenu**, le 95e centile du total (6,3 ms) reste dans le budget de 22,2 ms à chacune des 5 "
              "répétitions, aucune image n'est perdue et les verdicts sont ceux que la référence rend hors ligne; la "
              "référence, dans les mêmes répétitions : 42,9 à 43,0 ms."}, pages.BON),
    ({"calcul": {LOT3: 42.0, TOURS3: 42.0}}, lot.PAS_PLUS_COURT,
     {LOT3: "**pas plus court**, les 5 95e centiles du total (57,3 à 57,4 ms) ne sont pas tous sous les 5 de la référence "
            f"(42,9 à 43,0 ms), mesurés dans les mêmes répétitions et lus à 0,1 ms; {SUIVI}chacune des 5 répétitions."},
     pages.CRITIQUE),
    # un verdict changé : l'export n'est pas suivi, et la page dit sa durée sans la donner pour un gain
    ({"calcul": {LOT3: 5.0}, "verdicts": {(LOT3, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, lot.PAS_PLUS_COURT,
     {LOT3: "**non suivi**, les verdicts ne sont pas ceux que la référence rend hors ligne à 1 sur 5 répétitions; son 95e "
            "centile du total est de 20,3 à 20,4 ms, contre 42,9 à 43,0 ms."}, pages.CRITIQUE),
    ({"ecartees": {(LOT3, 2): 3}, "calcul": {TOURS3: 70.0}}, lot.NON_SUIVI,
     {LOT3: "**non suivi**, des images sont perdues à 1 sur 5 répétitions; son 95e centile du total est de 36,3 à 36,4 ms, "
            "contre 42,9 à 43,0 ms.",
      TOURS3: "**non suivi**, le 95e centile du total (85,3 ms) dépasse la période d'une caméra (66,7 ms) à 5 sur 5 "
              "répétitions; son 95e centile du total est de 85,3 ms, contre 42,9 à 43,0 ms."}, pages.CRITIQUE),
    ({"echecs": {(TOURS3, 3)}}, lot.INCOMPLETE,
     {TOURS3: "**incomplète**, 4 sur 5 répétitions sont mesurées pour ce traitement et 5 sur 5 pour la référence : la "
              "grille ne se lit pas."}, None),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocole, etape11, etape5, etape10, tmp_path, imitation, etape, phrases,
                                                  etat):
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, **imitation)
    assert synthese["lecture"]["etape"] == etape
    texte, fiche = pages.bloc_journal(mesures, "lot_exporte"), pages.bloc_avancees(mesures, "etape16")
    libelle = pages.ETAPE_16["libelles"][etape]
    assert f"{GRILLE}**{libelle}**. {NOMS[LOT3]} : " in texte
    for nom, phrase in phrases.items():
        assert f"{NOMS[nom]} : {phrase}" in texte, texte[-900:]
    faits = pages._av_lot_exporte(mesures)
    assert set(pages.ETAPE_16["libelles"]) == set(pages.AV_PLUSIEURS) == set(pages.PLUSIEURS_EN_BREF) == set(lot.LECTURES)
    if etape == lot.INCOMPLETE:
        # une lecture incomplète ne donne ni fiche ni figure : l'étape reste « à mesurer » dans le README
        assert faits is None and fiche.startswith(FICHE_A_MESURER)
        assert ("Exécutions qui ont échoué, publiées avec leur échec : modèle exporté pour 3 images, traversé à tour de rôle "
                "(1 échec).") in texte
        return
    assert (faits["etat"], faits["lecture"]) == (etat, libelle) and fiche.endswith(f"{GRILLE}**{libelle}**.")
    perdues = sum((imitation.get("ecartees") or {}).values())
    assert (f" {perdues} images perdues." if perdues else " Aucune image perdue.") in fiche
    if "verdicts" in imitation:
        # le passage dont le verdict change est compté, et la fiche le dit à côté de la durée
        assert ("Passages où le verdict du flux est celui que la référence rend hors ligne, selon la répétition : modèle "
                "exporté pour 3 images, traversé ensemble, 24 à 25 sur 25.") in texte
        assert "ms (**non suivi**, verdicts changés)." in fiche
        assert [t["memes_verdicts"] for t in faits["traitements"]] == [4, 5]


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(protocole, etape11, etape5, etape10, tmp_path):
    from scripts import tracer_journal
    _, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path)
    faits = json.loads(json.dumps(pages._av_lot_exporte(mesures)))
    assert {cle: faits[cle] for cle in ("etat", "lecture", "nom", "repetitions", "budget", "cameras")} == {
        "etat": pages.ATTENTION, "lecture": "plus court avec un modèle exporté pour trois images, budget dépassé",
        "nom": "Core ML INT8", "repetitions": 5, "budget": 22.2, "cameras": 3}
    assert faits["reference"]["titre"] == NOMS[REFERENCE] and [t["titre"] for t in faits["traitements"]] == [
        NOMS[LOT3], NOMS[TOURS3]]
    assert [(t["lecture"], t["etat"], t["plus_court"]) for t in faits["traitements"]] == [
        ("plus court, budget dépassé", pages.ATTENTION, True), ("pas plus court", pages.CRITIQUE, False)]
    for nom, chiffres in ((REFERENCE, faits["reference"]), (LOT3, faits["traitements"][0]), (TOURS3, faits["traitements"][1])):
        assert chiffres["p95"] == [attendu(nom, rang)["p95"] for rang in range(1, 6)]
        assert chiffres["complets_p95"] == [attendu(nom, rang)["complets"] for rang in range(1, 6)]
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape16"](faits, theme).enregistrer(tmp_path, "etape16", theme)
        assert fichier.stat().st_size > 10_000
    assert pages.TITRES_AVANCEES[16] == "Un modèle exporté pour trois images" and 16 in pages.GRILLE_AVANT_LA_MESURE
    assert set(tracer_journal.FIGURES) == {"bilan", *(f"etape{numero}" for numero in pages.FAITS_AVANCEES)}


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape11, etape5, publie):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    lisezmoi = (RACINE / "README.md").read_text()
    dossier = lot.dossier_des_mesures(protocole, etape5)
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    fiche = lisezmoi.split(TITRE)[1].split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    assert f"(../configs/{PROTOCOLE.name})" in journal and "<!-- debut:avancees etape16 -->" in fiche
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal lot_exporte -->" in suite) == (not mesuree) == (16 not in ETAPES_JOURNAL)
    assert journal.count("<!-- debut:journal lot_exporte -->") == 1
    if not mesuree:
        assert "L'étape 16 est déclarée" in suite and A_MESURER in suite and f"`{mesure['commande']} mesurer`" in suite
        assert FICHE_A_MESURER in fiche and "(docs/amelioration_continue.md#la-suite)" in fiche
        # rien n'est mesuré ni exporté d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
        # ce que la déclaration écrit à la main de l'étape 15 se retrouve dans ses mesures publiées
        e15 = protocole["etape_15"]
        s = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())
        seule, lots = (s["combinaisons"][f"{nom}/simultanee"] for nom in (REFERENCE, e15["traitement"]))
        assert "le lot y coûte presque trois calculs d'une image" in suite and "le lot coûte presque trois calculs" in fiche
        assert all(2.8 < a / b < 3.0 for a, b in zip(lots["calcul"]["mediane"], seule["calcul"]["mediane"]))
        assert s["lecture"]["etape"] == "pas_plus_court" and "ne raccourcit pas le 95e centile du total" in suite
        assert "il faudrait le lot de trois images en moins de temps que deux images n'en prennent aujourd'hui" in suite
        assert s["budget_ms_par_image"] < 2 * min(seule["calcul"]["mediane"])
        assert "le budget n'est pas attendu" in suite and "le budget n'est pas attendu" in fiche
        # les réglages cités sont ceux du protocole
        reglage = protocole["traitements"][TOURS3]
        assert (reglage["lot_max"], reglage["regroupement_ms"]) == (3, 10.0)
        assert "par lots de 3 images au plus avec chacun des deux exports, la boucle attendant au plus 10 ms" in suite
        assert "Un lot incomplet est complété par des images noires : il coûte un lot entier." in suite
        assert "aucune évaluation hors ligne n'est refaite avec les modèles exportés" in suite
        assert "Les poids ne changent pas, rien n'est réentraîné" in fiche
    assert "temps réel" not in suite and "temps réel" not in fiche
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == protocole["repetitions"]["nombre"]
    assert provenance.count(f"`{mesure['commande']} exporter`") == 1
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()


def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape11, etape5, etape10, publie):
    mesure, dossier = protocole["mesure"], lot.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 16 pas encore mesurée")
    fusion = lot.protocole_du_flux(protocole, etape11)
    publies = flux.rapports_publies(fusion, etape5)
    assert [rapport["numero"] for rapport, _ in publies] == list(range(1, protocole["repetitions"]["nombre"] + 1))
    lu, fiche = lot.lire_les_modeles_et_les_verdicts(protocole, etape11, etape5), lot.lire_la_fiche(protocole, etape5)
    budget, periode, decimales = flux.budget_ms(etape5), flux.periode_ms(fusion), flux.decimales_de_la_grille(fusion)
    for rapport, detail in publies:
        ecarts, _ = flux.ecarts_avec_le_detail(rapport, detail, lu["verdicts"], budget, periode, decimales)
        assert ecarts == [], rapport["numero"]
        assert rapport["complete"] and "limite_passages" not in rapport and not rapport["meta"]["code"]["modifie"]
        assert rapport["ordre"] == protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        # la référence charge les fichiers de l'étape 10, chaque export ceux de la fiche, avec le seuil de la référence
        assert rapport["modeles"] == {moteur: {etape: modele["sha256"] for etape, modele in etapes.items()}
                                      for moteur, etapes in lu["fiche"]["modeles"].items()}
        assert all(e["seuil"] == lu["seuils"][REFERENCE] for e in rapport["executions"] if "seuil" in e)
        for nom in EXPORTS:
            lots = next(e for e in detail["executions"] if e["traitement"] == nom)
            if "lots" in lots:
                assert sum(lots["lots"]) == len(lots["images"]) and max(lots["lots"]) <= protocole["export"]["lot"]
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *fusion["etat_de_la_machine"]["releves"]}
        assert "/Users/" not in json.dumps(rapport)
    # la fiche : les deux exports du protocole, une entrée de trois images à la forme de l'étape 10, les sorties brutes
    assert fiche["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
    assert not fiche["meta"]["code"]["modifie"] and "/Users/" not in json.dumps(fiche)
    formes = lot.formes_de_l_etape_10(protocole, etape11, etape5)
    for nom in EXPORTS:
        for etape, modele in fiche["modeles"][nom].items():
            assert modele["entree"] == [protocole["export"]["lot"], 3, *formes[etape]]
            assert modele["passage"] == protocole["export"][nom]["passage"] and len(modele["sha256"]) == 64
            assert modele["sortie"][0] == protocole["export"]["lot"] and len(modele["sortie"]) == 3
            assert modele["fiche_de_la_bibliotheque"]["end2end"] == "False"
    def lue(dossier_lu, fichier):
        return json.loads((publie / dossier_lu / fichier).read_text())
    attendue = lot.synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                            lue(etape11["etape_10"]["dossier"], etape10["mesure"]["synthese"]),
                            lue(protocole["etape_11"]["dossier"], protocole["etape_11"]["synthese"]),
                            lue(protocole["etape_15"]["dossier"], protocole["etape_15"]["synthese"]),
                            [detail for _, detail in publies], fiche)
    assert json.loads((dossier / mesure["synthese"]).read_text()) == attendue


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etape11, etape5,
                                                                                           publie):
    """« Réaliser », « Agir », « La suite » et la fiche du README sont écrits à la main, sans durée mesurée : chaque
    constat qu'ils donnent se relit ici dans la synthèse, les rapports, le détail et la fiche des modèles publiés."""
    from inspection.un_seul_appel import COMPLETS, INCOMPLETS
    mesure, dossier = protocole["mesure"], lot.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 16 pas encore mesurée")
    s = json.loads((dossier / mesure["synthese"]).read_text())
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count('<a id="{0}" name="{0}"></a>'.format(ETAPES_JOURNAL[16])) == 1
    etape = journal.split(TITRE)[1].split("\n## ")[0].split('\n<a id="')[0]
    planifier = etape.split("**Planifier.**")[1].split("**Réaliser.**")[0]
    realiser = etape.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = etape.split("<!-- debut:journal lot_exporte -->")[1].split("<!-- fin:journal -->")[0]
    agir = etape.split("**Agir.**")[1].split("\nCommits : ")[0]
    commits = etape.split("\nCommits : ")[1]
    suite = journal[journal.index("## La suite"):]
    fiche = (RACINE / "README.md").read_text().split(TITRE)[1]
    fiche = fiche.split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    decision = fiche.split("**La décision.**")[1]
    regles = a_plat(PROTOCOLE.read_text())
    prevues, budget = s["repetitions_prevues"], s["budget_ms_par_image"]
    ref, lot3, tours3 = (s["combinaisons"][f"{nom}/{s['lecture']['arrivee']}"] for nom in (REFERENCE, LOT3, TOURS3))
    details = [rep.lire_le_detail(dossier / mesure["detail"].format(numero=n)) for n in range(1, prevues + 1)]
    publies = flux.rapports_publies(lot.protocole_du_flux(protocole, etape11), etape5)
    modeles = lot.lire_la_fiche(protocole, etape5)

    def pieces(detail, traitement):
        execution = next(e for e in detail["executions"] if e["traitement"] == traitement)
        return {tuple(p["sources"]): (p["verdict"], round(p["score"], 2)) for p in execution["pieces"]}

    def lu(valeurs):                                                            # les durées se lisent à 0,1 ms
        return [round(x, 1) for x in valeurs]
    # la lecture, telle quelle : l'étape se lit sur l'export traversé à tour de rôle, le seul que la grille retient
    libelle = "plus court avec un modèle exporté pour trois images, budget dépassé"
    assert s["lecture"]["etape"] == lot.PLUS_COURT and s["lecture"]["retenus"] == [TOURS3]
    assert s["lecture"]["traitements"][TOURS3] == {"plus_court": True, "lecture": lot.PLUS_COURT}
    assert s["lecture"]["traitements"][LOT3]["lecture"] == lot.NON_SUIVI
    assert agir.strip().startswith("Plus court avec un modèle exporté pour trois images, budget dépassé.")
    assert f"**{libelle}**" in verifier and f"**{libelle}**" in fiche
    # « toutes sous les cinq de la référence, de plus de dix millisecondes à chaque répétition »
    assert max(lu(tours3["total"]["p95"])) < min(lu(ref["total"]["p95"])) - 10
    assert "toutes sous les cinq de la référence, de plus de dix millisecondes à chaque répétition" in agir
    # « le flux est suivi », le même verdict et le même score pour chaque pièce; le budget ne tient pour personne
    conditions = tours3["conditions"]
    assert tours3["lecture"] == flux.SUIVI and tours3["mesurees"] == prevues and tours3["echecs"] == 0
    assert conditions["aucune_image_perdue"] == conditions["memes_verdicts"] == conditions["avant_l_image_suivante"] == prevues
    assert conditions["budget_par_image"] == ref["conditions"]["budget_par_image"] == 0
    for detail in details:
        assert pieces(detail, TOURS3) == pieces(detail, REFERENCE) and len(pieces(detail, REFERENCE)) == s["passages"]
    assert "Le flux est suivi" in agir and "cet export rend le verdict de la référence, avec le même score" in agir
    assert "ne tient à aucune répétition, ni pour lui ni pour la référence" in agir
    # le lot coûte moins que deux calculs d'une image; à l'étape 15, le même lot en coûtait presque trois
    assert max(tours3["calcul"]["mediane"]) < 2 * min(ref["calcul"]["mediane"])
    assert "en moins de temps que deux images n'en prennent une à la fois" in agir
    assert "le lot coûte moins que deux calculs d'une image" in decision
    e15 = json.loads((publie / protocole["etape_15"]["dossier"] / protocole["etape_15"]["synthese"]).read_text())
    seule, lots = (e15["combinaisons"][f"{nom}/simultanee"] for nom in (REFERENCE, protocole["etape_15"]["traitement"]))
    assert all(2.8 < a / b < 3.0 for a, b in zip(lots["calcul"]["mediane"], seule["calcul"]["mediane"]))
    assert "donné aux modèles exportés pour une image, coûtait presque trois calculs" in agir
    assert "ce qu'une seule entrée peut épargner, c'est une part de ce qui entoure le réseau" in regles
    assert "le protocole n'attendait d'une seule entrée qu'une part de ce qui entoure le réseau" in agir
    # « ce coût dépasse à lui seul le budget », et la lecture « tenu » n'était pas attendue
    assert min(tours3["calcul"]["mediane"]) > budget and "Ce coût dépasse à lui seul le budget" in agir
    assert "lecture « tenu » n'est donc pas attendue" in regles and "« budget tenu » n'était pas attendue" in agir
    # l'ordre de sortie : une image à la fois, la première dans le budget, puis chacune attend; avec l'export, les
    # trois sortent ensemble, à moins de trois millisecondes du moment où la deuxième sortait
    rangs, ensemble = ref["total_par_rang_de_service"], tours3["total_par_rang_de_service"]
    assert max(lu(rangs["1"])) <= budget < min(lu(rangs["2"])) < max(lu(rangs["2"])) < min(lu(rangs["3"]))
    for numero in range(prevues):
        assert all(abs(ensemble[rang][numero] - rangs["2"][numero]) < 3.0 for rang in ("1", "2", "3"))
        assert ensemble["1"][numero] - rangs["1"][numero] > 10 and rangs["3"][numero] - ensemble["3"][numero] > 10
    assert "à moins de trois millisecondes du moment où la deuxième sortait" in agir
    assert "la première image servie perd son avance, la troisième gagne plus de dix millisecondes" in agir
    # « la médiane du total monte d'un dixième environ, comme le protocole le prévoyait »
    assert all(1.07 < a / b < 1.13 for a, b in zip(tours3["total"]["mediane"], ref["total"]["mediane"]))
    assert "la médiane du total peut monter même si le 95e centile baisse" in regles
    assert "La médiane du total monte d'un dixième environ, comme le protocole le prévoyait" in agir
    # « presque plus aucune image ne reste dans le budget, alors qu'un peu plus d'une sur trois y restait »
    assert all(dedans / traitees < 0.04
               for dedans, traitees in zip(tours3["images_sous_le_budget"], tours3["images"]["traitees"]))
    assert all(1 / 3 < dedans / traitees < 0.4
               for dedans, traitees in zip(ref["images_sous_le_budget"], ref["images"]["traitees"]))
    assert "presque plus aucune image ne reste dans le budget, alors qu'un peu plus d'une sur trois y restait" in agir
    # le constat à côté dit la même chose; les instants incomplets sortent avec les autres, et la lecture n'y tient pas
    assert s["instants_complets"]["plus_court"][TOURS3] is True
    assert "les cinq 95e centiles de cet export sont aussi tous sous ceux de la référence" in agir
    complets, incomplets = tours3["instants"][COMPLETS], tours3["instants"][INCOMPLETS]
    assert max(ref["instants"][INCOMPLETS]["total"]["mediane"]) < min(ref["instants"][COMPLETS]["total"]["mediane"]) - 10
    assert all(abs(a - b) < 1.5 for a, b in zip(incomplets["total"]["mediane"], complets["total"]["mediane"]))
    assert "sortent ici à peu près en même temps qu'elles" in agir
    assert min(incomplets["file"]["mediane"]) > protocole["traitements"][TOURS3]["regroupement_ms"]
    assert max(complets["file"]["mediane"]) < 1.0
    assert "elles attendent dans la file plus longtemps que le réglage ne le demande" in agir
    assert all(abs(a - b) < 2.0 for a, b in zip(incomplets["total"]["p95"], complets["total"]["p95"]))
    assert "à moins de deux millisecondes de celui des instants complets à chaque répétition" in agir
    # l'export traversé ensemble : « non suivi », le même passage à chaque répétition, le passage conforme que la
    # référence rejette, qui passe sous le seuil; ses scores ne sont plus ceux de la référence pour deux pièces sur trois
    assert lot3["lecture"] == flux.NON_SUIVI and lot3["conditions"]["memes_verdicts"] == 0
    assert lot3["conditions"]["aucune_image_perdue"] == lot3["conditions"]["avant_l_image_suivante"] == prevues
    changes = set()
    for (rapport, _), detail in zip(publies, details):
        reference, ensemble_ = pieces(detail, REFERENCE), pieces(detail, LOT3)
        differents = [sources for sources in reference if ensemble_[sources][0] != reference[sources][0]]
        assert len(differents) == 1 and len(differents[0]) == 1
        changes.add(differents[0])
        seuil = next(e["seuil"] for e in rapport["executions"] if e["traitement"] == LOT3)
        assert "/OK/with_background_objects/" in differents[0][0]
        assert reference[differents[0]][0] == "NOK" and ensemble_[differents[0]][0] == "OK"
        assert ensemble_[differents[0]][1] < seuil <= reference[differents[0]][1]
        assert 0.6 < sum(ensemble_[cle][1] != reference[cle][1] for cle in reference) / len(reference) < 0.72
    assert len(changes) == 1
    assert "il change le verdict du même passage : le passage conforme que la référence rejette" in agir
    assert "objets parasites sur le convoyeur, passe sous le seuil et sort accepté" in agir
    assert "pour deux pièces sur trois environ, son score n'est plus celui de la référence" in agir
    assert "L'export « lot3 » ne les rend pas toutes" in regles
    assert "comme la vérification faite avant la mesure l'avait montré" in agir
    assert "il est lu « non suivi » et n'est pas proposé, quelle que soit sa durée" in regles
    assert "L'export traversé ensemble est lu « flux non suivi », et il n'est pas proposé." in agir
    assert "fausse des sorties : il n'est pas proposé" in decision
    # sa durée n'a rien pour elle : le calcul n'est plus court à aucune répétition, et le 95e centile est plus long
    assert all(a >= b for a, b in zip(lot3["calcul"]["mediane"], tours3["calcul"]["mediane"]))
    assert all(a - b > 2.0 for a, b in zip(lot3["total"]["p95"], tours3["total"]["p95"]))
    assert "à aucune répétition, et son 95e centile est plus long de plus de deux millisecondes à chacune" in agir
    # « la référence […] retrouve à moins d'une milliseconde la médiane et le 95e centile que l'étape 11 a publiés »
    rappel = s["etape_11"]["total"]
    for duree in ("mediane", "p95"):
        assert max(ref["total"][duree]) - rappel[duree]["min"] < 1.0 and rappel[duree]["max"] - min(ref["total"][duree]) < 1.0
    assert "retrouve à moins d'une milliseconde la médiane et le 95e centile que l'étape 11 a publiés" in agir
    # ce qui suit la mesure, comme le protocole le fixait : l'export retenu est proposé, rien n'est adopté
    assert "l'export qui porte cette lecture est proposé pour l'inspection en direct avec Core ML" in regles
    assert "l'export traversé à tour de rôle est proposé pour l'inspection en direct avec Core ML" in agir
    assert "en faire le traitement des mesures publiées serait une étape à elle, décidée à part" in agir
    assert "le tableau du journal ne changent pas dans cette étape" in agir
    assert "est proposé pour l'inspection en direct avec Core ML" in decision and "L'adopter serait une autre étape." in decision
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[16]})" in decision
    # les réglages cités sont ceux du protocole; ce que l'étape ne dit pas est dit
    reglage = protocole["traitements"][TOURS3]
    assert (reglage["lot_max"], reglage["regroupement_ms"]) == (3, 10.0)
    assert "pour un lot de trois images au plus et une attente de dix millisecondes au plus" in agir
    assert "par lots de 3 images au plus avec chacun des deux exports, la boucle attendant au plus 10 ms" in planifier
    assert "Un lot incomplet est complété par des images noires : il coûte un lot entier." in planifier
    assert "aucune évaluation hors ligne n'est refaite avec les modèles exportés" in planifier
    assert "Aucune évaluation hors ligne n'a été refaite avec les modèles exportés" in agir
    assert "Les modèles exportés ne sont pas publiés" in agir and "Aucune caméra n'est branchée" in agir
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert agir.count("temps réel") == 1 and "La chaîne n'est pas présentée comme temps réel." in agir
    assert "temps réel" not in planifier + realiser + verifier + suite + fiche
    # « Réaliser » : l'ordre écrit, quinze exécutions, aucune interrompue ni en échec, le commit noté par les rapports
    assert [rapport["ordre"] for rapport, _ in publies] == protocole["ordre"]["repetitions"]
    assert sum(len(rapport["executions"]) for rapport, _ in publies) == 15
    assert all(rapport["complete"] and not rapport["meta"]["code"]["modifie"] for rapport, _ in publies)
    code = {rapport["meta"]["code"]["commit"] for rapport, _ in publies} | {modeles["meta"]["code"]["commit"]}
    assert len(code) == 1 and not modeles["meta"]["code"]["modifie"]
    assert f"[`{code.pop()[:7]}`]" in realiser and "celui du code de l'étape 17, sans modification" in realiser
    assert "protocole [`" in commits.split(". Détail")[0] and "code [`" in commits.split(". Détail")[0]
    assert "les quinze exécutions ont suivi l'ordre écrit dans le protocole" in realiser
    assert s["repetitions_mesurees"] == prevues and s["memes_modeles"] is True and not list(dossier.glob("*abandonnee*"))
    assert all(traitement["echecs"] == 0 and traitement["mesurees"] == prevues for traitement in (ref, lot3, tours3))
    assert "Aucune répétition n'a été interrompue et aucune exécution n'a échoué." in realiser
    assert f"`{mesure['commande']} relire`" in realiser
    # les quatre modèles, exportés une fois avant la mesure, toutes leurs opérations annoncées pour le moteur neuronal
    exportes = [modele for etapes in modeles["modeles"].values() for modele in etapes.values()]
    assert len(exportes) == 4 and all(set(m["unites_de_calcul"]["operations"]) == {"moteur_neuronal"} for m in exportes)
    assert "Les quatre modèles ont été exportés une fois" in realiser
    assert "Core ML annonce toutes leurs opérations pour le moteur neuronal" in realiser
    assert modeles["meta"]["date"] < min(rapport["meta"]["date"] for rapport, _ in publies)
    # « La suite » ne déclare plus l'étape : elle dit ce qui est proposé, sans que rien soit adopté
    assert "L'étape 16 est déclarée" not in suite and "chaque image traverse le réseau à son tour" in suite
    assert "pour l'inspection en direct avec Core ML" in suite and "sans changer les verdicts" in suite
