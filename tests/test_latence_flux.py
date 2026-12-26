"""Le protocole de l'étape 11 (de la livraison de l'image au résultat, les trois caméras ensemble), tel qu'il est
écrit avant toute mesure : il ne redéfinit rien des étapes 5 et 10, le flux est celui de l'inspection en direct
publiée, les traitements, les arrivées, le nombre de répétitions et leur ordre sont fixés, et la grille ne dit
« tenu » que si le budget tient une fois l'attente comptée. Puis la commande qui fera la mesure, avec des rejeux
d'imitation : l'ordre tiré au sort, une répétition complète jamais refaite, une répétition interrompue mise de côté,
l'échec d'un traitement, le détail qui redonne chaque chiffre du rapport, et un rejeu avec de vrais fils de caméra
sur un petit jeu d'imitation. Enfin ce que les pages en écriront, pour chaque lecture de la grille, et, la mesure
faite, ce que le journal en écrit à la main, relu dans les fichiers publiés."""
import gzip
import hashlib
import json
import random
import re
import shutil
import sys
import time
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import flux
from inspection import repetitions as rep
from inspection.chemins import RACINE, RESULTATS
from inspection.evaluation import BUDGET_MS, CADENCE, NB_CAMERAS
from inspection.quantification import REFERENCE, lecture_du_budget
from scripts import banc_flux as commande
from scripts import remplir_readme as pages
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures
from tests.imitation import PASSAGES, fabriquer

PROTOCOLE = RACINE / "configs" / "latence_flux.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape5(protocole):
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_5"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape10(protocole, etape5):
    """Ce que l'étape 10 a publié et que cette étape relit : (protocole, dossier de ses mesures)."""
    return (tomllib.loads((PROTOCOLE.parent / protocole["etape_10"]["protocole"]).read_text()),
            RESULTATS / etape5["mesure"]["decoupage"] / protocole["etape_10"]["dossier"])


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_5_et_10(protocole, etape5, etape10):
    # les poids, les formes, la référence, le budget et l'environnement se lisent dans l'étape 5
    assert not {"poids", "moteur", "reference", "budget", "environnement"} & set(protocole)
    assert etape5["budget"]["cameras"] == protocole["flux"]["cameras"] == NB_CAMERAS
    assert etape5["budget"]["images_par_seconde"] == protocole["flux"]["images_par_seconde"] == CADENCE
    assert abs(protocole["flux"]["periode_ms"] - 1000 / CADENCE) < 0.05
    assert abs(etape5["budget"]["ms_par_image"] - BUDGET_MS) < 0.05
    # les modèles, les seuils et les verdicts hors ligne sont ceux que l'étape 10 a publiés : rien n'est exporté ici
    protocole10, dossier = etape10
    e10 = protocole["etape_10"]
    assert protocole10["mesure"]["dossier"] == e10["dossier"] and protocole10["mesure"]["modeles"] == e10["modeles"]
    assert e10["seuils_et_verdicts"] == protocole10["mesure"]["rapport"].format(etat=protocole10["etats"]["ordre"][0])
    assert e10["detail"] == protocole10["mesure"]["detail"].format(etat=protocole10["etats"]["ordre"][0])
    for fichier in (e10["modeles"], e10["seuils_et_verdicts"], e10["detail"], protocole10["mesure"]["synthese"]):
        assert (dossier / fichier).exists(), fichier
    # tout s'écrit dans un dossier à part : aucun fichier des étapes 0, 5 et 10 n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == "flux_cameras" != e10["dossier"] and mesure["etape_du_journal"] == 11
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)} | {mesure["synthese"]}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz", "synthese.json"}


def test_le_flux_est_celui_de_l_inspection_en_direct_publiee(protocole, etape5):
    # les réglages du flux sont ceux de la mesure publiée à l'étape 0 : seuls le traitement et l'arrivée changent
    publie = json.loads((RESULTATS / etape5["mesure"]["decoupage"] / "en_ligne.json").read_text())
    flux, g = protocole["flux"], publie["reglages"]
    assert publie["partition"] == flux["partition"] == "test" and publie["passages_rejoues"] == flux["passages"] == 25
    assert (g["cameras"], g["cadence"], g["tampon"], g["fin_piece_s"], g["pause_s"], g["arret_s"], g["ordre"]) == (
        flux["cameras"], flux["images_par_seconde"], flux["tampon"], flux["fin_piece_s"], flux["pause_s"],
        flux["arret_s"], flux["ordre_des_passages"])
    assert g["detecteur_arret"] is flux["detecteur_arret"] is True and flux["chaine"] == 1
    # « pytorch_lots » reprend le lot et le regroupement publiés; les autres traitent une image à la fois
    lots = protocole["traitements"]["pytorch_lots"]
    assert (lots["lot_max"], lots["regroupement_ms"]) == (g["lot_max"], g["regroupement_ms"]) == (3, 10.0)
    # ce que le protocole dit connu d'avance de cette mesure publiée s'y retrouve
    texte = PROTOCOLE.read_text()
    assert publie["latence_ms"]["mediane"] == 45.3 and publie["latence_ms"]["p95"] == 53.3
    assert "45,3 ms à la médiane\n#     et 53,3 ms au 95e centile, sans image perdue" in texte
    assert publie["images"]["ecartees_tampon_plein"] == 0


def test_les_traitements_et_les_arrivees_sont_fixes_d_avance(protocole, etape5, etape10):
    traitements, arrivees = protocole["traitements"], protocole["arrivees"]
    assert traitements["noms"] == ["coreml_int8", "coreml_fp16", "pytorch_serie", "pytorch_lots"]
    assert set(traitements) == {"noms", *traitements["noms"]}
    fiche = json.loads((etape10[1] / protocole["etape_10"]["modeles"]).read_text())
    for nom in traitements["noms"]:
        t = traitements[nom]
        assert set(t) == {"moteur", "lot_max", "regroupement_ms"}
        assert t["moteur"] in fiche["modeles"], "chaque moteur a ses fichiers et leur empreinte dans la fiche de l'étape 10"
        if nom != "pytorch_lots":
            assert (t["lot_max"], t["regroupement_ms"]) == (1, 0.0)
    assert {traitements[n]["moteur"] for n in traitements["noms"]} == {"coreml_int8", "coreml_fp16", REFERENCE}
    # le traitement lu est la variante que la mesure publiée de l'étape 5 cite, une image à la fois
    publie = json.loads((RESULTATS / etape5["mesure"]["decoupage"] / etape5["mesure"]["rapport"]).read_text())
    lecture = protocole["lecture"]
    assert traitements[lecture["traitement"]]["moteur"] == lecture_du_budget(publie)["variante_citee"] == "coreml_int8"
    assert traitements[lecture["traitement"]]["lot_max"] == 1
    # deux arrivées : celle des caméras du jeu de données, lue par la grille, et un décalage d'un tiers de période
    assert arrivees["noms"] == ["simultanee", "decalee"] and lecture["arrivee"] == "simultanee"
    decalages = arrivees["decalage_en_periodes"]
    assert decalages["simultanee"] == [0.0, 0.0, 0.0] and set(decalages) == set(arrivees["noms"])
    assert all(abs(d - rang / 3) < 1e-9 for rang, d in enumerate(decalages["decalee"]))
    assert len(decalages["decalee"]) == protocole["flux"]["cameras"]
    assert "simulé" in arrivees["decalee"]


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole):
    traitements, arrivees = protocole["traitements"]["noms"], protocole["arrivees"]["noms"]
    combinaisons = [f"{t}/{a}" for t in traitements for a in arrivees]
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    assert nombre == 5 == len(ordre["repetitions"]) and len(combinaisons) == 8
    # chaque répétition rejoue les 8 combinaisons, une fois chacune
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(combinaisons)
    # l'ordre écrit est bien celui du tirage annoncé : il n'a pas été choisi
    tirage = random.Random(ordre["graine"])
    assert ordre["repetitions"] == [tirage.sample(combinaisons, len(combinaisons)) for _ in range(nombre)]
    assert len({tuple(r) for r in ordre["repetitions"]}) == nombre
    etat = protocole["etat_de_la_machine"]
    assert etat["fenetre_s"] == 10 and etat["noms_de_processus"] is False
    assert etat["releves"] == ["processeur_occupe_pct", "memoire_disponible_pct", "charge_1_min", "processus"]


def test_la_grille_se_lit_sur_le_total_au_95e_centile(protocole):
    lecture = protocole["lecture"]
    assert lecture["duree"] == "total" and lecture["centile"] == 95 and lecture["precision_ms"] == 0.1
    assert lecture["conditions"] == ["aucune_image_perdue", "memes_verdicts", "avant_l_image_suivante", "budget_par_image"]
    assert set(lecture) == {"traitement", "arrivee", "duree", "centile", "precision_ms", "conditions", *lecture["conditions"],
                            "tenu", "suivi", "non_suivi", "incomplete"}
    # « tenu » demande le budget par image, pas seulement un flux suivi; « suivi » le dit dépassé
    assert "budget par image" in lecture["tenu"] and "à chacune des 5 répétitions" in lecture["tenu"]
    assert "mais pas le budget par image" in lecture["suivi"] and "à une répétition au moins" in lecture["non_suivi"]


def test_l_etape_10_a_rendu_les_memes_verdicts_a_chaque_repetition(protocole, etape10):
    # le protocole lit les seuils et les verdicts de la première répétition : elles disent toutes la même chose
    protocole10, dossier = etape10
    synthese = json.loads((dossier / protocole10["mesure"]["synthese"]).read_text())
    moteurs = {protocole["traitements"][n]["moteur"] for n in protocole["traitements"]["noms"]}
    assert all(synthese["variantes"][m]["verdicts_et_scores_identiques"] for m in moteurs)
    bloc = json.loads((dossier / protocole["etape_10"]["seuils_et_verdicts"]).read_text())
    lue = next(r for r in bloc["repetitions"] if r["numero"] == protocole["etape_10"]["repetition_lue"])
    with gzip.open(dossier / protocole["etape_10"]["detail"], "rt", encoding="utf-8") as f:
        detail = next(r for r in json.load(f)["repetitions"] if r["numero"] == protocole["etape_10"]["repetition_lue"])
    for moteur in moteurs:
        assert 0 < lue["variantes"][moteur]["verdicts"]["seuil"] < 1
        assert len(detail["variantes"][moteur]["passages"]) == protocole["flux"]["passages"]
        # chaque moteur lu a tenu ou non le budget image par image : c'est écrit, pas supposé
        assert lue["variantes"][moteur]["latence"]["chaine_sans_lecture"]["mediane"] > 0
    # Core ML FP32 n'est pas rejoué : sa médiane image par image dépasse le budget, comme le protocole le dit
    assert lue["variantes"]["coreml_fp32"]["latence"]["chaine_sans_lecture"]["mediane"] > BUDGET_MS
    assert "coreml_fp32" not in moteurs


def test_le_protocole_ne_promet_pas_plus_que_la_mesure():
    texte = PROTOCOLE.read_text()
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "la chaîne n'est pas présentée comme temps réel" in texte and texte.count("temps réel") == 1
    for point in ("Ce qui change, et rien d'autre", "Ce qui était connu avant la mesure", "Ce qui sera publié, quoi qu'il arrive",
                  "Ce que la mesure ne dira pas", "Ce qui suivra la mesure", "aucune n'est écartée", "tiré au sort une seule fois",
                  "Aucune caméra n'est branchée", "Ce décalage est simulé", "Aucun nom de processus n'est relevé ni publié",
                  "ne sont pas\n#     réécrites", "la\n#     lecture « tenu » non plus", "Rien de tout cela\n#     n'est une mesure de cette étape",
                  "Le résumé du README n'est pas modifié", "Les durées se lisent à 0,1 ms",
                  "journal des pièces et file de révision"):
        assert point in texte, point
    assert max(len(ligne) for ligne in texte.splitlines() if ligne.startswith("#")) <= 118


# ------------------------------------------------------------------ les chiffres d'une exécution et la grille

def test_les_chiffres_d_une_execution_se_recalculent_a_partir_des_images(etape5, protocole):
    budget, periode = flux.budget_ms(etape5), flux.periode_ms(protocole)
    assert round(budget, 1) == 22.2 and round(periode, 1) == 66.7 and flux.decimales_de_la_grille(protocole) == 1
    # deux instants, trois caméras livrées ensemble et servies l'une après l'autre : la troisième attend les deux autres
    images = [[1, 0, 0.0, 14.0, 14.3], [1, 1, 14.3, 14.0, 28.6], [1, 2, 28.6, 14.0, 42.9],
              [2, 2, 0.1, 14.2, 14.6], [2, 0, 14.6, 14.2, 29.1], [2, 1, 29.1, 14.2, 43.6]]
    assert flux.rangs_de_service(images) == [1, 2, 3, 1, 2, 3]          # le rang de service, pas celui de la caméra
    chiffres = flux.chiffres_des_images(images, budget, periode)
    assert chiffres["total_ms"] == {"mediane": 28.85, "p95": 43.6, "max": 43.6, "mesures": 6}
    assert chiffres["file_ms"]["mediane"] == 14.45 and chiffres["calcul_ms"] == {"mediane": 14.1, "p95": 14.2, "max": 14.2,
                                                                                 "mesures": 6}
    assert {rang: r["mediane"] for rang, r in chiffres["total_par_rang_de_service"].items()} == {"1": 14.45, "2": 28.85,
                                                                                                 "3": 43.25}
    assert chiffres["images_sous_le_budget"] == 2 and chiffres["images_sous_la_periode"] == 6
    assert flux.resumer([]) is None and flux.combinaison_lue(protocole) == "coreml_int8/simultanee"
    assert flux.combinaisons(protocole) == [f"{t}/{a}" for t in protocole["traitements"]["noms"]
                                            for a in protocole["arrivees"]["noms"]]


def execution(p95, ecartees=0, memes=25, une_par_passage=True):
    return {"total_ms": {"mediane": p95 - 5, "p95": p95, "max": p95 + 9, "mesures": 2400},
            "images": {"ecartees_tampon_plein": ecartees},
            "pieces": {"passages": 25, "une_piece_par_passage": une_par_passage, "memes_verdicts": memes}}


def test_les_conditions_se_lisent_a_la_precision_des_pages(etape5, protocole):
    budget, periode = flux.budget_ms(etape5), flux.periode_ms(protocole)
    conditions = lambda e: flux.conditions_d_une_execution(e, budget, periode)     # noqa: E731
    toutes = {c: True for c in flux.CONDITIONS}
    assert tuple(protocole["lecture"]["conditions"]) == flux.CONDITIONS
    assert conditions(execution(19.2)) == toutes
    # un 95e centile qui s'écrit 22,2 ms ne dépasse pas le budget; 22,3 ms le dépasse
    assert conditions(execution(22.24)) == toutes
    assert conditions(execution(22.26)) == dict(toutes, budget_par_image=False)
    # de même pour la période d'une caméra : 66,7 ms tient, 66,8 ms non
    assert conditions(execution(66.74)) == dict(toutes, budget_par_image=False)
    assert conditions(execution(66.76)) == dict(toutes, budget_par_image=False, avant_l_image_suivante=False)
    # une seule image écartée, un seul verdict différent, une pièce de trop : la condition manque
    assert conditions(execution(19.2, ecartees=1)) == dict(toutes, aucune_image_perdue=False)
    assert conditions(execution(19.2, memes=24)) == dict(toutes, memes_verdicts=False)
    assert conditions(execution(19.2, une_par_passage=False)) == dict(toutes, memes_verdicts=False)


def test_la_grille_ne_dit_tenu_que_si_le_budget_tient_a_chaque_repetition():
    def e(**manques):
        return {"conditions": {c: c not in manques for c in flux.CONDITIONS}}
    tenue, depassee = e(), e(budget_par_image=True)
    assert flux.lecture([tenue] * 5, 5) == flux.TENU
    assert flux.lecture([tenue] * 4 + [depassee], 5) == flux.SUIVI          # une seule répétition hors budget suffit
    assert flux.lecture([depassee] * 5, 5) == flux.SUIVI
    assert flux.lecture([depassee] * 4 + [e(budget_par_image=True, avant_l_image_suivante=True)], 5) == flux.NON_SUIVI
    assert flux.lecture([tenue] * 4 + [e(aucune_image_perdue=True)], 5) == flux.NON_SUIVI
    assert flux.lecture([depassee] * 4 + [e(budget_par_image=True, memes_verdicts=True)], 5) == flux.NON_SUIVI
    # moins de répétitions que prévu : aucune autre lecture n'est donnée, même si tout tient
    assert flux.lecture([tenue] * 4, 5) == flux.INCOMPLETE and flux.lecture([], 5) == flux.INCOMPLETE
    assert flux.lecture([tenue] * 4 + [{"echec": "RuntimeError"}], 5) == flux.INCOMPLETE


def test_les_seuils_et_les_verdicts_sont_ceux_que_l_etape_10_a_publies(protocole, etape5, etape10, tmp_path):
    lu = flux.lire_l_etape_10(protocole, etape5)
    moteurs = {"coreml_fp16", "coreml_int8", REFERENCE}
    assert set(lu["seuils"]) == set(lu["verdicts"]) == set(lu["fiche"]["modeles"]) == moteurs      # pas Core ML FP32
    bloc = json.loads((etape10[1] / protocole["etape_10"]["seuils_et_verdicts"]).read_text())["repetitions"][0]
    detail = rep.lire_le_detail(etape10[1] / protocole["etape_10"]["detail"])["repetitions"][0]
    for moteur in moteurs:
        assert lu["seuils"][moteur] == bloc["variantes"][moteur]["verdicts"]["seuil"]
        passages = detail["variantes"][moteur]["passages"]
        assert lu["verdicts"][moteur] == {p["cle"]: p["verdict"] for p in passages} and len(passages) == 25
        # le seuil publié est arrondi à 4 décimales : il redonne chaque verdict publié, avec de la marge
        assert all((p["score"] >= lu["seuils"][moteur]) == (p["verdict"] == "NOK") for p in passages)
        assert min(abs(p["score"] - lu["seuils"][moteur]) for p in passages) > 0.01
    # chaque moteur a son seuil : celui de la référence ne sert pas aux modèles Core ML
    assert len(set(lu["seuils"].values())) == 3
    # sans les fichiers de l'étape 10, la mesure s'arrête : rien n'est exporté ni réévalué ici
    with pytest.raises(flux.Arret, match="manque dans les mesures publiées de l'étape 10"):
        flux.lire_l_etape_10(protocole, etape5, tmp_path)


# ------------------------------------------------------------------ la commande, avec des rejeux d'imitation

INSTANTS = 12                       # instants par passage dans le rejeu d'imitation : trois images chacun
CALCUL = {"coreml_int8": 14.0, "coreml_fp16": 14.2, "pytorch_serie": 19.8, "pytorch_lots": 40.0}
BOUCLE = 0.3                        # ce que la boucle ajoute au calcul d'une image, en ms


def faux_rejeu(calcul=None, echecs=(), ecartees=None, verdicts=None, retards=None):
    """Un remplaçant de flux.executer_dans_un_processus : ce qu'un rejeu relèverait si le calcul d'une image durait
    `calcul[traitement]` ms (plus 0,01 ms par répétition), sans autre attente que celle de la file. echecs, ecartees,
    verdicts, retards : par (traitement, arrivée, rang de la répétition)."""
    calcul, appels = {**CALCUL, **(calcul or {})}, {}

    def executer(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
        rang = appels[(traitement, arrivee)] = appels.get((traitement, arrivee), 0) + 1
        if (traitement, arrivee, rang) in echecs:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        reglage = protocole["traitements"][traitement]
        attendus = flux.lire_l_etape_10(protocole, etape5)["verdicts"][reglage["moteur"]]
        cles, ms, par_image, tic = sorted(attendus)[:limite], calcul[traitement] + 0.01 * rang, [], 0
        for _ in cles:
            for _ in range(INSTANTS):
                tic += 1
                for camera in range(3):
                    if reglage["lot_max"] > 1:              # un seul appel pour les trois images
                        file = 1.0
                    elif arrivee == "simultanee":           # la deuxième attend la première, la troisième les deux autres
                        file = camera * (ms + BOUCLE)
                    else:                                   # la précédente est sortie quand l'image arrive
                        file = 0.2
                    par_image.append([tic, camera, file, ms, file + ms + BOUCLE])
            tic += 15
        change = (verdicts or {}).get((traitement, arrivee, rang), {})
        pieces = [{"numero": numero, "sources": [cle], "verdict": change.get(cle, attendus[cle]), "score": 0.5,
                   "scores": {}, "camera_decisive": None, "alerte_apres_ms": 310.0 if attendus[cle] == "NOK" else None,
                   "delai_verdict_ms": 512.0 + rang} for numero, cle in enumerate(cles, 1)]
        perdues = (ecartees or {}).get((traitement, arrivee, rang), 0)
        brut = {"traitement": traitement, "arrivee": arrivee, "moteur": reglage["moteur"],
                "materiel": "Imitation (processeur)", "seuil": seuil, "debut": "2026-12-10 10:00:00", "flux_s": 86.4,
                "passages": cles,
                "images": {"livrees": len(par_image) + perdues, "ecartees_tampon_plein": perdues,
                           "livrees_en_retard": (retards or {}).get((traitement, arrivee, rang), 0),
                           "recues": len(par_image), "traitees": len(par_image), "immobiles": 0, "hors_ordre": 0,
                           "convoyeur_vide": 9},
                "par_image": par_image, "pieces": pieces}
        if reglage["lot_max"] > 1:
            brut["lots"] = [3] * (len(par_image) // 3)
        return brut
    return executer


def total_attendu(traitement, rang, service=3):
    """Le total du rejeu d'imitation, en arrivée simultanée, pour l'image servie au rang donné."""
    return round(service * (CALCUL[traitement] + 0.01 * rang + BOUCLE), 2)


def releve(occupe=11.0):
    return lambda fenetre: {"fenetre_s": fenetre, "processeur_occupe_pct": occupe, "memoire_disponible_pct": 87.0,
                            "charge_1_min": 1.5, "processus": 600}


def sans_verifier(fiche, etape5, dossier_poids=None):
    return {nom: {etape: f"{etape}_{nom}" for etape in ("etape1", "etape2")} for nom in fiche["modeles"]}


def preparer(protocole, etape5, racine):
    """Ce que l'étape relit des étapes 0 et 10, copié dans `racine` : rend le dossier où la mesure s'écrira."""
    decoupage, e10 = etape5["mesure"]["decoupage"], protocole["etape_10"]
    (racine / decoupage / e10["dossier"]).mkdir(parents=True, exist_ok=True)
    for nom in (flux.PUBLICATION_ETAPE_0, *(f"{e10['dossier']}/{fichier}" for fichier in (
            e10["modeles"], e10["seuils_et_verdicts"], e10["detail"], "synthese.json"))):
        shutil.copy(RESULTATS / decoupage / nom, racine / decoupage / nom)
    return flux.dossier_des_mesures(protocole, etape5, racine)


def mesurer(protocole, etape5, racine, executer=None, **options):
    return flux.mesurer(protocole, etape5, racine, travail=racine / "travail", executer=executer or faux_rejeu(),
                        relever=releve(), verifier=sans_verifier, **options)


@pytest.fixture()
def mesure_faite(protocole, etape5, etape10, tmp_path):
    """Les 5 répétitions d'imitation, et leur synthèse."""
    dossier = preparer(protocole, etape5, tmp_path)
    mesurer(protocole, etape5, tmp_path)
    synthese, verifies = flux.relire(protocole, etape5, etape10[0], tmp_path)
    return tmp_path, dossier, synthese, verifies


def test_les_repetitions_suivent_l_ordre_tire_au_sort_et_une_repetition_complete_n_est_jamais_refaite(protocole, etape5,
                                                                                                    tmp_path):
    dossier = preparer(protocole, etape5, tmp_path)
    publie = {f: f.read_bytes() for f in (tmp_path / etape5["mesure"]["decoupage"]).rglob("*") if f.is_file()}
    faits = mesurer(protocole, etape5, tmp_path)
    assert [r["numero"] for r in faits] == [1, 2, 3, 4, 5] and all(r["complete"] for r in faits)
    lu = flux.lire_l_etape_10(protocole, etape5)
    for rapport in faits:
        ordre = protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["ordre"] == ordre == [f"{e['traitement']}/{e['arrivee']}" for e in rapport["executions"]]
        assert [e["rang"] for e in rapport["executions"]] == list(range(1, 9)) and "limite_passages" not in rapport
        # l'état de la machine est relevé avant la répétition, sans nom de processus
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *protocole["etat_de_la_machine"]["releves"]}
        # chaque moteur reçoit le seuil qu'il a choisi à l'étape 10, et ses modèles sont ceux de la fiche
        assert all(e["seuil"] == lu["seuils"][e["moteur"]] for e in rapport["executions"])
        assert rapport["modeles"] == {moteur: {etape: modele["sha256"] for etape, modele in etapes.items()}
                                      for moteur, etapes in lu["fiche"]["modeles"].items()}
        assert rapport["meta"]["commande"] == "python scripts/banc_flux.py mesurer"
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        assert rapport["budget_ms_par_image"] == 22.2 and rapport["periode_ms"] == 66.7
    une = next(e for e in faits[0]["executions"] if (e["traitement"], e["arrivee"]) == ("coreml_int8", "simultanee"))
    assert une["images"]["traitees"] == une["total_ms"]["mesures"] == 25 * INSTANTS * 3
    assert une["total_ms"]["p95"] == total_attendu("coreml_int8", 1) and une["file_ms"]["mediane"] == round(14.31, 2)
    assert une["pieces"] == {"passages": 25, "pieces_rendues": 25, "une_piece_par_passage": True, "memes_verdicts": 25,
                             "differences": []}
    assert une["conditions"] == {"aucune_image_perdue": True, "memes_verdicts": True, "avant_l_image_suivante": True,
                                 "budget_par_image": False}
    # l'alerte ne se mesure que pour les pièces signalées : celles que ce moteur rejette hors ligne
    assert une["alerte_apres_ms"]["mesures"] == sum(v == "NOK" for v in lu["verdicts"]["coreml_int8"].values()) == 15
    assert une["delai_verdict_ms"] == {"mediane": 513.0, "p95": 513.0, "max": 513.0, "mesures": 25}
    assert "lots" not in une and "pieces_detail" not in une
    lots = next(e for e in faits[0]["executions"] if e["traitement"] == "pytorch_lots")
    assert lots["lots"] == {"nombre": 25 * INSTANTS, "taille_moyenne": 3.0}
    # tout s'écrit dans un dossier à part : un rapport et un détail par répétition
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        [f"repetition_{n}.json" for n in range(1, 6)] + [f"detail_{n}.json.gz" for n in range(1, 6)])
    # relancée, la commande ne refait aucune répétition complète, quoi que le rejeu donnerait cette fois
    avant = {f.name: f.read_bytes() for f in dossier.iterdir()}
    assert mesurer(protocole, etape5, tmp_path, executer=faux_rejeu(calcul={"coreml_int8": 5.0})) == []
    assert {f.name: f.read_bytes() for f in dossier.iterdir()} == avant
    # aucun fichier des étapes 0 et 10 n'est réécrit
    assert all(f.read_bytes() == contenu for f, contenu in publie.items())


def test_une_repetition_interrompue_est_mise_de_cote_et_refaite_en_entier(protocole, etape5, etape10, tmp_path):
    dossier = preparer(protocole, etape5, tmp_path)
    appels, complet = {"n": 0}, faux_rejeu()

    def panne(*arguments, **options):
        appels["n"] += 1
        if appels["n"] > 2 * 8 + 3:                     # la machine est reprise pendant la troisième répétition
            raise KeyboardInterrupt
        return complet(*arguments, **options)
    with pytest.raises(KeyboardInterrupt):
        mesurer(protocole, etape5, tmp_path, executer=panne)
    interrompue = json.loads((dossier / "repetition_3.json").read_text())
    assert not interrompue["complete"] and len(interrompue["executions"]) == 3
    assert not (dossier / "repetition_4.json").exists()
    # la synthèse ne compte que les répétitions complètes : la lecture est incomplète
    synthese, _ = flux.relire(protocole, etape5, etape10[0], tmp_path)
    assert synthese["repetitions_mesurees"] == 2 and synthese["lecture"]["etape"] == flux.INCOMPLETE
    faits = mesurer(protocole, etape5, tmp_path)
    assert [r["numero"] for r in faits] == [3, 4, 5]                     # les deux premières ne sont pas refaites
    assert len(json.loads((dossier / "repetition_3.json").read_text())["executions"]) == 8
    # rien n'est effacé : le rapport et le détail de la répétition abandonnée restent à côté
    assert json.loads((dossier / "repetition_3_abandonnee_1.json").read_text()) == interrompue
    assert len(rep.lire_le_detail(dossier / "detail_3_abandonnee_1.json.gz")["executions"]) == 3
    synthese, _ = flux.relire(protocole, etape5, etape10[0], tmp_path)
    assert synthese["repetitions_mesurees"] == 5 and synthese["lecture"]["etape"] == flux.SUIVI


def test_un_traitement_qui_echoue_est_publie_avec_son_echec_et_sa_lecture_est_incomplete(protocole, etape5, etape10,
                                                                                         tmp_path):
    preparer(protocole, etape5, tmp_path)
    faits = mesurer(protocole, etape5, tmp_path, executer=faux_rejeu(echecs={("coreml_int8", "simultanee", 3)}))
    troisieme = faits[2]
    echec = next(e for e in troisieme["executions"] if (e["traitement"], e["arrivee"]) == ("coreml_int8", "simultanee"))
    assert echec == {"rang": echec["rang"], "traitement": "coreml_int8", "arrivee": "simultanee", "moteur": "coreml_int8",
                     "echec": "RuntimeError: le rejeu du flux a échoué (code 1)"}
    assert troisieme["complete"] and sum("conditions" in e for e in troisieme["executions"]) == 7   # les autres sont mesurés
    synthese, _ = flux.relire(protocole, etape5, etape10[0], tmp_path)
    lue = synthese["combinaisons"]["coreml_int8/simultanee"]
    assert (lue["mesurees"], lue["echecs"], len(lue["total"]["p95"])) == (4, 1, 4)
    assert lue["lecture"] == synthese["lecture"]["etape"] == flux.INCOMPLETE
    assert synthese["combinaisons"]["coreml_int8/decalee"]["lecture"] == flux.TENU               # les autres se lisent


def test_un_essai_s_ecrit_hors_des_mesures_publiees(protocole, etape5, tmp_path):
    dossier = preparer(protocole, etape5, tmp_path)
    faits = mesurer(protocole, etape5, tmp_path, limite=2)
    assert len(faits) == 1 and faits[0]["limite_passages"] == 2 and len(faits[0]["executions"]) == 8
    assert all(e["pieces"]["passages"] == 2 and e["pieces"]["memes_verdicts"] == 2 for e in faits[0]["executions"])
    assert not dossier.exists()
    assert (tmp_path / "travail" / "essai" / "repetition_1.json").exists()
    # un essai ne compte pas comme une répétition : la mesure part ensuite de la première
    assert [r["numero"] for r in mesurer(protocole, etape5, tmp_path)] == [1, 2, 3, 4, 5]


def test_la_synthese_met_les_repetitions_cote_a_cote_et_lit_la_grille(protocole, etape5, etape10, mesure_faite):
    racine, dossier, synthese, _ = mesure_faite
    assert synthese["lecture"] == {"traitement": "coreml_int8", "arrivee": "simultanee", "precision_ms": 0.1,
                                   "etape": flux.SUIVI}
    assert list(synthese["combinaisons"]) == flux.combinaisons(protocole)
    lue = synthese["combinaisons"]["coreml_int8/simultanee"]
    assert lue["total"]["p95"] == [total_attendu("coreml_int8", rang) for rang in range(1, 6)]
    assert lue["total_par_rang_de_service"] == {str(service): [total_attendu("coreml_int8", rang, service)
                                                                for rang in range(1, 6)] for service in (1, 2, 3)}
    assert lue["conditions"] == {"aucune_image_perdue": 5, "memes_verdicts": 5, "avant_l_image_suivante": 5,
                                 "budget_par_image": 0}
    assert lue["images"]["ecartees_tampon_plein"] == [0] * 5 and lue["images_sous_le_budget"] == [25 * INSTANTS] * 5
    assert (lue["mesurees"], lue["echecs"], lue["moteur"]) == (5, 0, "coreml_int8")
    # livrées un tiers de période après la précédente, les mêmes images tiennent le budget : l'écart est l'attente
    assert synthese["combinaisons"]["coreml_int8/decalee"]["lecture"] == flux.TENU
    assert synthese["combinaisons"]["pytorch_serie/simultanee"]["lecture"] == flux.SUIVI
    assert synthese["combinaisons"]["pytorch_lots/simultanee"]["lecture"] == flux.SUIVI
    assert (synthese["repetitions_prevues"], synthese["repetitions_mesurees"], synthese["memes_modeles"]) == (5, 5, True)
    assert synthese["etat_de_la_machine"]["processeur_occupe_pct"] == {"min": 11.0, "max": 11.0}
    assert (synthese["budget_ms_par_image"], synthese["periode_ms"], synthese["passages"]) == (22.2, 66.7, 25)
    # à côté, sans les réécrire : l'inspection en direct de l'étape 0 et la latence image par image de l'étape 10
    publie = json.loads((RESULTATS / etape5["mesure"]["decoupage"] / flux.PUBLICATION_ETAPE_0).read_text())
    assert (synthese["etape_0"]["mediane"], synthese["etape_0"]["p95"]) == (publie["latence_ms"]["mediane"],
                                                                            publie["latence_ms"]["p95"]) == (45.3, 53.3)
    synthese_10 = json.loads((etape10[1] / etape10[0]["mesure"]["synthese"]).read_text())["variantes"]["coreml_int8"]
    toutes = synthese_10["mediane"]["ordinaire"] + synthese_10["mediane"]["dedie"]
    assert synthese["etape_10"]["moteurs"]["coreml_int8"]["mediane"] == {"min": min(toutes), "max": max(toutes)}
    assert set(synthese["etape_10"]["moteurs"]) == {"coreml_fp16", "coreml_int8", REFERENCE}
    # relue, la synthèse redonne le même fichier
    avant = (dossier / "synthese.json").read_bytes()
    assert flux.relire(protocole, etape5, etape10[0], racine)[0] == synthese
    assert (dossier / "synthese.json").read_bytes() == avant


def test_chaque_chiffre_du_rapport_se_recalcule_a_partir_du_detail_publie(protocole, etape5, etape10, mesure_faite):
    racine, dossier, _, verifies = mesure_faite
    assert verifies > 5 * 8 * 30
    rapport = json.loads((dossier / "repetition_2.json").read_text())
    detail = rep.lire_le_detail(dossier / "detail_2.json.gz")
    une = detail["executions"][0]
    assert set(une) == {"rang", "traitement", "arrivee", "passages", "images", "pieces"} | (
        {"lots"} if une["traitement"] == "pytorch_lots" else set())
    assert len(une["images"]) == 25 * INSTANTS * 3 and len(une["images"][0]) == 5 and len(une["passages"]) == 25
    assert set(une["pieces"][0]) == {"sources", "verdict", "score", "alerte_apres_ms", "delai_verdict_ms"}
    # un chiffre du rapport qui ne vient pas du détail arrête la relecture
    rapport["executions"][0]["total_ms"]["p95"] -= 0.5
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    with pytest.raises(flux.Arret, match="le détail publié ne redonne pas le rapport : répétition 2"):
        flux.relire(protocole, etape5, etape10[0], racine)
    rapport["executions"][0]["total_ms"]["p95"] += 0.5
    rapport["executions"][0]["conditions"]["budget_par_image"] = True              # une condition embellie non plus
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    with pytest.raises(flux.Arret, match="conditions"):
        flux.relire(protocole, etape5, etape10[0], racine)
    (dossier / "detail_2.json.gz").unlink()
    with pytest.raises(flux.Arret, match="detail_2.json.gz manque"):
        flux.relire(protocole, etape5, etape10[0], racine)


def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, etape5, monkeypatch):
    assert commande.SOUS_COMMANDES == ("mesurer", "relire", "executer")
    assert set(commande.LECTURES) == {flux.TENU, flux.SUIVI, flux.NON_SUIVI, flux.INCOMPLETE}
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court; les arguments du rejeu sont ceux que « mesurer » passe à « executer »
    assert source.count('ap.add_argument("--') == 2 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    # (les deux tailles, que seule l'étape 12 du journal donne, sont des arguments du rejeu elles aussi)
    assert source.count("argparse.SUPPRESS") == 3 and "temps réel" in commande.__doc__
    assert flux.COMMANDE == Path(commande.__file__) and protocole["mesure"]["commande"] == "python scripts/banc_flux.py"
    # hors de l'environnement du protocole, elle le dit au lieu de mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("mesurer", "executer"):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    import torch
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="GPU Apple"):
        commande.main(["mesurer"])
    # « executer » ne se lance pas à la main
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(SystemExit, match="ne se lance pas à la main"):
        commande.main(["executer", "--traitement", "coreml_int8"])
    with pytest.raises(SystemExit):
        commande.main(["mesurer_bis"])


def test_relire_se_lance_partout_et_dit_la_lecture(protocole, etape5, mesure_faite, monkeypatch, capsys):
    racine, dossier, _, verifies = mesure_faite
    relire = flux.relire
    monkeypatch.setattr(flux, "relire", lambda p, e5, e10: relire(p, e5, e10, racine))
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert f"{verifies} chiffres des rapports se recalculent à partir du détail publié" in sortie
    assert "coreml_int8/simultanee     médiane 28.6 à 28.7, 95e centile 42.9 à 43.0, images écartées 0 -> suivi" in sortie
    assert "coreml_int8/decalee        médiane 14.5 à 14.6, 95e centile 14.5 à 14.6, images écartées 0 -> tenu" in sortie
    assert sortie.strip().endswith("Lecture de l'étape, selon la grille fixée avant la mesure (coreml_int8, arrivée "
                                   "simultanee) : suivi")
    for fichier in dossier.glob("repetition_*.json"):
        fichier.rename(fichier.with_suffix(".ailleurs"))
    with pytest.raises(SystemExit, match="Arrêt : aucune répétition complète n'est mesurée"):
        commande.main(["relire"])


def test_le_rejeu_lance_la_commande_dans_un_processus_a_elle(protocole, etape5, tmp_path, monkeypatch):
    lancees = []

    def faux_processus(arguments, timeout=None):
        lancees.append((arguments, timeout))
        sortie = Path(arguments[arguments.index("--sortie") + 1])
        sortie.write_text(json.dumps({"traitement": arguments[arguments.index("--traitement") + 1]}))
        return type("Fini", (), {"returncode": 0})()
    monkeypatch.setattr(flux.subprocess, "run", faux_processus)
    modeles = {"etape1": tmp_path / "etape1_int8.mlpackage", "etape2": tmp_path / "etape2_type_int8.mlpackage"}
    brut = flux.executer_dans_un_processus(protocole, etape5, "coreml_int8", "decalee", modeles, 0.4331, tmp_path / "t", 2)
    arguments, delai = lancees[0]
    assert brut == {"traitement": "coreml_int8"} and delai == flux.DELAI_D_UNE_EXECUTION_S
    assert arguments[:3] == [sys.executable, str(flux.COMMANDE), "executer"]
    assert arguments[3:] == ["--traitement", "coreml_int8", "--arrivee", "decalee", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--seuil", "0.4331", "--sortie",
                             str(tmp_path / "t" / "execution.json"), "--limite", "2"]
    # un rejeu qui échoue n'est pas lu à la place du suivant : le fichier du précédent est retiré d'abord
    monkeypatch.setattr(flux.subprocess, "run", lambda arguments, timeout=None: type("Fini", (), {"returncode": 1})())
    with pytest.raises(RuntimeError, match="le rejeu du flux a échoué"):
        flux.executer_dans_un_processus(protocole, etape5, "coreml_int8", "decalee", modeles, 0.4331, tmp_path / "t")
    assert not (tmp_path / "t" / "execution.json").exists()


# ------------------------------------------------------------------ un rejeu avec de vrais fils, sur un jeu d'imitation

class ChaineDImitation:
    """À la place des deux modèles : la pièce est le rectangle clair de l'image d'imitation, le défaut son carré
    sombre. Chaque appel dure quelques millisecondes, pour que des images attendent dans la file."""
    noms_defaut = ["vis_manquante", "fente_brisee"]
    DUREE_S = 0.004

    def __init__(self, etape1, etape2, appareil, taille_etape1=640, taille_etape2=640):
        self.construite_avec = (str(etape1), str(etape2), appareil, taille_etape1, taille_etape2)
        self.appels, self.echauffements = [], []

    def echauffer(self, image, lot_max=3):
        self.echauffements.append(lot_max)

    def traiter(self, pixels):
        self.appels.append(1)
        time.sleep(self.DUREE_S)
        return self._detecter(pixels)

    def traiter_lot(self, images):
        self.appels.append(len(images))
        time.sleep(self.DUREE_S)
        return [self._detecter(pixels) for pixels in images]

    @staticmethod
    def _detecter(pixels):
        gris = pixels[:, :, 0]
        lignes, colonnes = (gris > 150).any(axis=1).nonzero()[0], (gris > 150).any(axis=0).nonzero()[0]
        if not len(lignes):
            return {"detections": []}
        x0, x1, y0, y1 = int(colonnes[0]), int(colonnes[-1]), int(lignes[0]), int(lignes[-1])
        sombre = gris[y0:y1, x0:x1] < 40
        defauts = [{"boite": [x0 + 30.0, y0 + 40.0, x0 + 42.0, y0 + 52.0], "conf": 0.8, "classe": 0}] if sombre.any() else []
        return {"detections": [{"boite": [float(x0), float(y0), float(x1), float(y1)], "conf": 0.9, "defauts": defauts}]}


@pytest.mark.parametrize("traitement, arrivee", [("coreml_int8", "simultanee"), ("coreml_int8", "decalee"),
                                                 ("pytorch_lots", "simultanee")])
def test_le_rejeu_du_flux_releve_l_attente_le_calcul_et_le_total(protocole, etape5, tmp_path, monkeypatch, traitement,
                                                                arrivee):
    from inspection import chaine, chemins
    decoupage = fabriquer(tmp_path / "jeu")
    monkeypatch.setattr(chemins, "DONNEES_BRUTES", tmp_path / "jeu")
    monkeypatch.setattr(chemins, "fichier_decoupage", lambda nom: decoupage)
    monkeypatch.setattr(chemins, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    construites = []
    monkeypatch.setattr(chaine, "ChaineInspection", lambda *a: construites.append(ChaineDImitation(*a)) or construites[-1])
    brut = commande.rejouer_le_flux(protocole, etape5, traitement, arrivee, "etape1", "etape2", 0.5, tmp_path / "travail")
    modeles, reglage = construites[0], protocole["traitements"][traitement]
    coreml = reglage["moteur"] != REFERENCE
    # Core ML choisit ses unités de calcul; les poids PyTorch vont sur l'appareil de la référence de l'étape 5
    assert modeles.construite_avec == ("etape1", "etape2", "cpu" if coreml else etape5["reference"]["appareil"],
                                       etape5["moteur"]["taille_etape1"], etape5["moteur"]["taille_etape2"])
    assert modeles.echauffements == [reglage["lot_max"]]                         # avant le départ du flux
    assert brut["materiel"] == ("Imitation (processeur et moteur neuronal)" if coreml else "Imitation (mps)")
    passages, images = PASSAGES["test"], 3 * 8 * len(PASSAGES["test"])
    assert brut["passages"] == sorted(passages) and (brut["traitement"], brut["arrivee"]) == (traitement, arrivee)
    compte = brut["images"]
    assert compte["livrees"] == images == compte["recues"] + compte["ecartees_tampon_plein"]
    assert compte["traitees"] == len(brut["par_image"]) == sum(modeles.appels) == compte["recues"] - compte["immobiles"]
    # une image à la fois : un appel par image; par lots : moins d'appels que d'images, et la taille de chaque lot
    if reglage["lot_max"] == 1:
        assert set(modeles.appels) == {1} and "lots" not in brut
    else:
        assert brut["lots"] == modeles.appels and max(brut["lots"]) <= reglage["lot_max"] and len(brut["lots"]) < images
    for instant, camera, file, calcul, total in brut["par_image"]:
        assert camera in (0, 1, 2) and file >= 0 and calcul >= 1000 * ChaineDImitation.DUREE_S
        assert total >= file + calcul - 0.01            # le total compte l'attente, le calcul et le travail de la boucle
    assert [image[0] for image in brut["par_image"]] == sorted(image[0] for image in brut["par_image"])
    # une pièce par passage, avec le verdict que la vérité du jeu d'imitation donne
    assert [(p["sources"], p["verdict"]) for p in brut["pieces"]] == [([cle], "NOK" if "/NOK/" in cle else "OK")
                                                                      for cle in sorted(passages)]
    # le journal des pièces et la file de révision sont écrits, hors des mesures publiées
    assert (tmp_path / "travail" / "rejeu" / "journal.sqlite").exists()
    assert (tmp_path / "travail" / "rejeu" / "a_revoir" / "piece_00001" / "piece.json").exists()
    # ce que le rejeu rend passe tel quel dans le rapport d'une répétition
    attendus = {cle: "NOK" if "/NOK/" in cle else "OK" for cle in passages}
    execution, detail = flux.execution_du_rapport(brut, attendus, flux.budget_ms(etape5), flux.periode_ms(protocole))
    assert execution["conditions"]["memes_verdicts"] and execution["total_ms"]["mesures"] == compte["traitees"]
    assert execution["conditions"]["aucune_image_perdue"] == (compte["ecartees_tampon_plein"] == 0)
    if (traitement, arrivee) == ("coreml_int8", "simultanee") and not compte["ecartees_tampon_plein"]:
        # trois images livrées ensemble et servies l'une après l'autre : la troisième attend plus que la première
        rangs = execution["total_par_rang_de_service"]
        assert rangs["3"]["mediane"] > rangs["1"]["mediane"] + 1000 * ChaineDImitation.DUREE_S
    assert json.loads(json.dumps(detail)) == detail and len(detail["images"]) == compte["traitees"]


# ------------------------------------------------------------------ ce que les pages en écriront

NOM_LU = "Core ML INT8, une image à la fois"
OU = f"Pour {NOM_LU}, les trois caméras livrant au même instant"
LIGNE = "| De la livraison de l'image au résultat, les trois caméras ensemble : budget de 22,2 ms par image | "


def mesures_des_pages(racine):
    """Les mesures publiées (sans les détections brutes, ni celles de cette étape, ni celles de l'étape 22, dont
    l'adoption réécrit la ligne des trois caméras du tableau), copiées dans `racine` : les pages s'y remplissent
    comme dans le dépôt avant cette adoption, avec en plus ce que le test y dépose."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "flux_cameras", "moins_de_pixels",
                                                                        "traitement_adopte"))
    return Mesures(resultats=cible)


def deposer(protocole, etape5, etape10, racine, **imitation):
    cible = racine / "resultats"
    mesures_des_pages(racine)
    preparer(protocole, etape5, cible)
    mesurer(protocole, etape5, cible, executer=faux_rejeu(**imitation))
    return flux.relire(protocole, etape5, etape10[0], cible)[0]


def lignes_du_tableau(mesures):
    return pages.bloc_journal(mesures).split("\n")


def ligne_du_flux(mesures):
    return next((ligne for ligne in lignes_du_tableau(mesures) if ligne.startswith(LIGNE)), None)


def cadence(mesures):
    return next(ligne for ligne in lignes_du_tableau(mesures) if ligne.startswith("| Cadence"))


def etape_du_tableau():
    return pages._jo_etape(11) if 11 in ETAPES_JOURNAL else "—"


def test_avant_la_mesure_les_pages_ne_disent_rien_du_flux(protocole, etape5, tmp_path):
    mesures = mesures_des_pages(tmp_path)
    texte = pages.bloc_journal(mesures, "flux")
    assert texte.startswith("*À mesurer : la latence de la livraison de l'image au résultat, les trois caméras livrant "
                            "ensemble")
    assert texte.endswith(f"`{protocole['mesure']['commande']} mesurer`") and "flux" in SECTIONS_JOURNAL
    assert ligne_du_flux(mesures) is None and "une image à la fois" not in cadence(mesures)
    # des répétitions sans leur synthèse ne suffisent pas : la page ne change pas
    preparer(protocole, etape5, tmp_path / "resultats")
    mesurer(protocole, etape5, tmp_path / "resultats")
    assert pages.bloc_journal(mesures, "flux") == texte and ligne_du_flux(mesures) is None
    provenance = pages.bloc_provenance(mesures_des_pages(tmp_path / "ailleurs"))
    for numero in range(1, 6):
        fichiers = (f"`resultats/supervised_all/flux_cameras/repetition_{numero}.json, "
                    f"resultats/supervised_all/flux_cameras/detail_{numero}.json.gz"
                    + (", resultats/supervised_all/flux_cameras/synthese.json`" if numero == 5 else "`"))
        assert f"| {fichiers} | `python scripts/banc_flux.py mesurer` | à mesurer |" in provenance


def test_un_flux_suivi_est_ecrit_avec_ce_qui_depasse_le_budget(protocole, etape5, etape10, tmp_path):
    synthese = deposer(protocole, etape5, etape10, tmp_path)
    mesures = mesures_des_pages(tmp_path)
    texte = pages.bloc_journal(mesures, "flux")
    lue = synthese["combinaisons"]["coreml_int8/simultanee"]
    plage = pages._flux_plage
    assert plage([42.93, 43.05]) == "42,9 à 43,0 ms" and plage([14.5, 14.52]) == "14,5 ms" and plage([]) == "non mesuré"
    assert plage([0, 4], "") == "0 à 4" and plage([900, 900], "") == "900"
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']} pour Core ML et sur "
                            f"{synthese['materiel_de_la_reference']} pour les poids PyTorch, 5 répétitions, toutes avec "
                            "les mêmes fichiers de modèles. Chacune rejoue les 25 passages de test comme le flux de trois "
                            "caméras")
    assert f"La grille se lit sur {NOM_LU}, en arrivée simultanée : c'est le traitement que le budget suppose" in texte
    assert "budget de 22,2 ms par image, une image par caméra toutes les 66,7 ms" in texte
    # le traitement que la grille lit est en gras, avec ses trois durées, ses images écartées et sa lecture
    assert (f"| **{NOM_LU}** | simultanée | {plage(lue['file']['mediane'])} | {plage(lue['calcul']['mediane'])} | "
            f"{plage(lue['total']['mediane'])} | 42,9 à 43,0 ms | aucune | 5 sur 5 | **suivi** |") in texte
    assert f"| {NOM_LU} | décalée | " in texte and "| aucune | 5 sur 5 | tenu |" in texte
    assert "| PyTorch, par lots de 3 images au plus | simultanée | 1,0 ms | " in texte
    assert "| PyTorch, une image à la fois | simultanée | " in texte and "| Core ML FP16, une image à la fois | décalée | " in texte
    assert texte.count("\n| ") == 1 + 8 + 1                                  # la règle, les 8 combinaisons, et l'en-tête
    rangs = lue["total_par_rang_de_service"]
    assert (f"total à la médiane selon le rang de service de l'image parmi celles du même instant : première servie, "
            f"{plage(rangs['1'])}; deuxième, {plage(rangs['2'])}; troisième, {plage(rangs['3'])}.") in texte
    assert "Images dont le total reste dans le budget : 300 sur 900 traitées." in texte
    assert f"Total le plus long de chaque répétition : {plage(lue['total']['max'])}." in texte
    assert "Le verdict d'une pièce sort, à la médiane, 513 à 517 ms après sa dernière image, par construction" in texte
    # à côté, ce que les étapes 10 et 0 ont publié
    assert ("Une image à la fois, à l'étape 10, la médiane de ce moteur allait de 14,1 à 15,1 ms et son 95e centile de "
            "19,0 à 20,1 ms.") in texte
    assert ("L'inspection en direct publiée à l'étape 0 (PyTorch, par lots de 3 images au plus) donnait 45,3 ms à la "
            "médiane et 53,3 ms au 95e centile, de la livraison au résultat.") in texte
    assert "Processeur occupé : 11,0 %. Mémoire disponible : 87,0 %. Processus : 600." in texte
    assert "Exécutions qui ont échoué" not in texte and "temps réel" not in texte
    assert "Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près." in texte
    assert texte.endswith(
        "Lecture, selon la grille fixée avant la mesure : **flux suivi, budget par image dépassé une fois l'attente "
        f"comptée**. {OU}, aucune image n'est perdue, les verdicts sont ceux que ce moteur rend hors ligne et le 95e "
        "centile du total (42,9 à 43,0 ms) reste sous la période d'une caméra (66,7 ms) à chacune des 5 répétitions : "
        "95 résultats sur 100 au moins sortent avant l'image suivante de la même caméra. Ce 95e centile dépasse le budget "
        "de 22,2 ms par image à chacune des 5 répétitions.")
    assert pages.bloc_journal(mesures, "flux") == texte
    # le tableau du journal gagne une ligne, sous celle de la cadence, qui dit valoir pour une image à la fois
    tableau = lignes_du_tableau(mesures)
    assert tableau.index(ligne_du_flux(mesures)) == tableau.index(cadence(mesures)) + 1
    assert ligne_du_flux(mesures) == (
        LIGNE + "45,3 ms à la médiane et 53,3 ms au 95e centile sur Apple M4 Pro (GPU Apple, MPS) avec PyTorch, par lots "
        "de 3 images au plus; aucune image perdue | **flux suivi, budget par image dépassé une fois l'attente comptée**, "
        f"sur {synthese['materiel']} avec {NOM_LU}, 5 répétitions : {plage(lue['total']['mediane'])} à la médiane et "
        f"42,9 à 43,0 ms au 95e centile; aucune image perdue | {etape_du_tableau()} |")
    assert ". Ces mesures valent pour une image à la fois : les trois caméras ensemble, voir la ligne suivante | " in cadence(mesures)
    assert "14,4 ms à la médiane et 19,2 ms au 95e centile" in cadence(mesures)        # l'étape 5 n'est pas réécrite


@pytest.mark.parametrize("imitation, lecture, phrase, en_bref", [
    ({"calcul": {"coreml_int8": 7.0}}, flux.TENU,
     f"**budget tenu de la livraison au résultat**. {OU}, le 95e centile du total (21,9 à 22,1 ms) reste dans le budget "
     "de 22,2 ms à chacune des 5 répétitions, aucune image n'est perdue et les verdicts sont ceux que ce moteur rend hors "
     "ligne.", "budget tenu, attente comprise"),
    # le budget tient à deux répétitions sur cinq : ce n'est pas « tenu », et la page dit à combien il est dépassé
    ({"calcul": {"coreml_int8": 7.09}}, flux.SUIVI,
     "Ce 95e centile dépasse le budget de 22,2 ms par image à 3 sur 5 répétitions.",
     "flux suivi, budget par image dépassé une fois l'attente comptée"),
    ({"ecartees": {("coreml_int8", "simultanee", 2): 3, ("coreml_int8", "simultanee", 5): 1}}, flux.NON_SUIVI,
     f"**flux non suivi**. {OU}, des images sont perdues à 2 sur 5 répétitions.", "flux non suivi"),
    ({"verdicts": {("coreml_int8", "simultanee", 4): {"connector/NOK/closed_shutter/2/exp_20250812_154632": "OK"}}},
     flux.NON_SUIVI, f"**flux non suivi**. {OU}, les verdicts ne sont pas ceux que ce moteur rend hors ligne à 1 sur 5 "
     "répétitions.", "flux non suivi"),
    ({"calcul": {"coreml_int8": 23.0}, "ecartees": {("coreml_int8", "simultanee", 1): 40}}, flux.NON_SUIVI,
     f"**flux non suivi**. {OU}, des images sont perdues à 1 sur 5 répétitions et le 95e centile du total (69,9 à 70,0 "
     "ms) dépasse la période d'une caméra (66,7 ms) à 5 sur 5 répétitions.", "flux non suivi"),
    ({"echecs": {("coreml_int8", "simultanee", 3)}}, flux.INCOMPLETE,
     f"**lecture incomplète**. {OU}, 4 sur 5 répétitions sont mesurées : la grille ne se lit pas.", "lecture incomplète"),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocole, etape5, etape10, tmp_path, imitation, lecture, phrase, en_bref):
    synthese = deposer(protocole, etape5, etape10, tmp_path, **imitation)
    assert synthese["lecture"]["etape"] == lecture
    mesures = mesures_des_pages(tmp_path)
    texte = pages.bloc_journal(mesures, "flux")
    assert texte.endswith(phrase), texte[-400:]
    assert f"| **{NOM_LU}** | simultanée | " in texte and f"| **{commande.LECTURES[lecture]}** |" in texte
    assert ligne_du_flux(mesures).split(" | ")[2].startswith(f"**{en_bref}**, sur ")
    assert ligne_du_flux(mesures).endswith(f" | {etape_du_tableau()} |")
    # un flux non suivi est dit aussi sur la ligne de la cadence
    suite = "le flux n'est pas suivi (ligne suivante)" if lecture == flux.NON_SUIVI else "voir la ligne suivante"
    assert f". Ces mesures valent pour une image à la fois : les trois caméras ensemble, {suite} | " in cadence(mesures)
    if imitation.get("ecartees"):
        perdues = sum(imitation["ecartees"].values())
        assert f"; {perdues} images perdues sur l'ensemble des répétitions | " in ligne_du_flux(mesures)
        assert f" | 0 à {max(imitation['ecartees'].values())} | " in texte
    if imitation.get("echecs"):
        assert (f"Exécutions qui ont échoué, publiées avec leur échec : {NOM_LU} en arrivée simultanée (1 échec).") in texte
        assert "4 répétitions : " in ligne_du_flux(mesures)
    assert set(pages.FLUX_LECTURES) == set(pages.FLUX_EN_BREF) == set(commande.LECTURES)


def test_un_rejeu_en_retard_est_dit(protocole, etape5, etape10, tmp_path):
    deposer(protocole, etape5, etape10, tmp_path, retards={("coreml_int8", "simultanee", 2): 3,
                                                           ("pytorch_lots", "decalee", 4): 9})
    texte = pages.bloc_journal(mesures_des_pages(tmp_path), "flux")
    assert ("Les fils de caméra ont livré 12 images plus d'une demi-période après l'instant prévu, sur l'ensemble des "
            "exécutions, dont 3 pour la combinaison que la grille lit : le rejeu lui-même a pris du retard à ces "
            "moments-là.") in texte
    assert "à l'instant prévu, à moins d'une demi-période près" not in texte


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape5):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count("<!-- debut:journal flux -->") == 1 and f"(../configs/{PROTOCOLE.name})" in journal
    dossier = flux.dossier_des_mesures(protocole, etape5)
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal flux -->" in suite) == (not mesuree) == (11 not in ETAPES_JOURNAL)
    if not mesuree:
        assert "L'étape 11 est déclarée" in suite and "*À mesurer : la latence de la livraison de l'image au résultat" in suite
        assert f"`{mesure['commande']} mesurer`" in suite
        # ce qui est connu d'avance est écrit avant la mesure : le budget par image n'est pas attendu, attente comprise
        assert "le budget par image n'est donc pas attendu une fois l'attente comptée" in suite
        # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
    assert "temps réel" not in suite
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == protocole["repetitions"]["nombre"]
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()


def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape5, etape10):
    mesure, dossier = protocole["mesure"], flux.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 11 pas encore mesurée")
    publies = flux.rapports_publies(protocole, etape5)
    assert [rapport["numero"] for rapport, _ in publies] == list(range(1, protocole["repetitions"]["nombre"] + 1))
    lu = flux.lire_l_etape_10(protocole, etape5)
    budget, periode = flux.budget_ms(etape5), flux.periode_ms(protocole)
    for rapport, detail in publies:
        assert flux.ecarts_avec_le_detail(rapport, detail, lu["verdicts"], budget, periode)[0] == [], rapport["numero"]
        assert rapport["complete"] and "limite_passages" not in rapport and not rapport["meta"]["code"]["modifie"]
        assert rapport["ordre"] == protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        # les modèles sont les fichiers de l'étape 10, et chaque moteur a gardé le seuil qu'il y a choisi
        assert rapport["modeles"] == {moteur: {etape: modele["sha256"] for etape, modele in etapes.items()}
                                      for moteur, etapes in lu["fiche"]["modeles"].items()}
        assert all(e["seuil"] == lu["seuils"][e["moteur"]] for e in rapport["executions"] if "seuil" in e)
        # aucun nom de processus, aucun chemin de la machine
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *protocole["etat_de_la_machine"]["releves"]}
        assert "/Users/" not in json.dumps(rapport)
    decoupage = RESULTATS / etape5["mesure"]["decoupage"]
    attendue = flux.synthese(protocole, etape5, [rapport for rapport, _ in publies],
                             json.loads((decoupage / flux.PUBLICATION_ETAPE_0).read_text()),
                             json.loads((etape10[1] / etape10[0]["mesure"]["synthese"]).read_text()))
    assert json.loads((dossier / mesure["synthese"]).read_text()) == attendue


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etape5, etape10):
    """« Réaliser » et « Agir » de l'étape 11 sont écrits à la main, sans chiffre mesuré : chaque constat qu'ils
    donnent se relit ici dans la synthèse et les rapports publiés."""
    mesure, dossier = protocole["mesure"], flux.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 11 pas encore mesurée")
    s = json.loads((dossier / mesure["synthese"]).read_text())
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    etape = journal.split("### Étape 11 : ")[1].split("\n## ")[0]
    realiser = etape.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = etape.split("<!-- debut:journal flux -->")[1].split("<!-- fin:journal -->")[0]
    agir = etape.split("**Agir.**")[1].split("\nCommits : ")[0]
    c, prevues, budget, periode = s["combinaisons"], s["repetitions_prevues"], s["budget_ms_par_image"], s["periode_ms"]
    lue = c[f"{s['lecture']['traitement']}/{s['lecture']['arrivee']}"]

    def lu(valeurs):                                                            # les durées se lisent à 0,1 ms
        return [round(x, 1) for x in valeurs]
    assert s["lecture"]["etape"] == flux.SUIVI
    assert agir.strip().startswith("Flux suivi, budget par image dépassé une fois l'attente comptée.")
    # « aucune image perdue, les verdicts qu'il rend hors ligne », « au 95e centile comme pour l'image la plus lente »,
    # « chaque résultat sort avant l'image suivante de la même caméra »
    assert lue["mesurees"] == lue["conditions"]["aucune_image_perdue"] == lue["conditions"]["memes_verdicts"] == prevues
    assert max(lu(lue["total"]["p95"]) + lu(lue["total"]["max"])) <= periode
    assert "au 95e centile comme pour l'image la plus lente" in agir and "chaque résultat sort avant l'image suivante" in agir
    # « plus du double du budget à chaque répétition », « un peu plus d'une image sur trois seulement reste dedans »
    assert min(lue["total"]["p95"]) > 2 * budget and "plus du double du budget à chaque répétition" in agir
    parts = [dedans / traitees for dedans, traitees in zip(lue["images_sous_le_budget"], lue["images"]["traitees"])]
    assert all(1 / 3 < part < 0.4 for part in parts) and "un peu plus d'une image sur trois" in agir
    # « la première image servie reste dans le budget à la médiane, la deuxième attend la première, la troisième… »
    rangs = lue["total_par_rang_de_service"]
    assert max(lu(rangs["1"])) <= budget < min(lu(rangs["2"])) < max(lu(rangs["2"])) < min(lu(rangs["3"]))
    assert "que de la première image servie" in agir
    # « à chaque répétition, sa médiane dépasse la plus haute des médianes de l'étape 10 »
    assert min(lu(lue["calcul"]["mediane"])) > s["etape_10"]["moteurs"][lue["moteur"]]["mediane"]["max"]
    assert "dépasse la plus haute des médianes de l'étape 10" in agir
    # « l'état relevé de la machine n'est pas celui de l'étape 10 : moins de mémoire disponible à chaque répétition »
    etats_10 = json.loads((etape10[1] / etape10[0]["mesure"]["synthese"]).read_text())["etat_de_la_machine"]
    assert s["etat_de_la_machine"]["memoire_disponible_pct"]["max"] < min(
        etat["memoire_disponible_pct"]["min"] for etat in etats_10.values())
    assert "moins de mémoire disponible à chaque répétition" in agir
    # le contrôle décalé : « n'attendent presque plus », le budget tenu aux 5 répétitions avec les deux variantes Core ML
    for nom in ("coreml_int8", "coreml_fp16"):
        decalee = c[f"{nom}/decalee"]
        assert decalee["lecture"] == flux.TENU and decalee["conditions"]["budget_par_image"] == prevues
        assert max(decalee["file"]["mediane"]) < 1.0
    assert "n'attendent presque plus" in agir and "Ce contrôle est simulé" in agir
    # hors de la grille : au 95e centile, les valeurs de Core ML INT8 et de l'inspection par lots se chevauchent, et la
    # médiane de Core ML est plus basse à chaque répétition
    lots = c["pytorch_lots/simultanee"]
    assert max(min(lue["total"]["p95"]), min(lots["total"]["p95"])) <= min(max(lue["total"]["p95"]), max(lots["total"]["p95"]))
    assert max(lue["total"]["mediane"]) < min(lots["total"]["mediane"])
    assert "les valeurs des deux se chevauchent" in agir and "plus basse avec Core ML à chaque répétition" in agir
    # les poids PyTorch une image à la fois : le 95e centile dépasse la période à chaque répétition, sans image écartée
    for arrivee in protocole["arrivees"]["noms"]:
        serie = c[f"pytorch_serie/{arrivee}"]
        assert serie["lecture"] == flux.NON_SUIVI and serie["conditions"]["avant_l_image_suivante"] == 0
        assert serie["conditions"]["aucune_image_perdue"] == serie["mesurees"] == prevues
    assert "dans les deux façons de livrer, sans qu'une image soit écartée" in agir
    # « par lots, livrer les images décalées n'aide pas : c'est le 95e centile le plus haut du tableau »
    assert min(c["pytorch_lots/decalee"]["total"]["p95"]) > max(
        max(x["total"]["p95"]) for cle, x in c.items() if cle != "pytorch_lots/decalee")
    assert "c'est le 95e centile le plus haut du tableau" in agir
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert agir.count("temps réel") == 1 and "La chaîne n'est pas présentée comme temps réel." in agir
    assert "temps réel" not in realiser + verifier
    # « Réaliser » : aucune répétition interrompue, aucun échec, et les commandes de pilotage du début de la mesure
    assert s["repetitions_mesurees"] == prevues and not any(x["echecs"] for x in c.values())
    assert not list(dossier.glob("*abandonnee*"))
    assert "Aucune répétition n'a été interrompue et aucune exécution n'a échoué." in realiser
    assert [cle.split("/")[0] for cle in protocole["ordre"]["repetitions"][0][:2]] == ["pytorch_lots"] * 2
    assert "les deux premières exécutions de la première répétition, toutes deux avec les poids PyTorch par lots" in realiser
    # les trois messages envoyés ensuite : le dernier au début de la troisième exécution, qui donne le 95e centile le
    # plus haut des répétitions de sa combinaison, hors de la grille
    troisieme = protocole["ordre"]["repetitions"][0][2]
    assert troisieme.split("/")[0] == "pytorch_serie" and troisieme != f"{s['lecture']['traitement']}/{s['lecture']['arrivee']}"
    assert c[troisieme]["total"]["p95"][0] == max(c[troisieme]["total"]["p95"])
    assert ("puis elle a envoyé trois messages, le dernier pendant le début de la troisième exécution, avec les poids "
            "PyTorch une image à la fois. Cette troisième exécution, hors de la grille, donne le 95e centile le plus haut "
            "des cinq répétitions de sa combinaison : aucune lecture n'en est tirée.") in realiser
    # les deux éléments du bloc changés après la mesure sont dits, et le bloc les porte
    assert "Deux éléments du bloc qui suit ont été changés après la mesure." in realiser
    assert "95 résultats sur 100 au moins" in realiser and "95 résultats sur 100 au moins sortent avant" in verifier
    assert "Total le plus long de chaque répétition : " in verifier
    # le journal cite le protocole et le code avec lesquels les 5 répétitions ont été mesurées
    cite = re.search(r"^Commits : protocole \[`([0-9a-f]{7})`\].*code \[`([0-9a-f]{7})`\]", etape, flags=re.M)
    assert all(rapport["meta"]["code"]["commit"].startswith(cite.group(2))
               for rapport, _ in flux.rapports_publies(protocole, etape5))
