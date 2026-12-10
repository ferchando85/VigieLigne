"""Le protocole de l'étape 11 (de la livraison de l'image au résultat, les trois caméras ensemble), tel qu'il est
écrit avant toute mesure : il ne redéfinit rien des étapes 5 et 10, le flux est celui de l'inspection en direct
publiée, les traitements, les arrivées, le nombre de répétitions et leur ordre sont fixés, et la grille ne dit
« tenu » que si le budget tient une fois l'attente comptée."""
import gzip
import json
import random
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import RACINE, RESULTATS
from inspection.evaluation import BUDGET_MS, CADENCE, NB_CAMERAS
from inspection.quantification import REFERENCE, lecture_du_budget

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
