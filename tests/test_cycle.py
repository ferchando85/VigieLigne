"""Le cycle complet sur un petit flux d'imitation : dérive détectée, challenger refusé, version déréglée promue de
force puis retirée toute seule, demande de réentraînement. Puis le scénario versionné du dépôt, rejoué tel quel."""
import copy
import gzip
import json
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import cycle as module_cycle
from inspection.cycle import (DOSSIER_CYCLE, FICHIERS, Cycle, VersionRejouee, charger_reglages, charger_versions,
                              comparer_a_l_evaluation, ecrire, fiche_version, planifier, plus_petite_degradation,
                              sensibilite, versions_du_scenario)
from inspection.derive import ALARME, AVERTISSEMENT, NORMAL
from inspection.journal import JournalCycle
from inspection.passage import NOK, NON_CONCLUANT, OK
from inspection.perturbations import ORIGINE
from inspection.registre import (CHALLENGER, CHAMPION, ECARTEE, EN_SERVICE, ENREGISTREE, PRECEDENT, REFUSEE, Registre,
                                 RegistreMemoire)
from tests.imitation import PASSAGES_CYCLE, flux_de_cycle, validation_de_cycle

FENETRE = len(PASSAGES_CYCLE["nominal"])            # 8 pièces : chaque fenêtre nominale contient tous les passages


def phase(nom, fenetres, source="nominal", **options):
    return {"nom": nom, "fenetres": fenetres, "source": source, **options}


def reglages_d_essai(phases):
    """Les seuils du dépôt (porte, niveaux, décision), sur un flux plus petit : fenêtres de 8 pièces."""
    r = copy.deepcopy(charger_reglages())
    r["vigilance"].update(taille_fenetre=FENETRE, pieces_reference=2 * FENETRE)
    r["vigilance"]["etiquettes"] = {"retard_pieces": FENETRE, "fenetre_mobile": 2 * FENETRE, "minimum_pieces": FENETRE}
    r["perturbations"] = {"eclairage": {}, "aveugle": {}}
    r["versions"] = {nom: {"etape1": "etape1", "etape2": "etape2", "description": f"version d'essai « {nom} »"}
                     for nom in ("bonne", "egale", "egale_bis", "moins_separee", "deregle")}
    r["versions"]["deregle"].update(seuil=0.95, detections="bonne")
    r["scenario"] = {"graine": 0, "champion_initial": "bonne", "phases": phases}
    return r


def versions_d_essai():
    """« moins_separee » note moins haut les pièces défectueuses (marge 0,5 au lieu de 0,7) mais les juge toutes
    bien; « deregle » a les détections de « bonne » et un seuil de 0,95 : elle accepte toutes les pièces."""
    return {"bonne": VersionRejouee("bonne", validation_de_cycle(), flux_de_cycle()),
            "egale": VersionRejouee("egale", validation_de_cycle(), flux_de_cycle()),
            "egale_bis": VersionRejouee("egale_bis", validation_de_cycle(), flux_de_cycle()),
            "moins_separee": VersionRejouee("moins_separee", validation_de_cycle(nok=0.6), flux_de_cycle(nok=0.6)),
            "deregle": VersionRejouee("deregle", validation_de_cycle(), flux_de_cycle(), seuil=0.95)}


def planifier_en_ordre(reglages, nominaux, conditions):
    """Le plan du scénario sans tirage : chaque fenêtre parcourt son réservoir dans l'ordre. Les fenêtres nominales
    sont alors identiques à la référence, et les essais ne dépendent pas d'un hasard heureux."""
    rodage, fenetres = planifier(reglages, nominaux, conditions)

    def en_ordre(reservoir, nombre, variante):
        return [(variante, reservoir[rang % len(reservoir)]) for rang in range(nombre)]

    for f in fenetres:
        f["pieces"] = en_ordre(conditions if f["source"] == "conditions" else nominaux, len(f["pieces"]), f["variante"])
    return en_ordre(nominaux, len(rodage), ORIGINE), fenetres


@pytest.fixture
def cycle_d_essai(tmp_path, monkeypatch):
    monkeypatch.setattr(module_cycle, "planifier", planifier_en_ordre)
    journaux = []

    def fabriquer(phases, registre=None):
        journaux.append(JournalCycle(tmp_path / f"journal_{len(journaux)}.sqlite"))
        return Cycle(reglages_d_essai(phases), versions_d_essai(), registre or RegistreMemoire(), journaux[-1],
                     dire=lambda *_: None)

    yield fabriquer
    for journal in journaux:
        journal.fermer()


def actions(cycle):
    """{fenêtre: [actions]} pour les fenêtres où il s'est passé quelque chose."""
    return {f["numero"]: [a["action"] for a in f["actions"]] for f in cycle.faites if f["actions"]}


def evenements(cycle):
    return [(e["type"], e["fenetre"]) for e in cycle.registre.evenements]


SCENARIO = [phase("nominal", 2), phase("derive", 4, "perturbations", perturbations=["eclairage"]),
            phase("retour_nominal", 3), phase("challenger_refuse", 1, challenger="moins_separee"),
            phase("version_forcee", 6, promotion_forcee="deregle")]


def test_le_plan_du_flux_est_fixe_par_la_graine():
    reglages = reglages_d_essai([phase("nominal", 2), phase("conditions", 1, "conditions"),
                                 phase("perturbations", 3, "perturbations", perturbations=["eclairage", "aveugle"]),
                                 phase("candidate", 2, challenger="egale", promotion_forcee="deregle")])
    nominaux, conditions = PASSAGES_CYCLE["nominal"], PASSAGES_CYCLE["conditions"]
    rodage, fenetres = planifier(reglages, nominaux, conditions)
    assert (rodage, fenetres) == planifier(reglages, nominaux, conditions)          # même graine, même flux
    assert len(rodage) == 2 * FENETRE and {v for v, _ in rodage} == {ORIGINE} and {c for _, c in rodage} <= set(nominaux)
    assert [f["numero"] for f in fenetres] == list(range(1, 9)) and all(len(f["pieces"]) == FENETRE for f in fenetres)
    assert {c for _, c in fenetres[2]["pieces"]} <= set(conditions)
    # une perturbation par fenêtre, dans l'ordre de la liste, sur des passages nominaux
    assert [f["variante"] for f in fenetres] == [ORIGINE] * 3 + ["eclairage", "aveugle", "eclairage"] + [ORIGINE] * 2
    assert {c for _, c in fenetres[4]["pieces"]} <= set(nominaux) and {v for v, _ in fenetres[4]["pieces"]} == {"aveugle"}
    # la version candidate n'est présentée qu'une fois, au début de sa phase
    assert [(f["challenger"], f["promotion_forcee"]) for f in fenetres[6:]] == [("egale", "deregle"), (None, None)]
    autre = copy.deepcopy(reglages)
    autre["scenario"]["graine"] = 1
    assert planifier(autre, nominaux, conditions)[0] != rodage
    assert versions_du_scenario(reglages) == ["bonne", "egale", "deregle"]
    with pytest.raises(ValueError):
        planifier(reglages, nominaux, [])                    # aucune condition non nominale enregistrée
    reglages["scenario"]["phases"][0]["source"] = "ailleurs"
    with pytest.raises(ValueError):
        planifier(reglages, nominaux, conditions)


def test_le_scenario_complet_derive_refus_promotion_forcee_puis_retour_arriere(cycle_d_essai):
    cycle = cycle_d_essai(SCENARIO)
    rapport = cycle.derouler()
    registre = cycle.registre

    # a) le champion travaille normalement : la version initiale a passé la porte, rien à signaler
    assert rapport["porte"][0]["suite"] == "promue" and rapport["porte"][0]["contre"] is None
    assert [f["constat"]["niveau"] for f in cycle.faites[:2]] == [NORMAL, NORMAL]
    assert cycle.faites[0]["verdicts"] == {OK: 4, NOK: 4, NON_CONCLUANT: 0}
    assert rapport["reference"]["pieces"] == 2 * FENETRE and rapport["reference"]["etiquettes"]["nok_acceptees"] == 0

    # b, c) l'éclairage change : avis, puis alerte à la 2e fenêtre, puis demande de réentraînement à la 3e.
    # Les verdicts restent justes : aucun retour arrière, revenir à une autre version ne changerait pas les images
    assert actions(cycle) == {3: ["avis"], 4: ["alerte"], 5: ["demande_reentrainement"], 8: ["retour_au_calme"],
                              11: ["avis"], 13: ["alerte", "retour_arriere"], 15: ["retour_au_calme"]}
    assert all(f["constat"]["en_alarme"] == ["luminosite"] and f["verite"]["nok_acceptees"] == 0 for f in cycle.faites[2:6])
    assert [f["etat"] for f in cycle.faites[2:9]] == [AVERTISSEMENT, ALARME, ALARME, ALARME, ALARME, NORMAL, NORMAL]

    # le challenger moins bien séparé est refusé par la porte, avec le motif; le champion ne bouge pas
    refus = rapport["porte"][1]
    assert (refus["nom"], refus["fenetre"], refus["accepte"], refus["suite"]) == ("moins_separee", 10, False, "refusée")
    assert refus["motifs"] == ["marge de séparation : 0,500, limite au moins 0,650 (celle du champion, moins la tolérance)"]
    assert cycle.faites[9]["version"] == 1 and cycle.faites[9]["alias"] == {CHAMPION: 1, CHALLENGER: None, PRECEDENT: None}

    # d) la version déréglée est refusée par la porte, promue de force quand même...
    forcee = rapport["porte"][2]
    assert forcee["suite"] == "refusée, puis promue de force" and not forcee["accepte"]
    assert forcee["motifs"] == ["pièces défectueuses acceptées : 2, limite au plus 0 (pas plus que le champion)"]
    assert [f["version"] for f in cycle.faites[10:]] == [3, 3, 3, 1, 1, 1]
    assert cycle.faites[10]["alias"] == {CHAMPION: 3, CHALLENGER: None, PRECEDENT: 1}
    # ... elle accepte toutes les pièces; sans étiquette, seule la part de NOK le montre
    assert all(f["verdicts"] == {OK: 8, NOK: 0, NON_CONCLUANT: 0} and f["verite"]["nok_acceptees"] == 4 for f in cycle.faites[10:13])
    assert cycle.faites[10]["constat"]["en_avertissement"] == ["part_nok"] and not cycle.faites[10]["constat"]["derive_forte"]
    # les étiquettes arrivent une fenêtre plus tard : inconnu, puis 4 sur 4, puis 8 sur 8 pièces défectueuses acceptées
    assert [f["etiquettes"]["nok_acceptees"]["niveau"] for f in cycle.faites[10:13]] == ["inconnu", ALARME, ALARME]
    assert [(f["etiquettes"]["nok_acceptees"]["cas"], f["etiquettes"]["nok_acceptees"]["total"]) for f in cycle.faites[10:13]] \
        == [(0, 0), (4, 4), (8, 8)]
    # ... et à la 2e fenêtre d'alarme de suite, le système revient seul à la version précédente
    retour = next(e for e in registre.evenements if e["type"] == "retour_arriere")
    assert (retour["de"], retour["vers"], retour["fenetre"]) == (3, 1, 13) and retour["date"]
    assert retour["motif"] == "dégradation mesurée avec étiquettes pendant 2 fenêtres de suite"
    assert retour["mesures"]["nok_acceptees"] == 8 and retour["mesures"]["nok_acceptees_sur"] == 8

    # e) les mesures se rétablissent : plus aucune pièce défectueuse acceptée, retour au calme, et rien d'autre
    assert all(f["verdicts"] == {OK: 4, NOK: 4, NON_CONCLUANT: 0} and f["verite"]["nok_acceptees"] == 0 for f in cycle.faites[13:])
    assert cycle.faites[-1]["etat"] == NORMAL and cycle.faites[-1]["alias"] == {CHAMPION: 1, CHALLENGER: None, PRECEDENT: None}
    assert (registre.etat(1), registre.etat(2), registre.etat(3)) == (EN_SERVICE, REFUSEE, ECARTEE)
    assert evenements(cycle) == [
        ("promotion", 0), ("reference", 0), ("avis", 3), ("alerte", 4), ("demande_reentrainement", 5),
        ("retour_au_calme", 8), ("refus", 10), ("refus", 11), ("promotion_forcee", 11), ("avis", 11), ("alerte", 13),
        ("retour_arriere", 13), ("retour_au_calme", 15)]
    assert rapport["alias"] == {CHAMPION: 1, CHALLENGER: None, PRECEDENT: None} and rapport["demandes"] == 1
    assert {v["nom"]: v["etat"] for v in rapport["versions"].values()} == {
        "bonne": EN_SERVICE, "moins_separee": REFUSEE, "deregle": ECARTEE}

    # les corrections de l'inspecteur sont gardées : les 12 pièces défectueuses que la version déréglée a acceptées
    assert rapport["etiquettes"] == {"corrections": 12, "en_attente": FENETRE, "etiquetees": 15 * FENETRE}
    corrections = cycle.journal.corrections()
    assert {(c["version"], c["verdict"], c["verdict_inspecteur"]) for c in corrections} == {(3, OK, NOK)}
    assert {c["fenetre"] for c in corrections} == {11, 12, 13}

    # les étapes du rapport : une par phase et par version en service
    etapes = [(e["phase"], e["version"], e["fenetres"], e["pieces"]) for e in rapport["etapes"]]
    assert etapes == [("nominal", 1, [1, 2], 16), ("derive", 1, [3, 6], 32), ("retour_nominal", 1, [7, 9], 24),
                      ("challenger_refuse", 1, [10, 10], 8), ("version_forcee", 3, [11, 13], 24),
                      ("version_forcee", 1, [14, 16], 24)]
    assert rapport["etapes"][4]["verite"]["nok_acceptees"] == 12 and rapport["etapes"][5]["verite"]["nok_acceptees"] == 0
    assert rapport["etapes"][1]["derive_forte"] == 4 and rapport["etapes"][1]["signaux_en_alarme"] == {"luminosite": 4}
    assert rapport["flux"] == {"pieces": 18 * FENETRE, "pieces_de_rodage": 2 * FENETRE, "fenetres": 16,
                               "taille_fenetre": FENETRE, "passages_distincts": 16, "images": 18 * FENETRE * 24}


def test_la_demande_de_reentrainement_dit_quoi_reentrainer_et_ne_lance_rien(cycle_d_essai):
    cycle = cycle_d_essai(SCENARIO)
    cycle.derouler()
    assert len(cycle.demandes) == 1
    demande = cycle.demandes[0]
    assert (demande["numero"], demande["fenetre"], demande["episode_depuis_la_fenetre"]) == (1, 5, 3)
    assert demande["version_en_service"] == {"numero": 1, "nom": "bonne"} and demande["date"]
    assert demande["motif"].startswith("dérive forte pendant 3 fenêtres de suite")
    assert demande["signaux_en_alarme"] == ["luminosite"]
    # les données nouvelles : les 24 pièces de l'épisode, toutes sous le nouvel éclairage
    assert demande["pieces_de_l_episode"] == 3 * FENETRE and demande["sources"] == {"eclairage": 3 * FENETRE}
    assert demande["corrections"] == [] and demande["etiquettes_en_attente"] == FENETRE
    assert "porte de qualité" in demande["suite"] and "aucun réentraînement n'est lancé" in demande["note"]
    evenement = next(e for e in cycle.registre.evenements if e["type"] == "demande_reentrainement")
    assert evenement["demande"] == 1 and evenement["mesures"]["psi_luminosite"] > 0.25


def test_un_challenger_egal_est_promu_puis_la_derive_persiste_malgre_le_retour_arriere(cycle_d_essai):
    """La porte laisse passer un challenger égal au champion; un second attend, à cause du gel. Puis deux caméras
    perdent la pièce : retour arrière, et comme la version précédente ne voit pas mieux, demande de réentraînement."""
    cycle = cycle_d_essai([phase("nominal", 1), phase("promotion", 1, challenger="egale"),
                           phase("gel", 3, challenger="egale_bis"),
                           phase("cameras_perdues", 5, "perturbations", perturbations=["aveugle"])])
    rapport = cycle.derouler()
    assert [(j["nom"], j["fenetre"], j["accepte"], j["suite"]) for j in rapport["porte"]] == [
        ("bonne", 0, True, "promue"), ("egale", 2, True, "promue"), ("egale_bis", 3, True, "en attente")]
    assert cycle.faites[1]["alias"] == {CHAMPION: 2, CHALLENGER: None, PRECEDENT: 1}
    assert [f["compteurs"]["gel"] for f in cycle.faites[:5]] == [0, 2, 1, 0, 0]     # trois fenêtres de gel après la promotion
    assert all(f["verdicts"][NON_CONCLUANT] == FENETRE for f in cycle.faites[5:])
    assert actions(cycle) == {6: ["avis"], 7: ["alerte", "retour_arriere"], 9: ["demande_reentrainement"]}
    retour = next(e for e in cycle.registre.evenements if e["type"] == "retour_arriere")
    assert (retour["de"], retour["vers"]) == (2, 1)
    assert retour["motif"] == "dérive forte et saut de « non concluant » pendant 2 fenêtres de suite"
    assert [f["version"] for f in cycle.faites] == [1, 2, 2, 2, 2, 2, 2, 1, 1, 1]
    assert "sans version précédente" in cycle.demandes[0]["motif"] and cycle.demandes[0]["fenetre"] == 9
    assert cycle.demandes[0]["episode_depuis_la_fenetre"] == 6 and cycle.demandes[0]["sources"] == {"aveugle": 4 * FENETRE}
    # un seul retour arrière, une seule demande : la version écartée ne revient pas, le challenger attend toujours
    assert [t for t, _ in evenements(cycle)].count("retour_arriere") == 1 and rapport["demandes"] == 1
    assert rapport["alias"] == {CHAMPION: 1, CHALLENGER: 3, PRECEDENT: None}
    assert (cycle.registre.etat(2), cycle.registre.etat(3)) == (ECARTEE, ENREGISTREE)
    assert ("attente", 3) in evenements(cycle)


def test_la_version_initiale_doit_passer_la_porte(cycle_d_essai):
    cycle = cycle_d_essai([phase("nominal", 1)])
    cycle.reglages["scenario"]["champion_initial"] = "deregle"
    with pytest.raises(RuntimeError, match="pièces défectueuses acceptées"):
        cycle.preparer()
    assert cycle.registre.version(CHAMPION) is None and cycle.registre.etat(1) == REFUSEE


def test_deux_executions_donnent_les_memes_mesures_et_les_memes_fichiers(cycle_d_essai, tmp_path):
    rapports, dossiers = [], []
    for rang in range(2):
        cycle = cycle_d_essai(SCENARIO)
        rapport = cycle.derouler()
        dossiers.append(tmp_path / f"sortie_{rang}")
        ecrits = ecrire(dossiers[-1], rapport, cycle, sensibilite(cycle.versions, cycle.reference, cycle.reglages, tirages=20))
        assert sorted(f.name for f in ecrits) == sorted(FICHIERS.values())
        rapports.append(rapport)
    for nom in ("fenetres", "pieces", "sensibilite"):           # au bit près, fichier compressé compris
        assert (dossiers[0] / FICHIERS[nom]).read_bytes() == (dossiers[1] / FICHIERS[nom]).read_bytes()
    sans_date = [json.loads(json.dumps(r, default=str)) for r in rapports]
    for r in sans_date:
        r["meta"].pop("date")
        for e in r["evenements"]:
            e.pop("date")
    assert sans_date[0] == sans_date[1]
    with gzip.open(dossiers[0] / FICHIERS["pieces"], "rt", encoding="utf-8") as f:
        pieces = json.load(f)["pieces"]
    assert len(pieces) == 18 * FENETRE and pieces[0]["phase"] == "rodage" and pieces[0]["inspecteur"] in (OK, NOK)
    assert [p["piece"] for p in pieces] == list(range(1, 18 * FENETRE + 1))
    assert sum(p["inspecteur"] is None for p in pieces) == FENETRE          # la dernière fenêtre attend ses étiquettes
    assert all(p["etiquetee_a"] - p["piece"] == FENETRE for p in pieces[2 * FENETRE:-FENETRE])
    demandes = json.loads((dossiers[0] / FICHIERS["demandes"]).read_text())
    assert len(demandes) == 1 and demandes[0]["fenetre"] == 5


def test_la_sensibilite_dit_ce_que_la_vigilance_voit_et_ce_qu_elle_ne_peut_pas_voir(cycle_d_essai):
    cycle = cycle_d_essai(SCENARIO)
    cycle.derouler()
    s = sensibilite(cycle.versions, cycle.reference, cycle.reglages, tirages=50)
    assert s["version"] == "bonne" and set(s["conditions"]) == {"nominal", "closed_shutter"}
    assert not s["conditions"]["nominal"]["derive_forte"] and s["conditions"]["closed_shutter"]["derive_forte"]
    assert s["perturbations"]["eclairage"]["signaux"]["luminosite"]["niveau"] == ALARME
    assert s["perturbations"]["eclairage"]["verite"]["nok_acceptees"] == 0         # dérive visible, verdicts intacts
    assert s["perturbations"]["aveugle"]["saut_non_concluant"] and s["perturbations"]["aveugle"]["verite"]["nok_non_concluantes"] == 4
    fausses = s["fausses_alertes"]
    assert fausses["fenetres_nominales_tirees"] == 50 and 0 <= fausses["derive_forte"] <= fausses["au_moins_un_avertissement"] <= 50
    assert set(fausses["par_signal"]["luminosite"]) == {AVERTISSEMENT, ALARME}
    assert s["versions"]["deregle"]["test"]["nok_acceptees"] == 6 and s["versions"]["bonne"]["test"]["nok_acceptees"] == 0
    assert s["versions"]["deregle"]["validation"]["nok_acceptees"] == 2
    # la plus petite dégradation visible avec 16 pièces étiquetées, dont 8 défectueuses : il faut 5 pièces
    # défectueuses acceptées sur 8 pour un avertissement et 6 pour une alarme, quand le rodage n'en a laissé passer
    # aucune sur 8. En dessous, les étiquettes ne peuvent rien montrer : c'est la limite d'un petit échantillon
    petite = s["plus_petite_degradation"]
    assert petite == plus_petite_degradation(cycle.reference.etiquettes, cycle.niveaux, 2 * FENETRE)
    assert petite["nok_acceptees"] == {"reference": [0, 8], "pieces": 8, AVERTISSEMENT: 5, ALARME: 6}
    assert petite["ok_rejetees"]["reference"] == [0, 8]


def test_les_versions_se_chargent_depuis_les_detections_enregistrees(tmp_path):
    reglages = reglages_d_essai([phase("nominal", 1), phase("version_forcee", 1, promotion_forcee="deregle")])
    brut = tmp_path / "imitation" / DOSSIER_CYCLE / "brut"
    brut.mkdir(parents=True)
    for lot, contenu in (("val", validation_de_cycle()), ("flux", flux_de_cycle())):
        with gzip.open(brut / f"bonne_{lot}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(contenu, f)
    versions = charger_versions(reglages, "imitation", tmp_path)
    assert list(versions) == ["bonne", "deregle"]                # « deregle » rejoue les détections de « bonne »
    assert abs(versions["bonne"].seuil - 0.45) < 1e-9 and versions["deregle"].seuil == 0.95
    nok = PASSAGES_CYCLE["nominal"][0]
    assert versions["bonne"].piece(ORIGINE, nok)["verdict"] == NOK and versions["deregle"].piece(ORIGINE, nok)["verdict"] == OK
    assert versions["bonne"].verite(ORIGINE, nok) == NOK and versions["bonne"].condition(ORIGINE, nok) == "nominal"
    assert versions["bonne"].passages(nominal=True) == sorted(PASSAGES_CYCLE["nominal"])
    assert versions["bonne"].passages(nominal=False) == sorted(PASSAGES_CYCLE["conditions"])
    assert versions["bonne"].passages("aveugle") == sorted(PASSAGES_CYCLE["nominal"])
    with pytest.raises(KeyError, match="inferer_derive"):
        versions["bonne"].piece("eclairage", PASSAGES_CYCLE["conditions"][0])    # jamais inférée sous cette variante
    # la fiche d'une version : ce que le registre garde. Un entraînement sans commit noté le dit, sans l'inventer
    (tmp_path / "imitation" / "entrainement_etape1.json").write_text(json.dumps(
        {"epoques_demandees": 30, "epoques_faites": 30, "validation": {"map50": 0.99}, "test": {"map50": 0.98},
         "empreinte_donnees": "a" * 64}))
    (tmp_path / "imitation" / "entrainement_etape2.json").write_text(json.dumps(
        {"epoques_faites": 80, "code": {"commit": "b" * 40}}))
    fiche = fiche_version("deregle", reglages, versions["deregle"], "imitation", tmp_path)
    assert fiche["poids"] == {"etape1": "etape1.pt", "etape2": "etape2.pt"} and fiche["seuil"] == 0.95
    assert fiche["empreinte_donnees"] is None and fiche["validation"]["seuil_impose"] is True
    assert fiche["entrainements"]["etape1"]["commit"].startswith("non noté") and fiche["entrainements"]["etape1"]["validation_map50"] == 0.99
    assert fiche["entrainements"]["etape2"]["commit"] == "b" * 40
    # comparaison avec une évaluation publiée : mêmes verdicts, même seuil
    assert comparer_a_l_evaluation(versions["bonne"], "imitation", tmp_path) is None
    (tmp_path / "imitation" / "evaluation.json").write_text(json.dumps({
        "seuil": {"seuil": 0.45}, "passages_test": [{"cle": c, "verdict": NOK if "/NOK/" in c else OK}
                                                     for c in PASSAGES_CYCLE["nominal"]]}))
    assert comparer_a_l_evaluation(versions["bonne"], "imitation", tmp_path) == {
        "passages": 8, "seuil_publie": 0.45, "seuil_rejoue": 0.45, "verdicts_identiques": 8}
    assert comparer_a_l_evaluation(versions["deregle"], "imitation", tmp_path)["verdicts_identiques"] == 4


def test_le_cycle_ecrit_dans_mlflow_ce_qu_il_tient_en_memoire(cycle_d_essai, tmp_path, monkeypatch):
    """Le même scénario avec le registre MLflow : mêmes fenêtres, et le registre relu dit la même chose."""
    monkeypatch.chdir(tmp_path)
    en_memoire = cycle_d_essai(SCENARIO)
    en_memoire.derouler()
    cycle = cycle_d_essai(SCENARIO, Registre(tmp_path / "registre", "chaine-d-essai"))
    cycle.derouler()
    assert cycle.faites == en_memoire.faites
    relu = Registre(tmp_path / "registre", "chaine-d-essai")
    assert relu.alias() == {CHAMPION: 1, CHALLENGER: None, PRECEDENT: None}
    assert [(relu.nom(v), relu.etat(v)) for v in (1, 2, 3)] == [("bonne", EN_SERVICE), ("moins_separee", REFUSEE), ("deregle", ECARTEE)]
    notes = relu.client.search_runs([relu.client.get_experiment_by_name("cycle").experiment_id], max_results=100)
    assert sorted(n.info.run_name for n in notes) == sorted(t for t, _ in evenements(en_memoire))
    version = relu.client.get_run(relu.client.get_model_version("chaine-d-essai", "3").run_id)
    assert version.data.params["nom"] == "deregle" and version.data.params["seuil"] == "0.95"
    assert version.data.metrics["validation_nok_acceptees"] == 2.0 and version.data.metrics["validation_marge"] == 0.7


def test_le_flux_prefect_enchaine_les_memes_etapes_que_la_boucle(cycle_d_essai, tmp_path, monkeypatch):
    """Prefect en local, sans compte : un serveur temporaire sur 127.0.0.1, dont l'état reste dans un dossier d'essai."""
    monkeypatch.setenv("PREFECT_HOME", str(tmp_path / "orchestration"))        # avant d'importer Prefect
    monkeypatch.setenv("PREFECT_LOGGING_LEVEL", "ERROR")
    pytest.importorskip("prefect")
    from scripts.cycle_mlops import derouler_avec_prefect
    boucle = cycle_d_essai(SCENARIO)
    boucle.derouler()
    flux = cycle_d_essai(SCENARIO)
    rapport = derouler_avec_prefect(flux)
    assert flux.faites == boucle.faites and evenements(flux) == evenements(boucle)
    assert rapport["alias"] == {CHAMPION: 1, CHALLENGER: None, PRECEDENT: None} and rapport["flux"]["fenetres"] == 16


def test_le_scenario_versionne_se_rejoue_a_l_identique():
    """Les mesures publiées du cycle (resultats/supervised_all/cycle/) sortent bien du code et des réglages actuels :
    le scénario est rejoué à partir des détections versionnées, sans GPU ni jeu de données, et comparé au fichier."""
    dossier = RACINE / "resultats" / "supervised_all" / DOSSIER_CYCLE
    if not (dossier / FICHIERS["fenetres"]).exists() or not (dossier / "brut" / "publiee_flux.json.gz").exists():
        pytest.skip("mesures du cycle absentes de cette copie")
    reglages = charger_reglages()
    versions = charger_versions(reglages, "supervised_all", RACINE / "resultats")
    journal = JournalCycle(":memory:")
    cycle = Cycle(reglages, versions, RegistreMemoire(), journal, dire=lambda *_: None)
    rapport = json.loads(json.dumps(cycle.derouler()))
    assert json.loads(json.dumps(cycle.faites)) == json.loads((dossier / FICHIERS["fenetres"]).read_text())
    publie = json.loads((dossier / FICHIERS["scenario"]).read_text())
    assert publie["reglages"] == json.loads(json.dumps(reglages))          # les réglages du fichier sont ceux du dépôt
    for cle in ("porte", "reference", "flux", "etapes", "demandes", "alias", "etiquettes"):
        assert rapport[cle] == publie[cle], cle
    sans_date = lambda evenements: [{c: v for c, v in e.items() if c != "date"} for e in evenements]  # noqa: E731
    assert sans_date(rapport["evenements"]) == sans_date(publie["evenements"])
    with gzip.open(dossier / FICHIERS["pieces"], "rt", encoding="utf-8") as f:
        assert json.load(f)["pieces"] == json.loads(json.dumps(cycle.pieces))
    # le champion rejoué est bien la chaîne publiée : mêmes verdicts que l'évaluation, passage par passage
    accord = comparer_a_l_evaluation(versions[reglages["scenario"]["champion_initial"]], "supervised_all", RACINE / "resultats")
    assert accord["verdicts_identiques"] == accord["passages"] == 25 and accord["seuil_publie"] == accord["seuil_rejoue"]
    assert publie["meta"]["verdicts_rejoues"] == accord
    journal.fermer()
