"""Registre de modèles : alias champion / challenger / precedent, promotion, refus, retour arrière; en mémoire,
puis dans MLflow (base SQLite locale, sans serveur)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.registre import (CHALLENGER, CHAMPION, ECARTEE, EN_SERVICE, ENREGISTREE, GARDEE, PRECEDENT, REFUSEE,
                                 Registre, RegistreMemoire, commit_actuel, empreinte_donnees)

FICHE = {"description": "version d'essai", "empreinte_donnees": "a" * 64, "code": {"commit": "b" * 40},
         "decoupage": "supervised_all"}


def test_une_version_enregistree_devient_le_challenger_puis_le_champion():
    r = RegistreMemoire()
    assert r.alias() == {CHAMPION: None, CHALLENGER: None, PRECEDENT: None}
    v1 = r.enregistrer("premiere", FICHE)
    assert v1 == 1 and r.alias() == {CHAMPION: None, CHALLENGER: 1, PRECEDENT: None} and r.etat(1) == ENREGISTREE
    r.promouvoir(v1, "minimums respectés", fenetre=0, mesures={"marge": 0.7})
    assert r.alias() == {CHAMPION: 1, CHALLENGER: None, PRECEDENT: None} and r.etat(1) == EN_SERVICE
    v2 = r.enregistrer("seconde", FICHE)
    assert r.alias() == {CHAMPION: 1, CHALLENGER: 2, PRECEDENT: None} and r.nom(2) == "seconde"
    r.promouvoir(v2, "porte de qualité passée", fenetre=4)
    # l'ancien champion est gardé : c'est vers lui qu'on pourra revenir
    assert r.alias() == {CHAMPION: 2, CHALLENGER: None, PRECEDENT: 1}
    assert r.etat(1) == GARDEE and r.etat(2) == EN_SERVICE
    promotion = r.evenements[-1]
    assert promotion["type"] == "promotion" and (promotion["de"], promotion["vers"]) == (1, 2)
    assert promotion["fenetre"] == 4 and promotion["motif"] == "porte de qualité passée" and promotion["date"]
    assert r.evenements[0]["mesures"] == {"marge": 0.7}
    with pytest.raises(ValueError):
        r.promouvoir(v2, "déjà en service")


def test_un_challenger_refuse_reste_dans_le_registre_avec_le_motif():
    r = RegistreMemoire()
    r.promouvoir(r.enregistrer("premiere", FICHE), "minimums respectés")
    v2 = r.enregistrer("moins_bonne", FICHE)
    r.refuser(v2, "marge de séparation : 0,500, limite au moins 0,650", fenetre=3, mesures={"marge": 0.5})
    assert r.alias() == {CHAMPION: 1, CHALLENGER: None, PRECEDENT: None}       # le champion n'a pas bougé
    assert r.etat(v2) == REFUSEE and v2 in r.versions
    refus = r.evenements[-1]
    assert refus["type"] == "refus" and refus["version"] == v2 and "marge de séparation" in refus["motif"]
    # une promotion forcée reste possible, et l'évènement dit qu'elle est forcée
    r.promouvoir(v2, "promotion forcée pour la démonstration", forcee=True)
    assert r.evenements[-1]["type"] == "promotion_forcee" and r.alias()[PRECEDENT] == 1


def test_le_retour_arriere_remet_le_champion_precedent_et_ecarte_la_version_quittee():
    r = RegistreMemoire()
    r.promouvoir(r.enregistrer("premiere", FICHE), "minimums respectés")
    r.promouvoir(r.enregistrer("seconde", FICHE), "porte de qualité passée")
    retour = r.revenir("dégradation mesurée avec étiquettes pendant 2 fenêtres de suite", fenetre=9,
                       mesures={"nok_acceptees": 8, "nok_acceptees_sur": 8})
    assert r.alias() == {CHAMPION: 1, CHALLENGER: None, PRECEDENT: None}
    assert r.etat(1) == EN_SERVICE and r.etat(2) == ECARTEE
    assert retour["type"] == "retour_arriere" and (retour["de"], retour["vers"]) == (2, 1)
    assert retour["date"] and retour["fenetre"] == 9 and retour["mesures"]["nok_acceptees"] == 8
    assert "2 fenêtres de suite" in retour["motif"]
    # il n'y a plus de version précédente : pas d'aller-retour possible entre les deux versions
    with pytest.raises(ValueError):
        r.revenir("encore")
    assert r.alias()[CHAMPION] == 1 and len([e for e in r.evenements if e["type"] == "retour_arriere"]) == 1


def test_on_ne_revient_pas_en_arriere_sans_version_precedente():
    r = RegistreMemoire()
    r.promouvoir(r.enregistrer("premiere", FICHE), "minimums respectés")
    with pytest.raises(ValueError):
        r.revenir("rien vers quoi revenir")
    assert r.alias()[CHAMPION] == 1 and r.etat(1) == EN_SERVICE


def test_le_registre_mlflow_garde_les_versions_les_alias_et_les_evenements(tmp_path, monkeypatch):
    """Le même enchaînement, écrit dans MLflow (SQLite local), puis relu par un registre neuf."""
    monkeypatch.chdir(tmp_path)                             # rien ne doit s'écrire ailleurs que dans le dossier donné
    r = Registre(tmp_path / "registre", "chaine-d-essai")
    assert r.adresse.startswith("sqlite:///") and r.versions == {}
    v1 = r.enregistrer("premiere", FICHE, {"seuil": 0.45, "poids_etape1": "etape1.pt"}, {"validation_marge": 0.7})
    r.promouvoir(v1, "minimums respectés", fenetre=0)
    v2 = r.enregistrer("seconde", FICHE, {"seuil": 0.95}, {"validation_marge": 0.7})
    r.refuser(v2, "pièces défectueuses acceptées : 2, limite au plus 0", fenetre=5)
    r.promouvoir(v2, "promotion forcée pour la démonstration", forcee=True, fenetre=5)
    r.revenir("dégradation mesurée avec étiquettes pendant 2 fenêtres de suite", fenetre=7, mesures={"nok_acceptees": 8})
    r.noter("demande_reentrainement", "dérive forte pendant 3 fenêtres de suite", 9, {"psi_luminosite": 1.2}, demande=1)
    assert (v1, v2) == (1, 2) and r.alias() == {CHAMPION: 1, CHALLENGER: None, PRECEDENT: None}

    relu = Registre(tmp_path / "registre", "chaine-d-essai")
    assert relu.alias() == r.alias() and relu.etat(1) == EN_SERVICE and relu.etat(2) == ECARTEE
    assert relu.nom(1) == "premiere" and relu.nom(2) == "seconde"
    modele = relu.client.get_registered_model("chaine-d-essai")
    assert {a: int(v) for a, v in modele.aliases.items()} == {CHAMPION: 1}     # MLflow lui-même dit qui est en service
    seconde = relu.client.get_model_version("chaine-d-essai", "2")
    assert seconde.tags["etat"] == ECARTEE and "2 fenêtres de suite" in seconde.tags["motif"]
    # chaque version est un « run » avec ses paramètres, ses mesures, l'empreinte des données et le commit
    run = relu.client.get_run(relu.client.get_model_version("chaine-d-essai", "1").run_id)
    assert run.data.params == {"seuil": "0.45", "poids_etape1": "etape1.pt"} and run.data.metrics == {"validation_marge": 0.7}
    assert run.data.tags["empreinte_donnees"] == "a" * 64 and run.data.tags["commit"] == "b" * 40
    assert "modele/fiche.json" in [a.path for a in relu.client.list_artifacts(run.info.run_id, "modele")]
    # chaque évènement est un « run » daté, avec son motif et ses mesures
    evenements = relu.client.search_runs([relu.client.get_experiment_by_name("cycle").experiment_id],
                                         order_by=["attributes.start_time ASC"])
    assert sorted(e.info.run_name for e in evenements) == sorted(
        ["promotion", "refus", "promotion_forcee", "retour_arriere", "demande_reentrainement"])
    retour = next(e for e in evenements if e.info.run_name == "retour_arriere")
    assert (retour.data.tags["de"], retour.data.tags["vers"], retour.data.tags["fenetre"]) == ("2", "1", "7")
    assert retour.data.tags["date"] and "2 fenêtres de suite" in retour.data.tags["motif"]
    assert retour.data.metrics == {"nok_acceptees": 8.0}
    # tout est dans le dossier donné : une base SQLite et des artefacts, aucun serveur, rien dans le dossier courant
    assert (tmp_path / "registre" / "mlflow.db").is_file() and (tmp_path / "registre" / "artefacts").is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["registre"]


def test_un_entrainement_est_note_avec_ses_parametres_ses_mesures_l_empreinte_des_donnees_et_le_commit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = Registre(tmp_path / "registre")
    resume = {"jeu": "etape2_type", "suffixe": "_ecourte", "decoupage": "supervised_all", "modele_de_depart": "yolo26n.pt",
              "taille": 640, "epoques_demandees": 2, "epoques_faites": 2, "patience": 25, "lot": 16, "graine": 0,
              "appareil": "imitation", "duree_min": 1.5, "parametres": 2500000, "versions": {"torch": "2.15.0"},
              "validation": {"map50": 0.61, "map50_95": 0.33, "par_classe": {}}, "test": {"map50": 0.55},
              "empreinte_donnees": empreinte_donnees("supervised_all"), "code": {"commit": "c" * 40, "modifie": False},
              "date": "2000-01-01 00:00"}
    run = r.client.get_run(r.noter_entrainement(resume))
    assert run.info.run_name == "etape2_type_ecourte" and run.info.status == "FINISHED"
    assert run.data.params["epoques_faites"] == "2" and run.data.params["graine"] == "0"
    assert run.data.metrics["validation_map50"] == 0.61 and run.data.metrics["test_map50"] == 0.55
    assert run.data.tags["empreinte_donnees"] == resume["empreinte_donnees"] and run.data.tags["commit"] == "c" * 40
    assert len(run.data.tags["empreinte_donnees"]) == 64 and run.data.tags["version_torch"] == "2.15.0"
    assert r.client.get_experiment(run.info.experiment_id).name == "entrainements"


def test_l_empreinte_des_donnees_et_le_commit():
    empreinte = empreinte_donnees("supervised_all")
    assert len(empreinte) == 64 and empreinte == empreinte_donnees("supervised_all")
    assert empreinte != empreinte_donnees("supervised_all_fold0")      # un autre découpage : d'autres données
    code = commit_actuel()
    assert set(code) == {"commit", "modifie"} and (code["commit"] is None or len(code["commit"]) == 40)
    assert commit_actuel(Path("/"))["commit"] is None       # hors d'un dépôt git : pas d'identifiant inventé
