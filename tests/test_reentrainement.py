"""Le second scénario du cycle MLOps sur des détections d'imitation : un défaut que le modèle de départ ne voit pas
arrive, les étiquettes tardives le montrent, la demande déclenche un réentraînement, et la version produite passe
la porte de qualité. Le protocole et le découpage sont ceux du dépôt; seuls les modèles sont imités."""
import copy
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.arrivee import passages_arrives, passages_du_reservoir
from inspection.chemins import DECOUPAGES, DECOUPAGES_ETAPES
from inspection.conveyorad import groupe_physique
from inspection.cycle import (REENTRAINEMENT, SCENARIOS, SOURCE_RESERVOIRS, Cycle, VersionRejouee, bilan_du_test,
                              charger_reglages, dossier_du_scenario, planifier_par_reservoirs)
from inspection.decision import ALERTE, DEMANDE_REENTRAINEMENT, RETOUR_ARRIERE, RETOUR_AU_CALME
from inspection.derive import ALARME, INCONNU, NORMAL
from inspection.journal import JournalCycle
from inspection.passage import NOK, NON_CONCLUANT, OK
from inspection.perturbations import ORIGINE
from inspection.registre import EN_SERVICE, GARDEE, PRECEDENT, REFUSEE, RegistreMemoire, empreinte_donnees
from inspection.vigilance import RODAGE
from scripts import cycle_mlops
from tests.imitation import lot_de_cycle

VIS_MANQUANTE = {"1", "2", "5"}             # les pièces physiques dont le défaut est une vis manquante


def depart():
    return json.loads((DECOUPAGES_ETAPES / "etapes_depart.json").read_text())


def officiel():
    return json.loads((DECOUPAGES / "supervised_all.json").read_text())


def lot(cles, voit_la_vis, nok=0.8):
    """Détections d'imitation : la version note haut les défauts qu'elle connaît; sans « voit_la_vis », une pièce à
    vis manquante reçoit la note d'une bonne pièce."""
    connus = [c for c in cles if voit_la_vis or "/OK/" in c or groupe_physique(c) not in VIS_MANQUANTE]
    contenu = lot_de_cycle(connus, nok=nok)
    contenu["vues"] += lot_de_cycle([c for c in cles if c not in connus], nok=0.1)["vues"]
    return contenu


def version_de_depart(voit_la_vis=False):
    d = depart()
    return VersionRejouee("depart", lot(d["splits"]["val"], voit_la_vis),
                          lot(d["splits"]["test"] + passages_arrives(d), voit_la_vis))


def fiche_imitee(version, decoupage):
    """Ce que les pages lisent d'une fiche de version (scripts/cycle_mlops.py l'écrit avec fiche_version)."""
    return {"nom": version.nom, "description": "imitation", "decoupage": decoupage, "seuil": version.validation["seuil"],
            "validation": version.validation, "entrainements": {}}


class Reentraineur:
    """Imite l'entraînement : rend une version qui voit la vis manquante (ou non), et note ce qu'on lui a confié."""

    def __init__(self, voit_la_vis=True, nok=0.8):
        self.voit_la_vis, self.nok, self.jeux = voit_la_vis, nok, []

    def __call__(self, jeu, champion):
        self.jeux.append((jeu, champion))
        version = VersionRejouee("reentrainee", lot(jeu["splits"]["val"], self.voit_la_vis, self.nok),
                                 lot(jeu["splits"]["test"], self.voit_la_vis, self.nok))
        etapes = {etape: {"jeu": jeu_, "epoques_demandees": 3, "epoques_faites": 3, "duree_min": 1.5,
                          "appareil": "imitation", "date": "2000-01-01 00:00", "commit": None}
                  for etape, jeu_ in (("etape1", "etape1"), ("etape2", "etape2_type"))}
        return {"version": version, "fiche": fiche_imitee(version, jeu["name"]),
                "revalidation": lot(jeu["splits"]["val"], False),
                "entrainement": {"mode": "imitation", "duree_totale_min": None, "etapes": etapes}}


@pytest.fixture
def cycle_reel(tmp_path):
    journaux = []

    def fabriquer(reentraineur=None, reglages=None, voit_la_vis=False):
        journaux.append(JournalCycle(tmp_path / f"journal_{len(journaux)}.sqlite"))
        version = version_de_depart(voit_la_vis)
        return Cycle(reglages or charger_reglages(SCENARIOS[REENTRAINEMENT]), {"depart": version}, RegistreMemoire(),
                     journaux[-1], {"depart": fiche_imitee(version, "etapes_depart")}, dire=lambda *_: None,
                     decoupage=depart(), reentraineur=reentraineur)

    yield fabriquer
    for journal in journaux:
        journal.fermer()


def actions(cycle):
    return {f["numero"]: [a["action"] for a in f["actions"]] for f in cycle.faites if f["actions"]}


def test_le_second_scenario_emprunte_ses_seuils_sans_les_reecrire(tmp_path):
    premier, second = charger_reglages(), charger_reglages(SCENARIOS[REENTRAINEMENT])
    for section in ("registre", "porte", "vigilance", "decision"):
        assert second[section] == premier[section]
    assert second["perturbations"] == {} and dossier_du_scenario(second) == "cycle_reentrainement"
    assert dossier_du_scenario(premier) == "cycle"
    (tmp_path / "seuils.toml").write_text((SCENARIOS["mlops"]).read_text())
    (tmp_path / "triche.toml").write_text('[scenario]\nseuils = "seuils.toml"\n[porte]\ntolerance_marge = 0.5\n')
    with pytest.raises(ValueError, match="ne peut pas réécrire : porte"):
        charger_reglages(tmp_path / "triche.toml")


def test_le_flux_par_reservoirs_fait_passer_chaque_passage_arrive():
    reglages, d = charger_reglages(SCENARIOS[REENTRAINEMENT]), depart()
    rodage, fenetres = planifier_par_reservoirs(reglages, d)
    assert (rodage, fenetres) == planifier_par_reservoirs(reglages, d)              # même graine, même flux
    assert len(rodage) == 60 and [f["numero"] for f in fenetres] == list(range(1, 19))
    assert all(len(f["pieces"]) == 15 and f["source"] == SOURCE_RESERVOIRS and f["variante"] == ORIGINE for f in fenetres)
    reservoirs = {nom: set(passages_du_reservoir(r, d)) for nom, r in reglages["reservoirs"].items()}
    avant = reservoirs["conformes"] | reservoirs["defaut_connu"]
    assert {c for _, c in rodage} == avant                                           # la ligne d'avant l'arrivée
    assert {c for f in fenetres[:4] for _, c in f["pieces"]} == avant
    arrivee = {c for f in fenetres[4:6] for _, c in f["pieces"]}
    assert arrivee == avant | reservoirs["defaut_nouveau"] | reservoirs["arrivee"]   # tout passe au moins une fois
    apres = {c for f in fenetres[6:] for _, c in f["pieces"]}
    assert apres == avant | reservoirs["defaut_nouveau"] and not apres & set(passages_arrives(d))
    # permutations : dans une phase, aucun passage ne revient avant que tous soient passés
    premiers = [c for f in fenetres[4:6] for _, c in f["pieces"]][:17]
    assert len(set(premiers)) == 17
    autre = copy.deepcopy(reglages)
    autre["scenario"]["tirage"] = "avec_remise"
    with pytest.raises(ValueError, match="tirage inconnu"):
        planifier_par_reservoirs(autre, d)


def test_un_defaut_arrive_le_cycle_reentraine_et_la_version_passe_la_porte(cycle_reel):
    reentraineur = Reentraineur()
    cycle = cycle_reel(reentraineur)
    rapport = cycle.derouler()
    registre = cycle.registre

    # avant l'arrivée : rien à signaler, le modèle de départ juge bien ce qu'il connaît
    assert rapport["porte"][0]["suite"] == "promue" and rapport["porte"][0]["contre"] is None
    assert all(f["verite"]["nok_acceptees"] == 0 and not f["actions"] for f in cycle.faites[:4])
    # le défaut arrive (fenêtres 5 et 6) : le modèle de départ accepte toutes les pièces à vis manquante
    assert all(f["verite"]["nok_acceptees"] > 0 for f in cycle.faites[4:6])
    # ce sont les étiquettes tardives qui le montrent, puis la demande s'ouvre : pas de version précédente
    demande = cycle.demandes[0]
    ouverte = demande["fenetre"]
    assert DEMANDE_REENTRAINEMENT in actions(cycle)[ouverte] and len(cycle.demandes) == 1
    assert "dégradation mesurée avec étiquettes" in demande["motif"] and ouverte in (6, 7)
    assert "nok_acceptees" in demande["signaux_en_alarme"]
    assert "passages de TEST" not in demande["note"] and "seuls les passages retenus" in demande["note"]

    # le réentraînement : une fenêtre d'attente, puis le jeu assemblé par le cycle
    bilan = rapport["reentrainements"][0]
    assert bilan["fenetre"] == ouverte + 2 and bilan["demande"] == 1 and rapport["reentrainement_en_attente"] is None
    (jeu, champion), = reentraineur.jeux
    assert champion == "depart" and jeu["name"] == "etapes_reentrainement"
    assert jeu["splits"] == officiel()["splits"]                # toutes les pièces arrivées sont étiquetées
    assert bilan["passages"] == {"train": 17, "val": 4, "test": 25}
    assert sum(len(v) for v in bilan["passages_ajoutes"].values()) == 6
    assert bilan["passages_arrives_sans_etiquette"] == [] and bilan["passages_pas_encore_arrives"] == []
    assert bilan["empreinte_donnees"] == empreinte_donnees(jeu)
    assert not set(jeu["splits"]["train"] + jeu["splits"]["val"]) & set(jeu["splits"]["test"])

    # la porte compare les deux versions sur la validation de la nouvelle : le champion y est remesuré
    jugement = rapport["porte"][1]
    assert jugement["champion_remesure"] and jugement["candidat"]["passages"] == jugement["champion"]["passages"]
    assert len(jugement["champion"]["passages"]) == 4 and jugement["champion"]["seuil_impose"]
    assert jugement["champion"]["nok_acceptees"] == 1 and jugement["candidat"]["nok_acceptees"] == 0
    assert jugement["accepte"] and jugement["suite"] == "promue" and bilan["suite"] == "promue"
    # promue pendant l'alarme, parce qu'elle répond à la demande ouverte
    assert cycle.faites[bilan["fenetre"] - 2]["etat"] == ALARME
    assert registre.etat(2) == EN_SERVICE and registre.etat(1) == GARDEE and registre.version(PRECEDENT) == 1
    types = [(e["type"], e["fenetre"]) for e in registre.evenements]
    assert (REENTRAINEMENT, bilan["fenetre"]) in types and ("promotion", bilan["fenetre"]) in types
    assert types.index((REENTRAINEMENT, bilan["fenetre"])) < types.index(("promotion", bilan["fenetre"]))

    # nouveau rodage : 4 fenêtres où les signaux sans étiquette ne sont comparés à rien
    rodage = [f["numero"] for f in cycle.faites if f.get("rodage")]
    assert rodage == list(range(bilan["fenetre"], bilan["fenetre"] + 4))
    en_rodage = cycle.faites[rodage[0] - 1]
    assert {m["methode"] for m in en_rodage["signaux"].values()} == {RODAGE}
    assert {m["niveau"] for m in en_rodage["signaux"].values()} == {INCONNU} and en_rodage["constat"]["rodage"]
    assert all(f["version"] == 2 for f in cycle.faites[rodage[0] - 1:])
    assert [r["version"] for r in rapport["references"]] == [1, 2]
    nouvelle = rapport["references"][1]
    assert nouvelle["derniere_piece"] - nouvelle["premiere_piece"] == 59 and nouvelle["pieces"] == 60
    assert nouvelle["premiere_piece"] == cycle.faites[rodage[0] - 1]["premiere_piece"]
    assert nouvelle["fenetre"] == rodage[-1] and rapport["reference"] == {
        c: v for c, v in rapport["references"][0].items() if c not in ("fenetre", "version", "premiere_piece", "derniere_piece")}
    # la nouvelle référence a ses propres comptes avec étiquettes dès que les étiquettes du rodage sont arrivées
    assert rapport["references"][1]["etiquettes"]["pieces"] == 60 and rapport["references"][1]["etiquettes"]["nok_acceptees"] == 0
    assert [e["fenetre"] for e in registre.evenements if e["type"] == "reference"] == [0, rodage[-1], rodage[-1] + 1]

    # après le rodage : la version réentraînée intercepte la vis manquante, et la ligne revient au calme
    suite = cycle.faites[rodage[-1]:]
    assert suite and all(f["verite"]["nok_acceptees"] == 0 and f["constat"]["niveau"] == NORMAL for f in suite)
    assert RETOUR_AU_CALME in actions(cycle)[rodage[-1] + 2]                 # 2 fenêtres calmes, pas avant
    assert not any(RETOUR_ARRIERE in a for a in actions(cycle).values())
    assert rapport["alias"]["champion"] == 2 and cycle.gardien.etat == NORMAL
    # aucune pièce entraînable n'a été jugée par la version qui s'en est servie pour apprendre
    assert not any(p["entrainable"] and p["version"] == 2 for p in cycle.pieces)
    assert sum(p["entrainable"] for p in cycle.pieces) >= 6


def test_sans_reentraineur_la_demande_reste_une_demande(cycle_reel):
    cycle = cycle_reel(None)
    rapport = cycle.derouler()
    assert len(cycle.demandes) == 1 and rapport["reentrainements"] == [] and rapport["reentrainement_en_attente"] is None
    assert rapport["alias"]["champion"] == 1 and len(rapport["porte"]) == 1
    assert cycle.gardien.etat == ALARME and not any(f.get("rodage") for f in cycle.faites)
    assert "réentraînement au début" not in cycle.demandes[0]["suite"]


def test_si_le_modele_de_depart_voit_deja_le_defaut_rien_n_est_reentraine(cycle_reel):
    """Une des issues écrites dans le protocole : pas de dégradation, donc pas de demande, donc pas d'entraînement."""
    reentraineur = Reentraineur()
    cycle = cycle_reel(reentraineur, voit_la_vis=True)
    rapport = cycle.derouler()
    assert cycle.demandes == [] and reentraineur.jeux == [] and rapport["reentrainements"] == []
    assert rapport["alias"]["champion"] == 1 and len(rapport["porte"]) == 1 and len(rapport["references"]) == 1
    assert all(f["verite"]["nok_acceptees"] == 0 for f in cycle.faites)
    assert not any(DEMANDE_REENTRAINEMENT in a or ALERTE in a for a in actions(cycle).values())


def test_une_version_reentrainee_qui_ne_fait_pas_mieux_est_refusee(cycle_reel):
    cycle = cycle_reel(Reentraineur(voit_la_vis=False))             # entraînée, mais ne voit toujours pas la vis
    rapport = cycle.derouler()
    jugement = rapport["porte"][1]
    assert not jugement["accepte"] and jugement["suite"] == "refusée" and rapport["reentrainements"][0]["suite"] == "refusée"
    # son seuil, choisi pour n'accepter aucune pièce défectueuse de validation, lui fait rejeter les bonnes pièces
    assert jugement["candidat"]["nok_acceptees"] == 0 and jugement["candidat"]["ok_rejetees"] == 2
    assert any("bonnes pièces rejetées" in m for m in jugement["motifs"])
    assert cycle.registre.etat(2) == REFUSEE and rapport["alias"]["champion"] == 1
    assert not any(f.get("rodage") for f in cycle.faites) and cycle.gardien.etat == ALARME
    assert len(cycle.demandes) == 1                              # une seule demande par épisode


def test_sans_promotion_pendant_l_alarme_la_version_attend(cycle_reel):
    reglages = charger_reglages(SCENARIOS[REENTRAINEMENT])
    reglages[REENTRAINEMENT]["promotion_pendant_l_alarme"] = False
    cycle = cycle_reel(Reentraineur(), reglages)
    rapport = cycle.derouler()
    assert rapport["porte"][1]["accepte"] and rapport["porte"][1]["suite"] == "en attente"
    assert rapport["alias"]["champion"] == 1 and not any(f.get("rodage") for f in cycle.faites)


def test_un_modele_de_depart_refuse_par_la_porte_arrete_le_scenario_sans_erreur(tmp_path):
    """Point 7 du protocole : le modèle de départ ne passe pas la porte du premier champion, il n'entre pas en
    service, et le rapport le dit au lieu de manquer."""
    d = depart()
    lent = VersionRejouee("depart", lot_de_cycle(d["splits"]["val"], ms=500.0),
                          lot_de_cycle(d["splits"]["test"] + passages_arrives(d), ms=500.0))
    journal = JournalCycle(tmp_path / "journal.sqlite")
    cycle = Cycle(charger_reglages(SCENARIOS[REENTRAINEMENT]), {"depart": lent}, RegistreMemoire(), journal,
                  dire=lambda *_: None, decoupage=d, reentraineur=Reentraineur())
    rapport = cycle.derouler()
    journal.fermer()
    assert rapport["porte"][0]["suite"] == "refusée" and rapport["alias"]["champion"] is None
    assert "latence" in rapport["arret"]["motifs"][0] and "n'entre pas en service" in rapport["arret"]["raison"]
    assert rapport["flux"]["fenetres"] == rapport["flux"]["pieces"] == 0 and rapport["reference"] is None
    assert rapport["references"] == rapport["reentrainements"] == rapport["etapes"] == [] and cycle.faites == []
    assert [e["type"] for e in rapport["evenements"]] == ["refus"]
    json.dumps(rapport)                                                              # le rapport s'écrit tel quel


def test_le_premier_scenario_garde_son_erreur_si_sa_version_initiale_est_refusee(tmp_path):
    from tests.imitation import flux_de_cycle, validation_de_cycle
    lent = VersionRejouee("publiee", validation_de_cycle(ms=500.0), flux_de_cycle(ms=500.0))
    reglages = charger_reglages()
    reglages["versions"] = {"publiee": reglages["versions"]["publiee"]}
    journal = JournalCycle(tmp_path / "journal.sqlite")
    cycle = Cycle(reglages, {"publiee": lent}, RegistreMemoire(), journal, dire=lambda *_: None)
    with pytest.raises(RuntimeError, match="n'a pas passé la porte de qualité"):
        cycle.derouler()
    journal.fermer()


def mesures_du_scenario(dossier, cycle, rapport):
    """Écrit les mesures comme le fait scripts/cycle_mlops.py, et rend l'accès que les pages utilisent."""
    from inspection.cycle import ecrire
    from scripts.remplir_readme import Mesures
    rapport["meta"].update(decoupage="supervised_all", orchestrateur="aucun (boucle Python)", registre="mémoire")
    rapport["test"] = {nom: bilan_du_test(version, depart()["splits"]["test"]) for nom, version in cycle.versions.items()}
    ecrire(dossier / "resultats" / "supervised_all" / dossier_du_scenario(cycle.reglages), rapport, cycle)
    return Mesures("supervised_all", dossier / "resultats", dossier / "medias")


def test_les_pages_et_le_graphique_disent_ce_que_la_boucle_a_fait(cycle_reel, tmp_path):
    from scripts import tracer_cycle
    from scripts.remplir_readme import SECTIONS_REENTRAINEMENT, bloc_reentrainement
    cycle = cycle_reel(Reentraineur())
    rapport = json.loads(json.dumps(cycle.derouler()))
    m = mesures_du_scenario(tmp_path, cycle, rapport)
    textes = {section: bloc_reentrainement(m, section) for section in SECTIONS_REENTRAINEMENT}
    assert all("à mesurer" not in texte.lower() for nom, texte in textes.items() if nom not in ("figure", "test")), textes
    bref, promotion = textes["bref"], rapport["reentrainements"][0]["fenetre"]
    assert "Porte de qualité du premier champion : **promue**" in bref and "sans aucune pièce à vis manquante" in bref
    assert f"**Le réentraînement 1.** Lancé avant la fenêtre {promotion}" in bref and "Verdict : **promue**." in bref
    assert "17 passages d'entraînement et 4 de validation, dont 5 et 1 viennent des pièces arrivées" in bref
    assert "version en service à la fin : 2 « réentraînée »" in bref and "**normal**" in bref
    assert "parmi les pièces à vis manquante, 0 sur" in bref                        # la version réentraînée les intercepte
    ligne = textes["readme"]                                                        # la ligne du README : même issue
    assert ligne.startswith("- **Second scénario : un défaut jamais vu arrive (vis manquante).** Le modèle de départ accepte ")
    assert " pièces qui le portent; le cycle réentraîne, et la version promue en accepte 0 sur " in ligne
    assert ligne.endswith("([détail](docs/cycle_mlops.md#le-second-scenario-la-demande-suivie-deffet)).") and "\n" not in ligne
    assert f"**réentraînement lancé** (avant la fenêtre {promotion})" in textes["scenario"]
    assert "nouvelle référence fixée (fin de la fenêtre" in textes["scenario"]
    assert "Vis manquante : pièces 1 et 5, retenues puis arrivées" in textes["pieces"]
    assert "Vis manquante : pièce 2 (test)" in textes["pieces"] and "Fente de borne brisée : pièce 3 (test)" in textes["pieces"]
    assert "Le champion (version 1) est remesuré sur ces 4 passages" in textes["porte"]
    assert textes["jeu"].count("| entraînement |") == 5 and textes["jeu"].count("| validation |") == 1
    # la date de l'évènement est celle du retour de la version entraînée : la page ne la donne pas pour un lancement
    assert f"**Réentraînement 1**, lancé avant la fenêtre {promotion}, en réponse à la demande 1" in textes["jeu"]
    assert "lancé le" not in textes["jeu"] and "| Terminé le |" in textes["jeu"]
    assert "La date notée pour un réentraînement est celle où le cycle a reçu la version entraînée" in textes["journal"]
    assert "| Pièce 2 | 0 sur 6 | 6 sur 6 | à mesurer |" in textes["test"]          # pas d'évaluation publiée ici
    assert "non comparés (nouveau rodage)" in textes["fenetres"] and f"avant la {promotion}" in textes["journal"]
    assert "à mesurer" in textes["figure"].lower()
    # le graphique : les évènements de la boucle y sont, et le nouveau rodage ne casse pas le tracé
    resume = tracer_cycle.resumer(rapport, json.loads(json.dumps(cycle.faites)))
    libelles = [libelle for _, libelle in tracer_cycle.marques(resume, len(cycle.faites))]
    assert libelles[:4] == ["alerte", "demande de réentraînement", "réentraînement, puis promotion", "nouvelle référence"]
    assert sum(f["rodage"] for f in resume["fenetres"]) == 4 and len(resume["references"]) == 2
    sortie = tmp_path / "medias" / dossier_du_scenario(cycle.reglages)
    sortie.mkdir(parents=True)
    for theme in tracer_cycle.THEMES:
        assert (sortie / tracer_cycle.graphique_scenario(resume, theme).enregistrer(sortie, "scenario", theme)).stat().st_size
    (sortie / "index.json").write_text(json.dumps({"scenario_du": rapport["meta"]["date"]}))
    assert "scenario_sombre.png" in bloc_reentrainement(m, "figure")


def test_le_jeu_de_reentrainement_se_compare_a_la_chaine_publiee(tmp_path):
    from scripts.remplir_readme import Mesures, _re_comme_la_chaine_publiee
    m = Mesures("supervised_all", tmp_path, tmp_path / "medias")
    r = {"decoupage": "jeu_inconnu",
         "entrainement": {"etapes": {"etape1": {"jeu": "etape1"}, "etape2": {"jeu": "etape2_type"}}}}
    assert _re_comme_la_chaine_publiee(m, r) == ""                                  # aucun fichier : aucune phrase
    mesures = {"validation": {"map50": 0.9}, "test": {"map50": 0.5}}
    for dossier in ("supervised_all", "jeu_inconnu"):
        (tmp_path / dossier).mkdir()
        for jeu in ("etape1", "etape2_type"):                                       # la durée diffère, pas les mesures
            (tmp_path / dossier / f"entrainement_{jeu}.json").write_text(json.dumps({**mesures, "duree_min": len(dossier)}))
    assert _re_comme_la_chaine_publiee(m, r) == ("Les mesures de validation et de test des deux entraînements sont, à "
                                                 "toutes les décimales notées, celles des entraînements de la chaîne publiée.")
    (tmp_path / "jeu_inconnu" / "entrainement_etape2_type.json").write_text(json.dumps({**mesures, "test": {"map50": 0.4}}))
    assert "ne sont pas toutes celles des entraînements de la chaîne publiée" in _re_comme_la_chaine_publiee(m, r)
    # les listes de passages : le découpage publié lui-même, puis un découpage du dépôt qui n'a pas les mêmes
    phrase = _re_comme_la_chaine_publiee(m, {**r, "decoupage": "supervised_all"})
    assert "sont celles du découpage `supervised_all` de la chaîne publiée, dans le même ordre." in phrase
    phrase = _re_comme_la_chaine_publiee(m, {**r, "decoupage": "etapes_depart"})
    assert phrase == ("Les listes de passages du jeu `etapes_depart` (entraînement, validation, test) ne sont pas celles "
                      "du découpage `supervised_all` de la chaîne publiée.")


def test_les_pages_disent_aussi_les_issues_sans_reentrainement(cycle_reel, tmp_path):
    from scripts.remplir_readme import SECTIONS_REENTRAINEMENT, bloc_reentrainement
    # le modèle de départ voit déjà le défaut : aucune demande
    cycle = cycle_reel(Reentraineur(), voit_la_vis=True)
    m = mesures_du_scenario(tmp_path / "vu", cycle, json.loads(json.dumps(cycle.derouler())))
    textes = {section: bloc_reentrainement(m, section) for section in SECTIONS_REENTRAINEMENT}
    assert "**Aucune demande de réentraînement ne s'ouvre**" in textes["bref"]
    assert textes["jeu"] == "Aucun réentraînement n'a été lancé dans ce scénario."
    assert "accepte 0 des " in textes["readme"] and "aucune demande ne s'ouvre, aucun réentraînement n'a lieu" in textes["readme"]
    assert "version en service à la fin : 1 « de départ »" in textes["bref"]
    # la version réentraînée ne fait pas mieux : refusée, le modèle de départ reste
    cycle = cycle_reel(Reentraineur(voit_la_vis=False))
    m = mesures_du_scenario(tmp_path / "refus", cycle, json.loads(json.dumps(cycle.derouler())))
    textes = {section: bloc_reentrainement(m, section) for section in SECTIONS_REENTRAINEMENT}
    assert "Verdict : **refusée** (" in textes["bref"] and "version en service à la fin : 1 « de départ »" in textes["bref"]
    assert "**refus de la porte de qualité pour la version 2**" in textes["scenario"]
    assert "le cycle réentraîne, mais la version produite est refusée : le modèle de départ reste" in textes["readme"]
    assert "| Version 1 « de départ » | Version 2 « réentraînée » |" in textes["test"]


def test_les_pages_disent_que_le_scenario_s_est_arrete(tmp_path):
    from scripts.remplir_readme import SECTIONS_REENTRAINEMENT, bloc_reentrainement
    d = depart()
    lent = VersionRejouee("depart", lot_de_cycle(d["splits"]["val"], ms=500.0),
                          lot_de_cycle(d["splits"]["test"] + passages_arrives(d), ms=500.0))
    journal = JournalCycle(tmp_path / "journal.sqlite")
    cycle = Cycle(charger_reglages(SCENARIOS[REENTRAINEMENT]), {"depart": lent}, RegistreMemoire(), journal,
                  {"depart": fiche_imitee(lent, "etapes_depart")}, dire=lambda *_: None, decoupage=d,
                  reentraineur=Reentraineur())
    m = mesures_du_scenario(tmp_path, cycle, json.loads(json.dumps(cycle.derouler())))
    journal.fermer()
    textes = {section: bloc_reentrainement(m, section) for section in SECTIONS_REENTRAINEMENT}
    assert "Porte de qualité du premier champion : **refusée** (" in textes["bref"]
    assert "**Le scénario s'arrête là.**" in textes["bref"] and "c'est ce qui est publié" in textes["bref"]
    assert "Le modèle de départ ne passe pas la porte de qualité : le scénario s'arrête là" in textes["readme"]
    for section in ("scenario", "pieces", "fenetres"):
        assert textes[section] == "Sans objet : le scénario s'est arrêté avant la première pièce."
    assert "**échoue**" in textes["porte"] and "refus de la porte de qualité" in textes["journal"]
    assert "Aucun graphique" in textes["figure"] and "Aucun réentraînement" in textes["jeu"]
    assert "| Version 1 « de départ » |" in textes["test"]


def test_bilan_du_test_par_piece_physique():
    d = depart()
    bilan = bilan_du_test(version_de_depart(), d["splits"]["test"])
    assert set(bilan) == {"2", "3", "7+8", "conformes"}
    assert bilan["2"] == {"passages": 6, "defectueuse": True, OK: 6, NOK: 0, NON_CONCLUANT: 0}       # jamais vue : acceptée
    assert bilan["3"][NOK] == bilan["3"]["passages"] == 8 and bilan["conformes"][OK] == 5


def test_le_reentraineur_du_script_entraine_puis_se_relit_et_refuse_un_jeu_different(tmp_path, monkeypatch):
    """Le réentraîneur de scripts/cycle_mlops.py, les trois scripts qu'il lance étant imités : il écrit le découpage,
    « entraîne », infère; puis, en rejeu, il relit le tout et refuse un jeu qui n'est pas celui de l'entraînement."""
    from inspection import chemins
    resultats, decoupages = tmp_path / "resultats", tmp_path / "decoupages_etapes"
    decoupages.mkdir()
    (decoupages / "etapes_depart.json").write_text((DECOUPAGES_ETAPES / "etapes_depart.json").read_text())
    monkeypatch.setattr(chemins, "DECOUPAGES_ETAPES", decoupages)
    monkeypatch.setattr(cycle_mlops, "DECOUPAGES_ETAPES", decoupages)
    monkeypatch.setattr(cycle_mlops, "RESULTATS", resultats)
    monkeypatch.setattr(cycle_mlops, "POIDS", tmp_path / "poids")
    reglages, lances = charger_reglages(SCENARIOS[REENTRAINEMENT]), []
    brut = resultats / "supervised_all" / dossier_du_scenario(reglages) / "brut"

    def ecrire_brut(nom, contenu):
        brut.mkdir(parents=True, exist_ok=True)
        with gzip.open(brut / f"{nom}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(contenu, f)

    def imiter(script, *arguments):
        lances.append((Path(script).name, *arguments))
        options = dict(zip(arguments[::2], arguments[1::2]))
        if script.endswith("entrainer.py"):
            dossier = resultats / options["--decoupage"]
            dossier.mkdir(parents=True, exist_ok=True)
            (dossier / f"entrainement_{options['--jeu']}.json").write_text(json.dumps(
                {"jeu": options["--jeu"], "epoques_demandees": 3, "epoques_faites": 3, "duree_min": 1.0, "appareil": "imitation",
                 "date": "2000-01-01 00:00", "empreinte_donnees": empreinte_donnees(options["--decoupage"]),
                 "code": {"commit": "abc", "modifie": False}}))
        elif script.endswith("inferer_derive.py"):
            jeu = json.loads((decoupages / "etapes_reentrainement.json").read_text())
            ecrire_brut("reentrainee_val", lot(jeu["splits"]["val"], True))
            ecrire_brut("reentrainee_flux", lot(jeu["splits"]["test"], True))
            ecrire_brut(f"{options['--revalider']}_val_reentrainee", lot(jeu["splits"]["val"], False))

    monkeypatch.setattr(cycle_mlops, "lancer", imiter)

    def derouler(entrainer, numero):
        journal = JournalCycle(tmp_path / f"journal_{numero}.sqlite")
        reentraineur = cycle_mlops.fabriquer_reentraineur(reglages, REENTRAINEMENT, "supervised_all", entrainer)
        cycle = Cycle(reglages, {"depart": version_de_depart()}, RegistreMemoire(), journal, dire=lambda *_: None,
                      decoupage=depart(), reentraineur=reentraineur)
        try:
            return cycle.derouler()
        finally:
            journal.fermer()

    # sans entraînement fait, le rejeu s'arrête et dit quoi lancer
    with pytest.raises(RuntimeError, match="Relancer avec --entrainer"):
        derouler(False, 0)
    en_direct = derouler(True, 1)
    assert [l[0] for l in lances] == ["conveyorad_vers_yolo.py", "entrainer.py", "entrainer.py", "inferer_derive.py"]
    assert lances[0][1:] == ("--decoupages", "etapes_reentrainement")
    assert [l[2] for l in lances[1:3]] == ["etape1", "etape2_type"] and all(l[4] == "etapes_reentrainement" for l in lances[1:3])
    assert lances[3][1:] == ("--scenario", "reentrainement", "--version", "reentrainee", "--revalider", "depart",
                             "--decoupage", "supervised_all")
    ecrit = json.loads((decoupages / "etapes_reentrainement.json").read_text())
    assert ecrit["splits"] == officiel()["splits"] and ecrit["derive_de"] == "etapes_depart"
    bilan = en_direct["reentrainements"][0]
    assert bilan["suite"] == "promue" and bilan["entrainement"]["mode"] == "lancé par le cycle"
    assert bilan["entrainement"]["etapes"]["etape2"]["jeu"] == "etape2_type" and en_direct["alias"]["champion"] == 2
    assert en_direct["versions"]["2"]["fiche"]["decoupage"] == "etapes_reentrainement"
    assert en_direct["versions"]["2"]["fiche"]["entrainements"]["etape1"]["commit"] == "abc"

    # rejeu : rien n'est relancé, et le scénario est le même
    del lances[:]
    rejoue = derouler(False, 2)
    assert lances == [] and rejoue["reentrainements"][0]["entrainement"]["mode"].startswith("relu")
    # le rejeu redit quand l'entraînement a eu lieu et ce qu'il a duré : l'exécution qui a entraîné l'a noté
    faite = json.loads((resultats / "supervised_all" / "cycle_reentrainement" / "reentrainement_reentrainee.json").read_text())
    assert faite["decoupage"] == "etapes_reentrainement" and faite["empreinte_donnees"] == bilan["empreinte_donnees"]
    for cle in ("lance_le", "duree_totale_min"):
        assert rejoue["reentrainements"][0]["entrainement"][cle] == bilan["entrainement"][cle] == faite[cle] is not None
    assert [(e["type"], e["fenetre"]) for e in rejoue["evenements"]] == [(e["type"], e["fenetre"]) for e in en_direct["evenements"]]
    assert rejoue["alias"] == en_direct["alias"] and rejoue["porte"][1]["controles"] == en_direct["porte"][1]["controles"]

    # un découpage versionné qui n'est pas le jeu assemblé par le cycle : la version ne passe pas sous ce nom
    ecrit["splits"]["train"] = ecrit["splits"]["train"][:-1]
    (decoupages / "etapes_reentrainement.json").write_text(json.dumps(ecrit))
    with pytest.raises(RuntimeError, match="entraînée sur d'autres passages"):
        derouler(False, 3)
    # un entraînement fait sur d'autres données que celles du découpage : refusé aussi
    (decoupages / "etapes_reentrainement.json").write_text(json.dumps(ecrit | {"splits": officiel()["splits"]}))
    mesures = resultats / "etapes_reentrainement" / "entrainement_etape1.json"
    mesures.write_text(json.dumps(json.loads(mesures.read_text()) | {"empreinte_donnees": "0" * 64}))
    with pytest.raises(RuntimeError, match="empreinte des données différente"):
        derouler(False, 4)
