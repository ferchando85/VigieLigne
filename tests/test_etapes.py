"""Le protocole du second scénario du cycle MLOps, tel qu'il est écrit avant tout entraînement : le découpage
dérivé ne touche pas au test, seuls les passages retenus peuvent entraîner, et le fichier du scénario se tient."""
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.arrivee import jeu_de_reentrainement, passages_arrives, passages_du_reservoir
from inspection.chemins import DECOUPAGES, DECOUPAGES_ETAPES, RACINE, fichier_decoupage
from inspection.conveyorad import charger_decoupage, decomposer_cle, groupe_physique

PROTOCOLE = RACINE / "configs" / "cycle_reentrainement.toml"


def officiel():
    return json.loads((DECOUPAGES / "supervised_all.json").read_text())


def depart():
    return json.loads((DECOUPAGES_ETAPES / "etapes_depart.json").read_text())


def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


def test_un_nom_officiel_passe_avant_un_nom_derive():
    assert fichier_decoupage("supervised_all") == DECOUPAGES / "supervised_all.json"
    assert fichier_decoupage("etapes_depart") == DECOUPAGES_ETAPES / "etapes_depart.json"
    assert fichier_decoupage("inconnu") == DECOUPAGES / "inconnu.json"          # l'erreur nommera le dossier officiel
    assert fichier_decoupage("ailleurs/essai.json") == Path("ailleurs/essai.json")
    assert not {f.name for f in DECOUPAGES_ETAPES.glob("*.json")} & {f.name for f in DECOUPAGES.glob("*.json")}
    partitions, meta = charger_decoupage(fichier_decoupage("etapes_depart"))    # lu comme un découpage officiel
    assert set(partitions) == {"train", "val", "test"} and meta["name"] == "etapes_depart"


def test_decoupage_de_depart_retient_des_passages_sans_toucher_au_test():
    reference, d = officiel()["splits"], depart()
    assert d["derive_de"] == "supervised_all"
    assert d["splits"]["test"] == reference["test"]                              # le test : identique, dans l'ordre
    for partition in ("train", "val"):                                          # rien d'ajouté, rien de perdu
        assert sorted(d["splits"][partition] + d["arrivee"][partition]) == reference[partition]
    tous = [c for liste in d["splits"].values() for c in liste] + passages_arrives(d)
    assert len(tous) == len(set(tous)) == 46                                     # chaque passage une seule fois
    assert not set(passages_arrives(d)) & set(reference["test"])


def test_le_modele_de_depart_ne_voit_qu_une_classe_de_defaut_et_l_autre_arrive_en_condition_nominale():
    d = depart()
    vus = [c for p in ("train", "val") for c in d["splits"][p] if "/NOK/" in c]
    assert {groupe_physique(c) for c in vus} == set(d["train_groups"]) == {"4"}              # fente de borne brisée
    arrives = passages_arrives(d)
    assert all(decomposer_cle(c)["etiquette"] == "NOK" for c in arrives)
    assert {groupe_physique(c) for c in arrives} == set(d["arrivee_groups"]) == {"1", "5"}   # vis manquante
    # le critère du sens, écrit dans le protocole : l'arrivée du défaut ne se mêle pas à un changement de condition
    assert {decomposer_cle(c)["condition"] for c in arrives} == {"nominal"}
    assert d["arrivee"]["train"] and d["arrivee"]["val"]                         # de quoi entraîner ET de quoi valider
    # aucune pièce physique défectueuse vue, retenue ou arrivée n'est dans le test
    assert not {groupe_physique(c) for c in vus + arrives} & {groupe_physique(c) for c in d["splits"]["test"] if "/NOK/" in c}
    # les passages conformes ne sont pas retenus : le modèle de départ les voit tous
    assert sum("/OK/" in c for p in ("train", "val") for c in d["splits"][p]) == \
        sum("/OK/" in c for p in ("train", "val") for c in officiel()["splits"][p])


def test_jeu_de_reentrainement_ne_prend_que_des_passages_arrives_et_etiquetes():
    d, reference = depart(), officiel()["splits"]
    complet = jeu_de_reentrainement(d, set(passages_arrives(d)), "etapes_reentrainement")
    assert complet["splits"] == reference          # tout est étiqueté : exactement les passages de supervised_all
    assert complet["arrivee"] == {"train": [], "val": []} and complet["derive_de"] == "etapes_depart"
    un_seul = d["arrivee"]["train"][0]
    partiel = jeu_de_reentrainement(d, {un_seul}, "essai")
    assert partiel["splits"]["train"] == sorted(d["splits"]["train"] + [un_seul])
    assert partiel["splits"]["val"] == d["splits"]["val"] and partiel["splits"]["test"] == reference["test"]
    assert un_seul not in partiel["arrivee"]["train"] and len(partiel["arrivee"]["train"]) == len(d["arrivee"]["train"]) - 1
    assert jeu_de_reentrainement(d, set(), "essai")["splits"] == d["splits"]     # rien d'étiqueté : rien de nouveau
    with pytest.raises(ValueError, match="refusés"):                             # une pièce de test n'entraîne jamais
        jeu_de_reentrainement(d, {reference["test"][0]}, "essai")
    with pytest.raises(ValueError, match="refusés"):                             # ni un passage déjà à l'entraînement
        jeu_de_reentrainement(d, {d["splits"]["train"][0]}, "essai")


def test_protocole_du_scenario_se_tient():
    p, d = protocole(), depart()
    # les seuils ne sont pas réécrits pour ce scénario : ils sont lus dans le fichier du premier
    assert not {"porte", "vigilance", "decision", "registre"} & set(p)
    seuils = tomllib.loads((PROTOCOLE.parent / p["scenario"]["seuils"]).read_text())
    assert {"porte", "vigilance", "decision", "registre"} <= set(seuils)
    assert p["scenario"]["dossier"] != "cycle"                                   # pas dans les mesures du premier scénario
    assert p["scenario"]["champion_initial"] == "depart" and p["reentrainement"]["version"] == "reentrainee"
    assert p["versions"]["depart"]["decoupage"] == d["name"]
    assert p["versions"]["reentrainee"]["decoupage"] == p["reentrainement"]["decoupage"] != d["name"]
    assert not (DECOUPAGES / f"{p['reentrainement']['decoupage']}.json").exists()   # ne masque aucun découpage officiel
    assert p["reentrainement"]["attente_fenetres"] >= 1
    phases = p["scenario"]["phases"]
    assert [ph["nom"] for ph in phases] == ["defaut_connu", "nouveau_defaut", "apres_l_arrivee"]
    assert all(set(ph["reservoirs"]) <= set(p["reservoirs"]) for ph in phases)
    assert set(p["scenario"]["rodage"]) == set(phases[0]["reservoirs"])           # le rodage : la ligne d'avant l'arrivée
    # le tirage par permutations fait passer chaque passage au moins une fois dans sa phase
    fenetre = seuils["vigilance"]["taille_fenetre"]
    reservoirs = {nom: passages_du_reservoir(r, d) for nom, r in p["reservoirs"].items()}
    for ph in phases:
        assert ph["fenetres"] * fenetre >= sum(len(reservoirs[r]) for r in ph["reservoirs"]), ph["nom"]
    assert seuils["vigilance"]["pieces_reference"] >= sum(len(reservoirs[r]) for r in p["scenario"]["rodage"])


def test_reservoirs_du_flux():
    p, d = protocole(), depart()
    reservoirs = {nom: passages_du_reservoir(r, d) for nom, r in p["reservoirs"].items()}
    assert {nom: len(cles) for nom, cles in reservoirs.items()} == {"conformes": 2, "defaut_connu": 5,
                                                                    "defaut_nouveau": 4, "arrivee": 6}
    assert all(cles for cles in reservoirs.values())
    tous = [c for cles in reservoirs.values() for c in cles]
    assert len(tous) == len(set(tous))                                           # aucun passage dans deux réservoirs
    assert {decomposer_cle(c)["condition"] for c in tous} == {"nominal"}         # le flux : condition nominale seulement
    assert "7+8" not in {groupe_physique(c) for c in tous if "/NOK/" in c}       # pas de marque d'encre dans ce scénario
    # seuls les passages retenus sont entraînables; tout le reste du flux vient du test et ne fait que mesurer
    entrainables = {nom for nom, r in p["reservoirs"].items() if r["source"] == "arrivee"}
    assert entrainables == {"arrivee"} and reservoirs["arrivee"] == passages_arrives(d)
    for nom in set(reservoirs) - entrainables:
        assert set(reservoirs[nom]) <= set(d["splits"]["test"]), nom
    assert all(decomposer_cle(c)["etiquette"] == "OK" for c in reservoirs["conformes"])
    assert {groupe_physique(c) for c in reservoirs["defaut_connu"]} == {"3"}
    assert {groupe_physique(c) for c in reservoirs["defaut_nouveau"]} == {"2"}
    # après la phase d'arrivée, plus aucun passage entraînable ne passe : seules des pièces de test mesurent
    assert "arrivee" in p["scenario"]["phases"][1]["reservoirs"]
    assert all("arrivee" not in ph["reservoirs"] for i, ph in enumerate(p["scenario"]["phases"]) if i != 1)
    with pytest.raises(ValueError, match="source de réservoir inconnue"):
        passages_du_reservoir({"source": "train"}, d)
