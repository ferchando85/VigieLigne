"""Les pages de la seconde expérience de la branche d'anomalies (Dinomaly), écrites avant sa mesure : rien n'est dit
sans fichier de mesures, un essai rapide n'est pas lu, et chaque cas de l'ordre des mesures a sa phrase."""
import copy
import json

import pytest

from inspection.branche_anomalies import (CONFORMES, PRINCIPALE, SECONDAIRE, charger_protocole, juger,
                                          mesure_de_l_encre, resumer, resumer_dans_l_ordre)
from scripts import remplir_readme as page
from tests.test_branche_anomalies import vues_fabriquees
from tests.test_readme import bloc, mesures_imitation

A_MESURER = page.a_mesurer(page.COMMANDE_DINOMALY, "la seconde expérience de la branche d'anomalies (Dinomaly)")


def mesures_fabriquees(protocole, rejetes, conformes_rejetees, sur_l_encre, dinomaly=True):
    """Les mesures d'un découpage, avec le compte voulu pour la pièce visée (6 passages), les pièces conformes
    (5 passages) et les images qui font le score (18)."""
    vues, piece = vues_fabriquees(), protocole["controles"]["piece"]
    juges = {analyse: juger(protocole, vues, analyse) for analyse in (PRINCIPALE, SECONDAIRE)}
    x = {**juges, "encre": mesure_de_l_encre(protocole, juges[PRINCIPALE]["passages_test"], vues)}
    for analyse in (PRINCIPALE, SECONDAIRE):
        x[analyse]["bilan"][piece] = {"passages": 6, "rejetes": rejetes, "acceptes": 6 - rejetes, "non_concluants": 0}
        x[analyse]["bilan"][CONFORMES] = {"passages": 5, "rejetes": conformes_rejetees,
                                          "acceptes": 5 - conformes_rejetees, "non_concluants": 0}
    x["encre"].update(images=18, sur_l_encre=sur_l_encre, part_sur_l_encre=sur_l_encre / 18)
    x["meta"] = {"decoupage": "supervised_all", "protocole_sha256": "0" * 64, "etape1": {"poids": "etape1.pt"},
                 "appareil": "Mac d'imitation (GPU Apple, MPS)", "date": "2000-01-01 00:00", "duree_min": 312.4,
                 "versions": {"torch": "2", "torchvision": "0", "timm": "1"}, "code": {"commit": "abcdef0123", "modifie": False}}
    x["banque"] = {"passages": ["a", "b"], "cameras": {"camera_0": {"cote_de_fenetre": 800, "images": 200}}}
    x["latence"] = {"images": 1000, "mediane": 61.7, "p95": 70.25}
    if dinomaly:
        x["encre"]["part_des_points_du_score_sur_l_encre"] = 0.4321
        x["meta"].update(methode="Dinomaly", encodeur=protocole["encodeur"]["modele"])
        x["banque"]["cameras"]["camera_0"]["apprentissage"] = {
            "images": 200, "lot": 16, "iterations": 5000, "perte_des_100_premieres": 0.4567,
            "perte_des_100_dernieres": 0.0312, "duree_min": 103.5, "repris": False}
    else:
        x["banque"]["cameras"]["camera_0"].update(zones_vues=1000, zones_gardees=100)
    return x


@pytest.fixture
def experience(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    protocole = charger_protocole(page.PROTOCOLE_DINOMALY)
    dossier = tmp_path / "resultats" / protocole["branche"]["decoupage"] / protocole["branche"]["dossier"]
    dossier.mkdir(parents=True)

    def ecrire(base, plis=None, essai=None):
        plis = plis or {}
        conclusion = {"protocole_sha256": "0" * 64, **resumer_dans_l_ordre(protocole, base, plis)}
        base = copy.deepcopy(base)
        if essai:
            base["meta"]["essai"], conclusion["essai"] = essai, essai
        (dossier / "branche.json").write_text(json.dumps(base))
        (dossier / "conclusion.json").write_text(json.dumps(conclusion))
        for nom, x in plis.items():
            (dossier.parents[1] / nom / dossier.name).mkdir(parents=True, exist_ok=True)
            (dossier.parents[1] / nom / dossier.name / "branche.json").write_text(json.dumps(x))
        return conclusion
    return mesures, protocole, ecrire


def test_rien_n_est_dit_avant_la_mesure_et_un_essai_rapide_n_est_pas_lu(experience):
    mesures, protocole, ecrire = experience
    for section in (None, *page.SECTIONS_DINOMALY):
        assert page.bloc_dinomaly(mesures, section) == A_MESURER
    assert page.bloc_journal(mesures, "dinomaly") == A_MESURER
    ecrire(mesures_fabriquees(protocole, 6, 0, 18), essai=20)
    for section in (None, *page.SECTIONS_DINOMALY):
        assert page.bloc_dinomaly(mesures, section) == A_MESURER
    assert page.bloc_journal(mesures, "dinomaly") == A_MESURER


def test_la_lecture_est_deja_fixee_les_plis_sont_ecrits_non_mesures(experience):
    mesures, protocole, ecrire = experience
    conclusion = ecrire(mesures_fabriquees(protocole, 6, 2, 3))
    assert conclusion[PRINCIPALE]["plis_mesures"] is False and conclusion[PRINCIPALE]["plis_a_mesurer"] is False
    textes = {section: page.bloc_dinomaly(mesures, section) for section in page.SECTIONS_DINOMALY}
    assert page.bloc_dinomaly(mesures) == textes["bref"]
    # (le tableau du test garde « à mesurer » pour la chaîne publiée, absente de ce dossier fabriqué)
    assert all("à mesurer" not in texte.lower() for section, texte in textes.items() if section != "test"), textes
    assert ("- **Sur le test.** Dinomaly rejette 6 des 6 passages de la pièce 7+8 (marque d'encre), et 2 des 5 passages "
            "conformes.") in textes["bref"]
    non_mesure = ("Non mesuré. Le protocole fixe l'ordre des mesures : les plis ne sont mesurés que s'ils peuvent encore "
                  "changer la lecture, et ici aucun de leurs résultats ne le pouvait.")
    assert "- **Des pièces conformes jamais vues (contrôle a).** " + non_mesure in textes["bref"]
    assert textes["plis"] == non_mesure
    assert ("Sur les 18 images qui font le score de la pièce 7+8, la zone la plus anormale touche l'encre dans 3 d'entre "
            "elles. À côté de la grille : en moyenne, 43 % des points qui font la note de ces images sont dans une "
            "zone qui touche l'encre.") in textes["bref"]
    lecture = ("résultat partagé. Conditions non remplies pour dire qu'elle voit la marque : des pièces conformes du test "
               "sont rejetées; la zone la plus anormale est trop rarement sur l'encre. Les plis ne sont pas mesurés : aucun "
               "de leurs résultats ne pouvait plus changer cette lecture.")
    assert f"- **Lecture, selon la grille fixée avant la mesure : {lecture}**" in textes["bref"]
    assert "passages conformes jamais vus" not in textes["bref"]
    assert "| Passages de test, par pièce physique | Dinomaly | Analyse secondaire |" in textes["test"]
    assert page.SCORES_DINOMALY in textes["test"] and page.SCORES_PATCHCORE not in textes["test"]
    assert "**La part des points du score sur l'encre.**" in textes["encre"] and "43\u00a0% de ces points" in textes["encre"]
    assert "| caméra 0 | 800 px | 200 | 5 000 | 0,457 → 0,031 | 103,5 min |" in textes["execution"]
    assert "timm 1. Encodeur gelé : `vit_base_patch14_reg4_dinov2.lvd142m`." in textes["execution"]
    assert "médiane 61,7 ms, 95e centile 70,2 ms sur 1 000 images" in textes["execution"]
    assert "**Elle n'est pas celle du fichier versionné" in textes["execution"]      # l'empreinte fabriquée
    journal = page.bloc_journal(mesures, "dinomaly")
    assert journal == ("**Vérifier.** Dinomaly rejette 6 des 6 passages de la pièce 7+8 (marque d'encre), et 2 des 5 "
                       "passages conformes du test. Sur les 18 images qui font le score de la pièce, la zone la plus "
                       f"anormale touche l'encre dans 3 d'entre elles. Lecture, selon la grille fixée avant la mesure : {lecture}")
    # trop peu de passages rejetés : la lecture est fixée aussi, sans les plis
    ecrire(mesures_fabriquees(protocole, 2, 0, 0))
    bref = page.bloc_dinomaly(mesures, "bref")
    assert ("la grille fixée avant la mesure : la branche n'intercepte pas la marque d'encre. Les plis ne sont pas "
            "mesurés : aucun de leurs résultats ne pouvait plus changer cette lecture.**") in bref
    assert "touche l'encre dans aucune." in bref


def test_les_trois_conditions_sont_remplies_les_plis_decident(experience):
    mesures, protocole, ecrire = experience
    base = mesures_fabriquees(protocole, 6, 0, 12)
    conclusion = ecrire(base)
    assert conclusion[PRINCIPALE]["conclusion"] is None and conclusion[PRINCIPALE]["plis_a_mesurer"] is True
    bref = page.bloc_dinomaly(mesures, "bref")
    assert "ce sont les plis qui décident. *À mesurer : les plis.*" in bref
    assert "à lire quand tous les plis seront mesurés" in bref
    assert "à lire quand tous les plis seront mesurés" in page.bloc_journal(mesures, "dinomaly")
    # les plis mesurés : la grille se lit en entier, et le tableau des plis s'écrit
    plis = {nom: mesures_fabriquees(protocole, 5, 0, 12) for nom in protocole["branche"]["plis"]}
    conclusion = ecrire(base, plis)
    assert conclusion[PRINCIPALE]["conclusion"] == "voit_la_marque" and conclusion[PRINCIPALE]["plis_mesures"] is True
    textes = {section: page.bloc_dinomaly(mesures, section) for section in page.SECTIONS_DINOMALY}
    # (le tableau du test garde « à mesurer » pour la chaîne publiée, absente de ce dossier fabriqué)
    assert all("à mesurer" not in texte.lower() for section, texte in textes.items() if section != "test"), textes
    assert ("Dans les 4 plis, Dinomaly rejette 0 des 20 passages conformes dont il n'a jamais vu le connecteur. Dans ces "
            "mêmes plis, il rejette la pièce 7+8 20 fois sur 24.") in textes["bref"]
    assert "**Lecture, selon la grille fixée avant la mesure : la branche voit la marque d'encre.**" in textes["bref"]
    assert "Les plis ne sont pas mesurés" not in textes["bref"]
    assert "| Pli | Passages conformes appris |" in textes["plis"] and "**Les plis réunis**" in textes["plis"]
    assert "Dans chaque pli, les modèles appris, l'étape 1 qui repère la pièce et le seuil sont ceux du pli" in textes["plis"]
    assert "dans les plis, 0 des 20 passages conformes dont il n'a jamais vu le connecteur" in page.bloc_journal(mesures, "dinomaly")
    assert "Plis : `supervised_all_fold0` le 2000-01-01 00:00 (312,4 min)" in textes["execution"]


def test_le_tableau_du_journal_cite_les_deux_methodes_sans_changer_la_ligne(experience, tmp_path):
    mesures, protocole, ecrire = experience
    evaluation = json.loads((tmp_path / "resultats" / "imitation" / "evaluation.json").read_text())
    jamais_vu = sorted(evaluation["test_par_type_de_defaut"])[0]
    (tmp_path / "resultats" / "imitation" / "donnees.json").write_text(
        json.dumps({"types_de_defaut_absents_de_l_entrainement": [jamais_vu]}))

    def ligne():
        return page.bloc_journal(mesures, "tableau").split("\n")[3]
    assert ligne().endswith("| inchangé | — |")
    # la seconde méthode seule ne dit rien de la première : la ligne attend que les deux se lisent
    ecrire(mesures_fabriquees(protocole, 6, 2, 3))
    assert ligne().endswith("| inchangé | — |")
    premier = charger_protocole()
    dossier = tmp_path / "resultats" / premier["branche"]["decoupage"] / premier["branche"]["dossier"]
    dossier.mkdir(parents=True)
    base = mesures_fabriquees(premier, 6, 3, 1, dinomaly=False)
    plis = {nom: mesures_fabriquees(premier, 4, 2, 1, dinomaly=False) for nom in premier["branche"]["plis"]}
    (dossier / "branche.json").write_text(json.dumps(base))
    (dossier / "conclusion.json").write_text(json.dumps({"protocole_sha256": "0" * 64, **resumer(premier, base, plis)}))
    assert ligne().endswith(
        "| inchangé : une branche d'anomalies essayée à part rejette 6 de ces 6 passages, et 3 des 5 passages conformes "
        "du test; une seconde méthode, Dinomaly, en rejette 6, et 2 des 5 passages conformes du test; aucune n'est "
        "ajoutée à la chaîne | [étape 4](#etape-4-une-branche-danomalies-pour-le-defaut-jamais-vu), "
        "[étape 6](#etape-6-le-defaut-jamais-vu-avec-dinomaly) |")
    assert ("- **À côté de la première expérience.** PatchCore rejetait 6 des 6 passages de la pièce 7+8 et 3 des 5 "
            "passages conformes du test; sa zone la plus anormale touchait l'encre dans 1 sur 18 images qui font le "
            "score. Les deux méthodes sont lues avec la même grille; aucune n'est ajoutée à la chaîne.") in page.bloc_dinomaly(mesures, "bref")
    # sans la seconde méthode, la première garde sa phrase
    (tmp_path / "resultats" / protocole["branche"]["decoupage"] / protocole["branche"]["dossier"] / "conclusion.json").unlink()
    assert ligne().endswith("passages conformes du test; elle n'est pas ajoutée à la chaîne | "
                            "[étape 4](#etape-4-une-branche-danomalies-pour-le-defaut-jamais-vu) |")


def test_la_phrase_des_limites_cite_les_deux_methodes_quand_elles_se_lisent_pareil(experience, tmp_path):
    mesures, protocole, ecrire = experience
    premier = charger_protocole()
    dossier = tmp_path / "resultats" / premier["branche"]["decoupage"] / premier["branche"]["dossier"]
    dossier.mkdir(parents=True)
    base = mesures_fabriquees(premier, 6, 3, 1, dinomaly=False)
    plis = {nom: mesures_fabriquees(premier, 4, 2, 1, dinomaly=False) for nom in premier["branche"]["plis"]}
    (dossier / "branche.json").write_text(json.dumps(base))
    (dossier / "conclusion.json").write_text(json.dumps({"protocole_sha256": "0" * 64, **resumer(premier, base, plis)}))
    seule = page.phrase_anomalies(mesures)                      # la seconde méthode n'est pas mesurée
    assert seule.startswith(" Une branche d'anomalies essayée à part en rejette 6, mais aussi des pièces conformes ")
    lien = seule.split("conformes ")[1]
    # même nombre de passages rejetés, des pièces conformes rejetées aussi : une phrase pour les deux
    ecrire(mesures_fabriquees(protocole, 6, 2, 3))
    assert page.phrase_anomalies(mesures) == (" Deux méthodes d'anomalies essayées à part en rejettent 6, mais aussi des "
                                              f"pièces conformes {lien}")
    # la seconde seule remplit la condition de la grille sur l'encre : la phrase le dit, sans dire qu'elle « voit »
    ecrire(mesures_fabriquees(protocole, 6, 1, 18))
    phrase = page.phrase_anomalies(mesures)
    assert phrase == (" Deux méthodes d'anomalies essayées à part en rejettent 6, la seconde en regardant l'encre, mais "
                      f"aussi des pièces conformes {lien}")
    assert len(phrase.split()) <= 20 and "voyant" not in phrase, "le README n'a pas la place pour une phrase plus longue"
    # la seconde se lit autrement (moins de passages rejetés, ou aucune pièce conforme rejetée) : la première garde sa phrase
    for autre in (mesures_fabriquees(protocole, 5, 1, 18), mesures_fabriquees(protocole, 6, 0, 18)):
        ecrire(autre)
        assert page.phrase_anomalies(mesures) == seule
    # un essai rapide de la seconde n'est pas une mesure
    ecrire(mesures_fabriquees(protocole, 6, 1, 18), essai=20)
    assert page.phrase_anomalies(mesures) == seule
