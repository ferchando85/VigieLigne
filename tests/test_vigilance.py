"""Vigilance : ce qu'une fenêtre de pièces mesure sans étiquette, puis avec les étiquettes tardives."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.derive import ALARME, AVERTISSEMENT, INCONNU, NORMAL
from inspection.evaluation import evaluer
from inspection.journal import JournalCycle
from inspection.passage import NOK, NON_CONCLUANT, OK
from inspection.vigilance import (NOK_ACCEPTEES, OK_REJETEES, PART_NOK, PART_NON_CONCLUANT, SCORE_PIECE, SIGNAUX_IMAGE,
                                  Reference, compter_etiquetees, constater, mesurer_etiquettes, mesurer_fenetre,
                                  mesurer_piece)
from tests.imitation import IMAGES, PASSAGES_CYCLE, flux_de_cycle, validation_de_cycle

NIVEAUX = {"psi_avertissement": 0.10, "psi_alarme": 0.25, "p_avertissement": 0.05, "p_alarme": 0.01}
SEUIL = 0.45


def pieces(variante="origine", cles=PASSAGES_CYCLE["nominal"], flux=None):
    flux = flux or flux_de_cycle()
    return [mesurer_piece([v for v in flux["vues"] if v["cle"] == cle and v["variante"] == variante], SEUIL)
            for cle in cles]


def test_une_piece_est_jugee_comme_par_l_evaluation_et_sans_lire_la_verite():
    val, flux = validation_de_cycle()["vues"], flux_de_cycle()["vues"]
    origine = [v for v in flux if v["variante"] == "origine"]
    reference = evaluer(val, origine)                       # l'évaluation du dépôt, seuil choisi sur la validation
    assert abs(reference["seuil"]["seuil"] - SEUIL) < 1e-9
    for cle in PASSAGES_CYCLE["nominal"] + PASSAGES_CYCLE["conditions"]:
        vues = [v for v in origine if v["cle"] == cle]
        piece = mesurer_piece(vues, SEUIL)
        assert piece["verdict"] == reference["verdicts_test"][cle]["verdict"] == (NOK if "/NOK/" in cle else OK)
        assert piece["images"] == 3 * IMAGES and set(piece["signaux"]) == set(SIGNAUX_IMAGE)
        # la vérité terrain retirée des vues : rien ne change, la mesure ne s'en sert pas
        aveugles = copy.deepcopy(vues)
        for vue in aveugles:
            for champ in ("etiquette", "types_defaut", "condition", "piece"):
                del vue[champ]
            for image in vue["images"]:
                del image["objet_reel"], image["defauts_reels"]
        assert mesurer_piece(aveugles, SEUIL) == piece


def test_une_fenetre_nominale_reste_dans_la_reference():
    reference = Reference(pieces() + pieces())
    assert reference.pieces == 16 and reference.images == 16 * 3 * IMAGES
    assert reference.verdicts == {NOK: 8, OK: 8} and reference.resume()["etiquettes"] is None
    mesures = mesurer_fenetre(pieces(), reference, NIVEAUX)
    assert set(mesures) == {*SIGNAUX_IMAGE, SCORE_PIECE, PART_NOK, PART_NON_CONCLUANT}
    assert all(m["niveau"] == NORMAL for m in mesures.values())
    assert mesures["luminosite"]["methode"] == "psi" and mesures[SCORE_PIECE]["methode"] == "ks"
    assert mesures[PART_NOK]["methode"] == "fisher" and mesures[PART_NOK]["valeur"] == 0.5
    c = constater(mesures, None)
    assert c == {"derive_forte": False, "saut_non_concluant": False, "etiquettes_en_alarme": False,
                 "avertissement": False, "en_alarme": [], "en_avertissement": [], "niveau": NORMAL}


def test_un_eclairage_qui_change_est_une_derive_forte_sans_changer_les_verdicts():
    reference = Reference(pieces() + pieces())
    eclairees = pieces("eclairage")
    assert [p["verdict"] for p in eclairees] == [p["verdict"] for p in pieces()]
    mesures = mesurer_fenetre(eclairees, reference, NIVEAUX)
    assert mesures["luminosite"]["niveau"] == ALARME and mesures["luminosite"]["valeur"] > 1.0
    assert mesures["luminosite"]["mediane"] > reference.medianes["luminosite"] + 50
    hors = {nom for nom, m in mesures.items() if m["niveau"] != NORMAL}
    assert hors == {"luminosite"}                           # le seul signal qui bouge est celui qu'on a changé
    c = constater(mesures, None)
    assert c["derive_forte"] and not c["saut_non_concluant"] and c["en_alarme"] == ["luminosite"]
    # les passages sous le volet fermé : plus sombres, donc hors de la référence eux aussi
    sombres = mesurer_fenetre(pieces(cles=PASSAGES_CYCLE["conditions"]), reference, NIVEAUX)
    assert sombres["luminosite"]["niveau"] == ALARME


def test_des_cameras_qui_perdent_la_piece_derive_forte_et_saut_de_non_concluant():
    reference = Reference(pieces() + pieces())
    perdues = pieces("aveugle")
    assert {p["verdict"] for p in perdues} == {NON_CONCLUANT}          # jamais « conforme » sans avoir vu la pièce
    mesures = mesurer_fenetre(perdues, reference, NIVEAUX)
    assert mesures[PART_NON_CONCLUANT]["niveau"] == ALARME and mesures[PART_NON_CONCLUANT]["cas"] == 8
    assert mesures["confiance_piece"]["niveau"] == ALARME
    c = constater(mesures, None)
    assert c["derive_forte"] and c["saut_non_concluant"] and c["niveau"] == ALARME
    # moins de pièces non concluantes qu'en référence n'est jamais une alarme : seule la hausse compte
    assert mesurer_fenetre(pieces(), Reference(perdues + pieces()), NIVEAUX)[PART_NON_CONCLUANT]["niveau"] == NORMAL


def test_les_etiquettes_tardives_mesurent_les_vraies_erreurs_par_piece():
    paires = [(OK, NOK)] * 3 + [(NOK, NOK)] * 2 + [(NON_CONCLUANT, NOK)] + [(OK, OK)] * 5 + [(NOK, OK)] + [(NON_CONCLUANT, OK)] * 2
    comptes = compter_etiquetees(paires)
    assert comptes == {"pieces": 14, "nok": 6, NOK_ACCEPTEES: 3, "nok_non_concluantes": 1,
                       "ok": 8, OK_REJETEES: 1, "ok_non_concluantes": 2}
    assert compter_etiquetees([])["pieces"] == 0
    reference = compter_etiquetees([(NOK, NOK)] * 30 + [(OK, OK)] * 30)        # rodage : aucune pièce mal jugée
    assez = mesurer_etiquettes(compter_etiquetees([(OK, NOK)] * 8 + [(OK, OK)] * 8), reference, NIVEAUX, minimum=15)
    assert assez[NOK_ACCEPTEES]["niveau"] == ALARME and assez[NOK_ACCEPTEES]["cas"] == 8
    assert assez[OK_REJETEES]["niveau"] == NORMAL
    assert constater({}, assez)["etiquettes_en_alarme"] and not constater({}, assez)["derive_forte"]
    # sous le minimum de pièces étiquetées : niveau inconnu, donc aucune action possible
    peu = mesurer_etiquettes(compter_etiquetees([(OK, NOK)] * 8), reference, NIVEAUX, minimum=15)
    assert peu[NOK_ACCEPTEES]["niveau"] == INCONNU and peu[NOK_ACCEPTEES]["cas"] == 8
    assert not constater({}, peu)["etiquettes_en_alarme"] and constater({}, peu)["niveau"] == NORMAL
    # une amélioration n'est pas une alarme
    mauvaise = compter_etiquetees([(OK, NOK)] * 20 + [(NOK, NOK)] * 10 + [(OK, OK)] * 30)
    mieux = mesurer_etiquettes(compter_etiquetees([(NOK, NOK)] * 15 + [(OK, OK)] * 15), mauvaise, NIVEAUX, minimum=15)
    assert mieux[NOK_ACCEPTEES]["niveau"] == NORMAL


def test_un_avertissement_ne_suffit_pas_pour_une_derive_forte():
    c = constater({"contraste": {"niveau": AVERTISSEMENT}, PART_NOK: {"niveau": ALARME}, "latence_ms": {"niveau": ALARME}}, None)
    # la part de NOK et la latence sont suivies, mais ne comptent pas comme une dérive forte à elles seules
    assert not c["derive_forte"] and c["avertissement"] and c["niveau"] == ALARME
    assert c["en_alarme"] == ["latence_ms", PART_NOK] and c["en_avertissement"] == ["contraste"]


def test_le_journal_garde_les_corrections_et_rend_la_fenetre_mobile(tmp_path):
    journal = JournalCycle(tmp_path / "journal.sqlite")
    verdicts = [p["verdict"] for p in pieces()]                        # NOK, OK, NOK, OK...
    for numero, piece in enumerate(pieces(), start=1):
        journal.noter_piece(numero, piece, fenetre=1, phase="nominal", version=1 if numero <= 6 else 2,
                            variante="origine", passage=PASSAGES_CYCLE["nominal"][numero - 1])
    assert journal.en_attente() == 8 and journal.etiquetees(1) == [] and journal.corrections() == []
    assert journal.etiqueter(1, NOK, a_la_piece=8) == "confirmé"
    assert journal.etiqueter(2, NOK, a_la_piece=8) == "corrigé"         # l'inspecteur trouve un défaut que la chaîne a manqué
    assert journal.etiqueter(3, OK, a_la_piece=8) == "corrigé"
    assert journal.etiqueter(7, NOK, a_la_piece=8) == "confirmé"
    assert journal.en_attente() == 4 and journal.en_attente(depuis=5) == 3
    # fenêtre mobile de la version 1 : la plus récente d'abord, et seulement ses pièces étiquetées
    assert journal.etiquetees(1) == [(verdicts[2], OK), (verdicts[1], NOK), (verdicts[0], NOK)]
    assert journal.etiquetees(1, limite=2) == [(NOK, OK), (OK, NOK)] and journal.etiquetees(1, depuis=3) == [(NOK, OK)]
    assert journal.etiquetees(2) == [(NOK, NOK)]
    corrections = journal.corrections()
    assert [(c["piece"], c["verdict"], c["verdict_inspecteur"]) for c in corrections] == [(2, OK, NOK), (3, NOK, OK)]
    assert corrections[0]["passage"] == PASSAGES_CYCLE["nominal"][1] and corrections[0]["version"] == 1
    assert journal.corrections(depuis=3) == corrections[1:]
    try:
        journal.etiqueter(99, OK, a_la_piece=8)
        assert False, "une pièce absente du journal doit être refusée"
    except KeyError:
        pass
    journal.fermer()
    # le journal est un fichier : rouvert, il a gardé les corrections
    rouvert = JournalCycle(tmp_path / "journal.sqlite")
    assert len(rouvert.corrections()) == 2 and rouvert.bilan() == {NOK: 4, OK: 4}
    rouvert.fermer()
