"""Décision : N fenêtres de suite avant d'agir, retour arrière, demande de réentraînement, hystérésis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.decision import (ALERTE, AVIS, DEMANDE_REENTRAINEMENT, RETOUR_ARRIERE, RETOUR_AU_CALME, Gardien)
from inspection.derive import ALARME, AVERTISSEMENT, NORMAL


def constat(derive=False, non_concluant=False, etiquettes=False, avertissement=False):
    """Un constat de fenêtre, tel que le rend vigilance.constater."""
    en_alarme = (["luminosite"] if derive else []) + (["part_non_concluant"] if non_concluant else []) \
        + (["nok_acceptees"] if etiquettes else [])
    return {"derive_forte": derive, "saut_non_concluant": non_concluant, "etiquettes_en_alarme": etiquettes,
            "avertissement": bool(en_alarme) or avertissement, "en_alarme": en_alarme,
            "en_avertissement": ["contraste"] if avertissement else [],
            "niveau": ALARME if en_alarme else AVERTISSEMENT if avertissement else NORMAL}


CALME, DEGRADEE = constat(), constat(etiquettes=True)
DERIVE, AVEUGLE = constat(derive=True), constat(derive=True, non_concluant=True)


def actions(gardien, constats, precedent=True):
    """Les actions de chaque fenêtre, dans l'ordre : [["avis"], [], ["alerte", "retour_arriere"], ...]."""
    return [[a["action"] for a in gardien.examiner(c, precedent)] for c in constats]


def test_une_seule_fenetre_d_alarme_ne_declenche_rien():
    g = Gardien(fenetres_alarme=2)
    assert actions(g, [DEGRADEE, CALME, DEGRADEE, CALME, DEGRADEE]) == [[AVIS], [], [], [], []]
    assert g.alarmes == 1                                   # le compte repart de zéro après chaque fenêtre calme


def test_n_fenetres_de_suite_declenchent_le_retour_arriere():
    g = Gardien(fenetres_alarme=2)
    assert actions(g, [DEGRADEE, DEGRADEE]) == [[AVIS], [ALERTE, RETOUR_ARRIERE]]
    trois = Gardien(fenetres_alarme=3)
    assert actions(trois, [DEGRADEE] * 3) == [[AVIS], [], [ALERTE, RETOUR_ARRIERE]]
    motif = Gardien(fenetres_alarme=2)
    motif.examiner(DEGRADEE, True)
    assert motif.examiner(DEGRADEE, True)[-1] == {
        "action": RETOUR_ARRIERE, "motif": "dégradation mesurée avec étiquettes pendant 2 fenêtres de suite"}


def test_une_derive_forte_avec_un_saut_de_non_concluant_suffit_sans_etiquette():
    g = Gardien(fenetres_alarme=2)
    assert actions(g, [AVEUGLE, AVEUGLE]) == [[AVIS], [ALERTE, RETOUR_ARRIERE]]
    assert Gardien().examiner(AVEUGLE, True) != [] and "dérive forte et saut de « non concluant »" in \
        Gardien(fenetres_alarme=1).examiner(AVEUGLE, True)[-1]["motif"]
    # un saut de « non concluant » sans dérive n'est pas la condition : il ne fait que prévenir
    seul = Gardien(fenetres_alarme=2)
    assert actions(seul, [constat(non_concluant=True)] * 4) == [[AVIS], [], [], []]


def test_une_derive_seule_ne_fait_pas_revenir_en_arriere_mais_demande_un_reentrainement():
    g = Gardien(fenetres_alarme=2, fenetres_derive_persistante=3)
    suite = actions(g, [DERIVE] * 6)
    assert suite == [[AVIS], [ALERTE], [DEMANDE_REENTRAINEMENT], [], [], []]       # une seule demande par épisode
    assert g.etat == ALARME and g.demande_ouverte
    assert RETOUR_ARRIERE not in [a for fenetre in suite for a in fenetre]


def test_sans_version_precedente_l_alarme_ouvre_une_demande_de_reentrainement():
    g = Gardien(fenetres_alarme=2)
    suite = actions(g, [DEGRADEE] * 5, precedent=False)
    assert suite == [[AVIS], [ALERTE, DEMANDE_REENTRAINEMENT], [], [], []]
    assert "sans version précédente" in Gardien(fenetres_alarme=1).examiner(DEGRADEE, False)[-1]["motif"]


def test_si_la_version_precedente_ne_resout_rien_une_demande_de_reentrainement_suit_le_retour_arriere():
    """La dérive aveugle la chaîne : retour arrière, puis, comme l'ancienne version ne voit pas mieux et qu'il n'y a
    plus de version vers laquelle revenir, demande de réentraînement. Jamais un second retour arrière."""
    g = Gardien(fenetres_alarme=2)
    precedent, suite = True, []
    for _ in range(7):
        faites = [a["action"] for a in g.examiner(AVEUGLE, precedent)]
        if RETOUR_ARRIERE in faites:
            precedent = False                               # le registre écarte la version quittée
        suite.append(faites)
    assert suite == [[AVIS], [ALERTE, RETOUR_ARRIERE], [], [DEMANDE_REENTRAINEMENT], [], [], []]
    assert sum(RETOUR_ARRIERE in f for f in suite) == 1 and sum(DEMANDE_REENTRAINEMENT in f for f in suite) == 1


def test_hysteresis_l_alarme_ne_se_leve_qu_apres_plusieurs_fenetres_calmes():
    g = Gardien(fenetres_alarme=2, fenetres_calme=2, fenetres_derive_persistante=9)
    actions(g, [DERIVE, DERIVE])
    assert g.etat == ALARME
    # un simple avertissement, ou une fenêtre calme isolée, ne lève pas l'alarme
    assert actions(g, [constat(avertissement=True), CALME, constat(avertissement=True), CALME]) == [[], [], [], []]
    assert g.etat == ALARME
    assert actions(g, [CALME]) == [[RETOUR_AU_CALME]] and g.etat == NORMAL and not g.demande_ouverte
    # et l'alerte n'est pas répétée à chaque fenêtre tant que l'alarme dure
    h = Gardien(fenetres_alarme=2, fenetres_derive_persistante=9)
    assert actions(h, [DERIVE] * 5) == [[AVIS], [ALERTE], [], [], []]


def test_hysteresis_des_mesures_qui_oscillent_autour_du_seuil_ne_font_pas_osciller_l_etat():
    g = Gardien(fenetres_alarme=2, fenetres_calme=2, fenetres_derive_persistante=9)
    suite = actions(g, [DERIVE, DERIVE, CALME, DERIVE, CALME, DERIVE, CALME, DERIVE, CALME, CALME])
    assert suite == [[AVIS], [ALERTE], [], [], [], [], [], [], [], [RETOUR_AU_CALME]]


def test_le_gel_interdit_les_promotions_automatiques_apres_un_changement_de_version():
    g = Gardien(fenetres_gel=3)
    assert g.promotion_permise()
    g.changement_de_version()
    permises = []
    for _ in range(4):
        permises.append(g.promotion_permise())
        g.examiner(CALME, True)
    assert permises == [False, False, False, True]
    # pas de promotion non plus tant que la ligne n'est pas revenue au calme
    h = Gardien(fenetres_alarme=2, fenetres_calme=2)
    actions(h, [DERIVE, DERIVE, CALME])
    assert h.gel == 0 and not h.promotion_permise()
    actions(h, [CALME])
    assert h.promotion_permise()


def test_un_changement_de_version_remet_les_compteurs_a_zero():
    """Les fenêtres d'avant jugeaient une autre version : elles ne comptent pas contre la nouvelle."""
    g = Gardien(fenetres_alarme=2)
    g.examiner(DEGRADEE, True)
    g.changement_de_version()                               # une promotion entre deux fenêtres d'alarme
    assert g.alarmes == 0 and g.derives == 0
    assert RETOUR_ARRIERE not in [a["action"] for a in g.examiner(DEGRADEE, True)]
    assert RETOUR_ARRIERE in [a["action"] for a in g.examiner(DEGRADEE, True)]
    assert g.gel == g.fenetres_gel and g.alarmes == 0       # le retour arrière est lui aussi un changement de version


def test_pas_d_aller_retour_entre_deux_versions():
    """Vingt fenêtres dégradées de suite : un seul retour arrière, puis une seule demande de réentraînement."""
    g = Gardien(fenetres_alarme=2)
    precedent, faites = True, []
    for _ in range(20):
        fenetre = [a["action"] for a in g.examiner(DEGRADEE, precedent)]
        precedent = precedent and RETOUR_ARRIERE not in fenetre
        faites += fenetre
    assert faites.count(RETOUR_ARRIERE) == 1 and faites.count(DEMANDE_REENTRAINEMENT) == 1
    assert faites.count(ALERTE) == 1


def test_une_version_reentrainee_a_la_demande_peut_etre_promue_pendant_l_alarme():
    g = Gardien(fenetres_alarme=2, fenetres_gel=3)
    assert actions(g, [DEGRADEE, DEGRADEE], precedent=False) == [[AVIS], [ALERTE, DEMANDE_REENTRAINEMENT]]
    assert g.etat == ALARME and g.demande_ouverte
    assert not g.promotion_permise()                        # un challenger ordinaire attend le retour au calme
    assert g.promotion_permise(reponse_a_la_demande=True)   # la version que la demande attend, elle, peut entrer
    g.changement_de_version()                               # elle est promue : le gel commence
    assert not g.promotion_permise(reponse_a_la_demande=True)        # le gel vaut pour tout le monde
    sans_demande = Gardien(fenetres_alarme=2)
    assert actions(sans_demande, [DEGRADEE, DEGRADEE]) == [[AVIS], [ALERTE, RETOUR_ARRIERE]]
    sans_demande.gel = 0
    assert sans_demande.etat == ALARME and not sans_demande.demande_ouverte
    assert not sans_demande.promotion_permise(reponse_a_la_demande=True)   # sans demande ouverte : la règle ordinaire


def test_une_fenetre_de_rodage_n_est_pas_une_fenetre_calme():
    g = Gardien(fenetres_alarme=2, fenetres_calme=2)
    actions(g, [DEGRADEE, DEGRADEE], precedent=False)
    rodage = {**CALME, "rodage": True}
    assert actions(g, [rodage] * 4, precedent=False) == [[], [], [], []] and g.etat == ALARME and g.calmes == 0
    assert actions(g, [CALME, CALME], precedent=False) == [[], [RETOUR_AU_CALME]]
    assert g.etat == NORMAL and not g.demande_ouverte
    # une dégradation mesurée avec étiquettes pendant le rodage compte toujours
    h = Gardien(fenetres_alarme=2)
    degradee_en_rodage = {**DEGRADEE, "rodage": True}
    assert actions(h, [degradee_en_rodage] * 2) == [[AVIS], [ALERTE, RETOUR_ARRIERE]]
