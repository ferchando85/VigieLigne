"""Mesures de dérive : PSI, Kolmogorov-Smirnov, Fisher, et les niveaux qu'on en tire."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.derive import (ALARME, AVERTISSEMENT, BAISSE, HAUSSE, INCONNU, NORMAL, bornes_des_classes,
                               comparer_distribution, comparer_echantillon, comparer_proportion, effectifs, niveau_p,
                               niveau_psi, pire, psi)

NIVEAUX = {"psi_avertissement": 0.10, "psi_alarme": 0.25, "p_avertissement": 0.05, "p_alarme": 0.01}


def test_le_psi_est_nul_sans_changement_et_grandit_avec_l_ecart():
    alea = np.random.default_rng(0)
    reference = alea.normal(100.0, 10.0, 5000)
    bornes = bornes_des_classes(reference)
    assert len(bornes) == 9                                  # dix classes : les déciles de la référence
    repartition = effectifs(reference, bornes)
    assert repartition.sum() == 5000 and repartition.min() >= 499 and repartition.max() <= 501
    assert psi(repartition, repartition) == 0.0
    valeurs = [psi(repartition, effectifs(alea.normal(100.0 + ecart, 10.0, 2000), bornes)) for ecart in (0, 2, 5, 10, 20)]
    assert valeurs[0] < 0.02 and valeurs == sorted(valeurs)     # même loi : presque zéro; plus l'écart est grand, plus il monte
    assert valeurs[-1] > 1.0
    # le PSI ne dépend pas de la taille des échantillons, seulement des parts : deux fois plus de pièces, même indice
    assert abs(psi(repartition, 2 * repartition) - 0.0) < 1e-4


def test_les_niveaux_du_psi_suivent_les_seuils_des_reglages():
    assert niveau_psi(0.0999, NIVEAUX) == NORMAL and niveau_psi(0.10, NIVEAUX) == AVERTISSEMENT
    assert niveau_psi(0.2499, NIVEAUX) == AVERTISSEMENT and niveau_psi(0.25, NIVEAUX) == ALARME
    assert niveau_p(0.05, NIVEAUX) == NORMAL and niveau_p(0.049, NIVEAUX) == AVERTISSEMENT
    assert niveau_p(0.01, NIVEAUX) == AVERTISSEMENT and niveau_p(0.0099, NIVEAUX) == ALARME
    plus_stricts = {**NIVEAUX, "psi_avertissement": 0.5, "psi_alarme": 1.0}
    assert niveau_psi(0.3, plus_stricts) == NORMAL             # les seuils viennent des réglages, pas du module


def test_une_classe_vide_ou_un_signal_repete_ne_cassent_pas_le_psi():
    # un signal qui vaut presque toujours zéro : les déciles se répètent, il reste moins de classes
    reference = [0.0] * 90 + [0.5, 0.6, 0.7, 0.8, 0.9] * 2
    bornes = bornes_des_classes(reference)
    assert len(bornes) < 9 and list(bornes) == sorted(set(bornes))
    repartition = effectifs(reference, bornes)
    assert repartition.sum() == 100
    # la fenêtre tombe toute entière dans une classe que la référence remplit à peine : indice fini, et en alarme
    c = comparer_distribution(repartition, bornes, [0.95] * 40, NIVEAUX)
    assert np.isfinite(c["valeur"]) and c["niveau"] == ALARME and c["mesures"] == 40 and c["methode"] == "psi"
    # limite connue : un signal constant pendant le rodage n'a qu'une borne; une valeur plus basse tombe dans la
    # même classe que la référence, et le PSI ne la voit pas (une valeur plus haute, si)
    constantes = bornes_des_classes([0.9] * 50)
    assert list(constantes) == [0.9]
    assert comparer_distribution(effectifs([0.9] * 50, constantes), constantes, [0.0] * 20, NIVEAUX)["niveau"] == NORMAL
    assert comparer_distribution(effectifs([0.9] * 50, constantes), constantes, [0.95] * 20, NIVEAUX)["niveau"] == ALARME
    # plus aucune mesure du signal (plus aucune pièce suivie) : c'est en soi une alarme
    assert comparer_distribution(repartition, bornes, [], NIVEAUX) == {"methode": "psi", "valeur": None, "mesures": 0,
                                                                       "niveau": ALARME}


def test_kolmogorov_smirnov_tient_compte_de_la_taille_de_l_echantillon():
    alea = np.random.default_rng(1)
    reference = list(alea.normal(0.5, 0.1, 60))
    pareil = comparer_echantillon(reference, reference[:15], NIVEAUX)
    assert pareil["niveau"] == NORMAL and pareil["methode"] == "ks" and pareil["mesures"] == 15
    decale = comparer_echantillon(reference, list(alea.normal(0.9, 0.1, 15)), NIVEAUX)
    assert decale["niveau"] == ALARME and decale["p"] < 0.01 and decale["valeur"] > 0.8
    # le même écart, vu sur une seule pièce, ne suffit pas pour une alarme
    assert comparer_echantillon(reference, [0.9], NIVEAUX)["niveau"] != ALARME
    assert comparer_echantillon(reference, [], NIVEAUX)["niveau"] == ALARME


def test_fisher_ne_s_alarme_que_dans_le_sens_demande():
    # référence : 2 pièces mal jugées sur 50; fenêtre : 8 sur 15
    hausse = comparer_proportion(2, 50, 8, 15, NIVEAUX, sens=HAUSSE)
    assert hausse["niveau"] == ALARME and hausse["sens"] == HAUSSE and hausse["cas"] == 8 and hausse["total"] == 15
    assert hausse["valeur"] == round(8 / 15, 4) and hausse["reference"] == 0.04
    # référence : 20 sur 50; fenêtre : 0 sur 15. C'est une amélioration : pas d'alarme si seule la hausse compte
    baisse = comparer_proportion(20, 50, 0, 15, NIVEAUX, sens=HAUSSE)
    assert baisse["niveau"] == NORMAL and baisse["sens"] == BAISSE and baisse["p"] < 0.01
    assert comparer_proportion(20, 50, 0, 15, NIVEAUX)["niveau"] == ALARME          # sans sens : tout écart compte
    assert comparer_proportion(20, 50, 6, 15, NIVEAUX)["niveau"] == NORMAL           # même proportion
    # un écart qui tient au hasard sur peu de pièces : 1 sur 3 contre 2 sur 50
    assert comparer_proportion(2, 50, 1, 3, NIVEAUX, sens=HAUSSE)["niveau"] == NORMAL


def test_trop_peu_de_pieces_niveau_inconnu_et_jamais_une_alarme():
    peu = comparer_proportion(0, 50, 5, 5, NIVEAUX, sens=HAUSSE, minimum=15)
    assert peu["niveau"] == INCONNU and peu["p"] is None and peu["cas"] == 5
    assert comparer_proportion(0, 0, 5, 5, NIVEAUX)["niveau"] == INCONNU             # pas de référence
    assert comparer_proportion(0, 50, 0, 0, NIVEAUX)["valeur"] is None
    assert pire([INCONNU, INCONNU]) == NORMAL and pire([]) == NORMAL
    assert pire([NORMAL, AVERTISSEMENT, INCONNU]) == AVERTISSEMENT and pire([AVERTISSEMENT, ALARME]) == ALARME
