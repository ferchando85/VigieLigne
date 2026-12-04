"""Mesures de dérive : comparer une fenêtre de production à une référence fixe, et en tirer un niveau.

Trois comparaisons, selon ce qu'on compare :
  - une distribution riche (une valeur par image, des centaines par fenêtre) : indice de stabilité de population
    (PSI), sur des classes bornées par les quantiles de la référence;
  - un petit échantillon (une valeur par pièce, une quinzaine par fenêtre) : test de Kolmogorov-Smirnov à deux
    échantillons, qui tient compte de la taille de l'échantillon;
  - une proportion (pièces NOK, pièces non concluantes, pièces mal jugées) : test exact de Fisher entre les
    comptes de la référence et ceux de la fenêtre.
Chaque comparaison renvoie un niveau : normal, avertissement ou alarme. Les seuils viennent des réglages
(configs/cycle_mlops.toml), jamais d'ici.
"""
import numpy as np

NORMAL, AVERTISSEMENT, ALARME, INCONNU = "normal", "avertissement", "alarme", "inconnu"
GRAVITE = {INCONNU: 0, NORMAL: 0, AVERTISSEMENT: 1, ALARME: 2}
HAUSSE, BAISSE, STABLE = "hausse", "baisse", "stable"


def pire(niveaux):
    """Le niveau le plus grave d'une liste (« normal » si elle est vide ou si rien n'a pu être mesuré)."""
    grave = max(niveaux, key=GRAVITE.get, default=NORMAL)
    return NORMAL if grave == INCONNU else grave


def bornes_des_classes(reference, classes=10):
    """Bornes intérieures des classes du PSI : les quantiles de la référence. Un signal qui prend souvent la même
    valeur (une confiance nulle, par exemple) donne des quantiles répétés : ils sont fusionnés, et il y a moins de
    classes."""
    return np.unique(np.quantile(np.asarray(reference, dtype=float), np.linspace(0, 1, classes + 1)[1:-1]))


def effectifs(valeurs, bornes):
    """Nombre de valeurs par classe; la classe i contient les valeurs v telles que bornes[i-1] < v <= bornes[i]."""
    return np.bincount(np.searchsorted(bornes, np.asarray(valeurs, dtype=float), side="left"), minlength=len(bornes) + 1)


def psi(effectifs_reference, effectifs_fenetre):
    """Indice de stabilité de population : somme sur les classes de (q - p) x ln(q / p), où p et q sont les parts de
    la référence et de la fenêtre. Zéro si les deux répartitions sont identiques. Une demi-pièce est ajoutée à
    chaque classe : une classe vide ne donne donc pas un indice infini."""
    p = (effectifs_reference + 0.5) / (effectifs_reference.sum() + 0.5 * len(effectifs_reference))
    q = (effectifs_fenetre + 0.5) / (effectifs_fenetre.sum() + 0.5 * len(effectifs_fenetre))
    return float(np.sum((q - p) * np.log(q / p)))


def niveau_psi(valeur, niveaux):
    if valeur >= niveaux["psi_alarme"]:
        return ALARME
    return AVERTISSEMENT if valeur >= niveaux["psi_avertissement"] else NORMAL


def niveau_p(p, niveaux):
    """Niveau d'un test : alarme si le hasard seul explique l'écart moins d'une fois sur 100, etc."""
    if p < niveaux["p_alarme"]:
        return ALARME
    return AVERTISSEMENT if p < niveaux["p_avertissement"] else NORMAL


def arrondir_p(p):
    """Six chiffres significatifs : assez pour lire le test, et le fichier de mesures ne dépend plus du dernier
    chiffre que deux machines calculent différemment. Le niveau, lui, est jugé sur la valeur non arrondie."""
    return float(f"{p:.6g}")


def comparer_distribution(effectifs_reference, bornes, fenetre, niveaux):
    """PSI entre la référence (déjà répartie en classes) et les valeurs d'une fenêtre."""
    if len(fenetre) == 0:                  # plus aucune mesure de ce signal : c'est en soi un changement net
        return {"methode": "psi", "valeur": None, "mesures": 0, "niveau": ALARME}
    valeur = psi(effectifs_reference, effectifs(fenetre, bornes))
    return {"methode": "psi", "valeur": round(valeur, 4), "mesures": len(fenetre), "niveau": niveau_psi(valeur, niveaux)}


def comparer_echantillon(reference, fenetre, niveaux):
    """Test de Kolmogorov-Smirnov à deux échantillons : `valeur` est le plus grand écart entre les deux fonctions
    de répartition, `p` la probabilité d'un écart au moins aussi grand sans dérive."""
    if len(fenetre) == 0:
        return {"methode": "ks", "valeur": None, "p": None, "mesures": 0, "niveau": ALARME}
    from scipy.stats import ks_2samp
    test = ks_2samp(reference, fenetre)
    return {"methode": "ks", "valeur": round(float(test.statistic), 4), "p": arrondir_p(test.pvalue), "mesures": len(fenetre),
            "niveau": niveau_p(test.pvalue, niveaux)}


def comparer_proportion(cas_reference, total_reference, cas_fenetre, total_fenetre, niveaux, sens=None, minimum=1):
    """Test exact de Fisher entre deux proportions. sens=« hausse » ou « baisse » : seul un écart dans ce sens
    compte (une amélioration n'est pas une alarme). Sous `minimum` pièces dans la fenêtre : niveau inconnu."""
    sortie = {"methode": "fisher", "cas": cas_fenetre, "total": total_fenetre,
              "valeur": round(cas_fenetre / total_fenetre, 4) if total_fenetre else None,
              "reference": round(cas_reference / total_reference, 4) if total_reference else None}
    if total_fenetre < minimum or not total_reference:
        return {**sortie, "p": None, "sens": None, "niveau": INCONNU}
    from scipy.stats import fisher_exact
    p = float(fisher_exact([[cas_reference, total_reference - cas_reference],
                            [cas_fenetre, total_fenetre - cas_fenetre]]).pvalue)
    ecart = cas_fenetre / total_fenetre - cas_reference / total_reference
    observe = HAUSSE if ecart > 0 else BAISSE if ecart < 0 else STABLE
    niveau = niveau_p(p, niveaux) if sens in (None, observe) else NORMAL
    return {**sortie, "p": arrondir_p(p), "sens": observe, "niveau": niveau}
