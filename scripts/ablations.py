"""Ablations : ce que rapporte chaque choix de conception, mesuré sur les mêmes détections brutes.

  python scripts/ablations.py

Pour chaque variante, le seuil est rechoisi sur la validation (même règle), puis appliqué au test :
  caméras       : chaque caméra seule, chaque paire, les trois;
  vote          : image la plus suspecte, moyenne des 3 ou des 5 plus suspectes, moyenne de toutes, dernière image;
  fusion        : maximum ou moyenne des caméras;
  durée minimale: nombre d'images suivies exigé pour qu'une vue soit concluante;
  bords         : ignorer ou non les images où la pièce touche le bord;
  position      : garder ou non seulement les défauts dont le centre est dans la boîte de la pièce;
  suivi         : avec ou sans suiveur;
  étapes        : deux étapes (pièce puis défaut sur le recadrage) ou un seul détecteur sur l'image complète,
                  si resultats/<découpage>/brut/*_direct.json.gz existe (scripts/inferer_passages.py --mode direct);
  classes       : défauts typés (chaîne principale) ou une seule classe « defaut », si
                  resultats/<découpage>/brut/*_une_classe.json.gz existe.
Écrit resultats/<découpage>/ablations.json. Aucun GPU.
"""
import argparse
import itertools
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import scores_par_passage  # noqa: E402
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, RESULTATS, SUFFIXE_UNE_CLASSE  # noqa: E402
from inspection.evaluation import charger_brut, evaluer, evaluer_scores, resume_court, verite_passages  # noqa: E402

VOTES = {
    "image la plus suspecte (k=1)": lambda c: max(c),
    "moyenne des 3 plus suspectes (k=3)": lambda c: sum(sorted(c, reverse=True)[:3]) / 3,
    "moyenne des 5 plus suspectes (k=5)": lambda c: sum(sorted(c, reverse=True)[:5]) / 5,
    "moyenne de toutes les images": lambda c: sum(c) / len(c),
    "médiane de toutes les images": lambda c: statistics.median(c),
    "dernière image suivie seulement": lambda c: c[-1],
}


def scores_avec_vote(vues, vote, min_images=5, **options):
    """{clé: {caméra: score}} avec une autre règle de vote sur les confiances par image de la piste principale."""
    _, details = scores_par_passage(vues, min_images=min_images, **options)
    scores = {}
    for (cle, camera), d in details.items():
        scores.setdefault(cle, {})[camera] = vote(d["confiances"]) if len(d["confiances"]) >= min_images else None
    return scores


def scores_directs(vues, k=3, min_images=5):
    """Détecteur direct (sans étape 1, donc sans suivi) : top-k des confiances de défaut sur toutes les images."""
    scores = {}
    for v in vues:
        confiances = [max((d["conf"] for d in img.get("defauts_directs", [])), default=0.0) for img in v["images"]]
        note = sum(sorted(confiances, reverse=True)[:k]) / k if len(confiances) >= min_images else None
        scores.setdefault(v["cle"], {})[v["camera"]] = note
    return scores


def construire_groupes(val, test, charger, **base):
    """Les variantes, groupe par groupe : chacune change UN réglage et rechoisit son seuil sur la validation.

    val, test : vues brutes de la chaîne. charger(partition, suffixe) : les vues brutes d'un autre détecteur
    (FileNotFoundError s'il n'a pas été mesuré). base : les réglages de la version de la chaîne dont partent les
    variantes (chaine.reglages_de_la_version); aucun pour la version 1. La référence de chaque groupe est cette
    version."""
    verite_val, verite_test = verite_passages(val), verite_passages(test)
    cameras = sorted({v["camera"] for v in test})
    groupes = {}

    def juger(vues_val=val, vues_test=test, **variante):
        return evaluer(vues_val, vues_test, **{**base, **variante})

    def ajouter(groupe, variante, resultat, reference=False):
        groupes.setdefault(groupe, []).append(dict(variante=variante, reference=reference, **resume_court(resultat)))

    for n in range(1, len(cameras) + 1):
        for choix in itertools.combinations(cameras, n):
            ajouter("cameras", " + ".join(choix), juger(cameras=list(choix)), n == len(cameras))
    for nom, vote in VOTES.items():
        r = evaluer_scores(scores_avec_vote(val, vote, **base), verite_val, scores_avec_vote(test, vote, **base),
                           verite_test)
        ajouter("vote", nom, r, "k=3" in nom)
    for regle in ("max", "moyenne"):
        ajouter("fusion", f"{'maximum' if regle == 'max' else regle} des caméras", juger(regle=regle), regle == "max")
    for n in (1, 5, 10, 15):
        ajouter("duree_minimale", f"au moins {n} image{'s' if n > 1 else ''} suivie{'s' if n > 1 else ''}",
                juger(min_images=n), n == 5)
    ajouter("bords", "toutes les images suivies", juger(), True)
    ajouter("bords", "sans les images où la pièce touche le bord", juger(ignorer_pieces_coupees=True))
    # la règle de la version 2 : la référence est celle des deux lignes que la version de départ applique
    for regle, nom in ((False, "tous les défauts du recadrage"), (True, "seulement les défauts dans la boîte de la pièce")):
        ajouter("position", nom, juger(dans_la_piece=regle), regle == bool(base.get("dans_la_piece")))
    ajouter("suivi", "suiveur IoU", juger(suiveur="iou"), True)
    ajouter("suivi", "sans suivi (détection la plus confiante)", juger(suiveur="aucun"))

    ajouter("etapes", "deux étapes : pièce, puis défaut sur le recadrage", juger(), True)
    try:                                        # sans étape 1, pas de boîte de pièce : aucun réglage de `base` ne s'y applique
        val_d, test_d = charger("val", "_direct"), charger("test", "_direct")
        ajouter("etapes", "une étape : défaut sur l'image complète à 1280 px",
                evaluer_scores(scores_directs(val_d), verite_val, scores_directs(test_d), verite_test))
    except FileNotFoundError:
        groupes["etapes"].append({"variante": "une étape : défaut sur l'image complète à 1280 px", "a_mesurer": True})

    ajouter("classes", "défauts typés (fente brisée, vis manquante, marque d'encre)", juger(), True)
    try:
        ajouter("classes", "une seule classe « defaut »",
                juger(charger("val", SUFFIXE_UNE_CLASSE), charger("test", SUFFIXE_UNE_CLASSE)))
    except FileNotFoundError:
        groupes["classes"].append({"variante": "une seule classe « defaut »", "a_mesurer": True})
    return groupes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--suffixe", default="")
    a = ap.parse_args()

    val, test = charger_brut(a.decoupage, "val", a.suffixe)["vues"], charger_brut(a.decoupage, "test", a.suffixe)["vues"]
    groupes = construire_groupes(val, test, lambda partition, suffixe: charger_brut(a.decoupage, partition, suffixe)["vues"])

    sortie = RESULTATS / a.decoupage / f"ablations{a.suffixe}.json"
    sortie.write_text(json.dumps({"decoupage": a.decoupage, "suffixe": a.suffixe,
                                  "date": time.strftime("%Y-%m-%d %H:%M"), "groupes": groupes,
                                  "note": "seuil rechoisi sur la validation pour chaque variante; "
                                          "comptes sur le test"}, indent=1, ensure_ascii=False))
    for groupe, variantes in groupes.items():
        print(groupe)
        for v in variantes:
            if v.get("a_mesurer"):
                print(f"   {v['variante']:52} à mesurer")
                continue
            print(f" {'*' if v['reference'] else ' '} {v['variante']:52} seuil {v['seuil']:.3f}  NOK acceptées {v['nok_acceptees']}/{v['nok']}"
                  f"  OK rejetées {v['ok_rejetees']}/{v['ok']}  non concl. {v['nok_non_concluantes'] + v['ok_non_concluantes']}  AUROC {v['auroc']}")
    print(f"-> {sortie}")


if __name__ == "__main__":
    main()
