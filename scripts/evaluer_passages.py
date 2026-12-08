"""Du brut aux verdicts : choisit le seuil sur la validation, juge chaque pièce du test, écrit toutes les mesures.

  python scripts/evaluer_passages.py                       # découpage par défaut
  python scripts/evaluer_passages.py --decoupage supervised_all_fold0

Lit resultats/<découpage>/brut/{val,test}.json.gz (scripts/inferer_passages.py) et écrit
resultats/<découpage>/evaluation.json : seuil, matrice de confusion par pièce, pièces défectueuses acceptées,
détail par condition, par pièce physique et par type de défaut, niveaux vue et image, suivi.
La latence n'est pas ici : elle se mesure à part, machine au repos (scripts/mesurer_latence.py).
Aucun GPU : on peut changer le suiveur ou la règle de vote et relancer en quelques secondes.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import SUIVEURS  # noqa: E402
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, RESULTATS  # noqa: E402
from inspection.conveyorad import NOMS_DEFAUT  # noqa: E402
from inspection.evaluation import (charger_brut, courbe_seuil, evaluer, lignes_passages,  # noqa: E402
                                   matrice_par_type, metriques_images, metriques_suivi, metriques_vues, ventiler)

NOMS_MODELE = {"broken_terminal_slot": "fente_brisee", "missing_screw": "vis_manquante", "ink_mark": "marque_encre"}
assert list(NOMS_MODELE) == NOMS_DEFAUT


def construire_rapport(decoupage, val, test, suiveur="iou", k=3, min_images=5, regle="max", **options):
    """val, test : fichiers bruts chargés ({"meta": ..., "vues": [...]}). Renvoie (rapport complet, seuil).
    options : les réglages d'une autre version de la chaîne que la première (chaine.reglages_de_la_version); le
    rapport les note alors dans ses réglages, et celui de la version 1 reste tel qu'il a été publié."""
    noms_defaut = test["meta"].get("noms_defaut") or ["defaut"]
    r = evaluer(val["vues"], test["vues"], regle=regle, suiveur=suiveur, k=k, min_images=min_images, **options)
    seuil = r["seuil"]["seuil"]
    lignes_test = lignes_passages(test["vues"], r["verdicts_test"], r["scores_test"], r["details_test"], noms_defaut)
    lignes_val = lignes_passages(val["vues"], r["verdicts_val"], r["scores_val"], r["details_val"], noms_defaut)
    return {
        "decoupage": decoupage,
        "brut": test["meta"],
        "reglages": {"suiveur": suiveur, "k": k, "min_images": min_images, "regle_fusion": regle,
                     "cameras": r["cameras"], **options, "note": "réglages fixés avant de regarder le test"},
        "seuil": {c: (round(v, 4) if isinstance(v, float) else v) for c, v in r["seuil"].items()},
        "validation": r["validation"],
        "test": r["test"],
        "test_par_condition": ventiler(lignes_test, "condition"),
        "test_par_piece_physique": ventiler(lignes_test, "groupe"),
        "test_par_type_de_defaut": ventiler(lignes_test, "types_defaut"),
        "matrice_par_type": matrice_par_type(lignes_test, noms_defaut, NOMS_MODELE),
        "vues": metriques_vues(test["vues"], r["details_test"], seuil),
        "images": metriques_images(test["vues"], r["details_test"], seuil),
        "suivi": metriques_suivi(test["vues"], r["details_test"]),
        "courbe_seuil_test": courbe_seuil(lignes_test),
        "passages_validation": lignes_val,
        "passages_test": lignes_test,
    }, seuil


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--suffixe", default="", help="suffixe des fichiers bruts et du fichier de sortie (ex. _type)")
    ap.add_argument("--suiveur", choices=SUIVEURS, default="iou")
    ap.add_argument("--k", type=int, default=3, help="nombre d'images les plus suspectes moyennées par vue")
    ap.add_argument("--min-images", type=int, default=5, help="images suivies minimales pour qu'une vue soit concluante")
    ap.add_argument("--regle", choices=["max", "moyenne"], default="max", help="fusion des caméras")
    a = ap.parse_args()

    val, test = charger_brut(a.decoupage, "val", a.suffixe), charger_brut(a.decoupage, "test", a.suffixe)
    rapport, seuil = construire_rapport(a.decoupage, val, test, a.suiveur, a.k, a.min_images, a.regle)
    sortie = RESULTATS / a.decoupage / f"evaluation{a.suffixe}.json"
    sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))

    t = rapport["test"]
    print(f"Découpage {a.decoupage}{a.suffixe} : seuil {seuil:.3f} choisi sur la validation "
          f"({rapport['seuil'].get('passages_nok')} NOK, {rapport['seuil'].get('passages_ok')} OK)")
    print(f"Test : {t['passages']} passages ({t['nok']} NOK, {t['ok']} OK)")
    for reel, ligne in t["matrice_confusion"].items():
        print(f"  vérité {reel:3} -> " + ", ".join(f"{v} : {n}" for v, n in ligne.items()))
    print(f"  pièces défectueuses acceptées : {t['pieces_defectueuses_acceptees']} sur {t['nok']}; "
          f"bonnes pièces rejetées : {t['bonnes_pieces_rejetees']} sur {t['ok']}; "
          f"non concluantes : {t['non_concluantes']}; AUROC {t['auroc']} {t['auroc_ic95']}")
    for titre, cle in (("condition", "test_par_condition"), ("pièce physique", "test_par_piece_physique"),
                       ("type de défaut", "test_par_type_de_defaut")):
        print(f"  par {titre} :")
        for nom, c in rapport[cle].items():
            print(f"    {nom:28} NOK détectées {c['nok_detectees']}/{c['nok']}, OK rejetées {c['ok_rejetees']}/{c['ok']}")
    s = rapport["suivi"]["ensemble"]
    print(f"  suivi : {s['pieces_trouvees']}/{s['vues']} pièces trouvées, {s['id_en_trop']} ID en trop, "
          f"{s['fausses_pistes']} fausses pistes, couverture {s['couverture_images']}")
    print(f"-> {sortie}")


if __name__ == "__main__":
    main()
