"""Réunit les 4 plis officiels de ConveyorAD (supervised_all_fold0 à fold3) en un seul bilan.

  python scripts/agreger_plis.py

Dans le découpage de base, 3 des 5 passages conformes du test viennent de connecteurs déjà vus à l'entraînement
ou à la validation. Les plis corrigent cela : chaque connecteur conforme est testé une fois, par un modèle qui ne
l'a jamais vu. Le côté défectueux est le même dans les 4 plis : les mêmes passages défectueux sont donc jugés par
4 modèles entraînés séparément, ce qui montre la stabilité d'un entraînement à l'autre.
Lit resultats/<pli>/evaluation.json et écrit resultats/plis.json. Aucun GPU.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, RESULTATS  # noqa: E402
from inspection.metriques import intervalle_wilson  # noqa: E402
from inspection.passage import NOK, NON_CONCLUANT, OK  # noqa: E402

PLIS = [f"{DECOUPAGE_PAR_DEFAUT}_fold{i}" for i in range(4)]


def main():
    plis, ok, nok = {}, [], {}
    for nom in PLIS:
        fichier = RESULTATS / nom / "evaluation.json"
        if not fichier.exists():
            sys.exit(f"{fichier} manque : lancer d'abord « python reproduire.py --plis --jusqua evaluer »")
        r = json.loads(fichier.read_text())
        t = r["test"]
        plis[nom] = {"seuil": r["seuil"]["seuil"], "validation": {"nok": r["seuil"]["passages_nok"],
                                                                 "ok": r["seuil"]["passages_ok"]},
                     "nok": t["nok"], "nok_detectees": t["matrice_confusion"][NOK][NOK],
                     "nok_acceptees": t["pieces_defectueuses_acceptees"],
                     "nok_non_concluantes": t["matrice_confusion"][NOK][NON_CONCLUANT],
                     "ok": t["ok"], "ok_acceptees": t["matrice_confusion"][OK][OK],
                     "ok_rejetees": t["bonnes_pieces_rejetees"],
                     "ok_non_concluantes": t["matrice_confusion"][OK][NON_CONCLUANT],
                     "auroc": t["auroc"], "par_type_de_defaut": r["test_par_type_de_defaut"],
                     "suivi": {c: r["suivi"]["ensemble"][c] for c in ("vues", "pieces_trouvees", "id_en_trop",
                                                                     "fausses_pistes")}}
        for ligne in r["passages_test"]:
            if ligne["verite"] == OK:
                ok.append({"pli": nom, "cle": ligne["cle"], "verdict": ligne["verdict"], "score": ligne["score"],
                           "condition": ligne["condition"]})
            else:
                nok.setdefault(ligne["cle"], {"types_defaut": ligne["types_defaut"], "condition": ligne["condition"],
                                              "verdicts": {}})["verdicts"][nom] = ligne["verdict"]
    assert len({p["cle"] for p in ok}) == len(ok), "un passage conforme est testé dans deux plis"
    assert all(len(p["verdicts"]) == len(PLIS) for p in nok.values()), "le côté défectueux diffère d'un pli à l'autre"

    def compte(verdict):
        return sum(1 for p in ok if p["verdict"] == verdict)

    detections = [p["nok_detectees"] for p in plis.values()]
    par_type = {}
    for p in nok.values():
        cle = "+".join(p["types_defaut"]) or "sans_annotation"
        c = par_type.setdefault(cle, {"passages": 0, "detectes_par_les_4": 0, "detectes_par_aucun": 0,
                                      "detections_par_pli": [0] * len(PLIS)})
        trouves = [p["verdicts"][nom] == NOK for nom in PLIS]
        c["passages"] += 1
        c["detectes_par_les_4"] += all(trouves)
        c["detectes_par_aucun"] += not any(trouves)
        c["detections_par_pli"] = [n + t for n, t in zip(c["detections_par_pli"], trouves)]
    bilan = {
        "plis": plis,
        "pieces_conformes": {
            "note": "chaque passage conforme est jugé une seule fois, par un modèle qui n'a jamais vu son connecteur",
            "passages": len(ok), "acceptees": compte(OK), "rejetees": compte(NOK),
            "non_concluantes": compte(NON_CONCLUANT),
            "taux_de_rejet": round(compte(NOK) / len(ok), 4) if ok else None,
            "taux_de_rejet_ic95": intervalle_wilson(compte(NOK), len(ok)), "detail": ok},
        "pieces_defectueuses": {
            "note": "les mêmes passages défectueux sont jugés par les 4 modèles (entraînements indépendants)",
            "passages": len(nok), "detectees_par_pli": detections,
            "detectees_min": min(detections), "detectees_max": max(detections),
            "detectees_moyenne": round(sum(detections) / len(detections), 2),
            "detectees_par_les_4_modeles": sum(all(v == NOK for v in p["verdicts"].values()) for p in nok.values()),
            "detectees_par_aucun_modele": sum(all(v != NOK for v in p["verdicts"].values()) for p in nok.values()),
            "par_type_de_defaut": par_type, "detail": nok},
    }
    sortie = RESULTATS / "plis.json"
    sortie.write_text(json.dumps(bilan, indent=1, ensure_ascii=False))
    c, d = bilan["pieces_conformes"], bilan["pieces_defectueuses"]
    print(f"Pièces conformes (connecteur jamais vu) : {c['acceptees']} acceptées, {c['rejetees']} rejetées, "
          f"{c['non_concluantes']} non concluantes sur {c['passages']}")
    print(f"Pièces défectueuses : {d['detectees_par_pli']} détectées sur {d['passages']} selon le pli; "
          f"{d['detectees_par_les_4_modeles']} par les 4 modèles, {d['detectees_par_aucun_modele']} par aucun")
    print(f"-> {sortie}")


if __name__ == "__main__":
    main()
