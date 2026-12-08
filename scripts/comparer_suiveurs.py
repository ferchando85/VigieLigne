"""Compare les suiveurs sur exactement les mêmes détections brutes : le suiveur IoU maison, sa variante qui
compense le mouvement, ByteTrack (Ultralytics) et « aucun suivi » (la détection la plus confiante de chaque image).

  python scripts/comparer_suiveurs.py

Deux questions :
  1. Sur les passages de test tels quels : pièces trouvées, ID en trop, fausses pistes, changements d'identité,
     par condition (lumière, vitesse, objets parasites), et effet sur le verdict final.
  2. Épreuve de cadence : on ne garde qu'une image sur N, ce qui revient à un convoyeur N fois plus rapide
     (ou une caméra N fois plus lente). Où chaque suiveur décroche-t-il? Le seuil reste celui choisi à la cadence
     normale : sur une vraie ligne, personne ne recale le système quand le convoyeur accélère.
Écrit resultats/<découpage>/suiveurs.json. Aucun GPU.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import SUIVEURS, suivre  # noqa: E402
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, RESULTATS  # noqa: E402
from inspection.evaluation import CADENCE, charger_brut, evaluer, metriques_suivi, resume_court  # noqa: E402


def sous_echantillonner(vues, pas):
    """Garde une image sur `pas` dans chaque vue (les numéros d'image restent ceux d'origine)."""
    return [dict(v, images=v["images"][::pas]) for v in vues]


def temps_suiveur(vues, nom, repetitions=3):
    """Temps de calcul du suiveur seul, en microsecondes par image (médiane de quelques répétitions)."""
    images = sum(len(v["images"]) for v in vues)
    durees = []
    for _ in range(repetitions):
        debut = time.perf_counter()
        for v in vues:
            suivre(v["images"], nom)
        durees.append(time.perf_counter() - debut)
    return round(sorted(durees)[len(durees) // 2] / images * 1e6, 1)


def comparer(val, test, pas, chronometrer=True, **base):
    """Les deux questions, sur les vues brutes `val` et `test` : ({suiveur: suivi et verdicts}, {pas: {suiveur: ...}}).
    base : les réglages de la version de la chaîne (chaine.reglages_de_la_version); aucun pour la version 1.
    chronometrer=False : sans le temps de calcul du suiveur, qui change d'une exécution à l'autre."""
    suiveurs, cadence, seuils = {}, {}, {}
    for nom in SUIVEURS:
        r = evaluer(val, test, suiveur=nom, **base)
        seuils[nom] = r["seuil"]["seuil"]
        suiveurs[nom] = {"suivi": metriques_suivi(test, r["details_test"]), "verdicts": resume_court(r)}
        if chronometrer:
            suiveurs[nom]["microsecondes_par_image"] = temps_suiveur(test, nom)
    for n in pas:
        vues_val, vues_test = sous_echantillonner(val, n), sous_echantillonner(test, n)
        cadence[str(n)] = {}
        for nom in SUIVEURS:
            # le nombre minimal d'images suivies diminue avec la cadence, sinon tout deviendrait non concluant
            min_images = max(2, 5 // n)
            r = evaluer(vues_val, vues_test, suiveur=nom, min_images=min_images, seuil=seuils[nom], **base)
            cadence[str(n)][nom] = {"images_par_seconde": round(CADENCE / n, 2), "min_images": min_images,
                                    "suivi": metriques_suivi(vues_test, r["details_test"])["ensemble"],
                                    "verdicts": resume_court(r)}
    return suiveurs, cadence


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--suffixe", default="")
    ap.add_argument("--pas", type=int, nargs="+", default=[1, 2, 3, 4, 6], help="épreuve de cadence : 1 image sur N")
    a = ap.parse_args()

    val, test = charger_brut(a.decoupage, "val", a.suffixe), charger_brut(a.decoupage, "test", a.suffixe)
    suiveurs, cadence = comparer(val["vues"], test["vues"], a.pas)
    rapport = {"decoupage": a.decoupage, "brut": test["meta"], "suiveurs": suiveurs, "cadence": cadence}
    sortie = RESULTATS / a.decoupage / f"suiveurs{a.suffixe}.json"
    sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))

    print(f"{'suiveur':15} {'trouvées':>9} {'ID en trop':>10} {'fausses':>8} {'chgt ID':>8} {'couverture':>10} {'µs/image':>9}")
    for nom, m in rapport["suiveurs"].items():
        s = m["suivi"]["ensemble"]
        print(f"{nom:15} {s['pieces_trouvees']:>4}/{s['vues']:<4} {s['id_en_trop']:>10} {s['fausses_pistes']:>8} "
              f"{s['changements_id']:>8} {s['couverture_images']:>10} {m['microsecondes_par_image']:>9}")
    print("Épreuve de cadence (1 image sur N) : pièces trouvées / ID en trop / NOK détectées / non concluantes")
    for pas, par_suiveur in rapport["cadence"].items():
        print(f"  N={pas} : " + "; ".join(
            f"{nom} {m['suivi']['pieces_trouvees']}/{m['suivi']['vues']} / {m['suivi']['id_en_trop']} / "
            f"{m['verdicts']['nok_detectees']}/{m['verdicts']['nok']} / "
            f"{m['verdicts']['nok_non_concluantes'] + m['verdicts']['ok_non_concluantes']}"
            for nom, m in par_suiveur.items()))
    print(f"-> {sortie}")


if __name__ == "__main__":
    main()
