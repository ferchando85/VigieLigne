"""Inférence d'une version de la chaîne pour le cycle MLOps : la validation, puis le flux de vigilance.

  python scripts/inferer_derive.py --version publiee                       # validation, test d'origine, test perturbé
  python scripts/inferer_derive.py --version ecourtee --variantes origine  # le challenger : sans perturbation

Les versions (quels poids pour l'étape 1 et l'étape 2) et les perturbations sont décrites dans
configs/cycle_mlops.toml. Pour chaque image, le script enregistre les détections brutes, les temps de la chaîne et
trois statistiques de l'image (luminosité, contraste, netteté), dans
resultats/<découpage>/cycle/brut/<version>_{val,flux}.json.gz :
  - val  : les passages de validation, tels quels; la porte de qualité compare les versions sur ces passages;
  - flux : les passages de test tels quels (variante « origine », qui contient les conditions non nominales de
           ConveyorAD), puis les passages de test NOMINAUX sous chaque perturbation synthétique déclarée.
La perturbation est appliquée avant la chaîne et n'entre pas dans les temps mesurés. Il faut le jeu de données et
les poids; tout ce qui suit (scripts/cycle_mlops.py) se refait ensuite sans GPU, à partir de ces fichiers.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import ChaineInspection  # noqa: E402
from inspection.chemins import (DECOUPAGE_PAR_DEFAUT, DONNEES_BRUTES, POIDS, RESULTATS, appareil_auto,  # noqa: E402
                                fichier_decoupage, nom_appareil, versions)
from inspection.conveyorad import charger_decoupage, iterer_vues  # noqa: E402
from inspection.cycle import DOSSIER_CYCLE, charger_reglages  # noqa: E402
from inspection.perturbations import ORIGINE, appliquer, statistiques_image  # noqa: E402
from inspection.registre import commit_actuel  # noqa: E402

CONDITION_NOMINALE = "nominal"


def inferer(chaine, racine, cles, variante, parametres):
    """Les vues des passages `cles` sous une variante : détections brutes, temps et statistiques de chaque image."""
    vues = []
    for v in iterer_vues(racine, cles):
        images = []
        for img in v.images:
            pixels = appliquer(variante, cv2.imread(str(img.image)), parametres, v.camera, graine=img.numero)
            resultat = chaine.traiter(pixels)
            images.append({"n": img.numero, "detections": resultat["detections"], "ms": resultat["ms"],
                           "stats": statistiques_image(pixels)})
        vues.append({"cle": v.cle_passage, "variante": variante, "etiquette": v.etiquette, "camera": v.camera,
                     "condition": v.condition, "piece": v.piece, "types_defaut": v.types_defaut(), "images": images})
        print(f"{variante} {v.cle_passage} {v.camera} {v.etiquette} : {len(images)} images", flush=True)
    return vues


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="nom d'une version décrite dans configs/cycle_mlops.toml")
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--variantes", nargs="+", help="variantes du flux (défaut : origine et toutes les perturbations)")
    ap.add_argument("--appareil", default="auto")
    a = ap.parse_args()

    reglages = charger_reglages()
    version, perturbations = reglages["versions"][a.version], reglages["perturbations"]
    variantes = a.variantes or [ORIGINE, *perturbations]
    appareil = appareil_auto(a.appareil)
    poids = {etape: POIDS / a.decoupage / f"{version[etape]}.pt" for etape in ("etape1", "etape2")}
    chaine = ChaineInspection(poids["etape1"], poids["etape2"], appareil)
    partitions, meta = charger_decoupage(fichier_decoupage(a.decoupage))
    nominaux = [cle for cle in partitions["test"] if cle.split("/")[2] == CONDITION_NOMINALE]
    entete = {"decoupage": meta["name"], "version": a.version, "description": version["description"],
              "poids": {etape: p.name for etape, p in poids.items()}, "appareil": nom_appareil(appareil),
              "tailles": {"etape1": chaine.taille1, "etape2": chaine.taille2, "echelle_recadrage": chaine.echelle},
              "noms_defaut": chaine.noms_defaut, "versions": versions(), "code": commit_actuel(),
              "note": "temps en ms par image : étape 1, recadrage, étape 2 (lot de 1), perturbation exclue"}
    dossier = RESULTATS / a.decoupage / DOSSIER_CYCLE / "brut"
    dossier.mkdir(parents=True, exist_ok=True)

    lots = {"val": [(ORIGINE, partitions["val"])],
            "flux": [(v, partitions["test"] if v == ORIGINE else nominaux) for v in variantes]}
    for nom, groupes in lots.items():
        vues = [vue for variante, cles in groupes for vue in inferer(chaine, a.racine, cles, variante,
                                                                    perturbations.get(variante, {}))]
        contenu = {"meta": {**entete, "lot": nom, "variantes": [v for v, _ in groupes],
                            "perturbations": {v: perturbations[v] for v, _ in groupes if v in perturbations},
                            "date": time.strftime("%Y-%m-%d %H:%M")}, "vues": vues}
        sortie = dossier / f"{a.version}_{nom}.json.gz"
        with gzip.open(sortie, "wt", encoding="utf-8") as f:
            json.dump(contenu, f, ensure_ascii=False, separators=(",", ":"))
        print(f"{len(vues)} vues -> {sortie}")


if __name__ == "__main__":
    main()
