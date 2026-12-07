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

Second scénario (configs/cycle_reentrainement.toml) : chaque version nomme le découpage qui l'a entraînée.

  python scripts/inferer_derive.py --scenario reentrainement --version depart
  python scripts/inferer_derive.py --scenario reentrainement --version reentrainee --revalider depart

  - val  : la validation du découpage de la version;
  - flux : les passages de test, plus les passages encore retenus dans ce découpage (« arrivee »), que la version
           n'a donc pas vus à l'entraînement. Aucune perturbation.
  - --revalider <champion> : dans la même exécution, le champion est remesuré sur la validation de la version
           (fichier <champion>_val_<version>.json.gz) : la porte de qualité compare les deux versions sur les mêmes
           passages, avec des latences prises sur la même machine au même moment.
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
from inspection.arrivee import passages_arrives  # noqa: E402
from inspection.cycle import CONDITION_NOMINALE, SCENARIOS, charger_reglages, dossier_du_scenario  # noqa: E402
from inspection.perturbations import ORIGINE, appliquer, statistiques_image  # noqa: E402
from inspection.registre import commit_actuel  # noqa: E402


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


def ecrire_lot(dossier, version, lot, entete, groupes, vues, perturbations=None):
    """Écrit <dossier>/<version>_<lot>.json.gz : l'en-tête de l'exécution, puis les vues inférées."""
    contenu = {"meta": {**entete, "lot": lot, "variantes": [v for v, _ in groupes],
                        "perturbations": {v: perturbations[v] for v, _ in groupes if v in (perturbations or {})},
                        "date": time.strftime("%Y-%m-%d %H:%M")}, "vues": vues}
    sortie = dossier / f"{version}_{lot}.json.gz"
    with gzip.open(sortie, "wt", encoding="utf-8") as f:
        json.dump(contenu, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(vues)} vues -> {sortie}")
    return sortie


def charger_chaine(reglages, nom, decoupage, appareil):
    """La chaîne d'une version et l'en-tête de ses fichiers. Une version du second scénario nomme son découpage :
    ses poids sont dans poids/<ce découpage>/."""
    version = reglages["versions"][nom]
    dossier_poids = POIDS / version.get("decoupage", decoupage)
    poids = {etape: dossier_poids / f"{version[etape]}.pt" for etape in ("etape1", "etape2")}
    chaine = ChaineInspection(poids["etape1"], poids["etape2"], appareil)
    entete = {"version": nom, "description": version["description"],
              "poids": {etape: p.name for etape, p in poids.items()}, "appareil": nom_appareil(appareil),
              "tailles": {"etape1": chaine.taille1, "etape2": chaine.taille2, "echelle_recadrage": chaine.echelle},
              "noms_defaut": chaine.noms_defaut, "versions": versions(), "code": commit_actuel(),
              "note": "temps en ms par image : étape 1, recadrage, étape 2 (lot de 1), perturbation exclue"}
    if version.get("decoupage"):
        entete["decoupage_d_entrainement"] = version["decoupage"]
    return chaine, entete


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="nom d'une version décrite dans le fichier du scénario")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="mlops",
                    help="« mlops » : configs/cycle_mlops.toml; « reentrainement » : configs/cycle_reentrainement.toml")
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--variantes", nargs="+", help="variantes du flux (défaut : origine et toutes les perturbations)")
    ap.add_argument("--revalider", metavar="CHAMPION",
                    help="second scénario : remesurer aussi cette version sur la validation de --version")
    ap.add_argument("--appareil", default="auto")
    a = ap.parse_args()

    reglages = charger_reglages(SCENARIOS[a.scenario])
    perturbations = reglages["perturbations"]
    variantes = a.variantes or [ORIGINE, *perturbations]
    appareil = appareil_auto(a.appareil)
    chaine, entete = charger_chaine(reglages, a.version, a.decoupage, appareil)
    propre = reglages["versions"][a.version].get("decoupage")       # second scénario : le découpage de la version
    partitions, meta = charger_decoupage(fichier_decoupage(propre or a.decoupage))
    entete = {"decoupage": meta["name"], **entete}
    dossier = RESULTATS / a.decoupage / dossier_du_scenario(reglages) / "brut"
    dossier.mkdir(parents=True, exist_ok=True)

    if propre:
        if a.revalider:                         # d'abord le champion : les deux mesures de validation se suivent
            ancienne, entete_ancienne = charger_chaine(reglages, a.revalider, a.decoupage, appareil)
            groupes = [(ORIGINE, partitions["val"])]
            ecrire_lot(dossier, a.revalider, f"val_{a.version}", {"decoupage": meta["name"], **entete_ancienne}, groupes,
                       inferer(ancienne, a.racine, partitions["val"], ORIGINE, {}))
        retenus = passages_arrives(meta) if meta.get("arrivee") else []
        lots = {"val": [(ORIGINE, partitions["val"])], "flux": [(ORIGINE, partitions["test"] + retenus)]}
    else:
        nominaux = [cle for cle in partitions["test"] if cle.split("/")[2] == CONDITION_NOMINALE]
        lots = {"val": [(ORIGINE, partitions["val"])],
                "flux": [(v, partitions["test"] if v == ORIGINE else nominaux) for v in variantes]}
    for nom, groupes in lots.items():
        vues = [vue for variante, cles in groupes for vue in inferer(chaine, a.racine, cles, variante,
                                                                    perturbations.get(variante, {}))]
        ecrire_lot(dossier, a.version, nom, entete, groupes, vues, perturbations)


if __name__ == "__main__":
    main()
