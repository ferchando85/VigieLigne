"""Entraîne un détecteur YOLO26 sur un des jeux produits par scripts/conveyorad_vers_yolo.py, puis le mesure
sur la validation ET sur le test (pièces physiques jamais vues à l'entraînement).

  python scripts/entrainer.py --jeu etape1      # la pièce, image complète réduite à 640 px
  python scripts/entrainer.py --jeu etape2      # le défaut, recadrage à 640 px (une classe)
  python scripts/entrainer.py --jeu etape2_type # le défaut avec son type (fente brisée, vis manquante...)
  python scripts/entrainer.py --jeu direct      # ablation : le défaut sur l'image complète, sans recadrage

Écrit les poids dans poids/<découpage>/<jeu>.pt, les mesures dans resultats/<découpage>/entrainement_<jeu>.json
et la courbe d'apprentissage (une ligne par époque) dans resultats/<découpage>/courbes/<jeu>.csv.
La graine est fixée (seed=0, deterministic=True); le matériel et les versions sont notés avec chaque mesure,
ainsi que l'empreinte des données et le commit du code. L'entraînement est aussi noté dans le registre MLflow local
(inspection/registre.py) : paramètres, mesures, empreinte des données et commit.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import (DECOUPAGE_PAR_DEFAUT, DONNEES_YOLO, EXECUTIONS, POIDS, RESULTATS,  # noqa: E402
                                appareil_auto, nom_appareil, versions)
from inspection.registre import Registre, commit_actuel, empreinte_donnees  # noqa: E402

# Étape 1 à 640 px : le connecteur y fait encore environ 60 x 140 px, c'est une cible facile, et l'inférence coûte
# 4 fois moins qu'à 1280 px. Le recadrage de l'étape 2 est toujours pris dans l'image d'origine (2456 x 1842).
REGLAGES = {"etape1": {"taille": 640, "epoques": 30, "lot": 16, "patience": 10},
            "etape2": {"taille": 640, "epoques": 80, "lot": 16, "patience": 25},
            "direct": {"taille": 1280, "epoques": 30, "lot": 8, "patience": 10}}
REGLAGES["etape2_type"], REGLAGES["direct_type"] = REGLAGES["etape2"], REGLAGES["direct"]   # mêmes images, défauts typés


def mesurer(modele, donnees, partition, taille, appareil):
    """Justesse d'un détecteur sur une partition. Pas de temps ici : un entraînement voisin fausserait la mesure;
    la latence vient de scripts/mesurer_latence.py, sur une machine au repos."""
    m = modele.val(data=donnees, split=partition, imgsz=taille, batch=1, device=appareil, verbose=False, plots=False)
    # précision moyenne de chaque classe présente dans la partition : une classe sans exemple d'entraînement
    # (la marque d'encre des découpages supervisés) tire la moyenne vers le bas, et il faut pouvoir le voir
    par_classe = {m.names[int(c)]: {"ap50": round(float(m.box.ap50[i]), 4), "ap50_95": round(float(m.box.ap[i]), 4)}
                  for i, c in enumerate(m.box.ap_class_index)}
    return {"map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4),
            "precision": round(float(m.box.mp), 4), "rappel": round(float(m.box.mr), 4), "par_classe": par_classe}


def ouvrir_le_registre(nom):
    """Le registre MLflow local, ou None s'il ne répond pas. Il dirige aussi vers lui ce qu'Ultralytics note de
    lui-même pendant l'entraînement : rien ne s'écrit dans le dépôt."""
    try:
        registre = Registre()
        registre.brancher_ultralytics(nom)
        return registre
    except Exception as erreur:                 # le registre est un confort : il ne doit pas empêcher d'entraîner
        print(f"registre MLflow indisponible ({type(erreur).__name__} : {erreur})")
        return None


def noter_dans_le_registre(registre, resume, depuis):
    """Le fichier de mesures reste la source; si le registre ne répond pas, l'entraînement n'est pas perdu."""
    try:
        run = (registre or Registre()).noter_entrainement(resume, depuis)
        print(f"entraînement noté dans le registre MLflow (run {run})")
    except Exception as erreur:                 # le registre est un confort : il ne doit pas faire échouer la mesure
        print(f"registre MLflow : entraînement non noté ({type(erreur).__name__} : {erreur})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jeu", choices=sorted(REGLAGES), required=True)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--donnees", default=str(DONNEES_YOLO))
    ap.add_argument("--modele", default="yolo26n.pt", help="poids de départ (préentraînés sur COCO)")
    ap.add_argument("--epoques", type=int)
    ap.add_argument("--taille", type=int)
    ap.add_argument("--lot", type=int)
    ap.add_argument("--patience", type=int, help="arrêt si la validation ne s'améliore plus pendant N époques")
    ap.add_argument("--appareil", default="auto")
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--travailleurs", type=int, default=6)
    ap.add_argument("--suffixe", default="", help="ajouté au nom des poids et des mesures (variantes)")
    ap.add_argument("--mesurer-seulement", action="store_true",
                    help="ne pas entraîner : remesurer les poids existants et mettre à jour le fichier de mesures")
    a = ap.parse_args()

    from ultralytics import YOLO
    reglage = REGLAGES[a.jeu]
    taille, epoques, lot = a.taille or reglage["taille"], a.epoques or reglage["epoques"], a.lot or reglage["lot"]
    patience = a.patience or reglage["patience"]
    appareil = appareil_auto(a.appareil)
    donnees = str(Path(a.donnees) / "decoupages" / a.decoupage / f"{a.jeu}.yaml")
    nom = a.jeu + a.suffixe
    if a.mesurer_seulement:
        sortie = RESULTATS / a.decoupage / f"entrainement_{nom}.json"
        resume, modele = json.loads(sortie.read_text()), YOLO(str(POIDS / a.decoupage / f"{nom}.pt"))
        resume.update(validation=mesurer(modele, donnees, "val", taille, appareil),
                      test=mesurer(modele, donnees, "test", taille, appareil),
                      mesures_refaites_le=time.strftime("%Y-%m-%d %H:%M"))
        sortie.write_text(json.dumps(resume, indent=1, ensure_ascii=False))
        print(json.dumps(resume, indent=1, ensure_ascii=False))
        return
    code = commit_actuel()                  # le commit au départ de l'entraînement, pas celui de la fin
    registre = ouvrir_le_registre(nom)
    debut = time.time()
    modele = YOLO(a.modele)
    modele.train(data=donnees, imgsz=taille, epochs=epoques, batch=lot, device=appareil, seed=a.graine,
                 deterministic=True, patience=patience, workers=a.travailleurs,
                 project=str(EXECUTIONS / a.decoupage), name=nom, exist_ok=True, plots=True, verbose=False)
    duree = time.time() - debut
    meilleur = Path(modele.trainer.best)
    cible = POIDS / a.decoupage / f"{nom}.pt"
    cible.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(meilleur, cible)

    modele = YOLO(str(cible))
    courbe = (Path(modele.ckpt.get("train_args", {}).get("save_dir", meilleur.parents[1])) / "results.csv")
    epoques_faites = max(0, len(courbe.read_text().strip().splitlines()) - 1) if courbe.exists() else None
    resume = {"jeu": a.jeu, "suffixe": a.suffixe, "decoupage": a.decoupage, "modele_de_depart": a.modele, "taille": taille,
              "epoques_demandees": epoques, "epoques_faites": epoques_faites, "patience": patience, "lot": lot, "graine": a.graine,
              "appareil": nom_appareil(appareil), "duree_min": round(duree / 60, 1), "versions": versions(),
              "parametres": int(sum(p.numel() for p in modele.model.parameters())),
              "validation": mesurer(modele, donnees, "val", taille, appareil),
              "test": mesurer(modele, donnees, "test", taille, appareil),
              "empreinte_donnees": empreinte_donnees(a.decoupage), "code": code,
              "date": time.strftime("%Y-%m-%d %H:%M")}
    sortie = RESULTATS / a.decoupage / f"entrainement_{nom}.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    if courbe.exists():                      # la courbe suit les mesures : les graphiques se refont sans réentraîner
        (sortie.parent / "courbes").mkdir(exist_ok=True)
        shutil.copy2(courbe, sortie.parent / "courbes" / f"{nom}.csv")
    sortie.write_text(json.dumps(resume, indent=1, ensure_ascii=False))
    print(json.dumps(resume, indent=1, ensure_ascii=False))
    noter_dans_le_registre(registre, resume, debut)


if __name__ == "__main__":
    main()
