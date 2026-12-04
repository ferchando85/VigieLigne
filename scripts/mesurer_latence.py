"""Latence de la chaîne (étape 1 -> recadrage -> étape 2) sur le matériel de cette machine, image par image.

  python scripts/mesurer_latence.py                    # GPU s'il y en a un (CUDA, sinon MPS), sinon processeur
  python scripts/mesurer_latence.py --appareil cpu

Les images sont lues et décodées AVANT la mesure : on mesure l'inférence et le recadrage, pas le disque. Les
premières images servent d'échauffement et ne comptent pas. À lancer sur une machine au repos : un entraînement
en cours fausse tout. Une latence ne se compare que sur le même matériel, noté dans le fichier.
Budget temps réel de ConveyorAD : 3 caméras à 15 images/s traitées en série par un seul accélérateur, soit
22,2 ms par image. Écrit resultats/<découpage>/latence_<appareil>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import ChaineInspection, resumer_latences  # noqa: E402
from inspection.chemins import (DECOUPAGE_PAR_DEFAUT, DONNEES_BRUTES, JEU_ETAPE2, POIDS, RESULTATS,  # noqa: E402
                                appareil_auto, fichier_decoupage, nom_appareil, versions)
from inspection.conveyorad import charger_decoupage, iterer_vues  # noqa: E402
from inspection.evaluation import BUDGET_MS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--appareil", default="auto")
    ap.add_argument("--images", type=int, default=300, help="images de test mesurées (réparties sur les passages)")
    ap.add_argument("--echauffement", type=int, default=20)
    ap.add_argument("--etape1")
    ap.add_argument("--etape2")
    ap.add_argument("--suffixe", default="")
    a = ap.parse_args()

    appareil = appareil_auto(a.appareil)
    dossier = POIDS / a.decoupage
    chaine = ChaineInspection(a.etape1 or dossier / "etape1.pt", a.etape2 or dossier / f"{JEU_ETAPE2}.pt", appareil)
    partitions, _ = charger_decoupage(fichier_decoupage(a.decoupage))
    fichiers = [img.image for v in iterer_vues(a.racine, partitions["test"]) for img in v.images]
    pas = max(1, len(fichiers) // (a.images + a.echauffement))
    images = [cv2.imread(str(f)) for f in fichiers[::pas][:a.images + a.echauffement]]

    mesures = []
    for pixels in images:
        debut = time.perf_counter()
        resultat = chaine.traiter(pixels)
        resultat["ms"]["total_mesure"] = round((time.perf_counter() - debut) * 1000, 2)
        mesures.append({"ms": resultat["ms"]})
    resume = resumer_latences([{"images": mesures}], echauffement=a.echauffement)
    resume.pop("lecture", None)
    mediane, p95 = resume["chaine_sans_lecture"]["mediane"], resume["chaine_sans_lecture"]["p95"]
    rapport = {"decoupage": a.decoupage, "appareil": nom_appareil(appareil), "moteur": "PyTorch",
               "poids": {"etape1": Path(a.etape1 or dossier / "etape1.pt").name,
                         "etape2": Path(a.etape2 or dossier / f"{JEU_ETAPE2}.pt").name},
               "tailles": {"etape1": chaine.taille1, "etape2": chaine.taille2}, "lot": 1,
               "echauffement": a.echauffement, "latence_ms": resume,
               "images_par_seconde": round(1000 / mediane, 1),
               "budget_ms_par_image": round(BUDGET_MS, 1),
               "tient_le_budget": {"mediane": mediane <= BUDGET_MS, "p95": p95 <= BUDGET_MS},
               "cameras_a_15_images_s_tenues": int((1000 / p95) // 15),
               "versions": versions(), "date": time.strftime("%Y-%m-%d %H:%M")}
    nom = "cuda" if appareil not in ("cpu", "mps") else appareil
    sortie = RESULTATS / a.decoupage / f"latence_{nom}{a.suffixe}.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
    print(json.dumps(rapport, indent=1, ensure_ascii=False))
    print(f"-> {sortie}")


if __name__ == "__main__":
    main()
