"""Refait la chaîne publiée, dans l'ordre, avec une seule commande.

  python reproduire.py                      # données, entraînements, inférence, mesures, médias, README
  python reproduire.py --depuis evaluer     # reprend à une étape (les précédentes sont déjà faites)
  python reproduire.py --depuis cycle       # le cycle MLOps seul, puis les pages : ni GPU ni jeu de données
  python reproduire.py --jusqua convertir   # s'arrête après une étape
  python reproduire.py --plis               # en plus : les 4 plis officiels de ConveyorAD (validation croisée)
  python reproduire.py --ablations          # en plus : étape 2 à une classe et détecteur direct (2 entraînements)
  python reproduire.py --simuler            # affiche les commandes sans rien lancer

Étapes, dans l'ordre : telecharger, convertir, entrainer, inferer, evaluer, latence, quantification, medias, cycle,
readme.
Chaque étape lit ce que la précédente a écrit; si une commande échoue, tout s'arrête là. L'étape « evaluer »
rejoue aussi le traitement en ligne à partir des détections enregistrées (sans GPU); l'étape « latence » mesure
la chaîne image par image, puis en direct : trois caméras rejouées à leur cadence, avec et sans arrêt de la
ligne. L'étape « quantification » exporte les deux modèles en FP32, FP16 et INT8 avec ONNX Runtime, sur le
processeur, puis mesure justesse et latence de chaque précision; avec un GPU NVIDIA, elle fait de même avec
TensorRT (FP32, FP16, INT8). Sans GPU NVIDIA, la partie TensorRT est sautée et les pages gardent les mesures
TensorRT déjà présentes dans resultats/ (le notebook notebooks/vigieligne_kaggle_t4.ipynb les refait sur un T4
gratuit). L'étape « medias » fabrique les vidéos ralenties et leurs animations WebP, et enregistre l'écran du poste
d'inspection pendant une courte exécution en direct. L'étape « cycle » rejoue le cycle MLOps de laboratoire (vigilance, porte de qualité,
promotion, retour arrière) à partir des détections enregistrées, avec un flux Prefect et un registre MLflow locaux,
puis trace le scénario et écrit le tableau de bord; l'étape « entrainer » y ajoute le challenger écourté et l'étape
« inferer », les détections du flux de vigilance. Elle rejoue aussi le second scénario (un nouveau défaut arrive,
le cycle réentraîne) à partir de ses détections et de ses entraînements versionnés : ses deux entraînements se
refont à part (docs/cycle_mlops.md). L'étape « readme » retrace les figures du journal, puis remplit le README et les pages de docs/.
"""
import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, JEU_ETAPE2, POIDS, SUFFIXE_UNE_CLASSE  # noqa: E402

ETAPES = ["telecharger", "convertir", "entrainer", "inferer", "evaluer", "latence", "quantification", "medias", "cycle",
          "readme"]
PLIS = [f"{DECOUPAGE_PAR_DEFAUT}_fold{i}" for i in range(4)]
# Les plis servent à vérifier la stabilité, pas à battre un record : entraînements deux fois plus courts.
EPOQUES_PLIS = {"etape1": 15, JEU_ETAPE2: 40}
# Cycle MLOps : le challenger sous-entraîné du scénario (configs/cycle_mlops.toml, version « ecourtee »).
CHALLENGER = {"epoques": 2, "suffixe": "_ecourte"}
# Second scénario du cycle MLOps (configs/cycle_reentrainement.toml) : l'étape « cycle » le rejoue seulement. Le
# refaire pour de bon demande deux entraînements complets de plus : les commandes sont dans docs/cycle_mlops.md.
SECOND_SCENARIO = "reentrainement"
# Enregistrement de l'écran du poste d'inspection : 4 passages que les vidéos courtes ne montrent pas déjà, une pièce
# défectueuse puis une conforme. Il se fait à l'étape « medias », après les vidéos courtes, et demande les poids.
ECRAN = ("--limite 4 --ordre alterne --pause 1.5 --suffixe _ecran --hors-index docs/medias/index.json "
         "--enregistrer docs/medias/en_direct.mp4 --ralenti 2")


def gpu_nvidia():
    import torch
    return torch.cuda.is_available()


def commandes(etape, a):
    """Liste des commandes (arguments après « python ») d'une étape."""
    base, plis = DECOUPAGE_PAR_DEFAUT, (PLIS if a.plis else [])
    c = []
    if etape == "telecharger":
        c.append(["scripts/telecharger_conveyorad.py"])
    elif etape == "convertir":
        c.append(["scripts/conveyorad_vers_yolo.py", "--decoupages", base, *plis])
    elif etape == "entrainer":
        c += [["scripts/entrainer.py", "--jeu", jeu, "--decoupage", base] for jeu in ("etape1", JEU_ETAPE2)]
        c.append(["scripts/entrainer.py", "--jeu", JEU_ETAPE2, "--decoupage", base, "--epoques", str(CHALLENGER["epoques"]),
                  "--suffixe", CHALLENGER["suffixe"]])
        if a.ablations:
            c += [["scripts/entrainer.py", "--jeu", jeu, "--decoupage", base] for jeu in ("etape2", "direct")]
        for pli in plis:
            c += [["scripts/entrainer.py", "--jeu", jeu, "--decoupage", pli, "--epoques", str(n)]
                  for jeu, n in EPOQUES_PLIS.items()]
    elif etape == "inferer":
        c.append(["scripts/inferer_passages.py", "--decoupage", base])
        if a.ablations:
            c.append(["scripts/inferer_passages.py", "--decoupage", base, "--etape2", str(POIDS / base / "etape2.pt"),
                      "--suffixe", SUFFIXE_UNE_CLASSE])
            c.append(["scripts/inferer_passages.py", "--decoupage", base, "--mode", "direct"])
        c += [["scripts/inferer_passages.py", "--decoupage", pli] for pli in plis]
        # le flux de vigilance du cycle MLOps : la version publiée sous toutes les variantes, le challenger sans perturbation
        c.append(["scripts/inferer_derive.py", "--version", "publiee", "--decoupage", base])
        c.append(["scripts/inferer_derive.py", "--version", "ecourtee", "--decoupage", base, "--variantes", "origine"])
    elif etape == "evaluer":
        c.append(["scripts/evaluer_passages.py", "--decoupage", base])
        if a.ablations:
            c.append(["scripts/evaluer_passages.py", "--decoupage", base, "--suffixe", SUFFIXE_UNE_CLASSE])
        c.append(["scripts/comparer_suiveurs.py", "--decoupage", base])
        c.append(["scripts/ablations.py", "--decoupage", base])
        c.append(["scripts/inspecter_en_direct.py", "--decoupage", base, "--rejouer"])
        if plis:
            c += [["scripts/evaluer_passages.py", "--decoupage", pli] for pli in plis]
            c.append(["scripts/agreger_plis.py"])
    elif etape == "latence":
        c.append(["scripts/mesurer_latence.py", "--decoupage", base])
        c.append(["scripts/mesurer_latence.py", "--decoupage", base, "--appareil", "cpu"])
        c.append(["scripts/mesurer_mouvement.py", "--decoupage", base])
        c.append(["scripts/inspecter_en_direct.py", "--decoupage", base])
        c.append(["scripts/inspecter_en_direct.py", "--decoupage", base, "--arret", "2", "--suffixe", "_arret"])
    elif etape == "quantification":
        c.append(["scripts/banc_onnxruntime.py", "--decoupage", base])
        if a.simuler or gpu_nvidia():
            c.append(["scripts/banc_tensorrt.py", "--decoupage", base])
        else:
            print("  aucun GPU NVIDIA : TensorRT est sauté; les pages gardent les mesures TensorRT déjà présentes dans "
                  "resultats/, ou « à mesurer » s'il n'y en a pas")
    elif etape == "medias":
        c.append(["scripts/generer_medias.py", "--decoupage", base])
        c.append(["scripts/inspecter_en_direct.py", "--decoupage", base, *ECRAN.split()])
        c.append(["scripts/generer_medias.py", "--decoupage", base, "--seulement", "ecran"])     # son animation
        c.append(["scripts/tracer_graphiques.py", "--decoupage", base])
    elif etape == "cycle":
        c.append(["scripts/cycle_mlops.py", "--decoupage", base])
        c.append(["scripts/tracer_cycle.py", "--decoupage", base])
        # le second scénario : rejoué à partir des détections et des entraînements versionnés, sans rien entraîner
        c.append(["scripts/cycle_mlops.py", "--scenario", SECOND_SCENARIO, "--decoupage", base])
        c.append(["scripts/tracer_cycle.py", "--scenario", SECOND_SCENARIO, "--decoupage", base])
    elif etape == "readme":
        c.append(["scripts/tracer_journal.py", "--decoupage", base])      # les figures des étapes, avant les pages qui les montrent
        c.append(["scripts/remplir_readme.py"])
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depuis", choices=ETAPES, default=ETAPES[0])
    ap.add_argument("--jusqua", choices=ETAPES, default=ETAPES[-1])
    ap.add_argument("--plis", action="store_true", help="ajouter les 4 plis officiels (4 x 2 entraînements courts)")
    ap.add_argument("--ablations", action="store_true", help="ajouter les variantes qui demandent un entraînement")
    ap.add_argument("--simuler", action="store_true", help="afficher les commandes sans les lancer")
    a = ap.parse_args()
    debut, fin = ETAPES.index(a.depuis), ETAPES.index(a.jusqua)
    if debut > fin:
        sys.exit(f"--depuis {a.depuis} vient après --jusqua {a.jusqua}")
    durees = {}
    for etape in ETAPES[debut:fin + 1]:
        print(f"\n=== {etape} ===", flush=True)
        t0 = time.time()
        for arguments in commandes(etape, a):
            print("$ python " + shlex.join(arguments), flush=True)
            if not a.simuler and subprocess.run([sys.executable, *arguments], cwd=RACINE).returncode != 0:
                sys.exit(f"échec à l'étape « {etape} » : python {shlex.join(arguments)}")
        durees[etape] = time.time() - t0
    if not a.simuler:
        print("\nDurées : " + ", ".join(f"{e} {d / 60:.1f} min" for e, d in durees.items()))


if __name__ == "__main__":
    main()
