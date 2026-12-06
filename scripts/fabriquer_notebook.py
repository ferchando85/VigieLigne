"""Fabrique notebooks/vigieligne_kaggle_t4.ipynb : le notebook qui refait la chaîne sur un GPU NVIDIA T4 de Kaggle
(données, entraînement, verdicts, latence) et mesure ce qu'un ordinateur sans GPU NVIDIA ne peut pas mesurer
(TensorRT FP32, FP16, INT8).

  python scripts/fabriquer_notebook.py

Le notebook est produit par ce script pour rester synchronisé avec les commandes du dépôt : on ne le modifie
pas à la main.
"""
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, JEU_ETAPE2, RACINE  # noqa: E402

CELLULES = [
    ("md", """# VigieLigne sur Kaggle (GPU T4) : entraînement, verdicts et TensorRT

Ce notebook refait la chaîne complète sur un GPU NVIDIA et mesure ce qu'un ordinateur sans GPU NVIDIA ne peut pas
mesurer : l'export **TensorRT en FP32, FP16 et INT8**, avec la latence et la justesse de chaque précision.

**Réglages Kaggle** : *Accelerator* = GPU T4 x1, *Internet* = On. La durée dépend surtout de l'entraînement,
qui est sauté quand les poids sont fournis.

**Ce qui sort** : `resultats_kaggle.zip` (petits fichiers JSON), seul fichier gardé en sortie. On le décompresse
à la racine du dépôt, puis `python reproduire.py --depuis medias` met à jour les graphiques et le README."""),
    ("code", "!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"),
    ("md", """## 1. Le code

Deux façons de l'amener ici :
- **dépôt public** : mettre son adresse dans `DEPOT`;
- **archive** : `git archive -o vigieligne.zip HEAD` sur son ordinateur, puis téléverser l'archive comme jeu de
  données Kaggle (*Add input*). Kaggle la décompresse sous `/kaggle/input/`.

Pour mesurer TensorRT sur **les mêmes poids** que ceux du README, téléverser aussi le dossier `poids/` : le
notebook saute alors l'entraînement. `python scripts/preparer_poids.py --sortie poids_a_partager` en écrit une
copie sans chemin personnel (Ultralytics note dans chaque fichier `.pt` le chemin absolu des données)."""),
    ("code", """import glob, gzip, os, shutil, subprocess

DEPOT = ""   # exemple : "https://github.com/<compte>/<depot>.git" quand le dépôt est public
CODE = "/kaggle/temp/vigieligne"   # hors de /kaggle/working, que Kaggle enregistre en entier comme sortie

if not os.path.isdir(CODE):
    os.makedirs(os.path.dirname(CODE), exist_ok=True)
    if DEPOT:
        subprocess.run(["git", "clone", "--depth", "1", DEPOT, CODE], check=True)
    else:
        trouves = [os.path.dirname(os.path.dirname(p)) for p in
                   glob.glob("/kaggle/input/**/inspection/chaine.py", recursive=True)]
        assert trouves, "Code introuvable : remplir DEPOT ou téléverser l'archive du dépôt comme jeu de données."
        shutil.copytree(trouves[0], CODE)
        # Kaggle décompresse les fichiers .gz d'un jeu de données téléversé : on les recompresse, pour retrouver
        # les fichiers de mesures du dépôt sous leur nom
        for fichier in glob.glob(CODE + "/resultats/**/brut/*.json", recursive=True):
            with open(fichier, "rb") as source, gzip.open(fichier + ".gz", "wb") as cible:
                shutil.copyfileobj(source, cible)
            os.remove(fichier)
os.chdir(CODE)
os.environ["VIGIELIGNE_TRAVAIL"] = "/kaggle/temp/travail"   # données, entraînements et poids hors du dépôt
print(os.getcwd(), sorted(os.listdir("."))[:12])"""),
    ("md", """## 2. Les dépendances

Kaggle fournit déjà PyTorch avec CUDA : on le garde, et on fixe le reste aux versions du dépôt. TensorRT vient
de `requirements-gpu.txt` : sans cela, Ultralytics installerait la version la plus récente au premier export.
Les versions réellement utilisées sont écrites dans chaque fichier de résultats."""),
    ("code", """!pip install -q ultralytics==8.4.226 albumentations==2.0.8 albucore==0.0.24 lap==0.5.14 huggingface_hub==2.5.0 imageio==2.38.2 imageio-ffmpeg==0.8.2
!pip install -q onnx==1.23.2 onnxslim==0.1.99
!pip install -q -r requirements-gpu.txt
import tensorrt, torch, ultralytics
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), ultralytics.__version__, "TensorRT", tensorrt.__version__)"""),
    ("md", "## 3. Les tests (sans GPU, quelques secondes)"),
    ("code", "!python -m pytest -q tests"),
    ("md", """## 4. Les données : ConveyorAD (CC BY 4.0), découpages officiels par pièce physique

Environ 5 Go à télécharger, 6,5 Go avec les conversions. Le découpage ne se fait jamais par image : une pièce
physique est entièrement à l'entraînement, à la validation ou au test."""),
    ("code", f"""!python scripts/telecharger_conveyorad.py
!python scripts/conveyorad_vers_yolo.py --decoupages {DECOUPAGE_PAR_DEFAUT}"""),
    ("md", """## 5. Les deux détecteurs YOLO26

Si des poids ont été téléversés (`poids/<découpage>/*.pt`), on les réutilise; sinon on entraîne ici."""),
    ("code", f"""import glob, os, shutil
POIDS = os.path.join(os.environ["VIGIELIGNE_TRAVAIL"], "poids", "{DECOUPAGE_PAR_DEFAUT}")
os.makedirs(POIDS, exist_ok=True)
for jeu in ("etape1", "{JEU_ETAPE2}"):
    cible = os.path.join(POIDS, jeu + ".pt")
    if not os.path.exists(cible):
        fournis = glob.glob(f"/kaggle/input/**/{DECOUPAGE_PAR_DEFAUT}/" + jeu + ".pt", recursive=True)
        if fournis:
            shutil.copy(fournis[0], cible)
            print("poids fournis :", fournis[0])
    if not os.path.exists(cible):
        get_ipython().system("python scripts/entrainer.py --jeu " + jeu + " --decoupage {DECOUPAGE_PAR_DEFAUT}")
print(sorted(os.listdir(POIDS)))"""),
    ("md", """## 6. La chaîne en PyTorch sur ce GPU : inférence, seuil sur la validation, verdicts sur le test"""),
    ("code", f"""!python scripts/inferer_passages.py --decoupage {DECOUPAGE_PAR_DEFAUT} --partitions val test --suffixe _kaggle
!python scripts/evaluer_passages.py --decoupage {DECOUPAGE_PAR_DEFAUT} --suffixe _kaggle
!python scripts/mesurer_latence.py --decoupage {DECOUPAGE_PAR_DEFAUT}"""),
    ("md", """## 7. TensorRT : FP32, FP16, INT8

Pour chaque précision : export des deux étapes, mAP de chaque étape sur le test, verdicts par pièce (seuil
rechoisi sur la validation) et latence de la chaîne, lot de 1.

**INT8 sans fuite** : la calibration ne lit que des images d'entraînement (le script lui donne un fichier de
données dont toutes les partitions pointent vers la liste d'entraînement)."""),
    ("code", f"!python scripts/banc_tensorrt.py --decoupage {DECOUPAGE_PAR_DEFAUT}"),
    ("code", f"""import json, os
rapport = "resultats/{DECOUPAGE_PAR_DEFAUT}/tensorrt.json"
r = json.load(open(rapport)) if os.path.exists(rapport) else {{"materiel": "aucun rapport écrit", "versions": "", "variantes": {{}}}}
print(r["materiel"], r["versions"])
for nom, v in r["variantes"].items():
    if "echec" in v:
        print(f"{{nom:14}} ÉCHEC : {{v['echec']}}")
        continue
    lat, ver = v["latence"]["chaine_sans_lecture"], v["verdicts"]
    print(f"{{nom:14}} médiane {{lat['mediane']:6.2f}} ms  p95 {{lat['p95']:6.2f}} ms  | mAP50-95 étape 1 {{v['etape1']['map50_95']}}"
          f"  étape 2 {{v['etape2']['map50_95']}} | NOK acceptées {{ver['nok_acceptees']}}/{{ver['nok']}}  OK rejetées {{ver['ok_rejetees']}}/{{ver['ok']}}")"""),
    ("md", """## 8. Récupérer les résultats

Télécharger `resultats_kaggle.zip` (panneau *Output*), le décompresser à la racine du dépôt, puis lancer
`python reproduire.py --depuis medias`. Les moteurs `.engine` ne sont pas dans l'archive : ils sont liés à
ce GPU et ne se versionnent pas."""),
    ("code", """!cd /kaggle/temp/vigieligne && zip -q -r /kaggle/working/resultats_kaggle.zip resultats
!ls -la /kaggle/working/resultats_kaggle.zip"""),
]


def fabriquer():
    cellules = [new_markdown_cell(texte) if genre == "md" else new_code_cell(texte) for genre, texte in CELLULES]
    carnet = new_notebook(cells=cellules, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}})
    for i, cellule in enumerate(carnet.cells):       # identifiants stables : le fichier ne change pas d'une fois à l'autre
        cellule["id"] = f"cellule-{i:02d}"
    return carnet


def main():
    carnet = fabriquer()
    sortie = RACINE / "notebooks" / "vigieligne_kaggle_t4.ipynb"
    sortie.parent.mkdir(exist_ok=True)
    nbformat.write(carnet, str(sortie))
    nbformat.validate(nbformat.read(str(sortie), as_version=4))
    print(f"{len(carnet.cells)} cellules -> {sortie.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
