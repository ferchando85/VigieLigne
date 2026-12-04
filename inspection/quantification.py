"""Banc de quantification : les deux étapes exportées dans un moteur d'inférence en FP32, FP16 et INT8, puis,
pour chaque précision, la latence de la chaîne ET sa justesse (mAP de chaque étape, verdicts par pièce sur le test).

Deux moteurs passent par le même banc :
  - ONNX Runtime, sur le processeur de n'importe quelle machine (scripts/banc_onnxruntime.py);
  - TensorRT, sur un GPU NVIDIA (scripts/banc_tensorrt.py). Un moteur TensorRT est lié au GPU et à la version de
    TensorRT qui l'ont construit : le banc se lance sur la machine cible.

INT8 sans fuite de données : la calibration ne lit QUE des images d'entraînement. Par défaut, Ultralytics calibre
sur la partition « val » du fichier de données; on lui donne donc un fichier où toutes les partitions pointent
vers la liste d'entraînement, et split="train" en plus. La validation sert à choisir le seuil, le test à mesurer.

Chaque variante est comparée à une référence mesurée dans la même exécution : les poids PyTorch en FP32, sur le
même matériel, avec les mêmes images.
"""
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .chemins import DONNEES_YOLO, JEU_ETAPE2, POIDS, RESULTATS, nom_appareil, versions

QUANTIFICATION = {"fp32": 32, "fp16": 16, "int8": 8}
REFERENCE = "pytorch_fp32"
# Axes dynamiques pour les deux moteurs : l'étape 1 reçoit la même image rectangulaire que les poids PyTorch
# (640 x 480 px) au lieu d'un carré complété par des bandes. D'une variante à l'autre, seuls le moteur et la
# précision changent, pas les pixels.
MOTEURS = {
    "onnxruntime": {"nom": "ONNX Runtime", "format": "onnx", "extension": ".onnx", "options": {"dynamic": True}},
    "tensorrt": {"nom": "TensorRT", "format": "engine", "extension": ".engine", "options": {"dynamic": True}},
}
INFERER = Path(__file__).resolve().parents[1] / "scripts" / "inferer_passages.py"


def fichier_calibration(dossier, jeu):
    """Fichier de données dont TOUTES les partitions sont la liste d'entraînement : la calibration INT8 ne peut
    donc lire ni la validation ni le test, quel que soit le réglage par défaut de la bibliothèque."""
    import yaml
    donnees = yaml.safe_load((dossier / f"{jeu}.yaml").read_text())
    liste = donnees["train"]
    donnees.update(train=liste, val=liste, test=liste)
    sortie = dossier / f"calibration_{jeu}.yaml"
    sortie.write_text(yaml.safe_dump(donnees, sort_keys=False, allow_unicode=True))
    return sortie, sum(1 for ligne in (dossier / liste).read_text().splitlines() if ligne.strip())


def options_export(moteur, precision, taille, calibration, fraction, appareil):
    """Réglages passés à l'export d'Ultralytics. En INT8, les données de calibration sont imposées ici."""
    options = dict(format=MOTEURS[moteur]["format"], imgsz=taille, batch=1, device=appareil,
                   quantize=QUANTIFICATION[precision], verbose=False, **MOTEURS[moteur]["options"])
    if precision == "int8":
        options.update(data=str(calibration), split="train", fraction=fraction)
    return options


def versions_moteur(moteur):
    """Versions réellement chargées (Ultralytics installe TensorRT au premier export s'il manque)."""
    from importlib import metadata
    paquets = {"onnxruntime": ("onnx", "onnxruntime"), "tensorrt": ("tensorrt",)}[moteur]
    trouvees = {}
    for paquet in paquets:
        try:
            trouvees[paquet] = __import__(paquet).__version__
        except ImportError:
            try:
                trouvees[paquet] = metadata.version(paquet)
            except metadata.PackageNotFoundError:
                trouvees[paquet] = None
    if moteur == "tensorrt":
        import torch
        trouvees["cuda"] = torch.version.cuda          # le CUDA pour lequel PyTorch est compilé
        # le paquet TensorRT apporte ses propres bibliothèques CUDA (cu12, cu13) : on note lequel est installé
        for paquet in ("tensorrt-cu12", "tensorrt-cu13"):
            try:
                metadata.version(paquet)
            except metadata.PackageNotFoundError:
                continue
            trouvees["paquet_tensorrt"] = paquet
            break
    return trouvees


def exporter(poids, moteur, precision, taille, calibration, fraction, cible, appareil):
    """Exporte `poids` (.pt) dans le moteur et la précision demandés, range le fichier dans `cible` et rend la
    durée de l'export en secondes."""
    from ultralytics import YOLO
    debut = time.time()
    produit = Path(YOLO(str(poids)).export(**options_export(moteur, precision, taille, calibration, fraction, appareil)))
    if produit.resolve() != Path(cible).resolve():
        shutil.move(str(produit), str(cible))
    for reste in (Path(poids).with_suffix(".onnx"), Path(poids).with_suffix(".cache")):   # fichiers intermédiaires
        if reste.resolve() != Path(cible).resolve():
            reste.unlink(missing_ok=True)
    return round(time.time() - debut, 1)


def mesurer_etape(modele, donnees, taille, appareil):
    """mAP d'une étape seule sur la partition de test (lot de 1, comme en ligne)."""
    from ultralytics import YOLO
    m = YOLO(str(modele), task="detect").val(data=str(donnees), split="test", imgsz=taille, batch=1, device=appareil,
                                             verbose=False, plots=False)
    return {"map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4),
            "precision": round(float(m.box.mp), 4), "rappel": round(float(m.box.mr), 4),
            "taille_mo": round(Path(modele).stat().st_size / 1e6, 1)}


def sans_chemins(texte):
    """Réduit chaque chemin absolu d'un message à son dernier élément : le rapport est publié, pas les dossiers
    de la machine qui a mesuré. Les chemins entre guillemets passent d'abord (ils peuvent contenir des espaces);
    les adresses web sont laissées telles quelles."""
    def dernier(chemin):
        return re.split(r"[/\\]", chemin.rstrip("/\\"))[-1]

    texte = re.sub(r"""(['"])((?:[A-Za-z]:)?[/\\][^'"]*)\1""", lambda m: m.group(1) + dernier(m.group(2)) + m.group(1), texte)
    return re.sub(r"""(?<![\w.'":/])(?:[A-Za-z]:)?(?:[/\\][^\s'"/\\]+){2,}""", lambda m: dernier(m.group(0)), texte)


def passages_du_bilan(bilan):
    """Bilan d'evaluation.evaluer -> [{clé, verdict, score}] des passages de test, la forme que compare `accord`."""
    return [{"cle": cle, "verdict": v["verdict"], "score": v["score"]} for cle, v in bilan["verdicts_test"].items()]


def accord(reference, variante):
    """Passage par passage : la variante rend-elle le même verdict que la référence, et à quel écart de score ?"""
    attendus = {p["cle"]: p for p in reference}
    communs = [(attendus[p["cle"]], p) for p in variante if p["cle"] in attendus]
    ecarts = [abs(a["score"] - b["score"]) for a, b in communs if a["score"] is not None and b["score"] is not None]
    return {"passages": len(communs), "verdicts_identiques": sum(a["verdict"] == b["verdict"] for a, b in communs),
            "ecart_de_score_max": round(max(ecarts), 4) if ecarts else None,
            "ecart_de_score_moyen": round(sum(ecarts) / len(ecarts), 4) if ecarts else None}


def lancer(moteur, decoupage, precisions, appareil, taille_etape1=640, taille_etape2=640, fraction=0.5, limite=None):
    """Mesure la référence PyTorch puis chaque précision du moteur; écrit resultats/<découpage>/<moteur>.json
    après chaque variante (une précision qui échoue ne fait pas perdre les autres) et rend le rapport."""
    from .evaluation import charger_brut, evaluer, latence, resume_court

    dossier, poids = DONNEES_YOLO / "decoupages" / decoupage, POIDS / decoupage
    etapes = {"etape1": ("etape1", taille_etape1), "etape2": (JEU_ETAPE2, taille_etape2)}
    calibrations = {jeu: fichier_calibration(dossier, jeu) for jeu, _ in etapes.values()}
    rapport = {"decoupage": decoupage, "moteur": moteur, "materiel": nom_appareil(appareil),
               "date": time.strftime("%Y-%m-%d %H:%M"), "versions": dict(versions(), **versions_moteur(moteur)),
               "calibration_int8": {"partition": "train", "fraction": fraction,
                                    "images_disponibles": {jeu: n for jeu, (_, n) in calibrations.items()},
                                    "note": "aucune image de validation ni de test n'est lue par la calibration"},
               "variantes": {}}
    if limite:
        rapport["limite_vues"] = limite          # essai rapide : pas une mesure à publier
    sortie = RESULTATS / decoupage / f"{moteur}.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)

    def mesurer_chaine(precision, modeles):
        suffixe = f"_{moteur}_{precision or 'reference'}"       # brut/test_onnxruntime_int8.json.gz, par exemple
        commande = [sys.executable, str(INFERER), "--decoupage", decoupage, "--partitions", "val", "test",
                    "--etape1", str(modeles["etape1"]), "--etape2", str(modeles["etape2"]),
                    "--taille-etape1", str(taille_etape1), "--taille-etape2", str(taille_etape2),
                    "--suffixe", suffixe, "--appareil", str(appareil)]
        code = subprocess.run(commande + (["--limite", str(limite)] if limite else [])).returncode
        if code != 0:
            raise RuntimeError(f"l'inférence des passages a échoué (code {code})")
        val, test = charger_brut(decoupage, "val", suffixe), charger_brut(decoupage, "test", suffixe)
        bilan = evaluer(val["vues"], test["vues"])
        return {"verdicts": resume_court(bilan), "latence": latence(test["vues"])}, passages_du_bilan(bilan)

    passages_reference = None
    for nom, precision in [(REFERENCE, None)] + [(f"{moteur}_{p}", p) for p in precisions]:
        resultat, modeles = {}, {}
        try:
            for etape, (jeu, taille) in etapes.items():
                if precision is None:
                    modeles[etape] = poids / f"{jeu}.pt"
                else:
                    modeles[etape] = poids / f"{jeu}_{precision}{MOTEURS[moteur]['extension']}"
                    resultat[f"export_{etape}_s"] = exporter(poids / f"{jeu}.pt", moteur, precision, taille,
                                                             calibrations[jeu][0], fraction, modeles[etape], appareil)
                    rapport["versions"].update(versions_moteur(moteur))
                resultat[etape] = mesurer_etape(modeles[etape], dossier / f"{jeu}.yaml", taille, appareil)
            mesures, passages = mesurer_chaine(precision, modeles)
            resultat.update(mesures)
            if precision is None:
                passages_reference = passages
            elif passages_reference:
                resultat["accord_avec_la_reference"] = accord(passages_reference, passages)
        except Exception as erreur:  # noqa: BLE001  (une précision qui échoue ne doit pas faire perdre les autres)
            resultat["echec"] = sans_chemins(f"{type(erreur).__name__}: {erreur}")[:500]
        rapport["variantes"][nom] = resultat
        sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
        print(nom, json.dumps(resultat, ensure_ascii=False)[:600], flush=True)
    print(f"-> {sortie}")
    return rapport
