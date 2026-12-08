"""Banc de quantification : les deux étapes exportées dans un moteur d'inférence en FP32, FP16 et INT8, puis,
pour chaque précision, la latence de la chaîne ET sa justesse (mAP de chaque étape, verdicts par pièce sur le test).

Trois moteurs passent par le même banc :
  - ONNX Runtime, sur le processeur de n'importe quelle machine (scripts/banc_onnxruntime.py);
  - TensorRT, sur un GPU NVIDIA (scripts/banc_tensorrt.py). Un moteur TensorRT est lié au GPU et à la version de
    TensorRT qui l'ont construit : le banc se lance sur la machine cible;
  - Core ML, sur un Mac à puce Apple (scripts/banc_coreml.py), selon le protocole de configs/latence_coreml.toml.

INT8 sans fuite de données : la calibration ne lit QUE des images d'entraînement. Par défaut, Ultralytics calibre
sur la partition « val » du fichier de données; on lui donne donc un fichier où toutes les partitions pointent
vers la liste d'entraînement, et split="train" en plus. La validation sert à choisir le seuil, le test à mesurer.
Avec Core ML, « INT8 » ne lit aucune image : les poids sont rangés sur 8 bits, sans calibration.

Chaque variante est comparée à une référence mesurée dans la même exécution : les poids PyTorch en FP32, sur le
même matériel, avec les mêmes images.
"""
import json
import math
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
    # Core ML : des formes fixes, parce que des dimensions libres peuvent écarter le moteur neuronal. L'étape 1 est
    # exportée à la forme que la référence donne au modèle (forme_de_la_reference) : la même image réduite, sans
    # bande ajoutée. Son « INT8 » n'a pas de calibration : poids sur 8 bits par palettisation, calculs en FP16.
    # Core ML choisit lui-même ses unités de calcul : Ultralytics lui demande le processeur et le moteur neuronal.
    "coreml": {"nom": "Core ML", "format": "coreml", "extension": ".mlpackage", "options": {"dynamic": False},
               "formes_fixes": True, "calibration": False, "unites": "processeur et moteur neuronal",
               "int8": "poids sur 8 bits par palettisation (k-moyennes), calculs en FP16, aucune image lue"},
}
PAS = 32            # pas le plus grand des détecteurs : chaque côté de l'image réduite en est un multiple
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


def forme_de_la_reference(hauteur, largeur, taille, pas=PAS):
    """(hauteur, largeur) que les poids PyTorch reçoivent pour une image de cette taille : le plus grand côté est
    ramené à `taille`, puis chaque côté est complété jusqu'au multiple de `pas` suivant (la réduction rectangulaire
    d'Ultralytics). Un moteur aux formes fixes exporté à cette forme reçoit donc la même image réduite."""
    rapport = taille / max(hauteur, largeur)
    return tuple(math.ceil(round(cote * rapport) / pas) * pas for cote in (hauteur, largeur))


def tailles_des_fichiers(chemins):
    """Tailles (hauteur, largeur) d'images, lues dans l'en-tête des fichiers, sans les décoder."""
    from PIL import Image
    tailles = set()
    for chemin in chemins:
        with Image.open(chemin) as image:
            tailles.add(image.size[::-1])
    return tailles


def tailles_des_images(dossier, jeu, partitions=("train", "val", "test")):
    """Tailles (hauteur, largeur) des images d'un jeu YOLO : celles que lit la mesure du mAP."""
    import yaml
    donnees = yaml.safe_load((dossier / f"{jeu}.yaml").read_text())
    lignes = [Path(ligne.strip()) for partition in partitions
              for ligne in (dossier / donnees[partition]).read_text().splitlines() if ligne.strip()]
    return tailles_des_fichiers(chemin if chemin.is_absolute() else dossier / chemin for chemin in lignes)


def tailles_des_passages(decoupage, partitions=("val", "test")):
    """Tailles (hauteur, largeur) des images des caméras, telles que la chaîne les reçoit dans ces partitions."""
    from .chemins import DONNEES_BRUTES, fichier_decoupage
    from .conveyorad import charger_decoupage, iterer_vues
    passages, _ = charger_decoupage(fichier_decoupage(decoupage))
    return tailles_des_fichiers(image.image for partition in partitions
                                for vue in iterer_vues(DONNEES_BRUTES, passages[partition]) for image in vue.images)


def forme_fixe(tailles, taille, pas=PAS):
    """La forme d'export d'un moteur aux formes fixes, pour des images de ces tailles. Si elles ne mènent pas toutes
    à la même forme, le banc s'arrête : le moteur ne recevrait pas la même image réduite que la référence."""
    formes = {forme_de_la_reference(hauteur, largeur, taille, pas) for hauteur, largeur in tailles}
    if len(formes) != 1:
        raise ValueError(f"les images ne mènent pas toutes à la même forme ({sorted(formes)}) : un moteur aux formes "
                         "fixes ne recevrait pas la même image réduite que la référence")
    return formes.pop()


def options_export(moteur, precision, taille, calibration, fraction, appareil):
    """Réglages passés à l'export d'Ultralytics. En INT8, les données de calibration sont imposées ici, pour les
    moteurs qui calibrent; `taille` est un côté, ou la forme (hauteur, largeur) d'un moteur aux formes fixes."""
    options = dict(format=MOTEURS[moteur]["format"], imgsz=list(taille) if isinstance(taille, tuple) else taille,
                   batch=1, device=appareil, quantize=QUANTIFICATION[precision], verbose=False,
                   **MOTEURS[moteur]["options"])
    if precision == "int8" and MOTEURS[moteur].get("calibration", True):
        options.update(data=str(calibration), split="train", fraction=fraction)
    return options


def versions_moteur(moteur):
    """Versions réellement chargées (Ultralytics installe TensorRT au premier export s'il manque)."""
    from importlib import metadata
    paquets = {"onnxruntime": ("onnx", "onnxruntime"), "tensorrt": ("tensorrt",),
               "coreml": ("coremltools", "sklearn")}[moteur]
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
    if moteur == "coreml":
        import platform
        trouvees["scikit-learn"] = trouvees.pop("sklearn", None)       # le nom du paquet, pas celui du module
        trouvees["macos"] = platform.mac_ver()[0] or None              # Core ML est celui du système
    return trouvees


def unites_de_calcul(modele):
    """Ce que Core ML fait d'un modèle sur cette machine : les unités de calcul avec lesquelles il se charge, par
    la règle d'Ultralytics (le processeur et le moteur neuronal, sinon le processeur seul), et la répartition des
    opérations que Core ML annonce pour elles, quand il la donne. Sous macOS seulement."""
    from collections import Counter

    import coremltools as ct
    try:
        charge = ct.models.MLModel(str(modele), compute_units=ct.ComputeUnit.CPU_AND_NE)
    except Exception:  # noqa: BLE001  (le repli d'Ultralytics : n'importe quel échec du chargement)
        return {"chargement": "CPU_ONLY", "operations": None}
    noms = {"MLNeuralEngineComputeDevice": "moteur_neuronal", "MLCPUComputeDevice": "processeur",
            "MLGPUComputeDevice": "gpu"}
    try:
        from coremltools.models.compute_plan import MLComputePlan
        plan = MLComputePlan.load_from_path(path=charge.get_compiled_model_path(),
                                            compute_units=ct.ComputeUnit.CPU_AND_NE)
        operations = Counter()
        for operation in plan.model_structure.program.functions["main"].block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
            if usage is not None:          # les constantes n'ont pas d'unité de calcul
                classe = type(usage.preferred_compute_device).__name__
                operations[noms.get(classe, classe)] += 1
        operations = dict(sorted(operations.items())) or None
    except Exception:  # noqa: BLE001  (la répartition est un complément : son absence ne fait pas échouer la mesure)
        operations = None
    return {"chargement": "CPU_AND_NE", "operations": operations}


def exporter(poids, moteur, precision, taille, calibration, fraction, cible, appareil):
    """Exporte `poids` (.pt) dans le moteur et la précision demandés, range le fichier dans `cible` et rend la
    durée de l'export en secondes."""
    from ultralytics import YOLO
    debut = time.time()
    produit = Path(YOLO(str(poids)).export(**options_export(moteur, precision, taille, calibration, fraction, appareil)))
    if produit.resolve() != Path(cible).resolve():
        if Path(cible).is_dir():           # un modèle Core ML est un dossier : celui d'un export précédent est remplacé
            shutil.rmtree(cible)
        shutil.move(str(produit), str(cible))
    for reste in (Path(poids).with_suffix(".onnx"), Path(poids).with_suffix(".cache")):   # fichiers intermédiaires
        if reste.resolve() != Path(cible).resolve():
            reste.unlink(missing_ok=True)
    return round(time.time() - debut, 1)


def octets(modele):
    """Taille d'un modèle sur le disque : un fichier, ou tous les fichiers d'un dossier (modèle Core ML)."""
    modele = Path(modele)
    return sum(f.stat().st_size for f in modele.rglob("*") if f.is_file()) if modele.is_dir() else modele.stat().st_size


def mesurer_etape(modele, donnees, taille, appareil):
    """mAP d'une étape seule sur la partition de test (lot de 1, comme en ligne). Un moteur aux formes fixes garde
    la forme de son export, quelle que soit la taille demandée."""
    from ultralytics import YOLO
    m = YOLO(str(modele), task="detect").val(data=str(donnees), split="test", imgsz=taille, batch=1, device=appareil,
                                             verbose=False, plots=False)
    return {"map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4),
            "precision": round(float(m.box.mp), 4), "rappel": round(float(m.box.mr), 4),
            "taille_mo": round(octets(modele) / 1e6, 1)}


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


def lecture_du_budget(rapport):
    """La grille de lecture de configs/latence_coreml.toml, appliquée à un rapport du banc. Une variante « tient le
    budget » si le 95e centile de la latence de sa chaîne ne dépasse pas le budget de cadence ET si elle rend, pour
    chaque passage de test, le verdict de la référence de la même exécution.

    « tenu » : au moins une variante tient le budget. « non tenu » : aucune n'est sous le budget au 95e centile.
    « partagé » : au moins une est sous le budget au 95e centile, mais aucune de celles-là ne rend tous les verdicts
    de la référence. La variante citée est, parmi celles qui tiennent le budget, celle dont le 95e centile est le
    plus bas; à défaut, celle dont le 95e centile est le plus bas, pour dire à quelle distance on est resté."""
    mesurees = {cle: v for cle, v in rapport.get("variantes", {}).items() if cle != REFERENCE and v.get("latence")}
    if not mesurees:
        return None

    def p95(cle):
        return mesurees[cle]["latence"]["chaine_sans_lecture"]["p95"]

    def memes_verdicts(cle):
        a = mesurees[cle].get("accord_avec_la_reference")
        return bool(a) and a["passages"] > 0 and a["verdicts_identiques"] == a["passages"]

    sous_le_budget = sorted((cle for cle in mesurees if mesurees[cle]["latence"]["tient_le_budget_p95"]), key=p95)
    tiennent = [cle for cle in sous_le_budget if memes_verdicts(cle)]
    return {"lecture": "tenu" if tiennent else "partagé" if sous_le_budget else "non tenu",
            "tiennent_le_budget": tiennent,
            "sous_le_budget_avec_d_autres_verdicts": [cle for cle in sous_le_budget if cle not in tiennent],
            "variante_citee": (tiennent or sorted(mesurees, key=p95))[0]}


def suffixe_brut(moteur, precision):
    """Ce que le banc ajoute au nom des détections brutes d'une variante (brut/test_onnxruntime_int8.json.gz, par
    exemple); `precision` vaut None pour la référence."""
    return f"_{moteur}_{precision or 'reference'}"


def commande_de_la_chaine(decoupage, modeles, taille_etape1, taille_etape2, suffixe, appareil, limite=None):
    """La commande qui fait passer la chaîne sur la validation puis sur le test, une image à la fois, dans un
    processus à elle. C'est celle du banc; les répétitions de l'étape 10 du journal lancent la même."""
    commande = [sys.executable, str(INFERER), "--decoupage", decoupage, "--partitions", "val", "test",
                "--etape1", str(modeles["etape1"]), "--etape2", str(modeles["etape2"]),
                "--taille-etape1", str(taille_etape1), "--taille-etape2", str(taille_etape2),
                "--suffixe", suffixe, "--appareil", str(appareil)]
    return commande + (["--limite", str(limite)] if limite else [])


def lancer(moteur, decoupage, precisions, appareil, taille_etape1=640, taille_etape2=640, fraction=0.5, limite=None,
           appareil_reference=None):
    """Mesure la référence PyTorch puis chaque précision du moteur; écrit resultats/<découpage>/<moteur>.json
    après chaque variante (une précision qui échoue ne fait pas perdre les autres) et rend le rapport.

    `appareil_reference` : le matériel des poids PyTorch de référence, quand ce n'est pas celui que l'on donne au
    moteur (Core ML choisit lui-même ses unités de calcul; sa référence tourne sur le GPU Apple)."""
    from .evaluation import charger_brut, evaluer, latence, resume_court

    dossier, poids, regles = DONNEES_YOLO / "decoupages" / decoupage, POIDS / decoupage, MOTEURS[moteur]
    appareil_reference = appareil if appareil_reference is None else appareil_reference
    etapes = {"etape1": ("etape1", taille_etape1), "etape2": (JEU_ETAPE2, taille_etape2)}
    rapport = {"decoupage": decoupage, "moteur": moteur, "materiel": nom_appareil(appareil, regles.get("unites")),
               "date": time.strftime("%Y-%m-%d %H:%M"), "versions": dict(versions(), **versions_moteur(moteur))}
    if appareil_reference != appareil:
        rapport["materiel_de_la_reference"] = nom_appareil(appareil_reference)
    formes = {}
    if regles.get("formes_fixes"):
        # étape 1 : la forme que la référence donne au modèle, pour les images des caméras (la chaîne) comme pour
        # celles du jeu de l'étape 1 (le mAP); étape 2 : le recadrage carré
        cameras, jeu = tailles_des_passages(decoupage), tailles_des_images(dossier, etapes["etape1"][0])
        formes = {"etape1": forme_fixe(cameras | jeu, taille_etape1), "etape2": (taille_etape2, taille_etape2)}
        rapport["formes_fixes"] = {"images_des_cameras": sorted(list(t) for t in cameras),
                                   "images_du_jeu_de_l_etape1": sorted(list(t) for t in jeu),
                                   **{etape: list(forme) for etape, forme in formes.items()}}
    if regles.get("calibration", True):
        calibrations = {jeu: fichier_calibration(dossier, jeu) for jeu, _ in etapes.values()}
        rapport["calibration_int8"] = {"partition": "train", "fraction": fraction,
                                       "images_disponibles": {jeu: n for jeu, (_, n) in calibrations.items()},
                                       "note": "aucune image de validation ni de test n'est lue par la calibration"}
    else:
        calibrations = {jeu: (None, 0) for jeu, _ in etapes.values()}
        rapport["calibration_int8"] = None
        rapport["int8"] = regles["int8"]
    rapport["variantes"] = {}
    if limite:
        rapport["limite_vues"] = limite          # essai rapide : pas une mesure à publier
    sortie = RESULTATS / decoupage / f"{moteur}.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)

    def mesurer_chaine(precision, modeles):
        suffixe = suffixe_brut(moteur, precision)
        code = subprocess.run(commande_de_la_chaine(decoupage, modeles, taille_etape1, taille_etape2, suffixe,
                                                    appareil_reference if precision is None else appareil,
                                                    limite)).returncode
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
                    modeles[etape] = poids / f"{jeu}_{precision}{regles['extension']}"
                    resultat[f"export_{etape}_s"] = exporter(poids / f"{jeu}.pt", moteur, precision,
                                                             formes.get(etape, taille), calibrations[jeu][0], fraction,
                                                             modeles[etape], appareil)
                    rapport["versions"].update(versions_moteur(moteur))
                resultat[etape] = mesurer_etape(modeles[etape], dossier / f"{jeu}.yaml", taille,
                                                appareil_reference if precision is None else appareil)
            if precision is not None and moteur == "coreml":
                resultat["unites_de_calcul"] = {etape: unites_de_calcul(modele) for etape, modele in modeles.items()}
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
