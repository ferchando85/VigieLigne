"""Le protocole de l'étape 5 (le budget de cadence avec Core ML), tel qu'il est écrit avant toute mesure : les poids
sont ceux de la chaîne publiée, les variantes sont fixées, le budget est celui des pages, et la grille de lecture
demande à la fois le 95e centile et tous les verdicts de la référence. Puis le banc qui fera la mesure : la grille
de lecture rend une lecture dans chaque cas, Core ML reçoit la forme que la référence donne au modèle, et la
commande ne mesure que dans l'environnement du protocole."""
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import quantification
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, DECOUPAGES, JEU_ETAPE2, RACINE, nom_appareil
from inspection.evaluation import BUDGET_MS, CADENCE, NB_CAMERAS
from inspection.quantification import QUANTIFICATION

PROTOCOLE = RACINE / "configs" / "latence_coreml.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


def test_seul_le_moteur_change_les_poids_sont_ceux_de_la_chaine_publiee(protocole):
    poids, mesure = protocole["poids"], protocole["mesure"]
    assert (poids["etape1"], poids["etape2"]) == ("etape1.pt", f"{JEU_ETAPE2}.pt")
    assert mesure["decoupage"] == DECOUPAGE_PAR_DEFAUT
    # la version citée est bien une version publiée, et elle contient ces deux fichiers
    publies = (RACINE / "configs" / "poids_publies.json").read_text()
    assert all(f'"{nom}"' in publies for nom in (poids["version"], poids["etape1"], poids["etape2"]))
    # le rapport s'écrit à côté des mesures de l'étape 0, dans un fichier à lui
    assert mesure["rapport"] == "coreml.json"


def test_les_variantes_et_la_reference_sont_fixees_d_avance(protocole):
    moteur, reference = protocole["moteur"], protocole["reference"]
    assert moteur["variantes"] == ["fp32", "fp16", "int8"] and set(moteur["variantes"]) <= set(QUANTIFICATION)
    assert moteur["formes"] == "fixes" and (moteur["taille_etape1"], moteur["taille_etape2"]) == (640, 640)
    # l'« INT8 » de Core ML est dit pour ce qu'il est : des poids sur 8 bits, sans image de calibration
    assert "palettisation" in moteur["int8"] and "aucune image" in moteur["int8"]
    assert reference == {"moteur": "PyTorch", "appareil": "mps", "meme_execution": True}
    # un environnement à part, pour ne pas toucher à celui des mesures publiées
    publiees = (RACINE / "requirements.txt").read_text()
    limite = tuple(int(n) for n in protocole["environnement"]["numpy_au_plus"].split("."))
    version = next(ligne.split("==")[1].split()[0] for ligne in publiees.splitlines() if ligne.startswith("numpy=="))
    assert tuple(int(n) for n in version.split(".")) > limite


def test_le_budget_est_celui_des_pages(protocole):
    budget = protocole["budget"]
    assert (budget["cameras"], budget["images_par_seconde"]) == (NB_CAMERAS, CADENCE)
    assert budget["ms_par_image"] == round(BUDGET_MS, 1)


def test_la_grille_de_lecture_demande_le_95e_centile_et_tous_les_verdicts(protocole):
    lecture = protocole["lecture"]
    test = json.loads((DECOUPAGES / f"{protocole['mesure']['decoupage']}.json").read_text())["splits"]["test"]
    assert lecture["centile"] == 95
    assert lecture["passages_de_test"] == lecture["memes_verdicts_requis"] == len(test)
    # trois lectures, qui couvrent tous les cas et ne se recouvrent pas
    assert {"tenu", "partage", "non_tenu"} <= set(lecture)
    assert "tous les verdicts" in lecture["tenu"] and "aucune de celles-là" in lecture["partage"]
    assert lecture["non_tenu"].startswith("aucune variante sous le budget")


def test_le_protocole_ne_promet_pas_plus_que_la_mesure():
    texte = PROTOCOLE.read_text()
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "n'est pas présentée comme temps\n#     réel" in texte and texte.count("temps") == 1
    for point in ("Ce qui sera publié, quoi qu'il arrive", "Ce que la mesure ne dira pas", "Une seule exécution complète"):
        assert point in texte, point


# ------------------------------------------------------------------ le banc, tel qu'il mesurera (sans Core ML ici)

def variante(p95, identiques=25, passages=25, mediane=None, budget=22.2):
    """Une variante d'un rapport du banc, réduite à ce que lit la grille de lecture."""
    return {"latence": {"chaine_sans_lecture": {"mediane": p95 - 5 if mediane is None else mediane, "p95": p95},
                        "budget_ms_par_image": budget, "tient_le_budget_p95": p95 <= BUDGET_MS},
            "accord_avec_la_reference": {"passages": passages, "verdicts_identiques": identiques}}


def rapport(**variantes):
    reference = {"latence": variante(26.0)["latence"]}             # la référence n'a pas d'accord avec elle-même
    return {"moteur": "coreml", "variantes": {quantification.REFERENCE: reference,
                                               **{f"coreml_{nom}": v for nom, v in variantes.items()}}}


def test_la_grille_de_lecture_rend_une_lecture_dans_chaque_cas(protocole):
    lire = quantification.lecture_du_budget
    # tenu : sous le budget au 95e centile ET tous les verdicts de la référence; la variante citée a le 95e centile le plus bas
    tenu = lire(rapport(fp32=variante(27.0), fp16=variante(18.0), int8=variante(16.0)))
    assert tenu == {"lecture": "tenu", "tiennent_le_budget": ["coreml_int8", "coreml_fp16"],
                    "sous_le_budget_avec_d_autres_verdicts": [], "variante_citee": "coreml_int8"}
    # une variante plus rapide qui change un verdict ne tient pas le budget : la citée est celle qui garde les verdicts
    mixte = lire(rapport(fp32=variante(27.0), fp16=variante(18.0), int8=variante(16.0, identiques=24)))
    assert (mixte["lecture"], mixte["variante_citee"]) == ("tenu", "coreml_fp16")
    assert mixte["sous_le_budget_avec_d_autres_verdicts"] == ["coreml_int8"]
    # partagé : la vitesse y est, pas les verdicts
    partage = lire(rapport(fp32=variante(27.0), fp16=variante(18.0, identiques=24), int8=variante(16.0, identiques=20)))
    assert (partage["lecture"], partage["tiennent_le_budget"]) == ("partagé", [])
    assert partage["sous_le_budget_avec_d_autres_verdicts"] == ["coreml_int8", "coreml_fp16"]
    # non tenu : aucune variante sous le budget au 95e centile, même avec une médiane dessous; on cite la plus proche
    non = lire(rapport(fp32=variante(30.0), fp16=variante(23.0, mediane=15.0), int8=variante(24.0)))
    assert (non["lecture"], non["variante_citee"], non["tiennent_le_budget"]) == ("non tenu", "coreml_fp16", [])
    # le budget se lit sur la valeur exacte (1000 / 45), pas sur son arrondi
    assert lire(rapport(fp16=variante(22.22)))["lecture"] == "tenu" and lire(rapport(fp16=variante(22.23)))["lecture"] == "non tenu"
    # une variante qui a échoué, ou dont l'accord n'a pas pu être calculé, ne tient rien; sans mesure, pas de lecture
    echec = rapport(fp16=variante(18.0), int8={"echec": "export impossible"})
    echec["variantes"]["coreml_fp16"].pop("accord_avec_la_reference")
    assert lire(echec)["lecture"] == "partagé"
    assert lire(rapport(fp16={"echec": "x"})) is None and lire({"variantes": {}}) is None
    # la grille du code est celle du protocole : trois lectures, et tous les verdicts exigés
    assert {tenu["lecture"], partage["lecture"], non["lecture"]} == {"tenu", "partagé", "non tenu"}
    assert protocole["lecture"]["memes_verdicts_requis"] == protocole["lecture"]["passages_de_test"]


def test_core_ml_recoit_la_forme_que_la_reference_donne_au_modele(tmp_path):
    from PIL import Image
    forme = quantification.forme_de_la_reference
    # les images des caméras de ConveyorAD (2456 x 1842 px) et leurs copies réduites mènent à la même forme
    assert forme(1842, 2456, 640) == forme(960, 1280, 640) == forme(240, 320, 640) == (480, 640)
    assert forme(640, 640, 640) == (640, 640) and forme(1080, 1920, 640) == (384, 640)      # complété au pas de 32
    # la forme se lit dans l'en-tête des fichiers; des images qui n'y mènent pas toutes arrêtent le banc
    for nom, taille in (("a.jpg", (320, 240)), ("b.jpg", (1280, 960)), ("c.jpg", (640, 360))):
        Image.new("RGB", taille).save(tmp_path / nom)
    (tmp_path / "etape1.yaml").write_text("path: .\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: connecteur\n")
    (tmp_path / "train.txt").write_text(f"{tmp_path / 'a.jpg'}\n")
    (tmp_path / "val.txt").write_text("b.jpg\n")                    # un chemin relatif se lit depuis le dossier du jeu
    (tmp_path / "test.txt").write_text("\n")
    tailles = quantification.tailles_des_images(tmp_path, "etape1")
    assert tailles == {(240, 320), (960, 1280)} and quantification.forme_fixe(tailles, 640) == (480, 640)
    with pytest.raises(ValueError, match="même forme"):
        quantification.forme_fixe(tailles | quantification.tailles_des_fichiers([tmp_path / "c.jpg"]), 640)


def test_le_moteur_core_ml_est_decrit_comme_dans_le_protocole(protocole, tmp_path):
    regles, moteur = quantification.MOTEURS[protocole["moteur"]["nom"]], protocole["moteur"]
    assert regles["formes_fixes"] and regles["options"] == {"dynamic": False} and not regles["calibration"]
    assert regles["int8"] == moteur["int8"]
    # l'export reçoit la forme (hauteur, largeur) et aucune donnée, quelle que soit la précision
    for precision in moteur["variantes"]:
        options = quantification.options_export("coreml", precision, (480, 640), None, 0.5, "cpu")
        assert options["imgsz"] == [480, 640] and options["format"] == "coreml" and options["batch"] == 1
        assert not {"data", "split", "fraction"} & set(options)
    # un modèle Core ML est un dossier : sa taille est celle de tous ses fichiers
    paquet = tmp_path / "etape1_fp16.mlpackage" / "Data"
    paquet.mkdir(parents=True)
    (paquet / "poids.bin").write_bytes(b"x" * 1000)
    (paquet.parent / "Manifest.json").write_bytes(b"y" * 24)
    assert quantification.octets(paquet.parent) == 1024 and quantification.octets(paquet / "poids.bin") == 1000
    # le matériel du rapport dit ce qui calcule : Core ML choisit, Ultralytics demande le processeur et le moteur neuronal
    assert nom_appareil("cpu", regles["unites"]).endswith("(processeur et moteur neuronal)")
    assert nom_appareil("cpu").endswith("(processeur)")


def test_la_commande_refuse_de_mesurer_hors_de_l_environnement_du_protocole(protocole):
    from scripts import banc_coreml
    complet = {"coremltools": "9.0", "numpy": protocole["environnement"]["numpy_au_plus"], "scikit-learn": "1.9.1"}
    assert banc_coreml.ce_qui_manque(protocole, ("Darwin", "arm64"), complet) == []
    assert "macOS" in banc_coreml.ce_qui_manque(protocole, ("Linux", "x86_64"), complet)[0]
    # le numpy des mesures publiées est trop récent pour l'export Core ML : la commande le dit au lieu de le remplacer
    publie = next(ligne.split("==")[1].split()[0] for ligne in (RACINE / "requirements.txt").read_text().splitlines()
                  if ligne.startswith("numpy=="))
    manques = banc_coreml.ce_qui_manque(protocole, ("Darwin", "arm64"), dict(complet, numpy=publie, coremltools=None))
    assert len(manques) == 2 and "coremltools" in manques[0] and publie in manques[1]
    assert banc_coreml.nombres("2.15.0+cu132") == (2, 15, 0)
    # elle lit ses variantes et sa référence dans le protocole, et n'offre aucun autre réglage que l'essai rapide
    source = (RACINE / "scripts" / "banc_coreml.py").read_text()
    assert source.count("add_argument(") == 1 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    assert 'moteur["variantes"]' in source and 'protocole["reference"]["appareil"]' in source
    # et son environnement est celui que le protocole nomme
    exigences = (RACINE / protocole["environnement"]["fichier"]).read_text()
    assert f"numpy=={protocole['environnement']['numpy_au_plus']}" in exigences and "coremltools==" in exigences
