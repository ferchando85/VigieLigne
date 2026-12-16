"""Ce qui entoure la chaîne : commande unique, calibration INT8 sans fuite, notebook, dépendances, secrets."""
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
import numpy as np
import pytest

import reproduire
from inspection import quantification
from scripts import fabriquer_notebook, verifier_secrets


def test_la_commande_unique_enchaine_toutes_les_etapes_et_ses_scripts_existent():
    options = type("Options", (), {"plis": True, "ablations": True, "simuler": True})()
    scripts = [c[0] for etape in reproduire.ETAPES for c in reproduire.commandes(etape, options)]
    for attendu in ("telecharger_conveyorad", "conveyorad_vers_yolo", "entrainer", "inferer_passages",
                    "evaluer_passages", "comparer_suiveurs", "ablations", "agreger_plis", "mesurer_latence",
                    "mesurer_mouvement", "inspecter_en_direct", "banc_onnxruntime", "banc_tensorrt", "generer_medias",
                    "tracer_graphiques", "inferer_derive", "cycle_mlops", "tracer_cycle", "tracer_journal",
                    "remplir_readme"):
        assert f"scripts/{attendu}.py" in scripts, attendu
    assert all((RACINE / s).is_file() for s in scripts), [s for s in scripts if not (RACINE / s).is_file()]
    # l'entraînement vient après la conversion, l'évaluation après l'inférence
    assert scripts.index("scripts/conveyorad_vers_yolo.py") < scripts.index("scripts/entrainer.py") \
        < scripts.index("scripts/inferer_passages.py") < scripts.index("scripts/evaluer_passages.py")
    sortie = subprocess.run([sys.executable, "reproduire.py", "--simuler", "--jusqua", "convertir"], cwd=RACINE,
                            capture_output=True, text=True, check=True).stdout
    assert "telecharger_conveyorad.py" in sortie and "entrainer.py" not in sortie
    # l'étape « evaluer » se refait sans GPU ni jeu de données : le traitement en ligne n'y est que rejoué
    evaluer = reproduire.commandes("evaluer", options)
    assert ["scripts/inspecter_en_direct.py", "--decoupage", reproduire.DECOUPAGE_PAR_DEFAUT, "--rejouer"] in evaluer
    assert all("--rejouer" in c for c in evaluer if c[0].endswith("inspecter_en_direct.py"))
    # le cycle MLOps vient après l'inférence de son flux; « --depuis cycle » ne demande ni GPU ni jeu de données
    assert scripts.index("scripts/inferer_derive.py") < scripts.index("scripts/cycle_mlops.py") \
        < scripts.index("scripts/tracer_cycle.py") < scripts.index("scripts/remplir_readme.py")
    apres = [c[0] for etape in reproduire.ETAPES[reproduire.ETAPES.index("cycle"):] for c in reproduire.commandes(etape, options)]
    # les figures du journal sont retracées juste avant les pages qui les montrent : elles lisent aussi le cycle
    assert apres == ["scripts/cycle_mlops.py", "scripts/tracer_cycle.py"] * 2 + ["scripts/tracer_journal.py",
                                                                              "scripts/remplir_readme.py"]
    # le second scénario est rejoué, jamais réentraîné, par la commande unique : aucun de ses entraînements n'y figure
    second = [c for c in reproduire.commandes("cycle", options) if "--scenario" in c]
    assert [c[0] for c in second] == ["scripts/cycle_mlops.py", "scripts/tracer_cycle.py"]
    assert all(c[c.index("--scenario") + 1] == "reentrainement" and "--entrainer" not in c for c in second)
    toutes = [c for etape in reproduire.ETAPES for c in reproduire.commandes(etape, options)]
    assert not any("etapes_depart" in c or "etapes_reentrainement" in c for c in toutes)
    # le challenger du scénario est entraîné avec les poids que configs/cycle_mlops.toml attend
    from inspection.cycle import charger_reglages
    entrainements = [c for c in reproduire.commandes("entrainer", options) if "--suffixe" in c]
    assert [c[c.index("--jeu") + 1] + c[c.index("--suffixe") + 1] for c in entrainements] \
        == [charger_reglages()["versions"]["ecourtee"]["etape2"]]


def test_la_calibration_int8_ne_lit_que_l_entrainement(tmp_path):
    import yaml
    (tmp_path / "etape1.yaml").write_text("path: .\ntrain: etape1_train.txt\nval: etape1_val.txt\n"
                                          "test: etape1_test.txt\nnames:\n  0: connecteur\n")
    (tmp_path / "etape1_train.txt").write_text("a.jpg\nb.jpg\nc.jpg\n")
    fichier, images = quantification.fichier_calibration(tmp_path, "etape1")
    donnees = yaml.safe_load(fichier.read_text())
    assert donnees["train"] == donnees["val"] == donnees["test"] == "etape1_train.txt" and images == 3
    assert donnees["names"] == {0: "connecteur"}
    # les moteurs qui calibrent reçoivent ce fichier et la partition d'entraînement; hors INT8, aucune donnée n'est lue
    for moteur, regles in quantification.MOTEURS.items():
        int8 = quantification.options_export(moteur, "int8", 640, fichier, 0.5, "cpu")
        assert int8["format"] == regles["format"] and int8["quantize"] == 8
        if regles.get("calibration", True):
            assert int8["data"] == str(fichier) and int8["split"] == "train"
        else:                                  # Core ML : des poids sur 8 bits, sans calibration, donc sans image
            assert not {"data", "split", "fraction"} & set(int8) and "aucune image" in regles["int8"]
        for precision in ("fp32", "fp16"):
            assert "data" not in quantification.options_export(moteur, precision, 640, fichier, 0.5, "cpu")
    assert [m for m, regles in quantification.MOTEURS.items() if not regles.get("calibration", True)] == ["coreml"]


def test_le_banc_compare_chaque_variante_a_la_reference_passage_par_passage():
    reference = [{"cle": "a", "verdict": "NOK", "score": 0.80}, {"cle": "b", "verdict": "OK", "score": 0.10},
                 {"cle": "c", "verdict": "NON_CONCLUANT", "score": None}]
    variante = [{"cle": "a", "verdict": "NOK", "score": 0.70}, {"cle": "b", "verdict": "NOK", "score": 0.50},
                {"cle": "c", "verdict": "NON_CONCLUANT", "score": None}]
    bilan = quantification.accord(reference, variante)
    assert bilan == {"passages": 3, "verdicts_identiques": 2, "ecart_de_score_max": 0.4, "ecart_de_score_moyen": 0.25}
    assert quantification.accord(reference, reference)["verdicts_identiques"] == 3
    # sur un vrai bilan d'évaluation : une variante identique à la référence donne les mêmes verdicts partout
    from inspection.evaluation import evaluer
    from tests.imitation import PASSAGES, vues_brutes
    passages = quantification.passages_du_bilan(evaluer(vues_brutes("val"), vues_brutes("test")))
    assert [p["cle"] for p in passages] == PASSAGES["test"] and all(p["verdict"] in ("OK", "NOK") for p in passages)
    assert quantification.accord(passages, passages) == {"passages": len(passages), "verdicts_identiques": len(passages),
                                                         "ecart_de_score_max": 0.0, "ecart_de_score_moyen": 0.0}


def test_un_echec_du_banc_est_note_sans_chemin_de_la_machine():
    message = quantification.sans_chemins(
        "FileNotFoundError: '/Users/utilisateur/Mon Dossier/poids/etape1.onnx' introuvable, voir /home/utilisateur/depot/a.yaml "
        "et C:\\Users\\utilisateur\\b.engine; taux 3/4, fichier poids/etape2.pt, https://exemple.org/a/b")
    assert "utilisateur" not in message and "Mon Dossier" not in message
    assert "'etape1.onnx'" in message and "a.yaml" in message and "b.engine" in message
    assert "3/4" in message and "poids/etape2.pt" in message and "https://exemple.org/a/b" in message


def test_le_notebook_kaggle_est_a_jour_et_valide():
    import nbformat
    fichier = RACINE / "notebooks" / "vigieligne_kaggle_t4.ipynb"
    carnet = nbformat.read(str(fichier), as_version=4)
    nbformat.validate(carnet)
    source = "\n".join(c.source for c in carnet.cells)
    assert "banc_tensorrt.py" in source and "nvidia-smi" in source
    assert not any(c.get("outputs") for c in carnet.cells if c.cell_type == "code")   # livré sans sorties
    neuf = fabriquer_notebook.fabriquer()                   # le fichier livré est bien celui que le script produit
    assert [c.source for c in neuf.cells] == [c.source for c in carnet.cells]
    # les versions installées par le notebook sont celles du dépôt
    import re
    figees = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", (RACINE / "requirements.txt").read_text(), flags=re.M))
    installees = re.findall(r"([A-Za-z0-9_.-]+)==([0-9][^\s\"']*)", "\n".join(l for l in source.splitlines() if "pip install" in l))
    assert len(installees) >= 9 and all(figees.get(nom) == version for nom, version in installees), installees


def test_les_dependances_sont_figees():
    lignes = [x.split("#")[0].strip() for x in (RACINE / "requirements.txt").read_text().splitlines()]
    paquets = [x for x in lignes if x]
    assert len(paquets) >= 10 and all("==" in x for x in paquets)
    assert "albumentations==2.0.8" in paquets                 # dernière version sous licence MIT
    # les paquets GPU sont figés eux aussi, aux versions qui ont tourné sur le GPU de la mesure
    gpu = [x.split("#")[0].strip() for x in (RACINE / "requirements-gpu.txt").read_text().splitlines()]
    assert [x for x in gpu if x] and all("==" in x for x in gpu if x)
    # ceux de Core ML aussi; leur numpy est plus ancien que celui des mesures publiées, d'où l'environnement à part
    coreml = [x.split("#")[0].strip() for x in (RACINE / "requirements-coreml.txt").read_text().splitlines()]
    assert [x for x in coreml if x] and all("==" in x for x in coreml if x)
    numpy = {nom: x.split("==")[1] for nom, lot in (("publie", paquets), ("coreml", coreml)) for x in lot
             if x.startswith("numpy==")}
    assert numpy["coreml"] != numpy["publie"] and "numpy==" + numpy["coreml"] not in paquets


def test_le_detecteur_de_secrets_voit_ce_qu_il_doit_voir():
    faux_jeton = "hf_" + "A1b2C3d4E5" * 4
    sale = "\n".join([f"jeton = {faux_jeton}", "contact : utilisateur@" + "entreprise.ca",
                      "chemin : /Users/" + "prenom/projet", "hote : 192.168." + "1.20", "poste-atelier" + ".local"])
    noms = {nom for _, _, nom, _ in verifier_secrets.examiner(sale, "essai", [])}
    assert noms == {"jeton Hugging Face", "courriel", "chemin personnel", "adresse IP", "nom de machine"}
    propre = ("opencv-python==5.1.0.95\nseuil = 0.416\nvoir https://huggingface.co/datasets/ALeclerc/ConveyorAD\n"
              '  "tensorrt": "10.16.1.11",\n')            # un numéro de version à quatre nombres, dans un rapport JSON
    assert verifier_secrets.examiner(propre, "essai", []) == []
    assert verifier_secrets.examiner('  "hote": "10.16.' + '1.11",', "essai", [])[0][2] == "adresse IP"
    assert verifier_secrets.examiner("Ne pas publier : Projet Secret", "essai", ["projet secret"])[0][2] == "terme privé"
    # le message d'un commit passe par la même recherche; les lignes d'aide de git (#) n'en font pas partie
    message = "Titre du commit\n\nSuivi : Projet Secret\n# Projet Secret, dans une ligne d'aide\n"
    assert [(n, nom) for _, n, nom, _ in verifier_secrets.examiner_message(message, ["projet secret"])] == [(3, "terme privé")]
    assert verifier_secrets.examiner_message("Titre du commit\n\nRien à signaler.\n", ["projet secret"]) == []


def test_le_detecteur_de_secrets_lit_les_metadonnees_des_medias_et_non_leurs_pixels(tmp_path):
    """Un terme court dans un commentaire de GIF ou de JPEG, dans une étiquette de PNG ou dans les métadonnées d'un
    WebP est une fuite; dans les pixels, un hasard."""
    from PIL import Image, PngImagePlugin
    hasard = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    hasard[0, :3] = [ord(c) for c in "abc"]              # « abc » écrit dans les pixels eux-mêmes
    etiquettes = PngImagePlugin.PngInfo()
    etiquettes.add_text("Author", "abc")
    cas = {}
    for nom, options in (("propre.gif", {}), ("commente.gif", {"comment": b"fait par abc"}),
                         ("propre.png", {}), ("etiquete.png", {"pnginfo": etiquettes}),
                         ("propre.jpg", {}), ("commente.jpg", {"comment": b"fait par abc"}),
                         ("propre.webp", {}), ("commente.webp", {"xmp": b"fait par abc"})):
        Image.fromarray(hasard, "L").save(tmp_path / nom, **options)
        fichier = tmp_path / nom
        cas[nom] = verifier_secrets.examiner(verifier_secrets.lire(fichier), nom, ["abc"], binaire=True,
                                             metadonnees=verifier_secrets.hors_pixels(fichier))
    assert cas["propre.gif"] == [] and cas["propre.png"] == [] and cas["propre.jpg"] == [] and cas["propre.webp"] == []
    assert len(cas["commente.gif"]) == 1 and len(cas["etiquete.png"]) == 1 and len(cas["commente.jpg"]) == 1
    assert len(cas["commente.webp"]) == 1
    # d'un WebP animé, on ne garde que les morceaux qui portent du texte : beaucoup moins que le fichier
    anime = tmp_path / "anime.webp"
    Image.fromarray(hasard, "L").save(anime, save_all=True, append_images=[Image.fromarray(hasard[::-1].copy(), "L")],
                                      duration=100, lossless=True, quality=0, method=0)
    assert Image.open(anime).n_frames == 2
    assert len(verifier_secrets.hors_pixels(anime)) < anime.stat().st_size / 10
    # un WebP tronqué n'est pas découpé : il est rendu en entier
    tronque = tmp_path / "tronque.webp"
    tronque.write_bytes(anime.read_bytes()[:-20])
    assert len(verifier_secrets.hors_pixels(tronque)) > anime.stat().st_size / 2
    # d'un JPEG, on ne garde que les segments qui portent du texte : beaucoup moins que le fichier
    assert len(verifier_secrets.hors_pixels(tmp_path / "propre.jpg")) < (tmp_path / "propre.jpg").stat().st_size / 10
    brut = tmp_path / "brut.png"                         # PNG sans compression : les pixels y sont lisibles
    Image.fromarray(hasard, "L").save(brut, compress_level=0)
    assert b"abc" in brut.read_bytes() and "abc" not in verifier_secrets.hors_pixels(brut).lower()
    # un terme long reste cherché dans tout le fichier, même hors des métadonnées
    assert verifier_secrets.examiner("xx projet secret xx", "f.gif", ["projet secret"], binaire=True, metadonnees="")


def test_les_poids_a_partager_ne_gardent_aucun_chemin_absolu():
    from types import SimpleNamespace

    from scripts.preparer_poids import nettoyer, sans_chemin
    assert sans_chemin("/home/utilisateur/donnees/etape1.yaml") == "etape1.yaml"
    assert sans_chemin("~/executions/supervised_all/") == "supervised_all"
    assert sans_chemin("yolo26n.pt") == "yolo26n.pt" and sans_chemin(640) == 640 and sans_chemin(None) is None
    modele = SimpleNamespace(args={"data": "/home/utilisateur/etape1.yaml", "imgsz": 640})
    point = nettoyer({"train_args": {"project": "/home/utilisateur/executions", "epochs": 30}, "model": modele,
                      "ema": None, "git": {"root": "/home/utilisateur/depot", "branch": "main"}})
    assert point["train_args"] == {"project": "executions", "epochs": 30}
    assert modele.args == {"data": "etape1.yaml", "imgsz": 640} and point["git"] == {"root": None, "branch": None}
    # les poids de départ pris dans un autre dossier que celui du lancement : le modèle en note le chemin complet
    ailleurs = SimpleNamespace(args={"imgsz": 640}, pt_path="/home/utilisateur/cache/poids/yolo26n.pt")
    sur_place = SimpleNamespace(args={"imgsz": 640}, pt_path="yolo26n.pt")
    nettoyer({"model": ailleurs, "ema": sur_place})
    assert ailleurs.pt_path == sur_place.pt_path == "yolo26n.pt"


def test_le_depot_ne_contient_ni_donnees_ni_poids():
    if not (RACINE / ".git").exists():
        pytest.skip("copie sans git (archive, image Docker)")
    suivis = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=RACINE, capture_output=True,
                            text=True, check=True).stdout.split("\n")
    interdits = [f for f in suivis if f.endswith((".pt", ".engine", ".onnx", ".env")) or f.startswith(
        ("conveyorad_data/", "donnees/", "poids/", "executions/")) or f == "PLAN.md"]
    assert interdits == []
    ignore = (RACINE / ".gitignore").read_text()
    assert all(motif in ignore for motif in ("conveyorad_data/", "poids/", "*.pt", "*.engine", ".env", "PLAN.md"))
    # le registre MLflow et l'état de Prefect restent sur la machine : ni base, ni artefacts dans le dépôt
    assert all(motif in ignore for motif in ("registre/", "orchestration/", "mlruns/", "mlflow.db"))
    assert [f for f in suivis if f.endswith((".db", ".sqlite")) or f.startswith(("registre/", "orchestration/", "mlruns/"))] == []
