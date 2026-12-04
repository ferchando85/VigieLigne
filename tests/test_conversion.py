import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGES
from inspection.conveyorad import charger_decoupage, connecteurs_ok, groupe_physique, iterer_vues
from scripts import conveyorad_vers_yolo
from tests.imitation import IMAGES, PASSAGES, fabriquer


def test_lecture_d_un_passage_types_de_defaut_et_compteur_commun(tmp_path):
    fabriquer(tmp_path)
    vues = list(iterer_vues(tmp_path, PASSAGES["test"]))
    assert [v.camera for v in vues] == ["camera_0", "camera_1", "camera_2"] * 2
    nok = vues[0]
    assert nok.etiquette == "NOK" and nok.condition == "inc_speed" and nok.piece == "2"
    assert nok.types_defaut() == ["missing_screw"] and vues[2].types_defaut() == []   # la caméra 2 ne voit pas le défaut
    assert [img.numero for img in nok.images] == [img.numero for img in vues[1].images]  # même instant, même numéro
    assert vues[3].etiquette == "OK" and vues[3].piece == "-"


def test_conversion_ecrit_les_jeux_yolo_et_respecte_le_decoupage(tmp_path, monkeypatch):
    decoupage = fabriquer(tmp_path / "brut")
    sortie = tmp_path / "yolo"
    monkeypatch.setattr(sys, "argv", ["conveyorad_vers_yolo.py", "--racine", str(tmp_path / "brut"), "--decoupages",
                                      str(decoupage), "--sortie", str(sortie), "--taille-etape1", "160",
                                      "--taille-etape2", "64", "--processus", "1"])
    monkeypatch.setattr(conveyorad_vers_yolo, "RESULTATS", tmp_path / "resultats")   # pas dans les mesures du dépôt
    conveyorad_vers_yolo.main()
    resume = json.loads((tmp_path / "resultats" / "imitation" / "donnees.json").read_text())
    assert resume["partitions"]["train"]["passages"] == 2 and resume["partitions"]["train"]["images"] == 6 * IMAGES
    dossier = sortie / "decoupages" / "imitation"
    inventaire = json.loads((dossier / "passages.json").read_text())
    assert inventaire["resume"]["train"] == {"passages": 2, "ok": 1, "nok": 1, "images": 6 * IMAGES,
                                             "avec_piece": 6 * IMAGES, "recadrages": 6 * IMAGES,
                                             "recadrages_avec_defaut": 2 * IMAGES, "defauts": 2 * IMAGES}
    # chaque liste ne contient que les passages de sa partition : aucune image d'une pièce de test à l'entraînement
    for partition, cles in PASSAGES.items():
        for jeu in ("etape1", "etape2", "etape2_type", "direct"):
            fichiers = (dossier / f"{jeu}_{partition}.txt").read_text().splitlines()
            assert len(fichiers) == 6 * IMAGES
            assert all(any(cle.replace("/", "__") in f for cle in cles) for f in fichiers)
    exemple = Path((dossier / "etape2_type_train.txt").read_text().splitlines()[0])
    assert cv2.imread(str(exemple)).shape == (64, 64, 3)
    classe, cx, cy, largeur, hauteur = (sortie / "etape2_type" / "labels" / f"{exemple.stem}.txt").read_text().split()
    assert classe == "1"                                   # vis_manquante dans [fente_brisee, vis_manquante, marque_encre]
    assert all(0 < float(v) < 1 for v in (cx, cy, largeur, hauteur))
    assert (sortie / "etape2" / "labels" / f"{exemple.stem}.txt").read_text().split()[0] == "0"   # une seule classe
    complete = cv2.imread(str(sortie / "etape1" / "images" / f"{exemple.stem}.jpg"))
    assert max(complete.shape[:2]) == 160
    assert "names:\n  0: fente_brisee\n  1: vis_manquante\n  2: marque_encre" in (dossier / "etape2_type.yaml").read_text()
    assert (sortie / "direct" / "images").is_symlink()     # mêmes images que l'étape 1 : un lien, pas une copie


def test_decoupages_officiels_separes_par_piece_physique():
    """Le cœur de la méthode : aucune pièce physique défectueuse (et, dans les plis, aucun connecteur conforme)
    n'est à la fois dans l'apprentissage ou la validation et dans le test."""
    fichiers = sorted(DECOUPAGES.glob("supervised_all*.json"))
    assert len(fichiers) == 5
    for fichier in fichiers:
        partitions, meta = charger_decoupage(fichier)
        cles = [c for liste in partitions.values() for c in liste]
        assert len(cles) == len(set(cles)) >= 45, fichier.name           # chaque passage dans une seule partition

        def groupes(partition):
            return {groupe_physique(c) for c in partitions[partition] if "/NOK/" in c}

        assert not (groupes("train") | groupes("val")) & groupes("test"), fichier.name
        connecteurs = connecteurs_ok(meta)
        if connecteurs:                                                    # plis de validation croisée
            def conformes(partition):
                return {connecteurs[c] for c in partitions[partition] if "/OK/" in c}
            assert not (conformes("train") | conformes("val")) & conformes("test"), fichier.name
    # les 4 plis testent chaque passage conforme une fois, et les mêmes passages défectueux
    plis = [charger_decoupage(f)[0]["test"] for f in fichiers if "fold" in f.name]
    conformes = [c for test in plis for c in test if "/OK/" in c]
    assert len(conformes) == len(set(conformes)) == 14
    assert len({tuple(sorted(c for c in test if "/NOK/" in c)) for test in plis}) == 1
