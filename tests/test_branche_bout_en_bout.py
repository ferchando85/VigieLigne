"""La commande de la branche d'anomalies, de bout en bout, sur un petit jeu de données fabriqué au format de
ConveyorAD : repérage de la pièce, banque, seuil, test, contrôle de l'encre, fichiers écrits et conclusion.
L'étape 1 et le réseau sont remplacés par des doublures (aucun poids, aucun téléchargement)."""
import copy
import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")

from inspection.branche_anomalies import PRINCIPALE, SECONDAIRE, charger_protocole  # noqa: E402
from scripts import branche_anomalies as commande  # noqa: E402
from tests.test_anomalie import PetitReseau, scene  # noqa: E402

CAMERAS, IMAGES = ("camera_0", "camera_1", "camera_2"), 6
OK_1, OK_2, OK_VAL, OK_TEST = (f"connector/OK/nominal/-/exp_ok{i}" for i in range(4))
NOK_VAL, NOK_VIS, NOK_ENCRE = "connector/NOK/nominal/1/exp_v", "connector/NOK/nominal/2/exp_t", "connector/NOK/nominal/8/exp_e"
TACHE = (540, 420)                              # le point d'encre de la pièce 8, visible de la caméra 1 seulement


def ecrire_passage(racine, cle, graine, gros_defaut=False, encre=False):
    objet, etiquette, condition, piece, passage = cle.split("/")
    dossier = racine / objet / etiquette / condition / ("" if piece == "-" else piece) / passage
    for c, camera in enumerate(CAMERAS):
        (dossier / camera).mkdir(parents=True)
        images, annotations = [], []
        for n in range(IMAGES):
            decalage = (8 * n - 20, 6 * c)
            tache = (TACHE[0] + decalage[0], TACHE[1] + decalage[1]) if encre and camera == "camera_1" and n >= 2 else None
            image, boite = scene(graine * 100 + c * 10 + n, tache=tache, decalage=decalage)
            if gros_defaut:                                              # un grand trou sombre, sur les trois caméras
                image[boite[1] + 60:boite[1] + 200, boite[0] + 80:boite[0] + 260] = 10
            cv2.imwrite(str(dossier / camera / f"{n}.jpg"), image)
            masque = np.zeros(image.shape[:2], np.uint8)
            masque[boite[1]:boite[3], boite[0]:boite[2]] = 255
            cv2.imwrite(str(dossier / camera / f"{n}_bg.png"), masque)
            if etiquette == "NOK":
                types = np.zeros(image.shape[:2], np.uint8)
                if tache:
                    types[tache[1] - 12:tache[1] + 12, tache[0] - 12:tache[0] + 12] = 6     # petits points d'encre
                cv2.imwrite(str(dossier / camera / f"{n}_type.png"), types)
            images.append({"id": n, "file_name": f"{n}.jpg"})
            annotations.append({"image_id": n, "category_id": 1, "bbox": [boite[0], boite[1], boite[2] - boite[0], boite[3] - boite[1]]})
        (dossier / camera / "annotations.json").write_text(json.dumps({"images": images, "annotations": annotations}))


class Etape1Doublure:
    """Repère la pièce par sa clarté sur le fond sombre : une boîte, comme le ferait l'étape 1."""

    def __init__(self, *_, **__):
        pass

    def predict(self, image, **_):
        ys, xs = np.nonzero(image.max(2) > 90)
        boite = torch.tensor([[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]])
        return [type("Resultat", (), {"boxes": type("Boites", (), {"xyxy": boite, "conf": torch.tensor([0.9])})()})()]


@pytest.fixture
def experience(tmp_path, monkeypatch):
    racine = tmp_path / "donnees"
    for graine, cle in enumerate((OK_1, OK_2, OK_VAL, OK_TEST)):
        ecrire_passage(racine, cle, graine)
    ecrire_passage(racine, NOK_VAL, 10, gros_defaut=True)
    ecrire_passage(racine, NOK_VIS, 11, gros_defaut=True)
    ecrire_passage(racine, NOK_ENCRE, 12, encre=True)
    decoupage = {"name": "base", "splits": {"train": [OK_1, OK_2, NOK_VAL.replace("exp_v", "exp_entrainement")],
                                            "val": [OK_VAL, NOK_VAL], "test": [OK_TEST, NOK_VIS, NOK_ENCRE]}}
    protocole = copy.deepcopy(charger_protocole())
    protocole["branche"].update(decoupage="base", plis=["pli0"])
    protocole["sous_echantillon"].update(part=0.25, dimension_projection=16)
    monkeypatch.setattr(commande, "lire_decoupage", lambda nom: decoupage)
    monkeypatch.setattr(commande, "POIDS", tmp_path / "poids")
    monkeypatch.setattr(commande, "RESULTATS", tmp_path / "resultats")
    for nom in ("base", "pli0"):
        (tmp_path / "poids" / nom).mkdir(parents=True)
        (tmp_path / "poids" / nom / "etape1.pt").write_bytes(b"doublure")
    import ultralytics
    monkeypatch.setattr(ultralytics, "YOLO", Etape1Doublure)
    return protocole, racine, tmp_path


def mesurer_la_base(experience, monkeypatch):
    """Lance la mesure du découpage de base, à côté d'une chaîne « publiée » qui accepte la pièce à l'encre."""
    from inspection.anomalie import Descripteur
    protocole, racine, dossier = experience
    monkeypatch.setattr(commande, "Descripteur", lambda reglages, appareil: Descripteur(reglages, appareil, PetitReseau()))
    (dossier / "resultats" / "base").mkdir(parents=True)
    (dossier / "resultats" / "base" / "evaluation.json").write_text(json.dumps({"passages_test": [
        {"cle": OK_TEST, "verite": "OK", "verdict": "OK", "groupe": "ok3", "types_defaut": []},
        {"cle": NOK_VIS, "verite": "NOK", "verdict": "NOK", "groupe": "2", "types_defaut": ["missing_screw"]},
        {"cle": NOK_ENCRE, "verite": "NOK", "verdict": "OK", "groupe": "7+8", "types_defaut": ["ink_mark"]}]}))
    mesures, vues = commande.mesurer(protocole, "base", racine, "cpu")
    commande.ecrire(protocole, "base", mesures, vues)
    return mesures, vues


def test_la_commande_mesure_un_decoupage_et_conclut(experience, monkeypatch):
    protocole, racine, dossier = experience
    mesures, vues = mesurer_la_base(experience, monkeypatch)

    # la banque : les 2 passages conformes d'entraînement, rien d'autre; une fenêtre par caméra
    assert mesures["banque"]["passages"] == [OK_1, OK_2]
    for camera in CAMERAS:
        resume = mesures["banque"]["cameras"][camera]
        assert resume["cote_de_fenetre"] == 500 and resume["images"] == 2 * IMAGES       # plus grand côté 400 x 1,25
        assert resume["zones_gardees"] == round(resume["zones_vues"] * 0.25)
    # les verdicts : le seuil vient de la validation, le gros défaut et le point d'encre ressortent
    principale = mesures[PRINCIPALE]
    assert principale["seuil"]["passages_ok"] == 1 and principale["seuil"]["passages_nok"] == 1
    verdicts = {p["cle"]: p["verdict"] for p in principale["passages_test"]}
    assert verdicts[OK_TEST] == "OK" and verdicts[NOK_VIS] == "NOK"
    assert set(mesures[SECONDAIRE]) == set(principale) and mesures["latence"]["images"] == 5 * 3 * IMAGES - 5
    # le contrôle de l'encre : la caméra 1 voit le point, et la zone la plus anormale est dessus
    encre = mesures["encre"]
    assert [p["cle"] for p in encre["passages"]] == [NOK_ENCRE] and encre["images"] == 3
    assert encre["passages"][0]["camera_decisive"] == "camera_1" and encre["sur_l_encre"] == 3
    assert encre["auroc_des_pixels"]["camera_1"]["images"] == IMAGES - 2
    assert encre["auroc_des_pixels"]["camera_1"]["mediane"] > 0.9
    assert encre["auroc_des_pixels"]["camera_0"] == {"images": 0, "mediane": None}       # l'encre n'y est pas visible
    # la chaîne et la branche ensemble
    ensemble = mesures["avec_la_chaine"]
    assert ensemble["chaine_seule"]["7+8"]["acceptes"] == 1
    assert ensemble["ensemble"]["7+8"]["rejetes"] == (1 if verdicts[NOK_ENCRE] == "NOK" else 0)
    assert ensemble["ensemble"]["conformes"]["rejetes"] == 0
    # les fichiers : mesures lisibles, notes brutes par image, carte gardée pour les images qui font le score
    ecrit = dossier / "resultats" / "base" / "branche_anomalies"
    assert json.loads((ecrit / "branche.json").read_text())["meta"]["decoupage"] == "base"
    with gzip.open(ecrit / "brut.json.gz", "rt", encoding="utf-8") as f:
        brut = json.load(f)
    assert len(brut["vues"]) == 5 * 3 and all(len(v["images"]) == IMAGES for v in brut["vues"])
    avec_carte = [i for v in brut["vues"] for i in v["images"] if "carte" in i]
    assert len(avec_carte) == 3 and len(avec_carte[0]["carte"]) == 32 and avec_carte[0]["fenetre"]["cote"] == 500

    # la conclusion : sans le pli, pas de conclusion; avec lui, la grille se lit
    conclusion = commande.conclure_l_experience(protocole)
    assert conclusion[PRINCIPALE]["conclusion"] is None and conclusion["plis_mesures"] == []
    commande.ecrire(protocole, "pli0", mesures, vues)
    conclusion = commande.conclure_l_experience(protocole)
    assert conclusion["plis_mesures"] == ["pli0"] and conclusion[PRINCIPALE]["conclusion"] is not None
    assert conclusion[PRINCIPALE]["conformes_jamais_vues_rejetees"] == 0 and conclusion[PRINCIPALE]["part_sur_l_encre"] == 1.0
    assert json.loads((ecrit / "conclusion.json").read_text())["decoupage"] == "base"


def test_sans_l_etape_1_du_decoupage_la_commande_dit_quoi_entrainer(experience):
    protocole, racine, dossier = experience
    (dossier / "poids" / "base" / "etape1.pt").unlink()
    with pytest.raises(SystemExit, match="entrainer.py --jeu etape1 --decoupage base"):
        commande.mesurer(protocole, "base", racine, "cpu")


def test_la_page_se_remplit_avec_les_fichiers_de_la_commande(experience, monkeypatch):
    """Les blocs de docs/branche_anomalies.md et la phrase des limites, écrits avec les fichiers que la commande
    vient de produire : rien avant la mesure, puis chaque lecture possible de la grille."""
    from scripts import remplir_readme as page
    protocole, racine, dossier = experience
    # le protocole de la première expérience est celui de ce test; celui de la seconde reste le vrai, non mesuré ici
    monkeypatch.setattr(page, "charger_protocole", lambda chemin=None: charger_protocole(chemin) if chemin else protocole)
    monkeypatch.setattr(page, "lire_decoupage", commande.lire_decoupage)
    m = page.Mesures("base", dossier / "resultats", dossier / "medias")
    sections = list(page.SECTIONS_ANOMALIES)

    # avant toute mesure : le protocole se lit déjà, le reste est « à mesurer », et les limites ne disent rien
    tableau = page.bloc_anomalies(m, "protocole")
    assert "PatchCore" in tableau and "`wide_resnet50_2`" in tableau and "à mesurer" not in tableau.lower()
    assert "Les 2 passages conformes d'entraînement du découpage `base`" in tableau
    for section in (None, *sections):
        assert page.bloc_anomalies(m, section) == page.a_mesurer(page.COMMANDE_ANOMALIES, "la branche d'anomalies")
    assert page.phrase_anomalies(m) == ""

    # le découpage de base est mesuré, pas le pli : les mesures s'écrivent, la grille ne se lit pas encore
    mesures, vues = mesurer_la_base(experience, monkeypatch)
    conclusion = commande.conclure_l_experience(protocole)
    bref = page.bloc_anomalies(m, "bref")
    principal = conclusion[PRINCIPALE]
    assert (f"La branche rejette {principal['interceptes']} des 1 passages de la pièce 7+8 (marque d'encre), et 0 des 1 "
            "passages conformes.") in bref
    assert "à lire quand tous les plis seront mesurés" in bref and "les plis qui manquent" in bref
    assert "| `pli0` | à mesurer |" in page.bloc_anomalies(m, "plis")
    assert page.phrase_anomalies(m) == ""

    # avec le pli : chaque bloc reprend les fichiers
    commande.ecrire(protocole, "pli0", mesures, vues)
    conclusion = commande.conclure_l_experience(protocole)
    principal = conclusion[PRINCIPALE]
    textes = {section: page.bloc_anomalies(m, section) for section in sections}
    assert all("à mesurer" not in texte.lower() for texte in textes.values()), textes
    assert page.bloc_anomalies(m) == textes["bref"]
    assert f"Lecture, selon la grille fixée avant la mesure : {page.LIBELLES_LECTURE[principal['conclusion']]}" in textes["bref"]
    assert ("Sur les 3 images qui font le score de la pièce 7+8, la zone la plus anormale touche l'encre dans 3 d'entre "
            "elles.") in textes["bref"]
    assert "La chaîne seule intercepte 1 des 2 passages défectueux du test et rejette 0 des 1 passages conformes." in textes["bref"]
    rejetes = principal["interceptes"]
    assert f"| Pièce 7+8 : marque d'encre | {rejetes} sur 1 |" in textes["test"]
    assert "| Pièce 2 : vis manquante | 1 sur 1 |" in textes["test"] and "| Pièces conformes | 0 sur 1 |" in textes["test"]
    assert "la validation compte 1 passage défectueux et 1 passage conforme, dont 0 au-dessus du seuil" in textes["test"]
    assert f"| `pli0` | 2 | 0 sur 1 | {rejetes} sur 1 |" in textes["plis"] and "**Les plis réunis**" in textes["plis"]
    assert f"| `{NOK_ENCRE}` | 8 | nominale |" in textes["encre"] and "| caméra 1 | 3 sur 3 |" in textes["encre"]
    assert "pièce 8 : " in textes["encre"] and "caméra 1 : " in textes["encre"].split("AUROC des pixels")[1]
    assert "| caméra 0 | 500 px | 12 |" in textes["execution"]
    assert "C'est celle du fichier versionné : le protocole n'a pas changé depuis." in textes["execution"]
    assert "(découpe de la fenêtre, description et distance à la banque" in textes["execution"]

    # la phrase des limites et la lecture, pour chaque sortie de la grille
    fichier = dossier / "resultats" / "base" / "branche_anomalies" / "conclusion.json"

    def avec(**champs):
        ecrite = copy.deepcopy(conclusion)
        ecrite[PRINCIPALE].update(champs)
        fichier.write_text(json.dumps(ecrite))
        return page.phrase_anomalies(m), page.bloc_anomalies(m, "bref")

    lien = "([détail](docs/branche_anomalies.md))"
    phrase, _ = avec(conclusion="n_intercepte_pas", interceptes=0, manque=[])
    assert phrase == f" Une branche d'anomalies essayée à part n'en rejette aucun {lien}."
    phrase, bref = avec(conclusion="n_intercepte_pas", interceptes=2, manque=[])
    assert phrase == f" Une branche d'anomalies essayée à part n'en rejette que 2 {lien}."
    assert "**Lecture, selon la grille fixée avant la mesure : la branche n'intercepte pas la marque d'encre.**" in bref
    phrase, bref = avec(conclusion="voit_la_marque", interceptes=6, manque=[])
    assert phrase == f" Une branche d'anomalies essayée à part en rejette 6, en voyant l'encre {lien}."
    assert "la grille fixée avant la mesure : la branche voit la marque d'encre.**" in bref
    phrase, bref = avec(conclusion="partage", interceptes=4, manque=["passages interceptés"])
    assert phrase == f" Une branche d'anomalies essayée à part en rejette 4, sans que ce soit concluant {lien}."
    assert ("résultat partagé. Conditions non remplies pour dire qu'elle voit la marque : trop peu de passages de la "
            "pièce sont rejetés.**") in bref and "pièce inconnue" not in bref
    assert len(phrase.split()) <= 15, "le README n'a pas la place pour une phrase plus longue"
    phrase, bref = avec(conclusion="partage", interceptes=6,
                        manque=["pièces conformes jamais vues rejetées", "zone la plus anormale sur l'encre"])
    assert phrase == f" Une branche d'anomalies essayée à part en rejette 6, mais aussi des pièces conformes {lien}."
    assert ("Conditions non remplies pour dire qu'elle voit la marque : trop de pièces conformes jamais vues sont "
            "rejetées; la zone la plus anormale est trop rarement sur l'encre.** Le protocole le disait d'avance : "
            "rejeter la pièce sans que la zone la plus anormale soit sur l'encre, c'est reconnaître une pièce "
            "inconnue.") in bref
    assert len(phrase.split()) <= 15, "le README n'a pas la place pour une phrase plus longue"

    # si le protocole avait changé depuis la mesure, la page le dirait
    ecrite = copy.deepcopy(conclusion)
    ecrite["protocole_sha256"] = "0" * 64
    fichier.write_text(json.dumps(ecrite))
    assert "le protocole a changé depuis" in page.bloc_anomalies(m, "execution")
