"""Le protocole de l'étape 8 (la branche d'anomalies ne note que la pièce), tel qu'il est écrit avant toute mesure :
seuls les points notés changent, le reste vient de l'étape 6; ce qui était connu d'avance se retrouve dans les
fichiers publiés; le contour est une annotation, la mesure un diagnostic; et la grille n'admet aucun passage perdu."""
import gzip
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, DECOUPAGES, RACINE, RESULTATS
from inspection.passage import NOK, OK

PROTOCOLE = RACINE / "configs" / "branche_anomalies_contour.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape6(protocole):
    """Les mesures publiées de l'étape 6 : (mesures, notes image par image)."""
    dossier = RESULTATS / protocole["mesure"]["decoupage"] / protocole["depart"]["dossier"]
    return (json.loads((dossier / protocole["depart"]["mesures"]).read_text()),
            json.loads(gzip.decompress((dossier / protocole["depart"]["notes"]).read_bytes())))


def test_seuls_les_points_notes_changent_le_reste_vient_de_l_etape_6(protocole):
    mesure, depart, contour = protocole["mesure"], protocole["depart"], protocole["contour"]
    assert mesure["decoupage"] == DECOUPAGE_PAR_DEFAUT and mesure["etape_du_journal"] == 8
    # aucun réglage de la méthode n'est répété ici : ils se lisent dans le protocole de l'étape 6, inchangé
    assert set(protocole) == {"mesure", "depart", "contour", "connu", "lecture"}
    etape6 = tomllib.loads((RACINE / depart["protocole"]).read_text())
    assert etape6["branche"]["etape_du_journal"] == 6 and etape6["branche"]["dossier"] == depart["dossier"]
    assert etape6["banque"]["zones"] == "dans la boîte de la pièce" and "boîte" in contour["points"]
    assert contour["fichier"] == "_bg.png" and "non notée" in contour["image_sans_point"]
    texte = PROTOCOLE.read_text()
    assert "rien n'est réappris" in texte and "Le seuil est rechoisi sur la\n#     validation" in texte
    # la tolérance qui dit « l'étape 6 est retrouvée » est plus petite que la marge entre son seuil et ses notes
    assert 0 < depart["ecart_de_note_au_plus"] <= 0.005


def test_ce_qui_etait_connu_d_avance_est_dans_les_fichiers_publies(protocole, etape6):
    connu, (mesures, notes) = protocole["connu"], etape6
    test = sorted(mesures["principale"]["passages_test"], key=lambda p: -p["score"])
    seuil = mesures["principale"]["seuil"]["seuil"]
    # 1a : un seul passage conforme rejeté, par une seule caméra, avec le score le plus élevé du test; le suivant
    # est un passage défectueux enregistré lui aussi avec des objets parasites
    rejetes = [p for p in test if p["verite"] == OK and p["verdict"] == NOK]
    assert [p["cle"] for p in rejetes] == [connu["passage"]] == [test[0]["cle"]]
    assert [c for c, s in rejetes[0]["scores_cameras"].items() if s >= seuil] == [connu["camera"]]
    assert test[1]["verite"] == NOK and (test[1]["condition"], test[1]["piece"]) == ("with_background_objects", "3")
    assert "with_background_objects" in connu["passage"]
    encre = [p for p in test if p["groupe"] == connu["piece_a_marque_d_encre"]]
    assert len(encre) == 6 and all(p["verdict"] == NOK for p in encre)
    # 1b : sur cette caméra, la zone la plus anormale reste dans le même coin de la boîte pendant que la pièce
    # traverse l'image, et la note tombe sous le seuil quand ce bord sort du champ
    vue = next(v for v in notes["vues"] if (v["cle"], v["camera"]) == (connu["passage"], connu["camera"]))
    hautes = [image for image in vue["images"] if image["score"] >= seuil]
    assert len(hautes) == connu["images_de_suite"]
    assert [image["n"] for image in hautes] == list(range(hautes[0]["n"], hautes[0]["n"] + len(hautes)))
    for image in hautes:
        (x1, y1, x2, y2), zone = image["boite"], image["rectangle"]
        assert ((zone[0] + zone[2]) / 2 - x1) / (x2 - x1) > 0.8 and ((zone[1] + zone[3]) / 2 - y1) / (y2 - y1) < 0.2
    assert hautes[-1]["boite"][2] - hautes[0]["boite"][2] > 2000            # la pièce a traversé l'image
    assert all(image["score"] < seuil for image in vue["images"] if image["n"] > hautes[-1]["n"])
    # 1c : l'autre passage conforme à objets parasites est dans ce que les modèles de l'étape 6 ont appris
    decoupage = json.loads((DECOUPAGES / f"{protocole['mesure']['decoupage']}.json").read_text())["splits"]
    parasites = sorted(c for cles in decoupage.values() for c in cles if c.startswith("connector/OK/with_background_objects/"))
    assert len(parasites) == 2 and connu["passage"] in decoupage["test"]
    assert [c for c in parasites if c != connu["passage"]] == [c for c in mesures["banque"]["passages"] if c in parasites]


def test_le_contour_est_une_annotation_la_mesure_est_un_diagnostic(protocole):
    texte = PROTOCOLE.read_text()
    assert "C'est une annotation : une ligne de production ne l'a pas." in texte
    assert "elle ne refait pas la lecture de l'étape 6" in texte and "n'adopte rien" in texte
    assert "la lecture de l'étape 6 reste « résultat partagé »" in texte
    assert "Les plis ne sont pas mesurés" in texte and "Un seul enregistrement, une seule graine" in texte


def test_la_grille_de_lecture_n_admet_aucun_passage_perdu(protocole):
    lecture = protocole["lecture"]
    assert lecture["passages_defectueux_perdus_au_plus"] == lecture["passages_conformes_perdus_au_plus"] == 0
    assert {"non_confirmee", "coute", "confirmee"} <= set(lecture)
    assert "Un verdict non concluant n'est pas une acceptation" in PROTOCOLE.read_text()
