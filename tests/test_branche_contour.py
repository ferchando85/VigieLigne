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


# ------------------------------------------------------------------ la commande, sur des notes d'imitation
import numpy as np  # noqa: E402

from inspection.anomalie import points_sur_l_objet  # noqa: E402
from inspection.branche_anomalies import juger  # noqa: E402
from inspection.passage import NON_CONCLUANT  # noqa: E402
from scripts import branche_anomalies_contour as mesure_  # noqa: E402

CAMERAS = ("camera_0", "camera_1", "camera_2")
CALME, FORT = [0.10] * 6, [0.10, 0.10, 0.10, 0.30, 0.30, 0.30]


@pytest.fixture(scope="module")
def depart(protocole):
    return mesure_.protocole_de_depart(protocole)


def vue(cle, camera, partition, boite, contour=None, encre=None):
    """Une vue notée : pour chaque image, la note avec la boîte et la note avec le contour (par défaut la même; une
    note None : l'image n'a aucun point sur la pièce). `encre` : les images dont la zone la plus anormale touche
    l'encre."""
    contour = boite if contour is None else contour
    images = [{"n": n, "boite": [0, 0, 10, 10], "score_boite": b, "score": c,
               "zone": None if c is None else [0, 0], "rectangle": None if c is None else [0, 0, 10, 10],
               "part_sur_la_piece": 0.0 if c is None else 0.8,
               "encre": None if encre is None or c is None else {"visible": True, "touche": n in encre, "auroc": 0.9}}
              for n, (b, c) in enumerate(zip(boite, contour))]
    return {"cle": cle, "camera": camera, "etiquette": cle.split("/")[1], "condition": cle.split("/")[2],
            "piece": cle.split("/")[3], "partition": partition, "images": images}


def passage(cle, partition, boite, contour=None, encre=None):
    return [vue(cle, camera, partition, b, c, encre) for camera, b, c in zip(CAMERAS, boite, contour or [None] * 3)]


def vues_d_imitation(protocole, connu=(CALME, CALME, CALME), piece3=None, autre=None):
    """Validation : seuil de 0,20, avec la boîte comme avec le contour. Test : le passage conforme connu, rejeté avec
    la boîte par la caméra 2 (`connu` : ses notes avec le contour); un autre passage conforme (`autre`); la pièce à
    marque d'encre, rejetée, dont 2 des 3 images qui font le score touchent l'encre; et un passage défectueux
    enregistré avec des objets parasites (`piece3`)."""
    vues = passage("connector/OK/nominal/-/val_ok", "val", [CALME] * 3)
    vues += passage("connector/NOK/nominal/1/val_nok", "val", [CALME, FORT, CALME])
    vues += passage(protocole["connu"]["passage"], "test", [CALME, CALME, FORT], list(connu))
    vues += passage("connector/OK/nominal/-/ok_a", "test", [CALME] * 3, autre)
    vues += passage("connector/NOK/nominal/7/p7", "test", [CALME, FORT, CALME], encre={3, 4})
    vues += passage("connector/NOK/with_background_objects/3/p3", "test", [FORT, CALME, CALME], piece3)
    return vues


def publie(depart, vues, decalage=0.0):
    """Ce que l'étape 6 aurait publié pour ces vues : (mesures, notes image par image)."""
    notes = {"vues": [dict(v, images=[{"n": image["n"], "boite": image["boite"], "score": image["score_boite"] + decalage}
                                      for image in v["images"]]) for v in vues]}
    return {"principale": juger(depart, mesure_.vues_d_une_variante(vues, mesure_.BOITE))}, notes


def test_un_point_est_sur_la_piece_si_son_centre_tombe_sur_le_masque():
    objet = np.zeros((100, 100), bool)
    objet[20:60, 40:80] = True
    # fenêtre de 40 px à partir de (30, 10), 4 points par côté : centres en x 35, 45, 55, 65 et en y 15, 25, 35, 45
    masque = points_sur_l_objet(objet, (30, 10), 40, 4)
    attendu = np.zeros((4, 4), bool)
    attendu[1:, 1:] = True
    assert (masque == attendu).all()
    # hors de l'image, un point n'est sur rien, même si le masque couvre toute l'image
    masque = points_sur_l_objet(np.ones((100, 100), bool), (80, -20), 40, 4)
    assert masque.tolist() == [[False] * 4, [False] * 4, [True, True, False, False], [True, True, False, False]]


def test_le_passage_accepte_sans_rien_perdre_se_lit_cause_confirmee(protocole, depart):
    vues = vues_d_imitation(protocole)
    r = mesure_.faire_le_rapport(protocole, depart, vues, *publie(depart, vues))
    assert r["lecture"] == mesure_.CONFIRMEE
    assert r["seuil"]["boite"]["seuil"] == r["seuil"]["contour"]["seuil"] == pytest.approx(0.2)
    connu = r["connu"]
    assert (connu["verdict_boite"], connu["camera_decisive_boite"], connu["verdict"]) == (NOK, "camera_2", OK)
    assert (connu["score"], connu["seuil"], connu["ecart_au_seuil"]) == (0.1, 0.2, 0.1)
    assert r["defectueux_perdus"] == r["defectueux_gagnes"] == r["conformes_perdus"] == []
    assert r["bilan"]["boite"]["conformes"] == {"passages": 2, "rejetes": 1, "acceptes": 1, "non_concluants": 0}
    assert r["bilan"]["contour"]["conformes"] == {"passages": 2, "rejetes": 0, "acceptes": 2, "non_concluants": 0}
    assert r["bilan"]["contour"]["7+8"]["rejetes"] == r["bilan"]["contour"]["3"]["rejetes"] == 1
    assert r["images"]["test"] == {"suivies": 72, "notees": 72, "sans_point_sur_la_piece": 0}
    assert (r["encre"]["images"], r["encre"]["sur_l_encre"]) == (3, 2)
    assert r["part_de_la_boite_sur_la_piece"]["camera_0"] == {"images": 36, "mediane": 0.8}
    assert r["depart"] == {"notes_comparees": 108, "ecart_de_note_le_plus_grand": 0.0, "tolerance": 0.005,
                           "verdicts_retrouves": True, "seuil_publie": 0.2}


def test_un_passage_encore_rejete_ou_non_concluant_se_lit_cause_non_confirmee(protocole, depart):
    # ce qui fait rejeter le passage est sur la pièce : le contour n'y change rien, même s'il coûte par ailleurs
    vues = vues_d_imitation(protocole, connu=(CALME, CALME, FORT), piece3=[CALME, None, None])
    r = mesure_.faire_le_rapport(protocole, depart, vues, *publie(depart, vues))
    assert r["lecture"] == mesure_.NON_CONFIRMEE and r["connu"]["verdict"] == NOK and r["connu"]["ecart_au_seuil"] == -0.1
    assert [p["groupe"] for p in r["defectueux_perdus"]] == ["3"]
    # une caméra sans aucune image notée n'est pas concluante, et un verdict non concluant n'est pas une acceptation
    vues = vues_d_imitation(protocole, connu=(CALME, CALME, [None] * 6))
    r = mesure_.faire_le_rapport(protocole, depart, vues, *publie(depart, vues))
    assert r["lecture"] == mesure_.NON_CONFIRMEE and r["connu"]["verdict"] == NON_CONCLUANT
    assert r["images"]["test"] == {"suivies": 72, "notees": 66, "sans_point_sur_la_piece": 6}
    assert r["bilan"]["contour"]["conformes"]["non_concluants"] == 1


def test_un_seul_passage_perdu_se_lit_le_contour_coute(protocole, depart):
    # le passage défectueux à objets parasites n'est plus rejeté : le contour a retiré ce qui faisait son score
    vues = vues_d_imitation(protocole, piece3=[CALME, None, None])
    r = mesure_.faire_le_rapport(protocole, depart, vues, *publie(depart, vues))
    assert r["lecture"] == mesure_.COUTE and r["connu"]["verdict"] == OK
    assert [(p["cle"], p["verdict_boite"], p["verdict"]) for p in r["defectueux_perdus"]] == [
        ("connector/NOK/with_background_objects/3/p3", NOK, OK)]
    # un passage conforme accepté avec la boîte et rejeté avec le contour coûte aussi
    vues = vues_d_imitation(protocole, autre=[FORT, None, None])
    r = mesure_.faire_le_rapport(protocole, depart, vues, *publie(depart, vues))
    assert r["lecture"] == mesure_.COUTE and [p["cle"] for p in r["conformes_perdus"]] == ["connector/OK/nominal/-/ok_a"]


def test_la_commande_s_arrete_si_elle_ne_retrouve_pas_l_etape_6(protocole, depart):
    vues = vues_d_imitation(protocole)
    mesures, notes = publie(depart, vues, decalage=0.004)               # dans la tolérance du protocole
    assert mesure_.faire_le_rapport(protocole, depart, vues, mesures, notes)["depart"]["ecart_de_note_le_plus_grand"] == 0.004
    with pytest.raises(SystemExit, match="s'écarte de 0.0100"):
        mesure_.faire_le_rapport(protocole, depart, vues, *publie(depart, vues, decalage=0.01))
    mesures, notes = publie(depart, vues)
    notes["vues"][0]["images"].pop()
    with pytest.raises(SystemExit, match="1 images ne sont pas dans les deux mesures"):
        mesure_.faire_le_rapport(protocole, depart, vues, mesures, notes)
    mesures, notes = publie(depart, vues)
    mesures["principale"]["passages_test"][0]["verdict"] = NON_CONCLUANT
    with pytest.raises(SystemExit, match="ne sont pas ceux publiés"):
        mesure_.faire_le_rapport(protocole, depart, vues, mesures, notes)


# ------------------------------------------------------------------ la page qui lit le rapport (scripts/remplir_readme.py)
from scripts.remplir_readme import Mesures, remplir  # noqa: E402

PAGE = "<!-- debut:journal contour -->\n<!-- fin:journal -->"


def bloc_du_journal(tmp_path, protocole, depart=None, notes=False, **cas):
    """Le bloc de l'étape 8 rempli dans un dossier d'imitation. Sans `depart` : rien n'est mesuré. `notes` : les
    notes image par image sont publiées à côté du rapport."""
    racine = tmp_path / "resultats"
    if depart is not None:
        vues, mesure = vues_d_imitation(protocole, **cas), protocole["mesure"]
        rapport = mesure_.faire_le_rapport(protocole, depart, vues, *publie(depart, vues))
        dossier = racine / mesure["decoupage"] / mesure["dossier"]
        dossier.mkdir(parents=True)
        (dossier / mesure["rapport"]).write_text(json.dumps({"meta": {"date": "2000-01-01 00:00"}, **rapport}))
        if notes:
            (dossier / mesure["notes"]).write_bytes(gzip.compress(json.dumps({"vues": vues}).encode()))
    texte = remplir(PAGE, Mesures("imitation", racine, tmp_path / "medias", tmp_path))
    return texte.removeprefix("<!-- debut:journal contour -->\n").removesuffix("\n<!-- fin:journal -->")


def test_la_page_ne_dit_rien_du_contour_avant_la_mesure(protocole, tmp_path):
    bloc = bloc_du_journal(tmp_path, protocole)
    assert bloc.startswith("*À mesurer : la seconde branche d'anomalies quand elle ne note que la pièce.*")
    assert f"`{protocole['mesure']['commande']}`" in bloc
    # la page publiée en est là tant que la mesure n'est pas dans le dépôt, et l'étape n'a pas encore de titre
    mesure = protocole["mesure"]
    if not (RESULTATS / mesure["decoupage"] / mesure["dossier"] / mesure["rapport"]).exists():
        journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
        assert "### Étape 8" not in journal and "L'étape 8 est déclarée" in journal.split("## La suite")[1]
        assert bloc in journal


def test_une_cause_confirmee_se_lit_dans_le_journal_avec_ce_qui_la_borne(protocole, depart, tmp_path):
    phrase, seuil, lignes = bloc_du_journal(tmp_path, protocole, depart).split("\n\n")
    assert phrase == (
        "**Vérifier.** Avec la boîte, la commande retrouve l'étape 6 (108 notes comparées, 0,000 d'écart au plus, les "
        "mêmes verdicts) : Dinomaly rejette 1 des 1 passages de la pièce 7+8 (marque d'encre), et 1 des 2 passages "
        "conformes du test. Avec le contour de la pièce : 1 des 1 passages, et 0 des 2 passages conformes. Le passage "
        "conforme rejeté à l'étape 6 (objets parasites sur le convoyeur) est accepté avec le contour : score de 0,10 "
        "pour un seuil de 0,20, soit 0,100 d'écart; avec la boîte, 0,30 pour un seuil de 0,20. Passages défectueux "
        "rejetés avec la boîte et qui ne le sont plus avec le contour : 0. Passages conformes acceptés avec la boîte et "
        "qui ne le sont plus avec le contour : 0. "
        "Images suivies : 108, dont 0 sans aucun point sur la pièce, non notées avec le contour. Sur les 3 images qui "
        "font le score de la pièce 7+8, la zone la plus anormale touche l'encre dans 2. Lecture, selon la grille "
        "fixée avant la mesure : cause confirmée.")
    assert seuil == "Seuil, rechoisi sur la validation : 0,20 avec la boîte, 0,20 avec le contour."
    assert lignes.split("\n")[2:] == ["| pièce 3 | 1 | 1 | 1 | 0 |", "| pièce 7+8 | 1 | 1 | 1 | 0 |",
                                      "| pièces conformes | 2 | 1 | 0 | 0 |"]


def test_une_cause_non_confirmee_ou_un_contour_qui_coute_sont_dits_tels_quels(protocole, depart, tmp_path):
    bloc = bloc_du_journal(tmp_path / "rejete", protocole, depart, connu=(CALME, CALME, FORT))
    assert ("est encore rejeté avec le contour : score de 0,30 pour un seuil de 0,20, soit 0,100 au-dessus; avec la "
            "boîte, 0,30 pour un seuil de 0,20. Passages") in bloc
    assert "Lecture, selon la grille fixée avant la mesure : cause non confirmée." in bloc
    bloc = bloc_du_journal(tmp_path / "vide", protocole, depart, connu=(CALME, CALME, [None] * 6))
    assert ("est non concluant avec le contour : score de 0,10 pour un seuil de 0,20; avec la boîte, 0,30 pour un "
            "seuil de 0,20. Passages") in bloc
    assert "Images suivies : 108, dont 6 sans aucun point sur la pièce" in bloc and "| pièces conformes | 2 | 1 | 0 | 1 |" in bloc
    assert "Lecture, selon la grille fixée avant la mesure : cause non confirmée." in bloc
    bloc = bloc_du_journal(tmp_path / "perdu", protocole, depart, piece3=[CALME, None, None])
    assert "et qui ne le sont plus avec le contour : 1 (pièce 3 : 1). Passages conformes" in bloc
    assert "Lecture, selon la grille fixée avant la mesure : le contour coûte." in bloc and "| pièce 3 | 1 | 1 | 0 | 0 |" in bloc


def test_les_images_qui_font_le_score_d_un_passage_encore_rejete_sont_situees_dans_le_suivi(protocole, depart, tmp_path):
    """Ajouté après la mesure, à partir des notes publiées : sur la caméra qui décide du passage encore rejeté,
    combien d'images dépassent le seuil avec le contour et avec la boîte, et où sont celles qui font le score."""
    debut = [0.30, 0.30, 0.30, 0.10, 0.10, 0.10]
    bloc = bloc_du_journal(tmp_path / "debut", protocole, depart, notes=True, connu=(CALME, CALME, debut))
    assert ("; avec la boîte, 0,30 pour un seuil de 0,20. Sur la caméra qui décide (caméra 2), 3 des 6 images suivies "
            "dépassent le seuil avec le contour, contre 3 avec la boîte; les 3 images qui font le score sont les 3 "
            "premières du suivi. Passages défectueux") in bloc
    bloc = bloc_du_journal(tmp_path / "ailleurs", protocole, depart, notes=True,
                           connu=(CALME, CALME, [0.10, 0.60, 0.10, 0.10, 0.10, 0.15]))
    assert ("Sur la caméra qui décide (caméra 2), 1 des 6 images suivies dépasse le seuil avec le contour, contre 3 "
            "avec la boîte; les 3 images qui font le score sont aux rangs 1, 2 et 6 du suivi. Passages") in bloc
    # rien n'est dit sans les notes, ni d'un passage que le contour fait accepter
    assert "Sur la caméra qui décide" not in bloc_du_journal(tmp_path / "sans", protocole, depart, connu=(CALME, CALME, debut))
    assert "Sur la caméra qui décide" not in bloc_du_journal(tmp_path / "accepte", protocole, depart, notes=True)
    # la mesure publiée : la page dit ce que ses notes montrent, et que la phrase est venue après
    mesure = protocole["mesure"]
    if (RESULTATS / mesure["decoupage"] / mesure["dossier"] / mesure["notes"]).exists():
        etape = (RACINE / "docs" / "amelioration_continue.md").read_text().split("### Étape 8 : ")[1].split("\n## ")[0]
        assert "Sur la caméra qui décide (" in etape.split("<!-- debut:journal contour -->")[1]
        assert "le compte des images de la caméra qui décide" in etape.split("**Réaliser.**")[1].split("<!--")[0]


# ------------------------------------------------------------------ la mesure elle-même, sur un petit jeu fabriqué
def test_la_mesure_renote_chaque_image_avec_la_boite_puis_avec_le_contour(protocole, depart, tmp_path, monkeypatch):
    """Les images, les masques d'objet et les modèles sont lus pour de bon, avec un petit encodeur et un petit jeu
    au format de ConveyorAD : aucun poids publié, aucun téléchargement."""
    import copy
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    import cv2
    from inspection import dinomaly as dm
    from inspection.conveyorad import iterer_vues
    from tests.test_branche_bout_en_bout import IMAGES, ecrire_passage
    from tests.test_dinomaly import COTE, ZONES, petit_modele
    racine, connu, encre = tmp_path / "donnees", protocole["connu"]["passage"], "connector/NOK/nominal/8/exp_e"
    ecrire_passage(racine, connu, 1)
    ecrire_passage(racine, encre, 2, encre=True)
    # le masque d'objet de la caméra 2 du passage connu : vide pour l'image 0, la moitié gauche de la pièce pour l'image 1
    dossier = racine / "connector" / "OK" / "with_background_objects" / connu.rsplit("/", 1)[1] / "camera_2"
    masque = cv2.imread(str(dossier / "1_bg.png"), cv2.IMREAD_UNCHANGED)
    cv2.imwrite(str(dossier / "0_bg.png"), masque * 0)
    xs = np.nonzero(masque.any(0))[0]
    masque[:, (xs[0] + xs[-1]) // 2:] = 0
    cv2.imwrite(str(dossier / "1_bg.png"), masque)
    # les réglages de l'étape 6, à la taille du petit encodeur
    petit = copy.deepcopy(depart)
    petit["fenetre"]["cote_reduit"] = COTE
    petit["carte"].update(cote=COTE, grille_des_zones=ZONES)
    monkeypatch.setattr(dm, "charger_encodeur", lambda reglages, cote: petit_modele().encodeur)
    monkeypatch.setattr(mesure_, "POIDS", tmp_path / "poids")
    nom = protocole["mesure"]["decoupage"]
    (tmp_path / "poids" / nom).mkdir(parents=True)
    identite = {"protocole_sha256": mesure_.empreinte(RACINE / protocole["depart"]["protocole"]), "decoupage": nom}
    for graine, camera in enumerate(CAMERAS):
        torch.save({"identite": dict(identite, camera=camera, images=12, iterations=5000), "apprentissage": {},
                    "poids": petit_modele(graine).appris().state_dict()},
                   tmp_path / "poids" / nom / f"dinomaly_{camera}.pt")
    # ce que l'étape 6 a publié : les boîtes suivies (ici celles de l'annotation) et la fenêtre de chaque caméra
    mesures_publiees = {"banque": {"cameras": {camera: {"cote_de_fenetre": 500} for camera in CAMERAS}}}
    notes_publiees = {"vues": [
        {"cle": vue.cle_passage, "camera": vue.camera, "etiquette": vue.etiquette, "condition": vue.condition,
         "piece": vue.piece, "partition": "test",
         "images": [{"n": image.numero, "boite": list(image.boite_objet), "score": 0.0} for image in vue.images]}
        for vue in iterer_vues(racine, [connu, encre])]}
    vues = mesure_.noter_les_vues(protocole, petit, mesures_publiees, notes_publiees, racine, "cpu")
    assert [(v["cle"], v["camera"], len(v["images"])) for v in vues] == [
        (v["cle"], v["camera"], IMAGES) for v in notes_publiees["vues"]]
    par_vue = {(v["cle"], v["camera"]): v["images"] for v in vues}
    # là où le masque couvre toute la boîte, les deux notes sont les mêmes
    for image in par_vue[(connu, "camera_0")]:
        assert image["score"] == image["score_boite"] > 0 and image["part_sur_la_piece"] == 1.0 and image["encre"] is None
    # un masque vide : l'image n'est pas notée avec le contour, mais elle l'est avec la boîte
    vide, moitie = par_vue[(connu, "camera_2")][:2]
    assert (vide["score"], vide["zone"], vide["rectangle"], vide["part_sur_la_piece"]) == (None, None, None, 0.0)
    assert vide["score_boite"] > 0
    # la moitié gauche de la pièce : la zone la plus anormale ne peut plus être à droite
    assert 0.4 < moitie["part_sur_la_piece"] < 0.6 and moitie["zone"][1] < ZONES / 2
    assert moitie["rectangle"][2] <= (moitie["boite"][0] + moitie["boite"][2]) / 2 + 500 / ZONES
    # la pièce à marque d'encre du test : le contrôle de l'étape 6 est refait avec le contour
    assert all(set(image["encre"]) >= {"visible", "touche", "auroc"} for image in par_vue[(encre, "camera_1")])
    assert any(image["encre"]["visible"] for image in par_vue[(encre, "camera_1")])
    # un modèle qui n'est pas celui de l'étape 6 arrête la commande
    fichier = tmp_path / "poids" / nom / "dinomaly_camera_0.pt"
    garde = torch.load(fichier, weights_only=True)
    torch.save(dict(garde, identite=dict(garde["identite"], protocole_sha256="autre")), fichier)
    with pytest.raises(SystemExit, match="n'est pas le modèle de l'étape 6 attendu"):
        mesure_.noter_les_vues(protocole, petit, mesures_publiees, notes_publiees, racine, "cpu")
    fichier.unlink()
    with pytest.raises(SystemExit, match="les modèles de l'étape 6 ne sont pas sur cette machine"):
        mesure_.noter_les_vues(protocole, petit, mesures_publiees, notes_publiees, racine, "cpu")


def test_la_commande_n_ecrit_rien_avant_d_avoir_retrouve_l_etape_6_et_se_relit(protocole, depart, tmp_path, monkeypatch):
    pytest.importorskip("timm")
    vues = vues_d_imitation(protocole)
    mesures, notes = publie(depart, vues)
    mesure, dossier6 = protocole["mesure"], tmp_path / protocole["mesure"]["decoupage"] / protocole["depart"]["dossier"]
    dossier6.mkdir(parents=True)
    (dossier6 / protocole["depart"]["mesures"]).write_text(json.dumps(mesures))
    monkeypatch.setattr(mesure_, "RESULTATS", tmp_path)
    monkeypatch.setattr(mesure_, "noter_les_vues", lambda *_: vues)
    sortie = tmp_path / mesure["decoupage"] / mesure["dossier"]
    # des notes publiées qui ne sont pas retrouvées : la commande s'arrête, et rien n'est écrit
    (dossier6 / protocole["depart"]["notes"]).write_bytes(gzip.compress(json.dumps(publie(depart, vues, 0.01)[1]).encode()))
    with pytest.raises(SystemExit, match="étape 6 non retrouvée"):
        mesure_.main(["--appareil", "cpu"])
    assert not sortie.exists()
    # retrouvées : le rapport et les notes image par image sont écrits, avec le protocole qui les a produits
    (dossier6 / protocole["depart"]["notes"]).write_bytes(gzip.compress(json.dumps(notes).encode()))
    mesure_.main(["--appareil", "cpu"])
    rapport = json.loads((sortie / mesure["rapport"]).read_text())
    ecrites = json.loads(gzip.decompress((sortie / mesure["notes"]).read_bytes()))
    assert rapport["lecture"] == mesure_.CONFIRMEE and ecrites["vues"] == vues and ecrites["meta"] == rapport["meta"]
    assert rapport["meta"]["protocole_sha256"] == mesure_.empreinte(PROTOCOLE)
    assert rapport["meta"]["depart_sha256"] == mesure_.empreinte(RACINE / protocole["depart"]["protocole"])
    assert rapport["meta"]["commande"] == mesure["commande"] and "sans réapprentissage" in rapport["meta"]["modeles"]
    # le rapport se refait à partir des notes écrites, sans modèle et sans image : le même, à l'octet près
    avant = (sortie / mesure["rapport"]).read_bytes()
    monkeypatch.setattr(mesure_, "noter_les_vues", None)
    mesure_.main(["--relire"])
    assert (sortie / mesure["rapport"]).read_bytes() == avant


# ------------------------------------------------------------------ la mesure publiée
def test_le_rapport_publie_se_refait_a_partir_des_notes_publiees(protocole, depart):
    """Le rapport publié de l'étape 8 se refait à partir de ses notes image par image, sans modèle et sans image :
    l'étape 6 retrouvée avec la boîte, la même comparaison, la même lecture. Il dit de quels protocoles il vient,
    ceux du dépôt, inchangés depuis la mesure, et avec quel code : celui que le journal cite, sans modification."""
    import re
    mesure = protocole["mesure"]
    dossier = RESULTATS / mesure["decoupage"] / mesure["dossier"]
    publie = json.loads((dossier / mesure["rapport"]).read_text())
    notes = json.loads(gzip.decompress((dossier / mesure["notes"]).read_bytes()))
    meta = publie["meta"]
    assert notes["meta"] == meta and meta["commande"] == mesure["commande"]
    assert meta["protocole_sha256"] == mesure_.empreinte(PROTOCOLE)
    assert meta["depart_sha256"] == mesure_.empreinte(RACINE / protocole["depart"]["protocole"])
    recalcule = json.loads(json.dumps(
        mesure_.faire_le_rapport(protocole, depart, notes["vues"], *mesure_.lire_le_depart(protocole))))
    assert {cle: publie[cle] for cle in recalcule} == recalcule
    assert publie["depart"]["verdicts_retrouves"] and publie["lecture"] == mesure_.lire_la_grille(protocole, publie)
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    etape = journal.split("### Étape 8 : ")[1].split("\n## ")[0]
    cite = re.search(r"^Commits : .*code \[`([0-9a-f]{7})`\]", etape, flags=re.M).group(1)
    assert meta["code"]["commit"].startswith(cite) and meta["code"]["modifie"] is False
