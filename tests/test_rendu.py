import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.dessin import BLEU, COULEUR_VERDICT, JAUNE, ROUGE, affiche_video, ecrire_video, nombre
from inspection.evaluation import evaluer, lignes_passages
from inspection.montage import PassageRendu, sequence
from inspection.passage import NOK, OK
from tests.imitation import IMAGES, PASSAGES, fabriquer, vues_brutes

NOMS = ["fente_brisee", "vis_manquante", "marque_encre"]


def _passage(racine, cle):
    val, test = vues_brutes("val"), vues_brutes("test")
    r = evaluer(val, test)
    lignes = {x["cle"]: x for x in lignes_passages(test, r["verdicts_test"], r["scores_test"], r["details_test"], NOMS)}
    return PassageRendu(cle, [v for v in test if v["cle"] == cle], r["details_test"], lignes[cle], r["seuil"]["seuil"],
                        racine, NOMS)


def _pixels(image, couleur):
    return int((np.asarray(image) == np.array(couleur, np.uint8)).all(axis=2).sum())


def test_nombre_a_la_francaise():
    assert nombre(0.416) == "0,42" and nombre(22.2, 1) == "22,2"


def test_mosaique_des_trois_cameras_cadres_et_bandeau_du_verdict(tmp_path):
    fabriquer(tmp_path)
    nok, ok = PASSAGES["test"]
    images = list(sequence(_passage(tmp_path, nok), tenue=2, cellule=240, verite=True))
    assert len(images) == IMAGES + 2                                   # une image par instant, puis le verdict tenu
    largeur, hauteur = images[0].size
    assert all(i.size == (largeur, hauteur) for i in images) and largeur == 3 * 240
    assert largeur % 2 == 0 and hauteur % 2 == 0                       # exigé par l'encodage H.264
    milieu, finale = images[IMAGES // 2], images[-1]
    assert _pixels(milieu, BLEU) > 200                                 # cadre de la pièce suivie
    assert _pixels(milieu, ROUGE) > 200                                # cadre et étiquette du défaut détecté
    assert _pixels(milieu, JAUNE) > 20                                 # vérité terrain en pointillé
    assert _pixels(finale, COULEUR_VERDICT[NOK]) > 5000                # bandeau « NOK »
    finale_ok = list(sequence(_passage(tmp_path, ok), tenue=1, cellule=240))[-1]
    assert _pixels(finale_ok, COULEUR_VERDICT[OK]) > 5000 and _pixels(finale_ok, COULEUR_VERDICT[NOK]) == 0


def test_gros_plan_video_et_affiche(tmp_path):
    fabriquer(tmp_path)
    images = list(sequence(_passage(tmp_path, PASSAGES["test"][0]), "camera_0", tenue=2, largeur_camera=320))
    assert len(images) == IMAGES + 2 and len({i.size for i in images}) == 1
    video = ecrire_video(images, tmp_path / "sortie" / "essai.mp4", ips=5)
    affiche = affiche_video(images[-1], tmp_path / "sortie" / "essai.jpg")
    assert video.stat().st_size > 1000 and affiche.read_bytes()[:2] == b"\xff\xd8"


def test_ralenti_un_seul_arret_sur_image_au_premier_depassement_du_seuil(tmp_path):
    fabriquer(tmp_path)
    nok = next(c for c in PASSAGES["test"] if "/NOK/" in c)
    ok = next(c for c in PASSAGES["test"] if "/OK/" in c)
    for camera in (None, "camera_0"):
        options = {"cellule": 240} if camera is None else {"largeur_camera": 320}
        sans = list(sequence(_passage(tmp_path, nok), camera, tenue=1, **options))
        avec = list(sequence(_passage(tmp_path, nok), camera, tenue=1, arret=4, **options))
        assert len(avec) == len(sans) + 4                               # la pièce défectueuse dépasse le seuil : un arrêt
        conforme = list(sequence(_passage(tmp_path, ok), camera, tenue=1, arret=4, **options))
        assert len(conforme) == len(list(sequence(_passage(tmp_path, ok), camera, tenue=1, **options)))
