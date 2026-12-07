import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.dessin import (BLEU, COULEUR_VERDICT, JAUNE, ROUGE, affiche_video, ecrire_animation, ecrire_video,
                               images_de_video, nombre)
from inspection.etapes import (LARGEUR, choisir_vue, image_defaut, image_detection, image_fusion, image_parlante,
                               image_recadrage, image_suivi, image_verdicts, instant_commun)
from inspection.evaluation import evaluer, lignes_passages
from inspection.montage import PassageRendu, sequence, sequence_minutee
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


def test_animation_les_images_de_la_video_avec_des_arrets_qui_durent_au_lieu_d_images_repetees(tmp_path):
    fabriquer(tmp_path)
    nok = next(c for c in PASSAGES["test"] if "/NOK/" in c)
    ok = next(c for c in PASSAGES["test"] if "/OK/" in c)
    reglages = {"image_ms": 700, "alerte_ms": 4000, "verdict_ms": 8000, "cellule": 240}
    minutee = list(sequence_minutee(_passage(tmp_path, nok), **reglages))
    images = list(sequence(_passage(tmp_path, nok), tenue=1, cellule=240))
    # les mêmes images que la vidéo, une fois chacune : seul le temps d'affichage change
    assert len(minutee) == len(images) == IMAGES + 1
    assert all((np.asarray(a) == np.asarray(b)).all() for (a, _), b in zip(minutee, images))
    durees = [duree for _, duree in minutee]
    assert durees[-1] == 8000 and durees.count(4000) == 1 and set(durees[:-1]) == {700, 4000}
    # la pièce conforme ne dépasse jamais le seuil : aucun arrêt avant le verdict
    assert [d for _, d in sequence_minutee(_passage(tmp_path, ok), **reglages)] == [700] * IMAGES + [8000]
    # une image sur 3 : moins d'images, l'arrêt sur l'alerte et le verdict du dernier instant restent
    eclaircie = list(sequence_minutee(_passage(tmp_path, nok), pas=3, **reglages))
    assert len(eclaircie) == len(range(0, IMAGES, 3)) + 1 and [d for _, d in eclaircie].count(4000) == 1
    assert (np.asarray(eclaircie[-1][0]) == np.asarray(minutee[-1][0])).all()


def test_animation_qui_tourne_en_boucle_durees_gardees_poids_limite(tmp_path):
    from PIL import Image
    fabriquer(tmp_path)
    nok = next(c for c in PASSAGES["test"] if "/NOK/" in c)
    minutee = list(sequence_minutee(_passage(tmp_path, nok), pas=2, image_ms=700, alerte_ms=4000, verdict_ms=8000,
                                    cellule=240))
    fichier = tmp_path / "sortie" / "essai.webp"
    mesures = ecrire_animation(minutee, fichier, largeur=480)
    largeur, hauteur = minutee[0][0].size
    assert mesures == {"images": len(minutee), "duree_s": round(sum(d for _, d in minutee) / 1000, 1), "largeur": 480,
                       "hauteur": round(hauteur * 480 / largeur), "qualite": 80}
    animation = Image.open(fichier)
    assert animation.format == "WEBP" and animation.n_frames == len(minutee) and animation.info["loop"] == 0   # sans fin
    relues, durees = [], []
    for rang in range(animation.n_frames):
        animation.seek(rang)
        relues.append(np.asarray(animation.convert("RGB")).astype(int))
        durees.append(animation.info["duration"])
    assert durees == [d for _, d in minutee]
    # ce qu'on relit est l'image d'origine réduite, à la compression près : rien ne traîne d'une image à l'autre
    for relue, (image, _) in zip(relues, minutee):
        attendue = np.asarray(image.resize((480, relue.shape[0]), Image.Resampling.LANCZOS)).astype(int)
        assert np.abs(relue - attendue).mean() < 6
    # les couleurs des cadres et des bandeaux restent celles du dessin, à quelques niveaux près (sur 255)
    def proches(image, couleur):
        return int((np.abs(image - np.array(couleur)).max(axis=2) <= 12).sum())

    assert proches(relues[-1], COULEUR_VERDICT[NOK]) > 2000 and proches(relues[len(relues) // 2], BLEU) > 50
    # un poids limite : les qualités sont essayées dans l'ordre, la première qui tient est gardée
    poids = fichier.stat().st_size
    moindre = ecrire_animation(minutee, fichier, largeur=480, qualites=(80, 40), poids_max_mo=(poids - 1) / 1e6)
    assert moindre["qualite"] == 40 and fichier.stat().st_size < poids
    # aucune ne tient : la dernière de la liste, sans échec
    assert ecrire_animation(minutee, fichier, largeur=480, qualites=(80, 40), poids_max_mo=1e-6)["qualite"] == 40
    assert ecrire_animation(minutee, fichier, largeur=480, qualites=(80, 40), poids_max_mo=(poids + 1) / 1e6)["qualite"] == 80


def test_images_de_video_une_sur_deux(tmp_path):
    images = [np.full((32, 48, 3), 20 * rang, np.uint8) for rang in range(10)]
    video = ecrire_video(images, tmp_path / "essai.mp4", ips=5)
    assert len(list(images_de_video(video))) == 10
    relues = list(images_de_video(video, 2))
    assert len(relues) == 5 and relues[0].shape == (32, 48, 3)
    assert [int(round(i.mean() / 20)) for i in relues] == [0, 2, 4, 6, 8]


def test_images_d_etape_une_par_maillon_avec_les_memes_detections_que_les_videos(tmp_path):
    fabriquer(tmp_path)
    nok, ok = PASSAGES["test"]
    passage = _passage(tmp_path, nok)
    camera, instant = choisir_vue(passage)
    assert camera in passage.cameras and passage.etats[camera].piece(instant)
    detection = image_detection(passage, instant_commun(passage, instant))
    suivi = image_suivi(passage, "camera_0")
    gros_plan = image_recadrage(passage, "camera_0", image_parlante(passage, "camera_0"))
    defaut = image_defaut(passage, "camera_0", image_parlante(passage, "camera_0"), NOMS)
    fusion = image_fusion(passage, NOMS)
    verdicts = image_verdicts([passage, _passage(tmp_path, ok)])
    for image in (detection, suivi, gros_plan, defaut, fusion, verdicts):
        assert image.width == LARGEUR and image.height % 2 == 0
    assert _pixels(detection, BLEU) > 600 and _pixels(detection, ROUGE) == 0     # étape 1 : la pièce, pas encore de défaut
    assert _pixels(suivi, BLEU) > 600                                            # la pièce suivie à trois instants
    assert _pixels(gros_plan, BLEU) > 200 and _pixels(gros_plan, ROUGE) == 0
    assert _pixels(defaut, ROUGE) > 400                                          # le défaut, sur le gros plan et de près
    assert _pixels(fusion, ROUGE) > 400                                          # les défauts et les scores au-dessus du seuil
    assert _pixels(verdicts, COULEUR_VERDICT[NOK]) > 5000 and _pixels(verdicts, COULEUR_VERDICT[OK]) > 5000
    # une caméra qui ne voit pas le défaut : l'image d'étape ne montre que le gros plan, sans rien inventer
    seule = image_defaut(passage, "camera_2", image_parlante(passage, "camera_2"), NOMS)
    assert seule.width == LARGEUR and _pixels(seule, ROUGE) == 0


def test_image_parlante_la_piece_entiere_d_abord_le_bord_de_l_image_si_le_defaut_n_est_vu_que_la(tmp_path):
    fabriquer(tmp_path)
    nok, ok = PASSAGES["test"]
    passage = _passage(tmp_path, nok)
    etat = passage.etats["camera_0"]
    suivies = etat.analyse["images_suivies"]
    assert len(suivies) == IMAGES

    def choisie(confiances, largeur=None):
        """L'image choisie avec ces confiances de défaut, sur des images de la largeur donnée."""
        etat.confiance = dict(zip(suivies, confiances))
        if largeur:                      # image plus étroite : les dernières boîtes touchent le bord droit
            passage.image = lambda camera, n: np.zeros((240, largeur, 3), np.uint8)
        return image_parlante(passage, "camera_0")

    # la pièce est entière sur toutes les images : c'est l'image où le défaut est le plus confiant
    assert choisie([0.3, 0.5, 0.9, 0.5, 0.3, 0.3, 0.3, 0.3]) == suivies[2]
    # images de 250 px de large : la pièce touche le bord à partir de la 6e image (boîte jusqu'à x = 270)
    assert choisie([0.3, 0.5, 0.6, 0.5, 0.3, 0.3, 0.95, 0.3], largeur=250) == suivies[2]     # entière, bien que moins confiante
    assert choisie([0, 0, 0, 0, 0, 0, 0.95, 0], largeur=250) == suivies[6]                   # le défaut n'est vu qu'au bord
    assert choisie([0] * 8, largeur=250) == suivies[len(suivies[:6]) // 2]                   # aucun défaut : milieu des entières

