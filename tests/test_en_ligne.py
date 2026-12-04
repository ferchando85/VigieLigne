"""Traitement en ligne : tampon, arrêt de ligne, verdict à la sortie de la pièce, journal. Aucun modèle : les
détections sont rejouées à partir du jeu d'imitation, avec une horloge qu'on avance à la main."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.en_ligne import CAMERAS, DetecteurArret, ImageCamera, InspectionEnLigne, TamponBorne
from inspection.evaluation import evaluer
from inspection.journal import Journal
from inspection.passage import NOK, NON_CONCLUANT, OK
from tests.imitation import HAUTEUR, IMAGES, LARGEUR, PASSAGES, boite_piece, vues_brutes

CADENCE = 15.0


def pixels_piece(rang):
    image = np.full((HAUTEUR, LARGEUR, 3), 60, np.uint8)
    x0, y0, x1, y1 = boite_piece(rang)
    image[y0:y1, x0:x1] = 200
    return image


class Horloge:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def rejouer(vues, seuil, cameras=CAMERAS, arret=0, pause=1.0, avec_pixels=False, **options):
    """Rejoue des vues brutes comme un flux : même compteur pour les trois caméras, une pause entre les pièces.
    arret : nombre d'images immobiles insérées au milieu de chaque passage (la ligne s'arrête)."""
    par_image = {(v["cle"], v["camera"], img["n"]): img["detections"] for v in vues for img in v["images"]}
    horloge = Horloge()
    chaine = InspectionEnLigne(lambda lot: [{"detections": par_image[(i.source[0], i.camera, i.source[1])]} for i in lot],
                               seuil, horloge=horloge, **options)
    compteur = 0
    for cle in dict.fromkeys(v["cle"] for v in vues):
        numeros = sorted({img["n"] for v in vues if v["cle"] == cle for img in v["images"]})
        sequence = []
        for rang, n in enumerate(numeros):
            sequence.append((rang, n))
            if arret and rang == len(numeros) // 2:
                sequence += [(rang, None)] * arret          # même image, compteur qui continue
        for rang, n in sequence:
            compteur += 1
            horloge.t = compteur / CADENCE
            lot = [ImageCamera(c, compteur, horloge.t, pixels_piece(rang) if avec_pixels else None,
                               (cle, n if n is not None else numeros[rang])) for c in cameras]
            if n is None:           # image répétée : sans détecteur d'arrêt, elle repasserait dans les modèles
                assert chaine.detecteur_arret is not None
            horloge.t += 0.010                               # 10 ms d'inférence
            chaine.traiter(lot)
            assert chaine.verifier_fin() is None             # la pièce est encore dans le champ
        compteur += int(pause * CADENCE)
        horloge.t = compteur / CADENCE
        chaine.verifier_fin()
    return chaine


def test_ordre_alterne_une_piece_defectueuse_puis_une_conforme():
    from scripts.inspecter_en_direct import ordonner
    cles = ["c/NOK/sombre/2/a", "c/NOK/nominal/3/b", "c/NOK/nominal/2/c", "c/NOK/nominal/2/d", "c/OK/sombre/-/e",
            "c/OK/nominal/-/f"]
    assert ordonner(cles, "cle") == sorted(cles)
    # conditions nominales d'abord, pièces physiques à tour de rôle, et les deux vérités en alternance
    assert ordonner(cles, "alterne") == ["c/NOK/nominal/2/c", "c/OK/nominal/-/f", "c/NOK/nominal/3/b",
                                         "c/OK/sombre/-/e", "c/NOK/sombre/2/a", "c/NOK/nominal/2/d"]


def test_le_rejeu_sans_modele_se_passe_du_jeu_de_donnees():
    """--rejouer ne lit que les détections brutes : le flux se construit sans un seul fichier d'image."""
    from scripts.inspecter_en_direct import images_du_brut, programme
    vues = vues_brutes("test")
    cles = list(dict.fromkeys(v["cle"] for v in vues))
    evenements = programme(images_du_brut({"vues": vues}, cles), cles, CADENCE, 1.0, 0.0)
    assert len(evenements) == len(cles) * len(CAMERAS) * IMAGES
    assert all(fichier is None for _, _, fichier, _ in evenements)
    tics = [tic for tic, _, _, _ in evenements]
    assert tics == sorted(tics) and {source[0] for *_, source in evenements} == set(cles)
    pause = round(1.0 * CADENCE)                              # entre deux passages, le compteur saute la pause
    assert evenements[len(CAMERAS) * IMAGES][0] - evenements[len(CAMERAS) * IMAGES - 1][0] == pause + 1


def test_le_tampon_plein_ecarte_la_plus_vieille_image():
    tampon = TamponBorne(capacite=6)
    for n in range(8):
        tampon.deposer(ImageCamera("camera_0", n, 0.0))
    assert tampon.ecartees == 2 and tampon.deposees == 8 and len(tampon) == 6
    assert [i.numero for i in tampon.retirer(maximum=3)] == [2, 3, 4]
    assert [i.numero for i in tampon.retirer(maximum=10)] == [5, 6, 7]
    assert tampon.retirer(attente=0.001) == []
    tampon.fermer()
    assert tampon.retirer(attente=10) == []                  # fermé : ne bloque plus


def test_le_tampon_attend_un_instant_que_les_trois_cameras_aient_livre():
    """Les caméras d'un même instant livrent à quelques millisecondes d'écart : le lot les réunit."""
    import threading
    import time
    tampon = TamponBorne(capacite=6)

    def deux_autres_cameras():
        time.sleep(0.02)
        tampon.deposer(ImageCamera("camera_1", 0, 0.0))
        tampon.deposer(ImageCamera("camera_2", 0, 0.0))

    tampon.deposer(ImageCamera("camera_0", 0, 0.0))
    fil = threading.Thread(target=deux_autres_cameras)
    fil.start()
    assert [i.camera for i in tampon.retirer(maximum=3, regroupement=2.0)] == ["camera_0", "camera_1", "camera_2"]
    fil.join()
    tampon.deposer(ImageCamera("camera_0", 1, 0.0))          # personne d'autre ne livre : on n'attend pas plus que prévu
    debut = time.perf_counter()
    assert len(tampon.retirer(maximum=3, regroupement=0.01)) == 1 and time.perf_counter() - debut < 1.0
    tampon.deposer(ImageCamera("camera_0", 2, 0.0))
    assert len(tampon.retirer(maximum=3)) == 1               # sans regroupement : ce qui est là part tout de suite


def test_arret_de_ligne_image_identique_ecartee_mouvement_garde():
    arret = DetecteurArret()
    assert not arret.immobile("camera_0", pixels_piece(0))   # première image : rien à comparer
    assert arret.immobile("camera_0", pixels_piece(0))
    bruit = np.clip(pixels_piece(0).astype(int) + np.random.default_rng(0).integers(-3, 4, (HAUTEUR, LARGEUR, 3)), 0, 255)
    assert arret.immobile("camera_0", bruit.astype(np.uint8))   # bruit de capteur : toujours immobile
    assert not arret.immobile("camera_0", pixels_piece(1))   # la pièce a avancé
    assert not arret.immobile("camera_1", pixels_piece(1))   # chaque caméra a sa propre référence


def test_en_ligne_memes_verdicts_et_memes_scores_que_hors_ligne():
    val, test = vues_brutes("val"), vues_brutes("test")
    hors_ligne = evaluer(val, test)
    chaine = rejouer(test, hors_ligne["seuil"]["seuil"], noms_defaut=["fente_brisee", "vis_manquante", "marque_encre"])
    assert len(chaine.pieces) == len(PASSAGES["test"])
    for piece, cle in zip(chaine.pieces, PASSAGES["test"]):
        attendu = hors_ligne["verdicts_test"][cle]
        assert piece["sources"] == [cle]                     # une pièce = un passage, ni coupé ni fusionné
        assert piece["verdict"] == attendu["verdict"] and abs(piece["score"] - attendu["score"]) < 1e-4
        assert piece["images_recues"] == {c: IMAGES for c in CAMERAS}
        assert piece["delai_verdict_ms"] >= chaine.fin_piece_s * 1000
    nok, ok = chaine.pieces
    assert nok["verdict"] == NOK and nok["type_defaut"] == "vis_manquante" and nok["camera_decisive"] in ("camera_0", "camera_1")
    assert ok["verdict"] == OK and ok["type_defaut"] is None and ok["alerte_apres_ms"] is None
    # le défaut est signalé pendant le passage : dès que la pièce est suivie depuis min_images images
    assert 0 < nok["alerte_apres_ms"] < nok["duree_ms"]
    assert chaine.compteurs == {"recues": 2 * 3 * IMAGES, "traitees": 2 * 3 * IMAGES, "immobiles": 0, "hors_ordre": 0,
                                "convoyeur_vide": 0}
    assert all(abs(ms - 10) < 1e-6 for ms in chaine.latences_ms)


def test_une_ligne_qui_s_arrete_ne_change_pas_le_verdict():
    val, test = vues_brutes("val"), vues_brutes("test")
    seuil = evaluer(val, test)["seuil"]["seuil"]
    sans = rejouer(test, seuil, avec_pixels=True, detecteur_arret=DetecteurArret())
    avec = rejouer(test, seuil, avec_pixels=True, detecteur_arret=DetecteurArret(), arret=10)
    assert avec.compteurs["immobiles"] == 2 * 3 * 10 and sans.compteurs["immobiles"] == 0
    assert avec.compteurs["traitees"] == sans.compteurs["traitees"]
    assert [(p["verdict"], p["score"]) for p in avec.pieces] == [(p["verdict"], p["score"]) for p in sans.pieces]


def test_une_camera_muette_donne_non_concluant_pas_ok():
    val, test = vues_brutes("val"), vues_brutes("test")
    seuil = evaluer(val, test)["seuil"]["seuil"]
    chaine = rejouer(test, seuil, cameras=("camera_0", "camera_2"))
    nok, ok = chaine.pieces
    assert nok["verdict"] == NOK                             # un défaut vu par une caméra suffit
    assert ok["verdict"] == NON_CONCLUANT and ok["scores"]["camera_1"] is None


def test_image_hors_ordre_ecartee_et_convoyeur_vide_sans_piece():
    horloge = Horloge()
    chaine = InspectionEnLigne(lambda lot: [{"detections": []} for _ in lot], 0.5, horloge=horloge)
    chaine.traiter([ImageCamera("camera_0", 5, 0.0), ImageCamera("camera_0", 5, 0.0), ImageCamera("camera_0", 4, 0.0)])
    assert chaine.compteurs["hors_ordre"] == 2 and chaine.compteurs["convoyeur_vide"] == 1
    horloge.t = 10.0
    assert chaine.verifier_fin() is None and chaine.pieces == []


def test_journal_pieces_corrections_et_file_de_revision(tmp_path):
    val, test = vues_brutes("val"), vues_brutes("test")
    journal = Journal(tmp_path / "journal" / "pieces.sqlite")
    chaine = rejouer(test, evaluer(val, test)["seuil"]["seuil"], noms_defaut=["a", "vis_manquante"],
                     a_la_cloture=lambda piece, vues, analyses: journal.noter(piece, "dossier" if piece["verdict"] != OK else None))
    assert journal.bilan() == {NOK: 1, OK: 1}
    recentes = journal.pieces()
    assert [p["numero"] for p in recentes] == [2, 1] and recentes[1]["type_defaut"] == "vis_manquante"
    assert [v["camera"] for v in journal.vues(1)] == list(CAMERAS) and journal.vues(1)[0]["images_recues"] == IMAGES
    assert [p["numero"] for p in journal.pieces(a_revoir=True)] == [1]
    assert journal.corriger(1, NOK, "vis absente, confirmée") and not journal.corriger(99, OK)
    assert journal.pieces(a_revoir=True) == [] and journal.pieces()[1]["verdict_inspecteur"] == NOK
    assert len(chaine.pieces) == 2
    journal.fermer()


def test_file_de_revision_recadrages_et_pre_annotations(tmp_path):
    from inspection.journal import enregistrer_a_revoir
    val, test = vues_brutes("val"), vues_brutes("test")
    dossiers = []
    rejouer(test, evaluer(val, test)["seuil"]["seuil"], avec_pixels=True,
            a_la_cloture=lambda piece, vues, analyses: dossiers.append(
                enregistrer_a_revoir(tmp_path, piece, vues, analyses, taille=160)) if piece["verdict"] != OK else None)
    assert [d.name for d in dossiers] == ["piece_00001"]         # seule la pièce signalée part en révision
    images = sorted(dossiers[0].glob("*.jpg"))
    assert len(images) == 3 * 3                                  # 3 caméras, 3 images les plus suspectes chacune
    avec_defaut = (dossiers[0] / images[0].name.replace(".jpg", ".txt")).read_text().split()
    assert images[0].name.startswith("camera_0") and avec_defaut[0] == "1" and len(avec_defaut) == 5
    assert all(0 < float(v) < 1 for v in avec_defaut[1:])        # boîte du défaut, normalisée dans le recadrage
    sans_defaut = [f for f in dossiers[0].glob("camera_2_*.txt")]
    assert len(sans_defaut) == 3 and all(f.read_text() == "" for f in sans_defaut)   # la caméra 2 ne voit rien
    assert (dossiers[0] / "piece.json").exists()


def test_ecran_du_poste_pendant_et_apres_le_passage():
    from inspection.montage import image_direct
    val, test = vues_brutes("val"), vues_brutes("test")
    seuil = evaluer(val, test)["seuil"]["seuil"]
    par_image = {(v["cle"], v["camera"], img["n"]): img["detections"] for v in test for img in v["images"]}
    horloge = Horloge()
    chaine = InspectionEnLigne(lambda lot: [{"detections": par_image[(i.source[0], i.camera, i.source[1])]} for i in lot],
                               seuil, horloge=horloge, noms_defaut=["fente_brisee", "vis_manquante", "marque_encre"])
    attente = image_direct(chaine.instantane(), seuil, chaine.noms_defaut, CAMERAS, cellule=200, pied="pied")
    cle = PASSAGES["test"][0]
    for rang in range(IMAGES):
        horloge.t = rang / CADENCE
        chaine.traiter([ImageCamera(c, rang + 1, horloge.t, pixels_piece(rang), (cle, 100 + rang)) for c in CAMERAS])
    pendant = image_direct(chaine.instantane(), seuil, chaine.noms_defaut, CAMERAS, cellule=200, maintenant=horloge.t)
    horloge.t += 1.0
    assert chaine.verifier_fin()["verdict"] == NOK
    apres = image_direct(chaine.instantane(), seuil, chaine.noms_defaut, CAMERAS, cellule=200)
    assert attente.size == pendant.size == apres.size == (600, 40 + 180 + 200 + 54 + 70 + 34)

    def rouge(image):
        t = np.asarray(image).astype(int)
        return int(((t[..., 0] > 230) & (t[..., 1] < 90) & (t[..., 2] < 90)).sum())

    assert rouge(attente) == 0 and rouge(pendant) > 500          # cadres et scores rouges pendant le passage
    assert rouge(apres) > 600 * 60                               # bandeau du verdict NOK
