import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import analyser_vue, suivre
from inspection.metriques import agreger_suivi, centile_95, intervalle_wilson, metriques_suivi_vue
from inspection.suiveur import SuiveurIoU, matrice_iou, piste_principale
from tests.imitation import IMAGES, vue_brute


def test_iou_boites_identiques_et_disjointes():
    m = matrice_iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [20, 20, 30, 30]])
    assert abs(m[0, 0] - 1) < 1e-6 and m[0, 1] == 0


def _objet_en_mouvement(suiveur, debut, n, x0, pas=3, sauts=()):
    for k in range(n):
        x = x0 + pas * k                         # la boîte se recouvre d'une image à l'autre
        boites = [] if k in sauts else [[x, 50, x + 40, 90]]
        suiveur.mettre_a_jour(debut + k, boites, [0] * len(boites), [0.8] * len(boites))


def test_un_objet_donne_une_seule_piste():
    s = SuiveurIoU()
    _objet_en_mouvement(s, 0, 20, 0)
    pistes = s.toutes_les_pistes()
    assert len(pistes) == 1 and len(pistes[0].images) == 20


def test_la_piste_se_termine_apres_des_manques_et_un_nouvel_objet_a_un_nouvel_id():
    s = SuiveurIoU(max_manques=2)
    _objet_en_mouvement(s, 0, 10, 0)
    for image in range(10, 20):                  # dix images vides : la piste doit se fermer
        s.mettre_a_jour(image, [], [], [])
    _objet_en_mouvement(s, 20, 10, 0)            # même endroit, mais après une pause : nouvel objet
    assert len(s.toutes_les_pistes()) == 2


def test_compenser_le_mouvement_garde_la_piste_quand_le_convoyeur_va_vite():
    # 12 px par image pour une boîte de 40 px : IoU de 0,54 d'une image à la suivante, mais de 0,25 seulement
    # après une image sautée, sous le seuil. En prolongeant la vitesse observée, la piste continue.
    simple, compense = SuiveurIoU(seuil_iou=0.3), SuiveurIoU(seuil_iou=0.3, compenser_mouvement=True)
    for s in (simple, compense):
        _objet_en_mouvement(s, 0, 12, 0, pas=12, sauts={6})
    assert len(simple.toutes_les_pistes()) == 2
    assert len(compense.toutes_les_pistes()) == 1


def test_la_piste_principale_est_la_plus_longue():
    s = SuiveurIoU()
    for image in range(10):
        boites = [[3 * image, 50, 3 * image + 40, 90]] + ([[500, 500, 520, 520]] if image < 2 else [])
        s.mettre_a_jour(image, boites, [0] * len(boites), [0.5] * len(boites))
    assert len(piste_principale(s.toutes_les_pistes()).images) == 10


def test_metriques_de_suivi_d_une_vue():
    reelles = {i: [10 * i, 0, 10 * i + 100, 100] for i in range(10)}
    pistes = [{"images": list(range(5)), "boites": [reelles[i] for i in range(5)]},          # la pièce, 1re moitié
              {"images": list(range(5, 10)), "boites": [reelles[i] for i in range(5, 10)]},  # la pièce, 2e moitié
              {"images": list(range(4)), "boites": [[900, 900, 950, 950]] * 4},              # un objet parasite
              {"images": [0], "boites": [[0, 0, 5, 5]]}]                                     # une détection isolée
    m = metriques_suivi_vue(pistes, reelles)
    assert (m["piece_trouvee"], m["pistes_de_la_piece"], m["id_en_trop"]) == (True, 2, 1)
    assert (m["fausses_pistes"], m["pistes_courtes"], m["changements_id"], m["images_couvertes"]) == (1, 1, 1, 10)
    assert m["changements_id_au_bord"] == 1      # ici la boîte réelle touche le haut de l'image
    loin = {i: [10 * i + 50, 50, 10 * i + 150, 150] for i in range(10)}
    coupee = [{"images": list(range(5)), "boites": [loin[i] for i in range(5)]},
              {"images": list(range(5, 10)), "boites": [loin[i] for i in range(5, 10)]}]
    m_loin = metriques_suivi_vue(coupee, loin)
    assert (m_loin["changements_id"], m_loin["changements_id_au_bord"]) == (1, 0)
    total = agreger_suivi([m, m])
    assert (total["vues"], total["pieces_manquees"], total["id_en_trop"], total["id_en_trop_par_piece"]) == (2, 0, 2, 1.0)
    assert total["precision_pistes"] == 0.5 and total["rappel_pieces"] == 1.0


def test_centile_95_par_le_rang_le_plus_proche():
    assert centile_95([307.0, 570.5]) == 570.5                   # deux mesures : la plus grande, jamais la plus petite
    assert centile_95(list(range(1, 101))) == 95
    assert centile_95(list(range(1, 301))) == 285
    assert centile_95([4.0]) == 4.0


def test_intervalle_de_wilson():
    bas, haut = intervalle_wilson(20, 20)
    assert haut == 1.0 and 0.83 < bas < 0.85     # 20 sur 20 ne prouve pas 100 %
    assert intervalle_wilson(0, 0) is None


def test_chaque_suiveur_suit_la_piece_d_une_vue_brute():
    vue = vue_brute("connector/NOK/nominal/1/exp_a", "camera_0", [0.7] * IMAGES)
    for nom in ("iou", "iou_mouvement", "bytetrack", "aucun"):
        pistes = suivre(vue["images"], nom)
        assert len(pistes) == 1 and len(pistes[0].images) >= IMAGES - 1, nom
        # `indices` permet de retrouver la détection (et donc ses défauts) dans chaque image
        assert all(vue["images"][0]["detections"][i]["conf"] == 0.9 for i in pistes[0].indices), nom


def test_analyse_d_une_vue_score_type_vote_et_vue_trop_courte():
    vue = vue_brute("connector/NOK/nominal/1/exp_a", "camera_0", [0.2, 0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1], classe=1)
    a = analyser_vue(vue)
    assert abs(a["score"] - 0.8) < 1e-9 and a["classe_votee"] == 1      # moyenne des 3 images les plus suspectes
    assert len(a["images_suivies"]) == IMAGES and a["id_principale"] is not None
    courte = vue_brute("connector/NOK/nominal/1/exp_a", "camera_0", [0.9] * 3, images=3)
    assert analyser_vue(courte)["score"] is None                        # moins de 5 images suivies : pas de score
    # un « défaut » détecté hors de la pièce n'est pas compté quand on exige qu'il soit dans la boîte
    vue["images"][1]["detections"][0]["defauts"][0]["boite"] = [300, 5, 312, 17]
    assert analyser_vue(vue, dans_la_piece=True)["confiances"][1] == 0.0
