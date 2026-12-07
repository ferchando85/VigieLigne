"""Dinomaly, la méthode de la seconde expérience de la branche d'anomalies : le modèle (seuls le goulot et le décodeur
apprennent, les sorties gardées de l'encodeur donnent le même résultat que l'image), la perte, le plan du pas,
l'apprentissage (reproductible, dernier lot incomplet écarté), la note d'une pièce, et la lecture dans l'ordre que
fixe le protocole. Tout tourne sur le processeur, avec un encodeur minuscule aux poids tirés au hasard : aucun
poids n'est téléchargé et aucune image du jeu de données n'est lue."""
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.branche_anomalies import (CONFORMES, N_INTERCEPTE_PAS, PARTAGE, PRINCIPALE, SECONDAIRE, VOIT,
                                          resumer_dans_l_ordre)
from inspection.chemins import RACINE

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
from inspection import dinomaly as dm  # noqa: E402

PROTOCOLE = tomllib.loads((RACINE / "configs" / "branche_anomalies_dinomaly.toml").read_text())
COTE, ZONES = 56, 4                              # un encodeur de 4 × 4 zones, pour des tests rapides


def petit_modele(graine=0):
    from timm.models.vision_transformer import VisionTransformer
    torch.manual_seed(graine)
    encodeur = VisionTransformer(img_size=COTE, patch_size=14, embed_dim=48, depth=12, num_heads=4, reg_tokens=4,
                                 no_embed_class=True, init_values=1e-5, num_classes=0)
    regles = PROTOCOLE["encodeur"]
    return dm.Dinomaly(encodeur, regles["couches"], regles["groupes"], blocs=PROTOCOLE["decodeur"]["blocs"],
                       abandon=PROTOCOLE["decodeur"]["abandon_du_goulot"])


def test_seuls_le_goulot_et_le_decodeur_apprennent():
    modele = petit_modele()
    assert not any(p.requires_grad for p in modele.encodeur.parameters())
    appris = sum(p.numel() for p in modele.appris().parameters())
    assert appris == sum(p.numel() for p in modele.parameters() if p.requires_grad) > 0
    modele.train()
    assert not modele.encodeur.training and modele.goulot.training      # l'encodeur reste gelé pendant l'apprentissage
    # poids de départ du décodeur : tirés près de zéro, comme dans le script des auteurs
    poids = [m.weight for m in modele.appris().modules() if isinstance(m, torch.nn.Linear)]
    assert all(float(p.detach().abs().max()) <= 0.03 + 1e-6 for p in poids)


def test_les_sorties_gardees_de_l_encodeur_donnent_le_meme_resultat_que_l_image():
    modele, images = petit_modele(), torch.randn(3, 3, COTE, COTE)
    descriptions = modele.decrire(images)
    assert len(descriptions) == len(PROTOCOLE["encodeur"]["couches"])
    assert descriptions[0].shape == (3, ZONES * ZONES + modele.prefixe, 48) and modele.prefixe == 5
    condense = modele.condenser(descriptions)
    assert len(condense) == 1 + len(PROTOCOLE["encodeur"]["groupes"])
    directes, gardees = modele(images), modele.reconstruire([c.clone() for c in condense])
    for a, b in zip(directes[0] + directes[1], gardees[0] + gardees[1]):
        assert a.shape == (3, 48, ZONES, ZONES) and torch.equal(a, b)
    # une image redonnée à l'identique aurait une carte nulle : la carte mesure bien l'écart
    carte = dm.carte_d_anomalie(directes[0], directes[0], COTE, 32, {"noyau": 5, "ecart_type": 4})
    assert carte.shape == (3, 32, 32) and float(carte.abs().max()) < 1e-5


def test_le_plan_du_pas_et_la_part_des_zones_faciles_sont_ceux_du_protocole():
    a = PROTOCOLE["apprentissage"]
    pas = [dm.pas_d_apprentissage(i, a["iterations"], a["pas"], a["pas_final"], a["echauffement"])
           for i in range(a["iterations"])]
    assert pas[0] == 0 and pas[a["echauffement"] - 1] == pytest.approx(a["pas"]) == max(pas)
    assert pas[-1] == pytest.approx(a["pas_final"], rel=1e-3)
    assert all(x >= y for x, y in zip(pas[a["echauffement"]:], pas[a["echauffement"] + 1:]))
    parts = [dm.part_des_zones_faciles(i, a["part_des_zones_faciles"], a["montee"]) for i in (0, 500, 1000, 4999)]
    assert parts == pytest.approx([0, 0.45, 0.9, 0.9])


def test_la_perte_attenue_le_gradient_des_zones_deja_bien_redonnees():
    torch.manual_seed(0)
    cible = [torch.randn(2, 8, 4, 4)]
    def gradient(part):
        sortie = [(cible[0] + torch.linspace(0.1, 2, 32).view(2, 1, 4, 4) * torch.randn(2, 8, 4, 4)).requires_grad_()]
        torch.manual_seed(1)
        valeur = dm.perte(cible, sortie, part, 0.1)
        valeur.backward()
        return valeur.item(), sortie[0].grad
    torch.manual_seed(2)
    perte_pleine, plein = gradient(0.0)
    torch.manual_seed(2)
    perte_attenuee, attenue = gradient(0.5)
    assert perte_pleine == pytest.approx(perte_attenuee)             # la valeur de la perte ne change pas
    rapport = (attenue.abs().sum(dim=1) / plein.abs().sum(dim=1)).flatten()
    assert int((rapport < 0.11).sum()) == 16 and int((rapport > 0.99).sum()) == 16    # la moitié la plus facile


def test_l_apprentissage_est_reproductible_et_ecarte_le_dernier_lot_incomplet():
    reglages = dict(PROTOCOLE["apprentissage"], iterations=12, lot=4, echauffement=3, montee=6)
    def apprendre():
        modele = petit_modele(graine=3)
        torch.manual_seed(4)
        condenses = [c.clone() for c in modele.condenser(modele.decrire(torch.randn(10, 3, COTE, COTE)))]
        suivi = []
        resume = dm.apprendre(modele, condenses, reglages, graine=0, appareil="cpu", suivre=lambda i, p: suivi.append(i))
        return modele, resume
    (premier, resume), (second, _) = apprendre(), apprendre()
    assert (resume["images"], resume["lot"], resume["iterations"]) == (10, 4, 12)
    assert resume["perte_des_100_dernieres"] > 0 and not premier.training
    for a, b in zip(premier.appris().parameters(), second.appris().parameters()):
        assert torch.equal(a, b)
    depart = petit_modele(graine=3)
    assert any(not torch.equal(a, b) for a, b in zip(premier.appris().parameters(), depart.appris().parameters()))
    # moins d'images qu'un lot : le lot est toutes les images, l'apprentissage ne tourne pas à vide
    modele = petit_modele(graine=3)
    peu = [c[:3].clone() for c in modele.condenser(modele.decrire(torch.randn(3, 3, COTE, COTE)))]
    assert dm.apprendre(modele, peu, reglages, 0, "cpu")["lot"] == 3


def test_la_note_d_une_piece_est_la_moyenne_de_ses_points_les_plus_anormaux():
    cote, grille = 56, 4
    carte = np.zeros((cote, cote), np.float32)
    masque = np.zeros((cote, cote), bool)
    masque[10:50, 10:50] = True                                      # la pièce : 1600 points, donc 16 pour le score
    carte[20:24, 30:34] = 5.0                                        # 16 points très anormaux, dans la pièce
    carte[21, 31] = 9.0                                              # le plus anormal : case (1, 2) de la grille
    carte[0:5, 0:5] = 100.0                                          # hors de la pièce : ne compte pas
    note = dm.noter_la_piece(carte, masque, PROTOCOLE["score"]["part_des_points"], grille)
    assert note["score"] == pytest.approx((15 * 5.0 + 9.0) / 16)
    assert note["zone"] == (1, 2)
    zones = note["carte_des_zones"]
    assert zones.shape == (grille, grille) and zones[1, 2] == 9.0 == np.nanmax(zones)
    assert not np.isnan(zones).any()                                 # chaque case touche la pièce, ici
    assert int(note["points_du_score"].sum()) == 16 and int(note["points_du_score"][1, 2]) == 16
    # une pièce d'un seul point a quand même une note, et les cases hors de la pièce n'en ont pas
    seul = np.zeros((cote, cote), bool)
    seul[40, 5] = True
    note = dm.noter_la_piece(carte, seul, 0.01, grille)
    assert note["score"] == 0.0 and note["zone"] == (2, 0) and int(np.isnan(note["carte_des_zones"]).sum()) == 15


def test_les_images_sont_preparees_comme_le_demande_l_encodeur():
    regles = PROTOCOLE["encodeur"]
    bleu = np.zeros((COTE, COTE, 3), np.uint8)
    bleu[..., 0] = 255                                               # OpenCV range les couleurs en bleu, vert, rouge
    lot = dm.preparer([bleu, bleu], regles)
    assert lot.shape == (2, 3, COTE, COTE) and lot.dtype == torch.float32
    attendu = [(valeur - m) / e for valeur, m, e in zip((0, 0, 1), regles["moyenne"], regles["ecart_type"])]
    assert lot[0, :, 0, 0].tolist() == pytest.approx(attendu)        # rouge, vert, bleu


def mesures(interceptes, conformes_rejetees, part, plis_rejetes=None):
    piece = PROTOCOLE["controles"]["piece"]
    def bilan_(rejetes_piece, rejetes_conformes, conformes):
        return {piece: {"passages": 6, "rejetes": rejetes_piece}, CONFORMES: {"passages": conformes,
                                                                             "rejetes": rejetes_conformes}}
    base = {PRINCIPALE: {"bilan": bilan_(interceptes, conformes_rejetees, 5)},
            SECONDAIRE: {"bilan": bilan_(interceptes, conformes_rejetees, 5)}, "encre": {"part_sur_l_encre": part}}
    plis = {}
    for nom, rejetes in zip(PROTOCOLE["branche"]["plis"], plis_rejetes or []):
        plis[nom] = {analyse: {"bilan": bilan_(6, rejetes, 4)} for analyse in (PRINCIPALE, SECONDAIRE)}
    return base, plis


def test_la_lecture_suit_l_ordre_du_protocole():
    raison = PROTOCOLE["ordre"]["sinon"]
    # une condition du découpage principal manque : la lecture est rendue sans les plis, et elle le dit
    p = resumer_dans_l_ordre(PROTOCOLE, *mesures(6, 2, 0.8))[PRINCIPALE]
    assert (p["conclusion"], p["plis_mesures"], p["plis_a_mesurer"], p["raison"]) == (PARTAGE, False, False, raison)
    assert p["manque"] == ["pièces conformes du test rejetées"] and p["conformes_jamais_vues_rejetees"] is None
    assert set(p["manque"]) <= set(PROTOCOLE["ordre"]["plis_seulement_si"])
    p = resumer_dans_l_ordre(PROTOCOLE, *mesures(1, 0, 0.9))[PRINCIPALE]
    assert (p["conclusion"], p["plis_a_mesurer"]) == (N_INTERCEPTE_PAS, False)
    p = resumer_dans_l_ordre(PROTOCOLE, *mesures(6, 0, 0.1))[PRINCIPALE]
    assert (p["conclusion"], p["manque"]) == (PARTAGE, ["zone la plus anormale sur l'encre"])
    # les trois conditions sont remplies : pas de conclusion sans les plis, ils sont à mesurer
    p = resumer_dans_l_ordre(PROTOCOLE, *mesures(6, 0, 0.8))[PRINCIPALE]
    assert (p["conclusion"], p["plis_mesures"], p["plis_a_mesurer"]) == (None, False, True)
    p = resumer_dans_l_ordre(PROTOCOLE, *mesures(6, 0, 0.8, plis_rejetes=[0, 1]))[PRINCIPALE]      # deux plis sur quatre
    assert (p["conclusion"], p["plis_a_mesurer"]) == (None, True)
    # tous les plis mesurés : la grille se lit en entier, et ce sont eux qui décident
    p = resumer_dans_l_ordre(PROTOCOLE, *mesures(6, 0, 0.8, plis_rejetes=[0, 1, 1, 0]))[PRINCIPALE]
    assert (p["conclusion"], p["plis_mesures"], p["conformes_jamais_vues_rejetees"]) == (VOIT, True, 2)
    p = resumer_dans_l_ordre(PROTOCOLE, *mesures(6, 0, 0.8, plis_rejetes=[2, 1, 1, 0]))[PRINCIPALE]
    assert (p["conclusion"], p["manque"]) == (PARTAGE, ["pièces conformes jamais vues rejetées"])
    assert math.isclose(p["part_sur_l_encre"], 0.8)


def test_le_masque_d_encre_ne_sert_qu_a_lire_la_carte(tmp_path):
    """Contrôle b : le point le plus anormal est-il dans une zone qui touche l'encre, l'encre est-elle classée
    au-dessus du reste de la pièce, et quelle part des points du score est sur l'encre?"""
    cv2 = pytest.importorskip("cv2")
    from inspection.anomalie import zones_de_la_piece
    from inspection.conveyorad import CLASSES_DEFAUT
    from scripts.branche_anomalies_dinomaly import lire_l_encre, part_des_points_sur_l_encre
    encre_ = next(i for i, c in CLASSES_DEFAUT.items() if c == PROTOCOLE["controles"]["classe"])
    image = tmp_path / "0001.png"
    types, objet = np.zeros((200, 200), np.uint8), np.zeros((200, 200), np.uint8)
    objet[60:140, 60:140] = 255                                      # la pièce
    types[70:80, 70:80] = encre_                                     # une marque d'encre, en haut à gauche de la pièce
    cv2.imwrite(str(image.with_name("0001_type.png")), types)
    cv2.imwrite(str(image.with_name("0001_bg.png")), objet)
    origine, cote, grille, boite = (50, 50), 100, 4, [60, 60, 140, 140]      # fenêtre de 100 px, cases de 25 px
    masque = zones_de_la_piece(boite, origine, cote, 100)

    def lire(sommet):                                                # une carte dont le point le plus anormal est là
        carte = np.zeros((100, 100), np.float32)
        carte[sommet[0] - 4:sommet[0] + 4, sommet[1] - 4:sommet[1] + 4] = 1.0     # 64 points : le 1 % de la pièce
        return lire_l_encre(image, dm.noter_la_piece(carte, masque, 0.01, grille), origine, cote, [encre_])
    sur = lire((25, 25))                                             # dans la case de l'encre
    assert sur == {"visible": True, "touche": True, "auroc": pytest.approx(sur["auroc"]),
                   "part_des_points_du_score": 1.0} and sur["auroc"] > 0.8
    ailleurs = lire((75, 75))                                        # à l'autre bout de la pièce
    assert (ailleurs["visible"], ailleurs["touche"], ailleurs["part_des_points_du_score"]) == (True, False, 0.0)
    assert ailleurs["auroc"] < 0.5
    assert lire_l_encre(tmp_path / "sans_masque.png", {}, origine, cote, [encre_]) is None
    # la part rapportée : la moyenne sur les images qui font le score de la pièce visée, caméra décisive
    piece = PROTOCOLE["controles"]["piece"]
    vues = [{"cle": "a", "camera": "camera_0", "partition": "test",
             "images": [{"n": n, "score": score, "encre": encre} for n, (score, encre) in enumerate(
                 [(0.9, sur), (0.8, ailleurs), (0.7, ailleurs), (0.1, sur)])]}]
    passages = [{"cle": "a", "groupe": piece, "camera_decisive": "camera_0"},
                {"cle": "b", "groupe": CONFORMES, "camera_decisive": "camera_0"}]
    assert part_des_points_sur_l_encre(PROTOCOLE, passages, vues) == pytest.approx(1 / 3, abs=1e-4)
    assert part_des_points_sur_l_encre(PROTOCOLE, passages[1:], vues) is None
