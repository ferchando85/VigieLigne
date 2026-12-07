"""La branche d'anomalies sur des images fabriquées : la fenêtre, les zones de la pièce, la banque et la carte.
Le réseau des tests est un petit réseau aux poids tirés au hasard (graine fixe) : aucun téléchargement."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.anomalie import (Banque, Descripteur, auroc_des_pixels, construire_banque, cote_de_fenetre, decouper,
                                 noter, pixels_par_zone, rectangle_de_zone, sous_echantillon_glouton,
                                 zones_de_la_piece, zones_notees)

torch = pytest.importorskip("torch")
REGLAGES = {"couches": ["layer2", "layer3"], "voisinage": 3}
COTE, REDUIT, GRILLE = 512, 256, 32


class PetitReseau(torch.nn.Module):
    """Mêmes noms de couches et mêmes pas que le réseau du protocole (8 px puis 16 px), en beaucoup plus petit."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv1, self.bn1 = torch.nn.Conv2d(3, 8, 7, 2, 3), torch.nn.Identity()
        self.relu, self.maxpool = torch.nn.ReLU(), torch.nn.MaxPool2d(3, 2, 1)
        self.layer1 = torch.nn.Conv2d(8, 8, 3, 1, 1)
        self.layer2, self.layer3 = torch.nn.Conv2d(8, 16, 3, 2, 1), torch.nn.Conv2d(16, 32, 3, 2, 1)


def scene(graine, tache=None, decalage=(0, 0)):
    """Une « pièce » : un rectangle texturé sur un fond uni. `tache` : (x, y) d'un point d'encre dans l'image."""
    alea = np.random.default_rng(graine)
    image = np.full((900, 1200, 3), 60, np.uint8)
    boite = [400 + decalage[0], 300 + decalage[1], 800 + decalage[0], 620 + decalage[1]]
    motif = np.indices((320, 400)).sum(0) // 16 % 2 * 40 + 120          # un damier : la texture de la pièce conforme
    piece = motif[..., None] + alea.integers(-6, 7, (320, 400, 3))
    image[boite[1]:boite[3], boite[0]:boite[2]] = np.clip(piece, 0, 255)
    if tache:
        image[tache[1] - 12:tache[1] + 12, tache[0] - 12:tache[0] + 12] = (200, 30, 30)
    return image, boite


def test_le_cote_de_la_fenetre_vient_des_boites_de_la_banque():
    boites = [[0, 0, c, c / 2] for c in range(100, 200)]                # plus grands côtés : 100 à 199
    assert cote_de_fenetre(boites, 95, 1.25) == round(np.percentile(range(100, 200), 95) * 1.25)
    assert cote_de_fenetre([[10, 10, 30, 110]], 95, 1.0) == 100         # le plus grand des deux côtés


def test_la_fenetre_garde_l_echelle_et_se_complete_de_noir_au_bord():
    image = np.full((100, 200, 3), 255, np.uint8)
    carre, origine = decouper(image, [150, 20, 250, 60], 80, 40)        # boîte centrée en (200, 40) : à cheval sur le bord
    assert origine == (160, 0) and carre.shape == (40, 40, 3)
    assert (carre[:, :20] == 255).all() and (carre[:, 20:] == 0).all()  # la moitié droite est hors de l'image
    carre, origine = decouper(image, [90, 40, 110, 60], 40, 40)         # au milieu : rien n'est complété
    assert origine == (80, 30) and (carre == 255).all()


def test_seules_les_zones_de_la_piece_sont_notees():
    masque = zones_de_la_piece([100, 200, 300, 300], (0, 0), 400, 4)    # zones de 100 px : centres à 50, 150, 250, 350
    assert masque.tolist() == [[False] * 4, [False] * 4, [False, True, True, False], [False] * 4]
    mince = zones_de_la_piece([210, 10, 220, 390], (0, 0), 400, 4)      # plus mince qu'une zone : aucun centre dedans
    assert mince.sum() == 1 and mince[2, 2]                             # la zone qui contient le centre de la boîte
    assert rectangle_de_zone(1, 2, (10, 20), 400, 4) == [210.0, 120.0, 310.0, 220.0]


def test_le_sous_echantillon_couvre_tout_ce_qu_il_a_vu():
    alea = torch.Generator().manual_seed(1)
    groupes = [torch.randn(200, 16, generator=alea) * 0.05 + centre for centre in (0.0, 5.0, -5.0)]
    vecteurs = torch.cat(groupes + [torch.full((1, 16), 20.0)])         # trois groupes serrés et un point isolé
    gardes = sous_echantillon_glouton(vecteurs, 0.02, 8, graine=0)
    assert len(gardes) == round(601 * 0.02) and gardes.tolist() == sorted(set(gardes.tolist()))
    assert 600 in gardes.tolist()                                       # le point isolé est gardé
    assert {int(i) // 200 for i in gardes if i < 600} == {0, 1, 2}      # et chaque groupe est représenté
    assert sous_echantillon_glouton(vecteurs, 0.02, 8, graine=0).tolist() == gardes.tolist()     # même graine
    assert len(sous_echantillon_glouton(vecteurs[:5], 1.0, 8, graine=0)) == 5
    assert len(sous_echantillon_glouton(vecteurs[:5], 0.01, 8, graine=0)) == 1                  # au moins un


def decrire_scene(descripteur, image, boite):
    carre, origine = decouper(image, boite, COTE, REDUIT)
    return descripteur.decrire([carre])[0], zones_de_la_piece(boite, origine, COTE, GRILLE), origine


def test_une_tache_sur_une_piece_conforme_ressort_et_la_zone_la_plus_anormale_est_dessus():
    descripteur = Descripteur(REGLAGES, reseau=PetitReseau())
    conformes = [scene(g, decalage=(d, -d)) for g, d in enumerate((-20, -8, 0, 8, 20))]
    decrites = [decrire_scene(descripteur, image, boite) for image, boite in conformes]
    assert decrites[0][0].shape == (GRILLE, GRILLE, 16 + 32)
    zones = torch.cat([zones_notees(description, masque) for description, masque, _ in decrites])
    banque = construire_banque(zones, {"part": 0.25, "dimension_projection": 16}, graine=0)
    assert len(zones) == sum(int(m.sum()) for _, m, _ in decrites) and len(banque) == round(len(zones) * 0.25)
    # une pièce conforme que la banque n'a pas vue, puis la même avec une tache
    image, boite = scene(99, decalage=(4, 4))
    description, masque, origine = decrire_scene(descripteur, image, boite)
    carte, score_conforme, _ = noter(description, masque, banque)
    assert np.isnan(carte[~masque]).all() and not np.isnan(carte[masque]).any()
    tachee, boite = scene(99, tache=(540, 420), decalage=(4, 4))
    description, masque, origine = decrire_scene(descripteur, tachee, boite)
    carte, score, (ligne, colonne) = noter(description, masque, banque)
    assert score > 1.5 * score_conforme
    x1, y1, x2, y2 = rectangle_de_zone(ligne, colonne, origine, COTE, GRILLE)
    assert x1 - 16 <= 540 <= x2 + 16 and y1 - 16 <= 420 <= y2 + 16      # la zone la plus anormale est sur la tache
    # la mesure avec un masque d'encre : dans l'image, les pixels de la tache sont classés au-dessus du reste
    encre = np.zeros(tachee.shape[:2], bool)
    encre[420 - 12:420 + 12, 540 - 12:540 + 12] = True
    piece = np.zeros_like(encre)
    piece[boite[1]:boite[3], boite[0]:boite[2]] = True
    n_encre, n_reste = (pixels_par_zone(m, origine, COTE, GRILLE) for m in (encre, piece & ~encre))
    assert n_encre.sum() == 24 * 24 and n_encre[ligne, colonne] > 0
    assert auroc_des_pixels(carte, n_encre, n_reste) > 0.95


def test_l_auroc_des_pixels_se_calcule_par_zones_avec_les_ex_aequo():
    carte = np.array([[1.0, 2.0], [2.0, np.nan]], np.float32)
    encre, reste = np.array([[0, 3], [0, 9]]), np.array([[4, 1], [2, 9]])     # la zone sans note ne compte pas
    # 3 pixels d'encre à 2,0; reste : 4 pixels à 1,0 (battus) et 3 pixels à 2,0 (ex aequo) -> (4 + 1,5) / 7
    assert auroc_des_pixels(carte, encre, reste) == pytest.approx((4 + 0.5 * 3) / 7)
    assert auroc_des_pixels(carte, np.zeros((2, 2), int), reste) is None       # pas d'encre visible
    assert auroc_des_pixels(carte, encre, np.zeros((2, 2), int)) is None
    masque = np.zeros((40, 40), bool)
    masque[0:10, 30:40] = True                                                 # 100 pixels en haut à droite
    assert pixels_par_zone(masque, (0, 0), 40, 2).tolist() == [[0, 100], [0, 0]]
    assert pixels_par_zone(masque, (20, 0), 40, 2).tolist() == [[100, 0], [0, 0]]   # fenêtre décalée
    assert pixels_par_zone(masque, (100, 100), 40, 2).sum() == 0               # masque hors de la fenêtre


def test_la_banque_rend_la_distance_a_la_plus_proche_voisine():
    banque = Banque(torch.tensor([[0.0, 0.0], [10.0, 0.0]]))
    distances = banque.distances(torch.tensor([[1.0, 0.0], [10.0, 3.0], [5.0, 0.0]]), bloc=2)
    assert distances.tolist() == pytest.approx([1.0, 3.0, 5.0]) and len(banque) == 2
