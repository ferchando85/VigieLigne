"""Branche d'anomalies : PatchCore (Roth et al., CVPR 2022), écrit pour le projet d'après l'article.

Un réseau gelé, entraîné sur ImageNet, décrit chaque petite zone de la fenêtre qui entoure la pièce. Une banque,
par caméra, garde une part des descriptions vues sur des pièces conformes. Une zone est d'autant plus anormale
qu'elle est loin de sa plus proche voisine dans la banque. Il n'y a aucun entraînement.

Les réglages viennent de configs/branche_anomalies.toml, écrit avant toute mesure, et ne sont pas des paramètres
qu'on essaie : ce module ne fait que les appliquer. Aucun masque et aucune annotation n'entrent ici; ce qui
compare la carte d'anomalie aux masques de l'auteur est à part (fonctions « encre » en bas de fichier), et ne
sert qu'à mesurer.
"""
import cv2
import numpy as np

MOYENNE_IMAGENET, ECART_IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- la fenêtre
def cote_de_fenetre(boites, centile, marge):
    """Côté de la fenêtre carrée d'une caméra : centile du plus grand côté des boîtes de la pièce, fois la marge."""
    cotes = [max(b[2] - b[0], b[3] - b[1]) for b in boites]
    return int(round(float(np.percentile(cotes, centile)) * marge))


def decouper(image, boite, cote, cote_reduit):
    """Fenêtre carrée de côté `cote` centrée sur la boîte, complétée par du noir hors de l'image, puis réduite.

    Renvoie (carré BGR de côté `cote_reduit`, origine (x0, y0) de la fenêtre dans l'image). Le côté est fixe :
    l'échelle de la pièce est gardée, et une pièce coupée par le bord reste à sa place dans la fenêtre."""
    x0 = int(round((boite[0] + boite[2]) / 2 - cote / 2))
    y0 = int(round((boite[1] + boite[3]) / 2 - cote / 2))
    hauteur, largeur = image.shape[:2]
    carre = np.zeros((cote, cote, 3), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + cote, largeur), min(y0 + cote, hauteur)
    if xb > xa and yb > ya:
        carre[ya - y0:yb - y0, xa - x0:xb - x0] = image[ya:yb, xa:xb]
    return cv2.resize(carre, (cote_reduit, cote_reduit), interpolation=cv2.INTER_AREA), (x0, y0)


def zones_de_la_piece(boite, origine, cote, grille):
    """Masque (grille, grille) des zones notées : celles dont le centre est dans la boîte de la pièce. Si la boîte
    est plus mince qu'une zone, la zone qui contient son centre : toute image suivie a au moins une zone."""
    pas = cote / grille
    cx = origine[0] + (np.arange(grille) + 0.5) * pas
    cy = origine[1] + (np.arange(grille) + 0.5) * pas
    masque = ((cy >= boite[1]) & (cy <= boite[3]))[:, None] & ((cx >= boite[0]) & (cx <= boite[2]))[None, :]
    if not masque.any():
        colonne = int(np.clip(((boite[0] + boite[2]) / 2 - origine[0]) // pas, 0, grille - 1))
        ligne = int(np.clip(((boite[1] + boite[3]) / 2 - origine[1]) // pas, 0, grille - 1))
        masque[ligne, colonne] = True
    return masque


def points_sur_l_objet(objet, origine, cote, grille):
    """Masque (grille, grille) des points de la fenêtre situés sur l'objet : ceux dont le centre tombe sur un pixel
    vrai de `objet`, le masque booléen de l'image entière. Hors de l'image, un point n'est sur rien."""
    pas = cote / grille
    xs = np.floor(origine[0] + (np.arange(grille) + 0.5) * pas).astype(int)
    ys = np.floor(origine[1] + (np.arange(grille) + 0.5) * pas).astype(int)
    hauteur, largeur = objet.shape[:2]
    dans_x, dans_y = (xs >= 0) & (xs < largeur), (ys >= 0) & (ys < hauteur)
    masque = np.zeros((grille, grille), bool)
    masque[np.ix_(dans_y, dans_x)] = objet[np.ix_(ys[dans_y], xs[dans_x])]
    return masque


def rectangle_de_zone(ligne, colonne, origine, cote, grille):
    """La zone (ligne, colonne) de la grille, en pixels de l'image d'origine : [x1, y1, x2, y2]."""
    pas = cote / grille
    return [round(origine[0] + colonne * pas, 1), round(origine[1] + ligne * pas, 1),
            round(origine[0] + (colonne + 1) * pas, 1), round(origine[1] + (ligne + 1) * pas, 1)]


# ---------------------------------------------------------------- la description d'une zone
class Descripteur:
    """Le réseau gelé qui décrit les zones. `reseau` : un modèle déjà construit (les tests en donnent un petit);
    sinon celui du protocole, avec ses poids ImageNet, téléchargés par torchvision à la première utilisation."""

    def __init__(self, reglages, appareil="cpu", reseau=None):
        import torch
        if reseau is None:
            import torchvision
            reseau = getattr(torchvision.models, reglages["reseau"])(weights=reglages["poids"])
        self.torch, self.appareil = torch, appareil_torch(appareil)
        self.reseau = reseau.eval().to(self.appareil)
        for parametre in self.reseau.parameters():
            parametre.requires_grad_(False)
        self.couches, self.voisinage = list(reglages["couches"]), int(reglages["voisinage"])
        self.moyenne = torch.tensor(MOYENNE_IMAGENET).view(1, 3, 1, 1)
        self.ecart = torch.tensor(ECART_IMAGENET).view(1, 3, 1, 1)

    def decrire(self, carres):
        """Carrés BGR (uint8, même côté) -> descriptions (nombre, grille, grille, dimension), sur le processeur."""
        torch, fonctions, r = self.torch, self.torch.nn.functional, self.reseau
        lot = torch.from_numpy(np.stack(carres)[..., ::-1].copy()).permute(0, 3, 1, 2).float().div(255)
        lot = ((lot - self.moyenne) / self.ecart).to(self.appareil)
        with torch.inference_mode():
            cartes, x = {}, r.maxpool(r.relu(r.bn1(r.conv1(lot))))
            for nom in ("layer1", "layer2", "layer3"):         # le réseau s'arrête à la dernière couche utile
                x = cartes[nom] = getattr(r, nom)(x)
            lisses = [fonctions.avg_pool2d(cartes[nom], self.voisinage, 1, self.voisinage // 2) for nom in self.couches]
            grille = lisses[0].shape[-2:]
            lisses = [lisses[0]] + [fonctions.interpolate(c, size=grille, mode="bilinear", align_corners=False)
                                    for c in lisses[1:]]
            return torch.cat(lisses, 1).permute(0, 2, 3, 1).float().cpu()


# ---------------------------------------------------------------- la banque
def appareil_torch(appareil):
    """Le nom d'appareil de la chaîne (« 0 », « mps », « cpu ») tel que torch l'attend."""
    return f"cuda:{appareil}" if str(appareil).isdigit() else str(appareil)


def ecarts(a, b):
    """Distances euclidiennes entre chaque ligne de a et chaque ligne de b : (lignes de a, lignes de b). Écrit avec
    un produit de matrices, qui existe sur tous les appareils (processeur, GPU NVIDIA, GPU Apple)."""
    import torch
    carres = (a * a).sum(1, keepdim=True) + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return torch.sqrt(torch.clamp(carres, min=0.0))


def sous_echantillon_glouton(vecteurs, part, dimension, graine, appareil="cpu"):
    """Indices (triés) des vecteurs que la banque garde : de proche en proche, celui qui est le plus loin de tous
    ceux déjà gardés, dans une projection aléatoire de dimension réduite. `part` : part gardée (au moins un)."""
    import torch
    nombre = vecteurs.shape[0]
    a_garder = max(1, int(round(nombre * part)))
    if a_garder >= nombre:
        return torch.arange(nombre)
    alea = torch.Generator().manual_seed(graine)
    projection = torch.randn(vecteurs.shape[1], dimension, generator=alea) / dimension ** 0.5
    points = (vecteurs @ projection).to(appareil_torch(appareil))
    choisi = int(torch.randint(nombre, (1,), generator=alea))
    gardes, distances = [choisi], ecarts(points, points[choisi:choisi + 1]).squeeze(1)
    for _ in range(a_garder - 1):
        choisi = int(torch.argmax(distances))
        gardes.append(choisi)
        distances = torch.minimum(distances, ecarts(points, points[choisi:choisi + 1]).squeeze(1))
    return torch.tensor(sorted(gardes))


class Banque:
    """Les descriptions gardées pour une caméra. `distances` : pour chaque zone, la distance à sa plus proche voisine."""

    def __init__(self, vecteurs, appareil="cpu"):
        self.appareil = appareil_torch(appareil)
        self.vecteurs = vecteurs.to(self.appareil)

    def __len__(self):
        return self.vecteurs.shape[0]

    def distances(self, zones, bloc=2048):
        import torch
        sorties = [ecarts(zones[i:i + bloc].to(self.appareil), self.vecteurs).min(1).values.cpu()
                   for i in range(0, zones.shape[0], bloc)]
        return torch.cat(sorties) if sorties else torch.empty(0)


def zones_notees(description, masque):
    """Les descriptions des zones de la pièce d'une image : (zones, dimension)."""
    import torch
    return description[torch.from_numpy(masque)]


def construire_banque(zones, reglages, graine, appareil="cpu"):
    """zones : (zones, dimension), les zones de la pièce de toutes les images conformes d'une caméra. La banque en
    garde la part du protocole, choisie par le sous-échantillon glouton."""
    gardes = sous_echantillon_glouton(zones, reglages["part"], reglages["dimension_projection"], graine, appareil)
    return Banque(zones[gardes], appareil)


def noter(description, masque, banque):
    """Une image : description (grille, grille, dimension) et zones de la pièce -> carte des distances (NaN hors de
    la pièce), score de l'image (sa zone la plus anormale) et position (ligne, colonne) de cette zone."""
    carte = np.full(masque.shape, np.nan, np.float32)
    carte[masque] = banque.distances(zones_notees(description, masque)).numpy()
    ligne, colonne = np.unravel_index(int(np.nanargmax(carte)), carte.shape)
    return carte, float(carte[ligne, colonne]), (int(ligne), int(colonne))


# ---------------------------------------------------------------- mesure seulement : la carte et le masque d'encre
def pixels_par_zone(masque, origine, cote, grille):
    """Nombre de pixels vrais du masque (image entière, booléen) dans chaque zone de la fenêtre : (grille, grille)."""
    ys, xs = np.nonzero(masque)
    colonnes = np.floor((xs - origine[0]) * grille / cote).astype(int)
    lignes = np.floor((ys - origine[1]) * grille / cote).astype(int)
    dedans = (colonnes >= 0) & (colonnes < grille) & (lignes >= 0) & (lignes < grille)
    compte = np.zeros((grille, grille), np.int64)
    np.add.at(compte, (lignes[dedans], colonnes[dedans]), 1)
    return compte


def auroc_des_pixels(carte, encre, reste):
    """Dans une image : les pixels d'encre sont-ils classés au-dessus du reste de la pièce? Chaque pixel prend la
    distance de sa zone; `encre` et `reste` : nombre de pixels de chaque sorte par zone. Ex aequo comptés pour
    moitié. None si l'une des deux sortes manque parmi les zones notées."""
    notees = ~np.isnan(carte)
    valeurs, positifs, negatifs = carte[notees], encre[notees].astype(float), reste[notees].astype(float)
    if positifs.sum() == 0 or negatifs.sum() == 0:
        return None
    ordre = np.argsort(valeurs, kind="stable")
    valeurs, positifs, negatifs = valeurs[ordre], positifs[ordre], negatifs[ordre]
    dessous = np.cumsum(negatifs) - negatifs                   # pixels du reste dans des zones strictement moins notées
    _, debut, inverse = np.unique(valeurs, return_index=True, return_inverse=True)
    dessous = dessous[debut][inverse]                          # ... ex aequo : même base pour toute la valeur
    egaux = np.bincount(inverse, weights=negatifs)[inverse]
    return float((positifs * (dessous + 0.5 * egaux)).sum() / (positifs.sum() * negatifs.sum()))
