"""Perturbations synthétiques déclarées et statistiques simples d'une image, pour le cycle MLOps.

Les perturbations imitent quatre causes de dérive qu'une ligne connaît : l'éclairage change, la mise au point se
dérègle, le capteur devient bruité, une caméra est heurtée. Elles sont appliquées à l'image native, avant la
chaîne, avec les paramètres de configs/cycle_mlops.toml. Ce sont des imitations simples : elles ne remplacent pas
une vraie dérive, et elles ne servent que là où les conditions non nominales de ConveyorAD ne suffisent pas.

Les statistiques (luminosité, contraste, netteté) sont ce qu'une ligne peut mesurer en direct sans étiquette. Elles
sont calculées sur l'image grise prise un pixel sur 4 : c'est assez pour voir un changement, et cela coûte moins
d'une milliseconde.
"""
import cv2
import numpy as np

ORIGINE = "origine"                 # variante sans perturbation : l'image telle que le jeu de données la fournit
PAS_STATISTIQUES = 4


def eclairage(pixels, gain, **_):
    """Surexposition : chaque pixel est multiplié par `gain`, puis écrêté à 255."""
    return cv2.convertScaleAbs(pixels, alpha=gain, beta=0)


def flou(pixels, sigma, **_):
    """Mise au point déréglée : flou gaussien d'écart type `sigma` (pixels natifs)."""
    return cv2.GaussianBlur(pixels, (0, 0), sigmaX=sigma, sigmaY=sigma)


def bruit(pixels, sigma, graine=0, **_):
    """Capteur bruité : bruit gaussien d'écart type `sigma` (niveaux de gris), tiré avec une graine fixe."""
    alea = np.random.default_rng(graine)
    return np.clip(pixels.astype(np.float32) + alea.normal(0.0, sigma, pixels.shape).astype(np.float32),
                   0, 255).astype(np.uint8)


def camera_decalee(pixels, decalage_x, decalage_y, **_):
    """Caméra heurtée : le champ glisse de `decalage_x` x largeur et de `decalage_y` x hauteur; la zone qui n'est
    plus filmée est noire."""
    hauteur, largeur = pixels.shape[:2]
    glissement = np.float32([[1, 0, decalage_x * largeur], [0, 1, decalage_y * hauteur]])
    return cv2.warpAffine(pixels, glissement, (largeur, hauteur), borderValue=(0, 0, 0))


PERTURBATIONS = {"eclairage": eclairage, "flou": flou, "bruit": bruit, "camera_decalee": camera_decalee}
LIBELLES_PERTURBATION = {"eclairage": "éclairage (surexposition)", "flou": "flou (mise au point)",
                         "bruit": "bruit du capteur", "camera_decalee": "caméra décalée"}


def appliquer(nom, pixels, parametres, camera, graine=0):
    """Image perturbée, ou l'image inchangée si la variante est « origine » ou si cette caméra n'est pas touchée."""
    if nom == ORIGINE or camera not in parametres.get("cameras", [camera]):
        return pixels
    return PERTURBATIONS[nom](pixels, graine=graine, **{c: v for c, v in parametres.items() if c != "cameras"})


def statistiques_image(pixels):
    """Luminosité (moyenne), contraste (écart type) et netteté (variance du laplacien) de l'image grise réduite."""
    gris = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY) if pixels.ndim == 3 else pixels
    petit = np.ascontiguousarray(gris[::PAS_STATISTIQUES, ::PAS_STATISTIQUES])
    return {"luminosite": round(float(petit.mean()), 2), "contraste": round(float(petit.std()), 2),
            "nettete": round(float(cv2.Laplacian(petit, cv2.CV_32F).var()), 2)}
