"""Recadrage carré autour de la pièce, et conversion des boîtes vers le format YOLO.

Le défaut occupe environ 0,35 % de la boîte de la pièce (documentation de ConveyorAD) : sur l'image complète
réduite, il ferait un ou deux pixels. On recadre donc un carré de 1,25 fois la boîte de la pièce, dans l'image
à pleine résolution, avant de chercher le défaut.
"""
import cv2


def boite_recadrage(objet, echelle, largeur, hauteur, cote_min=256):
    """Carré (x0, y0, côté) centré sur la boîte `objet` (xyxy), de côté echelle x son plus grand côté,
    décalé au besoin pour rester dans l'image."""
    cx, cy = (objet[0] + objet[2]) / 2, (objet[1] + objet[3]) / 2
    cote = max(objet[2] - objet[0], objet[3] - objet[1], cote_min / echelle) * echelle
    cote = min(cote, largeur, hauteur)
    x0 = min(max(cx - cote / 2, 0), largeur - cote)
    y0 = min(max(cy - cote / 2, 0), hauteur - cote)
    return int(round(x0)), int(round(y0)), int(round(cote))


def recadrer(image, objet, echelle, taille):
    """Renvoie (carré redimensionné à taille x taille, (x0, y0, côté) dans l'image d'origine)."""
    hauteur, largeur = image.shape[:2]
    x0, y0, cote = boite_recadrage(objet, echelle, largeur, hauteur)
    carre = cv2.resize(image[y0:y0 + cote, x0:x0 + cote], (taille, taille), interpolation=cv2.INTER_AREA)
    return carre, (x0, y0, cote)


def vers_image(boite, fenetre, taille):
    """Boîte xyxy dans le carré redimensionné -> boîte xyxy dans l'image d'origine."""
    x0, y0, cote = fenetre
    k = cote / taille
    return [x0 + boite[0] * k, y0 + boite[1] * k, x0 + boite[2] * k, y0 + boite[3] * k]


def ligne_yolo(classe, boite, ox, oy, largeur, hauteur, ex, ey):
    """Boîte xyxy (pixels sources) -> ligne YOLO dans un repère décalé de (ox, oy), de taille largeur x hauteur
    après mise à l'échelle (ex, ey). Renvoie None si la boîte tombe hors du repère."""
    x0, y0 = max(boite[0] - ox, 0), max(boite[1] - oy, 0)
    x1, y1 = min(boite[2] - ox, largeur / ex), min(boite[3] - oy, hauteur / ey)
    if x1 <= x0 or y1 <= y0:
        return None
    x0, x1, y0, y1 = x0 * ex, x1 * ex, y0 * ey, y1 * ey
    return (f"{classe} {(x0 + x1) / 2 / largeur:.6f} {(y0 + y1) / 2 / hauteur:.6f} "
            f"{(x1 - x0) / largeur:.6f} {(y1 - y0) / hauteur:.6f}")
