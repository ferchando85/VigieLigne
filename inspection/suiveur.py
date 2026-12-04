"""Suiveur IoU pour caméra fixe : le suivi par détection le plus simple, sans lire l'image.

Chaque détection est associée à la piste existante dont la dernière boîte la recouvre le plus (IoU >= seuil).
Avec une caméra fixe et un objet qui avance régulièrement, c'est simple, rapide et suffisant.

Option `compenser_mouvement` : avant l'appariement, la dernière boîte de la piste est déplacée de sa vitesse
observée (déplacement par image entre ses deux dernières boîtes). Ça garde la piste quand le convoyeur va
plus vite ou quand le détecteur saute une image. Un suiveur visuel (Median Flow d'OpenCV, par exemple) peut jouer
ce rôle; ici on reste sur une extrapolation à vitesse constante, sans lire l'image.
"""
from dataclasses import dataclass, field

import numpy as np


def matrice_iou(a, b):
    """IoU entre deux ensembles de boîtes xyxy : (N,4) x (M,4) -> (N,M)."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aire_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    aire_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aire_a[:, None] + aire_b[None, :] - inter + 1e-9)


@dataclass
class Piste:
    id_piste: int
    boites: list = field(default_factory=list)       # boîtes xyxy
    classes: list = field(default_factory=list)
    confiances: list = field(default_factory=list)
    images: list = field(default_factory=list)       # numéro de l'image de chaque boîte
    indices: list = field(default_factory=list)      # rang de la détection dans son image (pour retrouver ses données)
    manques: int = 0

    @property
    def derniere_boite(self):
        return self.boites[-1]

    def boite_predite(self, image):
        """Dernière boîte déplacée à vitesse constante jusqu'à `image` (la dernière boîte s'il n'y en a qu'une)."""
        if len(self.boites) < 2 or self.images[-1] == self.images[-2]:
            return self.boites[-1]
        derniere, avant = np.asarray(self.boites[-1]), np.asarray(self.boites[-2])
        vitesse = (derniere - avant) / (self.images[-1] - self.images[-2])
        return (derniere + vitesse * (image - self.images[-1])).tolist()

    def ajouter(self, image, boite, classe, confiance, indice=None):
        self.images.append(image)
        self.boites.append(list(map(float, boite)))
        self.classes.append(int(classe))
        self.confiances.append(float(confiance))
        self.indices.append(indice)
        self.manques = 0


class SuiveurIoU:
    def __init__(self, seuil_iou=0.3, max_manques=5, compenser_mouvement=False):
        self.seuil_iou = seuil_iou
        self.max_manques = max_manques
        self.compenser_mouvement = compenser_mouvement
        self.actives, self.terminees = [], []
        self._prochain_id = 1

    def mettre_a_jour(self, image, boites, classes, confiances):
        """Associe les détections d'une image; renvoie l'identifiant de piste de chaque détection.

        À appeler pour CHAQUE image, même sans détection : c'est ce qui compte les images manquées d'une piste."""
        boites = np.asarray(boites, float).reshape(-1, 4)
        ids = [None] * len(boites)
        if self.actives and len(boites):
            reference = [p.boite_predite(image) if self.compenser_mouvement else p.derniere_boite for p in self.actives]
            m = matrice_iou(reference, boites)
            # association gloutonne par IoU décroissante (une piste et une détection au plus une fois)
            for ip, idet in sorted(np.argwhere(m >= self.seuil_iou).tolist(), key=lambda c: -m[c[0], c[1]]):
                if ids[idet] is None and self.actives[ip].images[-1] != image:
                    self.actives[ip].ajouter(image, boites[idet], classes[idet], confiances[idet], idet)
                    ids[idet] = self.actives[ip].id_piste
        for idet, id_piste in enumerate(ids):
            if id_piste is None:
                p = Piste(self._prochain_id)
                self._prochain_id += 1
                p.ajouter(image, boites[idet], classes[idet], confiances[idet], idet)
                self.actives.append(p)
                ids[idet] = p.id_piste
        encore = []
        for p in self.actives:
            if p.images[-1] != image:
                p.manques += 1
            (self.terminees if p.manques > self.max_manques else encore).append(p)
        self.actives = encore
        return ids

    def toutes_les_pistes(self):
        return self.terminees + self.actives


def piste_principale(pistes):
    """La pièce inspectée = la piste la plus longue (à égalité, la plus confiante). Un reflet ou un objet de
    passage donne une piste courte et n'est pas retenu."""
    if not pistes:
        return None
    return max(pistes, key=lambda p: (len(p.images), sum(p.confiances)))
