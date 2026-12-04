"""ByteTrack (implémentation d'Ultralytics) derrière la même interface que SuiveurIoU, pour comparer les deux
sur exactement les mêmes détections.

ByteTrack associe aussi les détections peu confiantes (deuxième passe) et prédit le mouvement avec un filtre de
Kalman. On garde ses réglages par défaut (bytetrack.yaml d'Ultralytics). L'importation d'Ultralytics est faite
à la construction seulement : le reste du projet se teste sans.
"""
import numpy as np

from .suiveur import Piste


class _Detections:
    """Le minimum que BYTETracker attend : conf, cls, xywh, xyxy, longueur et indexation booléenne."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, float).reshape(-1, 4)
        self.conf = np.asarray(conf, float).reshape(-1)
        self.cls = np.asarray(cls, float).reshape(-1)

    @property
    def xywh(self):
        b = self.xyxy
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, masque):
        return _Detections(self.xyxy[masque], self.conf[masque], self.cls[masque])


class SuiveurByteTrack:
    def __init__(self, **reglages):
        from ultralytics.cfg import get_cfg  # noqa: F401  (vérifie tôt qu'Ultralytics est installé)
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace
        cfg = YAML.load(ROOT / "cfg/trackers/bytetrack.yaml")
        cfg.update(reglages)
        self.reglages = {k: cfg[k] for k in ("track_high_thresh", "track_low_thresh", "new_track_thresh",
                                             "track_buffer", "match_thresh", "fuse_score") if k in cfg}
        self._suiveur = BYTETracker(IterableSimpleNamespace(**cfg))
        self._pistes = {}

    def mettre_a_jour(self, image, boites, classes, confiances):
        """Même contrat que SuiveurIoU.mettre_a_jour : identifiant de piste de chaque détection (None si écartée)."""
        dets = _Detections(boites, confiances, classes)
        ids = [None] * len(dets)
        lignes = self._suiveur.update(dets)
        for ligne in np.asarray(lignes).reshape(-1, 8) if len(lignes) else []:
            id_piste, rang = int(ligne[4]), int(ligne[7])
            ids[rang] = id_piste
            self._pistes.setdefault(id_piste, Piste(id_piste)).ajouter(image, dets.xyxy[rang], dets.cls[rang],
                                                                       dets.conf[rang], rang)
        return ids

    def toutes_les_pistes(self):
        return list(self._pistes.values())
