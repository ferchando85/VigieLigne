"""Inspection en ligne : la même chaîne, branchée sur un flux d'images comme sur une ligne de production.

  caméras (un fil chacune) -> tampon borné -> fil d'inférence -> suivi par caméra -> verdict à la sortie de la pièce

Ce module ne contient que la logique, sans modèle : InspectionEnLigne reçoit des images horodatées et une fonction
`inferer` qui traite un lot d'images. Les tests lui donnent une fonction qui rejoue des détections enregistrées;
scripts/inspecter_en_direct.py lui donne les vrais modèles, de vrais fils d'exécution et la cadence des caméras.

Ce que la chaîne en ligne ne reçoit jamais : la clé du passage, la vérité terrain, la fin du passage. Elle décide
seule qu'une pièce est sortie quand plus aucune caméra ne la voit depuis `fin_piece_s` secondes. Elle suppose
une seule pièce à la fois dans le champ, comme dans ConveyorAD.
"""
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .chaine import CONF_SUIVI, resumer_vue
from .metriques import centile_95
from .passage import NOK, verdict_piece
from .suiveur import SuiveurIoU

CAMERAS = ("camera_0", "camera_1", "camera_2")


@dataclass
class ImageCamera:
    camera: str
    numero: int               # compteur d'images de la caméra : il augmente toujours, même quand la ligne s'arrête
    instant: float            # moment où la caméra a livré l'image (secondes, horloge monotone)
    pixels: object = None     # image BGR
    source: object = None     # repère de l'image rejouée : sert à comparer après coup, jamais à décider


class TamponBorne:
    """File d'attente entre les caméras et l'inférence, partagée entre les fils.

    Pleine, elle écarte l'image la plus VIEILLE : sur une ligne qui avance, une image en retard ne vaut plus
    rien, et il vaut mieux sauter une image que prendre du retard sur toutes les suivantes."""

    def __init__(self, capacite=6):
        self._file, self._etat = deque(), threading.Condition()
        self.capacite, self.ecartees, self.deposees, self.fermee = capacite, 0, 0, False

    def deposer(self, image):
        with self._etat:
            if len(self._file) >= self.capacite:
                self._file.popleft()
                self.ecartees += 1
            self._file.append(image)
            self.deposees += 1
            self._etat.notify()

    def retirer(self, maximum=3, attente=0.05, regroupement=0.0):
        """Jusqu'à `maximum` images, les plus anciennes d'abord; liste vide si rien n'arrive pendant `attente`.

        regroupement : une fois la première image là, attendre au plus ce délai (secondes) que le lot se complète.
        Les caméras d'un même instant livrent à quelques millisecondes d'écart : sans cette attente, la boucle
        part avec une seule image, et les deux autres paient un second appel des modèles."""
        with self._etat:
            if not self._file and not self.fermee:
                self._etat.wait(attente)
            if self._file and regroupement:
                limite = time.perf_counter() + regroupement
                while len(self._file) < maximum and not self.fermee:
                    reste = limite - time.perf_counter()
                    if reste <= 0:
                        break
                    self._etat.wait(reste)
            return [self._file.popleft() for _ in range(min(maximum, len(self._file)))]

    def fermer(self):
        with self._etat:
            self.fermee = True
            self._etat.notify_all()

    def __len__(self):
        with self._etat:
            return len(self._file)


class DetecteurArret:
    """Ligne arrêtée : une image presque identique à la précédente de la même caméra n'apprend rien; elle est
    écartée avant l'inférence.

    Chaque image est réduite à une vignette grise de 96 x 72, découpée en blocs de 12 x 12. Elle est « immobile »
    si aucun bloc n'a changé, en moyenne, de plus de `seuil_bloc` niveaux de gris depuis la dernière image GARDÉE
    (une dérive lente finit donc par être vue). On regarde le bloc le plus changé, pas la moyenne de l'image :
    le tapis du convoyeur est périodique, et deux images prises à un pas de tapis d'écart se ressemblent partout
    sauf là où se trouve la pièce.
    Réglage : scripts/mesurer_mouvement.py mesure ce « bloc le plus changé » sur les passages d'entraînement et
    de validation, convoyeur en marche, entre images consécutives et entre images séparées de 2 à 6 (tampon
    plein). Le seuil reste plusieurs fois sous le plus petit changement observé : la marge est écrite dans
    resultats/<découpage>/mouvement.json."""

    def __init__(self, seuil_bloc=3.0, bloc=12, taille=(96, 72)):
        self.seuil_bloc, self.bloc, self.taille, self._reference = seuil_bloc, bloc, taille, {}

    def vignette(self, pixels):
        """Vignette grise. L'image native est d'abord prise un pixel sur N, puis moyennée par zones : moyenner
        directement 4,5 mégapixels coûtait plus cher que l'étape 1 du modèle, pour une vignette équivalente."""
        gris = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY) if pixels.ndim == 3 else pixels
        pas = max(1, min(gris.shape[0] // (3 * self.taille[1]), gris.shape[1] // (3 * self.taille[0])))
        return cv2.resize(np.ascontiguousarray(gris[::pas, ::pas]), self.taille,
                          interpolation=cv2.INTER_AREA).astype(np.float32)

    def changement(self, avant, apres):
        """Changement moyen (niveaux de gris) du bloc le plus changé entre deux vignettes."""
        ecart = np.abs(apres - avant)
        hauteur, largeur = ecart.shape
        return float(ecart.reshape(hauteur // self.bloc, self.bloc, largeur // self.bloc, self.bloc).mean(axis=(1, 3)).max())

    def immobile(self, camera, pixels):
        vignette = self.vignette(pixels)
        reference = self._reference.get(camera)
        if reference is not None and self.changement(reference, vignette) < self.seuil_bloc:
            return True
        self._reference[camera] = vignette
        return False


class VueEnDirect:
    """Une caméra pendant le passage d'une pièce : détections brutes reçues, pistes tenues à jour image après
    image, et les quelques images les plus suspectes gardées en mémoire (pour l'affichage et la révision)."""

    def __init__(self, camera, k=3, min_images=5, images_gardees=3, dans_la_piece=False):
        self.camera, self.k, self.min_images, self.images_gardees = camera, k, min_images, images_gardees
        self.dans_la_piece = dans_la_piece      # version 2 de la chaîne : voir chaine.analyser_vue
        self.images, self.par_numero = [], {}
        self.suiveur = SuiveurIoU(seuil_iou=0.3, max_manques=5)      # mêmes réglages que l'analyse hors ligne
        self.retenues = []                      # [(confiance du défaut, numéro, pixels, identifiant de piste)]

    def ajouter(self, image, detections):
        """Intègre une image; renvoie l'analyse de la vue à jour (voir chaine.resumer_vue)."""
        enregistrement = {"n": image.numero, "detections": detections, "source": image.source}
        self.images.append(enregistrement)
        self.par_numero[image.numero] = enregistrement
        gardees = [i for i, d in enumerate(detections) if d["conf"] >= CONF_SUIVI]
        self.suiveur.mettre_a_jour(image.numero, [detections[i]["boite"] for i in gardees], [0] * len(gardees),
                                   [detections[i]["conf"] for i in gardees])
        for piste in self.suiveur.actives:           # rang dans la liste filtrée -> rang dans l'image
            if piste.images[-1] == image.numero:
                piste.indices[-1] = gardees[piste.indices[-1]]
        analyse = self.analyse()
        if image.pixels is not None and analyse["images_suivies"] and analyse["images_suivies"][-1] == image.numero:
            self.retenues.append((analyse["confiances"][-1], image.numero, image.pixels, analyse["id_principale"]))
            # les plus suspectes de CHAQUE piste : la piste principale peut encore changer avant la fin du passage
            par_piste = {}
            for retenue in sorted(self.retenues, key=lambda r: (-r[0], r[1])):
                par_piste.setdefault(retenue[3], []).append(retenue)
            self.retenues = [r for groupe in par_piste.values() for r in groupe[:self.images_gardees]]
        return analyse

    def images_retenues(self, analyse=None):
        """Images gardées de la piste principale, la plus suspecte d'abord : [(confiance, numéro, pixels)]."""
        principale = (analyse or self.analyse())["id_principale"]
        return sorted(((c, n, p) for c, n, p, i in self.retenues if i == principale), key=lambda r: (-r[0], r[1]))

    def analyse(self):
        return resumer_vue(self.par_numero, self.suiveur.toutes_les_pistes(), self.k, self.min_images,
                           dans_la_piece=self.dans_la_piece)

    def copie(self):
        """(vue brute, analyse) copiées : l'affichage peut les lire pendant que l'inférence continue."""
        analyse = self.analyse()
        analyse["pistes"] = [{cle: (list(valeur) if isinstance(valeur, list) else valeur) for cle, valeur in p.items()}
                             for p in analyse["pistes"]]
        return {"camera": self.camera, "images": list(self.images)}, analyse


class InspectionEnLigne:
    """Reçoit des lots d'images horodatées, tient l'état de la pièce en cours et rend un verdict par pièce.

    inferer : fonction (liste d'ImageCamera) -> liste de {"detections": [...]} dans le même ordre.
    a_la_cloture : fonction appelée à chaque verdict avec (pièce, {caméra: VueEnDirect}, {caméra: analyse}).
    dans_la_piece : la règle de la version 2 de la chaîne (un défaut ne compte que s'il est sur la pièce); le
        seuil reçu doit alors être celui de la version 2.
    """

    def __init__(self, inferer, seuil, cameras=CAMERAS, k=3, min_images=5, fin_piece_s=0.5, detecteur_arret=None,
                 noms_defaut=None, horloge=time.perf_counter, a_la_cloture=None, dans_la_piece=False):
        self.inferer, self.seuil, self.cameras = inferer, seuil, tuple(cameras)
        self.k, self.min_images, self.fin_piece_s, self.dans_la_piece = k, min_images, fin_piece_s, dans_la_piece
        self.detecteur_arret, self.noms_defaut = detecteur_arret, noms_defaut or []
        self.horloge, self.a_la_cloture = horloge, a_la_cloture
        self.compteurs = {"recues": 0, "traitees": 0, "immobiles": 0, "hors_ordre": 0, "convoyeur_vide": 0}
        self.latences_ms, self.pieces = [], []
        self.verrou = threading.Lock()      # l'affichage lit l'état pendant que l'inférence l'écrit
        self.dernieres = {}                 # {caméra: dernière ImageCamera traitée} (pour l'affichage)
        self._dernier_numero, self._piece_visible = {}, {}
        self._vues = None                   # pièce en cours : {caméra: VueEnDirect}, ou None (convoyeur vide)

    # ---------------------------------------------------------------- réception des images

    def traiter(self, images):
        """Un lot d'images, dans l'ordre d'arrivée. Renvoie le nombre d'images passées dans les modèles."""
        a_inferer = self.admettre(images)
        if a_inferer:
            self.rendre(a_inferer, self.inferer(a_inferer))
        return len(a_inferer)

    def admettre(self, images):
        """Les images du lot à passer dans les modèles, dans l'ordre d'arrivée : sans celles qui arrivent hors d'ordre
        ni celles que le détecteur d'arrêt écarte. Avec `rendre`, les deux moitiés de `traiter`, pour qui fait
        l'inférence ailleurs : une copie du moteur par caméra (étape 17 du journal), où chaque caméra a son fil.
        Ce qui est propre à une caméra se fait sans verrou; l'état commun se met à jour sous le verrou."""
        a_inferer, hors_ordre, immobiles = [], 0, []
        for image in images:
            if image.numero <= self._dernier_numero.get(image.camera, -1):
                hors_ordre += 1
                continue
            self._dernier_numero[image.camera] = image.numero
            if self.detecteur_arret is not None and image.pixels is not None \
                    and self.detecteur_arret.immobile(image.camera, image.pixels):
                immobiles.append(image)
                continue
            a_inferer.append(image)
        with self.verrou:
            self.compteurs["recues"] += len(images)
            self.compteurs["hors_ordre"] += hors_ordre
            self.compteurs["immobiles"] += len(immobiles)
            for image in immobiles:
                # rien n'a bougé : si cette caméra voyait la pièce, elle la voit encore (la ligne est arrêtée,
                # la pièce n'est pas sortie)
                if self._vues is not None and self._piece_visible.get(image.camera):
                    self._derniere_vue = image.instant
        return a_inferer

    def rendre(self, images, resultats):
        """Les résultats des modèles pour des images admises, dans le même ordre : l'instant du résultat est celui de
        cet appel."""
        fin = self.horloge()
        with self.verrou:
            for image, resultat in zip(images, resultats):
                self._integrer(image, resultat["detections"], fin)
            self.compteurs["traitees"] += len(images)

    def _integrer(self, image, detections, fin):
        self.latences_ms.append((fin - image.instant) * 1000)
        self.dernieres[image.camera] = image
        piece_vue = any(d["conf"] >= CONF_SUIVI for d in detections)
        self._piece_visible[image.camera] = piece_vue
        if self._vues is None:
            if not piece_vue:
                self.compteurs["convoyeur_vide"] += 1
                return
            self._vues, self._debut, self._alerte, self._scores = {}, image.instant, None, {}
        if image.camera not in self._vues:
            self._vues[image.camera] = VueEnDirect(image.camera, self.k, self.min_images,
                                                   dans_la_piece=self.dans_la_piece)
        analyse = self._vues[image.camera].ajouter(image, detections)
        self._scores[image.camera] = analyse["score"]
        if piece_vue:
            self._derniere_vue = image.instant
        if self._alerte is None and analyse["score"] is not None and analyse["score"] >= self.seuil:
            self._alerte = fin              # un défaut dépasse le seuil : signalé sans attendre la sortie de la pièce

    # ---------------------------------------------------------------- fin de la pièce et verdict

    def verifier_fin(self, maintenant=None, forcer=False):
        """À appeler quand le tampon est vide : rend le verdict si la pièce n'est plus vue depuis `fin_piece_s`.
        forcer=True clôt la pièce en cours tout de suite (fin du flux)."""
        if self._vues is None:
            return None
        maintenant = self.horloge() if maintenant is None else maintenant
        if not forcer and maintenant - self._derniere_vue < self.fin_piece_s:
            return None
        with self.verrou:
            return self._cloturer(maintenant)

    def _cloturer(self, maintenant):
        vues, self._vues = self._vues, None
        analyses = {c: vues[c].analyse() for c in vues}
        scores = {c: (analyses[c]["score"] if c in analyses else None) for c in self.cameras}
        v = verdict_piece(scores, self.seuil, len(self.cameras))
        decisive = v["camera_decisive"]
        classe = analyses[decisive]["classe_votee"] if decisive and v["verdict"] == NOK else None
        piece = {
            "numero": len(self.pieces) + 1, "verdict": v["verdict"],
            "score": None if v["score"] is None else round(v["score"], 4),
            "scores": {c: (None if s is None else round(s, 4)) for c, s in scores.items()},
            "camera_decisive": decisive, "classe": classe,
            "type_defaut": self.noms_defaut[classe] if classe is not None and classe < len(self.noms_defaut) else None,
            "images_recues": {c: len(vues[c].images) if c in vues else 0 for c in self.cameras},
            "images_suivies": {c: len(analyses[c]["images_suivies"]) if c in analyses else 0 for c in self.cameras},
            "duree_ms": round((self._derniere_vue - self._debut) * 1000, 1),
            "alerte_apres_ms": None if self._alerte is None else round((self._alerte - self._debut) * 1000, 1),
            "delai_verdict_ms": round((maintenant - self._derniere_vue) * 1000, 1),
            "sources": sorted({str(img["source"][0]) for vue in vues.values() for img in vue.images
                               if isinstance(img["source"], (tuple, list)) and img["source"]}),
        }
        self.pieces.append(piece)
        self.derniere_piece = (piece, vues, analyses)        # gardée pour l'affichage jusqu'à la pièce suivante
        if self.a_la_cloture is not None:
            self.a_la_cloture(piece, vues, analyses)
        return piece

    # ---------------------------------------------------------------- lecture de l'état (affichage)

    def instantane(self):
        """État courant, copié sous verrou : ce qu'il faut pour dessiner l'écran du poste d'inspection."""
        with self.verrou:
            en_cours = None
            if self._vues is not None:
                en_cours = {c: vue.copie() for c, vue in self._vues.items()}
            return {"en_cours": en_cours, "dernieres": dict(self.dernieres),
                    "derniere_piece": getattr(self, "derniere_piece", None), "pieces": len(self.pieces),
                    "compteurs": dict(self.compteurs)}


def resumer_latences_ms(valeurs):
    """Médiane, 95e centile et maximum d'une liste de durées (ms); None si la liste est vide."""
    if not valeurs:
        return None
    triees = sorted(valeurs)
    return {"mediane": round(float(np.median(triees)), 1), "p95": round(centile_95(triees), 1),
            "max": round(triees[-1], 1), "mesures": len(triees)}
