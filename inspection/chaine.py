"""La chaîne d'inspection : d'une image aux détections, puis d'une vue (une caméra, un passage) à son score.

Deux temps, volontairement séparés :
  1. ChaineInspection.traiter(image) fait l'inférence (étape 1 : la pièce; recadrage; étape 2 : le défaut) et
     renvoie des détections brutes. scripts/inferer_passages.py les enregistre telles quelles pour chaque image.
  2. analyser_vue(...) relit ces détections brutes, suit la pièce et calcule le score de la vue. Aucun GPU :
     on peut donc comparer des suiveurs, des règles de vote ou des caméras sans refaire l'inférence.
"""
import time

import cv2
import numpy as np

from .metriques import centile_95, touche_le_bord
from .passage import score_vue
from .recadrage import recadrer, vers_image
from .suiveur import Piste, SuiveurIoU, piste_principale

CONF_SUIVI = 0.25          # confiance minimale d'une détection de pièce pour ouvrir ou prolonger une piste IoU
SUIVEURS = ("iou", "iou_mouvement", "bytetrack", "aucun")
# Les versions de la chaîne : ce que chacune ajoute aux réglages de analyser_vue. Les poids et les détections brutes
# sont les mêmes. La version 1 est celle de l'étape 0 : celle des commandes sans option et de toutes les mesures
# publiées hors de son dossier. La version 2 (étape 9 du journal, configs/chaine_v2.toml) ne compte un défaut que
# s'il est sur la pièce; son seuil est rechoisi sur la validation avec cette règle.
VERSIONS = {1: {}, 2: {"dans_la_piece": True}}
VERSION_DE_DEPART = 1


def reglages_de_la_version(numero=VERSION_DE_DEPART):
    """Les réglages de analyser_vue propres à une version de la chaîne ({} pour la version 1)."""
    if numero not in VERSIONS:
        raise ValueError(f"version {numero} de la chaîne inconnue : {', '.join(str(n) for n in sorted(VERSIONS))}")
    return dict(VERSIONS[numero])


def dossier_de_la_version(numero=VERSION_DE_DEPART):
    """Où vont les mesures d'une version, sous resultats/<découpage>/ : "" pour la version 1, dont les fichiers
    restent où ils ont été publiés; « chaine_v2 » pour la version 2."""
    reglages_de_la_version(numero)
    return "" if numero == VERSION_DE_DEPART else f"chaine_v{numero}"


class ChaineInspection:
    """Étape 1 -> recadrage -> étape 2 pour une image. Les modèles sont des YOLO d'Ultralytics (.pt ou .engine)."""

    def __init__(self, etape1, etape2, appareil, taille_etape1=640, taille_etape2=640, echelle=1.25,
                 conf_etape1=0.10, conf_etape2=0.01, max_pieces=3, max_defauts=20, lot_fixe=None):
        from ultralytics import YOLO
        self.etape1, self.etape2 = YOLO(str(etape1), task="detect"), YOLO(str(etape2), task="detect")
        self.appareil = appareil
        self.lot_fixe = lot_fixe      # la taille du lot pour laquelle les modèles sont exportés, si elle est fixe
        self.taille1, self.taille2, self.echelle = taille_etape1, taille_etape2, echelle
        self.conf1, self.conf2, self.max_pieces, self.max_defauts = conf_etape1, conf_etape2, max_pieces, max_defauts
        self.noms_defaut = [self.etape2.names[i] for i in sorted(self.etape2.names)]

    def _predire(self, modele, image, taille, conf):
        r = modele.predict(image, imgsz=taille, conf=conf, device=self.appareil, verbose=False)[0]
        # .cpu() attend la fin du calcul GPU : le temps mesuré autour de cet appel est donc le vrai temps
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)

    def _predire_lot(self, modele, images, taille, conf):
        """Un appel du modèle pour plusieurs images; rend un résultat par image. Un modèle exporté pour un lot de
        taille fixe (`lot_fixe`, étape 16 du journal) ne reçoit que des lots de cette taille : un lot incomplet est
        complété par des images noires, dont le résultat est jeté."""
        images = list(images)
        vides = [np.zeros_like(images[0])] * (-len(images) % self.lot_fixe) if self.lot_fixe else []
        return modele.predict(images + vides, imgsz=taille, conf=conf, device=self.appareil, verbose=False)[:len(images)]

    def traiter(self, image):
        """image BGR pleine résolution -> {"detections": [...], "ms": {...}}.

        Chaque détection de pièce (les `max_pieces` plus confiantes) porte ses défauts (les `max_defauts` plus
        confiants), en pixels de l'image d'origine, avec le rang de leur classe dans `noms_defaut`.
        Les temps couvrent l'inférence et le recadrage, pas la lecture du fichier."""
        t0 = time.perf_counter()
        boites, confiances, _ = self._predire(self.etape1, image, self.taille1, self.conf1)
        t1 = time.perf_counter()
        detections, ms_recadrage, ms_etape2 = [], 0.0, 0.0
        for i in np.argsort(-confiances)[:self.max_pieces]:
            ta = time.perf_counter()
            carre, fenetre = recadrer(image, boites[i], self.echelle, self.taille2)
            tb = time.perf_counter()
            boites2, confiances2, classes2 = self._predire(self.etape2, carre, self.taille2, self.conf2)
            tc = time.perf_counter()
            garder = np.argsort(-confiances2)[:self.max_defauts]      # les plus confiants d'abord
            boites2, confiances2, classes2 = boites2[garder], confiances2[garder], classes2[garder]
            ms_recadrage += (tb - ta) * 1000
            ms_etape2 += (tc - tb) * 1000
            detections.append({
                "boite": [round(float(v), 1) for v in boites[i]], "conf": round(float(confiances[i]), 4),
                "defauts": [{"boite": [round(float(v), 1) for v in vers_image(b, fenetre, self.taille2)],
                             "conf": round(float(c), 4), "classe": int(k)}
                            for b, c, k in zip(boites2, confiances2, classes2)]})
        return {"detections": detections,
                "ms": {"etape1": round((t1 - t0) * 1000, 2), "recadrage": round(ms_recadrage, 2),
                       "etape2": round(ms_etape2, 2)}}


    def echauffer(self, image, lot_max=3, tours=2):
        """Premiers appels, hors mesure : sur GPU, chaque taille de lot se prépare à son premier passage.
        Les deux étapes sont appelées pour chaque taille de lot, que l'image montre une pièce ou non (sinon l'étape 2
        ne serait pas prête, et les premières pièces du flux paieraient cette préparation)."""
        carre = cv2.resize(image, (self.taille2, self.taille2), interpolation=cv2.INTER_AREA)
        for _ in range(tours):
            for n in range(1, lot_max + 1):
                self._predire_lot(self.etape1, [image] * n, self.taille1, self.conf1)
                self._predire_lot(self.etape2, [carre] * n, self.taille2, self.conf2)

    def traiter_lot(self, images):
        """Plusieurs images à la fois (une par caméra, par exemple) : un seul appel du modèle par étape.

        Renvoie une liste de même forme que traiter(), une entrée par image. Les temps de chaque étape sont
        ceux du lot entier divisés par le nombre d'images : c'est le coût par image quand on traite en lot."""
        if not images:
            return []
        t0 = time.perf_counter()
        r1 = self._predire_lot(self.etape1, images, self.taille1, self.conf1)
        etape1 = [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in r1]
        t1 = time.perf_counter()
        carres, origines = [], []
        for i, (boites, confiances) in enumerate(etape1):
            for j in np.argsort(-confiances)[:self.max_pieces]:
                carre, fenetre = recadrer(images[i], boites[j], self.echelle, self.taille2)
                carres.append(carre)
                origines.append((i, j, fenetre))
        t2 = time.perf_counter()
        r2 = self._predire_lot(self.etape2, carres, self.taille2, self.conf2) if carres else []
        etape2 = [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
                  for r in r2]
        t3 = time.perf_counter()
        ms = {"etape1": round((t1 - t0) * 1000 / len(images), 2), "recadrage": round((t2 - t1) * 1000 / len(images), 2),
              "etape2": round((t3 - t2) * 1000 / len(images), 2)}
        sorties = [{"detections": [], "ms": dict(ms)} for _ in images]
        for (i, j, fenetre), (boites2, confiances2, classes2) in zip(origines, etape2):
            garder = np.argsort(-confiances2)[:self.max_defauts]
            boites, confiances = etape1[i]
            sorties[i]["detections"].append({
                "boite": [round(float(v), 1) for v in boites[j]], "conf": round(float(confiances[j]), 4),
                "defauts": [{"boite": [round(float(v), 1) for v in vers_image(b, fenetre, self.taille2)],
                             "conf": round(float(c), 4), "classe": int(k)}
                            for b, c, k in zip(boites2[garder], confiances2[garder], classes2[garder])]})
        return sorties


# ------------------------------------------------------------------ analyse hors ligne des détections brutes

def creer_suiveur(nom):
    """(suiveur, confiance minimale des détections qu'on lui donne)."""
    if nom == "iou":
        return SuiveurIoU(seuil_iou=0.3, max_manques=5), CONF_SUIVI
    if nom == "iou_mouvement":
        return SuiveurIoU(seuil_iou=0.3, max_manques=5, compenser_mouvement=True), CONF_SUIVI
    if nom == "bytetrack":
        from .suiveurs_externes import SuiveurByteTrack
        return SuiveurByteTrack(), 0.0        # ByteTrack trie lui-même les détections peu confiantes
    raise ValueError(f"suiveur inconnu : {nom} (choix : {', '.join(SUIVEURS)})")


def suivre(images, nom_suiveur="iou"):
    """images : enregistrements bruts d'une vue, triés par numéro. Renvoie les pistes; `indices` de chaque piste
    donne le rang de la détection dans `image["detections"]`."""
    if nom_suiveur == "aucun":
        # sans suivi : la détection la plus confiante de chaque image, mise bout à bout
        p = Piste(1)
        for img in images:
            bons = [(d["conf"], i) for i, d in enumerate(img["detections"]) if d["conf"] >= CONF_SUIVI]
            if bons:
                conf, i = max(bons)
                p.ajouter(img["n"], img["detections"][i]["boite"], 0, conf, i)
        return [p] if p.images else []
    suiveur, conf_min = creer_suiveur(nom_suiveur)
    rangs = {}
    for img in images:
        gardes = [i for i, d in enumerate(img["detections"]) if d["conf"] >= conf_min]
        rangs[img["n"]] = gardes
        suiveur.mettre_a_jour(img["n"], [img["detections"][i]["boite"] for i in gardes], [0] * len(gardes),
                              [img["detections"][i]["conf"] for i in gardes])
    pistes = suiveur.toutes_les_pistes()
    for p in pistes:
        p.indices = [rangs[n][i] for n, i in zip(p.images, p.indices)]
    return pistes


def _dans(boite, objet, tolerance=0.05):
    cx, cy = (boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2
    dx, dy = tolerance * (objet[2] - objet[0]), tolerance * (objet[3] - objet[1])
    return objet[0] - dx <= cx <= objet[2] + dx and objet[1] - dy <= cy <= objet[3] + dy


def analyser_vue(vue, suiveur="iou", k=3, min_images=5, ignorer_pieces_coupees=False, dans_la_piece=False,
                 largeur=2456, hauteur=1842):
    """Une vue brute -> pistes, piste principale, confiance de défaut par image suivie, score de la vue.

    ignorer_pieces_coupees : ne pas compter les images où la boîte de la pièce touche le bord de l'image (pièce
        qui entre ou qui sort) : une pièce coupée par le bord ne montre qu'une partie de sa surface.
    dans_la_piece : ne compter que les défauts dont le centre est dans la boîte de la pièce (à 5 % près).
    """
    return resumer_vue({img["n"]: img for img in vue["images"]}, suivre(vue["images"], suiveur), k, min_images,
                       ignorer_pieces_coupees, dans_la_piece, largeur, hauteur)


def resumer_vue(par_numero, pistes, k=3, min_images=5, ignorer_pieces_coupees=False, dans_la_piece=False,
                largeur=2456, hauteur=1842):
    """Pistes d'une vue -> piste principale, confiance de défaut par image suivie, score de la vue.

    par_numero : {numéro d'image: enregistrement brut}. Séparée de analyser_vue pour servir aussi au traitement
    en ligne, où les pistes sont tenues à jour image après image (inspection/en_ligne.py)."""
    principale = piste_principale(pistes)
    suivies, confiances, boites, classes, meilleurs = [], [], [], [], []
    if principale is not None:
        for n, boite, rang in zip(principale.images, principale.boites, principale.indices):
            if ignorer_pieces_coupees and touche_le_bord(boite, largeur, hauteur):
                continue
            defauts = par_numero[n]["detections"][rang].get("defauts", [])
            if dans_la_piece:
                defauts = [d for d in defauts if _dans(d["boite"], boite)]
            suivies.append(n)
            boites.append(boite)
            meilleur = max(defauts, key=lambda d: d["conf"], default=None)
            confiances.append(meilleur["conf"] if meilleur else 0.0)
            classes.append(meilleur.get("classe") if meilleur else None)
            meilleurs.append(meilleur)
    # type du défaut : vote pondéré par la confiance sur les k images les plus suspectes
    votes = {}
    for conf, classe in sorted(zip(confiances, classes), key=lambda cc: -cc[0])[:k]:
        if classe is not None:
            votes[classe] = votes.get(classe, 0.0) + conf
    return {
        "pistes": [{"id": p.id_piste, "images": p.images, "boites": p.boites, "indices": p.indices} for p in pistes],
        "id_principale": None if principale is None else principale.id_piste,
        "images_suivies": suivies, "boites_suivies": boites, "confiances": confiances, "classes": classes,
        "defauts_suivis": meilleurs,          # le défaut le plus confiant de chaque image suivie (ou None)
        "classe_votee": max(votes, key=votes.get) if votes else None,
        "score": score_vue(confiances, k=k, min_images=min_images),
    }


def scores_par_passage(vues, **options):
    """Liste de vues brutes -> {clé de passage: {caméra: score ou None}} et le détail de chaque vue."""
    scores, details = {}, {}
    for vue in vues:
        analyse = analyser_vue(vue, **options)
        scores.setdefault(vue["cle"], {})[vue["camera"]] = analyse["score"]
        details[(vue["cle"], vue["camera"])] = analyse
    return scores, details


def resumer_latences(vues, echauffement=5):
    """Latence par image de chaque étape (ms), premières images exclues (initialisation du GPU ou du moteur)."""
    ms = [img["ms"] for vue in vues for img in vue["images"] if "ms" in img][echauffement:]
    if not ms:
        return None
    resume = {"images": len(ms)}
    for cle in ("lecture", "etape1", "recadrage", "etape2"):
        valeurs = sorted(m.get(cle, 0.0) for m in ms)
        resume[cle] = {"moyenne": round(float(np.mean(valeurs)), 2), "mediane": round(float(np.median(valeurs)), 2),
                       "p95": round(centile_95(valeurs), 2)}
    totaux = sorted(m.get("etape1", 0) + m.get("recadrage", 0) + m.get("etape2", 0) for m in ms)
    resume["chaine_sans_lecture"] = {"moyenne": round(float(np.mean(totaux)), 2),
                                     "mediane": round(float(np.median(totaux)), 2),
                                     "p95": round(centile_95(totaux), 2)}
    return resume
