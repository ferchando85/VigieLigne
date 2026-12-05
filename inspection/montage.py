"""Montage des séquences : un passage rendu image par image, en gros plan (une caméra) ou en mosaïque (les trois
caméras synchronisées, leurs recadrages, le score de chaque caméra et le verdict de la pièce).

Les trois caméras de ConveyorAD partagent le même compteur d'images : le même numéro = le même instant. La
mosaïque suit donc la réunion des numéros d'image des trois vues; une caméra qui ne voit pas encore (ou plus) la
pièce affiche « pièce hors du champ ».
"""
import cv2
from PIL import ImageDraw

from .conveyorad import LIBELLES_CONDITION, LIBELLES_DEFAUT, dossier_passage
from .dessin import (AMBRE, BLANC, COULEUR_VERDICT, FOND, GRIS, GRIS_FONCE, H_TITRE, LIBELLE_VERDICT,
                     LIBELLES_CLASSE, ROUGE, VERT, EtatVue, barre_score, cellule_camera, cellule_zoom, nombre, police,
                     texte, toile)
from .passage import NOK, NON_CONCLUANT, OK, verdict_piece


class PassageRendu:
    """Tout ce qu'il faut pour dessiner un passage : vues brutes, analyses, verdict final, images d'origine."""

    def __init__(self, cle, vues, analyses, ligne, seuil, racine, noms_defaut, k=3, min_images=5):
        self.cle, self.ligne, self.seuil, self.noms_defaut = cle, ligne, seuil, noms_defaut
        self.cameras = sorted(v["camera"] for v in vues)
        self.etats = {v["camera"]: EtatVue(v, analyses[(cle, v["camera"])], k, min_images) for v in vues}
        dossier = dossier_passage(racine, cle)
        self.fichiers = {c: {int(p.stem): p for p in (dossier / c).glob("*.jpg") if p.stem.isdigit()}
                         for c in self.cameras}

    def instants(self, camera=None):
        if camera:
            return self.etats[camera].numeros()
        return sorted({n for e in self.etats.values() for n in e.numeros()})

    def image(self, camera, n):
        fichier = self.fichiers[camera].get(n)
        return cv2.imread(str(fichier)) if fichier and n in self.etats[camera].par_numero else None

    def scores(self, n):
        return {c: self.etats[c].score(n) for c in self.cameras}

    def titre_verite(self):
        if self.ligne["verite"] == OK:
            return "vérité : pièce conforme"
        types = ", ".join(LIBELLES_DEFAUT.get(t, t) for t in self.ligne["types_defaut"]) or "défaut non annoté"
        return f"vérité : pièce défectueuse ({types})"

    def titre_condition(self):
        return LIBELLES_CONDITION.get(self.ligne["condition"], self.ligne["condition"])


def _bandeau_verdict(dessin, x, y, largeur, hauteur, passage, n, final):
    """Bande du verdict : « en cours » pendant le passage, puis le verdict final et sa comparaison à la vérité."""
    if not final:
        provisoire = verdict_piece(passage.scores(n), passage.seuil, len(passage.cameras))
        alerte = provisoire["verdict"] == NOK
        dessin.rectangle([x, y, x + largeur, y + hauteur], fill=(70, 22, 22) if alerte else GRIS_FONCE)
        message = "Inspection en cours : un défaut dépasse déjà le seuil" if alerte else "Inspection en cours…"
        texte(dessin, x + 16, y + hauteur // 2, message, 21, BLANC, ancre="lm")
        texte(dessin, x + largeur - 16, y + hauteur // 2, f"condition : {passage.titre_condition()}", 15, GRIS,
              gras=False, ancre="rm")
        return
    ligne = passage.ligne
    dessin.rectangle([x, y, x + largeur, y + hauteur], fill=COULEUR_VERDICT[ligne["verdict"]])
    sombre = (0, 0, 0)
    message = f"VERDICT : {LIBELLE_VERDICT[ligne['verdict']]}"
    if ligne["verdict"] == NOK:
        camera = (ligne["camera_decisive"] or "").replace("camera_", "caméra ")
        precision = LIBELLES_CLASSE.get(ligne["type_predit"], "défaut") if ligne["type_predit"] else "défaut"
        message += f" · {precision}, score {nombre(ligne['score'])} ({camera})"
    elif ligne["verdict"] == NON_CONCLUANT:
        message += " · pièce pas assez vue : contrôle manuel"
    else:
        message += " · aucune caméra ne signale de défaut"
    texte(dessin, x + 16, y + hauteur * 0.32, message, 23, sombre, ancre="lm")
    attendu = NOK if ligne["verite"] == NOK else OK
    suite = passage.titre_verite()
    if ligne["verdict"] != NON_CONCLUANT:
        suite += " · verdict correct" if ligne["verdict"] == attendu else " · ERREUR"
    texte(dessin, x + 16, y + hauteur * 0.74, suite, 16, sombre, ancre="lm")
    texte(dessin, x + largeur - 16, y + hauteur * 0.74, "image la plus parlante de chaque caméra", 13, sombre,
          gras=False, ancre="rm")


def image_mosaique(passage, n, cellule=360, verite=False, final=False, entete=None, bilan=None):
    """Les trois caméras au même instant : image complète, recadrage agrandi, score de chaque caméra, verdict.

    final=True : le verdict de la pièce, avec pour chaque caméra son image la plus parlante et son score final."""
    nb = len(passage.cameras)
    largeur, h_cam = cellule * nb, cellule * 3 // 4 + H_TITRE
    h_entete, h_scores, h_verdict = 40, 54, 70
    h_bilan = 34 if bilan else 0
    hauteur = h_entete + h_cam + cellule + h_scores + h_verdict + h_bilan
    hauteur += hauteur % 2
    img = toile(largeur, hauteur)
    d = ImageDraw.Draw(img)
    texte(d, 12, h_entete // 2, entete or "VigieLigne · inspection multi-caméra", 18, BLANC, ancre="lm")
    texte(d, largeur - 12, h_entete // 2, "données : ConveyorAD (CC BY 4.0)", 13, GRIS, gras=False, ancre="rm")
    if final:
        n = max(passage.instants())
    scores = passage.scores(n)
    for i, camera in enumerate(passage.cameras):
        etat, x = passage.etats[camera], i * cellule
        m = etat.meilleure_image() if final else n
        pixels = passage.image(camera, m)
        img.paste(cellule_camera(pixels, etat, m, cellule, passage.noms_defaut, verite), (x, h_entete))
        img.paste(cellule_zoom(pixels, etat, m, cellule, passage.noms_defaut, verite), (x, h_entete + h_cam))
        y = h_entete + h_cam + cellule
        s = scores[camera]
        libelle = f"score {camera.replace('camera_', 'caméra ')} : " + ("pas encore" if s is None else nombre(s))
        texte(d, x + 12, y + 8, libelle, 16, BLANC if s is None or s < passage.seuil else ROUGE)
        texte(d, x + cellule - 12, y + 11, f"seuil {nombre(passage.seuil)}", 12, GRIS, gras=False, ancre="ra")
        barre_score(d, x + 12, y + 32, cellule - 24, s, passage.seuil, 12)
    for i in range(1, nb):
        d.line([(i * cellule, h_entete), (i * cellule, h_entete + h_cam + cellule + h_scores)], fill=FOND, width=3)
    y = h_entete + h_cam + cellule + h_scores
    _bandeau_verdict(d, 0, y, largeur, h_verdict, passage, n, final)
    if bilan:
        taille = 15
        while taille > 10 and d.textlength(bilan, font=police(taille, gras=False)) > largeur - 24:
            taille -= 1
        texte(d, 12, y + h_verdict + h_bilan // 2, bilan, taille, GRIS, gras=False, ancre="lm")
    return img


def image_gros_plan(passage, camera, n, largeur_camera=640, verite=False, final=False, entete=None):
    """Une seule caméra : image complète à gauche, recadrage agrandi à droite, score et verdict de la VUE."""
    h_cam = largeur_camera * 3 // 4 + H_TITRE
    largeur, h_entete, h_bas = largeur_camera + h_cam, 40, 56
    largeur += largeur % 2
    hauteur = h_entete + h_cam + h_bas
    hauteur += hauteur % 2
    img = toile(largeur, hauteur)
    d = ImageDraw.Draw(img)
    texte(d, 12, h_entete // 2, entete or "VigieLigne · détection et suivi", 18, BLANC, ancre="lm")
    texte(d, largeur - 12, h_entete // 2, f"condition : {passage.titre_condition()}", 15, GRIS, gras=False, ancre="rm")
    etat = passage.etats[camera]
    s = etat.score(max(etat.numeros()) if final else n)
    if final:
        n = etat.meilleure_image()
    pixels = passage.image(camera, n)
    img.paste(cellule_camera(pixels, etat, n, largeur_camera, passage.noms_defaut, verite), (0, h_entete))
    img.paste(cellule_zoom(pixels, etat, n, h_cam, passage.noms_defaut, verite), (largeur_camera, h_entete))
    d = ImageDraw.Draw(img)
    y = h_entete + h_cam
    signale = s is not None and s >= passage.seuil
    if final:
        couleur = ROUGE if signale else (AMBRE if s is None else VERT)
        d.rectangle([0, y, largeur, y + h_bas], fill=couleur)
        message = ("cette caméra signale un défaut" if signale else
                   "vue non concluante : pièce pas assez suivie" if s is None else "cette caméra ne signale rien")
        texte(d, 16, y + h_bas // 2, f"Score de la vue : {'—' if s is None else nombre(s)} · {message}", 20, (0, 0, 0),
              ancre="lm")
        texte(d, largeur - 16, y + h_bas // 2, passage.titre_verite(), 15, (0, 0, 0), ancre="rm")
    else:
        libelle = "score de la vue : " + ("pas encore (pièce suivie depuis trop peu d'images)" if s is None else nombre(s))
        texte(d, 16, y + 8, libelle, 17, ROUGE if signale else BLANC)
        barre_score(d, 16, y + 34, largeur - 140, s, passage.seuil, 12)
        texte(d, largeur - 16, y + 30, f"seuil {nombre(passage.seuil)}", 14, GRIS, gras=False, ancre="ra")
    return img


def _deroule(passage, camera, pas, options):
    """(image, nature) pour chaque image montrée d'un passage : « image », « alerte » pour la première où un score
    atteint le seuil, puis « verdict » pour l'image finale, dessinée au dernier instant du passage."""
    instants = passage.instants(camera)
    alerte = False
    for n in instants[::pas]:
        image = image_gros_plan(passage, camera, n, **options) if camera else image_mosaique(passage, n, **options)
        nature = "image"
        if not alerte:
            scores = [passage.etats[camera].score(n)] if camera else passage.scores(n).values()
            if any(s is not None and s >= passage.seuil for s in scores):
                alerte, nature = True, "alerte"
        yield image, nature
    dernier = instants[-1]
    yield (image_gros_plan(passage, camera, dernier, final=True, **options) if camera
           else image_mosaique(passage, dernier, final=True, **options)), "verdict"


def sequence(passage, camera=None, pas=1, tenue=12, arret=0, **options):
    """Images d'un passage : mosaïque (camera=None) ou gros plan. `tenue` : répétitions de l'image du verdict.
    `arret` : répétitions de la première image où un score atteint le seuil, pour laisser le temps de la lire."""
    for image, nature in _deroule(passage, camera, pas, options):
        for _ in range(tenue if nature == "verdict" else 1 + arret if nature == "alerte" else 1):
            yield image


def sequence_minutee(passage, camera=None, pas=1, image_ms=200, alerte_ms=2000, verdict_ms=4000, **options):
    """Les mêmes images que sequence(), chacune avec sa durée d'affichage en millisecondes, pour une animation :
    un arrêt sur image y est une seule image qui dure, pas une image répétée."""
    durees = {"image": image_ms, "alerte": max(alerte_ms, image_ms), "verdict": verdict_ms}
    for image, nature in _deroule(passage, camera, pas, options):
        yield image, durees[nature]


def image_direct(instantane, seuil, noms_defaut, cameras, cellule=360, pied=None, fraicheur_s=0.4, maintenant=None):
    """L'écran du poste d'inspection, dessiné à partir de l'état de la chaîne en ligne (InspectionEnLigne.instantane).

    Pendant le passage : la dernière image de chaque caméra, la pièce suivie, le gros plan et le score provisoire.
    Entre deux pièces : le verdict de la dernière pièce, avec l'image la plus suspecte de chaque caméra."""
    nb = len(cameras)
    largeur, h_cam = cellule * nb, cellule * 3 // 4 + H_TITRE
    h_entete, h_scores, h_verdict, h_pied = 40, 54, 70, 34
    hauteur = h_entete + h_cam + cellule + h_scores + h_verdict + h_pied
    hauteur += hauteur % 2
    img = toile(largeur, hauteur)
    d = ImageDraw.Draw(img)
    texte(d, 12, h_entete // 2, "VigieLigne · poste d'inspection en direct", 18, BLANC, ancre="lm")
    texte(d, largeur - 12, h_entete // 2, "données : ConveyorAD (CC BY 4.0)", 13, GRIS, gras=False, ancre="rm")
    en_cours, finie = instantane["en_cours"], instantane["derniere_piece"]
    scores, y_scores = {}, h_entete + h_cam + cellule
    for i, camera in enumerate(cameras):
        x, etat, pixels, n = i * cellule, None, None, None
        if en_cours is not None:
            if camera in en_cours:
                vue, analyse = en_cours[camera]
                etat, scores[camera] = EtatVue(vue, analyse), analyse["score"]
                derniere = instantane["dernieres"].get(camera)
                if derniere is not None and derniere.numero == vue["images"][-1]["n"] and (
                        maintenant is None or maintenant - derniere.instant <= fraicheur_s):
                    pixels, n = derniere.pixels, derniere.numero
        elif finie is not None and camera in finie[1]:
            piece, vues, analyses = finie
            etat, scores[camera] = EtatVue({"camera": camera, "images": vues[camera].images}, analyses[camera]), \
                analyses[camera]["score"]
            retenues = vues[camera].images_retenues(analyses[camera])
            if retenues:
                _, n, pixels = retenues[0]
        if etat is None:
            etat = EtatVue({"camera": camera, "images": []},
                           {"pistes": [], "id_principale": None, "images_suivies": [], "confiances": []})
        img.paste(cellule_camera(pixels, etat, n, cellule, noms_defaut), (x, h_entete))
        img.paste(cellule_zoom(pixels, etat, n, cellule, noms_defaut), (x, h_entete + h_cam))
        s = scores.get(camera)
        libelle = f"score {camera.replace('camera_', 'caméra ')} : " + ("pas encore" if s is None else nombre(s))
        texte(d, x + 12, y_scores + 8, libelle, 16, BLANC if s is None or s < seuil else ROUGE)
        texte(d, x + cellule - 12, y_scores + 11, f"seuil {nombre(seuil)}", 12, GRIS, gras=False, ancre="ra")
        barre_score(d, x + 12, y_scores + 32, cellule - 24, s, seuil, 12)
    for i in range(1, nb):
        d.line([(i * cellule, h_entete), (i * cellule, y_scores + h_scores)], fill=FOND, width=3)
    y = y_scores + h_scores
    if en_cours is not None:
        alerte = any(s is not None and s >= seuil for s in scores.values())
        d.rectangle([0, y, largeur, y + h_verdict], fill=(70, 22, 22) if alerte else GRIS_FONCE)
        message = (f"Pièce nº {instantane['pieces'] + 1} : un défaut dépasse déjà le seuil" if alerte
                   else f"Pièce nº {instantane['pieces'] + 1} : inspection en cours…")
        texte(d, 16, y + h_verdict // 2, message, 21, BLANC, ancre="lm")
    elif finie is not None:
        piece = finie[0]
        d.rectangle([0, y, largeur, y + h_verdict], fill=COULEUR_VERDICT[piece["verdict"]])
        message = f"PIÈCE Nº {piece['numero']} · VERDICT : {LIBELLE_VERDICT[piece['verdict']]}"
        if piece["verdict"] == NOK:
            camera = (piece["camera_decisive"] or "").replace("camera_", "caméra ")
            message += f" · {LIBELLES_CLASSE.get(piece['type_defaut'], 'défaut')}, score {nombre(piece['score'])} ({camera})"
        elif piece["verdict"] == NON_CONCLUANT:
            message += " · pièce pas assez vue : contrôle manuel"
        else:
            message += " · aucune caméra ne signale de défaut"
        texte(d, 16, y + h_verdict * 0.32, message, 23, (0, 0, 0), ancre="lm")
        texte(d, 16, y + h_verdict * 0.74, f"verdict rendu {nombre(piece['delai_verdict_ms'] / 1000)} s après la "
              "dernière image de la pièce · image la plus suspecte de chaque caméra", 15, (0, 0, 0), ancre="lm")
    else:
        d.rectangle([0, y, largeur, y + h_verdict], fill=GRIS_FONCE)
        texte(d, 16, y + h_verdict // 2, "En attente d'une pièce…", 21, BLANC, ancre="lm")
    if pied:
        taille = 15
        while taille > 10 and d.textlength(pied, font=police(taille, gras=False)) > largeur - 24:
            taille -= 1
        texte(d, 12, y + h_verdict + h_pied // 2, pied, taille, GRIS, gras=False, ancre="lm")
    return img
