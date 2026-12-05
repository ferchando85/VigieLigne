"""Une image par étape de la chaîne, pour le README : la même pièce, maillon après maillon.

Rien n'est dessiné de mémoire : les boîtes, les confiances, les scores et les verdicts sont ceux des détections brutes
du test, comme dans les vidéos. La caméra et l'instant montrés sont choisis par une règle fixe (choisir_vue), pas à la
main.
"""
import cv2
from PIL import ImageDraw

from .dessin import (BLANC, BLEU, CONF_AFFICHAGE, FOND, GRIS, H_TITRE, ROUGE, barre_score, cadre, cadre_pointille,
                     cellule_zoom, etiquette, nom_classe, nombre, texte, toile, vers_pil)
from .montage import _bandeau_verdict
from .recadrage import boite_recadrage

LARGEUR = 1320             # largeur de toutes les images d'étape
NOIR = (0, 0, 0)


MARGE_BORD = 2             # une boîte à moins de 2 px du bord de l'image : la pièce n'est pas entière dans le champ


def image_parlante(passage, camera):
    """L'image d'une caméra montrée dans les images fixes : celle où le défaut est le plus confiant parmi les images où
    la pièce est entière dans le champ. Si le défaut n'est vu que quand la pièce est au bord de l'image, ou si la
    pièce n'est jamais entière, c'est l'image qui résume la vue dans les vidéos (EtatVue.meilleure_image). Sans défaut
    à montrer : le milieu des images où la pièce est entière."""
    etat = passage.etats[camera]
    reference = etat.meilleure_image()
    pixels = passage.image(camera, reference)
    if pixels is None:
        return reference
    hauteur, largeur = pixels.shape[:2]

    def entiere(n):
        piece = etat.piece(n)
        return bool(piece) and (piece[1][0] > MARGE_BORD and piece[1][1] > MARGE_BORD
                                and piece[1][2] < largeur - MARGE_BORD and piece[1][3] < hauteur - MARGE_BORD)

    entieres = [n for n in etat.analyse["images_suivies"] if entiere(n)]
    if not entieres:
        return reference
    meilleure = max(entieres, key=lambda n: (etat.confiance[n], -n))
    if etat.confiance[meilleure] >= CONF_AFFICHAGE:
        return meilleure
    return reference if etat.confiance.get(reference, 0) >= CONF_AFFICHAGE else entieres[len(entieres) // 2]


def choisir_vue(passage):
    """(caméra, instant) des images d'étape à une seule caméra : la caméra qui voit la pièce de plus près, à son
    image la plus parlante."""
    def surface(camera):
        piece = passage.etats[camera].piece(image_parlante(passage, camera))
        return (piece[1][2] - piece[1][0]) * (piece[1][3] - piece[1][1]) if piece else 0

    camera = max(passage.cameras, key=lambda c: (surface(c), c))
    return camera, image_parlante(passage, camera)


def instant_commun(passage, n):
    """L'instant le plus proche de n où le plus de caméras suivent la pièce."""
    return max(passage.instants(), key=lambda m: (sum(1 for c in passage.cameras if passage.etats[c].piece(m)),
                                                  -abs(m - n)))


def _nom(camera):
    return camera.replace("camera_", "caméra ")


def _cellule(passage, camera, n, largeur, dessiner, titre=None, droite=None):
    """L'image entière d'une caméra, réduite, sous une bande de titre. `dessiner(dessin, échelle, limites)` y ajoute
    les boîtes."""
    hauteur = largeur * 3 // 4
    cellule = toile(largeur, hauteur + H_TITRE, NOIR)
    dc = ImageDraw.Draw(cellule)
    texte(dc, 10, 6, titre or _nom(camera), 17, BLANC)
    texte(dc, largeur - 10, 8, droite or f"image {n}", 14, GRIS, gras=False, ancre="ra")
    pixels = passage.image(camera, n)
    if pixels is None:
        dc.rectangle([0, H_TITRE, largeur, H_TITRE + hauteur], fill=(8, 9, 12))
        texte(dc, largeur // 2, H_TITRE + hauteur // 2, "pièce hors du champ", 18, GRIS, ancre="mm")
        return cellule
    img = vers_pil(cv2.resize(pixels, (largeur, hauteur), interpolation=cv2.INTER_AREA))
    dessiner(ImageDraw.Draw(img), largeur / pixels.shape[1], (largeur, hauteur))
    cellule.paste(img, (0, H_TITRE))
    return cellule


def _bande(image, titre, droite=None):
    """Une image sous une bande de titre de la même hauteur que celle des cellules de caméra."""
    cellule = toile(image.width, image.height + H_TITRE, NOIR)
    d = ImageDraw.Draw(cellule)
    texte(d, 10, 6, titre, 17, BLANC)
    if droite:
        texte(d, image.width - 10, 8, droite, 14, GRIS, gras=False, ancre="ra")
    cellule.paste(image, (0, H_TITRE))
    return cellule


def _cote_a_cote(cellules, ecart=3):
    """Des cellules de même hauteur côte à côte, sur une toile de LARGEUR, centrées."""
    hauteur = max(c.height for c in cellules)
    img = toile(LARGEUR, hauteur + hauteur % 2)
    x = (LARGEUR - sum(c.width for c in cellules) - ecart * (len(cellules) - 1)) // 2
    for c in cellules:
        img.paste(c, (x, 0))
        x += c.width + ecart
    return img


def image_detection(passage, n):
    """Étape 1 : les trois caméras au même instant. Chaque boîte est une détection du premier modèle, avec sa
    confiance; rien n'est encore suivi."""
    largeur = (LARGEUR - 3 * (len(passage.cameras) - 1)) // len(passage.cameras)
    cellules = []
    for camera in passage.cameras:
        def dessiner(d, e, limites, etat=passage.etats[camera]):
            for detection in etat.par_numero.get(n, {}).get("detections", []):
                boite = [v * e for v in detection["boite"][:4]]
                cadre(d, boite, BLEU, 4)
                etiquette(d, boite[0], boite[1] - 2, f"connecteur  {nombre(detection['conf'])}", BLEU, 17, limites)
        cellules.append(_cellule(passage, camera, n, largeur, dessiner))
    return _cote_a_cote(cellules)


def image_suivi(passage, camera):
    """Étape 2 : la même caméra au début, au milieu et à la fin du suivi. La pièce garde son identifiant, et la
    ligne montre d'où elle vient."""
    etat = passage.etats[camera]
    suivies = etat.analyse["images_suivies"]
    instants = [suivies[0], suivies[len(suivies) // 2], suivies[-1]]
    largeur = (LARGEUR - 3 * 2) // 3
    cellules = []
    for n in instants:
        def dessiner(d, e, limites, n=n):
            for id_piste, boite in etat.autres_pistes(n):
                cadre(d, [v * e for v in boite[:4]], GRIS, 2)
                etiquette(d, boite[0] * e, boite[1] * e, f"piste #{id_piste}", GRIS, 13, limites)
            trajet = [(x * e, y * e) for m, x, y in etat.trajet if m <= n]
            if len(trajet) > 1:
                d.line(trajet, fill=NOIR, width=5)
                d.line(trajet, fill=BLEU, width=3)
            for x, y in trajet[:-1]:
                d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=BLANC, outline=NOIR)
            piece = etat.piece(n)
            if piece:
                id_piste, boite, _ = piece
                cadre(d, [v * e for v in boite[:4]], BLEU, 4)
                etiquette(d, boite[0] * e, boite[1] * e - 2, f"connecteur #{id_piste}", BLEU, 17, limites)
        cellules.append(_cellule(passage, camera, n, largeur, dessiner))
    return _cote_a_cote(cellules)


def image_recadrage(passage, camera, n, hauteur=560, echelle=1.25):
    """Étape 3 : à gauche l'image entière et le carré du recadrage; à droite ce carré, découpé dans l'image native."""
    etat = passage.etats[camera]
    pixels = passage.image(camera, n)
    _, boite, _ = etat.piece(n)
    h0, l0 = pixels.shape[:2]
    x0, y0, cote = boite_recadrage(boite, echelle, l0, h0)

    def dessiner(d, e, limites):
        cadre(d, [v * e for v in boite[:4]], BLEU, 3)
        carre = [x0 * e, y0 * e, (x0 + cote) * e, (y0 + cote) * e]
        cadre_pointille(d, carre, BLANC, 3)
        etiquette(d, carre[0], carre[1] - 2, "gros plan", BLANC, 16, limites, texte_couleur=NOIR)

    gauche = _cellule(passage, camera, n, hauteur * 4 // 3, dessiner, titre=f"{_nom(camera)} · image entière",
                      droite=f"{l0} × {h0} px")
    decoupe = vers_pil(cv2.resize(pixels[y0:y0 + cote, x0:x0 + cote], (hauteur, hauteur), interpolation=cv2.INTER_AREA))
    droite = _bande(decoupe, "le gros plan, pris dans l'image d'origine", f"{cote} × {cote} px")
    return _cote_a_cote([gauche, droite], ecart=13)


def _defaut_principal(etat, n):
    piece = etat.piece(n)
    visibles = [x for x in piece[2].get("defauts", []) if x["conf"] >= CONF_AFFICHAGE] if piece else []
    return visibles[0] if visibles else None


def _agrandi(pixels, defaut, cote, facteur=1.6):
    """La zone autour d'un défaut (les pixels donnés), agrandie en carré, avec sa boîte. Renvoie (image, zone)."""
    h0, l0 = pixels.shape[:2]
    x1, y1, x2, y2 = defaut["boite"]
    demi = max(x2 - x1, y2 - y1) * facteur
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b, c, dd = int(max(0, cx - demi)), int(max(0, cy - demi)), int(min(l0, cx + demi)), int(min(h0, cy + demi))
    return (a, b, c, dd), (x1, y1, x2, y2)


def image_defaut(passage, camera, n, noms_defaut, cote=438):
    """Étape 4 : le défaut trouvé sur le recadrage (type et confiance), le même défaut en pixels d'origine, et ce
    qu'il en reste sur l'image entière réduite à 640 px, celle que voit l'étape 1."""
    etat = passage.etats[camera]
    pixels = passage.image(camera, n)
    trouve = _bande(cellule_zoom(pixels, etat, n, cote, noms_defaut, loupe=False, mention=False),
                    "le second modèle, sur le gros plan")
    defaut = _defaut_principal(etat, n)
    if defaut is None:
        return _cote_a_cote([trouve])
    (a, b, c, dd), (x1, y1, x2, y2) = _agrandi(pixels, defaut, cote)
    natif = vers_pil(cv2.resize(pixels[b:dd, a:c], (cote, cote), interpolation=cv2.INTER_CUBIC))
    d = ImageDraw.Draw(natif)
    ex, ey = cote / (c - a), cote / (dd - b)
    cadre(d, [(x1 - a) * ex, (y1 - b) * ey, (x2 - a) * ex, (y2 - b) * ey], ROUGE, 4)
    etiquette(d, (x1 - a) * ex, (y1 - b) * ey - 2, f"{nom_classe(noms_defaut, defaut.get('classe'))}  "
              f"{nombre(defaut['conf'])}", ROUGE, 19, (cote, cote))
    # la même zone sur l'image entière réduite à 640 px de large : c'est tout ce qu'un seul modèle en verrait
    h0, l0 = pixels.shape[:2]
    e = 640 / l0
    reduite = cv2.resize(pixels, (640, round(h0 * e)), interpolation=cv2.INTER_AREA)
    zone = reduite[int(b * e):max(int(b * e) + 2, round(dd * e)), int(a * e):max(int(a * e) + 2, round(c * e))]
    petit = vers_pil(cv2.resize(zone, (cote, cote), interpolation=cv2.INTER_NEAREST))
    return _cote_a_cote([trouve, _bande(natif, "le défaut, pixels d'origine", f"{c - a} × {dd - b} px"),
                         _bande(petit, "sur l'image réduite à 640 px", f"{zone.shape[1]} × {zone.shape[0]} px")])


def image_fusion(passage, noms_defaut):
    """Étape 5 : l'image la plus parlante de chaque caméra, le score de chaque vue et le score de la pièce."""
    largeur = (LARGEUR - 3 * (len(passage.cameras) - 1)) // len(passage.cameras)
    h_scores, h_fusion = 58, 54
    dernier = max(passage.instants())
    scores = passage.scores(dernier)
    cellules = []
    for camera in passage.cameras:
        etat = passage.etats[camera]
        m = image_parlante(passage, camera)
        zoom = cellule_zoom(passage.image(camera, m), etat, m, largeur, noms_defaut, loupe=False, mention=False)
        cellule = toile(largeur, H_TITRE + largeur + h_scores)
        d = ImageDraw.Draw(cellule)
        d.rectangle([0, 0, largeur, H_TITRE], fill=NOIR)
        texte(d, 10, 6, _nom(camera), 17, BLANC)
        texte(d, largeur - 10, 8, f"image {m}", 14, GRIS, gras=False, ancre="ra")
        cellule.paste(zoom, (0, H_TITRE))
        y, s = H_TITRE + largeur, scores[camera]
        texte(d, 12, y + 9, f"score de la {_nom(camera)} : " + ("non concluant" if s is None else nombre(s)), 17,
              BLANC if s is None or s < passage.seuil else ROUGE)
        texte(d, largeur - 12, y + 12, f"seuil {nombre(passage.seuil)}", 13, GRIS, gras=False, ancre="ra")
        barre_score(d, 12, y + 36, largeur - 24, s, passage.seuil, 12)
        cellules.append(cellule)
    haut = _cote_a_cote(cellules)
    img = toile(LARGEUR, haut.height + h_fusion + (haut.height + h_fusion) % 2)
    img.paste(haut, (0, 0))
    d = ImageDraw.Draw(img)
    connus = [s for s in scores.values() if s is not None]
    d.rectangle([0, haut.height, LARGEUR, img.height], fill=NOIR)
    if connus:
        signale = max(connus) >= passage.seuil
        texte(d, 16, haut.height + h_fusion // 2, f"Score de la pièce : {nombre(max(connus))}, le plus élevé des "
              f"{len(passage.cameras)} caméras · seuil {nombre(passage.seuil)}", 21, ROUGE if signale else BLANC, ancre="lm")
    return img


def _vignette(passage, camera, cote, echelle=1.25):
    """Le recadrage de l'image la plus parlante d'une caméra, en petit, avec les défauts détectés."""
    etat = passage.etats[camera]
    m = image_parlante(passage, camera)
    pixels, piece = passage.image(camera, m), etat.piece(m)
    if pixels is None or piece is None:
        return toile(cote, cote, (8, 9, 12))
    x0, y0, c = boite_recadrage(piece[1], echelle, pixels.shape[1], pixels.shape[0])
    img = vers_pil(cv2.resize(pixels[y0:y0 + c, x0:x0 + c], (cote, cote), interpolation=cv2.INTER_AREA))
    d, e = ImageDraw.Draw(img), cote / c
    for defaut in [x for x in piece[2].get("defauts", []) if x["conf"] >= CONF_AFFICHAGE][:3]:
        b = defaut["boite"]
        cadre(d, [(b[0] - x0) * e - 4, (b[1] - y0) * e - 4, (b[2] - x0) * e + 4, (b[3] - y0) * e + 4], ROUGE, 3)
    return img


def image_verdicts(passages, vignette=112):
    """Étape 6 : une ligne par pièce, avec l'image la plus parlante de chaque caméra et le verdict rendu."""
    ecart = 10
    hauteur = len(passages) * vignette + ecart * (len(passages) - 1)
    img = toile(LARGEUR, hauteur + hauteur % 2)
    for rang, passage in enumerate(passages):
        y, x = rang * (vignette + ecart), 0
        for camera in passage.cameras:
            img.paste(_vignette(passage, camera, vignette), (x, y))
            x += vignette + 3
        _bandeau_verdict(ImageDraw.Draw(img), x + 5, y, LARGEUR - x - 5, vignette, passage, max(passage.instants()), True)
    return img
