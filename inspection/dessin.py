"""Rendu visuel des résultats : boîtes épaisses, étiquettes lisibles (classe + confiance), recadrage agrandi et
loupe sur le défaut, bandeau avec le score de chaque caméra et le verdict de la pièce.

Tout est dessiné à partir des détections brutes enregistrées par scripts/inferer_passages.py : aucune image de
ce module n'est retouchée à la main. Les textes sont rendus avec DejaVu Sans (livrée avec matplotlib), pour
avoir les accents et le même rendu sur toutes les machines.
"""
import functools
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .passage import NOK, NON_CONCLUANT, OK, score_vue
from .recadrage import boite_recadrage

# Couleurs RVB. Chaque couleur est toujours accompagnée d'un texte : la lecture ne dépend pas de la couleur seule.
BLEU, ROUGE, VERT, AMBRE, JAUNE = (0, 170, 255), (255, 56, 56), (46, 204, 113), (255, 170, 0), (255, 221, 0)
BLANC, GRIS, GRIS_FONCE, FOND = (255, 255, 255), (150, 156, 168), (58, 62, 72), (16, 18, 24)
COULEUR_VERDICT = {OK: VERT, NOK: ROUGE, NON_CONCLUANT: AMBRE}
LIBELLE_VERDICT = {OK: "OK", NOK: "NOK", NON_CONCLUANT: "NON CONCLUANT"}
LIBELLES_CLASSE = {"defaut": "défaut", "fente_brisee": "fente brisée", "vis_manquante": "vis manquante",
                   "marque_encre": "marque d'encre", "broken_terminal_slot": "fente de borne brisée",
                   "missing_screw": "vis manquante", "ink_mark": "marque d'encre"}
CONF_AFFICHAGE = 0.25      # un défaut moins confiant n'est pas dessiné (il compte quand même dans le score)
COULEURS_INTERFACE = (BLEU, ROUGE, VERT, AMBRE, JAUNE, BLANC, GRIS, GRIS_FONCE, FOND, (0, 0, 0))


@functools.lru_cache(maxsize=None)
def police(taille, gras=True):
    import matplotlib
    fichier = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if gras else "DejaVuSans.ttf")
    return ImageFont.truetype(str(fichier), taille)


def nombre(x, chiffres=2):
    """Nombre à la française : virgule décimale."""
    return f"{x:.{chiffres}f}".replace(".", ",")


def vers_pil(image_bgr):
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def toile(largeur, hauteur, couleur=FOND):
    return Image.new("RGB", (largeur, hauteur), couleur)


def cadre(dessin, boite, couleur, epaisseur=4, contour=True):
    """Rectangle épais, avec un liseré sombre pour rester visible sur fond clair comme sur fond sombre."""
    x1, y1, x2, y2 = [round(v) for v in boite]
    if contour:
        dessin.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], outline=(0, 0, 0), width=epaisseur + 2)
    dessin.rectangle([x1, y1, x2, y2], outline=couleur, width=epaisseur)


def cadre_pointille(dessin, boite, couleur, epaisseur=3, trait=10, vide=7):
    x1, y1, x2, y2 = [round(v) for v in boite]
    for a, b, horizontal in ((x1, x2, True), (y1, y2, False)):
        for fixe in ((y1, y2) if horizontal else (x1, x2)):
            p = a
            while p < b:
                q = min(p + trait, b)
                dessin.line([(p, fixe), (q, fixe)] if horizontal else [(fixe, p), (fixe, q)], fill=couleur, width=epaisseur)
                p += trait + vide


def etiquette(dessin, x, y, texte, couleur, taille=18, limites=None, ancre="bas", texte_couleur=None):
    """Pastille pleine avec le texte. ancre="bas" : le bas de la pastille est posé sur y (au-dessus d'une boîte).
    limites=(largeur, hauteur) : la pastille est ramenée dans l'image. Renvoie son rectangle."""
    f = police(taille)
    g, h, d, b = dessin.textbbox((0, 0), texte, font=f)
    marge = max(3, taille // 4)
    largeur, hauteur = d - g + 2 * marge, taille + 2 * marge
    y0 = y - hauteur if ancre == "bas" else y
    if limites:
        x = max(0, min(x, limites[0] - largeur))
        y0 = max(0, min(y0, limites[1] - hauteur))
    dessin.rectangle([x, y0, x + largeur, y0 + hauteur], fill=couleur, outline=(0, 0, 0), width=1)
    if texte_couleur is None:       # texte noir sur les couleurs claires, blanc sur les sombres
        texte_couleur = (0, 0, 0) if 0.299 * couleur[0] + 0.587 * couleur[1] + 0.114 * couleur[2] > 150 else BLANC
    dessin.text((x + marge - g, y0 + marge - h + (taille - (b - h)) / 2), texte, font=f, fill=texte_couleur)
    return (x, y0, x + largeur, y0 + hauteur)


def _se_recouvrent(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def etiquette_libre(dessin, boite, texte, couleur, taille, limites, occupes, dessous=False):
    """Étiquette d'une boîte, posée là où elle ne cache rien : au-dessus de la boîte (ou dessous si dessous=True),
    puis de plus en plus loin tant qu'elle recouvre un rectangle de `occupes` (autres étiquettes, autres boîtes).
    Une étiquette éloignée de sa boîte y est reliée par un trait. Le rectangle retenu est ajouté à `occupes`."""
    f = police(taille)
    g, _, d, _ = dessin.textbbox((0, 0), texte, font=f)
    marge = max(3, taille // 4)
    largeur, hauteur = d - g + 2 * marge, taille + 2 * marge
    x = max(0, min(boite[0], limites[0] - largeur))
    candidats = []
    for k in range(5):
        haut, bas = boite[1] - 3 - hauteur - k * (hauteur + 3), boite[3] + 3 + k * (hauteur + 3)
        candidats += [bas, haut] if dessous else [haut, bas]
    retenu = None
    for y in candidats:
        rectangle = (x, y, x + largeur, y + hauteur)
        if 0 <= y <= limites[1] - hauteur and not any(_se_recouvrent(rectangle, o) for o in occupes):
            retenu = y
            break
    if retenu is None:
        retenu = max(0, min(candidats[0], limites[1] - hauteur))
    if retenu not in candidats[:2]:             # étiquette éloignée : un trait la relie à sa boîte
        ancre_y = retenu + hauteur if retenu < boite[1] else retenu
        depart_y = boite[1] if retenu < boite[1] else boite[3]
        dessin.line([(boite[0] + 2, depart_y), (x + 6, ancre_y)], fill=(0, 0, 0), width=4)
        dessin.line([(boite[0] + 2, depart_y), (x + 6, ancre_y)], fill=couleur, width=2)
    rectangle = etiquette(dessin, x, retenu, texte, couleur, taille, limites, ancre="haut")
    occupes.append(rectangle)
    return rectangle


def texte(dessin, x, y, contenu, taille=16, couleur=BLANC, gras=True, ancre="la"):
    dessin.text((x, y), contenu, font=police(taille, gras), fill=couleur, anchor=ancre)


def nom_classe(noms_defaut, classe):
    nom = noms_defaut[classe] if noms_defaut and classe is not None and classe < len(noms_defaut) else "defaut"
    return LIBELLES_CLASSE.get(nom, nom)


class EtatVue:
    """Ce que la chaîne sait d'une vue à un instant donné, reconstruit à partir de l'analyse hors ligne.

    Le suiveur et le vote sont causaux : le score affiché à l'image n n'utilise que les images <= n."""

    def __init__(self, vue, analyse, k=3, min_images=5):
        self.vue, self.analyse, self.k, self.min_images = vue, analyse, k, min_images
        self.par_numero = {img["n"]: img for img in vue["images"]}
        self.pistes_par_image = {}
        for p in analyse["pistes"]:
            for n, boite, rang in zip(p["images"], p["boites"], p["indices"]):
                self.pistes_par_image.setdefault(n, []).append((p["id"], boite, rang))
        self.confiance = dict(zip(analyse["images_suivies"], analyse["confiances"]))
        # centre de la pièce suivie à chaque image : la trajectoire de la piste principale
        self.trajet = sorted((n, (bo[0] + bo[2]) / 2, (bo[1] + bo[3]) / 2) for pi in analyse["pistes"]
                             if pi["id"] == analyse["id_principale"] for n, bo in zip(pi["images"], pi["boites"]))

    def numeros(self):
        return sorted(self.par_numero)

    def score(self, n):
        """Score de la vue avec les images vues jusqu'à n (None tant que la pièce n'est pas assez suivie)."""
        vues = [c for m, c in self.confiance.items() if m <= n]
        return score_vue(vues, self.k, self.min_images) if vues else None

    def meilleure_image(self):
        """L'image qui résume la vue : celle où le défaut est le plus confiant, sinon le milieu du suivi."""
        suivies = self.analyse["images_suivies"]
        if not suivies:
            return self.numeros()[len(self.numeros()) // 2]
        meilleure = max(suivies, key=lambda n: self.confiance[n])
        return meilleure if self.confiance[meilleure] >= CONF_AFFICHAGE else suivies[len(suivies) // 2]

    def piece(self, n):
        """(identifiant de piste, boîte, détection brute) de la piste principale à l'image n, ou None."""
        for id_piste, boite, rang in self.pistes_par_image.get(n, []):
            if id_piste == self.analyse["id_principale"]:
                return id_piste, boite, self.par_numero[n]["detections"][rang]
        return None

    def autres_pistes(self, n):
        return [(i, b) for i, b, _ in self.pistes_par_image.get(n, []) if i != self.analyse["id_principale"]]


H_TITRE = 30               # bande du nom de la caméra, au-dessus de l'image (elle ne cache donc rien)


def cellule_camera(image_bgr, etat, n, largeur=480, noms_defaut=None, verite=False, titre=None):
    """Image complète d'une caméra : pièce suivie (identifiant + confiance), sa trajectoire et les défauts détectés.
    Renvoie une image de largeur x (largeur * 3/4 + H_TITRE)."""
    hauteur = largeur * 3 // 4
    cellule = toile(largeur, hauteur + H_TITRE, (0, 0, 0))
    dc = ImageDraw.Draw(cellule)
    texte(dc, 10, 6, titre or etat.vue["camera"].replace("camera_", "caméra "), 17, BLANC)
    if image_bgr is None:
        dc.rectangle([0, H_TITRE, largeur, H_TITRE + hauteur], fill=(8, 9, 12))
        texte(dc, largeur // 2, H_TITRE + hauteur // 2, "pièce hors du champ", 18, GRIS, ancre="mm")
        return cellule
    texte(dc, largeur - 10, 8, f"image {n}", 14, GRIS, gras=False, ancre="ra")
    l0 = image_bgr.shape[1]
    e = largeur / l0
    img = vers_pil(cv2.resize(image_bgr, (largeur, hauteur), interpolation=cv2.INTER_AREA))
    d = ImageDraw.Draw(img)
    rec = etat.par_numero.get(n, {})

    def reduit(b):
        return [v * e for v in b[:4]]

    if verite:
        for b in rec.get("defauts_reels", []):
            cadre_pointille(d, _elargir(reduit(b), 6), JAUNE, 2, 6, 4)
    for id_piste, boite in etat.autres_pistes(n):
        cadre(d, reduit(boite), GRIS, 2)
        etiquette(d, boite[0] * e, boite[1] * e, f"piste #{id_piste}", GRIS, 13, (largeur, hauteur))
    trajet = [(x * e, y * e) for m, x, y in etat.trajet if m <= n]
    if len(trajet) > 1:             # d'où vient la pièce : la piste, image après image
        d.line(trajet, fill=(0, 0, 0), width=5)
        d.line(trajet, fill=BLEU, width=3)
    for x, y in trajet[:-1]:
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=BLANC, outline=(0, 0, 0))
    piece = etat.piece(n)
    if piece:
        id_piste, boite, detection = piece
        cadre(d, reduit(boite), BLEU, 4)
        occupes = [etiquette(d, boite[0] * e, boite[1] * e - 2, f"connecteur #{id_piste}  {nombre(detection['conf'])}",
                             BLEU, 17, (largeur, hauteur))]
        affiches = [x for x in detection.get("defauts", []) if x["conf"] >= CONF_AFFICHAGE][:3]
        boites = [_elargir(reduit(x["boite"]), 5) for x in affiches]
        for b in boites:
            cadre(d, b, ROUGE, 3)
        if affiches:                # à cette échelle les défauts sont minuscules : on nomme le plus confiant
            plus = affiches[0]
            etiquette_libre(d, boites[0], f"{nom_classe(noms_defaut, plus.get('classe'))}  {nombre(plus['conf'])}",
                            ROUGE, 15, (largeur, hauteur), occupes + boites[1:], dessous=True)
    cellule.paste(img, (0, H_TITRE))
    return cellule


def _elargir(boite, marge):
    return [boite[0] - marge, boite[1] - marge, boite[2] + marge, boite[3] + marge]


def cellule_zoom(image_bgr, etat, n, cote=480, noms_defaut=None, verite=False, echelle=1.25, loupe=True, mention=True):
    """Le recadrage que voit l'étape 2, agrandi : défauts avec classe et confiance, et une loupe sur le plus
    confiant (pixels d'origine). mention=False : sans la mention « recadrage vu par l'étape 2 » en bas à gauche."""
    piece = etat.piece(n) if image_bgr is not None else None
    if piece is None:
        img = toile(cote, cote, (8, 9, 12))
        d = ImageDraw.Draw(img)
        texte(d, cote // 2, cote // 2, "aucune pièce suivie", 18, GRIS, ancre="mm")
        return img
    _, boite, detection = piece
    h0, l0 = image_bgr.shape[:2]
    x0, y0, c = boite_recadrage(boite, echelle, l0, h0)
    e = cote / c
    img = vers_pil(cv2.resize(image_bgr[y0:y0 + c, x0:x0 + c], (cote, cote), interpolation=cv2.INTER_AREA))
    d = ImageDraw.Draw(img)

    def local(b):
        return [(b[0] - x0) * e, (b[1] - y0) * e, (b[2] - x0) * e, (b[3] - y0) * e]

    rec = etat.par_numero[n]
    if verite:
        for b in rec.get("defauts_reels", []):
            cadre_pointille(d, _elargir(local(b), 9), JAUNE, 3)
            etiquette(d, local(b)[0] - 9, local(b)[3] + 12, "vérité", JAUNE, 13, (cote, cote), ancre="haut")
    affiches = [x for x in detection.get("defauts", []) if x["conf"] >= CONF_AFFICHAGE][:3]
    boites = [_elargir(local(x["boite"]), 6) for x in affiches]
    for b in boites:
        cadre(d, b, ROUGE, 4)
    occupes = list(boites)
    for defaut, b in zip(affiches, boites):     # le plus confiant choisit sa place en premier
        etiquette_libre(d, b, f"{nom_classe(noms_defaut, defaut.get('classe'))}  {nombre(defaut['conf'])}", ROUGE, 19,
                        (cote, cote), occupes)
    if loupe and affiches:
        _coller_loupe(img, image_bgr, affiches[0], local(affiches[0]["boite"]), cote)
    if mention:
        d = ImageDraw.Draw(img)
        d.rectangle([0, cote - 26, 250, cote], fill=(0, 0, 0))
        texte(d, 8, cote - 22, "recadrage vu par l'étape 2", 14, GRIS, gras=False)
    return img


def _coller_loupe(img, image_bgr, defaut, boite_locale, cote, taille=None):
    """Loupe dans le coin le plus éloigné du défaut : les pixels d'origine autour du défaut le plus confiant."""
    taille = taille or round(cote * 0.37)
    h0, l0 = image_bgr.shape[:2]
    x1, y1, x2, y2 = defaut["boite"]
    demi = max(x2 - x1, y2 - y1) * 1.6
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(max(0, cx - demi)), int(max(0, cy - demi))
    c, dd = int(min(l0, cx + demi)), int(min(h0, cy + demi))
    if c - a < 4 or dd - b < 4:
        return
    morceau = vers_pil(cv2.resize(image_bgr[b:dd, a:c], (taille, taille), interpolation=cv2.INTER_CUBIC))
    dm = ImageDraw.Draw(morceau)
    ex, ey = taille / (c - a), taille / (dd - b)
    cadre(dm, [(x1 - a) * ex, (y1 - b) * ey, (x2 - a) * ex, (y2 - b) * ey], ROUGE, 3)
    dm.rectangle([0, 0, taille - 1, taille - 1], outline=BLANC, width=3)
    dm.rectangle([0, 0, 62, 22], fill=BLANC)
    texte(dm, 6, 3, "loupe", 14, (0, 0, 0))
    lx, ly = (boite_locale[0] + boite_locale[2]) / 2, (boite_locale[1] + boite_locale[3]) / 2
    marge = 8
    coins = [(cote - taille - marge, cote - taille - marge), (marge, cote - taille - marge - 26),
             (cote - taille - marge, marge), (marge, marge)]
    x, y = max(coins, key=lambda p: (p[0] + taille / 2 - lx) ** 2 + (p[1] + taille / 2 - ly) ** 2)
    img.paste(morceau, (round(x), round(y)))


def barre_score(dessin, x, y, largeur, score, seuil, hauteur=14):
    """Barre du score d'une vue avec le repère du seuil."""
    dessin.rectangle([x, y, x + largeur, y + hauteur], fill=GRIS_FONCE)
    if score is not None:
        couleur = ROUGE if score >= seuil else VERT
        dessin.rectangle([x, y, x + max(2, largeur * min(1.0, score)), y + hauteur], fill=couleur)
    xs = x + largeur * seuil
    dessin.line([(xs, y - 4), (xs, y + hauteur + 4)], fill=BLANC, width=2)


def ecrire_video(images, chemin, ips=15, crf=24):
    """Écrit une vidéo MP4 (H.264) à partir d'images PIL ou de tableaux RVB de mêmes dimensions paires.
    crf : qualité de x264 (plus petit = meilleure image et fichier plus gros)."""
    import imageio.v2 as imageio
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(chemin), fps=ips, codec="libx264", quality=None, macro_block_size=2,
                            pixelformat="yuv420p", ffmpeg_log_level="error",
                            output_params=["-crf", str(crf), "-preset", "slow"]) as sortie:
        for img in images:
            sortie.append_data(np.asarray(img))
    return chemin


def compresser_video(source, sortie, taille_max_mo=9.5, crfs=(27, 29, 31, 33, 35)):
    """Réencode une vidéo avec la meilleure qualité de la liste qui tient sous `taille_max_mo`. Renvoie le crf
    retenu (le dernier de la liste si aucun ne tient). 10 Mo est la limite des vidéos qu'on peut joindre à une
    page GitHub avec un compte gratuit : sous cette taille, la vidéo peut être lue directement dans un README."""
    import imageio_ffmpeg
    for crf in crfs:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(source), "-c:v", "libx264",
                        "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(sortie)], check=True)
        if Path(sortie).stat().st_size <= taille_max_mo * 1e6:
            break
    return crf


def ecrire_animation(images, chemin, largeur=None, couleurs=255, tolerance=6, fixes=COULEURS_INTERFACE):
    """Écrit un GIF qui tourne en boucle à partir de couples (image, durée d'affichage en millisecondes).

    Un GIF n'a que 256 couleurs et pèse vite lourd. Trois choix le gardent léger sans changer ce qu'on y lit :
    l'image est réduite à `largeur`; toutes les images partagent une palette de `couleurs` couleurs au plus, sans
    tramage, où les couleurs `fixes` (cadres, étiquettes, bandeaux) sont gardées telles quelles; un pixel qui a
    changé de `tolerance` niveaux au plus (sur 255, canal par canal) depuis qu'il a été dessiné n'est pas
    redessiné, ce qui efface le bruit du capteur sur les zones immobiles. Renvoie le nombre d'images, la durée
    d'une boucle et les dimensions."""
    cadres, durees = [], []
    for image, duree in images:
        image = (image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))).convert("RGB")
        if largeur and image.width != largeur:
            image = image.resize((largeur, round(image.height * largeur / image.width)), Image.Resampling.LANCZOS)
        cadres.append(image)
        durees.append(int(round(duree / 10)) * 10)                    # un GIF compte en centièmes de seconde
    # la palette commune : calculée sur une douzaine d'images réparties dans la séquence, mises bout à bout
    temoins = cadres[::max(1, len(cadres) // 12)]
    planche = Image.new("RGB", (temoins[0].width, temoins[0].height * len(temoins)))
    for rang, image in enumerate(temoins):
        planche.paste(image, (0, rang * image.height))
    trouvees = planche.quantize(couleurs - len(fixes), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    palette = trouvees.getpalette()[:(couleurs - len(fixes)) * 3] + [canal for couleur in fixes for canal in couleur]
    reference = Image.new("P", (1, 1))
    reference.putpalette(palette)
    transparent = len(palette) // 3                                   # l'indice qui suit la dernière couleur
    trames, dessine = [], None                                        # dessine : la couleur vraie de chaque pixel affiché
    premiere_fixe = transparent - len(fixes)
    for image in cadres:
        indices = np.asarray(image.quantize(palette=reference, dither=Image.Dither.NONE)).copy()
        vrai = np.asarray(image).astype(np.int16)
        for rang, couleur in enumerate(fixes):                        # la conversion de Pillow arrondit : une couleur
            indices[(vrai == couleur).all(axis=2)] = premiere_fixe + rang     # fixe garde son indice exact
        if dessine is None:
            trame, dessine = indices, vrai
        else:
            garde = np.abs(vrai - dessine).max(axis=2) <= tolerance
            trame = np.where(garde, transparent, indices).astype(np.uint8)
            dessine = np.where(garde[..., None], dessine, vrai)
        trame = Image.fromarray(trame, "P")
        trame.putpalette(palette + [0] * (768 - len(palette)))
        trames.append(trame)
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    trames[0].save(chemin, save_all=True, append_images=trames[1:], duration=durees, loop=0, optimize=False, disposal=1,
                   transparency=transparent)
    return {"images": len(trames), "duree_s": round(sum(durees) / 1000, 1), "largeur": cadres[0].width,
            "hauteur": cadres[0].height}


def images_de_video(chemin, pas=1):
    """Les images d'une vidéo, une sur `pas`, en tableaux RVB."""
    import imageio.v2 as imageio
    with imageio.get_reader(str(chemin), format="ffmpeg") as lecteur:
        for rang, image in enumerate(lecteur):
            if rang % pas == 0:
                yield np.asarray(image)


def affiche_video(image, chemin, qualite=88):
    """Image fixe d'une vidéo, avec un triangle « lecture » au centre. Elle tient la place de la vidéo là où un
    lecteur ne peut pas s'afficher, et mène au fichier MP4."""
    fond = (image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))).convert("RGBA")
    calque = Image.new("RGBA", fond.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(calque)
    cx, cy, r = fond.width // 2, fond.height // 2, min(fond.size) // 9
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 0, 0, 160), outline=(255, 255, 255, 235), width=5)
    d.polygon([(cx - r * 0.32, cy - r * 0.5), (cx - r * 0.32, cy + r * 0.5), (cx + r * 0.55, cy)],
              fill=(255, 255, 255, 240))
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(fond, calque).convert("RGB").save(chemin, quality=qualite, optimize=True)
    return chemin
