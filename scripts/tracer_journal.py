"""Trace les figures du journal d'amélioration continue pour le README : une par étape, et le chemin parcouru.

  python scripts/tracer_journal.py            # les figures
  python scripts/tracer_journal.py --films    # l'animation de chaque film d'étape, tirée de son fichier vidéo

Aucun GPU, aucune donnée brute : chaque figure est dessinée à partir des faits que scripts/remplir_readme.py lit dans
les fichiers de mesures (resultats/) pour écrire les blocs du README. Les deux partent donc de la même lecture. Une
étape dont les mesures manquent n'a pas de figure (il n'y a jamais de valeur inventée).

Chaque figure existe en deux versions, fond clair et fond sombre (suffixe _sombre), pour suivre le thème de GitHub.
Elles sont dessinées pour être lues sur un téléphone : peu de mots, de gros caractères, une idée par figure. Mêmes
règles que scripts/tracer_graphiques.py : une couleur = un rôle, toujours doublée d'un texte; nombres à la française.
Écrit docs/medias/journal/*.png et index.json (les faits que chaque figure montre : le README n'affiche une figure que
si ces faits sont encore ceux des fichiers de mesures).

Les films des étapes (docs/medias/journal/*.mp4) sont des montages faits à part, comme la vidéo de présentation :
aucune commande du dépôt ne les produit, et la fiche films.json, écrite à côté d'eux, dit à quelle étape chacun
appartient. Une page de GitHub ne lit pas une vidéo du dépôt : « --films » tire donc de chaque film une animation WebP
qui joue seule dans la page, plus petite et à 5 images par seconde, sous le poids que l'application mobile de GitHub
affiche encore. Sans fichier vidéo, rien n'est écrit.
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, MEDIAS, RESULTATS  # noqa: E402
from scripts.remplir_readme import (ATTENTION, BON, CRITIQUE, DOSSIER_AVANCEES, FICHE_FILMS,  # noqa: E402
                                    TITRES_AVANCEES, Mesures, _flux_plage, _parts_ecart, _reentraine_perdues,
                                    faits_des_avancees, nombre, score, sur)
from scripts.tracer_graphiques import ENCRE_SUR, ETATS, PPP, THEMES  # noqa: E402

LARGEUR_FILM = 480        # en pixels : l'animation d'un film s'affiche sur un tiers à la moitié de la page
IPS_FILM = 5              # images par seconde de l'animation : assez pour suivre le film, et le fichier reste léger

LARGEUR_PO = 6.4          # en pouces : à 200 points par pouce, 1 280 px, lisibles sur la largeur d'un téléphone
U = 100                   # la largeur d'une figure, en unités de dessin; la hauteur se compte dans la même unité
ORDINAIRE, DEDIE = "ordinaire", "dedie"
RANGS_DE_SERVICE = {"1": "1re image servie", "2": "2e image servie", "3": "3e image servie"}


class Toile:
    """Une figure dans un thème, dessinée à la main dans un repère de 100 unités de large, origine en haut à gauche.
    En-tête commun : le numéro de l'étape, son titre, puis la lecture de la mesure dans une pastille de couleur."""

    def __init__(self, theme, hauteur):
        self.t, self.h = THEMES[theme], hauteur
        plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
        self.fig = plt.figure(figsize=(LARGEUR_PO, LARGEUR_PO * hauteur / U), dpi=PPP)
        self.fig.patch.set_facecolor(self.t["fond"])
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, U)
        self.ax.set_ylim(hauteur, 0)
        self.ax.axis("off")
        self.bleu, self.orange = self.t["series"][0], self.t["series"][1]

    def couleur(self, etat):
        return ETATS.get(etat, self.t["retrait"])

    def texte(self, x, y, s, taille=12, couleur=None, gras=False, ha="left", va="center", **options):
        return self.ax.text(x, y, s, fontsize=taille, color=couleur or self.t["encre"],
                            fontweight="bold" if gras else "normal", ha=ha, va=va, **options)

    def pastille(self, x, y, s, etat, taille=11, ha="left"):
        encre = ENCRE_SUR.get(etat, self.t["encre"])
        return self.ax.text(x, y, s, fontsize=taille, color=encre, fontweight="bold", ha=ha, va="center",
                            bbox={"boxstyle": "round,pad=0.42,rounding_size=0.9", "facecolor": self.couleur(etat),
                                  "edgecolor": "none"})

    def entete(self, sur_titre, titre, lecture=None, etat=None):
        self.texte(4, 5.2, sur_titre, taille=10.5, couleur=self.bleu, gras=True)
        self.texte(4, 11.2, titre, taille=16.5, gras=True)
        if lecture:
            self.pastille(5.2, 18.6, lecture, etat, taille=10.5 if len(lecture) < 48 else 9.2)
        return 26 if lecture else 19

    def boite(self, x, y, largeur, hauteur, fond=None, contour=None, rayon=1.4, epaisseur=1.2, **options):
        self.ax.add_patch(FancyBboxPatch((x + rayon, y + rayon), largeur - 2 * rayon, hauteur - 2 * rayon,
                                         boxstyle=f"round,pad={rayon},rounding_size={rayon}",
                                         facecolor=fond or "none", edgecolor=contour or "none", linewidth=epaisseur,
                                         **options))

    def rectangle(self, x, y, largeur, hauteur, fond, **options):
        self.ax.add_patch(Rectangle((x, y), largeur, hauteur, facecolor=fond, edgecolor="none", **options))

    def disque(self, x, y, rayon, fond=None, contour=None, epaisseur=1.2, **options):
        self.ax.add_patch(Circle((x, y), rayon, facecolor=fond or "none", edgecolor=contour or "none",
                                 linewidth=epaisseur, **options))

    def trait(self, x1, y1, x2, y2, couleur=None, epaisseur=1.2, **options):
        self.ax.plot([x1, x2], [y1, y2], color=couleur or self.t["axe"], linewidth=epaisseur,
                     solid_capstyle="round", **options)

    def fleche(self, x1, y1, x2, y2, couleur=None, epaisseur=1.8):
        self.ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                          color=couleur or self.t["encre2"], linewidth=epaisseur,
                                          shrinkA=0, shrinkB=0))

    def unites(self, x, y, pleines, total, couleur, par_ligne=None, pas=3.1, rayon=1.15):
        """`total` pastilles en rangées, dont les `pleines` premières remplies : chaque pastille est une pièce, un
        passage ou une image. Renvoie l'ordonnée sous la dernière rangée."""
        par_ligne = par_ligne or total
        for rang in range(total):
            cx, cy = x + rayon + (rang % par_ligne) * pas, y + rayon + (rang // par_ligne) * pas
            if rang < pleines:
                self.disque(cx, cy, rayon, fond=couleur)
            else:
                self.disque(cx, cy, rayon - 0.15, contour=self.t["retrait"], epaisseur=1.1)
        return y + ((total - 1) // par_ligne + 1) * pas

    def enregistrer(self, dossier, nom, theme):
        fichier = dossier / f"{nom}{'_sombre' if theme == 'sombre' else ''}.png"
        self.fig.savefig(fichier, dpi=PPP, facecolor=self.t["fond"])
        plt.close(self.fig)
        return fichier.name


def ms(x):
    return f"{nombre(float(x), 1)} ms"


def etape(numero):
    return f"ÉTAPE {numero}"


# ------------------------------------------------------------------ les figures
def figure_bilan(f, theme):
    """Le chemin parcouru : une ligne par étape mesurée, sa pastille de couleur et la lecture de sa mesure."""
    etapes, pas = f["etapes"], 8.6
    p = Toile(theme, 23.5 + pas * len(etapes))
    p.entete("LE CHEMIN PARCOURU", "Chaque étape, et ce que sa mesure a dit")
    haut = 21
    p.trait(8, haut + 2, 8, haut + pas * (len(etapes) - 1) + 2, couleur=p.t["grille"], epaisseur=2.2)
    for rang, e in enumerate(etapes):
        y = haut + pas * rang + 2
        p.disque(8, y, 2.9, fond=p.couleur(e["etat"]), zorder=3)
        p.texte(8, y + 0.1, str(e["numero"]), taille=11, gras=True, ha="center",
                couleur=ENCRE_SUR.get(e["etat"], p.t["encre"]), zorder=4)
        p.texte(14, y - 1.5, e["titre"], taille=12, gras=True)
        p.texte(14, y + 2.3, e["lecture"][0].upper() + e["lecture"][1:], taille=10 if len(e["lecture"]) < 50 else 9,
                couleur=p.t["encre2"])
    return p


def figure_1(f, theme):
    """Le scénario fenêtre par fenêtre : la dérive, la version refusée, la version dégradée et son retrait."""
    p = Toile(theme, 77)
    haut = p.entete(etape(1), TITRES_AVANCEES[1], f["lecture"], f["etat"])
    n, pas = f["fenetres"], 3.68
    x0, cote = (U - n * pas) / 2 + 0.2, 3.2
    y = haut + 5.5
    p.texte(x0, y - 4.2, f"Les {n} fenêtres du scénario, de {f['pieces_par_fenetre']} pièces chacune", taille=10.5,
            couleur=p.t["encre2"])
    degradee = {numero for numero, version in enumerate(f["versions"], 1) if version == f["retiree"]}
    for numero in range(1, n + 1):
        etat = CRITIQUE if numero in degradee else ATTENTION if numero in f["derive"] else None
        x = x0 + (numero - 1) * pas
        p.boite(x, y, cote, cote, fond=ETATS[etat] if etat else p.t["grille"], rayon=0.55)
        p.texte(x + cote / 2, y + cote / 2 + 0.1, str(numero), taille=6.6, ha="center", gras=bool(etat),
                couleur=ENCRE_SUR[etat] if etat else p.t["encre2"])
    if f["refus"]:                                    # la porte de qualité : un trait devant la fenêtre où elle refuse
        x = x0 + (f["refus"] - 1) * pas - (pas - cote) / 2
        p.trait(x, y - 1.3, x, y + cote + 1.3, couleur=p.t["encre"], epaisseur=2.4)
    lignes = []
    if f["derive"]:
        suite = [f"alerte à la fenêtre {f['alerte']}"] if f["alerte"] else []
        suite += [f"demande de réentraînement à la {f['demande']}"] if f["demande"] else []
        lignes.append((ATTENTION, f"Fenêtre {f['derive'][0]}", "dérive des images repérée sans étiquette",
                       "; ".join(suite)))
    if f["refus"]:
        lignes.append(("porte", f"Avant la fenêtre {f['refus']}", "version insuffisante refusée",
                       "par la porte de qualité"))
    if f["retour_arriere"]:
        debut = f"Fenêtres {min(degradee)} à {f['retour_arriere']}" if degradee else f"Fenêtre {f['retour_arriere']}"
        lignes.append((CRITIQUE, debut, "version dégradée en service",
                       "promue à dessein" if f["promotion_forcee"] else ""))
        lignes.append((BON, f"Fin de la fenêtre {f['retour_arriere']}", "retour arrière sans intervention",
                       f"la version {f['retablie']} reprend le service"))
    y += cote + 6.5
    for etat, quand, quoi, detail in lignes:
        if etat == "porte":
            p.trait(6.2, y - 1.7, 6.2, y + 1.7, couleur=p.t["encre"], epaisseur=2.4)
        else:
            p.boite(4.6, y - 1.6, 3.2, 3.2, fond=ETATS[etat], rayon=0.55)
        p.texte(11, y - 1.3, f"{quand} : {quoi}", taille=11, gras=True)
        if detail:
            p.texte(11, y + 2.4, detail, taille=10, couleur=p.t["encre2"])
        y += 9.0
    return p


def figure_2(f, theme):
    """Schéma : les poids publiés, leur empreinte vérifiée, puis les mesures refaites sans entraîner."""
    p = Toile(theme, 75)
    haut = p.entete(etape(2), TITRES_AVANCEES[2], f["lecture"], f["etat"])
    versions = f["versions"]
    fichiers, octets = sum(v["fichiers"] for v in versions), sum(v["octets"] for v in versions)
    cases = [("1", "Les poids entraînés sont publiés à part",
              f"{len(versions)} version{'s' if len(versions) > 1 else ''}, {fichiers} fichiers, "
              f"{nombre(octets / 1e6, 0)} Mo"),
             ("2", "Chaque fichier a son empreinte SHA-256", "un fichier qui ne correspond pas est refusé"),
             ("3", "Les mesures se refont sans entraîner", "et chaque grandeur s'écrit avec une seule précision")]
    y, hauteur = haut + 1, 11.5
    for rang, (numero, titre, detail) in enumerate(cases):
        dernier = rang == len(cases) - 1
        p.boite(5, y, 90, hauteur, fond=p.t["grille"] if not dernier else None,
                contour=ETATS[BON] if dernier else None, epaisseur=2.2)
        p.disque(11.5, y + hauteur / 2, 3.1, fond=ETATS[BON] if dernier else p.bleu)
        p.texte(11.5, y + hauteur / 2 + 0.1, numero, taille=12, gras=True, ha="center", couleur="#ffffff")
        p.texte(18, y + hauteur / 2 - 1.9, titre, taille=11.5, gras=True)
        p.texte(18, y + hauteur / 2 + 2.2, detail, taille=9.8, couleur=p.t["encre2"])
        if not dernier:
            p.fleche(50, y + hauteur + 0.5, 50, y + hauteur + 3.6)
        y += hauteur + 4.1
    return p


def figure_3(f, theme):
    """Les pièces au défaut jamais vu : acceptées par le modèle de départ, puis par la version réentraînée."""
    apres = f["apres"]
    p = Toile(theme, 86 if apres else 62)
    haut = p.entete(etape(3), TITRES_AVANCEES[3], f["lecture"], f["etat"])
    y = haut + 1
    p.texte(5, y, f"Un défaut jamais vu arrive : {f['defaut']}", taille=10.5, couleur=p.t["encre2"])
    y += 6.5
    for titre, (acceptees, total), couleur in (("Modèle de départ", f["avant"], ETATS[CRITIQUE]),
                                               *((("Version réentraînée", apres, ETATS[CRITIQUE]),) if apres else ())):
        p.texte(5, y, titre, taille=11.5, gras=True)
        p.texte(95, y, f"{acceptees} acceptée{'s' if acceptees > 1 else ''} sur {total}", taille=11.5, gras=True,
                ha="right", couleur=couleur if acceptees else ETATS[BON])
        bas = p.unites(5.2, y + 3.6, acceptees, total, couleur, par_ligne=29)
        y = bas + 6.4
    p.disque(6.3, y - 1.6, 1.15, fond=ETATS[CRITIQUE])
    p.texte(9.2, y - 1.6, "pièce défectueuse acceptée", taille=9.8, couleur=p.t["encre2"])
    p.disque(52.3, y - 1.6, 1.0, contour=p.t["retrait"], epaisseur=1.1)
    p.texte(55.2, y - 1.6, "pièce défectueuse rejetée", taille=9.8, couleur=p.t["encre2"])
    moments = [(f"Alerte\nfenêtre {f['alerte']}", f["alerte"]), (f"Demande\nfenêtre {f['demande']}", f["demande"]),
               (f"Réentraînement\nlancé par le cycle", f["reentrainement"]),
               (f"Promotion\navant la fenêtre {f['promotion']}", f["promotion"])]
    moments = [texte for texte, present in moments if present]
    if moments:
        y += 5.5
        largeur = (90 - 3 * (len(moments) - 1)) / len(moments)
        for rang, texte in enumerate(moments):
            x, dernier = 5 + rang * (largeur + 3), rang == len(moments) - 1
            p.boite(x, y, largeur, 10.5, fond=p.t["grille"] if not dernier else None,
                    contour=ETATS[BON] if dernier else None, epaisseur=2.0, rayon=1.1)
            p.texte(x + largeur / 2, y + 5.3, texte, taille=8.4, ha="center", gras=dernier, linespacing=1.35)
            if not dernier:
                p.fleche(x + largeur + 0.4, y + 5.2, x + largeur + 2.7, y + 5.2, epaisseur=1.4)
    return p


def _rangee_branche(p, y, titre, compte, couleur, x=5, largeur=90, par_ligne=18, pas=3.1):
    pleines, total = compte
    p.texte(x, y, titre, taille=10.8)
    p.texte(x + largeur, y, sur(pleines, total), taille=12.5, gras=True, ha="right", couleur=couleur)
    return p.unites(x + 0.2, y + 3.6, pleines, total, couleur, par_ligne=par_ligne, pas=pas) + 5.6


def figure_4(f, theme):
    """Ce que la branche d'anomalies rejette, et où tombe sa zone la plus anormale."""
    p = Toile(theme, 71)
    y = p.entete(etape(4), TITRES_AVANCEES[4], f["lecture"], f["etat"]) + 2
    y = _rangee_branche(p, y, "Passages de la pièce à marque d'encre rejetés", f["interceptes"], ETATS[BON])
    y = _rangee_branche(p, y, "Passages conformes du test rejetés", f["conformes_rejetees"], ETATS[CRITIQUE])
    _rangee_branche(p, y, "Images où la zone la plus anormale touche l'encre", f["sur_l_encre"], p.bleu)
    return p


def figure_6(f, theme):
    """PatchCore puis Dinomaly, côte à côte : les mêmes trois comptes."""
    avant = f["avant"]
    if not avant:
        p = Toile(theme, 71)
        y = p.entete(etape(6), TITRES_AVANCEES[6], f["lecture"], f["etat"]) + 2
        y = _rangee_branche(p, y, "Passages de la pièce à marque d'encre rejetés", f["interceptes"], ETATS[BON])
        y = _rangee_branche(p, y, "Passages conformes du test rejetés", f["conformes_rejetees"], ETATS[CRITIQUE])
        _rangee_branche(p, y, "Images où la zone la plus anormale touche l'encre", f["sur_l_encre"], p.bleu)
        return p
    p = Toile(theme, 88)
    y = p.entete(etape(6), TITRES_AVANCEES[6], f["lecture"], f["etat"]) + 2
    colonnes = ((5, "Étape 4 : PatchCore", avant, False), (53, f"Étape 6 : {f['methode']}", f, True))
    for x, titre, _, actuelle in colonnes:
        p.boite(x - 1.5, y - 3.4, 45, 58.5, fond=None if actuelle else p.t["grille"],
                contour=p.bleu if actuelle else None, epaisseur=2.2, alpha=1 if actuelle else 0.55)
        p.texte(x + 1, y + 0.6, titre, taille=11.5, gras=True, couleur=p.bleu if actuelle else p.t["encre"])
    y += 8
    for titre, cle, couleur in (("Pièce à marque d'encre :\npassages rejetés", "interceptes", ETATS[BON]),
                                ("Pièces conformes du test :\npassages rejetés", "conformes_rejetees", ETATS[CRITIQUE]),
                                ("Zone la plus anormale :\nimages sur l'encre", "sur_l_encre", p.bleu)):
        for x, _, faits, _ in colonnes:
            pleines, total = faits[cle]
            p.texte(x + 1, y + 0.8, titre, taille=8.6, couleur=p.t["encre2"], linespacing=1.3)
            p.texte(x + 41, y + 0.8, sur(pleines, total), taille=12, gras=True, ha="right", couleur=couleur)
            p.unites(x + 1.2, y + 5.6, pleines, total, couleur, par_ligne=18, pas=2.2, rayon=0.85)
        y += 16.4
    return p


def figure_5(f, theme):
    """La latence de la chaîne avec chaque variante, face au budget de cadence."""
    variantes = f["variantes"]
    p = Toile(theme, 33 + 11.5 * len(variantes) + 15)
    haut = p.entete(etape(5), TITRES_AVANCEES[5], f["lecture"], f["etat"])
    x0, largeur = 5, 62
    maximum = max(max(v["p95"] for v in variantes), f["budget"]) * 1.06

    def x(valeur):
        return x0 + largeur * valeur / maximum
    y, bas = haut + 8, haut + 8 + 11.5 * len(variantes) - 3
    xb = x(f["budget"])
    p.trait(xb, y - 6.5, xb, bas + 1, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
    p.texte(xb, y - 8.6, f"budget : {ms(f['budget'])}", taille=9.8, gras=True, ha="center")
    for v in variantes:
        couleur = ETATS[BON] if v["citee"] else p.t["retrait"] if v["reference"] else p.t["axe"]
        if not v["citee"] and not v["reference"]:
            couleur = p.bleu if v["p95"] <= f["budget"] else p.t["axe"]
        p.texte(x0, y - 2.8, v["nom"], taille=10.8, gras=v["citee"])
        p.boite(x0, y, x(v["mediane"]) - x0, 4.2, fond=couleur, rayon=0.7)
        p.trait(x(v["mediane"]), y + 2.1, x(v["p95"]), y + 2.1, couleur=couleur, epaisseur=2.2)
        p.trait(x(v["p95"]), y + 0.4, x(v["p95"]), y + 3.8, couleur=couleur, epaisseur=2.6)
        p.texte(96, y + 2.2, f"{nombre(v['mediane'], 1)} · {nombre(v['p95'], 1)} ms", taille=10.8, gras=v["citee"],
                ha="right")
        y += 11.5
    y += 1.5
    p.boite(x0, y - 1.4, 5.5, 2.8, fond=p.t["retrait"], rayon=0.6)
    p.texte(x0 + 7.5, y, "médiane", taille=9.6, couleur=p.t["encre2"])
    p.trait(x0 + 26, y, x0 + 31, y, couleur=p.t["retrait"], epaisseur=2.2)
    p.trait(x0 + 31, y - 1.4, x0 + 31, y + 1.4, couleur=p.t["retrait"], epaisseur=2.6)
    p.texte(x0 + 33, y, "95e centile", taille=9.6, couleur=p.t["encre2"])
    if f["verdicts"]:
        p.texte(x0, y + 6.2, f"{f['citee']} : le verdict de la référence pour {sur(*f['verdicts'])} passages de test",
                taille=9.8, couleur=p.t["encre2"])
    return p


def figure_7(f, theme):
    """Schéma de la règle, puis ce qu'elle change dans les plis."""
    p = Toile(theme, 93)
    haut = p.entete(etape(7), TITRES_AVANCEES[7], f["lecture"], f["etat"])
    y = haut + 1
    p.boite(5, y, 90, 30, fond=p.t["grille"], alpha=0.6)                                     # le convoyeur
    p.boite(26, y + 6, 30, 18, contour=p.bleu, epaisseur=2.4, rayon=1.0)                     # la boîte de la pièce
    p.texte(41, y + 3.4, "la pièce", taille=9.6, gras=True, ha="center", couleur=p.bleu)
    p.texte(7, y + 27, "le convoyeur", taille=8.6, couleur=p.t["encre2"])
    for cx, cy, etat, texte, ha in ((41, y + 16, BON, "défaut sur la pièce :\nil compte", "center"),
                                    (76, y + 14, None, "détection à côté :\nelle ne compte pas", "center")):
        couleur = ETATS[CRITIQUE] if etat else p.t["encre2"]
        p.boite(cx - 3.2, cy - 5.6, 6.4, 5.2, contour=couleur, epaisseur=2.2, rayon=0.6,
                linestyle="solid" if etat else (0, (2.5, 2)))
        p.texte(cx, cy + 4.2, texte, taille=8.8, ha=ha, linespacing=1.3, gras=bool(etat),
                couleur=p.t["encre"] if etat else p.t["encre2"])
    y += 37
    sans, avec, jugees = f["defectueuses"]
    rejetees_sans, rejetees_avec, conformes = f["conformes_rejetees"]
    p.texte(5, y, f"Dans les {f['plis']} plis officiels", taille=10.5, couleur=p.t["encre2"])
    for titre, avant, apres, total, bon in (("Pièces défectueuses interceptées", sans, avec, jugees, avec >= sans),
                                            ("Passages conformes rejetés", rejetees_sans, rejetees_avec, conformes,
                                             rejetees_avec <= rejetees_sans)):
        y += 8.2
        p.texte(5, y, titre, taille=11)
        p.texte(95, y, f"{avant}  →  {apres} sur {total}", taille=12.5, gras=True, ha="right",
                couleur=ETATS[BON] if bon else ETATS[CRITIQUE])
        p.texte(5, y + 3.7, "sans la règle, puis avec elle", taille=9, couleur=p.t["encre2"])
    return p


def figure_8(f, theme):
    """Le score du passage conforme rejeté, avec la boîte puis avec le seul contour de la pièce, face au seuil."""
    p = Toile(theme, 70)
    haut = p.entete(etape(8), TITRES_AVANCEES[8], f["lecture"], f["etat"])
    bas, haut_ = min(f["seuil"], f["score"]) - 0.08, max(f["score_boite"], f["seuil"]) + 0.05
    x0, largeur, y = 7, 86, haut + 17

    def x(valeur):
        return x0 + largeur * (valeur - bas) / (haut_ - bas)
    xs = x(f["seuil"])
    p.rectangle(xs, y - 9, x0 + largeur - xs, 18, ETATS[CRITIQUE], alpha=0.13)
    p.trait(x0, y, x0 + largeur, y, couleur=p.t["axe"], epaisseur=1.6)
    p.trait(xs, y - 11, xs, y + 9, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
    p.texte(xs, y - 13.6, f"seuil : {score(f['seuil'])}", taille=10, gras=True, ha="center")
    p.texte(xs - 2, y + 12.5, "accepté", taille=9.8, ha="right", couleur=p.t["encre2"])
    p.texte(xs + 2, y + 12.5, "rejeté", taille=9.8, couleur=ETATS[CRITIQUE], gras=True)
    xb, xc = x(f["score_boite"]), x(f["score"])
    p.fleche(xb - 2.2, y, xc + 2.4, y, couleur=p.t["encre"], epaisseur=2.0)
    p.disque(xb, y, 1.9, fond=p.t["retrait"], zorder=3)
    p.disque(xc, y, 2.1, fond=ETATS[CRITIQUE if f["rejete"] else BON], zorder=3)
    p.texte(xb, y - 5.2, f"avec la boîte\n{score(f['score_boite'])}", taille=9.8, ha="center", linespacing=1.3,
            couleur=p.t["encre2"])
    p.texte(xc + 1.5, y + 5.4, f"avec le contour\n{score(f['score'])}", taille=10, ha="left", linespacing=1.3, gras=True)
    p.texte(5, y + 21.5, "Le passage conforme rejeté : son score baisse, mais "
            + ("reste au-dessus du seuil" if f["rejete"] else "passe sous le seuil"), taille=9.8, couleur=p.t["encre2"])
    return p


def figure_9(f, theme):
    """Version 1 puis version 2 de la chaîne : les mêmes comptes, côte à côte, et les moteurs exportés."""
    p = Toile(theme, 88)
    y = p.entete(etape(9), TITRES_AVANCEES[9], f["lecture"], f["etat"]) + 2
    for titre, (v1, v2, total), couleur in (("Pièces conformes acceptées, sur le test", f["conformes"], ETATS[BON]),
                                            ("Pièces défectueuses interceptées, sur le test", f["defectueuses"],
                                             ETATS[BON])):
        p.texte(5, y, titre, taille=11, gras=True)
        for rang, (nom, valeur) in enumerate((("version 1", v1), ("version 2", v2))):
            yy = y + 5.2 + rang * 4.6
            p.texte(5, yy, nom, taille=9.8, couleur=p.t["encre2"] if rang == 0 else p.t["encre"], gras=rang == 1)
            pas = min(3.0, 54 / total)
            p.unites(24, yy - min(1.15, pas * 0.38), valeur, total, couleur if rang else p.t["retrait"], pas=pas,
                     rayon=min(1.15, pas * 0.38))
            p.texte(95, yy, sur(valeur, total), taille=11.5, gras=rang == 1, ha="right",
                    couleur=p.t["encre2"] if rang == 0 else p.t["encre"])
        y += 18.5
    suivent, variantes = f["moteurs"]
    p.texte(5, y, "Moteurs exportés qui rétablissent le passage conforme", taille=11, gras=True)
    p.unites(5.2, y + 3.8, suivent, variantes, ETATS[BON if suivent == variantes else ATTENTION], pas=3.4, rayon=1.3)
    p.texte(95, y + 5, sur(suivent, variantes), taille=11.5, gras=True, ha="right")
    p.texte(5, y + 13.5, f"{nombre(f['jugements'])} jugements comparés partout où le dépôt rend un verdict : "
            + ("aucune pièce perdue" if not f["perdues"] else f"{f['perdues']} perdue(s)"), taille=9.6,
            couleur=p.t["encre2"])
    return p


def figure_10(f, theme):
    """La médiane et le 95e centile de chaque répétition, machine ordinaire et machine dédiée, face au budget."""
    p = Toile(theme, 78)
    haut = p.entete(etape(10), TITRES_AVANCEES[10], f["lecture"], f["etat"])
    valeurs = [x for chiffre in ("mediane", "p95") for etat in (ORDINAIRE, DEDIE) for x in f[chiffre][etat]]
    bas, haut_ = min(valeurs) - 1.2, max(max(valeurs), f["budget"]) + 1.0
    x0, largeur, y = 30, 64, haut + 9

    def x(valeur):
        return x0 + largeur * (valeur - bas) / (haut_ - bas)
    xb = x(f["budget"])
    p.trait(xb, y - 5, xb, y + 33, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
    p.texte(xb, y - 7.4, f"budget : {ms(f['budget'])}", taille=9.8, gras=True, ha="right")
    for chiffre, titre in (("mediane", "Médiane"), ("p95", "95e centile")):
        p.texte(5, y + 0.2, titre, taille=11, gras=True)
        for etat, nom, couleur in ((ORDINAIRE, "machine ordinaire", p.bleu), (DEDIE, "machine dédiée", p.orange)):
            p.trait(x0, y + 4.6, x0 + largeur, y + 4.6, couleur=p.t["grille"], epaisseur=1.0)
            p.texte(5, y + 4.6, nom, taille=9.2, couleur=p.t["encre2"])
            for valeur in f[chiffre][etat]:
                p.disque(x(valeur), y + 4.6, 1.25, fond=couleur, alpha=0.72, zorder=3)
            y += 5.6
        y += 6.4
    y -= 2.5
    for valeur in range(int(bas) + 1, int(haut_) + 1, 2):
        p.trait(x(valeur), y - 1, x(valeur), y, couleur=p.t["axe"])
        p.texte(x(valeur), y + 2.4, str(valeur), taille=8.8, ha="center", couleur=p.t["encre2"])
    p.texte(x0 + largeur, y + 6.2, "millisecondes par image", taille=8.8, ha="right", couleur=p.t["encre2"])
    p.texte(5, y + 11.5, f"Budget tenu à {sur(*f['budget_tenu'])} répétitions, avec {f['nom']}", taille=9.8,
            couleur=p.t["encre2"])
    return p


def figure_11(f, theme):
    """Trois images livrées au même instant : ce que chacune attend selon son rang de service."""
    rangs = f["rangs"]
    p = Toile(theme, 50 + 12.5 * len(rangs) + (8 if f["decalee_p95"] else 0))
    haut = p.entete(etape(11), TITRES_AVANCEES[11], f["lecture"], f["etat"])
    x0, largeur, y = 5, 72, haut + 10      # les totaux s'alignent à droite, hors des deux repères en pointillé
    maximum, calcul = max(f["periode"], max(f["max"])) * 1.03, mean(f["calcul"])

    def x(valeur):
        return x0 + largeur * valeur / maximum
    bas = y + 12.5 * len(rangs) - 2
    fond = {"facecolor": p.t["fond"], "edgecolor": "none", "pad": 1.6}
    for valeur, texte, ha in ((f["budget"], f"budget : {ms(f['budget'])}", "center"),
                              (f["periode"], f"image suivante : {ms(f['periode'])}", "right")):
        p.trait(x(valeur), y - 5, x(valeur), bas, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
        p.texte(x(valeur) + (0.8 if ha == "right" else 0), y - 7.4, texte, taille=9.4, gras=True, ha=ha)
    for rang, valeurs in rangs.items():
        total = mean(valeurs)
        p.texte(x0, y - 2.9, RANGS_DE_SERVICE.get(rang, f"Image de rang {rang}"), taille=10.6, gras=True, bbox=fond)
        attente = max(total - calcul, 0)
        if attente > 0.3:
            p.boite(x0, y, x(attente) - x0, 4.6, fond=p.t["retrait"], rayon=0.7, alpha=0.75)
        p.boite(x(attente), y, x(total) - x(attente), 4.6, fond=p.bleu, rayon=0.7)
        p.texte(96, y + 2.4, _flux_plage(valeurs), taille=10.4, gras=True, ha="right")
        y += 12.5
    y = bas + 4.5
    p.boite(x0, y - 1.4, 5.5, 2.8, fond=p.t["retrait"], rayon=0.6, alpha=0.75)
    p.texte(x0 + 7.5, y, "attente dans la file", taille=9.4, couleur=p.t["encre2"])
    p.boite(x0 + 44, y - 1.4, 5.5, 2.8, fond=p.bleu, rayon=0.6)
    p.texte(x0 + 51.5, y, "calcul de la chaîne", taille=9.4, couleur=p.t["encre2"])
    p.texte(x0, y + 6.4, f"Total à la médiane, {f['repetitions']} répétitions; 95e centile : {_flux_plage(f['p95'])}; "
            + ("aucune image perdue" if not f["perdues"] else f"{f['perdues']} images perdues"), taille=9.2,
            couleur=p.t["encre2"])
    if f["decalee_p95"]:
        p.texte(x0, y + 11.6, f"Contrôle simulé, caméras décalées : {_flux_plage(f['decalee_p95'])} au 95e centile",
                taille=9.2, couleur=p.t["encre2"])
    return p


def figure_12(f, theme):
    """La chaîne avec moins de pixels à côté de sa référence, face au budget."""
    lue, reference = f["lue"], f["reference"]
    lignes = [(f"Chaîne publiée : étape 1 à {reference['tailles']['etape1']} px", reference, False),
              (f"Étape 1 à {lue['tailles']['etape1']} px, étape 2 inchangée", lue, True)]
    p = Toile(theme, 33 + 12 * len(lignes) + (22 if f["flux_p95"] else 14))
    haut = p.entete(etape(12), TITRES_AVANCEES[12], f["lecture"], f["etat"])
    x0, largeur = 5, 62
    maximum = max(max(reference["p95"]), max(lue["p95"]), f["budget"]) * 1.06

    def x(valeur):
        return x0 + largeur * valeur / maximum
    y, bas = haut + 8, haut + 8 + 12 * len(lignes) - 3
    xb = x(f["budget"])
    p.trait(xb, y - 6.5, xb, bas + 1, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
    p.texte(xb, y - 8.6, f"budget : {ms(f['budget'])}", taille=9.8, gras=True, ha="center")
    for titre, chaine, nouvelle in lignes:
        couleur = (ETATS[BON] if f["plus_rapide"] else p.bleu) if nouvelle else p.t["retrait"]
        mediane, p95 = mean(chaine["mediane"]), mean(chaine["p95"])
        p.texte(x0, y - 2.8, titre, taille=10.6, gras=nouvelle)
        p.boite(x0, y, x(mediane) - x0, 4.2, fond=couleur, rayon=0.7)
        p.trait(x(mediane), y + 2.1, x(p95), y + 2.1, couleur=couleur, epaisseur=2.2)
        p.trait(x(p95), y + 0.4, x(p95), y + 3.8, couleur=couleur, epaisseur=2.6)
        p.texte(96, y + 0.6, _flux_plage(chaine["mediane"]), taille=10, gras=nouvelle, ha="right")
        p.texte(96, y + 4.4, _flux_plage(chaine["p95"]), taille=9.2, ha="right", couleur=p.t["encre2"])
        y += 12
    y += 1.5
    p.boite(x0, y - 1.4, 5.5, 2.8, fond=p.t["retrait"], rayon=0.6)
    p.texte(x0 + 7.5, y, "médiane", taille=9.6, couleur=p.t["encre2"])
    p.trait(x0 + 26, y, x0 + 31, y, couleur=p.t["retrait"], epaisseur=2.2)
    p.trait(x0 + 31, y - 1.4, x0 + 31, y + 1.4, couleur=p.t["retrait"], epaisseur=2.6)
    p.texte(x0 + 33, y, "95e centile", taille=9.6, couleur=p.t["encre2"])
    memes = all(v == f["passages"] for v in lue["verdicts_identiques"])
    p.texte(x0, y + 6.2, f"{f['repetitions']} répétitions, {f['nom']} : "
            + (f"les {f['passages']} verdicts de la référence à chacune" if memes else
               "les verdicts de la référence ne sont pas tous rendus"), taille=9.6, couleur=p.t["encre2"])
    if f["flux_p95"]:
        p.texte(x0, y + 11.6, f"Les trois caméras ensemble, 95e centile du total : {_flux_plage(f['flux_p95'])}",
                taille=9.6, couleur=p.t["encre2"])
    return p


def figure_13(f, theme):
    """Dans les plis : ce que la chaîne à 320 px intercepte et accepte, à côté de la chaîne à 640 px."""
    p = Toile(theme, 85)
    haut = p.entete(etape(13), TITRES_AVANCEES[13], f["lecture"], f["etat"])
    grande, petite = f["tailles"]["reference"], f["tailles"]["lue"]
    y, cote = haut + 1, 22
    petit = cote * petite["etape2"] / grande["etape2"]                       # les deux recadrages, à l'échelle
    p.boite(6, y, cote, cote, contour=p.t["retrait"], epaisseur=2.2, rayon=0.8)
    p.texte(6 + cote / 2, y + cote / 2, f"{grande['etape2']} px", taille=11, gras=True, ha="center")
    p.fleche(6 + cote + 2.5, y + cote / 2, 6 + cote + 8, y + cote / 2)
    p.boite(38, y + (cote - petit) / 2, petit, petit, contour=p.bleu, epaisseur=2.4, rayon=0.6)
    p.texte(38 + petit / 2, y + cote / 2, f"{petite['etape2']} px", taille=9.2, gras=True, ha="center", couleur=p.bleu)
    p.texte(54, y + 5.5, "Recadrage de l'étape 2, à l'échelle", taille=9.6, couleur=p.t["encre2"])
    p.texte(54, y + 11, f"{round((grande['etape2'] / petite['etape2']) ** 2)} fois moins de pixels", taille=12.5, gras=True)
    p.texte(54, y + 16.5, f"étape 1 : de {grande['etape1']} à {petite['etape1']} px aussi", taille=9.6,
            couleur=p.t["encre2"])
    y += cote + 7.5
    p.texte(5, y, f"Dans les {f['plis']} plis officiels : d'autres modèles jugent, sans rien réentraîner", taille=10.5,
            couleur=p.t["encre2"])
    jugees, conformes = f["defectueuses"][2], f["conformes"][2]
    for titre, (avant, apres, total), compte, perdues, autres, mots in (
            ("Passages défectueux interceptés", f["defectueuses"],
             f"{f['passages_defectueux']} passages, jugés {jugees} fois en tout", f["defectueuses_perdues"],
             f["defectueuses_gagnees"], ("perdue", "gagnée")),
            ("Passages conformes acceptés", f["conformes"], f"{conformes} passages, chacun jugé dans un pli",
             f["conformes_perdues"], f["conformes_retablies"], ("perdu", "rétabli"))):
        y += 8.6
        p.texte(5, y, titre, taille=11)
        p.texte(95, y, f"{avant}  →  {apres} sur {total}", taille=12.5, gras=True, ha="right",
                couleur=ETATS[CRITIQUE] if perdues else ETATS[BON])
        p.texte(5, y + 3.8, f"{compte}; à {grande['etape2']} px, puis à {petite['etape2']} px", taille=9,
                couleur=p.t["encre2"])
        p.texte(95, y + 3.8, ", ".join(f"{n} {mot}{'s' if n > 1 else ''}" for n, mot in zip((perdues, autres), mots)),
                taille=9, ha="right", couleur=p.t["encre2"])
    return p


def figure_14(f, theme):
    """Les découpages réunis : ce que la chaîne à 320 px intercepte et accepte, sans réentraînement puis avec son
    étape 2 réentraînée, à côté de la chaîne à 640 px."""
    p = Toile(theme, 109)
    haut = p.entete(etape(14), TITRES_AVANCEES[14], f["lecture"], f["etat"])
    grande, petite = f["taille_reference"], f["taille"]
    y, cote = haut + 1, 20
    petit = cote * petite / grande                                           # les deux recadrages, à l'échelle
    p.boite(6, y, cote, cote, contour=p.t["retrait"], epaisseur=2.2, rayon=0.8)
    p.texte(6 + cote / 2, y + cote / 2, f"{grande} px", taille=11, gras=True, ha="center")
    p.fleche(6 + cote + 2.5, y + cote / 2, 6 + cote + 8, y + cote / 2)
    p.boite(36, y + (cote - petit) / 2, petit, petit, contour=p.bleu, epaisseur=2.4, rayon=0.6)
    p.texte(36 + petit / 2, y + cote / 2, f"{petite} px", taille=9.2, gras=True, ha="center", couleur=p.bleu)
    p.texte(51, y + 4.5, "Images d'entraînement de l'étape 2", taille=9.6, couleur=p.t["encre2"])
    p.texte(51, y + 10, "Réentraînée à sa taille", taille=12.5, gras=True)
    p.texte(51, y + 15.5, "même recette, même graine", taille=9.6, couleur=p.t["encre2"])
    y += cote + 7
    p.texte(5, y, f"Dans {f['decoupages']} découpages : les {f['plis']} plis officiels et le découpage principal",
            taille=10.5, couleur=p.t["encre2"])
    chaines = [(f"à {grande} px, la référence", "reference"), (f"à {petite} px, sans réentraînement", "sans"),
               (f"à {petite} px, étape 2 réentraînée", "reentrainee")]
    for titre, cle, passages, total, feminin in (
            ("Passages défectueux interceptés", "defectueuses", f["passages_defectueux"], f["defectueuses_jugees"], True),
            ("Passages conformes acceptés", "conformes", f["passages_conformes"], f["conformes_jugees"], False)):
        y += 8.8
        p.texte(5, y, titre, taille=11, gras=True)
        p.texte(95, y, f"{passages} passages, jugés {total} fois en tout", taille=9, ha="right", couleur=p.t["encre2"])
        for libelle, qui in chaines:
            comptes = f[qui]
            if not comptes:                        # la chaîne non réentraînée n'a pas été jugée partout : pas de ligne
                continue
            y += 5.4
            lue = qui == "reentrainee"
            p.texte(7, y, libelle, taille=10, gras=lue)
            p.texte(70, y, f"{comptes[cle]} sur {total}", taille=11.5 if lue else 10.5, gras=lue, ha="right")
            if qui != "reference":
                perdues = comptes[f"{cle}_perdues"]
                p.texte(95, y, _reentraine_perdues(perdues, feminin), taille=9.6, gras=lue, ha="right",
                        couleur=ETATS[CRITIQUE] if perdues else ETATS[BON])
    return p


def figure_15(f, theme):
    """Le total d'une image, de sa livraison au résultat : une image à la fois, puis les images d'un instant en un seul
    appel, face au budget."""
    seule, lots = f["une_a_la_fois"], f["en_un_appel"]
    lignes = [("Une image à la fois", seule, False),
              (f"Les {f['lot_max']} images d'un instant en un seul appel", lots, True)]
    complets = lots["complets_p95"] and seule["complets_p95"]
    p = Toile(theme, 33 + 12 * len(lignes) + (22 if complets else 16))
    haut = p.entete(etape(15), TITRES_AVANCEES[15], f["lecture"], f["etat"])
    x0, largeur = 5, 62
    maximum = max(max(seule["p95"]), max(lots["p95"]), f["budget"]) * 1.06

    def x(valeur):
        return x0 + largeur * valeur / maximum
    y = haut + 8
    xb = x(f["budget"])
    p.trait(xb, y - 6.5, xb, y - 4.8, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
    p.texte(xb, y - 8.6, f"budget : {ms(f['budget'])}", taille=9.8, gras=True, ha="center")
    for titre, traitement, nouveau in lignes:
        # le trait du budget s'interrompt devant le titre de chaque ligne
        p.trait(xb, y - 1.1, xb, y + 5.6, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
        # vert seulement si le 95e centile est plus court et que le flux est suivi
        couleur = (ETATS[BON] if f["plus_court"] and f["etat"] != CRITIQUE else p.bleu) if nouveau else p.t["retrait"]
        mediane, p95 = mean(traitement["mediane"]), mean(traitement["p95"])
        p.texte(x0, y - 2.8, titre, taille=10.6, gras=nouveau)
        p.boite(x0, y, x(mediane) - x0, 4.2, fond=couleur, rayon=0.7)
        p.trait(x(mediane), y + 2.1, x(p95), y + 2.1, couleur=couleur, epaisseur=2.2)
        p.trait(x(p95), y + 0.4, x(p95), y + 3.8, couleur=couleur, epaisseur=2.6)
        p.texte(96, y + 0.6, _flux_plage(traitement["mediane"]), taille=9.2, ha="right", couleur=p.t["encre2"])
        p.texte(96, y + 4.4, _flux_plage(traitement["p95"]), taille=10, gras=nouveau, ha="right")
        y += 12
    y += 1.5
    p.boite(x0, y - 1.4, 5.5, 2.8, fond=p.t["retrait"], rayon=0.6)
    p.texte(x0 + 7.5, y, "médiane", taille=9.6, couleur=p.t["encre2"])
    p.trait(x0 + 26, y, x0 + 31, y, couleur=p.t["retrait"], epaisseur=2.2)
    p.trait(x0 + 31, y - 1.4, x0 + 31, y + 1.4, couleur=p.t["retrait"], epaisseur=2.6)
    p.texte(x0 + 33, y, "95e centile, là où le budget se lit", taille=9.6, couleur=p.t["encre2"])
    p.texte(x0, y + 6.2, f"{f['repetitions']} répétitions, {f['nom']}, les trois caméras ensemble; "
            + ("aucune image perdue" if not f["perdues"] else f"{f['perdues']} images perdues"), taille=9.6,
            couleur=p.t["encre2"])
    if complets:
        p.texte(x0, y + 11.6, f"Instants à {f['lot_max']} images, 95e centile : {_flux_plage(lots['complets_p95'])} "
                f"contre {_flux_plage(seule['complets_p95'])}", taille=9.6, couleur=p.t["encre2"])
    return p


def _figure_plusieurs(numero, f, theme, dessous=None):
    """Le total d'une image, de sa livraison au résultat : la référence, puis chaque traitement de l'étape, face au
    budget (étapes 16 à 20). `dessous` : (hauteur, fonction) pour l'étape qui dessine autre chose sous la figure; la
    fonction reçoit la toile et l'ordonnée où commencer."""
    reference, traitements = f["reference"], f["traitements"]
    lignes = [(reference["titre"], reference, None), *((t["titre"], t, t) for t in traitements)]
    complets = reference["complets_p95"] and all(t["complets_p95"] for t in traitements)
    p = Toile(theme, 33 + 15.5 * len(lignes) + (27 if complets else 16) + (dessous[0] if dessous else 0))
    haut = p.entete(etape(numero), TITRES_AVANCEES[numero], f["lecture"], f["etat"])
    x0, largeur = 5, 62
    maximum = max(max(reference["p95"]), *(max(t["p95"]) for t in traitements), f["budget"]) * 1.06

    def x(valeur):
        return x0 + largeur * valeur / maximum
    y = haut + 8
    xb = x(f["budget"])
    p.trait(xb, y - 6.5, xb, y - 4.8, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
    p.texte(xb, y - 8.6, f"budget : {ms(f['budget'])}", taille=9.8, gras=True, ha="center")
    for titre, traitement, lu in lignes:
        # le trait du budget s'interrompt devant le titre de chaque ligne
        p.trait(xb, y - 1.1, xb, y + 5.6, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
        # vert seulement si le 95e centile est plus court et que le flux est suivi; rouge si le flux n'est pas suivi
        if lu is None:
            couleur = p.t["retrait"]
        elif lu["memes_verdicts"] < f["repetitions"] or lu["perdues"]:
            couleur = ETATS[CRITIQUE]
        else:
            couleur = ETATS[BON] if lu["plus_court"] and lu["etat"] != CRITIQUE else p.bleu
        mediane, p95 = mean(traitement["mediane"]), mean(traitement["p95"])
        p.texte(x0, y - 2.8, titre, taille=10.6, gras=lu is not None)
        p.boite(x0, y, x(mediane) - x0, 4.2, fond=couleur, rayon=0.7)
        p.trait(x(mediane), y + 2.1, x(p95), y + 2.1, couleur=couleur, epaisseur=2.2)
        p.trait(x(p95), y + 0.4, x(p95), y + 3.8, couleur=couleur, epaisseur=2.6)
        p.texte(96, y + 0.6, _flux_plage(traitement["mediane"]), taille=9.2, ha="right", couleur=p.t["encre2"])
        p.texte(96, y + 4.4, _flux_plage(traitement["p95"]), taille=10, gras=lu is not None, ha="right")
        # la lecture de chaque traitement sous sa barre, sur une ligne à elle : à la suite du titre, elle dépassait
        if lu is None:
            p.texte(x0, y + 7.3, "la référence", taille=9.6, couleur=p.t["encre2"])
        else:
            p.texte(x0, y + 7.3, lu["lecture"], taille=9.6, gras=True)
        y += 15.5
    y += 1.5
    p.boite(x0, y - 1.4, 5.5, 2.8, fond=p.t["retrait"], rayon=0.6)
    p.texte(x0 + 7.5, y, "médiane", taille=9.6, couleur=p.t["encre2"])
    p.trait(x0 + 26, y, x0 + 31, y, couleur=p.t["retrait"], epaisseur=2.2)
    p.trait(x0 + 31, y - 1.4, x0 + 31, y + 1.4, couleur=p.t["retrait"], epaisseur=2.6)
    p.texte(x0 + 33, y, "95e centile, là où le budget se lit", taille=9.6, couleur=p.t["encre2"])
    perdues = reference["perdues"] + sum(t["perdues"] for t in traitements)
    p.texte(x0, y + 6.2, f"{f['repetitions']} répétitions, {f['nom']}, les trois caméras ensemble; "
            + ("aucune image perdue" if not perdues else f"{perdues} images perdues"), taille=9.6, couleur=p.t["encre2"])
    if complets:
        p.texte(x0, y + 11.6, f"Instants à {f['cameras']} images, 95e centile, dans le même ordre :", taille=9.6,
                couleur=p.t["encre2"])
        p.texte(x0, y + 16.4, "; ".join(_flux_plage(t["complets_p95"]) for t in (reference, *traitements)),
                taille=9.6, couleur=p.t["encre2"])
    if dessous:
        dessous[1](p, y + (22.5 if complets else 12))
    return p


def figure_16(f, theme):
    """Une image à la fois, puis chacun des deux modèles exportés pour trois images, face au budget."""
    return _figure_plusieurs(16, f, theme)


def figure_17(f, theme):
    """Une seule copie du moteur, puis une copie par caméra, dans trois fils et dans trois processus (étape 17)."""
    return _figure_plusieurs(17, f, theme)


def figure_18(f, theme):
    """Une copie du moteur par caméra : la chaîne à 640 px, puis l'étape 1 à 320 px (étape 18)."""
    return _figure_plusieurs(18, f, theme)


PARTS_DE_LA_FIGURE = (("moteur", "appels au moteur"), ("autour", "autour des appels"), ("remise", "remise"))


def figure_19(f, theme):
    """Une copie du moteur par caméra, le rejeu décodant pendant le calcul puis après, face au budget; dessous, le
    calcul d'une image avec une seule copie puis avec trois, part par part (étape 19)."""
    parts = f.get("parts")
    if not parts:
        return _figure_plusieurs(19, f, theme)
    lignes = (("Une seule copie du moteur", "une_copie"), ("Trois copies, décodage pendant le calcul", "reference"),
              ("Trois copies, décodage après le calcul", "decale"))

    def dessiner(p, y):
        x0, largeur = 5, 62
        couleurs = dict(zip((cle for cle, _ in PARTS_DE_LA_FIGURE), (p.bleu, p.orange, p.t["retrait"])))
        maximum = max(max(parts[cle]["calcul"]) for _, cle in lignes) * 1.06
        p.trait(x0, y - 2.2, 95, y - 2.2, couleur=p.t["retrait"], epaisseur=1)
        p.texte(x0, y + 1.6, "Le calcul d'une image, part par part", taille=11.5, gras=True)
        p.texte(x0, y + 6, f"médianes aux instants à {f['cameras']} images, hors de la grille", taille=9.6,
                couleur=p.t["encre2"])
        y += 13.5
        for titre, cle in lignes:
            p.texte(x0, y - 2.8, titre, taille=10.6)
            x = x0
            for part, _ in PARTS_DE_LA_FIGURE:
                tranche = largeur * max(mean(parts[cle][part]), 0) / maximum
                if tranche > 0.05:
                    p.rectangle(x, y, tranche, 4.2, couleurs[part])
                x += tranche
            p.texte(96, y + 2.1, _flux_plage(parts[cle]["calcul"]), taille=10, ha="right")
            y += 11.5
        x = x0
        for part, nom in PARTS_DE_LA_FIGURE:
            p.rectangle(x, y - 1.4, 4, 2.8, couleurs[part])
            p.texte(x + 5.5, y, nom, taille=9.6, couleur=p.t["encre2"])
            x += 32 if part == "moteur" else 33
        ajoute = parts["allongement"]
        p.texte(x0, y + 6.5, "Ce que trois copies ajoutent, dans le même ordre :", taille=9.6, couleur=p.t["encre2"])
        p.texte(x0, y + 11, "; ".join(_parts_ecart(ajoute[part]) for part, _ in PARTS_DE_LA_FIGURE), taille=9.6,
                couleur=p.t["encre2"])
    return _figure_plusieurs(19, f, theme, (13.5 + 11.5 * len(lignes) + 17, dessiner))


def figure_20(f, theme):
    """Une copie du moteur par caméra, le recadrage calculé sur un fil puis sur plusieurs, face au budget; dessous, le
    calcul d'une image dans les deux cas, avec la part du recadrage (étape 20)."""
    parts = f.get("parts")
    if not parts:
        return _figure_plusieurs(20, f, theme)
    lignes = (("Recadrage sur un fil", "reference"), ("Recadrage sur plusieurs fils", "fils"))
    tranches = (("moteur", "appels au moteur"), ("recadrage", "recadrage"), (None, "reste du calcul"))

    def dessiner(p, y):
        x0, largeur = 5, 62
        couleurs = dict(zip((cle for cle, _ in tranches), (p.bleu, p.orange, p.t["retrait"])))
        maximum = max(max(parts[cle]["calcul"]) for _, cle in lignes) * 1.06
        p.trait(x0, y - 2.2, 95, y - 2.2, couleur=p.t["retrait"], epaisseur=1)
        p.texte(x0, y + 1.6, "Le calcul d'une image, et la part du recadrage", taille=11.5, gras=True)
        p.texte(x0, y + 6, f"médianes aux instants à {f['cameras']} images, hors de la grille", taille=9.6,
                couleur=p.t["encre2"])
        y += 13.5
        for titre, cle in lignes:
            p.texte(x0, y - 2.8, titre, taille=10.6)
            moyennes = {part: mean(parts[cle][part]) for part in ("calcul", "moteur", "recadrage")}
            # le reste : ce que le calcul compte en dehors des appels au moteur et du recadrage
            moyennes[None] = moyennes["calcul"] - moyennes["moteur"] - moyennes["recadrage"]
            x = x0
            for part, _ in tranches:
                tranche = largeur * max(moyennes[part], 0) / maximum
                if tranche > 0.05:
                    p.rectangle(x, y, tranche, 4.2, couleurs[part])
                x += tranche
            p.texte(96, y + 2.1, _flux_plage(parts[cle]["calcul"]), taille=10, ha="right")
            y += 11.5
        x = x0
        for part, nom in tranches:
            p.rectangle(x, y - 1.4, 4, 2.8, couleurs[part])
            p.texte(x + 5.5, y, nom, taille=9.6, couleur=p.t["encre2"])
            x += 32 if part == "moteur" else 24
        retire = parts["retire"]
        p.texte(x0, y + 6.5, "Ce que plusieurs fils changent au recadrage, puis au calcul :", taille=9.6,
                couleur=p.t["encre2"])
        p.texte(x0, y + 11, "; ".join(_parts_ecart([-valeur for valeur in retire[part]]) for part in ("recadrage", "calcul")),
                taille=9.6, couleur=p.t["encre2"])
    return _figure_plusieurs(20, f, theme, (13.5 + 11.5 * len(lignes) + 17, dessiner))


def figure_21(f, theme):
    """Dans chacun des plis officiels, le total d'une image avec la chaîne publiée puis avec le traitement proposé, face
    au budget, et la lecture de chaque pli (étape 21)."""
    plis, titres, ensemble = f["plis"], f["titres"], f["ensemble"]
    p = Toile(theme, 33 + 23.5 * len(plis) + 25)
    haut = p.entete(etape(21), TITRES_AVANCEES[21], f["lecture"], f["etat"])
    x0, largeur = 5, 62
    maximum = max(*(max(pli[cle]["p95"]) for pli in plis for cle in ("reference", "traitement")), f["budget"]) * 1.06

    def x(valeur):
        return x0 + largeur * valeur / maximum
    y = haut + 8
    xb = x(f["budget"])
    p.trait(xb, y - 6.5, xb, y - 4.8, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
    p.texte(xb, y - 8.6, f"budget : {ms(f['budget'])}", taille=9.8, gras=True, ha="center")
    for pli in plis:
        # la couleur du traitement proposé est celle de la lecture du pli; la chaîne publiée reste en retrait
        couleurs = {"reference": p.t["retrait"], "traitement": p.couleur(pli["etat"])}
        p.texte(x0, y - 2.8, f"{pli['pli'][0].upper()}{pli['pli'][1:]}, {pli['passages']} passages", taille=10.6, gras=True)
        p.texte(96, y - 2.8, pli["lecture"], taille=9.6, gras=True, ha="right")
        for rang, cle in enumerate(("reference", "traitement")):
            yb = y + 6.6 * rang
            p.trait(xb, yb - 0.9, xb, yb + 5.1, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
            mediane, p95 = mean(pli[cle]["mediane"]), mean(pli[cle]["p95"])
            p.boite(x0, yb, x(mediane) - x0, 4.2, fond=couleurs[cle], rayon=0.7)
            p.trait(x(mediane), yb + 2.1, x(p95), yb + 2.1, couleur=couleurs[cle], epaisseur=2.2)
            p.trait(x(p95), yb + 0.4, x(p95), yb + 3.8, couleur=couleurs[cle], epaisseur=2.6)
            p.texte(96, yb + 2.1, _flux_plage(pli[cle]["p95"]), taille=10, gras=cle == "traitement", ha="right")
        y += 23.5
    y -= 3.5
    p.boite(x0, y - 1.4, 5.5, 2.8, fond=p.t["retrait"], rayon=0.6)
    p.texte(x0 + 7.5, y, titres["reference"][0].lower() + titres["reference"][1:], taille=9.6, couleur=p.t["encre2"])
    p.boite(x0, y + 3.4, 5.5, 2.8, fond=p.couleur(f["etat"]), rayon=0.6)
    p.texte(x0 + 7.5, y + 4.8, titres["traitement"][0].lower() + titres["traitement"][1:], taille=9.6, couleur=p.t["encre2"])
    p.texte(x0, y + 10.2, "Barre : médiane; trait : 95e centile, là où le budget se lit, écrit à droite", taille=9.6,
            couleur=p.t["encre2"])
    perdues = ensemble["perdues"]
    p.texte(x0, y + 15, f"{f['repetitions']} répétitions par pli, {f['nom']}, les trois caméras ensemble", taille=9.6,
            couleur=p.t["encre2"])
    p.texte(x0, y + 19.8, f"Verdicts attendus : {sur(ensemble['memes_verdicts'], ensemble['passages'])} passages; "
            + ("aucune image perdue" if not perdues else f"{perdues} images perdues"), taille=9.6, couleur=p.t["encre2"])
    return p


def figure_22(f, theme):
    """Avec le rejeu fixé, le total d'une image pour le point de départ, la chaîne publiée avec Core ML et le traitement,
    puis la latence de l'inspection en direct lancée avec le traitement, face au budget (étape 22)."""
    traitements, controle = f["traitements"], f["controle"]
    p = Toile(theme, 33 + 12.5 * (len(traitements) + 1) + 19)
    haut = p.entete(etape(22), TITRES_AVANCEES[22], f["lecture"], f["etat"])
    x0, largeur = 5, 62
    maximum = max(*(max(t["p95"]) for t in traitements), controle["p95"], f["budget"]) * 1.06

    def x(valeur):
        return x0 + largeur * valeur / maximum
    y = haut + 8
    xb = x(f["budget"])
    p.trait(xb, y - 6.5, xb, y - 4.8, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
    p.texte(xb, y - 8.6, f"budget : {ms(f['budget'])}", taille=9.8, gras=True, ha="center")
    # la couleur du traitement est celle de la lecture; les deux références restent en retrait; la commande a la sienne
    lignes = [(t["titre"], mean(t["mediane"]), mean(t["p95"]), _flux_plage(t["p95"]),
               p.couleur(f["etat"]) if t["lu"] else p.t["retrait"], t["lu"]) for t in traitements]
    lignes.append(("L'inspection en direct lancée avec le traitement", controle["mediane"], controle["p95"],
                   ms(controle["p95"]), p.couleur(controle["etat"]), True))
    for titre, mediane, p95, ecrit, couleur, gras in lignes:
        p.texte(x0, y - 2.8, titre, taille=10.6, gras=gras)
        p.trait(xb, y - 0.9, xb, y + 5.1, couleur=p.t["encre"], epaisseur=1.6, linestyle=(0, (4, 3)))
        p.boite(x0, y, x(mediane) - x0, 4.2, fond=couleur, rayon=0.7)
        p.trait(x(mediane), y + 2.1, x(p95), y + 2.1, couleur=couleur, epaisseur=2.2)
        p.trait(x(p95), y + 0.4, x(p95), y + 3.8, couleur=couleur, epaisseur=2.6)
        p.texte(96, y + 2.1, ecrit, taille=10, gras=gras, ha="right")
        y += 12.5
    y -= 1.5
    p.texte(x0, y, "Barre : médiane; trait : 95e centile, là où le budget se lit, écrit à droite", taille=9.6,
            couleur=p.t["encre2"])
    p.texte(x0, y + 4.8, f"{f['repetitions']} répétitions, {f['passages']} passages de test, les trois caméras ensemble, "
            "rejeu fixé", taille=9.6, couleur=p.t["encre2"])
    p.texte(x0, y + 9.6, "L'inspection en direct : une seule exécution, "
            f"{sur(controle['memes_verdicts'], controle['passages'])} verdicts attendus", taille=9.6, couleur=p.t["encre2"])
    perdues = f["perdues"]
    p.texte(x0, y + 14.4, f"Verdicts attendus dans les répétitions : {sur(f['memes_verdicts'], f['attendus'])} passages; "
            + ("aucune image perdue" if not perdues else f"{perdues} images perdues"), taille=9.6, couleur=p.t["encre2"])
    return p


FIGURES = {"bilan": figure_bilan, "etape1": figure_1, "etape2": figure_2, "etape3": figure_3, "etape4": figure_4,
           "etape5": figure_5, "etape6": figure_6, "etape7": figure_7, "etape8": figure_8, "etape9": figure_9,
           "etape10": figure_10, "etape11": figure_11, "etape12": figure_12, "etape13": figure_13,
           "etape14": figure_14, "etape15": figure_15, "etape16": figure_16, "etape17": figure_17,
           "etape18": figure_18, "etape19": figure_19, "etape20": figure_20, "etape21": figure_21,
           "etape22": figure_22}


def tracer(mesures, sortie):
    """Trace chaque figure dont les mesures existent, dans les deux thèmes, et écrit l'index. Renvoie l'index."""
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    faits = faits_des_avancees(mesures)
    fichiers = {nom: [FIGURES[nom](f, theme).enregistrer(sortie, nom, theme) for theme in THEMES]
                for nom, f in faits.items()}
    index = {"decoupage": mesures.decoupage, "fichiers": fichiers, "figures": faits}
    (sortie / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")
    return index


def animer_les_films(sortie):
    """L'animation de chaque film noté dans la fiche, à côté de lui : mêmes images, une sur quelques-unes, réduites.
    Renvoie [(fichier de l'animation, ce que `ecrire_animation` en dit)]. Un film sans fichier vidéo est sauté."""
    import imageio.v2 as imageio
    from inspection.dessin import ecrire_animation, images_de_video
    from scripts.generer_medias import POIDS_MAX_ANIMATION_MO, QUALITES_ANIMATION
    sortie, faites = Path(sortie), []
    fiche = sortie / FICHE_FILMS
    for film in (json.loads(fiche.read_text()) if fiche.exists() else {}).get("films", []):
        video = sortie / film["fichier"]
        if not video.exists():
            print(f"  {film['fichier']} : fichier absent, pas d'animation")
            continue
        with imageio.get_reader(str(video), format="ffmpeg") as lecteur:
            ips = lecteur.get_meta_data()["fps"]
        pas = max(1, round(ips / IPS_FILM))
        images = ((image, 1000 * pas / ips) for image in images_de_video(video, pas))
        animation = video.with_suffix(".webp")
        faite = ecrire_animation(images, animation, largeur=LARGEUR_FILM, qualites=QUALITES_ANIMATION,
                                 poids_max_mo=POIDS_MAX_ANIMATION_MO)
        print(f"  {animation.name} : {faite['images']} images, {faite['duree_s']} s, "
              f"{animation.stat().st_size / 1e6:.2f} Mo (qualité {faite['qualite']})")
        faites.append((animation.name, faite))
    return faites


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--resultats", default=str(RESULTATS), help="dossier des fichiers de mesures")
    ap.add_argument("--sortie", default=str(MEDIAS / DOSSIER_AVANCEES))
    ap.add_argument("--films", action="store_true", help="écrire l'animation de chaque film d'étape, pas les figures")
    a = ap.parse_args()
    if a.films:
        print(f"{len(animer_les_films(a.sortie))} animations -> {a.sortie}")
        return
    index = tracer(Mesures(a.decoupage, resultats=a.resultats), a.sortie)
    print(f"{sum(len(f) for f in index['fichiers'].values())} images -> {a.sortie}")
    manquent = [nom for nom in FIGURES if nom not in index["figures"]]
    if manquent:
        print("  sans mesures, donc sans figure : " + ", ".join(manquent))


if __name__ == "__main__":
    main()
