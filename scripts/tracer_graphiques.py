"""Trace les graphiques du README à partir des fichiers de mesures (resultats/). Aucun GPU, aucune donnée brute.

  python scripts/tracer_graphiques.py

Chaque graphique existe en deux versions, fond clair et fond sombre (suffixe _sombre), pour suivre le thème de
GitHub. Un graphique dont les mesures manquent n'est pas tracé (il n'y a jamais de valeur inventée).
Règles de dessin : une couleur = un rôle (série ou état), toujours doublée d'un texte; barres fines, grille
discrète, un seul axe par graphique; nombres à la française (virgule décimale).
Écrit docs/medias/graphiques/*.png et index.json (quel fichier de mesures alimente quel graphique).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, JEU_ETAPE2, MEDIAS, RESULTATS, fichier_decoupage  # noqa: E402
from inspection.conveyorad import LIBELLES_CONDITION, LIBELLES_DEFAUT  # noqa: E402
from inspection.passage import NOK, NON_CONCLUANT, OK  # noqa: E402

# Palette vérifiée (écarts de couleur pour les daltoniens, contraste) dans les deux thèmes.
THEMES = {
    "clair": {"fond": "#ffffff", "encre": "#191919", "encre2": "#666666", "grille": "#e7e7e7", "axe": "#c2c2c2",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600"], "retrait": "#c2c2c2"},
    "sombre": {"fond": "#191919", "encre": "#efefef", "encre2": "#9c9c9c", "grille": "#303030", "axe": "#474747",
               "series": ["#338ced", "#e76624", "#00a888", "#d28e05"], "retrait": "#5c5c5c"},
}
ETATS = {"bon": "#0aac23", "attention": "#fbb315", "critique": "#dc3c3d"}      # états : mêmes teintes dans les 2 thèmes
ENCRE_SUR = {"bon": "#ffffff", "attention": "#0b0b0b", "critique": "#ffffff"}
LARGEUR, PPP = 9.0, 200
NOMS_SUIVEURS = {"iou": "IoU maison", "iou_mouvement": "IoU + mouvement", "bytetrack": "ByteTrack",
                 "aucun": "sans suivi"}


def fr(x, chiffres=1):
    """Nombre à la française; les entiers restent des entiers."""
    if isinstance(x, int) or float(x).is_integer():
        return str(int(x))
    return f"{x:.{chiffres}f}".replace(".", ",")


def lire(chemin):
    return json.loads(chemin.read_text()) if chemin.exists() else None


class Planche:
    """Une figure dans un thème. En-tête commun aligné à gauche (titre, sous-titre, légende), axes discrets.
    haut_po et bas_po : marges en pouces, pour que l'en-tête garde la même taille quelle que soit la hauteur."""

    def __init__(self, theme, hauteur, lignes=1, colonnes=1, gauche=0.30, droite=0.96, haut_po=1.25, bas_po=0.62,
                 **grille):
        self.t, self.h = THEMES[theme], hauteur
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False})
        self.fig, axes = plt.subplots(lignes, colonnes, figsize=(LARGEUR, hauteur), dpi=PPP, squeeze=False,
                                      gridspec_kw=grille)
        self.fig.patch.set_facecolor(self.t["fond"])
        self.fig.subplots_adjust(left=gauche, right=droite, top=1 - haut_po / hauteur, bottom=bas_po / hauteur)
        self.axes = [ax for ligne in axes for ax in ligne]
        for ax in self.axes:
            ax.set_facecolor(self.t["fond"])
            for cote in ("top", "right", "left"):
                ax.spines[cote].set_visible(False)
            ax.spines["bottom"].set_color(self.t["axe"])
            ax.tick_params(colors=self.t["encre2"], length=0, labelsize=9)
            ax.grid(axis="x", color=self.t["grille"], linewidth=0.6)
            ax.set_axisbelow(True)

    def titre(self, texte, sous_titre=None):
        self.fig.text(0.02, 1 - 0.13 / self.h, texte, fontsize=13, fontweight="bold", color=self.t["encre"], va="top")
        if sous_titre:
            self.fig.text(0.02, 1 - 0.47 / self.h, sous_titre, fontsize=9.5, color=self.t["encre2"], va="top")

    def legende(self, elements):
        self.fig.legend(handles=elements, loc="upper left", bbox_to_anchor=(0.012, 1 - 0.72 / self.h),
                        ncols=len(elements), frameon=False, fontsize=9, labelcolor=self.t["encre2"],
                        handlelength=1.2, columnspacing=1.6)

    def etiquettes_de_fin(self, ax, x, fins, ecart):
        """Étiquettes au bout des lignes : [(valeur, texte)]. Les lignes qui finissent au même point partagent
        une étiquette; les étiquettes trop proches sont écartées et reliées par un filet."""
        groupes = {}
        for valeur, texte in fins:
            groupes.setdefault(round(valeur, 6), []).append(texte)
        places, dernier = [], None
        for valeur in sorted(groupes):
            y = valeur if dernier is None else max(valeur, dernier + ecart * (1 + 0.5 * (len(groupes[valeur]) > 2)))
            places.append((valeur, y, groupes[valeur]))
            dernier = y
        (x0, x1), largeur = ax.get_xlim(), ax.get_xlim()[1] - ax.get_xlim()[0]
        for valeur, y, textes in places:
            texte = ", ".join(textes) if len(textes) < 3 else ",\n".join((", ".join(textes[:2]), ", ".join(textes[2:])))
            ax.plot([x + largeur * 0.015, x + largeur * 0.045], [valeur, y], color=self.t["axe"], linewidth=0.8,
                    clip_on=False)
            ax.text(x + largeur * 0.055, y, texte, fontsize=8.5, color=self.t["encre"], va="center", clip_on=False)
        return max(y for _, y, _ in places)

    def pastille(self, couleur, libelle):
        return Patch(facecolor=couleur, edgecolor="none", label=libelle)

    def trait(self, couleur, libelle, **options):
        return Line2D([0], [0], color=couleur, linewidth=2, label=libelle, **options)

    def unites(self, ax):
        """Unités de données par pixel (x, y) : sert à arrondir le bout des barres sans le déformer."""
        self.fig.canvas.draw()
        boite = ax.get_window_extent()
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        return (x1 - x0) / boite.width, abs(y1 - y0) / boite.height

    def barre(self, ax, y, segments, epaisseur_pt=13, etiquettes=True):
        """Barre horizontale posée sur l'axe de gauche : segments [(valeur, couleur, encre du nombre)].
        Bout arrondi côté donnée, pied droit; un filet de la couleur du fond sépare les segments."""
        ux, uy = self.unites(ax)
        px = PPP / 72
        h = epaisseur_pt * px * uy
        total = sum(v for v, _, _ in segments)
        if total <= 0:
            return 0
        rayon = 3 * px * ux
        gabarit = FancyBboxPatch((-2 * rayon, y - h / 2), total + 2 * rayon, h, transform=ax.transData,
                                 boxstyle=f"round,pad=0,rounding_size={rayon}", mutation_aspect=uy / ux)
        x = 0
        for valeur, couleur, encre in segments:
            if valeur <= 0:
                continue
            rect = Rectangle((x, y - h / 2), valeur, h, facecolor=couleur, edgecolor=self.t["fond"], linewidth=1.2)
            ax.add_patch(rect)
            rect.set_clip_path(gabarit)
            if etiquettes and encre and valeur / ux > 22 * px:           # le nombre n'entre que s'il a la place
                ax.text(x + valeur / 2, y, fr(valeur), ha="center", va="center", fontsize=8.5, color=encre,
                        fontweight="bold")
            x += valeur
        return total

    def enregistrer(self, dossier, nom, theme):
        fichier = dossier / f"{nom}{'_sombre' if theme == 'sombre' else ''}.png"
        self.fig.savefig(fichier, dpi=PPP, facecolor=self.t["fond"])
        plt.close(self.fig)
        return fichier.name


# ------------------------------------------------------------------ les graphiques

def lignes_verdicts(table, libelles, ordre=None):
    """{nom: comptes} -> [(libellé, bons, non concluants, mauvais, total)] (pièces défectueuses et conformes)."""
    lignes = []
    for nom in ordre or sorted(table):
        c = table[nom]
        bons = c["nok_detectees"] + c["ok_acceptees"]
        indecis = c["nok_non_concluantes"] + c["ok_non_concluantes"]
        mauvais = c["nok_acceptees"] + c["ok_rejetees"]
        lignes.append((libelles.get(nom, nom), bons, indecis, mauvais, c["nok"] + c["ok"]))
    return lignes


def graphique_verdicts(e, nouveaux, theme, dossier):
    types = e["test_par_type_de_defaut"]
    t = e["test"]["matrice_confusion"]
    lib = {nom: LIBELLES_DEFAUT.get(nom, nom) + ("\n(jamais vue à l'entraînement)" if nom in nouveaux else "")
           for nom in types}
    haut = lignes_verdicts(types, lib, sorted(types, key=lambda n: (n in nouveaux, n)))
    haut.append(("pièces conformes", t[OK][OK], t[OK][NON_CONCLUANT], t[OK][NOK], e["test"]["ok"]))
    bas = lignes_verdicts(e["test_par_condition"], {k: v.split(" (")[0] for k, v in LIBELLES_CONDITION.items()},
                          sorted(e["test_par_condition"], key=lambda n: (n != "nominal", n)))
    p = Planche(theme, 5.7, lignes=2, haut_po=1.45, bas_po=0.55, hspace=0.50, height_ratios=[len(haut), len(bas)])
    p.titre(f"Verdicts sur les {e['test']['passages']} passages de test",
            f"Seuil {fr(e['seuil']['seuil'], 2)} choisi sur la validation seulement. "
            "Chaque passage = une pièce vue par 3 caméras.")
    maxi = max(ligne[4] for ligne in haut + bas)
    for ax, lignes, titre in ((p.axes[0], haut, "Par type de défaut"), (p.axes[1], bas, "Par condition de prise de vue")):
        ax.set_xlim(0, maxi * 1.22)
        ax.set_ylim(len(lignes) - 0.4, -0.6)
        ax.set_yticks(range(len(lignes)), [ligne[0] for ligne in lignes], color=p.t["encre"], fontsize=9.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_title(titre, loc="left", fontsize=10, color=p.t["encre2"], pad=7, x=-0.42)
        for y, (_, bons, indecis, mauvais, total) in enumerate(lignes):
            p.barre(ax, y, [(bons, ETATS["bon"], ENCRE_SUR["bon"]), (indecis, ETATS["attention"], ENCRE_SUR["attention"]),
                            (mauvais, ETATS["critique"], ENCRE_SUR["critique"])])
            ax.text(total + maxi * 0.015, y, f"{bons} sur {total}", va="center", fontsize=9, color=p.t["encre"])
    p.axes[1].set_xlabel("nombre de passages", color=p.t["encre2"], fontsize=9)
    p.legende([p.pastille(ETATS["bon"], "bon verdict"), p.pastille(ETATS["attention"], "non concluant (contrôle manuel)"),
               p.pastille(ETATS["critique"], "mauvais verdict")])
    p.axes[0].tick_params(labelbottom=False)
    return p.enregistrer(dossier, "verdicts", theme)


def graphique_scores(e, nouveaux, theme, dossier):
    seuil = e["seuil"]["seuil"]
    groupes = {}
    for ligne in e["passages_test"]:
        cle = "+".join(ligne["types_defaut"]) if ligne["verite"] == NOK else "conforme"
        groupes.setdefault(cle, []).append(ligne)
    ordre = sorted((k for k in groupes if k != "conforme"), key=lambda n: (n in nouveaux, n)) + ["conforme"]
    p = Planche(theme, 4.2, haut_po=1.45)
    ax = p.axes[0]
    p.titre("Score de chaque pièce du test, comparé au seuil",
            "Score d'une pièce = celui de sa caméra la plus suspecte; par caméra, moyenne des 3 images les plus suspectes.")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(len(ordre) - 0.45, -0.6)
    ax.set_yticks(range(len(ordre)), [
        (LIBELLES_DEFAUT.get(k, k) + ("\n(jamais vue à l'entraînement)" if k in nouveaux else "")
         if k != "conforme" else "pièces conformes") + f"\n{len(groupes[k])} passages" for k in ordre],
        color=p.t["encre"], fontsize=9)
    sans_score = 0
    for y, cle in enumerate(ordre):
        vus = {}
        for ligne in sorted(groupes[cle], key=lambda x: (x["score"] is None, x["score"])):
            if ligne["score"] is None:
                sans_score += 1
                continue
            attendu = NOK if ligne["verite"] == NOK else OK
            couleur = (p.t["series"][0] if ligne["verdict"] == attendu else
                       ETATS["attention"] if ligne["verdict"] == NON_CONCLUANT else ETATS["critique"])
            case = round(ligne["score"] / 0.025)                # les points trop proches s'empilent au lieu de se cacher
            rang = vus[case] = vus.get(case, -1) + 1
            decalage = ((rang + 1) // 2) * 0.17 * (1 if rang % 2 else -1)
            ax.plot(ligne["score"], y + decalage, "o", markersize=7.5, color=couleur, markeredgecolor=p.t["fond"],
                    markeredgewidth=1.4, zorder=3)
    ax.axvline(seuil, color=p.t["encre"], linewidth=1.2, zorder=2)
    ax.text(seuil, -0.68, f"seuil {fr(seuil, 2)}", ha="center", va="bottom", fontsize=9, color=p.t["encre"])
    ax.text(seuil - 0.015, len(ordre) - 0.5, "← accepté", ha="right", va="bottom", fontsize=8.5, color=p.t["encre2"])
    ax.text(seuil + 0.015, len(ordre) - 0.5, "rejeté →", ha="left", va="bottom", fontsize=8.5, color=p.t["encre2"])
    ax.set_xlabel("score de la pièce (0 = rien de suspect, 1 = défaut certain)", color=p.t["encre2"], fontsize=9)
    ax.xaxis.set_major_formatter(lambda v, _: fr(v, 1))
    point = dict(marker="o", linestyle="none", markersize=7.5, markeredgecolor=p.t["fond"], markeredgewidth=1.4)
    elements = [Line2D([0], [0], color=p.t["series"][0], label="verdict correct", **point),
                Line2D([0], [0], color=ETATS["critique"], label="erreur", **point)]
    if sans_score:
        elements.append(Line2D([0], [0], color="none", label=f"{sans_score} passage(s) sans score : non concluant"))
    p.legende(elements)
    return p.enregistrer(dossier, "scores", theme)


def graphique_seuil(e, theme, dossier):
    courbe, seuil = e["courbe_seuil_test"], e["seuil"]["seuil"]
    p = Planche(theme, 3.6, gauche=0.07, droite=0.80)
    ax = p.axes[0]
    p.titre("Ce que coûterait un autre seuil (test)",
            "Le seuil a été fixé sur la validation, sans regarder cette courbe : elle sert seulement à juger le choix.")
    xs = [c["seuil"] for c in courbe]
    for cle, libelle, couleur in (("nok_acceptees", "pièces défectueuses\nacceptées", p.t["series"][0]),
                                  ("ok_rejetees", "bonnes pièces\nrejetées", p.t["series"][1])):
        ys = [c[cle] for c in courbe]
        ax.step(xs, ys, where="post", color=couleur, linewidth=2, solid_joinstyle="round", label=libelle.replace("\n", " "))
        ax.text(1.02, ys[-1], libelle, color=p.t["encre"], fontsize=9, va="center", ha="left")
    ax.grid(axis="y", color=p.t["grille"], linewidth=0.6)
    ax.grid(axis="x", visible=False)
    ax.axvline(seuil, color=p.t["encre"], linewidth=1.2)
    maxi = max(max(c["nok_acceptees"], c["ok_rejetees"]) for c in courbe)
    ax.set_ylim(-0.5, maxi * 1.18 + 0.5)
    ax.set_xlim(0, 1)
    ax.text(seuil + 0.012, maxi * 1.12 + 0.3, f"seuil retenu {fr(seuil, 2)}", fontsize=9, color=p.t["encre"], va="center")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.xaxis.set_major_formatter(lambda v, _: fr(v, 1))
    ax.set_xlabel("seuil sur le score de la pièce", color=p.t["encre2"], fontsize=9)
    ax.set_ylabel("passages", color=p.t["encre2"], fontsize=9)
    p.legende([p.trait(p.t["series"][0], "pièces défectueuses acceptées"), p.trait(p.t["series"][1], "bonnes pièces rejetées")])
    return p.enregistrer(dossier, "seuil", theme)


def graphique_cameras(ablations, theme, dossier):
    variantes = [v for v in ablations["groupes"]["cameras"] if not v.get("a_mesurer")]
    p = Planche(theme, 4.0, gauche=0.19)
    ax = p.axes[0]
    total = variantes[0]["nok"]
    p.titre("Ce que rapporte chaque caméra",
            f"Pièces défectueuses détectées sur {total} (test), seuil rechoisi sur la validation pour chaque combinaison.")
    ax.set_xlim(0, total * 1.12)
    ax.set_ylim(len(variantes) - 0.4, -0.6)
    noms = [v["variante"].replace("camera_", "").split(" + ") for v in variantes]
    ax.set_yticks(range(len(variantes)), [("caméras " if len(n) > 1 else "caméra ") + " + ".join(n) for n in noms],
                  color=p.t["encre"], fontsize=9.5)
    for y, v in enumerate(variantes):
        couleur = p.t["series"][0] if v["reference"] else p.t["retrait"]
        p.barre(ax, y, [(v["nok_detectees"], couleur, None)])
        suite = f"{v['nok_detectees']} sur {v['nok']}"
        if v["ok_rejetees"] or v["nok_non_concluantes"] + v["ok_non_concluantes"]:
            suite += f" · {v['ok_rejetees']} bonne(s) rejetée(s), {v['nok_non_concluantes'] + v['ok_non_concluantes']} non concl."
        ax.text(v["nok_detectees"] + total * 0.012, y, suite, va="center", fontsize=9, color=p.t["encre"])
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("pièces défectueuses détectées", color=p.t["encre2"], fontsize=9)
    p.legende([p.pastille(p.t["series"][0], "chaîne retenue (3 caméras)"), p.pastille(p.t["retrait"], "sous-ensembles")])
    return p.enregistrer(dossier, "cameras", theme)


def graphique_suiveurs(suiveurs, theme, dossier):
    cadence = suiveurs["cadence"]
    pas = sorted(cadence, key=int)
    noms = list(cadence[pas[0]])
    p = Planche(theme, 3.9, colonnes=2, gauche=0.06, droite=0.76, haut_po=1.50, wspace=0.85)
    vues = cadence[pas[0]][noms[0]]["suivi"]["vues"]
    p.titre("Épreuve de cadence : jusqu'où chaque suiveur tient-il?",
            "On ne garde qu'une image sur N (convoyeur N fois plus rapide). Mêmes détections pour tous les suiveurs.")
    for ax, cle, titre in ((p.axes[0], "pieces_trouvees", f"Pièces suivies (sur {vues} vues)"),
                           (p.axes[1], "id_en_trop", "Identifiants en trop")):
        fins = []
        for i, nom in enumerate(noms):
            ys = [cadence[n][nom]["suivi"][cle] for n in pas]
            ax.plot(range(len(pas)), ys, color=p.t["series"][i], linewidth=2, marker="o", markersize=6.5,
                    markeredgecolor=p.t["fond"], markeredgewidth=1.4, solid_joinstyle="round", zorder=3 + i)
            fins.append((ys[-1], NOMS_SUIVEURS.get(nom, nom)))
        ax.set_xlim(-0.2, len(pas) - 0.8)
        bas, haut = ax.get_ylim()
        sommet = p.etiquettes_de_fin(ax, len(pas) - 1, fins, (haut - bas) * 0.16)
        ax.set_ylim(bas, max(haut, sommet))
        ax.set_xticks(range(len(pas)), [fr(cadence[n][noms[0]]["images_par_seconde"], 2).rstrip("0").rstrip(",")
                                        if isinstance(cadence[n][noms[0]]["images_par_seconde"], float)
                                        and not cadence[n][noms[0]]["images_par_seconde"].is_integer()
                                        else fr(cadence[n][noms[0]]["images_par_seconde"]) for n in pas])
        ax.grid(axis="y", color=p.t["grille"], linewidth=0.6)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
        ax.set_title(titre, loc="left", fontsize=10, color=p.t["encre2"], pad=8)
        ax.set_xlabel("images par seconde gardées (15 = cadence réelle)", color=p.t["encre2"], fontsize=8.5)
    p.legende([p.trait(p.t["series"][i], NOMS_SUIVEURS.get(nom, nom), marker="o", markersize=5) for i, nom in enumerate(noms)])
    return p.enregistrer(dossier, "suiveurs", theme)


def graphique_latence(mesures, budget, theme, dossier):
    """mesures : [(« moteur · matériel », {etape1, recadrage, etape2, chaine_sans_lecture})], du plus rapide au
    plus lent. Le libellé est écrit sur deux lignes : le moteur, puis le matériel en plus discret."""
    # la marge de gauche suit le plus long nom de matériel, pour qu'aucun libellé ne sorte de la figure
    plus_long = max(len(nom.partition(" · ")[2]) for nom, _ in mesures)
    p = Planche(theme, 2.15 + 0.50 * len(mesures), gauche=max(0.27, 0.0075 * plus_long), haut_po=1.45)
    ax = p.axes[0]
    p.titre("Latence de la chaîne par image, lot de 1",
            f"Médiane de chaque étape; le trait marque le 95e centile. Budget : {fr(budget)} ms (3 caméras à 15 images/s).")
    maxi = max(max(m["chaine_sans_lecture"]["p95"] for _, m in mesures), budget)
    ax.set_xlim(0, maxi * 1.25)
    ax.set_ylim(len(mesures) - 0.4, -0.6)
    ax.set_yticks([])
    for y, (nom, m) in enumerate(mesures):
        moteur, _, materiel = nom.partition(" · ")
        ax.text(-0.015, y - 0.03, moteur, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=9,
                color=p.t["encre"])
        ax.text(-0.015, y + 0.05, materiel, transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=8,
                color=p.t["encre2"])
        total = p.barre(ax, y, [(m[cle]["mediane"], p.t["series"][i], None)
                                for i, cle in enumerate(("etape1", "recadrage", "etape2"))])
        p95 = m["chaine_sans_lecture"]["p95"]
        ax.plot([p95, p95], [y - 0.26, y + 0.26], color=p.t["encre"], linewidth=1.6, solid_capstyle="round")
        ax.text(max(total, p95) + maxi * 0.015, y, f"{fr(m['chaine_sans_lecture']['mediane'])} ms", va="center",
                fontsize=9, color=p.t["encre"],              # sur un fond plein : le trait du budget ne barre pas le nombre
                bbox={"facecolor": p.t["fond"], "edgecolor": "none", "pad": 1.5})
    ax.axvline(budget, color=ETATS["critique"], linewidth=1.2)
    ax.text(budget, -0.66, f"budget {fr(budget)} ms", ha="center", va="bottom", fontsize=8.5, color=p.t["encre"])
    ax.set_xlabel("millisecondes par image", color=p.t["encre2"], fontsize=9)
    p.legende([p.pastille(p.t["series"][0], "étape 1 : la pièce"), p.pastille(p.t["series"][1], "recadrage"),
               p.pastille(p.t["series"][2], "étape 2 : le défaut"), p.trait(p.t["encre"], "95e centile")])
    return p.enregistrer(dossier, "latence", theme)


def epoque_gardee(lignes):
    """L'époque dont Ultralytics garde les poids : celle du meilleur mAP50-95 sur la validation (la première en cas
    d'égalité). Rend son rang dans les lignes du CSV."""
    return max(range(len(lignes)), key=lambda i: (float(lignes[i]["metrics/mAP50-95(B)"]), -i))


def graphique_entrainement(courbes, theme, dossier):
    """courbes : [(titre, [lignes du CSV d'Ultralytics], mesures de validation des poids gardés ou None)].
    Le point de chaque courbe marque l'époque dont les poids sont gardés, et les nombres écrits sont ceux du tableau
    de l'entraînement (entrainement_*.json), avec la même précision : jamais ceux de la dernière époque."""
    p = Planche(theme, 3.9, colonnes=len(courbes), gauche=0.06, droite=0.97, haut_po=1.70, wspace=0.22)
    p.titre("Apprentissage des deux détecteurs YOLO26n",
            "Mesuré à chaque époque sur la validation. Le point marque l'époque dont les poids sont gardés.")
    for ax, (titre, lignes, validation) in zip(p.axes, courbes):
        xs, gardee = [int(float(x["epoch"])) for x in lignes], epoque_gardee(lignes)
        ecrits = []
        for i, (colonne, cle, libelle) in enumerate((("metrics/mAP50(B)", "map50", "mAP50"),
                                                     ("metrics/mAP50-95(B)", "map50_95", "mAP50-95"))):
            ys = [float(x[colonne]) for x in lignes]
            ax.plot(xs, ys, color=p.t["series"][i], linewidth=2, solid_joinstyle="round")
            ax.plot(xs[gardee], ys[gardee], "o", markersize=6.5, color=p.t["series"][i], markeredgecolor=p.t["fond"],
                    markeredgewidth=1.4, clip_on=False, zorder=4)
            ecrits.append(f"{libelle} {fr(float((validation or {}).get(cle, ys[gardee])), 3)}")
        ax.axvline(xs[gardee], color=p.t["axe"], linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
        ax.set_ylim(0, 1.04)
        ax.set_xlim(1, max(xs))
        ax.grid(axis="y", color=p.t["grille"], linewidth=0.6)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(lambda v, _: fr(v, 1))
        ax.set_title(titre, loc="left", fontsize=10, color=p.t["encre2"], pad=24)
        ax.text(0, 1.045, f"Poids gardés, époque {xs[gardee]} : " + " · ".join(ecrits), transform=ax.transAxes,
                fontsize=9, color=p.t["encre"], va="bottom")
        ax.set_xlabel("époque", color=p.t["encre2"], fontsize=9)
    p.legende([p.trait(p.t["series"][0], "mAP50"), p.trait(p.t["series"][1], "mAP50-95")])
    return p.enregistrer(dossier, "entrainement", theme)


def mesures_de_latence(dossier):
    """Toutes les latences disponibles : PyTorch sur cette machine, puis chaque moteur du banc de quantification
    (ONNX Runtime, TensorRT, Core ML) s'il a tourné. Un essai rapide du banc (`--limite`) n'est pas tracé."""
    mesures, materiels = [], set()
    for fichier in sorted(dossier.glob("latence_*.json")):
        r = json.loads(fichier.read_text())
        mesures.append((f"PyTorch FP32 · {r['appareil']}", r["latence_ms"], fichier.name))
        materiels.add(r["appareil"])
    for moteur, nom in (("onnxruntime", "ONNX Runtime"), ("tensorrt", "TensorRT"), ("coreml", "Core ML")):
        banc = lire(dossier / f"{moteur}.json")
        if (banc or {}).get("limite_vues"):
            continue
        for cle, v in (banc or {}).get("variantes", {}).items():
            reference = cle.startswith("pytorch_")
            materiel = banc.get("materiel_de_la_reference", banc["materiel"]) if reference else banc["materiel"]
            if not v.get("latence") or (reference and materiel in materiels):
                continue                               # la latence PyTorch de ce matériel est déjà tracée
            libelle = f"PyTorch FP32 · {materiel}" if reference else \
                f"{nom} {cle.rsplit('_', 1)[-1].upper()} · {materiel}"
            mesures.append((libelle, v["latence"], f"{moteur}.json"))
    return sorted(mesures, key=lambda m: m[1]["chaine_sans_lecture"]["mediane"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--sortie", default=str(MEDIAS / "graphiques"))
    a = ap.parse_args()
    source, sortie = RESULTATS / a.decoupage, Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    nouveaux = json.loads(fichier_decoupage(a.decoupage).read_text()).get("novel_defect_classes_in_test", [])
    e, ablations, suiveurs = lire(source / "evaluation.json"), lire(source / "ablations.json"), lire(source / "suiveurs.json")
    latences = mesures_de_latence(source) if source.exists() else []
    courbes = []
    for jeu, titre in (("etape1", "Étape 1 : la pièce"), (JEU_ETAPE2, "Étape 2 : le défaut et son type")):
        fichier = source / "courbes" / f"{jeu}.csv"
        if fichier.exists():
            with open(fichier, newline="") as f:
                courbes.append((titre, [{k.strip(): v for k, v in ligne.items()} for ligne in csv.DictReader(f)],
                                (lire(source / f"entrainement_{jeu}.json") or {}).get("validation")))
    index = []
    for theme in THEMES:
        faits = []
        if e:
            faits += [(graphique_verdicts(e, nouveaux, theme, sortie), "evaluation.json"),
                      (graphique_scores(e, nouveaux, theme, sortie), "evaluation.json"),
                      (graphique_seuil(e, theme, sortie), "evaluation.json")]
        if ablations:
            faits.append((graphique_cameras(ablations, theme, sortie), "ablations.json"))
        if suiveurs:
            faits.append((graphique_suiveurs(suiveurs, theme, sortie), "suiveurs.json"))
        if latences:
            from inspection.evaluation import BUDGET_MS
            faits.append((graphique_latence([(nom, m) for nom, m, _ in latences], BUDGET_MS, theme, sortie),
                          sorted({f for _, _, f in latences})))
        if courbes:
            faits.append((graphique_entrainement(courbes, theme, sortie), ["courbes/*.csv", "entrainement_*.json"]))
        index += [{"fichier": f, "theme": theme, "source": s} for f, s in faits]
    (sortie / "index.json").write_text(json.dumps({"decoupage": a.decoupage, "graphiques": index}, indent=1,
                                                  ensure_ascii=False))
    print(f"{len(index)} images -> {sortie}")
    for manque, nom in ((e, "evaluation.json"), (ablations, "ablations.json"), (suiveurs, "suiveurs.json"),
                        (latences, "latence_*.json"), (courbes, "courbes/*.csv")):
        if not manque:
            print(f"  pas de {nom} : graphique correspondant non tracé")


if __name__ == "__main__":
    main()
