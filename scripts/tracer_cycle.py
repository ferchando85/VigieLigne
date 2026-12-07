"""Trace le scénario du cycle MLOps et écrit son tableau de bord, à partir des fichiers de mesures.

  python scripts/tracer_cycle.py

  python scripts/tracer_cycle.py --scenario reentrainement    # le graphique fixe du second scénario

Lit resultats/<découpage>/cycle/scenario.json et fenetres.json (écrits par scripts/cycle_mlops.py). Aucun GPU,
aucune donnée brute. Écrit dans docs/medias/cycle/ :
  - scenario.png et scenario_sombre.png : le scénario entier, fenêtre par fenêtre (fond clair et fond sombre);
  - scenario.gif et scenario_sombre.gif : le même graphique qui se remplit fenêtre après fenêtre, avec ce que le
    système décide à chaque pas;
  - scenario.mp4 et son affiche scenario.jpg : la même animation, qu'on peut mettre en pause;
  - tableau_de_bord.html : tableau de bord statique en un seul fichier (données, styles et script inclus, aucun
    appel réseau) : mesures par fenêtre, seuils, promotions et retours arrière, journal des évènements;
  - index.json : quel fichier de mesures alimente quel média.
Second scénario (--scenario reentrainement) : lit resultats/<découpage>/cycle_reentrainement/ et n'écrit, dans
docs/medias/cycle_reentrainement/, que scenario.png, scenario_sombre.png et index.json.
Mêmes règles de dessin que scripts/tracer_graphiques.py : une couleur = un rôle, toujours doublée d'un texte ou
d'une position; un seul axe par graphique; nombres à la française. Rien n'est tracé si les mesures manquent.
"""
import argparse
import itertools
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, MEDIAS, RESULTATS  # noqa: E402
from inspection.cycle import (AVANT_LA_FENETRE, DOSSIER_CYCLE, FICHIERS, LIBELLES_EVENEMENT, LIBELLES_VERSION,  # noqa: E402
                              REENTRAINEMENT, SCENARIOS, avant_la_fenetre, charger_reglages, dossier_du_scenario)
from inspection.derive import ALARME, AVERTISSEMENT, NORMAL  # noqa: E402
from inspection.perturbations import LIBELLES_PERTURBATION, ORIGINE  # noqa: E402
from inspection.porte import ecrire  # noqa: E402
from inspection.vigilance import (LIBELLES_SIGNAL, NOK_ACCEPTEES, OK_REJETEES, PART_NOK, PART_NON_CONCLUANT,  # noqa: E402
                                  SCORE_PIECE, SIGNAUX_DE_DERIVE, lisible)
from scripts.tracer_graphiques import ENCRE_SUR, ETATS, PPP, THEMES, Planche, fr, lire  # noqa: E402

GABARIT = Path(__file__).resolve().parent / "gabarits" / "tableau_de_bord.html"
NOIR = "#0b0b0b"
COULEUR_NIVEAU = {NORMAL: "bon", AVERTISSEMENT: "attention", ALARME: "critique"}
LIBELLES_NIVEAU = {NORMAL: "normal", AVERTISSEMENT: "avertissement", ALARME: "alarme", "inconnu": "pas encore de mesure"}
# Les étapes de la démonstration : a) le champion travaille, b) la dérive arrive, c) la vigilance la voit et
# prévient, d) une version moins bonne est promue à dessein puis retirée, e) les mesures reviennent.
# Plusieurs libellés par phase, du plus long au plus court : le dessin garde le premier qui tient dans la bande.
LIBELLES_PHASE = {"nominal": ("a · nominal", "a"),
                  "derive_reelle": ("b · dérive réelle", "b · réelle", "b"),
                  "derive_synthetique": ("b · dérive synthétique", "b · synthétique", "b"),
                  "retour_nominal": ("retour au nominal", "nominal"),
                  "challenger_refuse": ("challenger refusé", "refus"),
                  "version_forcee": ("d · version déréglée", "d · déréglée", "d"),
                  # second scénario : un nouveau type de défaut arrive
                  "defaut_connu": ("avant l'arrivée", "avant"),
                  "nouveau_defaut": ("le nouveau défaut arrive", "le défaut arrive", "arrivée"),
                  "apres_l_arrivee": ("le nouveau défaut reste dans le flux", "le nouveau défaut reste", "reste")}
APRES_RETOUR = ("e · après le retour arrière", "e · après le retour", "e")
PHASES_EN_CLAIR = {"nominal": "conditions nominales", "derive_reelle": "conditions non nominales du jeu de données",
                   "derive_synthetique": "perturbation synthétique déclarée", "retour_nominal": "retour aux conditions nominales",
                   "challenger_refuse": "conditions nominales, un challenger est présenté à la porte",
                   "version_forcee": "conditions nominales, une version déréglée est promue à dessein"}
# Évènements écrits sur le graphique (les avis et les retours au calme se lisent dans l'état du Gardien); quand
# deux évènements tombent au même endroit, le dernier de cette liste donne le libellé.
MARQUES = {"alerte": "c · alerte", "demande_reentrainement": "c · demande de réentraînement", "refus": "challenger refusé",
           "promotion": "promotion", "promotion_forcee": "d · promotion forcée", "retour_arriere": "d · retour arrière"}
# Second scénario : pas de lettres d'étape, et la référence d'un nouveau rodage est un évènement du graphique.
MARQUES_REENTRAINEMENT = {"alerte": "alerte", "demande_reentrainement": "demande de réentraînement",
                          "reference": "nouvelle référence", "retour_au_calme": "retour au calme",
                          "refus": "version refusée", "attente": "promotion en attente", "retour_arriere": "retour arrière",
                          REENTRAINEMENT: "réentraînement, puis porte de qualité",
                          "promotion": "réentraînement, puis promotion"}
PAUSES = {"alerte": 3.0, "demande_reentrainement": 3.0, "refus": 3.0, "promotion_forcee": 3.5, "retour_arriere": 4.5,
          "promotion": 3.0, "avis": 1.6, "retour_au_calme": 1.6}
PAUSE, PAUSE_DEBUT, PAUSE_FIN, IPS = 0.8, 3.5, 6.0, 5


# ------------------------------------------------------------------ les données des dessins

def nom_en_clair(nom):
    """Le nom d'une version tel qu'on l'écrit sur le graphique : « publiee » -> « publiée »."""
    return LIBELLES_VERSION.get(nom, nom)


def part(cas, total):
    return None if not total else cas / total


def resumer(scenario, fenetres):
    """Ce que les dessins montrent, tiré des deux fichiers de mesures : une ligne par fenêtre, les étapes, les
    évènements placés sur l'axe des fenêtres (une promotion a lieu avant la première pièce de sa fenêtre, les
    autres évènements après la dernière), les seuils et la référence."""
    niveaux, reference = scenario["reglages"]["vigilance"]["niveaux"], scenario["reference"]
    psi = [nom for nom in SIGNAUX_DE_DERIVE if nom != SCORE_PIECE]
    lignes = []
    for f in fenetres:
        if f.get("rodage"):                     # second scénario, nouveau rodage : aucun signal n'est comparé
            fort = None
        else:
            fort = max(psi, key=lambda nom: f["signaux"][nom]["valeur"])
        etiquettes = f.get("etiquettes") or {}
        acceptees = etiquettes.get(NOK_ACCEPTEES) or {}
        lignes.append({
            "numero": f["numero"], "phase": f["phase"], "variante": f["variante"], "version": f["version"],
            "nom_version": nom_en_clair(f["nom_version"]), "pieces": [f["premiere_piece"], f["derniere_piece"]],
            "verdicts": f["verdicts"], "taille": sum(f["verdicts"].values()),
            "psi_max": f["signaux"][fort]["valeur"] if fort else None, "signal_fort": fort,
            "rodage": bool(f.get("rodage")),
            "verite": f["verite"], "etiquetees": f["etiquetees"],
            "part_etiquetee": part(acceptees.get("cas"), acceptees.get("total")),
            "niveau_etiquettes": acceptees.get("niveau"), "niveau": f["constat"]["niveau"], "etat": f["etat"],
            "en_alarme": f["constat"]["en_alarme"], "en_avertissement": f["constat"]["en_avertissement"],
            "actions": f["actions"]})
    vues, etapes = set(), []
    for e in scenario["etapes"]:
        libelles = APRES_RETOUR if e["phase"] in vues and e["phase"] == "version_forcee" else \
            LIBELLES_PHASE.get(e["phase"], (e["phase"],))
        vues.add(e["phase"])
        etapes.append({"phase": e["phase"], "libelles": libelles, "fenetres": e["fenetres"], "version": e["version"],
                       "nom_version": nom_en_clair(e["nom_version"])})
    services = []                                                   # suites de fenêtres jugées par une même version
    for e in etapes:
        if services and services[-1]["version"] == e["version"]:
            services[-1]["fenetres"][1] = e["fenetres"][1]
        else:
            services.append({"version": e["version"], "nom_version": e["nom_version"], "fenetres": list(e["fenetres"])})
    evenements = [{**e, "x": e["fenetre"] + (-0.5 if avant_la_fenetre(e) else 0.5)} for e in scenario["evenements"]]
    initial = scenario["evenements"][0]["vers"] if scenario["evenements"] else None
    # second scénario : une référence par rodage; chacune vaut à partir de la fenêtre qui suit celle où elle est fixée
    references = scenario.get("references") or [{"fenetre": 0, **reference}]
    return {"fenetres": lignes, "etapes": etapes, "services": services, "evenements": evenements, "niveaux": niveaux,
            "reference": reference, "references": references, "boucle_fermee": REENTRAINEMENT in scenario["reglages"],
            "version_initiale": initial, "flux": scenario["flux"],
            "noms": {int(numero): nom_en_clair(v["nom"]) for numero, v in scenario["versions"].items()}}


def marques(resume, jusqua):
    """Les évènements écrits sur le graphique jusqu'à la fenêtre `jusqua` : [(x, libellé)], un seul par endroit."""
    libelles, places = MARQUES_REENTRAINEMENT if resume.get("boucle_fermee") else MARQUES, {}
    for e in resume["evenements"]:
        if e["type"] in libelles and 0 < e["fenetre"] <= jusqua:
            if e["type"] == "reference" and e.get("partie") != "signaux":
                continue                        # les comptes avec étiquettes de la référence : pas sur le graphique
            rang = list(libelles).index(e["type"])
            if e["x"] not in places or rang > places[e["x"]][0]:
                places[e["x"]] = (rang, libelles[e["type"]])
    return [(x, libelle) for x, (_, libelle) in sorted(places.items())]


def phrases(resume, numero):
    """Ce qui se passe à une fenêtre, en mots : (titre, conditions, [phrases]). numero=0 : avant la première."""
    def dire(e):
        return f"{LIBELLES_EVENEMENT.get(e['type'], e['type']).capitalize()} : {lisible(e['motif'])}."
    ici = [e for e in resume["evenements"] if e["fenetre"] == numero]
    if numero == 0:
        rodage = resume["flux"]["pieces_de_rodage"]
        return ("Avant la première fenêtre : la période de rodage",
                f"Conditions nominales : {rodage} pièces fixent la référence de toutes les comparaisons.", [dire(e) for e in ici])
    f = resume["fenetres"][numero - 1]
    condition = PHASES_EN_CLAIR.get(f["phase"], f["phase"])
    if f["phase"] == "version_forcee" and f["version"] == resume["version_initiale"]:
        condition = "conditions nominales, après le retour arrière"
    if f["variante"] != ORIGINE:
        condition += f" : {LIBELLES_PERTURBATION.get(f['variante'], f['variante'])}"
    titre = (f"Fenêtre {numero} sur {len(resume['fenetres'])} · pièces {f['pieces'][0]} à {f['pieces'][1]} · "
             f"version {f['version']} « {f['nom_version']} » en service")
    avant = [dire(e) for e in ici if avant_la_fenetre(e)]
    apres = [dire(e) for e in ici if not avant_la_fenetre(e)]
    if not apres:
        hors = [LIBELLES_SIGNAL.get(nom, nom) for nom in f["en_alarme"]]
        proches = [LIBELLES_SIGNAL.get(nom, nom) for nom in f["en_avertissement"]]
        apres = [f"Signaux en alarme : {', '.join(hors)}." if hors else
                 f"Signaux en avertissement : {', '.join(proches)}." if proches else
                 "Aucun signal hors de la référence."]
    return titre, condition[0].upper() + condition[1:] + ".", avant + apres


# ------------------------------------------------------------------ le graphique du scénario

def ecrire_dans(ax, x0, x1, y, libelles, **style):
    """Écrit, centré entre x0 et x1, le premier libellé qui tient dans cette largeur (aucun s'il n'y en a pas)."""
    figure = ax.figure
    moteur = figure.canvas.get_renderer()
    place = abs(ax.transData.transform((x1, 0))[0] - ax.transData.transform((x0, 0))[0]) - 8
    for libelle in libelles:
        texte = ax.text((x0 + x1) / 2, y, libelle, ha="center", va="center", **style)
        if texte.get_window_extent(moteur).width <= place:
            return texte
        texte.remove()
    return None


def poser_les_marques(ax, liste, montrees, t, rangs=(0.74, 0.26)):
    """Les libellés des évènements, sur deux rangs. La place de chacun est cherchée une fois pour toute la liste
    (elle ne bouge donc pas pendant l'animation) : pas de chevauchement dans un rang, et aucun libellé posé sur
    le filet qui relie un autre repère à son libellé. Seuls les `montrees` premiers sont dessinés."""
    if not liste:
        return
    moteur = ax.figure.canvas.get_renderer()
    cadre, figure = ax.get_window_extent(moteur), ax.figure.get_window_extent(moteur)
    largeurs, pixels = [], []
    for x, libelle in liste:
        essai = ax.text(x, 0.5, libelle, fontsize=8)
        largeurs.append(essai.get_window_extent(moteur).width)
        pixels.append(ax.transData.transform((x, 0))[0])
        essai.remove()
    marge, ecart = 7, 9

    def boite(i, cote):
        return (pixels[i] + ecart, pixels[i] + ecart + largeurs[i]) if cote == "left" else \
            (pixels[i] - ecart - largeurs[i], pixels[i] - ecart)

    def valable(choix):
        boites = [boite(i, cote) for i, (_, cote) in enumerate(choix)]
        for i, (rang, _) in enumerate(choix):
            x0, x1 = boites[i]
            if x0 < cadre.x0 - 2 or x1 > figure.x1 - 10:
                return False
            for j, (autre, _) in enumerate(choix):
                if i == j:
                    continue
                if autre == rang and j > i and not (x1 + marge < boites[j][0] or x0 - marge > boites[j][1]):
                    return False                                    # deux libellés du même rang se touchent
                if autre <= rang and x0 - marge < pixels[j] < x1 + marge:
                    return False                                    # posé sur le filet d'un autre repère
        return True

    options = [(rang, cote) for rang in range(len(rangs)) for cote in ("left", "right")]
    meilleur = min((c for c in itertools.product(options, repeat=len(liste)) if valable(c)),
                   key=lambda c: sum(options.index(o) for o in c), default=None)
    for i, (x, libelle) in enumerate(liste[:montrees]):
        ax.plot([x], [0.02], marker="^", markersize=5, color=t["encre"], clip_on=False, zorder=5)
        if meilleur:
            rang, cote = meilleur[i]
            ax.text(ax.transData.inverted().transform((pixels[i] + (ecart if cote == "left" else -ecart), 0))[0],
                    rangs[rang], libelle, ha=cote, va="center", fontsize=8, color=t["encre"])
            ax.plot([x, x], [0.02, rangs[rang] + 0.13], color=t["encre2"], linewidth=0.7, clip_on=False)


def graphique_scenario(resume, theme, jusqua=None, legende=None):
    """Le scénario fenêtre par fenêtre. jusqua : nombre de fenêtres montrées (animation); legende : ce que
    rend phrases(), écrit sous le graphique. Renvoie la planche (à enregistrer ou à convertir en image)."""
    lignes, total = resume["fenetres"], len(resume["fenetres"])
    jusqua = total if jusqua is None else jusqua
    vues = lignes[:jusqua]
    xs = [f["numero"] for f in vues]
    reference, niveaux = resume["reference"], resume["niveaux"]
    p = Planche(theme, 8.2 if legende is None else 9.34, lignes=6, gauche=0.125, droite=0.87, haut_po=1.40,
                bas_po=0.62 if legende is None else 1.76, hspace=0.42, height_ratios=[0.62, 0.62, 1.55, 1.15, 1.55, 0.75])
    t = p.t
    marque, bandes, derive, verdicts, etiquettes, gardien = p.axes
    taille, rodage = resume["flux"]["taille_fenetre"], resume["flux"]["pieces_de_rodage"]
    boucle, references = resume.get("boucle_fermee"), resume["references"]
    if boucle:
        p.titre("Second scénario rejoué en laboratoire : un nouveau défaut arrive",
                "Flux rejoué à partir de ConveyorAD, arrivée du défaut simulée : ce n'est pas une vigilance en production.\n"
                f"{total} fenêtres de {taille} pièces; référence : {rodage} pièces de rodage. Protocole fixé avant tout "
                "entraînement.")
    else:
        p.titre(f"Cycle MLOps rejoué en laboratoire : {total} fenêtres de {taille} pièces",
                "Flux rejoué à partir de ConveyorAD, avec une dérive simulée : ce n'est pas une vigilance en production.\n"
                f"Référence : {rodage} pièces de rodage. Tous les seuils ont été fixés avant de lancer le scénario.")
    p.fig.legend(handles=[
        Line2D([0], [0], color=t["series"][0], linewidth=2, marker="o", markersize=4.5, label="mesuré par le système"),
        p.pastille(t["retrait"], "vérité du rejeu"),
        Line2D([0], [0], color=t["encre2"], linewidth=1.2, linestyle=(0, (1, 2)), label="référence (rodage)"),
        Line2D([0], [0], color=ETATS["attention"], linewidth=1.4, linestyle=(0, (4, 2)), label="seuil d'avertissement"),
        Line2D([0], [0], color=ETATS["critique"], linewidth=1.4, linestyle=(0, (4, 2)), label="seuil d'alarme")],
        loc="upper left", bbox_to_anchor=(0.012, 1 - 0.92 / p.h), ncols=5, frameon=False, fontsize=8.6,
        labelcolor=t["encre2"], handlelength=1.5, columnspacing=1.3, handletextpad=0.5)
    for ax in p.axes:
        ax.set_xlim(0.5, total + 0.5)
        ax.grid(axis="x", visible=False)
        ax.tick_params(labelbottom=False)
        if legende is not None and 0 < jusqua < total and ax not in (marque, bandes):     # animation : la fenêtre en cours
            ax.axvspan(jusqua - 0.5, jusqua + 0.5, color=t["grille"], alpha=0.55, linewidth=0, zorder=0)
    toutes, ou = marques(resume, total), marques(resume, jusqua)
    for ax in (derive, verdicts, etiquettes, gardien):
        for x, _ in ou:
            ax.axvline(x, color=t["encre2"], linewidth=0.7, linestyle=(0, (2, 3)), zorder=1)

    # évènements et bandes : phase, version en service
    for ax in (marque, bandes):
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.spines["bottom"].set_visible(False)
    p.fig.canvas.draw()
    poser_les_marques(marque, toutes, len(ou), t)
    marque.text(-0.012, 0.5, "évènements", transform=marque.transAxes, ha="right", va="center", fontsize=8.5,
                color=t["encre2"])
    for y, nom in ((0.76, "phase"), (0.24, "en service")):
        bandes.text(-0.012, y, nom, transform=bandes.transAxes, ha="right", va="center", fontsize=8.5, color=t["encre2"])
    for e in resume["etapes"]:
        debut, fin = e["fenetres"][0], min(e["fenetres"][1], jusqua)
        if fin >= debut:
            bandes.add_patch(Rectangle((debut - 0.5, 0.54), fin - debut + 1, 0.44, facecolor=t["grille"],
                                       edgecolor=t["fond"], linewidth=1.6))
            ecrire_dans(bandes, debut - 0.5, fin + 0.5, 0.76, e["libelles"], fontsize=7.3, color=t["encre"])
    for e in resume["services"]:
        debut, fin = e["fenetres"][0], min(e["fenetres"][1], jusqua)
        if fin >= debut:
            forcee = e["version"] != resume["version_initiale"]
            bandes.add_patch(Rectangle((debut - 0.5, 0.02), fin - debut + 1, 0.44, edgecolor=t["fond"], linewidth=1.6,
                                       facecolor=t["series"][1] if forcee else t["retrait"]))
            ecrire_dans(bandes, debut - 0.5, fin + 0.5, 0.24,
                        (f"version {e['version']} « {e['nom_version']} »", f"v{e['version']} « {e['nom_version']} »",
                         f"v{e['version']}"), fontsize=7.3, color=NOIR if forcee else t["encre"])

    def panneau(ax, titre):
        ax.set_title(titre, loc="left", fontsize=9, color=t["encre"], pad=5, x=0)
        ax.grid(axis="y", color=t["grille"], linewidth=0.6)

    def repere(ax, y, libelle, couleur, style):
        ax.axhline(y, color=couleur, linewidth=1.3 if style != (0, (1, 2)) else 1.1, linestyle=style, zorder=2)
        ax.text(1.008, y, libelle, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.6,
                color=t["encre"])

    def reperes_de_reference(ax, valeur):
        """La référence, rodage par rodage : chacune vaut à partir de la fenêtre qui suit celle où elle est fixée."""
        if len(references) == 1:
            y = valeur(references[0])
            return repere(ax, y, f"référence {fr(y, 0)} %", t["encre2"], (0, (1, 2)))
        debuts = [r["fenetre"] + 0.5 for r in references]
        for r, x0, x1 in zip(references, debuts, [*debuts[1:], total + 0.5]):
            y = valeur(r)
            if x0 < min(jusqua, total) + 0.5:
                ax.plot([x0, x1], [y, y], color=t["encre2"], linewidth=1.1, linestyle=(0, (1, 2)), zorder=2)
        y0, y1 = valeur(references[0]), valeur(references[-1])
        ax.text(-0.008, y0, f"{fr(y0, 0)} %", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.6,
                color=t["encre2"]) if abs(y0 - y1) > 12 and min(abs(y0 - g) for g in (0, 50, 100)) > 12 else None
        ax.text(1.008, y1, f"référence {fr(y1, 0)} %", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=7.6, color=t["encre"])

    # dérive sans étiquette : le PSI le plus élevé de la fenêtre
    panneau(derive, "Sans étiquette · dérive la plus forte de la fenêtre : indice de stabilité (PSI) des images, "
                    "des boîtes et des confiances")
    derive.set_yscale("log")
    derive.set_ylim(0.008, 14)
    derive.set_yticks([0.01, 0.1, 1, 10], ["0,01", "0,1", "1", "10"])
    derive.minorticks_off()
    repere(derive, niveaux["psi_alarme"], f"alarme {fr(niveaux['psi_alarme'], 2)}", ETATS["critique"], (0, (4, 2)))
    repere(derive, niveaux["psi_avertissement"], f"avertissement {fr(niveaux['psi_avertissement'], 2)}",
           ETATS["attention"], (0, (4, 2)))
    if vues and not boucle:
        derive.plot(xs, [max(f["psi_max"], 0.009) for f in vues], color=t["series"][0], linewidth=2, marker="o",
                    markersize=5, markeredgecolor=t["fond"], markeredgewidth=1.0, zorder=4, solid_joinstyle="round")
    elif vues:                                  # second scénario : pas de mesure pendant un nouveau rodage
        suites, courante = [], []
        for f in vues:
            if f["rodage"]:
                suites, courante = suites + [courante], []
            else:
                courante.append((f["numero"], max(f["psi_max"], 0.009)))
        for suite in [*suites, courante]:
            if suite:
                derive.plot([x for x, _ in suite], [y for _, y in suite], color=t["series"][0], linewidth=2, marker="o",
                            markersize=5, markeredgecolor=t["fond"], markeredgewidth=1.0, zorder=4, solid_joinstyle="round")
        en_rodage = [f["numero"] for f in vues if f["rodage"]]
        if en_rodage:
            derive.axvspan(en_rodage[0] - 0.5, en_rodage[-1] + 0.5, color=t["grille"], alpha=0.55, linewidth=0, zorder=0)
            ecrire_dans(derive, en_rodage[0] - 0.5, en_rodage[-1] + 0.5, 0.045,
                        ("nouveau rodage :\nsignaux non comparés", "nouveau\nrodage", "rodage"), fontsize=7.6,
                        color=t["encre2"], linespacing=1.4)
    derives = [f for f in lignes if f["variante"] != ORIGINE and f["numero"] <= jusqua]
    if derives:                                                     # quelles perturbations, écrites une fois
        noms = ", ".join(f"{LIBELLES_PERTURBATION.get(f['variante'], f['variante']).split(' (')[0]} ({f['numero']})"
                         for f in derives)
        derive.text(derives[-1]["numero"] + 0.8, 4.2, f"perturbations déclarées (fenêtre) :\n{noms}", fontsize=7.6,
                    color=t["encre2"], va="center", linespacing=1.4, zorder=6,
                    bbox={"facecolor": t["fond"], "edgecolor": "none", "pad": 2.0})

    # verdicts NOK : ce que la ligne voit tout de suite
    panneau(verdicts, "Sans étiquette · verdicts NOK, en % des pièces de la fenêtre")
    verdicts.set_ylim(0, 100)
    verdicts.set_yticks([0, 50, 100], ["0 %", "50 %", "100 %"])
    reperes_de_reference(verdicts, lambda r: 100 * r["verdicts"].get("NOK", 0) / r["pieces"])
    verdicts.bar(xs, [100 * f["verdicts"]["NOK"] / f["taille"] for f in vues], width=0.46, color=t["series"][0], zorder=3)
    nuls = [f["numero"] for f in vues if f["verdicts"]["NOK"] == 0]
    if nuls:
        verdicts.text(nuls[0] - 0.3, 16, "aucun NOK", ha="left", va="center", fontsize=8, color=t["encre"],
                      fontweight="bold")

    # avec étiquettes tardives : les pièces défectueuses acceptées
    panneau(etiquettes, "Avec étiquettes tardives · pièces défectueuses acceptées, en % des pièces défectueuses")
    etiquettes.set_ylim(0, 108)
    etiquettes.set_yticks([0, 50, 100], ["0 %", "50 %", "100 %"])
    reperes_de_reference(etiquettes, lambda r: 100 * r["etiquettes"]["nok_acceptees"] / r["etiquettes"]["nok"])
    etiquettes.bar(xs, [100 * (part(f["verite"]["nok_acceptees"], f["verite"]["nok"]) or 0) for f in vues], width=0.46,
                   color=t["retrait"], zorder=2)
    troncons, courant = [], []
    for f in vues:                                                  # une ligne par suite de fenêtres mesurées
        if f["part_etiquetee"] is None:
            troncons, courant = troncons + [courant], []
        else:
            courant.append((f["numero"], 100 * f["part_etiquetee"], f["niveau_etiquettes"]))
    for troncon in [*troncons, courant]:
        if troncon:
            etiquettes.plot([x for x, _, _ in troncon], [y for _, y, _ in troncon], color=t["series"][0], linewidth=2,
                            marker="o", markersize=5, markeredgecolor=t["fond"], markeredgewidth=1.0, zorder=4)
    alarmes = [(f["numero"], 100 * f["part_etiquetee"]) for f in vues if f["niveau_etiquettes"] == ALARME]
    for x, y in alarmes:
        etiquettes.plot([x], [y], marker="o", markersize=9.5, markerfacecolor="none", markeredgecolor=ETATS["critique"],
                        markeredgewidth=1.8, zorder=5, clip_on=False)
    if alarmes:
        etiquettes.text(alarmes[-1][0] + 0.75, alarmes[-1][1] - 1, "alarme", ha="left", va="center", fontsize=8,
                        color=t["encre"], fontweight="bold")

    # état du Gardien : la hauteur double la couleur
    panneau(gardien, "État du Gardien après chaque fenêtre (hystérésis : deux fenêtres calmes pour redescendre)")
    hauteurs = {NORMAL: 0, AVERTISSEMENT: 1, ALARME: 2}
    gardien.set_ylim(-0.1, 3.05)
    gardien.set_yticks([0.5, 1.5, 2.5], [LIBELLES_NIVEAU[n] for n in hauteurs], fontsize=7.6)
    gardien.grid(axis="y", visible=False)
    for f in vues:
        gardien.add_patch(Rectangle((f["numero"] - 0.5, hauteurs[f["etat"]] + 0.06), 1, 0.88, edgecolor=t["fond"],
                                    facecolor=ETATS[COULEUR_NIVEAU[f["etat"]]], linewidth=1.2, zorder=3))
    gardien.tick_params(labelbottom=True)
    gardien.set_xticks(range(1, total + 1), [str(n) for n in range(1, total + 1)], fontsize=7.6)
    gardien.set_xlabel(f"fenêtre ({taille} pièces chacune)", color=t["encre2"], fontsize=9)

    if legende is not None:
        titre, condition, texte = legende
        lignes_de_texte = [ligne for phrase in texte for ligne in textwrap.wrap(phrase.replace(" : ", "\u00a0: "), 122)]
        p.fig.text(0.02, 1.20 / p.h, titre, fontsize=9.8, fontweight="bold", color=t["encre"], va="center")
        p.fig.text(0.02, 0.98 / p.h, condition, fontsize=9, color=t["encre2"], va="center")
        p.fig.text(0.02, 0.82 / p.h, "\n".join(lignes_de_texte[:4]), fontsize=9.3, color=t["encre"], va="top",
                   linespacing=1.4)
    return p


def en_image(planche):
    """Une planche -> image RVB (hauteur et largeur paires, pour l'encodage vidéo)."""
    import matplotlib.pyplot as plt
    planche.fig.canvas.draw()
    pixels = np.asarray(planche.fig.canvas.buffer_rgba())[..., :3]
    plt.close(planche.fig)
    return np.ascontiguousarray(pixels[:pixels.shape[0] // 2 * 2, :pixels.shape[1] // 2 * 2])


def pause_de(resume, numero):
    """Durée d'affichage d'une étape de l'animation : plus longue quand il s'y passe quelque chose."""
    if numero == 0:
        return PAUSE_DEBUT
    if numero == len(resume["fenetres"]):
        return PAUSE_FIN
    return max([PAUSE] + [PAUSES.get(e["type"], PAUSE) for e in resume["evenements"] if e["fenetre"] == numero])


def animer(resume, sortie, largeur_gif=900):
    """L'animation du scénario : un GIF par thème, puis la vidéo MP4 (thème clair) et son affiche."""
    from inspection.dessin import affiche_video, ecrire_video
    etapes = list(range(len(resume["fenetres"]) + 1))
    pauses = [pause_de(resume, numero) for numero in etapes]
    faits = []
    for theme in THEMES:
        images = [en_image(graphique_scenario(resume, theme, jusqua=numero, legende=phrases(resume, numero)))
                  for numero in etapes]
        hauteur_gif = round(images[0].shape[0] * largeur_gif / images[0].shape[1])
        reduites = [Image.fromarray(i).resize((largeur_gif, hauteur_gif), Image.Resampling.LANCZOS) for i in images]
        palette = reduites[-1].quantize(colors=128, dither=Image.Dither.NONE)       # la dernière image a toutes les couleurs
        cadres = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in reduites]
        nom = f"scenario{'_sombre' if theme == 'sombre' else ''}.gif"
        cadres[0].save(sortie / nom, save_all=True, append_images=cadres[1:], duration=[round(1000 * d) for d in pauses],
                       loop=0, optimize=False, disposal=1)
        faits.append({"fichier": nom, "theme": theme, "images": len(cadres), "duree_s": round(sum(pauses), 1)})
        if theme == "clair":
            suite = [image for image, duree in zip(images, pauses) for _ in range(round(duree * IPS))]
            ecrire_video(suite, sortie / "scenario.mp4", ips=IPS, crf=20)
            affiche_video(images[-1], sortie / "scenario.jpg")
            faits.append({"fichier": "scenario.mp4", "affiche": "scenario.jpg", "theme": theme, "images": len(suite),
                          "images_par_seconde": IPS, "duree_s": round(len(suite) / IPS, 1)})
    return faits


# ------------------------------------------------------------------ le tableau de bord

def donnees_du_tableau(scenario, fenetres):
    """Les données incluses dans le tableau de bord : tout vient des deux fichiers de mesures."""
    resume = resumer(scenario, fenetres)
    signaux = [nom for nom in fenetres[0]["signaux"]] if fenetres else []
    lignes = []
    for f, r in zip(fenetres, resume["fenetres"]):
        etiquettes = f.get("etiquettes") or {}
        lignes.append({
            **{c: r[c] for c in ("numero", "phase", "variante", "version", "nom_version", "pieces", "verdicts", "taille",
                                 "psi_max", "signal_fort", "verite", "etiquetees", "niveau", "etat", "en_alarme",
                                 "en_avertissement")},
            "signaux": {nom: {c: m.get(c) for c in ("methode", "valeur", "p", "cas", "total", "niveau", "mediane") if c in m}
                        for nom, m in f["signaux"].items()},
            "etiquettes": {nom: {c: m.get(c) for c in ("cas", "total", "valeur", "p", "niveau")} for nom, m in etiquettes.items()},
            "actions": [{"action": a["action"], "motif": lisible(a["motif"])} for a in f["actions"]],
            "compteurs": f["compteurs"], **dict(zip(("titre", "condition", "texte"), phrases(resume, f["numero"])))})
    evenements = [{"type": e["type"], "libelle": LIBELLES_EVENEMENT.get(e["type"], e["type"]), "date": e["date"],
                   "fenetre": e["fenetre"], "x": e["x"], "motif": lisible(e["motif"]), "de": e.get("de"),
                   "vers": e.get("vers"), "version": e.get("version"), "mesures": e.get("mesures") or {}}
                  for e in resume["evenements"]]
    porte = [{"version": j["version"], "nom": nom_en_clair(j["nom"]), "contre": j["contre"], "fenetre": j["fenetre"],
              "accepte": j["accepte"], "suite": j["suite"], "motifs": j["motifs"],
              # chaque contrôle est écrit ici, avec la même précision que dans les pages et dans le motif d'un refus
              "controles": [{**c, "valeur_ecrite": ecrire(c["nom"], c["valeur"]),
                             "limite_ecrite": ecrire(c["nom"], c["limite"])} for c in j["controles"]]}
             for j in scenario["porte"]]
    reglages = scenario["reglages"]
    return {"meta": scenario["meta"], "flux": scenario["flux"], "alias": scenario["alias"], "demandes": scenario["demandes"],
            "etiquettes": scenario["etiquettes"], "reference": scenario["reference"],
            "reglages": {c: reglages[c] for c in ("porte", "vigilance", "decision")},
            "versions": {numero: {"nom": nom_en_clair(v["nom"]), "etat": v["etat"], "description": v["fiche"]["description"],
                                  "seuil": v["fiche"]["seuil"]} for numero, v in scenario["versions"].items()},
            "version_initiale": resume["version_initiale"],
            "etapes": [{**e, "libelles": list(e["libelles"])} for e in resume["etapes"]],
            "marques": marques(resume, len(fenetres)), "fenetres": lignes, "evenements": evenements, "porte": porte,
            "signaux": signaux, "signaux_psi": [nom for nom in signaux if fenetres[0]["signaux"][nom]["methode"] == "psi"],
            "signaux_de_derive": list(SIGNAUX_DE_DERIVE),
            "libelles": {"signaux": LIBELLES_SIGNAL, "niveaux": LIBELLES_NIVEAU, "evenements": LIBELLES_EVENEMENT,
                         "perturbations": LIBELLES_PERTURBATION, "phases": PHASES_EN_CLAIR},
            "noms": {"part_nok": PART_NOK, "part_non_concluant": PART_NON_CONCLUANT, "score_piece": SCORE_PIECE,
                     "nok_acceptees": NOK_ACCEPTEES, "ok_rejetees": OK_REJETEES, "origine": ORIGINE},
            "themes": THEMES, "etats": ETATS, "encre_sur": ENCRE_SUR, "couleur_niveau": COULEUR_NIVEAU}


def tableau_de_bord(scenario, fenetres, gabarit=GABARIT):
    """Le tableau de bord, en un seul fichier HTML : le gabarit, avec les données à la place du repère."""
    donnees = json.dumps(donnees_du_tableau(scenario, fenetres), ensure_ascii=False, separators=(",", ":"))
    return Path(gabarit).read_text().replace("/*DONNEES*/null", donnees.replace("</", "<\\/"))


# ------------------------------------------------------------------ tout écrire

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="mlops",
                    help="« reentrainement » : le graphique du second scénario, dans docs/medias/cycle_reentrainement/")
    ap.add_argument("--sortie", help="dossier des médias (défaut : docs/medias/<dossier du scénario>/)")
    ap.add_argument("--sans-animation", action="store_true", help="ne tracer que les images fixes et le tableau de bord")
    a = ap.parse_args()
    dossier = dossier_du_scenario(charger_reglages(SCENARIOS[a.scenario]))
    source, sortie = RESULTATS / a.decoupage / dossier, Path(a.sortie) if a.sortie else MEDIAS / dossier
    scenario, fenetres = lire(source / FICHIERS["scenario"]), lire(source / FICHIERS["fenetres"])
    if not scenario or not fenetres:
        print(f"pas de {FICHIERS['scenario']} ou de {FICHIERS['fenetres']} dans {source} : rien n'est tracé "
              "(python scripts/cycle_mlops.py les écrit)")
        return
    sortie.mkdir(parents=True, exist_ok=True)
    resume = resumer(scenario, fenetres)
    if dossier != DOSSIER_CYCLE:            # second scénario : le graphique fixe seulement, dans les deux thèmes
        medias = [{"fichier": graphique_scenario(resume, theme).enregistrer(sortie, "scenario", theme), "theme": theme}
                  for theme in THEMES]
        (sortie / "index.json").write_text(json.dumps(
            {"decoupage": a.decoupage, "source": [f"{dossier}/{FICHIERS[c]}" for c in ("scenario", "fenetres")],
             "scenario_du": scenario["meta"]["date"], "medias": medias}, indent=1, ensure_ascii=False))
        print(f"{len(medias)} fichiers -> {sortie}")
        return
    medias = [{"fichier": graphique_scenario(resume, theme).enregistrer(sortie, "scenario", theme), "theme": theme}
              for theme in THEMES]
    if a.sans_animation:                    # les animations déjà faites restent notées, tant que leurs fichiers sont là
        medias += [m for m in (lire(sortie / "index.json") or {}).get("medias", [])
                   if m["fichier"].endswith((".gif", ".mp4")) and (sortie / m["fichier"]).exists()]
    else:
        medias += animer(resume, sortie)
    (sortie / "tableau_de_bord.html").write_text(tableau_de_bord(scenario, fenetres))
    medias.append({"fichier": "tableau_de_bord.html"})
    (sortie / "index.json").write_text(json.dumps(
        {"decoupage": a.decoupage, "source": [f"{DOSSIER_CYCLE}/{FICHIERS[c]}" for c in ("scenario", "fenetres")],
         "scenario_du": scenario["meta"]["date"], "medias": medias}, indent=1, ensure_ascii=False))
    print(f"{len(medias)} fichiers -> {sortie}")


if __name__ == "__main__":
    main()
