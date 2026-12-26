"""Remplit les blocs chiffrés du README et des pages de docs/ à partir des fichiers de resultats/ et de docs/medias/.

  python scripts/remplir_readme.py              # réécrit README.md et les pages de docs/
  python scripts/remplir_readme.py --verifier   # code 1 si une page ne correspond plus aux fichiers de mesures

Dans une page, un bloc généré est délimité par deux commentaires :
    <!-- debut:verdicts -->  ...  <!-- fin:verdicts -->
Tout ce qui se trouve entre les deux est ÉCRASÉ. Le reste de la page est écrit à la main et ne contient aucun
chiffre mesuré. Une mesure dont le fichier manque est écrite « à mesurer », avec la commande qui la produit :
aucun chiffre n'est donc recopié à la main, et tests/test_readme.py échoue si une page et les fichiers divergent.

Vidéos : GitHub n'affiche un lecteur vidéo dans une page que pour un fichier téléversé par son éditeur web. Quand
l'adresse obtenue est notée dans docs/medias/televersements.json ({"demonstration.mp4": "https://..."}), la page
contient cette adresse et GitHub y met le lecteur; sinon, elle contient l'affiche de la vidéo, qui mène au fichier.

La vidéo de présentation (docs/medias/presentation.mp4) et les films des étapes (docs/medias/journal/*.mp4) sont les
seuls médias qu'aucune commande du dépôt ne produit : ce sont des montages faits à part (docs/reproduire.md le dit). La
légende de la vidéo de présentation tient en une ligne : son titre et sa durée, lus dans la fiche que le montage écrit
à côté d'elle (presentation.json), et un lien. Quand la fiche donne l'adresse de la vidéo sur YouTube, l'affiche et le
lien y mènent; sinon, ils mènent au fichier du dépôt.

Le journal en images (bloc « avancees », dans le README) : une fiche par étape du journal d'amélioration continue. Sa
figure est tracée par scripts/tracer_journal.py à partir des faits que ce fichier-ci lit dans les mesures; elle ne
paraît que si elle a été tracée avec les faits d'aujourd'hui. Un film d'étape paraît en animation, avec un lien vers
son fichier, s'il est noté dans la fiche docs/medias/journal/films.json et si son fichier existe.

Tableau de bord : quand le dossier docs/ est servi en ligne, l'adresse du site est notée dans
docs/medias/publication.json ({"site": "https://..."}) et la page mène au tableau de bord en ligne; sinon, elle
mène au fichier du dépôt.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, JEU_ETAPE2, MEDIAS, RACINE, RESULTATS  # noqa: E402
from inspection.conveyorad import LIBELLES_CONDITION, LIBELLES_DEFAUT  # noqa: E402
from inspection.arrivee import passages_arrives, passages_du_reservoir  # noqa: E402
from inspection.branche_anomalies import (CONFORMES, N_INTERCEPTE_PAS, PARTAGE, PRINCIPALE, PROTOCOLE,  # noqa: E402
                                          SECONDAIRE, VOIT, charger_protocole, lire_decoupage,
                                          passages_de_la_banque, passages_de_la_piece)
from inspection.chemins import fichier_decoupage  # noqa: E402
from inspection.conveyorad import decomposer_cle, groupe_physique  # noqa: E402
from inspection.cycle import (DOSSIER_CYCLE, FICHIERS, LIBELLES_EVENEMENT, LIBELLES_VERSION, REENTRAINEMENT,  # noqa: E402
                              SCENARIOS, avant_la_fenetre, charger_reglages, dossier_du_scenario)
from inspection.derive import ALARME, AVERTISSEMENT, NORMAL  # noqa: E402
from inspection.passage import NOK, NON_CONCLUANT, OK  # noqa: E402
from inspection.perturbations import LIBELLES_PERTURBATION  # noqa: E402
from inspection.porte import decimales as decimales_du_controle  # noqa: E402
from inspection.quantification import MOTEURS, REFERENCE, lecture_du_budget  # noqa: E402
from inspection import copies_a_320  # noqa: E402
from inspection import parts_du_calcul  # noqa: E402
from inspection import recadrage_fils  # noqa: E402
from inspection import traitement_adopte  # noqa: E402
from inspection import traitement_plis  # noqa: E402
from inspection import copies_du_moteur  # noqa: E402
from inspection import flux as flux_cameras  # noqa: E402
from inspection import lot_exporte  # noqa: E402
from inspection import pixels as moins_de_pixels  # noqa: E402
from inspection import pixels_plis  # noqa: E402
from inspection import pixels_reentraine  # noqa: E402
from inspection import repetitions  # noqa: E402
from inspection import un_seul_appel  # noqa: E402
from inspection.vigilance import LIBELLES_SIGNAL, lisible  # noqa: E402

BLOC = re.compile(r"(<!-- debut:(\w+)(?: ([\w-]+))? -->)(.*?)(<!-- fin:\2 -->)", re.S)
PAGES = ("README.md", "docs/fonctionnement.md", "docs/resultats.md", "docs/cycle_mlops.md",
         "docs/branche_anomalies.md", "docs/amelioration_continue.md", "docs/reproduire.md")
INSECABLE, FINE = " ", " "
LIBELLES_CLASSE = {"fente_brisee": "fente de borne brisée", "vis_manquante": "vis manquante",
                   "marque_encre": "marque d'encre", "defaut": "défaut", "connecteur": "connecteur"}
LIBELLES_SUIVEUR = {"iou": "IoU maison", "iou_mouvement": "IoU maison + prédiction du mouvement",
                    "bytetrack": "ByteTrack (réglages par défaut)", "aucun": "aucun suivi"}
LIBELLES_PARTITION = {"train": "entraînement", "val": "validation", "test": "test"}
LIBELLES_VERDICT = {OK: "OK", NOK: "NOK", NON_CONCLUANT: "non concluant"}
ANNONCES = {OK: "aucun défaut (OK)", NON_CONCLUANT: "non concluant"}
LIBELLES_MODELE = {"etape1": "Étape 1 : détecteur de pièces", "etape2_type": "Étape 2 : détecteur de défauts typés",
                   "etape2": "Ablation : étape 2 à une seule classe", "direct": "Ablation : détecteur direct, image complète"}
LIBELLES_GROUPE = {
    "cameras": ("Caméras utilisées", "caméras"),
    "vote": ("Règle de vote sur les images d'une vue", "règle"),
    "fusion": ("Fusion des trois caméras", "règle"),
    "duree_minimale": ("Nombre d'images suivies exigé pour qu'une vue soit concluante", "exigence"),
    "bords": ("Images où la pièce touche le bord de l'image", "variante"),
    "position": ("Position du défaut par rapport à la boîte de la pièce", "variante"),
    "suivi": ("Avec ou sans suivi", "variante"),
    "etapes": ("Deux étapes ou une seule", "variante"),
    "classes": ("Défauts typés ou une seule classe", "variante"),
}


# ------------------------------------------------------------------ mise en forme

# Un même nombre s'écrit avec la même précision partout où il paraît : pages, graphiques, incrustations des
# vidéos, tableau de bord. Score d'une pièce et seuil de décision : 0,01, comme sur les images des vidéos;
# AUROC et PSI : 0,01; écart entre deux scores (marge de séparation) : 0,001; mAP, précision et rappel : 0,001;
# latence par image : 0,1 ms.
DECIMALES_SCORE = 2


def nombre(x, decimales=2):
    """Nombre à la française : virgule décimale, espace fine entre les milliers."""
    if x is None:
        return "—"
    if isinstance(x, int):
        return f"{x:,}".replace(",", FINE)
    return f"{x:,.{decimales}f}".replace(",", FINE).replace(".", ",")


def score(x):
    """Un score de pièce ou un seuil de décision, toujours écrit de la même façon."""
    return nombre(x, DECIMALES_SCORE)


def pourcent(x, decimales=0):
    return "—" if x is None else f"{x * 100:.{decimales}f}".replace(".", ",") + f"{INSECABLE}%"


def intervalle(ic):
    return f"{pourcent(ic[0])} à {pourcent(ic[1])}"


def sur(a, b):
    return f"{a} sur {b}"


def tableau(entetes, lignes, droite=()):
    """Tableau Markdown; `droite` : rangs des colonnes alignées à droite (les nombres)."""
    regle = ["---:" if i in droite else "---" for i in range(len(entetes))]
    sortie = ["| " + " | ".join(entetes) + " |", "| " + " | ".join(regle) + " |"]
    sortie += ["| " + " | ".join(str(c) for c in ligne) + " |" for ligne in lignes]
    return "\n".join(sortie)


def a_mesurer(commande, quoi="cette mesure"):
    return f"*À mesurer : {quoi}.* Commande qui produit le fichier manquant : `{commande}`"


def pluriel(n, singulier, pluriel_=None):
    """« 1 passage », « 2 passages », « 0 passage » (en français, zéro reste au singulier)."""
    return f"{n} {singulier if n < 2 else (pluriel_ or singulier + 's')}"


def cadence(x):
    """15.0 -> « 15 », 3.75 -> « 3,75 »."""
    return nombre(x, 2).rstrip("0").rstrip(",")


def libelle_types(types):
    return ", ".join(LIBELLES_DEFAUT.get(t, t) for t in types) or "aucun"


def libelle_camera(nom):
    return nom.replace("camera_", "caméra ")


class Mesures:
    """Accès aux fichiers de mesures; un fichier absent vaut None (et donnera « à mesurer »)."""

    def __init__(self, decoupage=DECOUPAGE_PAR_DEFAUT, resultats=RESULTATS, medias=MEDIAS, racine=RACINE):
        self.decoupage, self.resultats, self.medias, self.racine = decoupage, Path(resultats), Path(medias), Path(racine)
        self.base = self.racine         # dossier de la page en cours : les liens sont écrits par rapport à lui

    def lire(self, nom, commun=False):
        fichier = self.resultats / nom if commun else self.resultats / self.decoupage / nom
        return json.loads(fichier.read_text()) if fichier.exists() else None

    def chemin_media(self, *morceaux):
        """Chemin d'un média tel qu'il s'écrit dans la page en cours (relatif à son dossier), ou None s'il manque."""
        fichier = self.medias.joinpath(*morceaux)
        if not fichier.exists():
            return None
        try:
            dans_le_depot = fichier.relative_to(self.racine)
        except ValueError:
            dans_le_depot = Path("docs", "medias", *morceaux)
        return self.lien(dans_le_depot)

    def lien(self, chemin):
        """Lien vers un fichier du dépôt, écrit par rapport au dossier de la page en cours."""
        return Path(os.path.relpath(self.racine / chemin, self.base)).as_posix()

    def video(self, fichier, description, cible=None):
        """Une vidéo dans la page, ou None si le fichier manque : l'adresse de téléversement si elle est connue
        (GitHub y affiche un lecteur), sinon l'affiche, qui mène au fichier MP4, ou à `cible` quand la même vidéo est
        publiée ailleurs."""
        chemin = self.chemin_media(fichier)
        if not chemin:
            return None
        adresse = self.televersee(fichier)
        if adresse:
            return adresse
        affiche = self.chemin_media(Path(fichier).with_suffix(".jpg").name)
        cible = cible or chemin
        return f"[![{description}]({affiche})]({cible})" if affiche else f"**[▶ {description}]({cible})**"

    def animation(self, fichier, description, passages=None):
        """L'animation WebP d'une vidéo, qui joue seule dans la page, ou None : si elle manque, si l'index ne la
        note pas, si elle ne montre pas les passages attendus, ou si la vidéo a une adresse de téléversement (GitHub
        y affiche alors un lecteur, qu'on préfère). Renvoie (texte de l'image, fiche de l'index)."""
        animation = Path(fichier).with_suffix(".webp").name
        chemin = self.chemin_media(animation)
        fiche = next((x for x in (self.lire_index() or {}).get("medias", []) if x["fichier"] == animation), None)
        if not chemin or not fiche or self.televersee(fichier):
            return None
        if passages is not None and [p["cle"] for p in fiche["passages"]] != [p["cle"] for p in passages]:
            return None
        return f"![{description}]({chemin})", fiche

    def lien_video(self, fichier):
        """Sous une animation : le lien vers la même séquence en vidéo, ou None si le fichier manque."""
        chemin = self.chemin_media(fichier)
        return f"[▶ La même séquence en vidéo, qu'on peut mettre en pause]({chemin})" if chemin else None

    def televersee(self, fichier):
        """Adresse de téléversement d'une vidéo, ou None."""
        return (self.lire_televersements() or {}).get(fichier)

    def lire_televersements(self):
        fichier = self.medias / "televersements.json"
        return json.loads(fichier.read_text()) if fichier.exists() else None

    def adresse_en_ligne(self, *morceaux):
        """Adresse publique d'un média quand le dossier docs/ est servi en ligne (site noté dans
        docs/medias/publication.json), ou None."""
        fichier = self.medias / "publication.json"
        site = (json.loads(fichier.read_text()) if fichier.exists() else {}).get("site")
        if not site or not self.medias.joinpath(*morceaux).exists():
            return None
        return "/".join([site.rstrip("/"), "medias", *morceaux])

    def graphique(self, nom, description, largeur=860):
        """Graphique en deux versions : GitHub affiche celle qui correspond au thème clair ou sombre du lecteur."""
        clair, sombre = self.chemin_media("graphiques", f"{nom}.png"), self.chemin_media("graphiques", f"{nom}_sombre.png")
        if not clair:
            return ""
        source = f'  <source media="(prefers-color-scheme: dark)" srcset="{sombre}">\n' if sombre else ""
        return f'\n\n<picture>\n{source}  <img alt="{description}" src="{clair}" width="{largeur}">\n</picture>'


# ------------------------------------------------------------------ blocs

def vus_et_jamais_vus(e, donnees):
    """Les pièces défectueuses du test, selon que leur type de défaut est montré à l'entraînement ou non :
    ([détectées, passages] des types vus, [détectées, passages] des types jamais vus, noms de ces derniers)."""
    jamais_vus = set(donnees["types_de_defaut_absents_de_l_entrainement"])
    vus, nouveaux = [0, 0], [0, 0]
    for nom, c in e["test_par_type_de_defaut"].items():
        cible = nouveaux if nom in jamais_vus else vus
        cible[0] += c["nok_detectees"]
        cible[1] += c["nok"]
    return vus, nouveaux, jamais_vus


def bloc_en_bref(m, _=None):
    e = m.lire("evaluation.json")
    if not e:
        return a_mesurer("python reproduire.py", "le résumé")
    t, mc, suivi = e["test"], e["test"]["matrice_confusion"], e["suivi"]["ensemble"]
    lignes = [("Passages de test jugés", f"{t['passages']} ({t['nok']} pièces défectueuses, {t['ok']} conformes), "
                                         f"soit {e['vues']['vues']} vues et {nombre(e['images']['images'])} images"),
              ("Pièces défectueuses interceptées (verdict NOK)",
               f"**{sur(mc[NOK][NOK], t['nok'])}** (intervalle à 95{INSECABLE}% : {intervalle(t['rappel_nok_ic95'])})")]
    donnees = m.lire("donnees.json")
    if donnees:
        vus, nouveaux, jamais_vus = vus_et_jamais_vus(e, donnees)
        lignes.append(("… dont défauts d'un type vu à l'entraînement", f"**{sur(*vus)}**"))
        if nouveaux[1]:
            lignes.append((f"… dont défaut d'un type jamais vu à l'entraînement ({libelle_types(sorted(jamais_vus))})",
                           f"**{sur(*nouveaux)}**"))
    lignes += [("Pièces défectueuses acceptées à tort", sur(mc[NOK][OK], t["nok"])),
               ("Pièces conformes acceptées", f"**{sur(mc[OK][OK], t['ok'])}**"),
               ("Pièces conformes rejetées à tort", sur(mc[OK][NOK], t["ok"])),
               ("Pièces « non concluantes » (renvoyées au contrôle manuel)", sur(t["non_concluantes"], t["passages"])),
               ("Suivi : pièces retrouvées, identifiants en trop",
                f"{sur(suivi['pieces_trouvees'], suivi['vues'])} vues, {suivi['id_en_trop']} identifiant en trop")]
    for jeu in ("etape1", JEU_ETAPE2):
        r = m.lire(f"entrainement_{jeu}.json")
        lignes.append((f"{LIBELLES_MODELE[jeu]}, mAP50 sur le test",
                       nombre(r["test"]["map50"], 3) if r else "à mesurer"))
    latences = [(nom, m.lire(f"latence_{nom}.json")) for nom in ("cuda", "mps", "cpu")]
    for _, r in latences:
        if r:
            lignes.append((f"Latence médiane de la chaîne, PyTorch sur {r['appareil']}",
                           f"{nombre(r['latence_ms']['chaine_sans_lecture']['mediane'], 1)} ms par image "
                           f"(budget de cadence : {nombre(r['budget_ms_par_image'], 1)} ms)"))
    if not any(r for _, r in latences):
        lignes.append(("Latence de la chaîne", "à mesurer"))
    direct = m.lire("en_ligne.json")
    if direct:
        i, g, accord = direct["images"], direct["reglages"], direct.get("accord_hors_ligne")
        lignes.append((
            f"Inspection en direct, {g['cameras']} caméras à {cadence(g['cadence'])} images/s, sur {direct['appareil']}",
            f"{nombre(i['traitees'])} images inspectées sur {nombre(i['livrees'])} livrées, latence médiane de bout en "
            f"bout {nombre(direct['latence_ms']['mediane'], 0)} ms"
            + (f", {sur(accord['memes_verdicts'], accord['pieces_comparees'])} verdicts identiques au calcul hors ligne"
               if accord else "")))
    else:
        lignes.append(("Inspection en direct", "à mesurer"))
    plis = m.lire("plis.json", commun=True)
    if plis:
        c, d = plis["pieces_conformes"], plis["pieces_defectueuses"]
        lignes.append((
            f"Validation croisée sur les {len(plis['plis'])} plis officiels",
            f"{sur(c['acceptees'], c['passages'])} pièces conformes acceptées, chacune jugée par un modèle qui n'a jamais vu "
            f"son connecteur; de {d['detectees_min']} à {d['detectees_max']} pièces défectueuses détectées sur "
            f"{d['passages']} selon le pli"))
    else:
        lignes.append(("Validation croisée sur les 4 plis officiels", "à mesurer"))
    ort = m.lire("onnxruntime.json")
    fp32, int8, reference = [(ort or {}).get("variantes", {}).get(cle) or {}
                             for cle in ("onnxruntime_fp32", "onnxruntime_int8", REFERENCE)]
    if all(v.get("latence") for v in (fp32, int8, reference)):
        a = int8["accord_avec_la_reference"]
        ms = [nombre(v["latence"]["chaine_sans_lecture"]["mediane"], 1) for v in (reference, fp32, int8)]
        lignes.append((
            f"Export ONNX Runtime et quantification INT8, sur {ort['materiel']}",
            f"chaîne à {ms[1]} ms par image en FP32 et {ms[2]} ms en INT8, contre {ms[0]} ms pour les poids PyTorch sur "
            f"le même matériel (même exécution qu'ONNX Runtime); en INT8, modèles "
            f"{nombre(_taille(fp32) / _taille(int8), 1)} fois plus petits et "
            f"{sur(a['verdicts_identiques'], a['passages'])} verdicts identiques à la référence"))
    else:
        lignes.append(("Export ONNX Runtime et quantification INT8, sur le processeur", "à mesurer"))
    rt = m.lire("tensorrt.json")
    reference, *precisions = [(rt or {}).get("variantes", {}).get(cle) or {}
                              for cle in (REFERENCE, "tensorrt_fp32", "tensorrt_fp16", "tensorrt_int8")]
    if all(v.get("latence") for v in (reference, *precisions)):
        ms = [nombre(v["latence"]["chaine_sans_lecture"]["mediane"], 1) for v in (reference, *precisions)]
        accords = [sur(v["accord_avec_la_reference"]["verdicts_identiques"], v["accord_avec_la_reference"]["passages"])
                   for v in precisions]
        lignes.append((
            f"Export TensorRT en FP32, FP16 et INT8, sur {rt['materiel']}",
            f"chaîne à {ms[1]} ms par image en FP32, {ms[2]} ms en FP16 et {ms[3]} ms en INT8, contre {ms[0]} ms pour les "
            f"poids PyTorch sur le même GPU (même exécution que TensorRT); verdicts identiques à la référence : "
            f"{accords[0]} en FP32, {accords[1]} en "
            f"FP16 et {accords[2]} en INT8"))
    else:
        lignes.append(("TensorRT FP32, FP16 et INT8 (GPU NVIDIA)",
                       "mesuré en partie, voir « Latence, quantification et TensorRT »" if rt
                       else "à mesurer (aucun GPU NVIDIA sur la machine de mesure)"))
    return tableau(["Mesure sur la partition de test", "Résultat"], lignes)


def _resume_cadence(m, moteur):
    """Ce que le résumé dit d'un banc de quantification, ou None s'il n'a pas tourné : (budget tenu, budget, début de
    la phrase, état du budget). La variante citée suit la règle du protocole de l'étape 5 : parmi celles qui restent
    sous le budget au 95e centile en rendant les verdicts de la référence, le 95e centile le plus bas; à défaut, le
    95e centile le plus bas, pour dire à quelle distance on est resté. Le budget n'est « tenu » que dans le premier cas."""
    banc = _banc(m, moteur)
    variantes = (banc or {}).get("variantes", {})
    reference = (variantes.get(REFERENCE) or {}).get("latence")
    mesurees = {cle: v for cle, v in variantes.items() if cle != REFERENCE and v.get("latence")}
    if not reference or not mesurees:
        return None
    budget = reference["budget_ms_par_image"]

    def p95(cle):
        return mesurees[cle]["latence"]["chaine_sans_lecture"]["p95"]

    def memes_verdicts(cle):
        a = mesurees[cle].get("accord_avec_la_reference")
        return bool(a) and a["passages"] > 0 and a["verdicts_identiques"] == a["passages"]

    cle = min(mesurees, key=lambda c: (not (p95(c) <= budget and memes_verdicts(c)), p95(c)))
    c, a = mesurees[cle]["latence"]["chaine_sans_lecture"], mesurees[cle].get("accord_avec_la_reference")
    verdicts = ("verdicts non comparés" if not a else "mêmes verdicts" if memes_verdicts(cle) else
                f"{sur(a['verdicts_identiques'], a['passages'])} verdicts identiques")
    tenu = p95(cle) <= budget and memes_verdicts(cle)
    etat = (f"**tenu, 95e centile compris** ({nombre(c['p95'], 1)} ms)" if tenu else
            f"tenu au 95e centile ({nombre(c['p95'], 1)} ms), mais pas avec les verdicts de PyTorch" if p95(cle) <= budget
            else "tenu à la médiane, dépassé au 95e centile" if c["mediane"] <= budget else "dépassé, même à la médiane")
    # avec Core ML, « INT8 » ne désigne pas la quantification des autres moteurs : le résumé le dit en quatre mots
    autrement = " (poids 8 bits, calculs FP16)" if cle.endswith("_int8") and "FP16" in banc.get("int8", "") else ""
    return tenu, budget, (f"{banc['materiel'].split(' (')[0]} : {_variante(banc['moteur'], cle)}{autrement} "
                          f"{nombre(c['mediane'], 1)} ms (PyTorch "
                          f"{nombre(reference['chaine_sans_lecture']['mediane'], 1)} ms), {verdicts}; budget"), etat


def bloc_resume(m, _=None):
    """Le résumé du README : les quelques mesures qui disent ce que la chaîne fait et ce qu'elle ne fait pas."""
    e = m.lire("evaluation.json")
    if not e:
        return a_mesurer("python reproduire.py", "le résumé")
    t, mc, suivi = e["test"], e["test"]["matrice_confusion"], e["suivi"]["ensemble"]
    lignes = [("Jeu de test", f"{t['passages']} passages ({t['nok']} pièces défectueuses, {t['ok']} conformes), "
                              f"{e['vues']['vues']} vues, {nombre(e['images']['images'])} images")]
    detail, donnees = "", m.lire("donnees.json")
    if donnees:
        vus, nouveaux, jamais_vus = vus_et_jamais_vus(e, donnees)
        detail = f" : {sur(*vus)} pour les types de défaut vus à l'entraînement"
        if nouveaux[1]:
            detail += f", {sur(*nouveaux)} pour le type jamais vu ({libelle_types(sorted(jamais_vus))})"
    conformes, (rapport_v2, _) = f"**{sur(mc[OK][OK], t['ok'])}**", _v2_adoptee(m)
    if rapport_v2 and rapport_v2["evaluation"][V2]["ok_acceptees"] != mc[OK][OK]:   # étape 9 : la version 2, à côté
        v2, lien = rapport_v2["evaluation"][V2], _v2_lien(m)
        conformes += (f"; **{sur(v2['ok_acceptees'], v2['ok'])}** avec la "
                      + (f"[version 2 de la chaîne]({lien})" if lien else "version 2 de la chaîne"))
    lignes += [("Pièces défectueuses interceptées", f"**{sur(mc[NOK][NOK], t['nok'])}**{detail}"),
               ("Pièces conformes acceptées", conformes),
               ("Suivi", f"pièce retrouvée dans {sur(suivi['pieces_trouvees'], suivi['vues'])} vues, "
                         f"{suivi['id_en_trop']} identifiant en trop")]
    direct = m.lire("en_ligne.json")
    if direct:
        i, g, accord = direct["images"], direct["reglages"], direct.get("accord_hors_ligne")
        lignes.append((f"Inspection en direct, {g['cameras']} caméras à {cadence(g['cadence'])} images/s, "
                       f"sur {direct['appareil']}",
                       f"{nombre(i['traitees'])} images inspectées sur {nombre(i['livrees'])} livrées, latence médiane "
                       f"de bout en bout {nombre(direct['latence_ms']['mediane'], 0)} ms"
                       + (f"; {sur(accord['memes_verdicts'], accord['pieces_comparees'])} verdicts identiques au "
                          "calcul hors ligne" if accord else "")))
        adopte = _resume_traitement_adopte(m)       # étape 22 : le traitement, si sa grille le dit adopté
        if adopte:
            lignes.append(adopte)
    else:
        lignes.append(("Inspection en direct", "à mesurer"))
    cadences = {moteur: _resume_cadence(m, moteur) for moteur in ("tensorrt", "coreml")}
    mesurees = sorted((c for c in cadences.values() if c), key=lambda c: not c[0])   # tri stable : le budget tenu passe devant
    if mesurees:
        phrases, dit = [], None
        for _, budget, debut, etat in mesurees:              # le budget n'est défini qu'une fois, à sa première mention
            definition = "" if budget == dit else f" de {nombre(budget, 1)} ms (3 caméras, 15 images/s)"
            phrases.append(f"{debut}{definition} {etat}.")
            dit = budget
        lignes.append(("Latence médiane de la chaîne par image", " ".join(phrases)))
    if not cadences["tensorrt"]:
        lignes.append(("Latence avec TensorRT (GPU NVIDIA)", "à mesurer"))
    return tableau(["Mesure", "Résultat"], lignes)


def bloc_donnees(m, _=None):
    d = m.lire("donnees.json")
    if not d:
        return a_mesurer("python reproduire.py --jusqua convertir", "le résumé des données")
    lignes = []
    for nom, p in d["partitions"].items():
        pieces = ", ".join(sorted(p["pieces_defectueuses"])) or "—"
        lignes.append((LIBELLES_PARTITION[nom], p["passages"], p["ok"], p["nok"], p["vues"], nombre(p["images"]),
                       pieces, libelle_types(sorted(p["types_de_defaut"]))))
    total = [sum(p[c] for p in d["partitions"].values()) for c in ("passages", "ok", "nok", "vues", "images")]
    toutes = sorted({x for p in d["partitions"].values() for x in p["pieces_defectueuses"]})
    lignes.append(("**total**", total[0], total[1], total[2], total[3], nombre(total[4]),
                   f"{len(toutes)} pièces physiques", ""))
    texte = tableau(["Partition", "Passages", "Conformes", "Défectueux", "Vues", "Images",
                     "Pièces physiques défectueuses", "Types de défaut"], lignes, droite=(1, 2, 3, 4, 5))
    notes = []
    communs = d["pieces_defectueuses_communes"]
    for paire, nom in (("train_test", "dans l'entraînement et dans le test"),
                       ("val_test", "dans la validation et dans le test")):
        if not communs[paire]:
            notes.append(f"Aucune pièce physique défectueuse n'est à la fois {nom}.")
        else:
            notes.append(f"**Attention** : pièces défectueuses à la fois {nom} : {', '.join(communs[paire])}.")
    if communs["train_val"]:
        notes.append(f"Les pièces défectueuses de la validation ({', '.join(communs['train_val'])}) sont aussi dans "
                     "l'entraînement (ce sont d'autres passages des mêmes pièces) : la validation ne sert donc qu'à "
                     "choisir le seuil, jamais à annoncer un résultat.")
    absents = d["types_de_defaut_absents_de_l_entrainement"]
    if absents:
        notes.append(f"Type de défaut absent de l'entraînement et de la validation, présent seulement dans le test : "
                     f"**{libelle_types(absents)}**. Un détecteur supervisé ne l'a donc jamais vu.")
    conditions = d["partitions"]["test"]["conditions"]
    notes.append("Conditions du test : " + "; ".join(
        f"{LIBELLES_CONDITION.get(c, c)} ({pluriel(v['nok'], 'défectueux', 'défectueux')}, {pluriel(v['ok'], 'conforme')})"
        for c, v in conditions.items()) + ".")
    return texte + "\n\n" + "\n".join(f"- {n}" for n in notes)


def bloc_entrainement(m, _=None):
    lignes, classes, entraines = [], [], {}
    for jeu in ("etape1", JEU_ETAPE2, "etape2", "direct"):
        r = m.lire(f"entrainement_{jeu}.json")
        if not r:
            if jeu in ("etape1", JEU_ETAPE2):
                lignes.append((LIBELLES_MODELE[jeu],) + ("à mesurer",) * 9)
            continue
        v, t = r["validation"], r["test"]
        entraines[jeu] = r
        lignes.append((LIBELLES_MODELE[jeu], nombre(r["parametres"]), f"{r['taille']} px", r["lot"],
                       f"{r['epoques_faites']} (max. {r['epoques_demandees']}, patience {r['patience']})",
                       f"{nombre(r['duree_min'], 1)} min",
                       f"{nombre(v['map50'], 3)} / {nombre(v['map50_95'], 3)}",
                       f"{nombre(t['map50'], 3)} / {nombre(t['map50_95'], 3)}",
                       nombre(t["precision"], 3), nombre(t["rappel"], 3)))
        par_classe = t.get("par_classe") or {}
        for nom, c in (par_classe.items() if len(par_classe) > 1 else ()):
            classes.append((LIBELLES_MODELE[jeu], LIBELLES_CLASSE.get(nom, nom), nombre(c["ap50"], 3),
                            nombre(c["ap50_95"], 3)))
    texte = tableau(["Modèle (YOLO26n)", "Paramètres", "Image", "Lot", "Époques", "Durée", "mAP50 / mAP50-95 validation",
                     "mAP50 / mAP50-95 test", "Précision test", "Rappel test"], lignes,
                    droite=(1, 2, 3, 4, 5, 6, 7, 8, 9))
    if entraines:
        def commun(cle, ecrire=str):
            """Un réglage d'entraînement, et les modèles qui s'en écartent : rien n'est prêté à un modèle qui ne l'a
            pas eu."""
            base = next(iter(entraines.values()))[cle]
            autres = [f"{ecrire(r[cle])} pour « {LIBELLES_MODELE[jeu]} »" for jeu, r in entraines.items() if r[cle] != base]
            return ecrire(base) + (f" ({'; '.join(autres)})" if autres else "")
        texte += (f"\n\nMatériel d'entraînement : {commun('appareil')}. Graine {commun('graine')}, poids de départ "
                  f"{commun('modele_de_depart', lambda x: f'`{x}`')} (préentraînés sur COCO). « Lot » : images par pas "
                  "d'entraînement. « Patience » : nombre d'époques sans progrès sur la validation avant l'arrêt "
                  "anticipé; les poids gardés sont ceux de l'époque où le mAP50-95 de validation est le plus haut.")
    if classes:
        texte += ("\n\nPrécision moyenne par classe sur le test (une classe sans exemple d'entraînement ne peut pas "
                  "être apprise et tire la moyenne vers le bas) :\n\n"
                  + tableau(["Modèle", "Classe", "AP50 test", "AP50-95 test"], classes, droite=(2, 3)))
    return texte + m.graphique("entrainement", "Courbes de mAP sur la validation pendant l'entraînement des deux détecteurs")


def bloc_seuil(m, _=None):
    e = m.lire("evaluation.json")
    if not e:
        return a_mesurer("python scripts/evaluer_passages.py", "le seuil")
    s, r = e["seuil"], e["reglages"]
    return (f"Seuil de décision : **{score(s['seuil'])}**, choisi sur la validation seulement "
            f"({s['passages_nok']} passages défectueux, {s['passages_ok']} conformes) : c'est le milieu entre le score de la "
            f"pièce défectueuse la moins suspecte ({score(s['plus_basse_nok'])}) et celui de la pièce conforme la plus "
            f"suspecte ({score(s['plus_haute_ok_dessous'])}). Réglages fixés avant de regarder le test : suiveur "
            f"« {LIBELLES_SUIVEUR.get(r['suiveur'], r['suiveur'])} », moyenne des {r['k']} images les plus suspectes, "
            f"vue concluante à partir de {r['min_images']} images suivies, fusion des caméras par le "
            f"{'maximum' if r['regle_fusion'] == 'max' else r['regle_fusion']}.")


def _ventilation(table, libelles, entete):
    lignes = []
    for nom, c in table.items():
        lignes.append((libelles.get(nom, nom), sur(c["nok_detectees"], c["nok"]) if c["nok"] else "—", c["nok_acceptees"],
                       sur(c["ok_acceptees"], c["ok"]) if c["ok"] else "—", c["ok_rejetees"],
                       c["nok_non_concluantes"] + c["ok_non_concluantes"]))
    return tableau([entete, "Défectueuses détectées", "Défectueuses acceptées à tort", "Conformes acceptées",
                    "Conformes rejetées à tort", "Non concluantes"], lignes, droite=(1, 2, 3, 4, 5))


def _lecture_des_erreurs(e):
    """Les erreurs du test, dites en clair : quels défauts sont passés, et ce qui a fait rejeter une bonne pièce.
    Sans cette lecture, le tableau par condition laisserait croire que la vitesse du convoyeur cause des erreurs
    qui viennent en fait du type de défaut."""
    lignes = e.get("passages_test") or []
    manquees = [l for l in lignes if l["verite"] == NOK and l["verdict"] == OK]
    rejetees = [l for l in lignes if l["verite"] == OK and l["verdict"] == NOK]
    phrases = []
    if manquees:
        types, conditions = {}, {}
        for l in manquees:
            types[libelle_types(l["types_defaut"])] = types.get(libelle_types(l["types_defaut"]), 0) + 1
            conditions[l["condition"]] = conditions.get(l["condition"], 0) + 1
        detail_types = ", ".join(f"{n} de type « {nom} »" for nom, n in sorted(types.items()))
        detail_conditions = ", ".join(f"{n} en condition « {LIBELLES_CONDITION.get(c, c)} »" for c, n in sorted(conditions.items()))
        pieces = ", ".join(sorted({l["groupe"] for l in manquees}))
        plus_haut, seuil = max(l["score"] or 0 for l in manquees), e["seuil"]["seuil"]
        lecture = ("loin sous le seuil : le détecteur ne voit rien, il n'hésite pas" if plus_haut < seuil / 2 else
                   "proche du seuil : une partie de ces erreurs tient au réglage du seuil")
        phrases.append(f"{pluriel(len(manquees), 'pièce défectueuse acceptée', 'pièces défectueuses acceptées')} à tort : "
                       f"{detail_types} (pièce physique {pieces}); {detail_conditions}. Le plus haut score parmi elles "
                       f"est {score(plus_haut)} pour un seuil de {score(seuil)}, {lecture}.")
    for l in rejetees:
        annonce = LIBELLES_CLASSE.get(l["type_predit"], l["type_predit"] or "défaut")
        phrases.append(f"Pièce conforme rejetée à tort : condition « {LIBELLES_CONDITION.get(l['condition'], l['condition'])} », "
                       f"défaut annoncé « {annonce} » par la {libelle_camera(l['camera_decisive'])}, score "
                       f"{score(l['score'])} (passage `{l['cle']}`).")
    return ("**Lecture des erreurs.** " + " ".join(phrases)) if phrases else ""


def bloc_verdicts(m, _=None):
    e = m.lire("evaluation.json")
    if not e:
        return a_mesurer("python scripts/evaluer_passages.py", "l'évaluation par pièce")
    t, mc = e["test"], e["test"]["matrice_confusion"]
    matrice = tableau(["Vérité ↓ · verdict →", "OK", "NOK", "Non concluant", "Total"],
                      [(f"**pièce {'conforme' if v == OK else 'défectueuse'}**", mc[v][OK], mc[v][NOK],
                        mc[v][NON_CONCLUANT], sum(mc[v].values())) for v in (OK, NOK)], droite=(1, 2, 3, 4))
    taux = tableau(["Mesure par pièce (test)", "Valeur", "Intervalle à 95 % (Wilson)"], [
        ("Rappel des pièces défectueuses", f"{pourcent(t['rappel_nok'])} ({sur(mc[NOK][NOK], t['nok'])})",
         intervalle(t["rappel_nok_ic95"])),
        ("Précision du verdict NOK", pourcent(t["precision_nok"]), "—"),
        ("Taux de rejet des pièces conformes", f"{pourcent(t['taux_rejet_ok'])} ({sur(mc[OK][NOK], t['ok'])})",
         intervalle(t["taux_rejet_ok_ic95"])),
        ("AUROC du score par pièce", nombre(t["auroc"], 2), "—"),
    ], droite=(1, 2))
    morceaux = ["**Matrice de confusion par pièce**", matrice, taux + m.graphique(
        "verdicts", "Verdicts par type de défaut et par condition de prise de vue"),
        _lecture_des_erreurs(e),
        "**Par type de défaut**", _ventilation(e["test_par_type_de_defaut"], LIBELLES_DEFAUT, "Type de défaut (vérité)"),
        "**Par condition de prise de vue**", _ventilation(e["test_par_condition"], LIBELLES_CONDITION, "Condition"),
        "**Par pièce physique**", _ventilation({k: v for k, v in e["test_par_piece_physique"].items() if v["nok"]},
                                               {}, "Pièce défectueuse (numéro)")]
    types = e.get("matrice_par_type")
    if types:
        colonnes = list(next(iter(types.values())))
        lignes = [(f"**{LIBELLES_CLASSE.get(v, 'pièce conforme' if v == OK else v)}**",
                   *[ligne[c] for c in colonnes]) for v, ligne in types.items()]
        morceaux += ["**Le type annoncé est-il le bon ?** (ligne : vérité; colonne : ce que le système annonce)",
                     tableau(["Vérité ↓ · annonce →"] + [LIBELLES_CLASSE.get(c, ANNONCES.get(c, c)) for c in colonnes],
                             lignes, droite=tuple(range(1, len(colonnes) + 1)))]
    morceaux.append((m.graphique("scores", "Score de chaque passage de test, comparé au seuil")
                     + m.graphique("seuil", "Erreurs sur le test en fonction du seuil")).strip())
    return "\n\n".join(x for x in morceaux if x)


def bloc_vues_images(m, _=None):
    e = m.lire("evaluation.json")
    if not e:
        return a_mesurer("python scripts/evaluer_passages.py", "l'évaluation par vue et par image")
    v, i = e["vues"], e["images"]
    loc = i["localisation"]
    lignes = [
        ("Vues (une caméra, un passage)", v["vues"]),
        ("Vues où un défaut est annoté", v["avec_defaut_annote"]),
        ("… signalées par le système", sur(v["defaut_annote_et_signale"], v["avec_defaut_annote"])),
        ("Vues sans défaut annoté", v["sans_defaut_annote"]),
        ("… signalées à tort", sur(v["sans_defaut_mais_signalee"], v["sans_defaut_annote"])),
        ("Vues non concluantes", v["non_concluantes"]),
        ("AUROC du score par vue", f"{nombre(v['auroc'], 2)} (intervalle à 95{INSECABLE}% : "
                                   f"{nombre(v['auroc_ic95'][0], 2)} à {nombre(v['auroc_ic95'][1], 2)})"),
        ("Images de test", nombre(i["images"])),
        ("AUROC de la confiance par image", nombre(i["auroc"], 2)),
        ("Images avec défaut annoté où la pièce est suivie", sur(nombre(loc["piece_suivie"]),
                                                               nombre(loc["images_avec_defaut_annote"]))),
        ("Images avec défaut annoté où un défaut est signalé", sur(nombre(loc["defaut_signale"]),
                                                                 nombre(loc["images_avec_defaut_annote"]))),
        ("… dont au bon endroit (la boîte prédite touche la boîte annotée)",
         sur(nombre(loc["defaut_signale_au_bon_endroit"]), nombre(loc["defaut_signale"]))),
    ]
    return tableau(["Mesure (test)", "Valeur"], lignes, droite=(1,))


def _ligne_suivi(nom, s):
    return (nom, sur(s["pieces_trouvees"], s["vues"]), s["pieces_manquees"], s["id_en_trop"], s["changements_id"],
            s["fausses_pistes"], pourcent(s["precision_pistes"], 1), pourcent(s["rappel_pieces"], 1),
            pourcent(s["couverture_images"], 1))


ENTETES_SUIVI = ["Pièces retrouvées", "Pièces manquées", "Identifiants en trop", "Changements d'identifiant",
                 "Fausses pistes", "Précision des pistes", "Rappel des pièces", "Images couvertes"]


def bloc_suivi(m, _=None):
    e = m.lire("evaluation.json")
    if not e:
        return a_mesurer("python scripts/evaluer_passages.py", "l'évaluation du suivi")
    s = e["suivi"]
    lignes = [_ligne_suivi("**toutes les vues de test**", s["ensemble"])]
    lignes += [_ligne_suivi(LIBELLES_CONDITION.get(c, c), v) for c, v in s["par_condition"].items()]
    lignes += [_ligne_suivi(libelle_camera(c), v) for c, v in s["par_camera"].items()]
    return tableau(["Vues"] + ENTETES_SUIVI, lignes, droite=tuple(range(1, 9)))


def _lecture_des_suiveurs(suiveurs):
    """Ce que le tableau dit, en mots : où un suiveur coupe la piste, et ce que le suivi change au verdict."""
    phrases = []
    for nom, s in suiveurs.items():
        e = s["suivi"]["ensemble"]
        if e["changements_id"] and "changements_id_au_bord" in e:
            n, au_bord = e["changements_id"], e["changements_id_au_bord"]
            titre = f"**Où {LIBELLES_SUIVEUR.get(nom, nom)} coupe la piste.**"
            if not au_bord:
                phrases.append(f"{titre} Aucun de ses {n} changements d'identifiant ne survient pendant que la pièce "
                               "touche le bord de l'image.")
                continue
            compte = (f"Ses {n} changements d'identifiant surviennent tous" if au_bord == n else
                      f"Sur ses {n} changements d'identifiant, {au_bord} survien{'nen' if au_bord > 1 else ''}t")
            phrases.append(f"{titre} {compte} pendant que la pièce touche le bord de l'image : elle entre dans le "
                           "champ ou en sort, et sa boîte change de taille d'une image à l'autre.")
    verdicts = {(s["verdicts"]["nok_detectees"], s["verdicts"]["ok_acceptees"]) for s in suiveurs.values()}
    if len(verdicts) == 1 and len(suiveurs) > 1:
        phrases.append(
            f"**Ce que le suivi change au verdict.** Rien, sur ce jeu de données : les {len(suiveurs)} variantes "
            "rendent les mêmes verdicts, y compris « aucun suivi », qui garde simplement la détection la plus "
            "confiante de chaque image. C'est attendu, puisqu'une seule pièce traverse le champ à chaque passage. "
            "Le suivi sert à compter chaque pièce une seule fois : sur une ligne où les pièces se suivent, chaque "
            "identifiant en trop serait une pièce comptée deux fois.")
    return ("\n\n" + "\n\n".join(phrases)) if phrases else ""


def bloc_suiveurs(m, _=None):
    r = m.lire("suiveurs.json")
    if not r:
        return a_mesurer("python scripts/comparer_suiveurs.py", "la comparaison des suiveurs")
    lignes = []
    for nom, s in r["suiveurs"].items():
        v = s["verdicts"]
        lignes.append(_ligne_suivi(LIBELLES_SUIVEUR.get(nom, nom), s["suivi"]["ensemble"])
                      + (f"{nombre(s['microsecondes_par_image'], 1)} µs", sur(v["nok_detectees"], v["nok"]),
                         sur(v["ok_acceptees"], v["ok"])))
    texte = tableau(["Suiveur"] + ENTETES_SUIVI + ["Temps du suiveur par image", "Défectueuses détectées",
                                                   "Conformes acceptées"], lignes, droite=tuple(range(1, 12)))
    texte += _lecture_des_suiveurs(r["suiveurs"])
    cadences = r.get("cadence")
    if cadences:
        noms = list(next(iter(cadences.values())))
        suivies, verdicts = [], []
        for n, cellules in cadences.items():
            premiere = cellules[noms[0]]
            titre = (("toutes les images" if str(n) == "1" else f"1 image sur {n}")
                     + f" ({cadence(premiere['images_par_seconde'])} images/s)")
            suivies.append((titre, *[sur(cellules[x]["suivi"]["pieces_trouvees"], cellules[x]["suivi"]["vues"])
                                     for x in noms]))
            verdicts.append((titre, *[
                f"{cellules[x]['verdicts']['nok_detectees']} · {cellules[x]['verdicts']['nok_acceptees']} · "
                f"{cellules[x]['verdicts']['nok_non_concluantes'] + cellules[x]['verdicts']['ok_non_concluantes']}"
                for x in noms]))
        entetes = ["Cadence simulée"] + [LIBELLES_SUIVEUR.get(x, x) for x in noms]
        droite = tuple(range(1, len(noms) + 1))
        texte += ("\n\n**Convoyeur plus rapide, simulé en ne gardant qu'une image sur N** (le seuil reste celui de la "
                  "cadence réelle).\n\nVues où la pièce est retrouvée :\n\n" + tableau(entetes, suivies, droite)
                  + "\n\nPièces défectueuses détectées · acceptées à tort · passages non concluants :\n\n"
                  + tableau(entetes, verdicts, droite))
    return texte + m.graphique("suiveurs", "Suivi et verdicts selon la cadence simulée, pour chaque suiveur")


def _lecture_de_la_cascade(m, r):
    """Pour le README : ce que la cascade rapporte vraiment, mesuré contre un seul détecteur sur l'image complète.
    Le choix des deux modèles a été fait avant cette mesure; la phrase dit ce que la mesure montre, sans l'embellir."""
    variantes = (r or {}).get("groupes", {}).get("etapes") or []
    cascade = next((v for v in variantes if v.get("reference")), None)
    seul = next((v for v in variantes if not v.get("reference") and not v.get("a_mesurer")), None)
    if not cascade or not seul:
        return a_mesurer("python reproduire.py --ablations", "la comparaison avec un seul détecteur sur l'image complète")

    def bilan(v):
        return (f"{sur(v['nok_detectees'], v['nok'])} pièces défectueuses détectées et "
                f"{sur(v['ok_rejetees'], v['ok'])} conforme{'s' if v['ok_rejetees'] > 1 else ''} "
                f"rejetée{'s' if v['ok_rejetees'] > 1 else ''} à tort")

    gain_detection = cascade["nok_detectees"] - seul["nok_detectees"]
    gain_rejet = seul["ok_rejetees"] - cascade["ok_rejetees"]
    if gain_detection == 0 and gain_rejet == 0:
        constat = "Sur ce test, les deux approches font jeu égal par pièce; la cascade reste la chaîne publiée."
    elif gain_detection <= 0 and gain_rejet <= 0:
        constat = ("Sur ce test, la cascade ne fait donc pas mieux par pièce. Elle reste la chaîne publiée : la changer "
                   "après coup reviendrait à régler le système sur le test.")
    elif gain_detection >= 0 and gain_rejet >= 0:
        constat = "Sur ce test, la cascade fait donc mieux par pièce."
    else:
        constat = ("Sur ce test, aucune des deux approches ne l'emporte donc sur les deux types d'erreur; la cascade "
                   "reste la chaîne publiée.")
    return (f"Mesuré ensuite sur le test ([ablations]({m.lien('docs/resultats.md')}"
            f"#ce-que-rapporte-chaque-choix-de-conception)) : la cascade, {bilan(cascade)}; un seul détecteur "
            f"(« {seul['variante']} »), {bilan(seul)}. {constat}")


def bloc_ablations(m, section=None):
    r = m.lire("ablations.json")
    if section == "cascade":
        return _lecture_de_la_cascade(m, r)
    if not r:
        return a_mesurer("python scripts/ablations.py", "les ablations")
    morceaux = []
    for groupe, variantes in r["groupes"].items():
        titre, colonne = LIBELLES_GROUPE.get(groupe, (groupe, "variante"))
        lignes = []
        for v in variantes:
            nom = " + ".join(libelle_camera(c) for c in v["variante"].split(" + ")) if groupe == "cameras" else v["variante"]
            if v.get("a_mesurer"):
                lignes.append((nom,) + ("à mesurer",) * 6)
                continue
            nom = f"**{nom}** (chaîne publiée)" if v["reference"] else nom
            lignes.append((nom, score(v["seuil"]), sur(v["nok_detectees"], v["nok"]), v["nok_acceptees"],
                           sur(v["ok_rejetees"], v["ok"]), v["nok_non_concluantes"] + v["ok_non_concluantes"],
                           nombre(v["auroc"], 2)))
        morceaux.append(f"**{titre}**\n\n" + tableau(
            [colonne.capitalize(), "Seuil (validation)", "Défectueuses détectées", "Défectueuses acceptées à tort",
             "Conformes rejetées à tort", "Non concluantes", "AUROC"], lignes, droite=(1, 2, 3, 4, 5, 6)))
        for v in variantes:
            if not v.get("a_mesurer") and v["seuil"] == 0:
                morceaux[-1] += (f"\n\n*« {v['variante']} » : seuil de {score(0.0)}. Sur la validation, cette règle ne sépare "
                                 "pas les pièces défectueuses des conformes; avec un seuil nul, toutes les pièces sont "
                                 "rejetées.*")
        if groupe == "cameras":
            morceaux[-1] += m.graphique("cameras", "Pièces défectueuses détectées selon les caméras utilisées")
    return "\n\n".join(morceaux + [_lecture_des_ablations(r)])


def _lecture_des_ablations(r):
    """Dit, à partir des mêmes chiffres, quelles variantes font au moins aussi bien que la chaîne publiée sur les
    deux types d'erreur et mieux sur au moins un : le lecteur n'a pas à les chercher dans neuf tableaux."""
    reference = next(v for variantes in r["groupes"].values() for v in variantes if v.get("reference"))
    base = (reference["nok_detectees"], reference["ok_rejetees"])
    devant = []
    for variantes in r["groupes"].values():
        for v in variantes:
            if v.get("a_mesurer") or v.get("reference") or (v["nok_detectees"], v["ok_rejetees"]) == base:
                continue
            if (v["nok_detectees"] >= base[0] and v["ok_rejetees"] <= base[1] and v["nok_non_concluantes"]
                    + v["ok_non_concluantes"] <= reference["nok_non_concluantes"] + reference["ok_non_concluantes"]):
                devant.append(v)
    publiee = (f"{sur(base[0], reference['nok'])} défectueuses détectées, {sur(base[1], reference['ok'])} "
               f"conforme{'s' if base[1] > 1 else ''} rejetée{'s' if base[1] > 1 else ''} à tort, AUROC "
               f"{nombre(reference['auroc'], 2)}")
    if not devant:
        return (f"**Lecture.** Sur ce test, aucune variante ne fait au moins aussi bien que la chaîne publiée ({publiee}) "
                "sur les deux types d'erreur et mieux sur au moins un.")
    liste = "; ".join(f"*{v['variante']}* ({sur(v['nok_detectees'], v['nok'])} détectées, {v['ok_rejetees']} "
                      f"rejetée{'s' if v['ok_rejetees'] > 1 else ''} à tort, AUROC {nombre(v['auroc'], 2)})" for v in devant)
    ecart = max(v["nok_detectees"] - base[0] + base[1] - v["ok_rejetees"] for v in devant)
    une = len(devant) == 1
    return (f"**Lecture.** Sur ce test, {len(devant)} variante{'' if une else 's'} "
            f"{'fait' if une else 'font'} au moins aussi bien que la chaîne publiée ({publiee}) sur les deux types "
            f"d'erreur, et mieux sur au moins un : {liste}. L'écart est de {ecart} pièce{'s' if ecart > 1 else ''} au plus "
            f"sur {reference['nok'] + reference['ok']} : c'est trop peu pour départager ces variantes.")


def bloc_plis(m, _=None):
    r = m.lire("plis.json", commun=True)
    if not r:
        return a_mesurer("python reproduire.py --plis", "la validation croisée sur les 4 plis officiels")
    lignes = []
    for nom, p in r["plis"].items():
        lignes.append((nom.rsplit("_", 1)[-1].replace("fold", "pli "), score(p["seuil"]), sur(p["nok_detectees"], p["nok"]),
                       p["nok_acceptees"], sur(p["ok_acceptees"], p["ok"]), p["ok_rejetees"],
                       p["nok_non_concluantes"] + p["ok_non_concluantes"], nombre(p["auroc"], 2),
                       sur(p["suivi"]["pieces_trouvees"], p["suivi"]["vues"]), p["suivi"]["id_en_trop"]))
    c, d = r["pieces_conformes"], r["pieces_defectueuses"]
    texte = tableau(["Pli", "Seuil", "Défectueuses détectées", "Défectueuses acceptées à tort", "Conformes acceptées",
                     "Conformes rejetées à tort", "Non concluantes", "AUROC", "Pièces retrouvées (vues)",
                     "Identifiants en trop"], lignes, droite=tuple(range(1, 10)))
    texte += (f"\n\n- **Pièces conformes, connecteur jamais vu par le modèle qui les juge** : {sur(c['acceptees'], c['passages'])} "
              f"acceptées, {c['rejetees']} rejetée{'s' if c['rejetees'] > 1 else ''} à tort, {c['non_concluantes']} non "
              f"concluante{'s' if c['non_concluantes'] > 1 else ''} (taux de rejet : "
              f"{pourcent(c['taux_de_rejet'])}, intervalle à 95{INSECABLE}% : {intervalle(c['taux_de_rejet_ic95'])}).\n"
              f"- **Pièces défectueuses** (les mêmes {d['passages']} passages, jugés par 4 modèles entraînés séparément) : "
              f"de {d['detectees_min']} à {d['detectees_max']} détectées selon le pli; {d['detectees_par_les_4_modeles']} "
              f"détectées par les 4 modèles, {d['detectees_par_aucun_modele']} par aucun.")
    types = [(libelle_types(nom.split("+")), t["passages"], t["detectes_par_les_4"], t["detectes_par_aucun"],
              " · ".join(str(n) for n in t["detections_par_pli"])) for nom, t in d["par_type_de_defaut"].items()]
    return texte + "\n\n" + tableau(["Type de défaut", "Passages", "Détectés par les 4 modèles", "Détectés par aucun",
                                     "Détections par pli"], types, droite=(1, 2, 3, 4))


def _ligne_latence(nom, appareil, l, budget):
    c = l["chaine_sans_lecture"]
    return (nom, appareil, nombre(l["etape1"]["mediane"], 1), nombre(l["recadrage"]["mediane"], 1),
            nombre(l["etape2"]["mediane"], 1), f"**{nombre(c['mediane'], 1)}**", nombre(c["p95"], 1),
            nombre(1000 / c["mediane"], 1), "oui" if c["p95"] <= budget else "non")


def _banc(m, moteur):
    """Le rapport d'un banc de quantification, ou None s'il manque ou s'il vient d'un essai rapide (`--limite`), qui
    n'est pas une mesure à publier."""
    banc = m.lire(f"{moteur}.json")
    return None if not banc or banc.get("limite_vues") else banc


def _variante(moteur, cle):
    """« Core ML FP16 », « TensorRT INT8 » : le nom d'une variante tel qu'il s'écrit dans les pages."""
    return f"{MOTEURS[moteur]['nom']} {cle.rsplit('_', 1)[-1].upper()}"


def _materiel(banc, cle):
    """Le matériel d'une variante : celui du moteur, ou celui de la référence PyTorch quand le banc en note un autre."""
    return banc.get("materiel_de_la_reference", banc["materiel"]) if cle == REFERENCE else banc["materiel"]


def bloc_latence(m, _=None):
    lignes, budget, images_du_banc = [], None, set()
    for nom in ("mps", "cpu", "cuda"):
        r = m.lire(f"latence_{nom}.json")
        if r:
            budget = r["budget_ms_par_image"]
            images_du_banc.add(r["latence_ms"].get("images"))
            lignes.append(_ligne_latence("PyTorch FP32", r["appareil"], r["latence_ms"], budget))
    if not lignes:
        lignes.append(("PyTorch FP32", "machine de mesure", *["à mesurer" if i == 3 else "—" for i in range(7)]))
    vide = ["à mesurer" if i == 3 else "—" for i in range(7)]
    deja = {ligne[1] for ligne in lignes}         # matériels dont la latence PyTorch est déjà dans le tableau
    remesures = []                                # références PyTorch des bancs, laissées hors du tableau
    for moteur, attendues, materiel in (("onnxruntime", ("fp32", "fp16", "int8"), "processeur"),
                                        ("tensorrt", ("fp32", "fp16", "int8"), "GPU NVIDIA"),
                                        ("coreml", ("fp32", "fp16", "int8"), "Mac à puce Apple")):
        banc, nom = _banc(m, moteur), MOTEURS[moteur]["nom"]
        variantes = (banc or {}).get("variantes", {})
        if not variantes:
            lignes += [(f"{nom} {p.upper()}", materiel, *vide) for p in attendues]
            continue
        for cle, v in variantes.items():
            libelle, ou = "PyTorch FP32" if cle == REFERENCE else _variante(moteur, cle), _materiel(banc, cle)
            if cle == REFERENCE and ou in deja:
                if v.get("latence"):                   # même matériel que la ligne PyTorch, mais une autre exécution
                    remesures.append((ou, v["latence"]["chaine_sans_lecture"]["mediane"], v["latence"].get("images")))
                continue
            if v.get("latence"):
                budget = v["latence"]["budget_ms_par_image"]
                lignes.append(_ligne_latence(libelle, ou, v["latence"], budget))
            else:
                lignes.append((libelle, ou, *[f"échec : {v.get('echec', '')[:80]}" if i == 3 else "—"
                                              for i in range(7)]))
    rt = m.lire("tensorrt.json")
    entetes = ["Moteur", "Matériel", "Étape 1 (ms)", "Recadrage (ms)", "Étape 2 (ms)", "Chaîne, médiane (ms)",
               "Chaîne, p95 (ms)", "Images/s", f"Tient le budget au p95{INSECABLE}?"]
    texte = tableau(entetes, lignes, droite=(2, 3, 4, 5, 6, 7))
    if budget is None:
        texte += "\n\n" + a_mesurer("python scripts/mesurer_latence.py", "la latence PyTorch")
    else:
        texte += (f"\n\nBudget de cadence : {nombre(budget, 1)} ms par image. C'est le temps dont dispose un seul "
                  "accélérateur pour suivre 3 caméras à 15 images/s traitées en série; une chaîne ne le tient que si son "
                  "95e centile reste dessous. Lot de 1, images déjà en mémoire, premières images d'échauffement exclues; "
                  "une latence ne se compare que sur le même matériel.")
        if remesures:
            # la même grandeur, mesurée deux fois : dire d'où vient chaque nombre, pour qu'aucun ne paraisse contredire l'autre
            du_banc = images_du_banc - {None}
            tableau_ = (f" ({nombre(du_banc.pop())} images par matériel)" if len(du_banc) == 1 else "")
            texte += (f" Les lignes PyTorch du tableau viennent du banc de latence{tableau_}. "
                      + ("Le banc de quantification remesure" if len(remesures) == 1 else
                         "Chaque banc de quantification remesure")
                      + " les poids PyTorch dans sa propre exécution : "
                      + "; ".join(f"{nombre(mediane, 1)} ms de médiane sur {materiel}"
                                  + (f", sur {nombre(images)} images" if images else "")
                                  for materiel, mediane, images in remesures)
                      + (". Ce sont deux exécutions distinctes" if len(remesures) == 1 else
                         ". Le banc de latence et chaque banc de quantification sont des exécutions distinctes")
                      + " : pour un même matériel, leurs médianes diffèrent, et "
                        "chaque variante quantifiée se compare à la référence de son propre banc.")
        direct = m.lire("en_ligne.json")
        if direct and direct["lots"]["inference_ms"]:
            i, g, lots = direct["images"], direct["reglages"], direct["lots"]
            texte += (f"\n\nCe tableau mesure une image à la fois. En direct, les images passent par lots : "
                      f"{nombre(lots['inference_ms']['mediane'], 0)} ms pour {nombre(lots['taille_moyenne'], 1)} images "
                      f"en moyenne, soit {nombre(lots['inference_ms']['mediane'] / lots['taille_moyenne'], 1)} ms par "
                      f"image. Sur le flux de {g['cameras']} caméras à {cadence(g['cadence'])} images/s, "
                      f"{nombre(i['traitees'])} images sur {nombre(i['livrees'])} sont passées dans les deux modèles "
                      f"(voir [Inspection en direct]({m.lien('docs/fonctionnement.md')}#inspection-en-direct)).")
    if not rt:
        texte += ("\n\n**TensorRT : à mesurer.** La machine de mesure n'a pas de GPU NVIDIA. Le banc est prêt "
                  "(`scripts/banc_tensorrt.py`) et le notebook `notebooks/vigieligne_kaggle_t4.ipynb` le lance tel quel "
                  "sur un GPU T4 gratuit; il écrit `resultats/" + m.decoupage + "/tensorrt.json`, que ce tableau relit.")
    return texte + m.graphique("latence", "Latence de la chaîne par étape, comparée au budget de cadence")


def _taille(v):
    return v["etape1"]["taille_mo"] + v["etape2"]["taille_mo"]


def _lecture_du_budget(banc, budget, debut=None):
    """Dit quelles variantes d'un banc tiennent le budget de cadence, à la médiane puis au 95e centile : une latence
    médiane sous le budget ne suffit pas si une image sur vingt le dépasse."""
    mesurees = [("les poids PyTorch" if cle == REFERENCE else cle.rsplit("_", 1)[-1].upper(),
                 v["latence"]["chaine_sans_lecture"]) for cle, v in banc["variantes"].items() if v.get("latence")]
    if not budget or not mesurees:
        return ""

    def liste(noms):
        return noms[0] if len(noms) == 1 else ", ".join(noms[:-1]) + " et " + noms[-1]

    a_la_mediane = [nom for nom, l in mesurees if l["mediane"] <= budget]
    au_p95 = [nom for nom, l in mesurees if l["p95"] <= budget]
    debut = debut or f" Budget de cadence de {nombre(budget, 1)} ms par image, sur ce matériel : "
    if not a_la_mediane:
        return debut + "aucune variante ne le tient, même à la médiane."
    if len(au_p95) == len(mesurees):
        return debut + "toutes les variantes le tiennent, 95e centile compris."
    texte = debut + ("toutes les variantes le tiennent à la médiane" if len(a_la_mediane) == len(mesurees)
                     else f"tenu à la médiane par {liste(a_la_mediane)}")
    return texte + (f", et au 95e centile par {liste(au_p95)} seulement." if au_p95
                    else ", mais dépassé au 95e centile par toutes les variantes.")


def _lecture_coreml(banc, lecture):
    """La lecture de la mesure Core ML selon la grille fixée dans configs/latence_coreml.toml, en une phrase."""
    def liste(cles):
        noms = [_variante(banc["moteur"], cle) for cle in cles]
        return noms[0] if len(noms) == 1 else ", ".join(noms[:-1]) + " et " + noms[-1]

    if lecture["lecture"] == "tenu":
        citee = banc["variantes"][lecture["variante_citee"]]
        autres = [cle for cle in lecture["tiennent_le_budget"] if cle != lecture["variante_citee"]]
        return (f"budget tenu. {_variante(banc['moteur'], lecture['variante_citee'])} reste sous le budget au 95e centile "
                f"et rend le verdict de la référence pour chacun des {citee['accord_avec_la_reference']['passages']} "
                "passages de test" + (f"; {liste(autres)} aussi" if autres else ""))
    if lecture["lecture"] == "partagé":
        cles = lecture["sous_le_budget_avec_d_autres_verdicts"]
        return (f"résultat partagé. {liste(cles)} {'reste' if len(cles) == 1 else 'restent'} sous le budget au "
                "95e centile, sans rendre tous les verdicts de la référence")
    return "budget non tenu. Aucune variante n'est sous le budget au 95e centile"


def _unites_coreml(banc):
    """Ce que le banc a noté des unités de calcul de Core ML : avec quoi chaque modèle s'est chargé, et la part des
    opérations que Core ML annonce sur le moteur neuronal. Rien n'est affirmé au-delà de ce qui est noté."""
    notees = {cle: v["unites_de_calcul"] for cle, v in banc["variantes"].items() if v.get("unites_de_calcul")}
    if not notees:
        return ""
    replis = [f"{_variante(banc['moteur'], cle)} ({etape.replace('etape', 'étape ')})" for cle, u in notees.items()
              for etape, n in u.items() if n["chargement"] != "CPU_AND_NE"]
    texte = (" Core ML a chargé chaque modèle avec le processeur et le moteur neuronal." if not replis else
             " Core ML s'est rabattu sur le processeur seul pour : " + ", ".join(replis) + ".")
    parts = []
    for cle, u in notees.items():
        etapes = [(etape, n["operations"]) for etape, n in u.items() if n.get("operations")]
        if etapes:
            parts.append(_variante(banc["moteur"], cle) + ", " + " et ".join(
                f"{o.get('moteur_neuronal', 0)} sur {sum(o.values())} à l'{etape.replace('etape', 'étape ')}"
                for etape, o in etapes))
    if parts:
        texte += (" Opérations que Core ML annonce sur le moteur neuronal, les autres allant au processeur : "
                  + "; ".join(parts) + ". C'est une annonce de Core ML avant l'exécution, pas une mesure.")
    else:
        texte += " Core ML n'a pas donné la répartition des opérations entre les deux."
    return texte


def bloc_quantification(m, moteur=None):
    """Justesse et latence de chaque précision, côte à côte, pour un moteur du banc (inspection/quantification.py)."""
    moteur = moteur or "tensorrt"
    banc, nom = _banc(m, moteur), MOTEURS[moteur]["nom"]
    if not banc:
        if moteur == "tensorrt":
            return ("*À mesurer.* TensorRT, justesse et latence de chaque précision (FP32, FP16 et INT8) : "
                    "`python scripts/banc_tensorrt.py` sur un GPU NVIDIA, ou le notebook Kaggle T4.")
        if moteur == "coreml":
            return a_mesurer("python scripts/banc_coreml.py", "la justesse et la latence de la chaîne avec Core ML, sur "
                             "un Mac à puce Apple, dans l'environnement de `requirements-coreml.txt`")
        return a_mesurer(f"python scripts/banc_{moteur}.py", f"la quantification avec {nom}")
    lignes = []
    for cle, v in banc["variantes"].items():
        libelle = "PyTorch FP32 (référence)" if cle == REFERENCE else _variante(moteur, cle)
        if v.get("echec"):
            lignes.append((libelle, f"échec : {v['echec'][:100]}", "", "", "", "", "", "", ""))
            continue
        d, l, a = v["verdicts"], v["latence"]["chaine_sans_lecture"], v.get("accord_avec_la_reference")
        lignes.append((f"**{libelle}**" if cle.endswith("int8") else libelle,
                       f"{nombre(v['etape1']['map50'], 3)} / {nombre(v['etape1']['map50_95'], 3)}",
                       f"{nombre(v['etape2']['map50'], 3)} / {nombre(v['etape2']['map50_95'], 3)}",
                       score(d["seuil"]), sur(d["nok_detectees"], d["nok"]), sur(d["ok_acceptees"], d["ok"]),
                       sur(a["verdicts_identiques"], a["passages"]) if a else "—",
                       f"{nombre(l['mediane'], 1)} / {nombre(l['p95'], 1)}", f"{nombre(_taille(v), 1)} Mo"))
    c, versions = banc["calibration_int8"], banc["versions"]
    moteurs = (f"ONNX Runtime {versions.get('onnxruntime')}, ONNX {versions.get('onnx')}" if moteur == "onnxruntime"
               else f"Core ML Tools {versions.get('coremltools')}"
               + (f", macOS {versions['macos']}" if versions.get("macos") else "")
               + f", PyTorch {versions.get('torch')}, NumPy {versions.get('numpy')}" if moteur == "coreml"
               else f"TensorRT {versions.get('tensorrt')}"
               + (f" (paquet `{versions['paquet_tensorrt']}`)" if versions.get("paquet_tensorrt") else "")
               + f", PyTorch {versions.get('torch')}")
    if c:
        calibration = (f"Calibration INT8 : partition « {c['partition']} » seulement ({pourcent(c['fraction'])} des "
                       "images d'entraînement), aucune image de validation ni de test.")
    else:
        formes = banc.get("formes_fixes") or {}
        calibration = (f"« INT8 » désigne ici autre chose qu'avec les deux autres moteurs : {banc['int8']}."
                       + (f" Formes d'entrée fixes : {formes['etape1'][0]} × {formes['etape1'][1]} px à l'étape 1, "
                          f"{formes['etape2'][0]} × {formes['etape2'][1]} px à l'étape 2." if formes else "")
                       + (f" La référence PyTorch tourne sur {banc['materiel_de_la_reference']}."
                          if banc.get("materiel_de_la_reference") else "")
                       + _unites_coreml(banc))
    texte = tableau(["Variante", "Étape 1 : mAP50 / mAP50-95", "Étape 2 : mAP50 / mAP50-95", "Seuil (validation)",
                     "Défectueuses détectées", "Conformes acceptées", "Mêmes verdicts que la référence",
                     "Chaîne : médiane / p95 (ms)", "Taille des deux modèles"], lignes, droite=tuple(range(1, 9)))
    texte += (f"\n\nMatériel : {banc['materiel']}; {moteurs}, Ultralytics {versions.get('ultralytics')}. Toutes les "
              "variantes sont mesurées dans la même exécution, sur les mêmes images; pour chacune, le seuil est choisi de "
              f"nouveau sur la validation avec la même règle. {calibration} Ultralytics "
              "enregistre les poids PyTorch en demi-précision : leur fichier est donc plus petit que l'export FP32.")
    reference, fp32, int8 = [banc["variantes"].get(cle) or {} for cle in (REFERENCE, f"{moteur}_fp32", f"{moteur}_int8")]
    ailleurs_autrement = {}                               # taille de la référence dans un autre banc -> [(banc, mêmes mAP)]
    for autre in MOTEURS:
        # la même référence, pesée par deux bancs : si les deux tailles diffèrent, la page le dit au lieu de le laisser voir
        ailleurs = ((_banc(m, autre) or {}).get("variantes") or {}).get(REFERENCE) or {}
        if autre == moteur or not all(v.get(e, {}).get("taille_mo") for v in (reference, ailleurs) for e in ("etape1", "etape2")):
            continue
        if round(_taille(reference), 1) != round(_taille(ailleurs), 1):
            memes = all(reference[e][c] == ailleurs[e][c] for e in ("etape1", "etape2") for c in ("map50", "map50_95"))
            ailleurs_autrement.setdefault(nombre(_taille(ailleurs), 1), []).append((MOTEURS[autre]["nom"], memes))
    for taille, bancs in ailleurs_autrement.items():      # une phrase par taille, même si plusieurs bancs la partagent
        seul = len(bancs) == 1
        noms = " et ".join(("d'" if nom[0] in "AEIOU" else "de ") + nom for nom, _ in bancs)
        texte += (f" La référence PyTorch pèse {nombre(_taille(reference), 1)} Mo dans ce banc et {taille} Mo dans "
                  f"{'celui' if seul else 'ceux'} {noms} : chaque banc pèse les fichiers de poids qu'il a lus sur sa "
                  "machine."
                  + ((" Ces deux fichiers" if seul else " Ces fichiers") + " donnent les mêmes mAP : la copie que "
                     "`scripts/preparer_poids.py` écrit pour partager les poids retire les chemins de la machine "
                     "d'entraînement sans toucher aux tenseurs, et sa taille n'est pas celle de l'original."
                     if all(memes for _, memes in bancs) else ""))
    if all(v.get("latence") for v in (reference, fp32, int8)):
        a = int8["accord_avec_la_reference"]
        ms = [nombre(v["latence"]["chaine_sans_lecture"]["mediane"], 1) for v in (reference, fp32, int8)]
        cartes = [(nombre(reference[e]["map50_95"], 3), nombre(fp32[e]["map50_95"], 3)) for e in ("etape1", "etape2")]
        if all(avant == apres for avant, apres in cartes):
            justesse = f"le mAP50-95 ne change pas ({cartes[0][0]} à l'étape 1, {cartes[1][0]} à l'étape 2)"
        else:
            justesse = (f"le mAP50-95 passe de {cartes[0][0]} à {cartes[0][1]} (étape 1) et de {cartes[1][0]} à "
                        f"{cartes[1][1]} (étape 2)")
        texte += (f"\n\n**Lecture.** Les mêmes poids, exécutés par {nom} en FP32 plutôt que par PyTorch : la latence "
                  f"médiane de la chaîne passe de {ms[0]} à {ms[1]} ms par image, et {justesse}. ")
        fp16 = banc["variantes"].get(f"{moteur}_fp16") or {}
        if fp16.get("latence"):
            b = fp16["accord_avec_la_reference"]
            texte += (f"En FP16, la chaîne prend {nombre(fp16['latence']['chaine_sans_lecture']['mediane'], 1)} ms par "
                      f"image et {sur(b['verdicts_identiques'], b['passages'])} verdicts restent ceux de la référence. ")
        texte += (f"En INT8, les deux modèles sont {nombre(_taille(fp32) / _taille(int8), 1)} fois plus petits et la chaîne "
                  f"prend {ms[2]} ms par image; le mAP50-95 passe à {nombre(int8['etape1']['map50_95'], 3)} (étape 1) et à "
                  f"{nombre(int8['etape2']['map50_95'], 3)} (étape 2), et {sur(a['verdicts_identiques'], a['passages'])} "
                  f"verdicts restent ceux de la référence (écart de score par pièce : "
                  f"{nombre(a['ecart_de_score_moyen'], 3)} en moyenne, {nombre(a['ecart_de_score_max'], 3)} au plus).")
        gain = 1 - int8["latence"]["chaine_sans_lecture"]["mediane"] / fp32["latence"]["chaine_sans_lecture"]["mediane"]
        if gain >= 0.05:
            texte += f" Sur ce matériel, INT8 retire {pourcent(gain)} de la latence médiane de FP32."
        else:
            texte += (" Sur ce matériel, INT8 n'accélère pas la chaîne par rapport à FP32 : ce qu'il apporte ici, c'est "
                      "la taille des modèles.")
        texte += _lecture_du_budget(banc, reference["latence"].get("budget_ms_par_image"))
    if moteur == "coreml" and lecture_du_budget(banc):
        texte += ("\n\n**Lecture selon le protocole** (`configs/latence_coreml.toml`, écrit avant la mesure) : "
                  + _lecture_coreml(banc, lecture_du_budget(banc)) + ".")
    return texte


def _trois_ms(r):
    return "—" if not r else f"{nombre(r['mediane'], 0)} / {nombre(r['p95'], 0)} / {nombre(r['max'], 0)} ms"


def _colonne_en_ligne(r):
    """Les lignes du tableau du traitement en direct pour une exécution (un fichier en_ligne*.json)."""
    i, g, mc, lots = r["images"], r["reglages"], r["matrice_confusion"], r["lots"]
    accord = r.get("accord_hors_ligne")
    debit = lots["taille_moyenne"] / lots["inference_ms"]["mediane"] * 1000 if lots["inference_ms"] else None
    alerte, nc = r["alerte_apres_ms"], mc[OK][NON_CONCLUANT] + mc[NOK][NON_CONCLUANT]
    return [
        f"{r['appareil']}, {r['moteur']}",
        f"{pluriel(r['passages_rejoues'], 'passage')} en {nombre(r['duree_s'], 0)} s",
        nombre(i["livrees"]),
        f"{nombre(i['ecartees_tampon_plein'])} ({pourcent(i['ecartees_tampon_plein'] / max(1, i['livrees']), 1)})",
        nombre(i["immobiles"]),
        nombre(i["traitees"]),
        f"**{_trois_ms(r['latence_ms'])}**",
        "—" if not lots["inference_ms"] else f"{nombre(lots['inference_ms']['mediane'], 0)} ms pour "
                                             f"{nombre(lots['taille_moyenne'], 1)} images en moyenne",
        "—" if debit is None else f"{nombre(debit, 0)} images/s pour {nombre(g['cameras'] * g['cadence'], 0)} livrées",
        "—" if not alerte else f"{nombre(alerte['mediane'], 0)} ms ({pluriel(alerte['mesures'], 'pièce')})",
        "—" if not r["duree_piece_ms"] else f"{nombre(r['duree_piece_ms']['mediane'], 0)} ms",
        "—" if not r["delai_verdict_ms"] else f"{nombre(r['delai_verdict_ms']['mediane'], 0)} ms",
        f"{r['pieces_rendues']} pour {pluriel(r['passages_rejoues'], 'passage')}"
        + (" (une par passage)" if r["une_piece_par_passage"] else " (**pas** une par passage)"),
        sur(mc[NOK][NOK], sum(mc[NOK].values())),
        sur(mc[OK][OK], sum(mc[OK].values())),
        str(nc),
        "—" if not accord else f"**{sur(accord['memes_verdicts'], accord['pieces_comparees'])}**",
    ]


LIGNES_EN_LIGNE = [
    "Matériel et moteur", "Flux rejoué", "Images livrées par les trois caméras",
    "… écartées parce que le tampon était plein", "… écartées parce que la ligne était arrêtée",
    "… passées dans les deux modèles", "Latence de bout en bout : médiane / p95 / maximum",
    "Inférence d'un lot, médiane", "Débit de l'inférence (taille moyenne du lot ÷ durée médiane d'un lot)",
    "Alerte : délai médian entre l'entrée de la pièce et le premier dépassement du seuil",
    "Durée médiane du passage d'une pièce", "Verdict : délai médian après la dernière image de la pièce",
    "Pièces rendues", "Pièces défectueuses interceptées (NOK)", "Pièces conformes acceptées (OK)",
    "Pièces non concluantes", "Mêmes verdicts que l'évaluation hors ligne",
]


COMMANDE_ECRAN = ("python scripts/inspecter_en_direct.py --limite 4 --ordre alterne --pause 1.5 --suffixe _ecran "
                  "--hors-index docs/medias/index.json --enregistrer docs/medias/en_direct.mp4 --ralenti 2")


def _ecran_du_poste(m, court=False):
    """L'écran du poste d'inspection et sa légende, ou None s'il n'a pas été enregistré : l'animation tirée de
    l'enregistrement quand elle existe, avec un lien vers la vidéo; sinon la vidéo. court=True : la légende du
    README, en une phrase."""
    ecran = m.lire("en_ligne_ecran.json")
    e = (ecran or {}).get("enregistrement") or {}
    description = "Écran du poste d'inspection pendant une exécution en direct"
    animation = m.animation(e["fichier"], description) if e.get("fichier") else None
    video = animation[0] if animation else m.video(e["fichier"], description) if e.get("fichier") else None
    if not video:
        return None
    i, g, accord = ecran["images"], ecran["reglages"], ecran.get("accord_hors_ligne")
    lecture = ("lu à la vitesse réelle" if e.get("ralenti", 1) == 1
               else f"lu {cadence(e['ralenti'])} fois plus lentement qu'il n'a été capté")
    lien = m.lien_video(e["fichier"]) if animation else None
    if animation:
        # l'animation garde une image de l'enregistrement sur N et l'affiche plus longtemps que l'écran ne l'a montrée
        fiche = animation[1]
        lenteur = fiche["image_ms"] / 1000 * e.get("images_captees_par_seconde", 0) / fiche["une_image_sur"]
        defile = (f"défile {cadence(round(lenteur, 1))} fois plus lentement que l'écran n'a été capté" if lenteur
                  else f"montre une image de l'enregistrement sur {fiche['une_image_sur']}")
    if court:
        return (f"{video}\n\n"
                f"Le poste d'inspection pendant une exécution en direct : {pluriel(ecran['passages_rejoues'], 'pièce')}, "
                f"{g['cameras']} caméras à {cadence(g['cadence'])} images/s, latence médiane de bout en bout "
                f"{nombre(ecran['latence_ms']['mediane'], 0)} ms"
                + (f", {sur(accord['memes_verdicts'], accord['pieces_comparees'])} verdicts identiques au calcul hors "
                   "ligne" if accord else "")
                + (f". L'animation {defile}." if animation else f". L'enregistrement est {lecture}.")
                + (f"\n\n{lien}" if lien else ""))
    verdicts = ", ".join(LIBELLES_VERDICT.get(p["verdict"], p["verdict"]) for p in ecran.get("pieces") or [])
    presentation = (f"en animation, qui {defile} ({nombre(animation[1]['duree_s'], 0)} s, en boucle)" if animation
                    else f"{lecture} ({nombre(e['duree_s'], 0)} s)")
    return (f"{video}\n\n"
            f"*Inspection en direct : l'écran du poste d'inspection, {presentation}.* La chaîne "
            f"traite {pluriel(ecran['passages_rejoues'], 'passage')} de test, livrés par {g['cameras']} fils de caméra à "
            f"{cadence(g['cadence'])} images/s" + (f" (verdicts rendus, dans l'ordre : {verdicts})" if verdicts else "")
            + f". Pendant cet enregistrement : latence médiane de bout en bout "
            f"{nombre(ecran['latence_ms']['mediane'], 0)} ms, "
            f"{pluriel(i['ecartees_tampon_plein'], 'image écartée', 'images écartées')} par le tampon sur "
            f"{nombre(i['livrees'])}"
            + (f", {sur(accord['memes_verdicts'], accord['pieces_comparees'])} verdicts identiques au calcul hors ligne"
               if accord else "")
            + (f". {lien} : l'enregistrement, {lecture} ({nombre(e['duree_s'], 0)} s)." if lien
               else f". [Fichier MP4]({m.chemin_media(e['fichier'])})"))


def bloc_en_ligne(m, _=None):
    morceaux = []
    ecran = _ecran_du_poste(m)
    if ecran:
        morceaux.append(ecran + "\n\nLe dessin de l'écran partage le processeur avec l'inférence : les mesures de "
                                "référence, sans écran, sont dans le tableau.")
    else:
        morceaux.append(a_mesurer(COMMANDE_ECRAN, "l'enregistrement de l'écran du poste d'inspection"))
    executions = [(titre, m.lire(nom)) for titre, nom in (("Ligne en marche", "en_ligne.json"),
                                                          ("Ligne qui s'arrête", "en_ligne_arret.json"))]
    presentes = [(titre, r) for titre, r in executions if r]
    if presentes:
        colonnes = [_colonne_en_ligne(r) for _, r in presentes]
        entetes = ["Traitement en direct, partition de test"]
        for titre, r in presentes:
            arret = r["reglages"]["arret_s"]
            entetes.append(titre + (f" {cadence(arret)} s au milieu de chaque passage" if arret else " continue"))
        morceaux.append(tableau(entetes, [(nom, *[c[rang] for c in colonnes]) for rang, nom in enumerate(LIGNES_EN_LIGNE)]))
        g = presentes[0][1]["reglages"]
        morceaux.append(
            f"Réglages : {g['cameras']} caméras à {cadence(g['cadence'])} images/s, lots de {g['lot_max']} images au "
            f"plus"
            + (f" (la boucle attend au plus {nombre(g['regroupement_ms'], 0)} ms que les caméras d'un même instant "
               "aient toutes livré)" if g.get("regroupement_ms") else "")
            + f", tampon de {g['tampon']} images, verdict {nombre(g['fin_piece_s'] * 1000, 0)} ms après la dernière "
            "image où une caméra voit la pièce. La latence va de la livraison de l'image par le fil de la caméra au "
            "résultat de la chaîne; les images sont décodées en avance, comme pour une caméra qui livre une image "
            "prête, et les deux modèles sont échauffés avant le départ du flux. Une image écartée par le tampon "
            "n'est jamais inspectée : c'est le prix payé pour ne pas prendre de retard quand l'inférence ne suit pas "
            "la cadence des caméras.")
    for (titre, r), commande in zip(executions, ("python scripts/inspecter_en_direct.py",
                                                 "python scripts/inspecter_en_direct.py --arret 2 --suffixe _arret")):
        if not r:
            morceaux.append(a_mesurer(commande, "le traitement en direct, " + titre.lower()))
    rejoue = m.lire("en_ligne_rejoue.json")
    if rejoue and rejoue.get("accord_hors_ligne"):
        a = rejoue["accord_hors_ligne"]
        morceaux.append(
            f"**Rejeu sans modèle ni GPU** (`--rejouer`, à partir des détections brutes versionnées) : "
            f"**{sur(a['memes_verdicts'], a['pieces_comparees'])}** verdicts identiques à ceux de l'évaluation hors ligne, "
            f"{rejoue['pieces_rendues']} pièces rendues pour {pluriel(rejoue['passages_rejoues'], 'passage')}"
            + (" (une par passage)." if rejoue["une_piece_par_passage"] else " (**pas** une par passage)."))
    else:
        morceaux.append(a_mesurer("python scripts/inspecter_en_direct.py --rejouer", "le rejeu sans modèle"))
    mouvement = m.lire("mouvement.json")
    if mouvement:
        ecarts = sorted(int(k) for k in mouvement["par_ecart_d_images"])
        paires = sum(v["paires"] for v in mouvement["par_ecart_d_images"].values())
        partitions = " et de ".join(LIBELLES_PARTITION[p] for p in mouvement["partitions"])
        morceaux.append(
            f"**Détecteur d'arrêt de ligne.** Réglé sur {mouvement['vues']} vues d'{partitions}, jamais sur le test : "
            f"quand la pièce avance, le bloc de l'image qui change le plus varie d'au moins "
            f"{nombre(mouvement['plus_petit_changement_en_marche'], 1)} niveaux de gris d'une image gardée à la suivante "
            f"({nombre(paires)} paires d'images, écarts de {ecarts[0]} à {ecarts[-1]} images). Une image est jugée "
            f"immobile sous {nombre(mouvement['seuil_du_detecteur'], 1)} niveaux de gris.")
    else:
        morceaux.append(a_mesurer("python scripts/mesurer_mouvement.py", "le réglage du détecteur d'arrêt de ligne"))
    return "\n\n".join(morceaux)


SECTIONS_MEDIAS = {"vedette": "demonstration.mp4", "types": "types_de_defaut.mp4",
                   "difficiles": "conditions_difficiles.mp4", "echecs": "echecs.mp4"}


def _legende_video(media, version_2=None, lien=None):
    """Sous une vidéo courte : chaque passage montré, avec sa vérité, son verdict et son score. Les vidéos montrent la
    version 1 de la chaîne. `version_2` : {passage: verdict de la version 2}; un passage qu'elle juge autrement le dit."""
    passages = []
    for p in media["passages"]:
        if p["verite"] == OK:
            piece = "Pièce conforme"
        else:
            piece = f"Pièce défectueuse ({libelle_types(p.get('types_defaut') or [])})"
        condition = LIBELLES_CONDITION.get(p.get("condition"), p.get("condition"))
        note = score(p["score"])                        # « — » quand la pièce n'a pas de score
        issue = ("correct" if p["verdict"] == p["verite"] else
                 "pièce renvoyée au contrôle manuel" if p["verdict"] == NON_CONCLUANT else "**erreur**")
        passages.append(f"{piece}, condition « {condition} » : verdict **{LIBELLES_VERDICT[p['verdict']]}**, "
                        f"score {note}, {issue}.")
        autre = (version_2 or {}).get(p.get("cle"))
        if autre and autre != p["verdict"]:
            passages[-1] += (" La version 2 de la chaîne" + (f" ([étape 9]({lien}))" if lien else "")
                             + f" rend **{LIBELLES_VERDICT[autre]}**.")
    return "\n".join(f"{rang}. {x}" for rang, x in enumerate(passages, 1))


def _presentation(m):
    """En tête du README : l'affiche de la vidéo de présentation, sans légende. Sans la vidéo ou sans sa fiche, rien
    n'est écrit de mémoire : la vidéo est « à mesurer ». Quand la fiche donne l'adresse de la vidéo sur YouTube,
    l'affiche y mène; sinon, elle mène au fichier du dépôt."""
    fichier = m.medias / "presentation.json"
    fiche = json.loads(fichier.read_text()) if fichier.exists() else None
    video = m.video("presentation.mp4", fiche["titre"], cible=fiche.get("youtube")) if fiche else None
    return video or ("*À mesurer : la vidéo de présentation.* Aucune commande du dépôt ne la produit : c'est un montage "
                     "fait à part, à partir des vidéos et des fichiers de mesures du dépôt.")


def bloc_medias(m, section=None):
    if section == "presentation":
        return _presentation(m)
    if section == "direct":
        return (_ecran_du_poste(m, court=True)
                or a_mesurer(COMMANDE_ECRAN, "l'enregistrement de l'écran du poste d'inspection"))
    index = m.lire_index()
    if not index:
        return a_mesurer("python reproduire.py --depuis medias", "les vidéos")
    if section == "complet":
        video = next((x for x in index["medias"] if x["fichier"] == "test_complet.mp4"), None)
        chemin = m.chemin_media("test_complet.mp4")
        if not video or not chemin:
            return a_mesurer("python scripts/generer_medias.py --seulement test_complet", "la vidéo du test complet")
        taille = (m.medias / "test_complet.mp4").stat().st_size / 1e6
        return (f"**[▶ Vidéo du test complet]({chemin})** ({int(video['duree_s'] // 60)} min "
                f"{int(video['duree_s'] % 60):02d} s, {nombre(taille, 1)} Mo, {cadence(video['images_par_seconde'])} "
                f"images/s, la cadence réelle des caméras) : les {len(video['passages'])} passages de test à la suite, "
                "trois caméras côte à côte, verdict de chaque pièce et bilan cumulé.")
    fichier = SECTIONS_MEDIAS[section]
    media = next((x for x in index["medias"] if x["fichier"] == fichier), None)
    # l'animation, qui joue seule dans la page, quand elle existe et montre les mêmes passages; sinon la vidéo
    animation = m.animation(fichier, media["titre"], media["passages"]) if media else None
    video = animation[0] if animation else m.video(fichier, media["titre"]) if media else None
    if not video:
        return a_mesurer(f"python scripts/generer_medias.py --seulement {Path(fichier).stem}", "cette vidéo")
    morceaux = [video, _legende_video(media, _v2_verdicts(m), _v2_lien(m))]
    if section == "echecs":
        e = m.lire("evaluation.json")
        if e:
            mc = e["test"]["matrice_confusion"]
            morceaux.append(
                f"Sur tout le test : {pluriel(mc[NOK][OK], 'pièce défectueuse acceptée', 'pièces défectueuses acceptées')} "
                f"à tort, {pluriel(mc[OK][NOK], 'bonne pièce rejetée', 'bonnes pièces rejetées')} à tort, "
                f"{pluriel(e['test']['non_concluantes'], 'passage non concluant', 'passages non concluants')}.")
    if animation and m.lien_video(fichier):
        morceaux.append(m.lien_video(fichier))
    return "\n\n".join(morceaux)


COMMANDE_ETAPES = "python scripts/generer_medias.py --seulement etapes"
IMAGES_ETAPES = {      # section du bloc -> (fichier dans docs/medias/, ce que montre l'image)
    "detection": ("etapes/1_detection.jpg", "Les trois caméras au même instant : sur chacune, la pièce est encadrée, "
                                            "avec la confiance du premier modèle"),
    "suivi": ("etapes/2_suivi.jpg", "La même caméra au début, au milieu et à la fin du passage : la pièce garde son "
                                    "identifiant, et un trait montre sa trajectoire"),
    "gros_plan": ("etapes/3_gros_plan.jpg", "À gauche, l'image entière et le carré découpé autour de la pièce; à "
                                            "droite, ce gros plan, pris dans l'image d'origine"),
    "defaut": ("etapes/4_defaut.jpg", "Le défaut trouvé sur le gros plan, avec son type et sa confiance; le même "
                                      "défaut en pixels d'origine; puis la même zone sur l'image réduite à 640 px"),
    "fusion": ("etapes/5_fusion.jpg", "Pour chaque caméra, son image la plus parlante et son score; en bas, le score "
                                      "de la pièce, le plus élevé des trois"),
    "verdict": ("etapes/6_verdict.jpg", "Une ligne par pièce : l'image la plus parlante de chaque caméra et le "
                                        "verdict rendu, NOK en rouge, OK en vert"),
}


def _piece_montree(p, deja=None):
    """« une pièce défectueuse (vis manquante), filmée en condition « nominale » »; la condition n'est pas répétée
    quand c'est celle de la pièce `deja` nommée."""
    piece = ("une pièce conforme" if p["verite"] == OK
             else f"une pièce défectueuse ({libelle_types(p.get('types_defaut') or [])})")
    if deja and p.get("condition") == deja.get("condition"):
        return piece
    return f"{piece}, filmée en condition « {LIBELLES_CONDITION.get(p.get('condition'), p.get('condition'))} »"


def bloc_etapes(m, section=None):
    """Les images d'étape du README : une image par maillon de la chaîne, tirée des détections du test. La section
    « piece » écrit la phrase qui dit quelle pièce ces images suivent."""
    medias = {x["fichier"]: x for x in (m.lire_index() or {}).get("medias", [])}
    if section in (None, "piece"):
        presentes = [medias.get(fichier) for fichier, _ in IMAGES_ETAPES.values()]
        if not all(presentes) or not all(m.chemin_media(*fichier.split("/")) for fichier, _ in IMAGES_ETAPES.values()):
            return a_mesurer(COMMANDE_ETAPES, "les images d'étape")
        suivie, autres = presentes[0]["passages"][0], presentes[-1]["passages"][1:]
        phrase = (f"Les {len(presentes)} images suivent la même pièce du jeu de test d'un bout à l'autre de la chaîne : "
                  f"{_piece_montree(suivie)}.")
        if autres:
            phrase += f" La dernière image y ajoute {', '.join(_piece_montree(p, suivie) for p in autres)}."
        return (phrase + " Rien n'y est dessiné à la main : les boîtes, les confiances, les scores et les verdicts sont "
                         "ceux que le système a calculés.")
    fichier, description = IMAGES_ETAPES[section]
    chemin = m.chemin_media(*fichier.split("/"))
    if fichier not in medias or not chemin:
        return a_mesurer(COMMANDE_ETAPES, "cette image")
    return f"![{description}]({chemin})"


def _flux_provenance():
    """Les fichiers de l'étape 11 du journal : un rapport et un détail par répétition, la synthèse avec la dernière."""
    protocole = flux_cameras.charger_protocoles()[0]
    mesure, prevues = protocole["mesure"], protocole["repetitions"]["nombre"]
    commande = f"{mesure['commande'].removeprefix('python ')} mesurer"
    return [(", ".join(f"{mesure['dossier']}/{mesure[cle].format(numero=numero)}" for cle in ("rapport", "detail"))
             + (f", {mesure['dossier']}/{mesure['synthese']}" if numero == prevues else ""), commande, False)
            for numero in range(1, prevues + 1)]


def _pixels_provenance():
    """Les fichiers de l'étape 12 du journal : la fiche des modèles, un rapport et un détail par répétition, la
    synthèse avec la dernière, et les détections brutes de la première."""
    protocole = moins_de_pixels.charger_protocoles()[0]
    mesure, prevues = protocole["mesure"], protocole["repetitions"]["nombre"]
    commande = mesure["commande"].removeprefix("python ")
    return [(f"{mesure['dossier']}/{mesure['modeles']}", f"{commande} exporter", False),
            *((", ".join(f"{mesure['dossier']}/{mesure[cle].format(numero=numero)}" for cle in ("rapport", "detail"))
               + (f", {mesure['dossier']}/{mesure['synthese']}" if numero == prevues else ""), f"{commande} mesurer", False)
              for numero in range(1, prevues + 1)),
            (f"{mesure['dossier']}/{Path(mesure['brut']).parent.as_posix()}/", f"{commande} mesurer", False)]


def bloc_provenance(m, _=None):
    sources = [
        ("donnees.json", "scripts/conveyorad_vers_yolo.py", False),
        ("entrainement_etape1.json", "scripts/entrainer.py --jeu etape1", False),
        (f"entrainement_{JEU_ETAPE2}.json", f"scripts/entrainer.py --jeu {JEU_ETAPE2}", False),
        ("brut/val.json.gz, brut/test.json.gz", "scripts/inferer_passages.py", False),
        ("evaluation.json", "scripts/evaluer_passages.py", False),
        ("suiveurs.json", "scripts/comparer_suiveurs.py", False),
        ("ablations.json", "scripts/ablations.py", False),
        ("defaut_sur_la_piece/confirmation.json", "scripts/defaut_sur_la_piece.py", False),
        ("branche_anomalies_contour/contour.json", "scripts/branche_anomalies_contour.py", False),
        ("chaine_v2/comparaison.json, chaine_v2/evaluation.json", "scripts/chaine_v2.py", False),
        ("latence_mps.json", "scripts/mesurer_latence.py", False),
        ("latence_cpu.json", "scripts/mesurer_latence.py --appareil cpu", False),
        ("latence_cuda.json", "scripts/mesurer_latence.py --appareil 0", False),
        ("onnxruntime.json", "scripts/banc_onnxruntime.py", False),
        ("tensorrt.json", "scripts/banc_tensorrt.py", False),
        ("coreml.json", "scripts/banc_coreml.py", False),
        ("coreml_repetitions/modeles.json", "scripts/banc_coreml_repete.py exporter", False),
        ("coreml_repetitions/ordinaire.json, coreml_repetitions/detail_ordinaire.json.gz",
         "scripts/banc_coreml_repete.py ordinaire", False),
        ("coreml_repetitions/dedie.json, coreml_repetitions/detail_dedie.json.gz, coreml_repetitions/synthese.json",
         "scripts/banc_coreml_repete.py dedie", False),
        *_flux_provenance(),
        *_pixels_provenance(),
        *_plis320_provenance(),
        *_reentraine_provenance(),
        *_appel_provenance(),
        *_plusieurs_provenance(ETAPE_16),
        *_plusieurs_provenance(ETAPE_17),
        *_plusieurs_provenance(ETAPE_18),
        *_plusieurs_provenance(ETAPE_19),
        *_plusieurs_provenance(ETAPE_20),
        *_traitement_plis_provenance(),
        *_traitement_adopte_provenance(),
        ("mouvement.json", "scripts/mesurer_mouvement.py", False),
        ("en_ligne_rejoue.json", "scripts/inspecter_en_direct.py --rejouer", False),
        ("en_ligne.json", "scripts/inspecter_en_direct.py", False),
        ("en_ligne_arret.json", "scripts/inspecter_en_direct.py --arret 2 --suffixe _arret", False),
        ("en_ligne_ecran.json", COMMANDE_ECRAN.removeprefix("python "), False),
        ("plis.json", "reproduire.py --plis", True),
        (f"entrainement_{JEU_ETAPE2}_ecourte.json", f"scripts/entrainer.py --jeu {JEU_ETAPE2} --epoques 2 --suffixe _ecourte", False),
        (f"{DOSSIER_CYCLE}/brut/publiee_val.json.gz, {DOSSIER_CYCLE}/brut/publiee_flux.json.gz",
         "scripts/inferer_derive.py --version publiee", False),
        (f"{DOSSIER_CYCLE}/brut/ecourtee_val.json.gz, {DOSSIER_CYCLE}/brut/ecourtee_flux.json.gz",
         "scripts/inferer_derive.py --version ecourtee --variantes origine", False),
        (", ".join(f"{DOSSIER_CYCLE}/{nom}" for nom in FICHIERS.values()), "scripts/cycle_mlops.py", False),
    ]
    lignes = []
    for nom, commande, commun in sources:
        premier = nom.split(",")[0]
        dossier = m.resultats if commun else m.resultats / m.decoupage
        present = (dossier / premier).exists()
        r = m.lire(premier, commun) if present and premier.endswith(".json") else None
        date = next((x["date"] for x in (r or {}, (r or {}).get("brut") or {}, (r or {}).get("meta") or {}) if x.get("date")),
                    "présent" if present else "à mesurer")
        chemin = f"resultats/{nom}" if commun else f"resultats/{m.decoupage}/" + nom.replace(", ", f", resultats/{m.decoupage}/")
        lignes.append((f"`{chemin}`", f"`python {commande}`", date))
    texte = tableau(["Fichier de mesures", "Commande qui le produit", "Produit le"], lignes)
    e = m.lire("evaluation.json")
    if e:
        b = e["brut"]
        texte += (f"\n\nInférence des mesures publiées : {b['appareil']}; Ultralytics {b['versions']['ultralytics']}, "
                  f"PyTorch {b['versions']['torch']}, NumPy {b['versions']['numpy']}; images de {b['tailles']['etape1']} px "
                  f"(étape 1) et recadrages de {b['tailles']['etape2']} px (étape 2).")
    return texte


def bloc_limites(m, _=None):
    """Les limites qui dépendent des données : écrites à partir des mêmes fichiers que les tableaux."""
    d, e = m.lire("donnees.json"), m.lire("evaluation.json")
    if not d:
        return "- " + a_mesurer("python reproduire.py --jusqua convertir", "le résumé des données")
    p = d["partitions"]
    toutes = sorted({x for r in p.values() for x in r["pieces_defectueuses"]})
    lignes = [f"- **Très peu de pièces défectueuses.** ConveyorAD ne contient que {len(toutes)} pièces physiques "
              f"défectueuses, dont {len(p['test']['pieces_defectueuses'])} dans le test ({p['test']['nok']} passages). Les "
              "passages d'une même pièce ne sont pas indépendants : les intervalles de confiance, calculés par passage, "
              "sont donc optimistes, et aucun résultat d'ici ne se généralise à une ligne de production."]
    absents = d["types_de_defaut_absents_de_l_entrainement"]
    if absents:
        phrase = (f"- **Un type de défaut n'est jamais montré à l'entraînement.** Dans les découpages officiels, "
                  f"« {libelle_types(absents)} » n'existe que dans le test. Un détecteur supervisé ne peut pas apprendre ce "
                  "qu'il n'a jamais vu")
        essai = ""
        if e:
            trouves = sum(e["test_par_type_de_defaut"][t]["nok_detectees"] for t in absents if t in e["test_par_type_de_defaut"])
            total = sum(e["test_par_type_de_defaut"][t]["nok"] for t in absents if t in e["test_par_type_de_defaut"])
            phrase += (f" : ici, aucun de ces {total} passages n'est détecté" if not trouves else
                       f" : ici, {trouves} de ces {total} passages sont détectés")
            essai = phrase_anomalies(m)             # « en » y reprend « ces passages » : la phrase suit le compte
        lignes.append(phrase + "." + essai + " C'est la limite la plus importante de l'approche, et une vraie question "
                                             "d'une usine à l'autre.")
    communs = d["pieces_defectueuses_communes"]["train_val"]
    phrase = f"- **Le seuil repose sur {p['val']['passages']} passages de validation**"
    if communs:
        phrase += (f", dont les pièces défectueuses ({', '.join(communs)}) sont aussi dans l'entraînement (ce sont "
                   "d'autres passages des mêmes pièces)")
    lignes.append(phrase + ". Le seuil est donc probablement optimiste; une usine le réglerait sur beaucoup plus de pièces.")
    return "\n".join(lignes)


# ------------------------------------------------------------------ cycle MLOps (démonstration de laboratoire)

COMMANDE_CYCLE = "python reproduire.py --depuis cycle"
LIBELLES_SORT = {"en_service": "en service à la fin (champion)", "gardee": "gardée comme version précédente",
                 "refusee": "refusée par la porte de qualité", "ecartee": "écartée après le retour arrière",
                 "enregistree": "enregistrée"}
LIBELLES_NIVEAU = {NORMAL: "normal", AVERTISSEMENT: "avertissement", ALARME: "alarme"}
# Les étapes de la démonstration : a) le champion travaille, b) la dérive arrive, c) la vigilance la voit et
# prévient, d) une version moins bonne est promue à dessein puis retirée, e) les mesures reviennent.
ETAPES_CYCLE = {"nominal": "**a** · le champion travaille normalement",
                "derive_reelle": "**b** · dérive réelle : conditions non nominales de ConveyorAD",
                "derive_synthetique": "**b** · dérive synthétique déclarée",
                "retour_nominal": "retour aux conditions nominales",
                "challenger_refuse": "un challenger sous-entraîné se présente à la porte",
                "version_forcee": "**d** · une version déréglée est promue à dessein"}
APRES_LE_RETOUR = "**e** · après le retour arrière"
PHASES_CYCLE = {"nominal": "nominal", "derive_reelle": "dérive réelle", "derive_synthetique": "dérive synthétique",
                "retour_nominal": "retour au nominal", "challenger_refuse": "challenger présenté",
                "version_forcee": "version déréglée"}
ACTIONS_EN_GRAS = ("alerte", "demande_reentrainement", "retour_arriere")
REGLAGES_CYCLE = [
    ("porte", "tolerance_auroc", "Porte : AUROC par pièce toléré sous celui du champion", 2, ""),
    ("porte", "tolerance_marge", "Porte : marge de séparation tolérée sous celle du champion", 3, ""),
    ("porte", "hausse_latence_max", "Porte : hausse permise de la latence médiane par image", None, "%"),
    ("porte", "budget_latence_p95_ms", "Porte : budget de latence, 95e centile par image", 1, " ms"),
    ("porte.premier_champion", "marge_minimale", "Porte, premier champion : marge de séparation minimale", 3, ""),
    ("porte.premier_champion", "auroc_minimal", "Porte, premier champion : AUROC par pièce minimal", 2, ""),
    ("vigilance", "taille_fenetre", "Vigilance : pièces par fenêtre", None, ""),
    ("vigilance", "pieces_reference", "Vigilance : pièces de la période de rodage (la référence)", None, ""),
    ("vigilance", "classes_psi", "Vigilance : classes du PSI (déciles de la référence)", None, ""),
    ("vigilance.niveaux", "psi_avertissement", "Niveau d'avertissement : PSI à partir de", 2, ""),
    ("vigilance.niveaux", "psi_alarme", "Niveau d'alarme : PSI à partir de", 2, ""),
    ("vigilance.niveaux", "p_avertissement", "Niveau d'avertissement : test de Kolmogorov-Smirnov ou de Fisher, p sous", 2, ""),
    ("vigilance.niveaux", "p_alarme", "Niveau d'alarme : test de Kolmogorov-Smirnov ou de Fisher, p sous", 2, ""),
    ("vigilance.etiquettes", "retard_pieces", "Étiquettes tardives : retard de la décision de l'inspecteur, en pièces", None, ""),
    ("vigilance.etiquettes", "fenetre_mobile", "Étiquettes tardives : pièces étiquetées de la fenêtre mobile", None, ""),
    ("vigilance.etiquettes", "minimum_pieces", "Étiquettes tardives : pièces étiquetées exigées pour conclure", None, ""),
    ("decision", "fenetres_alarme", "Décision : fenêtres d'alarme de suite avant d'agir (N)", None, ""),
    ("decision", "fenetres_calme", "Décision : fenêtres sans avertissement avant de lever l'alarme (hystérésis)", None, ""),
    ("decision", "fenetres_gel", "Décision : fenêtres sans promotion automatique après un changement de version", None, ""),
    ("decision", "fenetres_derive_persistante", "Décision : fenêtres de dérive forte avant la demande de réentraînement", None, ""),
]


def _version(numero, nom):
    return f"{numero} « {LIBELLES_VERSION.get(nom, nom)} »"


def _perturbation(nom):
    return LIBELLES_PERTURBATION.get(nom, nom).split(" (")[0]


def _signal(nom, mesure):
    """Un signal et son écart à la référence : « luminosité 0,85 », « score de la pièce (écart KS 0,55) »."""
    libelle = LIBELLES_SIGNAL.get(nom, nom)
    if mesure["methode"] == "psi":
        return f"{libelle} {nombre(mesure['valeur'], 2)}" if mesure["valeur"] is not None else f"{libelle} (plus aucune mesure)"
    if mesure["methode"] == "ks":
        return f"{libelle} (écart KS {nombre(mesure['valeur'], 2)})"
    if mesure.get("total"):
        return f"{libelle} ({sur(mesure['cas'], mesure['total'])})"
    return f"{libelle} ({pourcent(mesure['valeur'])})"


def _signaux_au_niveau(signaux, niveau):
    """Les signaux d'une fenêtre qui sont à ce niveau, le plus éloigné de la référence d'abord."""
    retenus = sorted(((nom, x) for nom, x in signaux.items() if x["niveau"] == niveau),
                     key=lambda c: (c[1]["methode"] != "psi", -(c[1]["valeur"] or 0)))
    return ", ".join(_signal(nom, x) for nom, x in retenus) or "aucun"


def _plus_eloigne(signaux):
    """Le signal par image (PSI) le plus éloigné de la référence."""
    mesures = {nom: x for nom, x in signaux.items() if x["methode"] == "psi" and x["valeur"] is not None}
    nom = max(mesures, key=lambda n: mesures[n]["valeur"])
    return _signal(nom, mesures[nom])


def _medias_cycle(m, s):
    """L'index de docs/medias/cycle/, seulement s'il a été tracé à partir du scénario versionné."""
    fichier = m.medias / DOSSIER_CYCLE / "index.json"
    index = json.loads(fichier.read_text()) if fichier.exists() else None
    return index if index and index.get("scenario_du") == s["meta"]["date"] else None


def _image_deux_themes(clair, sombre, description, largeur=860):
    source = f'  <source media="(prefers-color-scheme: dark)" srcset="{sombre}">\n' if sombre else ""
    return f'<picture>\n{source}  <img alt="{description}" src="{clair}" width="{largeur}">\n</picture>'


def _liens_cycle(m, video=True):
    liens = []
    fichier = m.chemin_media(DOSSIER_CYCLE, "scenario.mp4")
    if video and fichier:
        liens.append(f"**[▶ la même animation en vidéo, qu'on peut mettre en pause]({fichier})**")
    fichier = m.chemin_media(DOSSIER_CYCLE, "tableau_de_bord.html")
    en_ligne = m.adresse_en_ligne(DOSSIER_CYCLE, "tableau_de_bord.html")
    if fichier and en_ligne:
        liens.append(f"[tableau de bord en ligne]({en_ligne}) (un seul [fichier HTML]({fichier}), sans appel réseau)")
    elif fichier:
        liens.append(f"[tableau de bord HTML]({fichier}) (un seul fichier, sans appel réseau : à ouvrir dans un "
                     "navigateur depuis une copie du dépôt, GitHub n'en montre que le code)")
    return liens


def _cycle_animation(m, s):
    """Le GIF du scénario (README) : une image par fenêtre, version claire ou sombre selon le thème du lecteur."""
    index = _medias_cycle(m, s)
    clair = m.chemin_media(DOSSIER_CYCLE, "scenario.gif")
    gif = next((x for x in (index or {}).get("medias", []) if x["fichier"] == "scenario.gif"), None)
    if not gif or not clair:
        return a_mesurer("python scripts/tracer_cycle.py", "l'animation du scénario")
    description = "Le scénario du cycle MLOps, fenêtre par fenêtre"
    image = _image_deux_themes(clair, m.chemin_media(DOSSIER_CYCLE, "scenario_sombre.gif"), description)
    legende = (f"*{description}* ({s['flux']['fenetres']} fenêtres de {s['flux']['taille_fenetre']} pièces, "
               f"{nombre(gif['duree_s'], 0)} s, en boucle). De haut en bas : les évènements, la version en service, la "
               "dérive des images (PSI), la part de verdicts NOK, les pièces défectueuses acceptées et l'état du Gardien.")
    fixe = m.chemin_media(DOSSIER_CYCLE, "scenario.png")
    liens = _liens_cycle(m) + ([f"[image fixe]({fixe})"] if fixe else [])
    return "\n\n".join([image, legende, " · ".join(liens)])


def _cycle_figure(m, s):
    """Le scénario en une image fixe (page de docs/), avec la vidéo et le tableau de bord."""
    clair = m.chemin_media(DOSSIER_CYCLE, "scenario.png")
    if not _medias_cycle(m, s) or not clair:
        return a_mesurer("python scripts/tracer_cycle.py", "le graphique du scénario")
    morceaux = [_image_deux_themes(clair, m.chemin_media(DOSSIER_CYCLE, "scenario_sombre.png"),
                                   "Le scénario du cycle MLOps : évènements, version en service, dérive, verdicts, "
                                   "pièces défectueuses acceptées et état du Gardien")]
    video, affiche = m.chemin_media(DOSSIER_CYCLE, "scenario.mp4"), m.chemin_media(DOSSIER_CYCLE, "scenario.jpg")
    if video and affiche:
        morceaux.append(f"[![Le scénario, fenêtre par fenêtre (vidéo)]({affiche})]({video})")
        morceaux.append(f"*Le même scénario en vidéo, une image par fenêtre, avec une pause à chaque évènement.* "
                        f"[Fichier MP4]({video})")
    liens = _liens_cycle(m, video=False)
    if liens:
        morceaux.append(liens[0][0].upper() + liens[0][1:] + ".")
    return "\n\n".join(morceaux)


def _cycle_flux(m, s):
    f, r, et, meta, g = s["flux"], s["reference"], s["etiquettes"], s["meta"], s["reglages"]
    numero0, v0 = next((int(n), v) for n, v in s["versions"].items() if v["nom"] == g["scenario"]["champion_initial"])
    phrases = [
        f"- **Le flux.** {nombre(f['pieces'])} pièces ({nombre(f['images'])} images des trois caméras), tirées avec remise "
        f"parmi {f['passages_distincts']} enregistrements distincts (un passage de test de ConveyorAD, tel quel ou sous "
        f"une perturbation déclarée), avec la graine {g['scenario']['graine']}. Les {f['pieces_de_rodage']} premières "
        f"sont la période de rodage; les {nombre(f['pieces'] - f['pieces_de_rodage'])} suivantes forment "
        f"{f['fenetres']} fenêtres de {f['taille_fenetre']} pièces.",
        f"- **La référence, fixée une fois.** Pendant le rodage, la version {_version(numero0, v0['nom'])} rend "
        f"{sur(r['verdicts'].get(NOK, 0), r['pieces'])} verdicts NOK."]
    e = r.get("etiquettes")
    if e:
        phrases[-1] += (f" Quand les étiquettes de ces pièces sont arrivées : {sur(e['nok_acceptees'], e['nok'])} pièces "
                        f"défectueuses acceptées, {sur(e['ok_rejetees'], e['ok'])} bonnes pièces rejetées.")
    phrases.append(
        f"- **L'inspecteur.** C'est la vérité terrain du jeu de données, livrée "
        f"{g['vigilance']['etiquettes']['retard_pieces']} pièces après le verdict. À la fin du scénario, "
        f"{nombre(et['etiquetees'])} pièces du flux sont étiquetées, {et['en_attente']} attendent encore, et l'inspecteur "
        f"a contredit {nombre(et['corrections'])} verdicts : ce sont les exemples du prochain réentraînement.")
    rejoue = meta.get("verdicts_rejoues")
    if rejoue:
        seuil = (f"le même seuil ({score(rejoue['seuil_publie'])})" if rejoue["seuil_publie"] == rejoue["seuil_rejoue"]
                 else f"un seuil de {score(rejoue['seuil_rejoue'])} au lieu de {score(rejoue['seuil_publie'])}")
        phrases.append(
            f"- **Contrôle du rejeu.** Sur les {rejoue['passages']} passages de test, le cycle rend "
            f"{sur(rejoue['verdicts_identiques'], rejoue['passages'])} verdicts identiques à ceux de l'évaluation "
            f"publiée, avec {seuil}.")
    code = meta["code"]
    phrases.append(f"- **L'exécution.** Scénario joué le {meta['date']}, orchestrateur : {meta['orchestrateur']}, "
                   f"registre : {meta['registre']}, code au commit `{code['commit'][:7]}`"
                   + (" (avec des modifications non enregistrées)" if code.get("modifie") else "") + ".")
    return "\n".join(phrases)


def _cycle_scenario(m, s):
    fenetres = {f["numero"]: f for f in m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['fenetres']}") or []}
    retours = {e["fenetre"]: e for e in s["evenements"] if e["type"] == "retour_arriere"}
    lignes, apres = [], False
    for e in s["etapes"]:
        debut, fin = e["fenetres"]
        libelle = APRES_LE_RETOUR if apres else ETAPES_CYCLE.get(e["phase"], e["phase"])
        if e["phase"] == "derive_synthetique":
            libelle += " : " + ", ".join(_perturbation(v) for v in e["variantes"])
        faits = [f"porte de qualité : version {_version(p['version'], p['nom'])} {p['suite']} (avant la fenêtre {p['fenetre']})"
                 for p in s["porte"] if debut <= p["fenetre"] <= fin]
        for a in e["actions"]:
            texte = LIBELLES_EVENEMENT.get(a["action"], a["action"])
            if a["action"] == "retour_arriere" and a["fenetre"] in retours:
                texte += f" vers la version {retours[a['fenetre']]['vers']}"
            faits.append((f"**{texte}**" if a["action"] in ACTIONS_EN_GRAS else texte) + f" (fenêtre {a['fenetre']})")
        if not faits:
            en_cours = fenetres and all(fenetres[n]["etat"] == ALARME for n in range(debut, fin + 1) if n in fenetres)
            faits = ["aucune nouvelle action" + (" : l'alarme reste en cours" if en_cours else "")]
        cellule = ("**c** · " if e["phase"].startswith("derive") and e["actions"] else "") + ", ".join(faits)
        n, v = e["niveaux"], e["verite"]
        lignes.append((libelle, f"{debut} à {fin}", _version(e["version"], e["nom_version"]),
                       f"{n['normal']} / {n['avertissement']} / {n['alarme']}",
                       sur(v["nok_acceptees"], v["nok"]), sur(v["ok_rejetees"], v["ok"]), cellule))
        apres = any(a["action"] == "retour_arriere" for a in e["actions"])
    return (tableau(["Étape de la démonstration", "Fenêtres", "Version en service",
                     "Fenêtres normales / en avertissement / en alarme", "Pièces défectueuses acceptées",
                     "Bonnes pièces rejetées", "Ce que le système a fait"], lignes)
            + f"\n\nUne fenêtre = {s['flux']['taille_fenetre']} pièces; elle porte le niveau de son signal le plus grave. "
              "Les deux colonnes de pièces mal jugées sont la vérité du rejeu : le système, lui, ne la connaît qu'avec "
              "le retard des étiquettes.")


def _cycle_lecture(m, s):
    fenetres = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['fenetres']}") or []
    etapes, evenements, g = s["etapes"], s["evenements"], s["reglages"]
    attente, noms = g["decision"]["fenetres_alarme"], {int(n): v["nom"] for n, v in s["versions"].items()}
    depart, puces = etapes[0]["verite"], []

    derive = next((f for f in fenetres if f["constat"]["derive_forte"]), None)
    if derive:
        suite = [e for e in evenements if e["fenetre"] >= derive["numero"]]
        alerte = next((e for e in suite if e["type"] == "alerte"), None)
        demande = next((e for e in suite if e["type"] == "demande_reentrainement"), None)
        hors = [x for x in derive["signaux"].values() if x["niveau"] == ALARME]
        unite = (f" (PSI; alarme à partir de {nombre(g['vigilance']['niveaux']['psi_alarme'], 2)})"
                 if all(x["methode"] == "psi" for x in hors) else "")
        texte = (f"- **La dérive est vue dès sa première fenêtre, sans étiquette.** La fenêtre {derive['numero']} sort en "
                 f"alarme : {_signaux_au_niveau(derive['signaux'], ALARME)}{unite}.")
        if alerte:
            texte += f" L'alerte est donnée à la fenêtre {alerte['fenetre']}, après {attente} fenêtres de suite"
            texte += (f", et une demande de réentraînement est ouverte à la fenêtre {demande['fenetre']} : revenir à une "
                      "version précédente ne corrigerait pas des images qui ont changé." if demande else ".")
        etape = next((e for e in etapes if e["fenetres"][0] <= derive["numero"] <= e["fenetres"][1]), None)
        if etape:
            v = etape["verite"]
            texte += (f" Pendant ces fenêtres, {sur(v['ok_rejetees'], v['ok'])} bonnes pièces sont rejetées, contre "
                      f"{sur(depart['ok_rejetees'], depart['ok'])} avant la dérive.")
        puces.append(texte)

    retour = next((e for e in evenements if e["type"] == "retour_arriere"), None)
    rang = next((i for i, e in enumerate(etapes) if retour and e["version"] == retour["de"]
                 and e["fenetres"][1] == retour["fenetre"]), None)
    if rang is not None:
        mauvaise, v = etapes[rang], etapes[rang]["verite"]
        puces.append(
            f"- **La version dégradée est retirée sans intervention.** La version "
            f"{_version(retour['de'], noms[retour['de']])} juge {mauvaise['pieces']} pièces (fenêtres "
            f"{mauvaise['fenetres'][0]} à {mauvaise['fenetres'][1]}) et accepte {sur(v['nok_acceptees'], v['nok'])} pièces "
            f"défectueuses. À la fin de la fenêtre {retour['fenetre']}, l'alias « champion » revient à la version "
            f"{retour['vers']} : {lisible(retour['motif'])}. Le délai vient des étiquettes, livrées "
            f"{g['vigilance']['etiquettes']['retard_pieces']} pièces après le verdict, puis des {attente} fenêtres "
            "d'alarme exigées.")
        if rang + 1 < len(etapes):
            w = etapes[rang + 1]["verite"]
            ecartee = s["versions"][str(retour["de"])]["etat"] == "ecartee"
            puces.append(
                f"- **Les mesures reviennent.** Après le retour arrière, la version {retour['vers']} accepte "
                f"{sur(w['nok_acceptees'], w['nok'])} pièces défectueuses ({pourcent(w['nok_acceptees'] / w['nok'])}), "
                f"contre {sur(depart['nok_acceptees'], depart['nok'])} "
                f"({pourcent(depart['nok_acceptees'] / depart['nok'])}) avant toute dérive."
                + (" La version retirée est écartée dans le registre : aucun aller-retour entre les deux versions n'est "
                   "possible." if ecartee else ""))

    texte = (f"- **Ce que la vigilance ne dit pas.** En conditions nominales, le champion accepte déjà "
             f"{sur(depart['nok_acceptees'], depart['nok'])} pièces défectueuses")
    publiee = m.lire("evaluation.json")
    if publiee:
        t = publiee["test"]
        texte += (f", du même ordre que dans l'évaluation publiée ({sur(t['matrice_confusion'][NOK][OK], t['nok'])} sur "
                  "le test)")
    puces.append(texte + ". La vigilance ne mesure pas si le modèle est bon : elle mesure s'il change.")
    return "\n".join(puces)


def _cycle_bref(m, s):
    """Le scénario en trois lignes (README) : ce que le système a fait seul, et à quelle fenêtre."""
    fenetres = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['fenetres']}") or []
    evenements, noms = s["evenements"], {int(n): v["nom"] for n, v in s["versions"].items()}
    puces = []
    derive = next((f for f in fenetres if f["constat"]["derive_forte"]), None)
    if derive:
        suite = [e for e in evenements if e["fenetre"] >= derive["numero"]]
        alerte = next((e for e in suite if e["type"] == "alerte"), None)
        demande = next((e for e in suite if e["type"] == "demande_reentrainement"), None)
        texte = (f"- **La dérive des images est repérée sans étiquette**, dès sa première fenêtre "
                 f"(fenêtre {derive['numero']})")
        if alerte:
            texte += f" : alerte à la fenêtre {alerte['fenetre']}"
            if demande:
                texte += f", demande de réentraînement à la fenêtre {demande['fenetre']}"
        puces.append(texte + ".")
    refus = next((e for e in evenements if e["type"] == "refus"), None)
    if refus:
        puces.append(f"- **Une version qui ne passe pas la porte de qualité n'entre pas en service** : la version "
                     f"{_version(refus['version'], noms[refus['version']])} est refusée avant la fenêtre "
                     f"{refus['fenetre']}.")
    retour = next((e for e in evenements if e["type"] == "retour_arriere"), None)
    if retour:
        forcee = next((e for e in evenements if e["type"] == "promotion_forcee" and e["vers"] == retour["de"]), None)
        puces.append(f"- **Une version dégradée est retirée sans intervention** : la version "
                     f"{_version(retour['de'], noms[retour['de']])}"
                     + (f", promue à dessein avant la fenêtre {forcee['fenetre']}," if forcee else "")
                     + f" est remplacée par la version {retour['vers']} à la fin de la fenêtre {retour['fenetre']}.")
    if not puces:
        return a_mesurer(COMMANDE_CYCLE, "le scénario du cycle MLOps")
    return "\n".join(puces)


def _cycle_delai(m, s):
    """Ce que coûte le délai entre la promotion d'une mauvaise version et son retrait."""
    fenetres = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['fenetres']}") or []
    retour = next((e for e in s["evenements"] if e["type"] == "retour_arriere"), None)
    servies = [f for f in fenetres if retour and f["version"] == retour["de"] and f["numero"] <= retour["fenetre"]]
    if not servies:
        return "Aucun retour arrière dans ce scénario."
    etape = next(e for e in s["etapes"] if e["version"] == retour["de"] and e["fenetres"][1] == retour["fenetre"])
    v, attente = etape["verite"], s["reglages"]["decision"]["fenetres_alarme"]
    nom = s["versions"][str(retour["de"])]["nom"]
    texte = f"La version {_version(retour['de'], nom)} entre en service à la fenêtre {servies[0]['numero']}."
    sans = next((f for f in servies if f["signaux"]["part_nok"]["niveau"] == ALARME), None)
    if sans:
        p = sans["signaux"]["part_nok"]
        texte += (f" Sans étiquette, la part de verdicts NOK sort en alarme dès la fenêtre {sans['numero']} "
                  f"({sur(p['cas'], p['total'])} verdicts NOK, contre {pourcent(p['reference'])} pendant le rodage). Ce "
                  "signal ne déclenche pourtant pas le retour arrière : une part de NOK qui baisse peut aussi vouloir "
                  "dire que la production s'améliore, et seules les étiquettes tranchent.")
    avec = next((f for f in servies if f["constat"]["etiquettes_en_alarme"]), None)
    if avec:
        e = avec["etiquetees"]
        texte += (f" Les premières étiquettes de cette version arrivent à la fenêtre {avec['numero']} : "
                  f"{sur(e['nok_acceptees'], e['nok'])} pièces défectueuses acceptées, en alarme. La condition tient "
                  f"{attente} fenêtres de suite à la fenêtre {retour['fenetre']}, et le retour arrière suit.")
    return (texte + f" Entre-temps, la mauvaise version a jugé {etape['pieces']} pièces et accepté "
                    f"{sur(v['nok_acceptees'], v['nok'])} pièces défectueuses.")


def _cycle_hysteresis(m, s):
    """Les fenêtres où le Gardien garde l'alarme alors que les mesures sont repassées sous le niveau d'alarme."""
    fenetres = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['fenetres']}") or []
    calme, episodes, en_cours = s["reglages"]["decision"]["fenetres_calme"], [], []
    for f in fenetres:
        if f["etat"] == ALARME and f["constat"]["niveau"] != ALARME:
            en_cours.append(f["numero"])
        elif en_cours:
            leve = any(a["action"] == "retour_au_calme" for a in f["actions"])
            episodes.append((en_cours, f["numero"] if leve else None))
            en_cours = []
    if not episodes:
        return "Dans ce scénario, le Gardien n'a jamais gardé l'alarme après le retour des mesures."
    puces = []
    for numeros, levee in episodes:
        quoi = (f"Fenêtre {numeros[0]}" if len(numeros) == 1 else f"Fenêtres {numeros[0]} à {numeros[-1]}")
        puces.append(f"- {quoi} : les mesures sont repassées sous le niveau d'alarme, mais le Gardien reste en alarme"
                     + (f"; il la lève à la fenêtre {levee}, après {calme} fenêtres de suite sans aucun avertissement."
                        if levee else "."))
    gel = [f["numero"] for f in fenetres if f["compteurs"]["gel"] > 0]
    if gel:
        puces.append(f"- Fenêtres {gel[0]} à {gel[-1]} : un changement de version vient d'avoir lieu, et aucune promotion "
                     "automatique n'est permise (gel).")
    ecartees = [_version(int(n), v["nom"]) for n, v in s["versions"].items() if v["etat"] == "ecartee"]
    if ecartees and s["alias"].get("precedent") is None:
        puces.append(f"- La version {', '.join(ecartees)}, quittée par le retour arrière, est écartée : l'alias "
                     "« precedent » est vide à la fin du scénario, et aucun aller-retour n'est possible.")
    return "\n".join(puces)


def _versions_mesurees(m, s):
    """{nom: (numéro, mesures sur la validation, ce que deviennent les pièces de test ou None)} pour chaque version."""
    sens = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['sensibilite']}") or {}
    return {v["nom"]: (int(numero), v["fiche"]["validation"], (sens.get("versions") or {}).get(v["nom"]))
            for numero, v in s["versions"].items()}


def _cycle_versions(m, s):
    lignes, mesurees = [], _versions_mesurees(m, s)
    for numero, v in sorted(s["versions"].items(), key=lambda c: int(c[0])):
        fiche, (_, val, vu) = v["fiche"], mesurees[v["nom"]]
        e2 = fiche["entrainements"].get("etape2") or {}
        nok_val = sum(cle.split("/")[1] == NOK for cle in val["passages"])
        sans = "à mesurer"
        if vu:
            c = vu["nominal_sans_etiquette"]
            sans = ", ".join(LIBELLES_SIGNAL.get(n, n) for n in c["en_alarme"]) or "rien"
            sans += " (dérive forte)" if c["derive_forte"] else ""
        lignes.append((
            _version(int(numero), v["nom"]), fiche["description"],
            f"{e2.get('epoques_faites', '—')} · {nombre(e2.get('validation_map50'), 3)} / {nombre(e2.get('test_map50'), 3)}",
            f"{score(fiche['seuil'])} ({'imposé' if val['seuil_impose'] else 'choisi sur la validation'})",
            f"{nombre(val['marge'], 3)} · {sur(val['nok_acceptees'], nok_val)}",
            f"{sur(vu['test']['nok_acceptees'], vu['test']['nok'])} · {sur(vu['test']['ok_rejetees'], vu['test']['ok'])}"
            if vu else "à mesurer", sans, LIBELLES_SORT.get(v["etat"], v["etat"])))
    return (tableau(["Version", "Ce que c'est", "Étape 2 : époques · mAP50 validation / test", "Seuil de décision",
                     "Validation : marge · pièces défectueuses acceptées",
                     "Test : pièces défectueuses acceptées · bonnes pièces rejetées",
                     "En conditions nominales, signaux sans étiquette en alarme", "Sort dans le registre"], lignes)
            + "\n\nLa colonne « Test » n'est jamais lue par la porte de qualité ni par la vigilance : elle sert ici à "
              "juger, après coup, si chaque décision était la bonne.")


def _cycle_challenger(m, s):
    """Le challenger présenté à la porte était-il vraiment moins bon ? La réponse vient des pièces de test."""
    mesurees, champion = _versions_mesurees(m, s), s["reglages"]["scenario"]["champion_initial"]
    textes = []
    for phase in s["reglages"]["scenario"]["phases"]:
        candidat = phase.get("challenger")
        if candidat not in mesurees or champion not in mesurees:
            continue
        (numero, val, vu), (_, val0, vu0) = mesurees[candidat], mesurees[champion]
        if not vu or not vu0:
            return a_mesurer(COMMANDE_CYCLE, "ce que deviennent les pièces de test avec chaque version")
        a, b = vu["test"], vu0["test"]
        pire_ = a["nok_acceptees"] > b["nok_acceptees"] or a["ok_rejetees"] > b["ok_rejetees"]
        constat = "l'est bien" if pire_ else "ne l'est pas"
        texte = (
            f"**Le challenger {_version(numero, candidat)}, prévu comme « version moins bonne », {constat} par pièce.** "
            f"Sur le test, il accepte {sur(a['nok_acceptees'], a['nok'])} pièces défectueuses et rejette "
            f"{sur(a['ok_rejetees'], a['ok'])} bonnes pièces; le champion, {sur(b['nok_acceptees'], b['nok'])} et "
            f"{sur(b['ok_rejetees'], b['ok'])}. Sa marge de séparation sur la validation est plus faible "
            f"({nombre(val['marge'], 3)} contre {nombre(val0['marge'], 3)}) : c'est ce que la porte de qualité lui "
            "reproche.")
        sans = vu["nominal_sans_etiquette"]
        if sans["derive_forte"] and not pire_:
            texte += (" Promu quand même, il aurait changé les sorties du modèle assez pour compter comme une dérive "
                      f"forte ({', '.join(LIBELLES_SIGNAL.get(n, n) for n in sans['en_alarme'])}) : de quoi donner "
                      "l'alerte, pas de quoi revenir en arrière, puisque les étiquettes n'auraient montré aucune "
                      "dégradation.")
        textes.append(texte)
    return "\n\n".join(textes) or "Aucun challenger n'est présenté à la porte de qualité dans ce scénario."


def _jugement_de_la_porte(p):
    """Un jugement de la porte de qualité : qui est présenté, contre qui, et le tableau de ses contrôles."""
    def ecrire(controle, x):
        """Un compte de pièces tel quel; pour le reste, la précision du contrôle, la même que dans le motif d'un
        refus et dans le tableau de bord (inspection/porte.py)."""
        return nombre(x, decimales_du_controle(controle["nom"]))

    contre = (f"contre la version {p['contre']}, sur les mêmes {len(p['candidat']['passages'])} passages de validation"
              if p["contre"] else "premier champion, jugé sur des minimums absolus")
    quand = "pendant le rodage" if p["fenetre"] == 0 else f"avant la fenêtre {p['fenetre']}"
    titre = f"**Version {_version(p['version'], p['nom'])}**, présentée {quand} ({contre}) : **{p['suite']}**."
    lignes = [(c["nom"], ecrire(c, c["valeur"]), f"{c['sens']} {ecrire(c, c['limite'])}", c["regle"],
               "passe" if c["passe"] else "**échoue**") for c in p["controles"]]
    return titre + "\n\n" + tableau(["Contrôle", "Valeur du candidat", "Limite", "Règle", "Résultat"], lignes, droite=(1,))


def _cycle_porte(m, s):
    return "\n\n".join(_jugement_de_la_porte(p) for p in s["porte"])


def _cycle_journal(m, s):
    lignes = []
    for e in s["evenements"]:
        if avant_la_fenetre(e):
            quand = "rodage" if e["fenetre"] == 0 else f"avant la {e['fenetre']}"
        else:
            quand = f"fin de la {e['fenetre']}"
        version = f"{e['de'] or '—'} → {e['vers']}" if "vers" in e else str(e.get("version", "—"))
        libelle = LIBELLES_EVENEMENT.get(e["type"], e["type"])
        lignes.append((e["date"], quand, f"**{libelle}**" if e["type"] in (*ACTIONS_EN_GRAS, "promotion_forcee") else libelle,
                       version, lisible(e["motif"])))
    return (tableau(["Date", "Fenêtre", "Évènement", "Version", "Motif noté"], lignes)
            + f"\n\n{len(s['evenements'])} évènements. Chacun est aussi un « run » daté du registre MLflow du scénario, "
              "avec les mesures de la fenêtre.")


def _cycle_signaux(m, s):
    sens = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['sensibilite']}")
    if not sens:
        return a_mesurer(COMMANDE_CYCLE, "ce que chaque signal voit de chaque dérive")

    def ligne(libelle, r):
        v = r["verite"]
        return (libelle, r["pieces"], nombre(r["images"]), _signaux_au_niveau(r["signaux"], ALARME),
                _signaux_au_niveau(r["signaux"], AVERTISSEMENT), "oui" if r["derive_forte"] else "non",
                sur(v["nok_acceptees"], v["nok"]), sur(v["ok_rejetees"], v["ok"]))

    lignes = [(f"Condition de ConveyorAD : {LIBELLES_CONDITION.get(nom, nom)}", r) for nom, r in sens["conditions"].items()]
    lignes.sort(key=lambda c: c[1]["derive_forte"])                 # la condition nominale d'abord
    lignes += [(f"Perturbation déclarée : {LIBELLES_PERTURBATION.get(nom, nom)}", r)
               for nom, r in sens["perturbations"].items()]
    nom = s["reglages"]["scenario"]["champion_initial"]
    texte = (tableau(["Passages de test", "Pièces", "Images", "Signaux en alarme (écart à la référence)",
                      "Signaux en avertissement", "Dérive forte", "Pièces défectueuses acceptées",
                      "Bonnes pièces rejetées"], [ligne(*c) for c in lignes], droite=(1, 2))
             + f"\n\nTous les passages de chaque ligne, jugés par la version « {LIBELLES_VERSION.get(nom, nom)} » et "
               "comparés à la référence du rodage. Le nombre qui suit un signal est son PSI.")
    nominal, perturbes = sens["conditions"].get("nominal"), sens["perturbations"]
    hors_nominal = [r for c, r in sens["conditions"].items() if c != "nominal"]
    if nominal and perturbes:
        memes = sum(r["verite"] == nominal["verite"] for r in perturbes.values())
        texte += (
            f"\n\n**Une dérive des images n'est pas une dégradation du modèle.** La vigilance voit une dérive forte dans "
            f"{sum(r['derive_forte'] for r in hors_nominal)} des {len(hors_nominal)} conditions non nominales et dans "
            f"{sum(r['derive_forte'] for r in perturbes.values())} des {len(perturbes)} perturbations. Pourtant, sous "
            f"{memes} des {len(perturbes)} perturbations, appliquées aux mêmes passages nominaux, les pièces mal jugées "
            "sont exactement aussi nombreuses qu'en conditions nominales. C'est pourquoi une dérive seule ne déclenche "
            "jamais de retour arrière.")
    return texte


def _cycle_fausses_alertes(m, s):
    sens = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['sensibilite']}")
    if not sens or not sens["fausses_alertes"]["fenetres_nominales_tirees"]:
        return a_mesurer(COMMANDE_CYCLE, "le taux de fausses alertes")
    fa = sens["fausses_alertes"]
    tirees, forts = fa["fenetres_nominales_tirees"], set(fa["signaux_de_derive"])
    lignes = [(LIBELLES_SIGNAL.get(nom, nom), "oui" if nom in forts else "non", c[AVERTISSEMENT], c[ALARME])
              for nom, c in fa["par_signal"].items()]
    return (tableau(["Signal", "Compte pour une « dérive forte »", "Fenêtres en avertissement", "Fenêtres en alarme"],
                    lignes, droite=(2, 3))
            + f"\n\nSur {tirees} fenêtres de {fa['taille_fenetre']} pièces tirées au hasard parmi les passages nominaux "
              f"(sans aucune dérive) : {fa['au_moins_un_avertissement']} "
              f"({pourcent(fa['au_moins_un_avertissement'] / tirees)}) ont au moins un signal hors de la référence, et "
              f"{fa['derive_forte']} ({pourcent(fa['derive_forte'] / tirees)}) seraient comptées comme une dérive forte.")


def _cycle_etiquettes(m, s):
    sens = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['sensibilite']}")
    if not sens:
        return a_mesurer(COMMANDE_CYCLE, "la plus petite dégradation que les étiquettes peuvent montrer")
    d, mobile = sens["plus_petite_degradation"], s["reglages"]["vigilance"]["etiquettes"]["fenetre_mobile"]

    def seuils(c, quoi):
        if c[AVERTISSEMENT] is None:
            return f"aucun nombre de {quoi} ne donne même un avertissement"
        texte = f"l'avertissement vient à partir de {sur(c[AVERTISSEMENT], c['pieces'])}"
        return texte + (f", l'alarme à partir de {sur(c[ALARME], c['pieces'])}" if c[ALARME] is not None
                        else ", et l'alarme est hors d'atteinte avec si peu de pièces")

    a, b = d["nok_acceptees"], d["ok_rejetees"]
    return (f"Avec {mobile} pièces étiquetées réparties comme pendant le rodage ({a['pieces']} défectueuses, "
            f"{b['pieces']} bonnes) : pour les pièces défectueuses acceptées (référence : {sur(*a['reference'])}), "
            f"{seuils(a, 'pièces acceptées')}; pour les bonnes pièces rejetées (référence : {sur(*b['reference'])}), "
            f"{seuils(b, 'pièces rejetées')}.")


def _cycle_reglages(m, s):
    lignes = []
    for section, cle, libelle, decimales, unite in REGLAGES_CYCLE:
        valeur = s["reglages"]
        for morceau in section.split("."):
            valeur = valeur[morceau]
        valeur = valeur[cle]
        ecrit = pourcent(valeur) if unite == "%" else (nombre(valeur, decimales) if decimales is not None
                                                      else nombre(valeur)) + unite
        lignes.append((libelle, ecrit, f"`[{section}] {cle}`"))
    for nom, p in s["reglages"]["perturbations"].items():
        valeurs = ", ".join(f"{c} = {cadence(float(v))}" for c, v in p.items() if c != "cameras")
        lignes.append((f"Perturbation « {_perturbation(nom)} »",
                       f"{valeurs}; {', '.join(libelle_camera(c) for c in p['cameras'])}", f"`[perturbations.{nom}]`"))
    return tableau(["Réglage", "Valeur du scénario", "Dans `configs/cycle_mlops.toml`"], lignes)


def _cycle_fenetres(m, s):
    fenetres = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['fenetres']}")
    if not fenetres:
        return a_mesurer(COMMANDE_CYCLE, "les mesures de chaque fenêtre")

    def etiquetees(f, nom, total):
        if not f["etiquetees"][total]:
            return "—"
        niveau = f["etiquettes"][nom]["niveau"]
        return sur(f["etiquetees"][nom], f["etiquetees"][total]) + (f" ({niveau})" if niveau in (AVERTISSEMENT, ALARME) else "")

    lignes, retiree = [], None                  # retiree : phase pendant laquelle un retour arrière a eu lieu
    for f in fenetres:
        phase = "après le retour arrière" if f["phase"] == retiree else PHASES_CYCLE.get(f["phase"], f["phase"])
        if f["variante"] != "origine":
            phase += f" : {_perturbation(f['variante'])}"
        if any(a["action"] == "retour_arriere" for a in f["actions"]):
            retiree = f["phase"]
        lignes.append((f["numero"], phase, f["version"], sur(f["verdicts"].get(NOK, 0), sum(f["verdicts"].values())),
                       _plus_eloigne(f["signaux"]), etiquetees(f, "nok_acceptees", "nok"), etiquetees(f, "ok_rejetees", "ok"),
                       LIBELLES_NIVEAU.get(f["constat"]["niveau"], f["constat"]["niveau"]),
                       LIBELLES_NIVEAU.get(f["etat"], f["etat"]),
                       ", ".join(LIBELLES_EVENEMENT.get(a["action"], a["action"]) for a in f["actions"])))
    return (tableau(["Fenêtre", "Ce que le flux contient", "Version", "Verdicts NOK",
                     "Signal par image le plus éloigné de la référence (PSI)",
                     "Étiquetées : pièces défectueuses acceptées", "Étiquetées : bonnes pièces rejetées",
                     "Niveau de la fenêtre", "État du Gardien", "Action"], lignes, droite=(0,))
            + "\n\nLes colonnes « Étiquetées » sont la fenêtre mobile de pièces dont l'étiquette est arrivée : c'est ce que le "
              "système sait à ce moment-là, pas la vérité de la fenêtre.")


def _cycle_demandes(m, s):
    demandes = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['demandes']}")
    if demandes is None:
        return a_mesurer(COMMANDE_CYCLE, "les demandes de réentraînement")
    if not demandes:
        return "Aucune demande de réentraînement dans ce scénario."
    puces = []
    for d in demandes:
        sources = ", ".join(f"{LIBELLES_CONDITION.get(nom, _perturbation(nom))} ({n})" for nom, n in d["sources"].items())
        puces.append(
            f"- **Demande {d['numero']}**, ouverte le {d['date']} à la fin de la fenêtre {d['fenetre']}, version "
            f"{_version(d['version_en_service']['numero'], d['version_en_service']['nom'])} en service. Motif : "
            f"{lisible(d['motif'])}. Signaux en alarme : "
            f"{', '.join(LIBELLES_SIGNAL.get(n, n) for n in d['signaux_en_alarme'])}. L'épisode commence à la fenêtre "
            f"{d['episode_depuis_la_fenetre']} : {d['pieces_de_l_episode']} pièces nouvelles ({sources}), dont "
            f"{len(d['corrections'])} déjà corrigées par l'inspecteur et {d['etiquettes_en_attente']} en attente "
            "d'étiquette.")
    return "\n".join(puces)


def _cycle_limites(m, s):
    """Les limites du cycle qui dépendent des mesures : écrites à partir des mêmes fichiers que les tableaux."""
    f, r, g = s["flux"], s["reference"], s["reglages"]
    sens = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['sensibilite']}") or {}
    rejoue, e = s["meta"].get("verdicts_rejoues"), r.get("etiquettes")
    lignes = [f"- **Un petit flux, rejoué.** Les {nombre(f['pieces'])} pièces du scénario sont tirées avec remise parmi "
              + (f"les {rejoue['passages']} passages de test de ConveyorAD" if rejoue else "les passages de test de ConveyorAD")
              + " : la même pièce revient des dizaines de fois, et les fenêtres ne sont pas indépendantes comme le "
                "seraient des pièces d'usine."]
    if e:
        lignes.append(
            f"- **La part de pièces défectueuses est celle du jeu de données, pas celle d'une usine.** "
            f"{sur(e['nok'], e['pieces'])} pièces du rodage sont défectueuses. Avec une part réaliste, bien plus faible, il "
            "faudrait beaucoup plus de pièces étiquetées pour mesurer la même dégradation.")
        lignes.append(
            f"- **Le champion de départ laisse déjà passer des défauts.** Pendant le rodage, il accepte "
            f"{sur(e['nok_acceptees'], e['nok'])} pièces défectueuses. La référence décrit donc un modèle imparfait, et la "
            "vigilance ne signale qu'un écart par rapport à lui.")
    passages = next((v["fiche"]["validation"]["passages"] for v in s["versions"].values()), [])
    if passages:
        nok_val = sum(cle.split("/")[1] == NOK for cle in passages)
        lignes.append(
            f"- **La porte de qualité juge sur très peu de pièces.** La validation compte "
            f"{pluriel(len(passages), 'passage')} : {pluriel(nok_val, 'pièce défectueuse', 'pièces défectueuses')} et "
            f"{pluriel(len(passages) - nok_val, 'bonne', 'bonnes')}. Les comptes de pièces mal "
            "jugées n'y départagent presque rien : c'est la marge de séparation qui décide, et elle ne garantit pas de "
            "meilleurs verdicts sur d'autres pièces.")
    fa = sens.get("fausses_alertes")
    if fa and fa["fenetres_nominales_tirees"]:
        n = fa["fenetres_nominales_tirees"]
        lignes.append(
            f"- **Des seuils choisis avec peu de données.** La référence repose sur {r['pieces']} pièces, et les niveaux "
            f"sont des conventions, pas des seuils réglés. Le niveau d'avertissement est bruyant : "
            f"{sur(fa['au_moins_un_avertissement'], n)} fenêtres nominales tirées au hasard ont au moins un signal hors de "
            f"la référence, et {sur(fa['derive_forte'], n)} seraient comptées comme une dérive forte.")
    d = sens.get("plus_petite_degradation")
    if d:
        a = d["nok_acceptees"]
        if a[ALARME] is not None:
            lignes.append(
                f"- **Les étiquettes ne montrent que les grosses dégradations.** Sur la fenêtre mobile de "
                f"{g['vigilance']['etiquettes']['fenetre_mobile']} pièces, l'alarme ne vient qu'à partir de "
                f"{sur(a[ALARME], a['pieces'])} pièces défectueuses acceptées, contre {sur(*a['reference'])} en "
                "référence. Une version un peu moins bonne passerait sans alarme.")
    retour = next((x for x in s["evenements"] if x["type"] == "retour_arriere"), None)
    etape = next((x for x in s["etapes"] if retour and x["version"] == retour["de"]
                  and x["fenetres"][1] == retour["fenetre"]), None)
    if etape:
        v = etape["verite"]
        lignes.append(
            f"- **Le retour arrière n'est pas immédiat.** La version dégradée a jugé {etape['pieces']} pièces et accepté "
            f"{sur(v['nok_acceptees'], v['nok'])} pièces défectueuses avant d'être retirée : le délai des étiquettes, "
            f"puis {g['decision']['fenetres_alarme']} fenêtres d'alarme de suite.")
    classes = {nom: n for nom, n in r["classes"].items() if n < g["vigilance"]["classes_psi"]}
    if classes:
        lignes.append(
            "- **Le PSI voit mal un signal presque constant.** "
            + ", ".join(f"« {LIBELLES_SIGNAL.get(nom, nom)} » n'a que {n} classes au lieu de {g['vigilance']['classes_psi']}"
                        for nom, n in classes.items())
            + " : sa valeur de référence se répète trop pour être découpée en déciles.")
    return "\n".join(lignes)


SECTIONS_CYCLE = {"scenario": _cycle_scenario, "lecture": _cycle_lecture, "bref": _cycle_bref, "animation": _cycle_animation,
                  "figure": _cycle_figure, "flux": _cycle_flux, "versions": _cycle_versions, "challenger": _cycle_challenger,
                  "porte": _cycle_porte,
                  "journal": _cycle_journal, "delai": _cycle_delai, "hysteresis": _cycle_hysteresis,
                  "signaux": _cycle_signaux,
                  "fausses_alertes": _cycle_fausses_alertes, "etiquettes": _cycle_etiquettes, "reglages": _cycle_reglages,
                  "fenetres": _cycle_fenetres, "demandes": _cycle_demandes, "limites": _cycle_limites}


def bloc_cycle(m, section=None):
    """Le cycle MLOps : une section par tableau (« scenario » par défaut). Tout vient de resultats/<découpage>/cycle/."""
    s = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['scenario']}")
    if not s:
        return a_mesurer(COMMANDE_CYCLE, "le scénario du cycle MLOps")
    return SECTIONS_CYCLE[section or "scenario"](m, s)


# ------------------------------------------------------------------ second scénario : la demande suivie d'effet

SCENARIO_REENTRAINEMENT = "reentrainement"
DOSSIER_REENTRAINEMENT = dossier_du_scenario(charger_reglages(SCENARIOS[SCENARIO_REENTRAINEMENT]))
COMMANDE_REENTRAINEMENT = f"python scripts/cycle_mlops.py --scenario {SCENARIO_REENTRAINEMENT} --entrainer"
PHASES_REENTRAINEMENT = {"defaut_connu": "avant l'arrivée : pièces conformes et défaut connu",
                         "nouveau_defaut": "le nouveau défaut arrive, avec les pièces retenues",
                         "apres_l_arrivee": "le nouveau défaut reste; seules des pièces de test passent"}
SANS_FENETRE = "Sans objet : le scénario s'est arrêté avant la première pièce."


def _re_lire(m, nom):
    return m.lire(f"{DOSSIER_REENTRAINEMENT}/{FICHIERS[nom]}")


def _re_pieces(m):
    """Une ligne par pièce du flux du second scénario, ou None si le fichier manque."""
    fichier = m.resultats / m.decoupage / DOSSIER_REENTRAINEMENT / FICHIERS["pieces"]
    if not fichier.exists():
        return None
    with gzip.open(fichier, "rt", encoding="utf-8") as f:
        return json.load(f)["pieces"]


def _re_decoupage(s):
    """Le découpage du modèle de départ, tel que le dépôt le versionne (configs/decoupages_etapes/)."""
    g = s["reglages"]
    return json.loads(fichier_decoupage(g["versions"][g["scenario"]["champion_initial"]]["decoupage"]).read_text())


def _re_classes(s):
    """(défaut connu du modèle de départ, défaut qui arrive), en clair, d'après le découpage."""
    classes = _re_decoupage(s)["classes_de_defaut"]
    return libelle_types(classes["train"]), libelle_types(classes["arrivee"])


def _liste(mots):
    """« 1 », « 1 et 5 », « 1, 4 et 5 »."""
    mots = [str(x) for x in mots]
    return mots[0] if len(mots) == 1 else ", ".join(mots[:-1]) + " et " + mots[-1]


def _re_sortes(s):
    """Les sortes de pièces du flux, d'après les réservoirs du protocole : {réservoir: (libellé, passages)}."""
    d, (connu, nouveau) = _re_decoupage(s), _re_classes(s)
    sortes = {}
    for nom, reservoir in s["reglages"]["reservoirs"].items():
        cles = passages_du_reservoir(reservoir, d)
        groupes = sorted({groupe_physique(c) for c in cles if decomposer_cle(c)["etiquette"] == NOK})
        piece = f"pièce{'s' if len(groupes) > 1 else ''} {_liste(groupes)}" if groupes else ""
        if not groupes:
            libelle = "Pièces conformes (test)"
        elif reservoir["source"] == "arrivee":
            libelle = f"{nouveau[0].upper() + nouveau[1:]} : {piece}, retenues puis arrivées"
        else:
            defaut = nouveau if nom == "defaut_nouveau" else connu
            libelle = f"{defaut[0].upper() + defaut[1:]} : {piece} (test)"
        sortes[nom] = (libelle, cles)
    return sortes


def _re_au_nouveau_defaut(m, s):
    """Les pièces du flux qui portent le défaut qui arrive (pièces de test et pièces retenues), ou [] sans fichier."""
    sortes = _re_sortes(s)
    cles = {cle for nom in ("defaut_nouveau", "arrivee") for cle in sortes.get(nom, ("", []))[1]}
    return [p for p in _re_pieces(m) or [] if p["passage"] in cles]


def _re_acceptees(pieces, version, debut=0, fin=None):
    """(acceptées, total) parmi les pièces `pieces` jugées par la version entre deux fenêtres."""
    vues = [p for p in pieces if p["version"] == version and debut <= p["fenetre"] and (fin is None or p["fenetre"] <= fin)]
    return sum(p["verdict"] == OK for p in vues), len(vues)


def _fenetres(debut, fin):
    return f"fenêtre {debut}" if debut == fin else f"fenêtres {debut} à {fin}"


def _re_evenement(e):
    """Un évènement du journal en quelques mots, avec sa place : « promotion de la version 2 (avant la fenêtre 9) »."""
    texte = LIBELLES_EVENEMENT.get(e["type"], e["type"])
    if e["type"] == "reference" and e.get("partie"):
        texte = {"signaux": "nouvelle référence fixée",
                 "etiquettes": "étiquettes du nouveau rodage arrivées"}.get(e["partie"], texte)
    elif e["type"] in ("promotion", "promotion_forcee"):
        texte += f" de la version {e['vers']}"
    elif e["type"] in ("refus", "attente"):
        texte += f" pour la version {e['version']}"
    elif e["type"] == "retour_arriere":
        texte += f" vers la version {e['vers']}"
    if e["type"] in (*ACTIONS_EN_GRAS, "promotion", REENTRAINEMENT, "refus"):
        texte = f"**{texte}**"
    quand = "pendant le rodage" if e["fenetre"] == 0 else \
        f"{'avant la' if avant_la_fenetre(e) else 'fin de la'} fenêtre {e['fenetre']}"
    return f"{texte} ({quand})"


def _re_bref(m, s):
    g, porte, d = s["reglages"], s["porte"], _re_decoupage(s)
    (connu, nouveau), p0 = _re_classes(s), s["porte"][0]
    c0, noms = p0["candidat"], {int(n): v["nom"] for n, v in s["versions"].items()}
    puces = [
        f"- **Le modèle de départ.** La version {_version(p0['version'], p0['nom'])} est entraînée sur "
        f"{len(d['splits']['train'])} passages et validée sur {len(d['splits']['val'])}, sans aucune pièce à {nouveau} : "
        f"{pluriel(len(passages_arrives(d)), 'passage est retenu', 'passages sont retenus')}. Porte de qualité du "
        f"premier champion : **{p0['suite']}**"
        + (f" ({' ; '.join(p0['motifs'])})." if p0["motifs"] else
           f". Seuil de décision choisi sur sa validation : {score(c0['seuil'])}; marge de séparation : "
           f"{nombre(c0['marge'], 3)}.")]
    if s.get("arret"):
        raison = s["arret"]["raison"]
        puces.append(f"- **Le scénario s'arrête là.** {raison[0].upper() + raison[1:]}. Aucune demande ne s'ouvre et "
                     "aucun réentraînement n'a lieu : c'est ce que le protocole prévoyait dans ce cas, et c'est ce qui "
                     "est publié.")
        return "\n".join(puces)

    etapes, evenements = s["etapes"], s["evenements"]
    phases = [p["nom"] for p in g["scenario"]["phases"]]
    pieces, nouvelles = _re_pieces(m) or [], _re_au_nouveau_defaut(m, s)

    def verite(lignes):
        total = {c: sum(e["verite"][c] for e in lignes) for c in ("nok", "nok_acceptees", "ok", "ok_rejetees")}
        return (f"{sur(total['nok_acceptees'], total['nok'])} pièces défectueuses acceptées, "
                f"{sur(total['ok_rejetees'], total['ok'])} bonnes pièces rejetées")

    def du_nouveau(version, debut, fin):
        """Ce que la version fait des pièces au nouveau défaut entre deux fenêtres : (acceptées, total)."""
        return _re_acceptees(nouvelles, version, debut, fin)

    avant = [e for e in etapes if e["phase"] == phases[0]]
    if avant:
        n = {niveau: sum(e["niveaux"][niveau] for e in avant) for niveau in (NORMAL, AVERTISSEMENT, ALARME)}
        puces.append(
            f"- **Avant l'arrivée ({_fenetres(avant[0]['fenetres'][0], avant[-1]['fenetres'][1])}).** Le flux ne contient "
            f"que des pièces conformes et des pièces à {connu}. Vérité du rejeu : {verite(avant)}. Fenêtres normales / en "
            f"avertissement / en alarme : {n[NORMAL]} / {n[AVERTISSEMENT]} / {n[ALARME]}.")
    suite = [e for e in etapes if e["phase"] != phases[0]]
    if suite:
        debut, numero0 = suite[0]["fenetres"][0], suite[0]["version"]
        fin0 = max(e["fenetres"][1] for e in suite if e["version"] == numero0)
        acceptees, total = du_nouveau(numero0, debut, fin0)
        texte = (f"- **Le nouveau défaut arrive (à partir de la fenêtre {debut}).** Des pièces à {nouveau} entrent dans le "
                 f"flux. Tant que la version {_version(numero0, noms[numero0])} est en service ({_fenetres(debut, fin0)}), ")
        texte += (f"elle accepte {sur(acceptees, total)} de ces pièces (vérité du rejeu)." if pieces else
                  f"la vérité du rejeu donne {verite([e for e in suite if e['version'] == numero0])}.")
        puces.append(texte)
    vus = [e for e in evenements if e["type"] in ("avis", "alerte")]
    puces.append("- **Ce que la vigilance voit.** " + (" ".join(
        f"{LIBELLES_EVENEMENT[e['type']].capitalize()} à la fin de la fenêtre {e['fenetre']} : {lisible(e['motif'])}."
        for e in vus) or "Aucun avis ni alerte pendant tout le scénario."))

    demandes = _re_lire(m, "demandes") or []
    if not demandes:
        puces.append("- **Aucune demande de réentraînement ne s'ouvre**, donc aucun réentraînement n'a lieu : c'est ce "
                     "que le protocole prévoyait dans ce cas, et c'est ce qui est publié.")
    for dem in demandes:
        e = dem.get("passages_entrainables") or {}
        puces.append(
            f"- **La demande de réentraînement {dem['numero']}.** Ouverte à la fin de la fenêtre {dem['fenetre']} : "
            f"{lisible(dem['motif'])}. À ce moment, {pluriel(len(e.get('arrives_et_etiquetes', [])), 'passage retenu est arrivé et étiqueté', 'passages retenus sont arrivés et étiquetés')}, "
            f"{len(e.get('arrives_sans_etiquette', []))} attendent leur étiquette et "
            f"{len(e.get('pas_encore_arrives', []))} ne sont pas encore passés.")
    sans_objet = [e for e in evenements if e["type"] == REENTRAINEMENT
                  and not any(r["fenetre"] == e["fenetre"] for r in s["reentrainements"])]
    for e in sans_objet:
        motif = lisible(e["motif"])
        puces.append(f"- **Pas de réentraînement avant la fenêtre {e['fenetre']}.** {motif[0].upper() + motif[1:]}.")
    if s.get("reentrainement_en_attente"):
        puces.append("- **Un réentraînement reste en attente à la fin du scénario** : la demande est ouverte, mais "
                     "aucune version n'a été présentée à la porte de qualité.")
    for r in s["reentrainements"]:
        ajoutes, jugement = r["passages_ajoutes"], next(j for j in porte if j["version"] == r["version"])
        etapes_ = r["entrainement"]["etapes"]
        duree = sum(x["duree_min"] or 0 for x in etapes_.values())
        puces.append(
            f"- **Le réentraînement {r['numero']}.** Lancé avant la fenêtre {r['fenetre']}, en réponse à la demande "
            f"{r['demande']}. Le cycle assemble le jeu `{r['decoupage']}` : {r['passages']['train']} passages "
            f"d'entraînement et {r['passages']['val']} de validation, dont {len(ajoutes['train'])} et "
            f"{len(ajoutes['val'])} viennent des pièces arrivées; le test ne change pas ({r['passages']['test']} "
            f"passages). Étape 1 et étape 2 entraînées en {nombre(duree, 1)} min ({r['entrainement']['mode']}).")
        candidat, champion = jugement["candidat"], jugement["champion"]
        nok_val = sum(decomposer_cle(c)["etiquette"] == NOK for c in candidat["passages"])
        texte = (
            f"- **La porte de qualité.** Sur les {len(candidat['passages'])} passages de la nouvelle validation, le "
            f"champion, remesuré avec son seuil en service ({score(champion['seuil'])}), accepte "
            f"{sur(champion['nok_acceptees'], nok_val)} pièces défectueuses; la version "
            f"{_version(jugement['version'], jugement['nom'])} en accepte {sur(candidat['nok_acceptees'], nok_val)}, "
            f"avec un seuil de {score(candidat['seuil'])}. Verdict : **{jugement['suite']}**")
        texte += f" ({' ; '.join(jugement['motifs'])})." if jugement["motifs"] else "."
        puces.append(texte)
        if jugement["suite"].startswith("promue"):
            apres = [e for e in etapes if e["version"] == r["version"]]
            if apres:
                debut, fin = apres[0]["fenetres"][0], apres[-1]["fenetres"][1]
                acceptees, total = du_nouveau(r["version"], debut, fin)
                puces.append(
                    f"- **Après la promotion ({_fenetres(debut, fin)}).** Vérité du rejeu : {verite(apres)}"
                    + (f"; parmi les pièces à {nouveau}, {sur(acceptees, total)} sont acceptées." if pieces else "."))
    references = [e for e in evenements if e["type"] == "reference" and e.get("partie") == "signaux"]
    retours = [e for e in evenements if e["type"] == "retour_arriere"]
    calmes = [e for e in evenements if e["type"] == "retour_au_calme"]
    fin = []
    if references:
        fin.append(f"nouvelle référence fixée à la fin de la fenêtre {references[0]['fenetre']}")
    fin += [f"**retour arrière** vers la version {e['vers']} à la fin de la fenêtre {e['fenetre']}" for e in retours]
    fin += [f"retour au calme à la fin de la fenêtre {e['fenetre']}" for e in calmes]
    fenetres = _re_lire(m, "fenetres") or []
    if fenetres:
        etat = fenetres[-1]["etat"]
        fin.append(f"état du Gardien à la fin du scénario (fenêtre {fenetres[-1]['numero']}) : "
                   f"**{LIBELLES_NIVEAU.get(etat, etat)}**")
    alias = s["alias"]
    fin.append(f"version en service à la fin : {_version(alias['champion'], noms[alias['champion']])}")
    suite = "; ".join(fin)
    puces.append("- **La suite.** " + suite[0].upper() + suite[1:] + ".")
    return "\n".join(puces)


def _re_scenario(m, s):
    if s.get("arret"):
        return SANS_FENETRE
    lignes, evenements = [], s["evenements"]
    rodage = [_re_evenement(e) for e in evenements if e["fenetre"] == 0]
    r0 = s["references"][0]
    lignes.append(("période de rodage", "—", f"{s['porte'][0]['version']}", "—",
                   sur(r0["etiquettes"]["nok_acceptees"], r0["etiquettes"]["nok"]),
                   sur(r0["etiquettes"]["ok_rejetees"], r0["etiquettes"]["ok"]), ", ".join(rodage) or "—"))
    for e in s["etapes"]:
        debut, fin = e["fenetres"]
        faits = [_re_evenement(x) for x in evenements if debut <= x["fenetre"] <= fin and x["fenetre"] > 0]
        n, v = e["niveaux"], e["verite"]
        lignes.append((PHASES_REENTRAINEMENT.get(e["phase"], e["phase"]), f"{debut} à {fin}" if fin > debut else str(debut),
                       _version(e["version"], e["nom_version"]), f"{n['normal']} / {n['avertissement']} / {n['alarme']}",
                       sur(v["nok_acceptees"], v["nok"]), sur(v["ok_rejetees"], v["ok"]),
                       ", ".join(faits) or "aucun évènement"))
    return (tableau(["Étape", "Fenêtres", "Version en service", "Fenêtres normales / en avertissement / en alarme",
                     "Pièces défectueuses acceptées", "Bonnes pièces rejetées", "Ce que le système a fait"], lignes)
            + f"\n\nUne fenêtre = {s['flux']['taille_fenetre']} pièces; elle porte le niveau de son signal le plus grave. "
              "Pendant un nouveau rodage, les signaux sans étiquette ne sont pas comparés : seules les mesures avec "
              "étiquettes peuvent mettre la fenêtre en avertissement ou en alarme. Les deux colonnes de pièces mal "
              "jugées sont la vérité du rejeu : le système, lui, ne la connaît qu'avec le retard des étiquettes.")


def _re_sortes_de_pieces(m, s):
    """Ce que chaque version en service fait de chaque sorte de pièce du flux (vérité du rejeu)."""
    if s.get("arret"):
        return SANS_FENETRE
    pieces = _re_pieces(m)
    if pieces is None:
        return a_mesurer(COMMANDE_REENTRAINEMENT, "ce que devient chaque sorte de pièce du flux")
    sortes = _re_sortes(s)
    sorte_de = {cle: nom for nom, (_, cles) in sortes.items() for cle in cles}

    def cases(lignes):
        cellules = []
        for nom in sortes:
            vues = [p for p in lignes if sorte_de.get(p["passage"]) == nom]
            if not vues:
                cellules.append("—")
                continue
            texte = sur(sum(p["verdict"] == NOK for p in vues), len(vues))
            indecises = sum(p["verdict"] == NON_CONCLUANT for p in vues)
            cellules.append(texte + (f" (+ {pluriel(indecises, 'non concluante')})" if indecises else ""))
        return cellules

    rodage = [p for p in pieces if p["fenetre"] == 0]
    lignes = [("rodage", _version(rodage[0]["version"], s["versions"][str(rodage[0]["version"])]["nom"]), *cases(rodage))]
    for e in s["etapes"]:
        debut, fin = e["fenetres"]
        lignes.append((f"{debut} à {fin}" if fin > debut else str(debut), _version(e["version"], e["nom_version"]),
                       *cases([p for p in pieces if debut <= p["fenetre"] <= fin])))
    return (tableau(["Fenêtres", "Version en service", *(libelle for libelle, _ in sortes.values())], lignes)
            + "\n\nChaque case : verdicts NOK sur le nombre de pièces de cette sorte passées dans ces fenêtres (vérité "
              "du rejeu). Une pièce défectueuse est interceptée quand son verdict est NOK; une pièce conforme est "
              "rejetée à tort quand son verdict est NOK. Un même passage revient plusieurs fois dans le flux : ce sont "
              f"{nombre(len(pieces))} pièces tirées de {s['flux']['passages_distincts']} passages, pas autant de pièces "
              "différentes.")


def _re_versions(m, s):
    lignes = []
    for numero, v in sorted(s["versions"].items(), key=lambda c: int(c[0])):
        fiche = v["fiche"]
        val, entrainements = fiche["validation"], fiche.get("entrainements") or {}
        fichier = fichier_decoupage(fiche["decoupage"])
        note = next((r["passages"] for r in s["reentrainements"] if r.get("version") == int(numero)), None)
        d = {c: range(n) for c, n in note.items()} if note else \
            json.loads(fichier.read_text())["splits"] if fichier.exists() else None

        def etape(nom):
            e = entrainements.get(nom) or {}
            return (f"{e.get('epoques_faites', '—')} · {nombre(e.get('validation_map50'), 3)} / "
                    f"{nombre(e.get('test_map50'), 3)}")

        nok_val = sum(decomposer_cle(cle)["etiquette"] == NOK for cle in val["passages"])
        lignes.append((
            _version(int(numero), v["nom"]), fiche["description"],
            f"{len(d['train'])} / {len(d['val'])}" if d else "à mesurer", etape("etape1"), etape("etape2"),
            f"{score(fiche['seuil'])} ({'imposé' if val['seuil_impose'] else 'choisi sur la validation'})",
            f"{nombre(val['marge'], 3)} · {sur(val['nok_acceptees'], nok_val)}",
            f"{nombre(val['latence_mediane_ms'], 1)} / {nombre(val['latence_p95_ms'], 1)} ms",
            LIBELLES_SORT.get(v["etat"], v["etat"])))
    return tableau(["Version", "Ce que c'est", "Passages d'entraînement / de validation",
                    "Étape 1 : époques · mAP50 validation / test", "Étape 2 : époques · mAP50 validation / test",
                    "Seuil de décision", "Validation : marge · pièces défectueuses acceptées",
                    "Latence par image sur la validation : médiane / 95e centile", "Sort dans le registre"], lignes)


def _re_porte(m, s):
    morceaux = []
    for p in s["porte"]:
        texte = _jugement_de_la_porte(p)
        champion = p.get("champion")
        if p.get("champion_remesure") and champion:
            nok_val = sum(decomposer_cle(c)["etiquette"] == NOK for c in champion["passages"])
            texte += (
                f"\n\nLe champion (version {p['contre']}) est remesuré sur ces {len(champion['passages'])} passages dans la "
                f"même exécution que la version candidate, avec le seuil qu'il a en service ({score(champion['seuil'])}) : "
                f"{sur(champion['nok_acceptees'], nok_val)} pièces défectueuses acceptées, "
                f"{sur(champion['ok_rejetees'], len(champion['passages']) - nok_val)} bonnes pièces rejetées, AUROC par "
                f"pièce {nombre(champion['auroc'], 2)}, marge de séparation {nombre(champion['marge'], 3)}, latence médiane "
                f"{nombre(champion['latence_mediane_ms'], 1)} ms. Le seuil de la version candidate "
                f"({score(p['candidat']['seuil'])}) est choisi sur cette même validation.")
        morceaux.append(texte)
    return "\n\n".join(morceaux)


def _re_jeu(m, s):
    if not s["reentrainements"]:
        return "Aucun réentraînement n'a été lancé dans ce scénario."
    partitions = {"train": "entraînement", "val": "validation"}
    morceaux = []
    for r in s["reentrainements"]:
        en_service = r["version_en_service"]
        texte = (
            f"**Réentraînement {r['numero']}**, lancé avant la fenêtre {r['fenetre']}, en réponse à la "
            f"demande {r['demande']}; version {_version(en_service['numero'], en_service['nom'])} en service. Jeu "
            f"`{r['decoupage']}` : {r['passages']['train']} passages d'entraînement, {r['passages']['val']} de "
            f"validation, {r['passages']['test']} de test; empreinte des données `{r['empreinte_donnees'][:12]}`. "
            f"Passages arrivés mais pas encore étiquetés, donc laissés de côté : "
            f"{len(r['passages_arrives_sans_etiquette'])}; passages retenus qui n'étaient pas encore passés : "
            f"{len(r['passages_pas_encore_arrives'])}.")
        lignes = [(f"`{cle}`", groupe_physique(cle), partitions[partition])
                  for partition in ("train", "val") for cle in r["passages_ajoutes"][partition]]
        texte += "\n\n" + tableau(["Passage arrivé, étiqueté par l'inspecteur, ajouté au jeu", "Pièce physique",
                                   "Liste rejointe"], lignes)
        etapes = r["entrainement"]["etapes"]
        lignes = [(LIBELLES_MODELE.get(e["jeu"], e["jeu"]), f"{e['epoques_faites']} sur {e['epoques_demandees']}",
                   f"{nombre(e['duree_min'], 1)} min", e["appareil"], e["date"],
                   f"`{e['commit'][:7]}`" if e.get("commit") else "—") for e in etapes.values()]
        texte += "\n\n" + tableau(["Entraînement", "Époques faites", "Durée", "Appareil", "Terminé le", "Code au commit"],
                                  lignes)
        total, quand = r["entrainement"].get("duree_totale_min"), r["entrainement"].get("lance_le")
        texte += f"\n\nMode : {r['entrainement']['mode']}."
        if total is not None:
            texte += (f" Du jeu assemblé à la version inférée (conversion, deux entraînements, inférence de la version et "
                      f"du champion) : {nombre(total, 1)} min" + (f", à partir du {quand}" if quand else "") + ". Cette "
                      f"durée n'est pas simulée dans le flux : le scénario attend "
                      f"{pluriel(s['reglages'][REENTRAINEMENT]['attente_fenetres'], 'fenêtre')} entre la demande et la "
                      "porte.")
        comparaison = _re_comme_la_chaine_publiee(m, r)
        morceaux.append(texte + (f"\n\n{comparaison}" if comparaison else ""))
    return "\n\n".join(morceaux)


def _re_comme_la_chaine_publiee(m, r):
    """Deux phrases tirées des fichiers du dépôt : le jeu assemblé a-t-il les passages du découpage de la chaîne
    publiée, et ses entraînements redonnent-ils les mesures des entraînements publiés? Une phrase manque quand ses
    fichiers manquent."""
    phrases = []
    assemble, publie = fichier_decoupage(r["decoupage"]), fichier_decoupage(m.decoupage)
    if assemble.exists() and publie.exists():
        a, b = (json.loads(fichier.read_text())["splits"] for fichier in (assemble, publie))
        memes = all(a.get(liste) == b.get(liste) for liste in ("train", "val", "test"))
        phrases.append(f"Les listes de passages du jeu `{r['decoupage']}` (entraînement, validation, test) "
                       + (f"sont celles du découpage `{m.decoupage}` de la chaîne publiée, dans le même ordre." if memes
                          else f"ne sont pas celles du découpage `{m.decoupage}` de la chaîne publiée."))
    paires = [(m.lire(f"entrainement_{e['jeu']}.json"),
               m.lire(f"{r['decoupage']}/entrainement_{e['jeu']}.json", commun=True))
              for e in r["entrainement"]["etapes"].values()]
    if paires and all(publiee and refaite for publiee, refaite in paires):
        memes = all(publiee.get(partie) == refaite.get(partie) for publiee, refaite in paires
                    for partie in ("validation", "test"))
        phrases.append("Les mesures de validation et de test des deux entraînements "
                       + ("sont, à toutes les décimales notées, celles des entraînements de la chaîne publiée." if memes
                          else "ne sont pas toutes celles des entraînements de la chaîne publiée."))
    return " ".join(phrases)


def _bilan_publie(m, cles):
    """Ce que la chaîne publiée fait des mêmes passages de test, par pièce physique (fichier evaluation.json)."""
    evaluation = m.lire("evaluation.json")
    if not evaluation:
        return None, {}
    bilan, types = {}, {}
    for ligne in evaluation["passages_test"]:
        if ligne["cle"] not in cles:
            continue
        defectueuse = ligne["verite"] == NOK
        g = bilan.setdefault(ligne["groupe"] if defectueuse else "conformes", {"passages": 0, OK: 0, NOK: 0, NON_CONCLUANT: 0})
        g["passages"] += 1
        g[ligne["verdict"]] += 1
        if defectueuse:
            types[ligne["groupe"]] = libelle_types(ligne["types_defaut"])
    return bilan, types


def _re_test(m, s):
    test = s.get("test") or {}
    if not test:
        return a_mesurer(COMMANDE_REENTRAINEMENT, "ce que chaque version fait des passages de test")
    d = _re_decoupage(s)
    publie, types = _bilan_publie(m, set(d["splits"]["test"]))
    noms = {v["nom"]: int(n) for n, v in s["versions"].items()}
    versions = sorted(test, key=lambda nom: noms.get(nom, 99))
    groupes = sorted({g for bilan in test.values() for g in bilan}, key=lambda g: (g != "conformes", g))

    def case(bilan, groupe):
        g = (bilan or {}).get(groupe)
        if not g:
            return "à mesurer"
        indecises = f" (+ {pluriel(g[NON_CONCLUANT], 'non concluant')})" if g[NON_CONCLUANT] else ""
        return sur(g[NOK], g["passages"]) + indecises

    lignes = []
    for groupe in groupes:
        libelle = "Pièces conformes" if groupe == "conformes" else \
            f"Pièce {groupe}" + (f" : {types[groupe]}" if groupe in types else "")
        lignes.append((libelle, *(case(test[nom], groupe) for nom in versions), case(publie, groupe)))
    entetes = ["Passages de test, par pièce physique",
               *(f"Version {_version(noms[nom], nom)}" if nom in noms else f"Version « {LIBELLES_VERSION.get(nom, nom)} », "
                 "jamais présentée" for nom in versions), "Chaîne publiée"]
    texte = (tableau(entetes, lignes)
             + "\n\nChaque case : verdicts NOK sur le nombre de passages. Pour une pièce défectueuse, un verdict NOK est "
               "une interception; pour les pièces conformes, c'est un rejet à tort. Ces passages ne servent à aucun "
               "entraînement, à aucune validation et à aucun choix de seuil, ni avant ni après le réentraînement.")
    contre = s["meta"].get("contre_la_chaine_publiee") or {}
    phrases = []
    for nom in versions:
        c = contre.get(nom)
        if c:
            phrases.append(f"version « {LIBELLES_VERSION.get(nom, nom)} » : {sur(c['verdicts_identiques'], c['passages'])} "
                           f"verdicts identiques (seuil {score(c['seuil_rejoue'])})")
    if phrases:
        seuil = next(c for c in contre.values() if c)["seuil_publie"]
        texte += (f"\n\nVerdicts identiques à ceux de la chaîne publiée (seuil {score(seuil)}), passage par passage : "
                  + "; ".join(phrases) + ".")
    return texte


def _re_fenetres(m, s):
    if s.get("arret"):
        return SANS_FENETRE
    fenetres = _re_lire(m, "fenetres")
    if not fenetres:
        return a_mesurer(COMMANDE_REENTRAINEMENT, "les mesures fenêtre par fenêtre")
    lignes = []
    for f in fenetres:
        e, v = (f.get("etiquettes") or {}).get("nok_acceptees") or {}, f["verite"]
        if f.get("rodage"):
            sans = "non comparés (nouveau rodage)"
        else:
            sans = _signaux_au_niveau(f["signaux"], ALARME)
            sans = "aucun en alarme" if sans == "aucun" else sans
        avec = "pas assez d'étiquettes" if not e or e.get("total") is None or e.get("niveau") == "inconnu" else \
            f"{sur(e['cas'], e['total'])} ({LIBELLES_NIVEAU.get(e['niveau'], e['niveau'])})"
        actions = ", ".join(f"**{LIBELLES_EVENEMENT.get(a['action'], a['action'])}**" if a["action"] in ACTIONS_EN_GRAS
                            else LIBELLES_EVENEMENT.get(a["action"], a["action"]) for a in f["actions"]) or "—"
        lignes.append((f["numero"], f"{f['premiere_piece']} à {f['derniere_piece']}", f["version"],
                       sur(f["verdicts"][NOK], sum(f["verdicts"].values())), sans, avec,
                       sur(v["nok_acceptees"], v["nok"]), LIBELLES_NIVEAU.get(f["constat"]["niveau"], f["constat"]["niveau"]),
                       LIBELLES_NIVEAU.get(f["etat"], f["etat"]), actions))
    return (tableau(["Fenêtre", "Pièces", "Version", "Verdicts NOK", "Signaux sans étiquette en alarme",
                     "Étiquettes tardives : pièces défectueuses acceptées", "Vérité : pièces défectueuses acceptées",
                     "Niveau de la fenêtre", "État du Gardien", "Action du Gardien"], lignes, droite=(0,))
            + "\n\nLa colonne des étiquettes tardives porte sur la fenêtre mobile des pièces déjà étiquetées de la version "
              "en service; celle de la vérité, sur les pièces de la fenêtre elle-même.")


def _re_journal(m, s):
    texte = _cycle_journal(m, s)
    if s["reentrainements"]:
        texte += (" La date notée pour un réentraînement est celle où le cycle a reçu la version entraînée; l'heure de "
                  "son lancement et sa durée sont sous « Le jeu de réentraînement ».")
    return texte


def _re_medias(m, s):
    fichier = m.medias / DOSSIER_REENTRAINEMENT / "index.json"
    index = json.loads(fichier.read_text()) if fichier.exists() else None
    return index if index and index.get("scenario_du") == s["meta"]["date"] else None


def _re_figure(m, s):
    if s.get("arret"):
        return "Aucun graphique : le scénario s'est arrêté avant la première pièce."
    clair = m.chemin_media(DOSSIER_REENTRAINEMENT, "scenario.png")
    if not _re_medias(m, s) or not clair:
        return a_mesurer(f"python scripts/tracer_cycle.py --scenario {SCENARIO_REENTRAINEMENT}",
                         "le graphique du second scénario")
    return _image_deux_themes(clair, m.chemin_media(DOSSIER_REENTRAINEMENT, "scenario_sombre.png"),
                              "Le second scénario du cycle MLOps : évènements, version en service, verdicts NOK, pièces "
                              "défectueuses acceptées et état du Gardien")


def _re_execution(m, s):
    meta, code, f = s["meta"], s["meta"]["code"], s["flux"]
    texte = (f"Scénario joué le {meta['date']}, orchestrateur : {meta['orchestrateur']}, registre : {meta['registre']}, "
             f"code au commit `{code['commit'][:7]}`"
             + (" (avec des modifications non enregistrées)" if code.get("modifie") else "") + ".")
    if not s.get("arret"):
        texte += (f" Flux : {nombre(f['pieces'])} pièces ({nombre(f['images'])} images des trois caméras), dont "
                  f"{f['pieces_de_rodage']} de rodage, puis {f['fenetres']} fenêtres de {f['taille_fenetre']} pièces, "
                  f"tirées de {f['passages_distincts']} passages par permutations successives, avec la graine "
                  f"{s['reglages']['scenario']['graine']}.")
    return texte


def _re_readme(m, s):
    """La ligne du README : ce que le second scénario a donné, quelle qu'en soit l'issue, et le lien vers le détail."""
    _, nouveau = _re_classes(s)
    lien = f"([détail]({m.lien('docs/cycle_mlops.md')}#le-second-scenario-la-demande-suivie-deffet))"
    debut = f"- **Second scénario : un défaut jamais vu arrive ({nouveau}).** "
    if s.get("arret"):
        return debut + f"Le modèle de départ ne passe pas la porte de qualité : le scénario s'arrête là {lien}."
    nouvelles, numero0 = _re_au_nouveau_defaut(m, s), s["porte"][0]["version"]
    if not nouvelles:
        return a_mesurer(COMMANDE_REENTRAINEMENT, "ce que devient le défaut qui arrive")
    acceptees, total = _re_acceptees(nouvelles, numero0)
    texte = debut + f"Le modèle de départ accepte {acceptees} des {total} pièces qui le portent"
    if not s["demandes"]:
        return texte + f" : aucune demande ne s'ouvre, aucun réentraînement n'a lieu {lien}."
    if not s["reentrainements"]:
        return texte + f"; une demande de réentraînement s'ouvre, sans réentraînement {lien}."
    r = s["reentrainements"][-1]
    if r["suite"].startswith("promue"):
        retour = any(e["type"] == "retour_arriere" for e in s["evenements"])
        return (texte + f"; le cycle réentraîne, et la version promue en accepte {sur(*_re_acceptees(nouvelles, r['version']))}"
                + ("; un retour arrière la retire ensuite" if retour else "") + f" {lien}.")
    return texte + f"; le cycle réentraîne, mais la version produite est {r['suite']} : le modèle de départ reste {lien}."


SECTIONS_REENTRAINEMENT = {"bref": _re_bref, "readme": _re_readme, "figure": _re_figure, "scenario": _re_scenario,
                           "pieces": _re_sortes_de_pieces, "versions": _re_versions, "porte": _re_porte, "jeu": _re_jeu,
                           "test": _re_test, "fenetres": _re_fenetres, "journal": _re_journal,
                           "execution": _re_execution}


def bloc_reentrainement(m, section=None):
    """Le second scénario du cycle MLOps (« bref » par défaut). Tout vient de
    resultats/<découpage>/cycle_reentrainement/."""
    s = _re_lire(m, "scenario")
    if not s:
        return a_mesurer(COMMANDE_REENTRAINEMENT, "le second scénario du cycle MLOps")
    return SECTIONS_REENTRAINEMENT[section or "bref"](m, s)


# ------------------------------------------------------------------ branche d'anomalies (expérience déclarée)

COMMANDE_ANOMALIES = "python scripts/branche_anomalies.py"
PAGE_ANOMALIES = "docs/branche_anomalies.md"
LIBELLES_LECTURE = {N_INTERCEPTE_PAS: "la branche n'intercepte pas la marque d'encre",
                    VOIT: "la branche voit la marque d'encre", PARTAGE: "résultat partagé"}
# Les conditions de la grille, telles que le protocole les nomme quand elles manquent, dites en une phrase.
SUR_L_ENCRE = "zone la plus anormale sur l'encre"
LIBELLES_MANQUE = {"passages interceptés": "trop peu de passages de la pièce sont rejetés",
                   "pièces conformes du test rejetées": "des pièces conformes du test sont rejetées",
                   "pièces conformes jamais vues rejetées": "trop de pièces conformes jamais vues sont rejetées",
                   SUR_L_ENCRE: "la zone la plus anormale est trop rarement sur l'encre"}


def _an_lire(m):
    """(protocole, mesures du découpage de base, conclusion, {pli: mesures}). Ce qui manque vaut None, ou n'est pas
    dans le dictionnaire des plis."""
    protocole = charger_protocole()
    dossier, base = protocole["branche"]["dossier"], protocole["branche"]["decoupage"]
    plis = {nom: m.lire(f"{nom}/{dossier}/branche.json", commun=True) for nom in protocole["branche"]["plis"]}
    return (protocole, m.lire(f"{base}/{dossier}/branche.json", commun=True),
            m.lire(f"{base}/{dossier}/conclusion.json", commun=True), {nom: p for nom, p in plis.items() if p})


def _an_piece(p):
    """(nom de la pièce visée, libellé de son défaut)."""
    c = p["controles"]
    return c["piece"], LIBELLES_DEFAUT.get(c["classe"], c["classe"])


def _an_case(bilan, groupe):
    g = (bilan or {}).get(groupe)
    if not g:
        return "à mesurer" if bilan is None else "—"
    indecises = f" (+ {pluriel(g['non_concluants'], 'non concluant')})" if g["non_concluants"] else ""
    return sur(g["rejetes"], g["passages"]) + indecises


def _an_somme(bilan, conformes):
    """(passages rejetés, passages) des pièces conformes, ou de toutes les pièces défectueuses."""
    groupes = [g for nom, g in (bilan or {}).items() if (nom == CONFORMES) == conformes]
    return sum(g["rejetes"] for g in groupes), sum(g["passages"] for g in groupes)


def _an_protocole(m, p, base, conclusion, plis):
    b, f, d, s, g, c = p["branche"], p["fenetre"], p["description"], p["score"], p["lecture"], p["controles"]
    piece, classe = _an_piece(p)
    decoupage = lire_decoupage(b["decoupage"])
    n_piece, n_banque = len(passages_de_la_piece(p, decoupage)), len(passages_de_la_banque(p, decoupage))
    jamais = c["conformes_jamais_vus"]
    conformes = ("aucune pièce conforme du test rejetée" if not g["conformes_du_test_rejetees_au_plus"] else
                 f"au plus {g['conformes_du_test_rejetees_au_plus']} pièces conformes du test rejetées")
    lignes = [
        ("Ce que la branche apprend",
         f"Les {n_banque} passages conformes d'entraînement du découpage `{b['decoupage']}`. Aucune pièce défectueuse, "
         "aucun passage de validation, aucun passage de test."),
        ("La méthode",
         f"PatchCore, écrit pour le projet : le réseau `{d['reseau']}` de torchvision (poids `{d['poids']}`, gelé), "
         f"couches {' et '.join(f'`{nom}`' for nom in d['couches'])}; une banque par caméra, qui garde "
         f"{pourcent(p['sous_echantillon']['part'])} des zones vues. Aucun entraînement, aucun réglage par essais."),
        ("Où elle regarde",
         "La pièce est repérée et suivie par l'étape 1 et le suiveur de la chaîne. Autour d'elle, une fenêtre carrée de "
         f"côté fixe par caméra (centile {f['centile']} du plus grand côté des boîtes, fois {cadence(f['marge'])}), "
         f"réduite à {f['cote_reduit']} px. Seules les zones situées dans la boîte de la pièce sont notées."),
        ("De l'image au verdict",
         "Les règles de la chaîne, sans en changer une. Score d'une image : sa zone la plus anormale. Score d'une "
         f"caméra : moyenne des {s['images_retenues']} images les plus suspectes, si la pièce est suivie sur au moins "
         f"{s['images_minimum']} images. Score de la pièce : le plus élevé des caméras. Seuil : choisi sur la "
         "validation par la règle de la chaîne, sans le test."),
        ("La seule analyse secondaire",
         "Moyenne de toutes les images, puis moyenne des caméras : la règle que recommande l'auteur du jeu de données. "
         "Elle est rapportée à côté et ne remplace pas l'analyse principale."),
        ("Contrôle a : des pièces conformes jamais vues",
         f"Dans chacun des {len(b['plis'])} plis officiels, la banque, l'étape 1 et le seuil sont ceux du pli. On compte "
         f"les passages conformes de test que la branche rejette ({jamais} passages, dont le connecteur n'est ni dans "
         "l'entraînement ni dans la validation du pli)."),
        ("Contrôle b : ce qui fait le verdict",
         f"Sur les images qui font le score de la pièce {piece} : la zone la plus anormale touche-t-elle le masque "
         "d'encre de l'auteur? Et, dans une image, les pixels d'encre sont-ils classés au-dessus du reste de la pièce "
         "(AUROC des pixels)? Les masques ne servent qu'à cela."),
        ("Contrôle c", "La pièce 7 et la pièce 8 à part : c'est le même connecteur."),
        ("Lecture « n'intercepte pas »",
         f"Au plus {g['n_intercepte_pas_au_plus']} des {n_piece} passages de test de la pièce {piece} ({classe}) rejetés."),
        ("Lecture « voit la marque d'encre »",
         f"Au moins {g['voit_au_moins']} de ces {n_piece} passages rejetés, {conformes}, au plus "
         f"{g['conformes_jamais_vues_rejetees_au_plus']} des {jamais} passages conformes jamais vus rejetés, et la zone la "
         f"plus anormale sur l'encre dans au moins {pourcent(g['part_des_images_sur_l_encre_au_moins'])} des images qui "
         "font le score."),
        ("Lecture « partagé »",
         "Tout autre cas, avec la condition qui manque. Rejeter la pièce sans que la zone la plus anormale soit sur "
         "l'encre, c'est reconnaître une pièce inconnue."),
    ]
    return (tableau(["Point du protocole", "Ce qui est fixé avant la mesure"], lignes)
            + f"\n\nCe tableau est écrit à partir du fichier du protocole, "
              f"[`configs/branche_anomalies.toml`]({m.lien('configs/branche_anomalies.toml')}), qui dit aussi pourquoi.")


def _an_lecture(p, principal):
    """La grille de lecture en une phrase, ou ce qui empêche de la lire."""
    if principal["conclusion"] is None:
        return "à lire quand tous les plis seront mesurés (" + "; ".join(principal["manque"]) + ")"
    texte = LIBELLES_LECTURE[principal["conclusion"]]
    if principal["conclusion"] == PARTAGE:
        texte += (". Conditions non remplies pour dire qu'elle voit la marque : "
                  + "; ".join(LIBELLES_MANQUE.get(x, x) for x in principal["manque"]))
    if principal.get("plis_mesures") is False:       # protocole qui fixe l'ordre des mesures (seconde expérience)
        texte += ". Les plis ne sont pas mesurés : aucun de leurs résultats ne pouvait plus changer cette lecture"
    return texte


def _an_piece_inconnue(principal):
    """Ce que le protocole dit d'avance du cas où la pièce est rejetée sans que l'encre soit ce qui est vu."""
    manque = principal["manque"] if principal["conclusion"] == PARTAGE else []
    if SUR_L_ENCRE not in manque or "passages interceptés" in manque:
        return ""
    return (" Le protocole le disait d'avance : rejeter la pièce sans que la zone la plus anormale soit sur l'encre, "
            "c'est reconnaître une pièce inconnue.")


def _an_bref(m, p, base, conclusion, plis):
    piece, classe = _an_piece(p)
    principal, secondaire = conclusion[PRINCIPALE], conclusion[SECONDAIRE]
    puces = [f"- **Sur le test.** La branche rejette {principal['interceptes']} des "
             f"{principal['passages_de_la_piece']} passages de la pièce {piece} ({classe}), et "
             f"{principal['conformes_du_test_rejetees']} des {principal['conformes_du_test']} passages conformes."]
    complet = principal["conformes_jamais_vues_rejetees"] is not None
    if complet:
        rejetee = sum(x["piece_rejetee"] for x in principal["plis"].values())
        passages = sum(x["passages_de_la_piece"] for x in principal["plis"].values())
        puces.append(f"- **Des pièces conformes jamais vues (contrôle a).** Dans les {len(principal['plis'])} plis, la "
                     f"branche rejette {principal['conformes_jamais_vues_rejetees']} des "
                     f"{principal['conformes_jamais_vus']} passages conformes dont elle n'a jamais vu le connecteur. "
                     f"Dans ces mêmes plis, elle rejette la pièce {piece} {rejetee} fois sur {passages}.")
    else:
        puces.append("- **Des pièces conformes jamais vues (contrôle a).** "
                     + a_mesurer(COMMANDE_ANOMALIES, "les plis qui manquent"))
    e = base["encre"]
    combien = f"{e['sur_l_encre']} d'entre elles" if e["sur_l_encre"] else "aucune"
    puces.append(f"- **Ce qui fait le verdict (contrôle b).** Sur les {e['images']} images qui font le score de la "
                 f"pièce {piece}, la zone la plus anormale touche l'encre dans {combien}." if e["images"] else
                 "- **Ce qui fait le verdict (contrôle b).** Aucune image de la pièce visée n'a pu être lue.")
    puces.append(f"- **Lecture, selon la grille fixée avant la mesure : {_an_lecture(p, principal)}.**"
                 + _an_piece_inconnue(principal))
    jamais = (f", {secondaire['conformes_jamais_vues_rejetees']} des {secondaire['conformes_jamais_vus']} passages "
              "conformes jamais vus" if secondaire["conformes_jamais_vues_rejetees"] is not None else "")
    puces.append(f"- **Analyse secondaire** (moyenne des images, puis des caméras). Rejetés : {secondaire['interceptes']} "
                 f"des {secondaire['passages_de_la_piece']} passages de la pièce {piece}, "
                 f"{secondaire['conformes_du_test_rejetees']} des {secondaire['conformes_du_test']} passages conformes du "
                 f"test{jamais}. Elle ne remplace pas l'analyse principale.")
    ensemble = base.get("avec_la_chaine")
    if ensemble:
        (nok_c, nok), (ok_c, ok) = (_an_somme(ensemble["chaine_seule"], conformes) for conformes in (False, True))
        (nok_e, _), (ok_e, _) = (_an_somme(ensemble["ensemble"], conformes) for conformes in (False, True))
        puces.append(f"- **À côté de la chaîne publiée.** La chaîne seule intercepte {nok_c} des {nok} passages "
                     f"défectueux du test et rejette {ok_c} des {ok} passages conformes. Si une pièce était rejetée dès que "
                     f"la chaîne ou la branche dit NOK, ce seraient {nok_e} sur {nok} et {ok_e} sur {ok}. Les résultats "
                     "publiés de la chaîne ne changent pas : ajouter la branche serait une autre décision.")
    return "\n".join(puces)


SCORES_PATCHCORE = ("Ces scores sont des distances dans l'espace du réseau : ils ne se comparent pas aux scores de la "
                    "chaîne.")


def _an_test(m, p, base, conclusion, plis, nom="Branche d'anomalies", scores=SCORES_PATCHCORE):
    ensemble = base.get("avec_la_chaine") or {}
    bilans = [base[PRINCIPALE]["bilan"], base[SECONDAIRE]["bilan"], ensemble.get("chaine_seule"), ensemble.get("ensemble")]
    groupes = sorted({g for bilan in bilans if bilan for g in bilan}, key=lambda g: (g != CONFORMES, g))
    _, types = _bilan_publie(m, {x["cle"] for x in base[PRINCIPALE]["passages_test"]})
    lignes = [("Pièces conformes" if g == CONFORMES else f"Pièce {g}" + (f" : {types[g]}" if g in types else ""),
               *(_an_case(bilan, g) for bilan in bilans)) for g in groupes]
    seuils = base[PRINCIPALE]["seuil"], base[SECONDAIRE]["seuil"]
    return (tableau(["Passages de test, par pièce physique", nom, "Analyse secondaire",
                     "Chaîne publiée", "Chaîne ou branche"], lignes)
            + "\n\nChaque case : passages rejetés (verdict NOK) sur le nombre de passages. Pour une pièce défectueuse, "
              "un rejet est une interception; pour les pièces conformes, c'est un rejet à tort. « Chaîne ou branche » : "
              "NOK dès que l'une des deux dit NOK."
            + f"\n\nSeuil de la branche, choisi sur la validation : {nombre(seuils[0]['seuil'], 2)} (entre le score le plus "
              f"bas d'une pièce défectueuse, {nombre(seuils[0]['plus_basse_nok'], 2)}, et le plus haut d'une pièce conforme "
              f"sous lui, {nombre(seuils[0]['plus_haute_ok_dessous'], 2)}); la validation compte "
              f"{pluriel(seuils[0]['passages_nok'], 'passage défectueux', 'passages défectueux')} et "
              f"{pluriel(seuils[0]['passages_ok'], 'passage conforme', 'passages conformes')}, dont "
              f"{seuils[0]['ok_au_dessus_du_seuil']} au-dessus du seuil. Analyse secondaire : "
              f"{nombre(seuils[1]['seuil'], 2)}, {seuils[1]['ok_au_dessus_du_seuil']} au-dessus. " + scores)


PLIS_PATCHCORE = ("Passages conformes dans la banque", "la banque")


def _an_plis(m, p, base, conclusion, plis, appris=PLIS_PATCHCORE):
    piece, _ = _an_piece(p)
    lignes = []
    for nom in p["branche"]["plis"]:
        mesures = plis.get(nom)
        if not mesures:
            lignes.append((f"`{nom}`",) + ("à mesurer",) * 5)
            continue
        principal, secondaire = mesures[PRINCIPALE]["bilan"], mesures[SECONDAIRE]["bilan"]
        lignes.append((f"`{nom}`", len(mesures["banque"]["passages"]), _an_case(principal, CONFORMES),
                       _an_case(principal, piece), _an_case(secondaire, CONFORMES), _an_case(secondaire, piece)))
    principal = conclusion[PRINCIPALE]
    if principal["conformes_jamais_vues_rejetees"] is not None:
        secondaire = conclusion[SECONDAIRE]
        somme = lambda a, cle: sum(x[cle] for x in a["plis"].values())      # noqa: E731
        lignes.append(("**Les plis réunis**", "—",
                       f"**{sur(principal['conformes_jamais_vues_rejetees'], principal['conformes_jamais_vus'])}**",
                       f"**{sur(somme(principal, 'piece_rejetee'), somme(principal, 'passages_de_la_piece'))}**",
                       sur(secondaire["conformes_jamais_vues_rejetees"], secondaire["conformes_jamais_vus"]),
                       sur(somme(secondaire, "piece_rejetee"), somme(secondaire, "passages_de_la_piece"))))
    return (tableau(["Pli", appris[0], "Passages conformes jamais vus rejetés",
                     f"Pièce {piece} rejetée", "Analyse secondaire : conformes jamais vus rejetés",
                     f"Analyse secondaire : pièce {piece} rejetée"], lignes)
            + f"\n\nDans chaque pli, {appris[1]}, l'étape 1 qui repère la pièce et le seuil sont ceux du pli : les "
              "connecteurs conformes de son test n'ont servi à rien d'autre.")


def _an_encre(m, p, base, conclusion, plis):
    piece, classe = _an_piece(p)
    e, seuil = base["encre"], base[PRINCIPALE]["seuil"]["seuil"]
    scores = {x["cle"]: x for x in base[PRINCIPALE]["passages_test"]}
    lignes, par_piece = [], {}
    for x in e["passages"]:
        compte = par_piece.setdefault(x["piece"], {"passages": 0, "rejetes": 0, "images": 0, "sur_l_encre": 0})
        compte["passages"] += 1
        compte["rejetes"] += x["verdict"] == NOK
        compte["images"] += len(x["images"])
        compte["sur_l_encre"] += sum(image["sur_l_encre"] for image in x["images"])
        lignes.append((f"`{x['cle']}`", x["piece"], LIBELLES_CONDITION.get(x["condition"], x["condition"]),
                       LIBELLES_VERDICT.get(x["verdict"], x["verdict"]), nombre(scores[x["cle"]]["score"], 2),
                       libelle_camera(x["camera_decisive"]) if x["camera_decisive"] else "—",
                       sur(sum(image["sur_l_encre"] for image in x["images"]), len(x["images"])) if x["images"] else "—"))
    texte = (tableau(["Passage de test", "Pièce", "Condition", "Verdict de la branche", "Score de la pièce",
                      "Caméra décisive", "Images qui font le score : zone la plus anormale sur l'encre"], lignes)
             + f"\n\nSeuil de la branche : {nombre(seuil, 2)}. Les images qui font le score sont les plus suspectes de la "
               "caméra décisive : c'est leur moyenne qui décide du verdict.")
    if par_piece:
        texte += ("\n\n**La pièce 7 et la pièce 8 à part (contrôle c).** "
                  + "; ".join(f"pièce {numero} : {sur(c['rejetes'], c['passages'])} passages rejetés, zone la plus anormale "
                              f"sur l'encre dans {sur(c['sur_l_encre'], c['images'])} images qui font le score"
                              for numero, c in sorted(par_piece.items())) + ".")
    aurocs = [f"{libelle_camera(camera)} : {nombre(a['mediane'], 2)} (médiane de {pluriel(a['images'], 'image')})"
              for camera, a in sorted(e["auroc_des_pixels"].items()) if a["images"]]
    if aurocs:
        texte += (f"\n\n**Dans une image, l'encre est-elle classée au-dessus du reste de la pièce?** AUROC des pixels "
                  f"« {classe} » contre les autres pixels de la pièce, sur les images de la pièce {piece} où de l'encre est "
                  "visible : " + "; ".join(aurocs) + ". 0,50 : l'encre n'est pas distinguée; 1,00 : toutes les zones "
                  "d'encre sont plus anormales que le reste.")
    return texte


def _an_execution(m, p, base, conclusion, plis):
    meta, banque = base["meta"], base["banque"]
    lignes = [(libelle_camera(camera), f"{c['cote_de_fenetre']} px", c["images"], nombre(c["zones_vues"]),
               nombre(c["zones_gardees"])) for camera, c in sorted(banque["cameras"].items())]
    texte = tableau(["Banque de la caméra", "Côté de la fenêtre", "Images conformes décrites", "Zones vues",
                     "Zones gardées"], lignes, droite=(2, 3, 4))
    code = meta["code"]
    texte += (f"\n\nDécoupage `{meta['decoupage']}` mesuré le {meta['date']} sur {meta['appareil']}, en "
              f"{nombre(meta['duree_min'], 1)} min, code au commit `{(code.get('commit') or 'inconnu')[:7]}`"
              + (" (avec des modifications non enregistrées)" if code.get("modifie") else "")
              + f"; torch {meta['versions']['torch']}, torchvision {meta['versions']['torchvision']}. La pièce est "
                f"repérée par l'étape 1 de ce découpage (`{meta['etape1']['poids']}`).")
    latence = base.get("latence")
    if latence:
        texte += (f" Temps de la branche seule, par image : médiane {nombre(latence['mediane'], 1)} ms, 95e centile "
                  f"{nombre(latence['p95'], 1)} ms sur {nombre(latence['images'])} images (découpe de la fenêtre, "
                  "description et distance à la banque; lecture du fichier et étape 1 exclues). Ce temps s'ajouterait à "
                  "celui de la chaîne : la branche n'y est pas intégrée.")
    autres = [f"`{nom}` le {x['meta']['date']} ({nombre(x['meta']['duree_min'], 1)} min)" for nom, x in plis.items()]
    if autres:
        texte += " Plis : " + ", ".join(autres) + "."
    actuel = hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
    empreintes = {meta["protocole_sha256"], conclusion["protocole_sha256"], *(x["meta"]["protocole_sha256"] for x in plis.values())}
    texte += (f"\n\nEmpreinte du protocole au moment des mesures : `{meta['protocole_sha256'][:12]}`. "
              + ("C'est celle du fichier versionné : le protocole n'a pas changé depuis." if empreintes == {actuel} else
                 "**Elle n'est pas celle du fichier versionné pour toutes les mesures : le protocole a changé depuis, ou "
                 "entre deux mesures.**"))
    return texte


def phrase_anomalies(m):
    """Une phrase pour la liste des limites, à la suite du compte des passages que la chaîne ne détecte pas : ce que
    la branche d'anomalies en a fait, ou rien tant que la grille de lecture ne peut pas être lue."""
    protocole, base, conclusion, _ = _an_lire(m)
    principal = (conclusion or {}).get(PRINCIPALE)
    if not base or not principal or principal["conclusion"] is None:
        return ""
    lien, rejetes = f"([détail]({m.lien(PAGE_ANOMALIES)}))", principal["interceptes"]
    if principal["conclusion"] == N_INTERCEPTE_PAS:
        return (f" Une branche d'anomalies essayée à part n'en rejette {'aucun' if not rejetes else f'que {rejetes}'} "
                f"{lien}.")
    conformes = any("conformes" in x for x in principal["manque"])
    seconde = _an_seconde_methode(m, principal) if principal["conclusion"] == PARTAGE and conformes else None
    if seconde is not None:
        return (f" Deux méthodes d'anomalies essayées à part en rejettent {rejetes},{seconde} mais aussi des pièces "
                f"conformes {lien}.")
    suite = ("en voyant l'encre" if principal["conclusion"] == VOIT else
             "mais aussi des pièces conformes" if conformes else "sans que ce soit concluant")
    return f" Une branche d'anomalies essayée à part en rejette {rejetes}, {suite} {lien}."


def _an_seconde_methode(m, premiere):
    """Ce que la seconde méthode ajoute à la phrase des limites, quand elle se lit comme la première : autant de
    passages rejetés, des pièces conformes rejetées elle aussi, la même lecture. "" si elle n'ajoute rien, une incise
    si elle seule remplit la condition de la grille sur l'encre, None si les deux ne tiennent pas en une phrase (ou
    si la seconde n'est pas mesurée) : la phrase de la première reste alors telle quelle."""
    _, base, conclusion, _ = _dn_lire(m)
    seconde = (conclusion or {}).get(PRINCIPALE)
    if not base or not seconde or seconde["conclusion"] != PARTAGE or seconde["interceptes"] != premiere["interceptes"]:
        return None
    if "passages interceptés" in seconde["manque"] or not any("conformes" in x for x in seconde["manque"]):
        return None
    seule = SUR_L_ENCRE in premiere["manque"] and SUR_L_ENCRE not in seconde["manque"]
    return " la seconde en regardant l'encre," if seule else ""


SECTIONS_ANOMALIES = {"bref": _an_bref, "test": _an_test, "plis": _an_plis, "encre": _an_encre,
                      "execution": _an_execution}


def bloc_anomalies(m, section=None):
    """La branche d'anomalies, expérience déclarée (« bref » par défaut). Le bloc « protocole » se lit dans le
    fichier du protocole; les autres, dans resultats/<découpage>/branche_anomalies/."""
    protocole, base, conclusion, plis = _an_lire(m)
    if section == "protocole":
        return _an_protocole(m, protocole, base, conclusion, plis)
    if not base or not conclusion:
        return a_mesurer(COMMANDE_ANOMALIES, "la branche d'anomalies")
    return SECTIONS_ANOMALIES[section or "bref"](m, protocole, base, conclusion, plis)


# ------------------------------------------------------------------ branche d'anomalies, seconde expérience (Dinomaly)

PROTOCOLE_DINOMALY = RACINE / "configs" / "branche_anomalies_dinomaly.toml"
COMMANDE_DINOMALY = "python scripts/branche_anomalies_dinomaly.py"
SCORES_DINOMALY = ("Ces scores sont des écarts entre ce que l'encodeur décrit et ce que le décodeur redonne : ils ne se "
                   "comparent ni aux scores de la chaîne ni à ceux de la première expérience.")
PLIS_DINOMALY = ("Passages conformes appris", "les modèles appris")


def _dn_lire(m):
    """Comme `_an_lire`, pour la seconde expérience. Un essai rapide (`--essai`) n'est pas une mesure : il n'est pas lu."""
    protocole = charger_protocole(PROTOCOLE_DINOMALY)
    dossier, base = protocole["branche"]["dossier"], protocole["branche"]["decoupage"]

    def lire(chemin):
        mesures = m.lire(chemin, commun=True)
        essai = mesures and (mesures.get("essai") or (mesures.get("meta") or {}).get("essai"))
        return None if essai else mesures
    plis = {nom: lire(f"{nom}/{dossier}/branche.json") for nom in protocole["branche"]["plis"]}
    return (protocole, lire(f"{base}/{dossier}/branche.json"), lire(f"{base}/{dossier}/conclusion.json"),
            {nom: x for nom, x in plis.items() if x})


def _dn_plis_en_bref(p, principal):
    """Le contrôle a, selon l'ordre des mesures que fixe le protocole : mesuré, à mesurer, ou non mesuré avec la raison."""
    piece, _ = _an_piece(p)
    if principal["conformes_jamais_vues_rejetees"] is not None:
        rejetee = sum(x["piece_rejetee"] for x in principal["plis"].values())
        passages = sum(x["passages_de_la_piece"] for x in principal["plis"].values())
        return (f"Dans les {len(principal['plis'])} plis, Dinomaly rejette {principal['conformes_jamais_vues_rejetees']} "
                f"des {principal['conformes_jamais_vus']} passages conformes dont il n'a jamais vu le connecteur. Dans ces "
                f"mêmes plis, il rejette la pièce {piece} {rejetee} fois sur {passages}.")
    if principal["plis_a_mesurer"]:
        return ("Les trois conditions lisibles sur le découpage principal sont remplies : ce sont les plis qui "
                "décident. " + a_mesurer(COMMANDE_DINOMALY, "les plis"))
    return ("Non mesuré. Le protocole fixe l'ordre des mesures : les plis ne sont mesurés que s'ils peuvent encore "
            "changer la lecture, et ici aucun de leurs résultats ne le pouvait.")


def _dn_encre_en_bref(p, base):
    """Le contrôle b en une phrase, et la mesure rapportée à côté de la grille : la part des points du score sur l'encre."""
    piece, _ = _an_piece(p)
    e = base["encre"]
    if not e["images"]:
        return "Aucune image de la pièce visée n'a pu être lue."
    combien = f"{e['sur_l_encre']} d'entre elles" if e["sur_l_encre"] else "aucune"
    texte = (f"Sur les {e['images']} images qui font le score de la pièce {piece}, la zone la plus anormale touche "
             f"l'encre dans {combien}.")
    part = e.get("part_des_points_du_score_sur_l_encre")
    if part is not None:
        texte += (f" À côté de la grille : en moyenne, {pourcent(part)} des points qui font la note de ces images sont "
                  "dans une zone qui touche l'encre.")
    return texte


def _dn_premiere_experience(m, p):
    """Ce que la première expérience (PatchCore) avait mesuré sur les mêmes passages, ou "" si elle n'est pas lisible."""
    _, base, conclusion, _ = _an_lire(m)
    principal = (conclusion or {}).get(PRINCIPALE)
    if not base or not principal:
        return ""
    piece, e = _an_piece(p)[0], base["encre"]
    return (f"PatchCore rejetait {principal['interceptes']} des {principal['passages_de_la_piece']} passages de la pièce "
            f"{piece} et {principal['conformes_du_test_rejetees']} des {principal['conformes_du_test']} passages conformes "
            f"du test; sa zone la plus anormale touchait l'encre dans {sur(e['sur_l_encre'], e['images'])} images qui "
            "font le score.")


def _dn_bref(m, p, base, conclusion, plis):
    piece, classe = _an_piece(p)
    principal, secondaire = conclusion[PRINCIPALE], conclusion[SECONDAIRE]
    puces = [f"- **Sur le test.** Dinomaly rejette {principal['interceptes']} des {principal['passages_de_la_piece']} "
             f"passages de la pièce {piece} ({classe}), et {principal['conformes_du_test_rejetees']} des "
             f"{principal['conformes_du_test']} passages conformes.",
             "- **Des pièces conformes jamais vues (contrôle a).** " + _dn_plis_en_bref(p, principal),
             "- **Ce qui fait le verdict (contrôle b).** " + _dn_encre_en_bref(p, base),
             f"- **Lecture, selon la grille fixée avant la mesure : {_an_lecture(p, principal)}.**"
             + _an_piece_inconnue(principal)]
    jamais = (f", {secondaire['conformes_jamais_vues_rejetees']} des {secondaire['conformes_jamais_vus']} passages "
              "conformes jamais vus" if secondaire["conformes_jamais_vues_rejetees"] is not None else "")
    puces.append(f"- **Analyse secondaire** (moyenne des images, puis des caméras). Rejetés : {secondaire['interceptes']} "
                 f"des {secondaire['passages_de_la_piece']} passages de la pièce {piece}, "
                 f"{secondaire['conformes_du_test_rejetees']} des {secondaire['conformes_du_test']} passages conformes du "
                 f"test{jamais}. Elle ne remplace pas l'analyse principale.")
    premiere = _dn_premiere_experience(m, p)
    if premiere:
        puces.append("- **À côté de la première expérience.** " + premiere + " Les deux méthodes sont lues avec la même "
                     "grille; aucune n'est ajoutée à la chaîne.")
    ensemble = base.get("avec_la_chaine")
    if ensemble:
        (nok_c, nok), (ok_c, ok) = (_an_somme(ensemble["chaine_seule"], conformes) for conformes in (False, True))
        (nok_e, _), (ok_e, _) = (_an_somme(ensemble["ensemble"], conformes) for conformes in (False, True))
        puces.append(f"- **À côté de la chaîne publiée.** La chaîne seule intercepte {nok_c} des {nok} passages "
                     f"défectueux du test et rejette {ok_c} des {ok} passages conformes. Si une pièce était rejetée dès que "
                     f"la chaîne ou Dinomaly dit NOK, ce seraient {nok_e} sur {nok} et {ok_e} sur {ok}. Les résultats "
                     "publiés de la chaîne ne changent pas.")
    return "\n".join(puces)


def _dn_test(m, p, base, conclusion, plis):
    return _an_test(m, p, base, conclusion, plis, nom="Dinomaly", scores=SCORES_DINOMALY)


def _dn_plis(m, p, base, conclusion, plis):
    if not plis:
        return _dn_plis_en_bref(p, conclusion[PRINCIPALE])
    return _an_plis(m, p, base, conclusion, plis, appris=PLIS_DINOMALY)


def _dn_encre(m, p, base, conclusion, plis):
    texte = _an_encre(m, p, base, conclusion, plis)
    part = base["encre"].get("part_des_points_du_score_sur_l_encre")
    if part is not None:
        texte += (f"\n\n**La part des points du score sur l'encre.** La note d'une image est la moyenne de ses points les "
                  f"plus anormaux. Sur les images qui font le score de la pièce, {pourcent(part)} de ces points, en "
                  "moyenne, sont dans une zone qui touche l'encre. Cette mesure est rapportée à côté de la grille : elle "
                  "n'entre pas dans la lecture.")
    return texte


def _dn_execution(m, p, base, conclusion, plis):
    meta, cameras = base["meta"], base["banque"]["cameras"]
    lignes = []
    for camera, c in sorted(cameras.items()):
        a = c["apprentissage"]
        lignes.append((libelle_camera(camera), f"{c['cote_de_fenetre']} px", c["images"], nombre(a["iterations"]),
                       f"{nombre(a['perte_des_100_premieres'], 3)} → {nombre(a['perte_des_100_dernieres'], 3)}",
                       f"{nombre(a['duree_min'], 1)} min"))
    texte = tableau(["Modèle de la caméra", "Côté de la fenêtre", "Images conformes apprises", "Itérations",
                     "Perte : 100 premières → 100 dernières itérations", "Apprentissage"], lignes, droite=(2, 3))
    code, versions = meta["code"], meta["versions"]
    texte += (f"\n\nDécoupage `{meta['decoupage']}` mesuré le {meta['date']} sur {meta['appareil']}, en "
              f"{nombre(meta['duree_min'], 1)} min, code au commit `{(code.get('commit') or 'inconnu')[:7]}`"
              + (" (avec des modifications non enregistrées)" if code.get("modifie") else "")
              + f"; torch {versions['torch']}, timm {versions['timm']}. Encodeur gelé : `{meta['encodeur']}`. La pièce est "
                f"repérée par l'étape 1 de ce découpage (`{meta['etape1']['poids']}`).")
    latence = base.get("latence")
    if latence:
        texte += (f" Temps de Dinomaly seul, par image : médiane {nombre(latence['mediane'], 1)} ms, 95e centile "
                  f"{nombre(latence['p95'], 1)} ms sur {nombre(latence['images'])} images (découpe de la fenêtre, "
                  "encodeur, décodeur, carte et score; lecture du fichier et étape 1 exclues).")
        budget = (m.lire("latence_mps.json") or {}).get("budget_ms_par_image")
        if budget and latence["mediane"] > budget:
            texte += (f" À lui seul, ce temps dépasse le budget de cadence de {nombre(budget, 1)} ms par image : le "
                      "protocole le disait d'avance.")
        texte += " Ce temps s'ajouterait à celui de la chaîne : Dinomaly n'y est pas intégré."
    autres = [f"`{nom}` le {x['meta']['date']} ({nombre(x['meta']['duree_min'], 1)} min)" for nom, x in plis.items()]
    if autres:
        texte += " Plis : " + ", ".join(autres) + "."
    actuel = hashlib.sha256(PROTOCOLE_DINOMALY.read_bytes()).hexdigest()
    empreintes = {meta["protocole_sha256"], conclusion["protocole_sha256"], *(x["meta"]["protocole_sha256"] for x in plis.values())}
    texte += (f"\n\nEmpreinte du protocole au moment des mesures : `{meta['protocole_sha256'][:12]}`. "
              + ("C'est celle du fichier versionné : le protocole n'a pas changé depuis." if empreintes == {actuel} else
                 "**Elle n'est pas celle du fichier versionné pour toutes les mesures : le protocole a changé depuis, ou "
                 "entre deux mesures.**"))
    return texte


SECTIONS_DINOMALY = {"bref": _dn_bref, "test": _dn_test, "plis": _dn_plis, "encre": _dn_encre,
                     "execution": _dn_execution}


def bloc_dinomaly(m, section=None):
    """La seconde expérience de la branche d'anomalies (« bref » par défaut), lue dans
    resultats/<découpage>/branche_anomalies_dinomaly/. Tant que le découpage principal n'est pas mesuré : « à mesurer »."""
    protocole, base, conclusion, plis = _dn_lire(m)
    if not base or not conclusion:
        return a_mesurer(COMMANDE_DINOMALY, "la seconde expérience de la branche d'anomalies (Dinomaly)")
    return SECTIONS_DINOMALY[section or "bref"](m, protocole, base, conclusion, plis)


# ------------------------------------------------------------------ amélioration continue (le journal du projet)

PAGE_JOURNAL = "docs/amelioration_continue.md"
INCHANGE = "inchangé"
EN_LABORATOIRE = "en laboratoire"
# Les étapes du journal et l'ancre de leur titre dans la page : le tableau y mène. tests/test_readme.py vérifie que
# chaque ancre existe et que le texte du lien est bien le début du titre.
ETAPES_JOURNAL = {0: "etape-0-le-point-de-depart",
                  1: "etape-1-le-modele-est-surveille-apres-le-deploiement",
                  2: "etape-2-des-chiffres-que-chacun-peut-verifier",
                  3: "etape-3-le-cycle-reentraine-pour-de-bon",
                  4: "etape-4-une-branche-danomalies-pour-le-defaut-jamais-vu",
                  5: "etape-5-le-budget-de-cadence-avec-core-ml",
                  6: "etape-6-le-defaut-jamais-vu-avec-dinomaly",
                  7: "etape-7-un-defaut-ne-compte-que-sil-est-sur-la-piece",
                  8: "etape-8-la-branche-danomalies-ne-note-que-la-piece",
                  9: "etape-9-la-chaine-version-2",
                  10: "etape-10-la-latence-avec-core-ml-repetee",
                  11: "etape-11-de-la-livraison-au-resultat-les-trois-cameras-ensemble",
                  12: "etape-12-la-chaine-avec-moins-de-pixels",
                  13: "etape-13-la-chaine-a-320-px-dans-les-plis",
                  14: "etape-14-le-detecteur-de-defauts-reentraine-a-320-px",
                  15: "etape-15-les-trois-images-dun-instant-en-un-seul-appel",
                  16: "etape-16-un-modele-exporte-pour-un-lot-de-trois-images",
                  17: "etape-17-une-copie-du-moteur-par-camera",
                  18: "etape-18-une-copie-du-moteur-par-camera-avec-letape-1-a-320-px",
                  19: "etape-19-ce-qui-sallonge-quand-trois-copies-calculent-ensemble",
                  20: "etape-20-le-recadrage-sur-plusieurs-fils",
                  21: "etape-21-le-traitement-propose-dans-les-plis",
                  22: "etape-22-ladoption-du-traitement"}


def _jo_etape(numero):
    return f"[étape {numero}](#{ETAPES_JOURNAL[numero]})"


def _jo_latences(m):
    """Les latences du point de départ, une par matériel : [(matériel, moteur, médiane, 95e centile, budget)]. Sur la
    machine de développement, les poids PyTorch; sur le GPU NVIDIA, la variante TensorRT la plus rapide à la médiane."""
    mesures, mac = [], m.lire("latence_mps.json")
    if mac:
        c = mac["latence_ms"]["chaine_sans_lecture"]
        mesures.append((mac["appareil"], mac["moteur"], c["mediane"], c["p95"], mac["budget_ms_par_image"]))
    rt = m.lire("tensorrt.json")
    variantes = {cle: v["latence"] for cle, v in (rt or {}).get("variantes", {}).items()
                 if cle != REFERENCE and v.get("latence")}
    if variantes:
        cle = min(variantes, key=lambda c: variantes[c]["chaine_sans_lecture"]["mediane"])
        c = variantes[cle]["chaine_sans_lecture"]
        mesures.append((rt["materiel"], f"{MOTEURS[rt['moteur']]['nom']} {cle.rsplit('_', 1)[-1].upper()}", c["mediane"], c["p95"],
                        variantes[cle]["budget_ms_par_image"]))
    return mesures


def _jo_etat_du_budget(mediane, p95, budget):
    return ("tenu, 95e centile compris" if p95 <= budget else
            "tenu à la médiane, dépassé au 95e centile" if mediane <= budget else "dépassé, même à la médiane")


def _jo_cadence(m):
    """(budget, état commun ou None, détail) : où en est le budget de cadence au point de départ, matériel par
    matériel, ou None si rien n'est mesuré. L'état est commun quand tous les matériels en sont au même point."""
    mesures = _jo_latences(m)
    if not mesures:
        return None
    etats = [_jo_etat_du_budget(mediane, p95, budget) for _, _, mediane, p95, budget in mesures]
    commun = etats[0] if len(set(etats)) == 1 else None
    morceaux = []
    for rang, ((materiel, moteur, mediane, p95, _), etat) in enumerate(zip(mesures, etats)):
        temps = (f"{nombre(mediane, 1)} ms à la médiane et {nombre(p95, 1)} ms au 95e centile" if rang == 0 else
                 f"{nombre(mediane, 1)} ms et {nombre(p95, 1)} ms")
        morceaux.append(f"{temps} sur {materiel} avec {moteur}" + ("" if commun else f" (budget {etat})"))
    return mesures[0][4], commun, "; ".join(morceaux)


def _jo_temps(v, court=False):
    c = v["latence"]["chaine_sans_lecture"]
    return (f"{nombre(c['mediane'], 1)} ms et {nombre(c['p95'], 1)} ms" if court else
            f"{nombre(c['mediane'], 1)} ms à la médiane et {nombre(c['p95'], 1)} ms au 95e centile")


def _jo_coreml(m):
    """(rapport du banc Core ML, lecture selon la grille du protocole), ou (None, None) tant que rien n'est mesuré."""
    banc = _banc(m, "coreml")
    lecture = lecture_du_budget(banc) if banc else None
    return (banc, lecture) if lecture else (None, None)


def _jo_cadence_aujourd_hui(m, depart):
    """La case « Aujourd'hui » de la cadence : ce que l'étape 5 (Core ML) a changé, ou « inchangé ». `depart` : les
    latences du point de départ, pour dire quels autres matériels n'ont pas bougé."""
    banc, lecture = _jo_coreml(m)
    if not banc:
        return INCHANGE, False
    cle = (lecture["sous_le_budget_avec_d_autres_verdicts"][0] if lecture["lecture"] == "partagé"
           else lecture["variante_citee"])
    citee = banc["variantes"][cle]
    nom, a = _variante(banc["moteur"], cle), citee.get("accord_avec_la_reference")
    if lecture["lecture"] == "tenu":
        ailleurs = [materiel for materiel, *_ in depart if not materiel.startswith(banc["materiel"].split(" (")[0])]
        return (f"**tenu, 95e centile compris**, sur {banc['materiel']} avec {nom} : {_jo_temps(citee)}, et le verdict "
                f"de la référence pour {sur(a['verdicts_identiques'], a['passages'])} passages"
                + (f"; {INCHANGE} sur {' et '.join(ailleurs)}" if ailleurs else "")), True
    if lecture["lecture"] == "partagé":
        accord = (f"ne rend le verdict de la référence que pour {sur(a['verdicts_identiques'], a['passages'])} passages"
                  if a else "n'a pas pu être comparée à la référence")
        return (f"{INCHANGE} : {nom} passe sous le budget au 95e centile ({_jo_temps(citee)}) mais {accord}; cette "
                "variante n'est pas retenue"), True
    return (f"{INCHANGE} : avec Core ML, la variante la plus proche du budget au 95e centile ({nom}) reste au-dessus, "
            f"à {_jo_temps(citee)} sur {banc['materiel']}"), True


def _jo_latence_coreml(m):
    """Étape 5 : ce que le banc a mesuré avec Core ML, et la lecture qu'en donne la grille fixée d'avance."""
    banc, lecture = _jo_coreml(m)
    if not banc:
        return a_mesurer("python scripts/banc_coreml.py", "la latence et la justesse de la chaîne avec Core ML")
    morceaux, budget = [], None
    for cle, v in banc["variantes"].items():
        if cle == REFERENCE:
            continue
        if not v.get("latence"):
            morceaux.append(f"{_variante(banc['moteur'], cle)}, échec")
            continue
        a, budget = v.get("accord_avec_la_reference"), v["latence"]["budget_ms_par_image"]
        morceaux.append(f"{_variante(banc['moteur'], cle)}, {_jo_temps(v, court=bool(morceaux))}"
                        + (f", {sur(a['verdicts_identiques'], a['passages'])}"
                           + ("" if len(morceaux) else " verdicts de la référence") if a else ""))
    texte = (f"**Vérifier.** Sur {banc['materiel']}, pour un budget de {nombre(budget, 1)} ms par image : "
             + "; ".join(morceaux) + ".")
    reference = banc["variantes"].get(REFERENCE) or {}
    if reference.get("latence"):
        texte += (f" La référence PyTorch, remesurée dans la même exécution sur {_materiel(banc, REFERENCE)} : "
                  f"{_jo_temps(reference)}.")
    replis = [_variante(banc["moteur"], cle) for cle, v in banc["variantes"].items()
              if any(n["chargement"] != "CPU_AND_NE" for n in (v.get("unites_de_calcul") or {}).values())]
    if replis:
        texte += f" Core ML s'est rabattu sur le processeur seul pour {' et '.join(replis)}."
    return texte + f" Lecture, selon la grille fixée avant la mesure : {_lecture_coreml(banc, lecture)}."


# ------------------------------------------------------------------ étape 10 : la latence de Core ML, répétée
REP_SEPARATIONS = {repetitions.PLUS_BAS: "valeurs plus basses sur la machine dédiée, sans chevauchement",
                   repetitions.PLUS_HAUT: "valeurs plus hautes sur la machine dédiée, sans chevauchement",
                   repetitions.PAS_DE_DIFFERENCE: "les valeurs des deux blocs se chevauchent", None: "non mesuré"}
REP_POSITIONS = {"sous": "sous les", "dans": "parmi les", "au_dessus": "au-dessus des"}
REP_CHIFFRES = {"mediane": ("la médiane", {repetitions.PLUS_BAS: "plus basse", repetitions.PLUS_HAUT: "plus haute"}),
                "p95": ("le 95e centile", {repetitions.PLUS_BAS: "plus bas", repetitions.PLUS_HAUT: "plus haut"})}


def _rep_lire(m):
    """(protocole de l'étape 10, protocole de l'étape 5, synthèse des deux blocs). La synthèse vaut None tant que les
    deux blocs ne sont pas mesurés, ou pour un autre découpage que celui de la mesure."""
    protocole, etape5 = repetitions.charger_protocoles()
    mesure, decoupage = protocole["mesure"], etape5["mesure"]["decoupage"]
    synthese = m.lire(f"{decoupage}/{mesure['dossier']}/{mesure['synthese']}", commun=True)
    return protocole, etape5, synthese if m.decoupage == decoupage else None


def _rep_etendue(valeurs, unite=" ms", decimales=1):
    """« de 14,3 à 14,6 ms », ou « 14,4 ms à chaque répétition » quand toutes les valeurs s'écrivent pareil."""
    if not valeurs:
        return "non mesuré"
    bas, haut = (nombre(x, decimales) if isinstance(x, float) else nombre(x) for x in (min(valeurs), max(valeurs)))
    return f"{bas}{unite} à chaque répétition" if bas == haut else f"de {bas} à {haut}{unite}"


def _rep_nom(moteur, cle):
    return "PyTorch (référence)" if cle == REFERENCE else _variante(moteur, cle)


def _rep_lecture(protocole, s, nom):
    """La lecture de l'étape 10 selon la grille fixée dans configs/latence_coreml_repetee.toml, en une phrase."""
    lecture, prevues = s["lecture"], s["repetitions_par_etat"]
    if lecture["etape"] == repetitions.INCOMPLETE:
        return (f"**lecture incomplète**. Un bloc n'a pas ses {prevues} répétitions mesurées pour {nom} : la grille ne "
                "se lit pas")
    if lecture["etape"] == repetitions.PLUS_RAPIDE:
        return (f"**plus rapide sur la machine dédiée**. La médiane et le 95e centile de {nom} y sont plus bas, sans "
                "chevauchement avec le bloc ordinaire")
    if lecture["etape"] == repetitions.PLUS_LENTE:
        return (f"**plus lente sur la machine dédiée**. La médiane et le 95e centile de {nom} y sont plus hauts, sans "
                "chevauchement avec le bloc ordinaire")
    if lecture["etape"] == repetitions.PAS_DE_DIFFERENCE_MESURABLE:
        return (f"**pas de différence mesurable**. Pour la médiane comme pour le 95e centile de {nom}, les valeurs des "
                "deux blocs se chevauchent")
    return (f"**résultat partagé**. Pour {nom}, médiane : {REP_SEPARATIONS[lecture['mediane']]}; 95e centile : "
            f"{REP_SEPARATIONS[lecture['p95']]}")


def _rep_chevauchement(v, chiffre):
    """Ce qu'un chevauchement recouvre, pour un chiffre d'un moteur : combien de valeurs du bloc dédié sont sous toutes
    celles du bloc ordinaire, et combien au-dessus de toutes. Rien si le chiffre se sépare ou si aucune n'en sort."""
    o, d = v[chiffre][repetitions.ORDINAIRE], v[chiffre][repetitions.DEDIE]
    if v[chiffre]["separation"] != repetitions.PAS_DE_DIFFERENCE:
        return ""
    sous, dessus = sum(x < min(o) for x in d), sum(x > max(o) for x in d)
    etre = lambda n: "est" if n == 1 else "sont"                                         # noqa: E731
    morceaux = (([f"{sous} {etre(sous)} sous toutes celles du bloc ordinaire"] if sous else [])
                + ([f"{dessus} {etre(dessus)} au-dessus de toutes"] if dessus else []))
    return f" (sur les {len(d)} valeurs du bloc dédié, {' et '.join(morceaux)})" if morceaux else ""


def _rep_hors_grille(s, moteur):
    """Les chiffres des moteurs que la grille ne lit pas et qui se séparent d'un bloc à l'autre, en une phrase."""
    separes = [f"{REP_CHIFFRES[chiffre][0]} de {_rep_nom(moteur, cle)}, "
               f"{REP_CHIFFRES[chiffre][1][v[chiffre]['separation']]} sur la machine dédiée"
               for cle, v in s["variantes"].items() if cle != s["lecture"]["variante"]
               for chiffre in repetitions.CHIFFRES if v[chiffre]["separation"] in REP_CHIFFRES[chiffre][1]]
    if not separes:
        return " Hors de la grille, aucun chiffre des autres moteurs ne se sépare d'un bloc à l'autre."
    return (f" Hors de la grille, {len(separes)} "
            + ("chiffre des autres moteurs se sépare" if len(separes) == 1 else "chiffres des autres moteurs se séparent")
            + f" d'un bloc à l'autre, sans chevauchement : {'; '.join(separes)}. Aucune lecture n'en est tirée.")


def _jo_repetitions_tableau(m):
    """Ce que l'étape 10 ajoute à la case « Aujourd'hui » de la cadence : la plus petite et la plus grande valeur de
    toutes les répétitions, pour la variante que l'étape 5 cite. None tant que les deux blocs ne sont pas mesurés."""
    protocole, etape5, s = _rep_lire(m)
    if not s:
        return None
    lue = s["variantes"][s["lecture"]["variante"]]
    toutes = {chiffre: [x for etat in (repetitions.ORDINAIRE, repetitions.DEDIE) for x in lue[chiffre][etat]]
              for chiffre in repetitions.CHIFFRES}
    if not toutes["p95"]:
        return None
    nom = _rep_nom(etape5["moteur"]["nom"], s["lecture"]["variante"])
    return (f"Répétée {len(toutes['p95'])} fois sur {s['materiel'].split(' (')[0]} à l'étape "
            f"{protocole['mesure']['etape_du_journal']}, la médiane de {nom} va {_rep_etendue(toutes['mediane'])} et son "
            f"95e centile {_rep_etendue(toutes['p95'])}")


def _jo_repetitions(m):
    """Étape 10 : la latence de la chaîne avec Core ML, répétée sur la machine ordinaire puis sur la machine dédiée,
    et la lecture qu'en donne la grille fixée d'avance."""
    protocole, etape5, s = _rep_lire(m)
    if not s:
        return a_mesurer(f"{protocole['mesure']['commande']} {repetitions.DEDIE}",
                         "la latence de la chaîne avec Core ML, répétée sur la machine dans son état ordinaire puis sur "
                         "la machine dédiée à la mesure (les sous-commandes « exporter » et « ordinaire » d'abord)")
    moteur, lecture = etape5["moteur"]["nom"], s["lecture"]
    nom, etats = _rep_nom(moteur, lecture["variante"]), (repetitions.ORDINAIRE, repetitions.DEDIE)
    mesurees, prevues = s["repetitions_mesurees"], s["repetitions_par_etat"]
    texte = (f"**Vérifier.** Sur {s['materiel']}, {prevues} répétitions par état de la machine"
             + ("" if all(mesurees[etat] == prevues for etat in etats) else
                f" prévues, {mesurees[etats[0]]} et {mesurees[etats[1]]} mesurées")
             + (", toutes avec les mêmes fichiers de modèles." if s["memes_modeles"] else
                ". Les deux blocs n'ont pas chargé les mêmes fichiers de modèles : les comparer ne dit rien de l'état "
                "de la machine.")
             + f" Latence de la chaîne, budget de {nombre(s['budget_ms_par_image'], 1)} ms par image :\n\n")
    lignes = []
    for cle, v in s["variantes"].items():
        tenu = v.get("tient_le_budget")
        lignes.append((f"**{_rep_nom(moteur, cle)}**" if cle == lecture["variante"] else _rep_nom(moteur, cle),
                       *(_rep_etendue(v[chiffre][etat]) for chiffre in repetitions.CHIFFRES for etat in etats),
                       sur(sum(tenu.values()), sum(mesurees.values())) if tenu else "—"))
    texte += tableau(["Moteur", "Médiane, machine ordinaire", "Médiane, machine dédiée", "95e centile, machine ordinaire",
                      "95e centile, machine dédiée", "Répétitions où le budget est tenu"], lignes)
    etat_, lue = s["etat_de_la_machine"], s["variantes"][lecture["variante"]]
    texte += ("\n\nLe budget est tenu quand le 95e centile reste dessous et que les verdicts sont ceux de la référence "
              f"de la même répétition, comme à l'étape 5. {nom} est la variante que l'étape 5 cite : la grille se lit "
              f"sur elle. Médiane : {REP_SEPARATIONS[lecture['mediane']]}{_rep_chevauchement(lue, 'mediane')}. "
              f"95e centile : {REP_SEPARATIONS[lecture['p95']]}{_rep_chevauchement(lue, 'p95')}."
              + _rep_hors_grille(s, moteur))
    if all(etat in etat_ for etat in etats):
        o, d = etat_[etats[0]], etat_[etats[1]]
        texte += (" Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : "
                  f"{_rep_etendue(o['processeur_occupe_pct'].values(), ' %')} sur la machine ordinaire, "
                  f"{_rep_etendue(d['processeur_occupe_pct'].values(), ' %')} sur la machine dédiée. Mémoire disponible : "
                  f"{_rep_etendue(o['memoire_disponible_pct'].values(), ' %')}, puis "
                  f"{_rep_etendue(d['memoire_disponible_pct'].values(), ' %')}. Processus : "
                  f"{_rep_etendue(o['processus'].values(), '')}, puis {_rep_etendue(d['processus'].values(), '')}. "
                  f"Charge moyenne sur 1 minute : {_rep_etendue(o['charge_1_min'].values(), '', 2)}, puis "
                  f"{_rep_etendue(d['charge_1_min'].values(), '', 2)}.")
    changeants = [_rep_nom(moteur, cle) for cle, v in s["variantes"].items() if not v["verdicts_et_scores_identiques"]]
    texte += (" D'une répétition à l'autre, chaque moteur a rendu les mêmes verdicts et les mêmes scores."
              if not changeants else
              f" D'une répétition à l'autre, les verdicts ou les scores ont changé pour {_liste(changeants)}.")
    e5 = s.get("etape_5")
    if e5:
        position = e5["par_rapport_au_bloc_ordinaire"]
        texte += (f" La mesure de l'étape 5 pour cette variante, {nombre(e5['mediane'], 1)} ms à la médiane et "
                  f"{nombre(e5['p95'], 1)} ms au 95e centile, tombe {REP_POSITIONS[position['mediane']]} valeurs du bloc "
                  f"ordinaire pour la médiane et {REP_POSITIONS[position['p95']]} valeurs du bloc ordinaire pour le "
                  "95e centile. Elle venait à la fin d'une exécution complète du banc, exports et mAP d'abord : aucune "
                  "lecture n'en est tirée.")
    blocs = s["meta"]["blocs"]
    texte += (f" Bloc ordinaire mesuré du {blocs[etats[0]]['date']} au {blocs[etats[0]]['fin']}, bloc dédié du "
              f"{blocs[etats[1]]['date']} au {blocs[etats[1]]['fin']}.")
    return texte + f" Lecture, selon la grille fixée avant la mesure : {_rep_lecture(protocole, s, nom)}."


# ------------------------------------------------------------------ étape 11 : de la livraison au résultat
FLUX_ARRIVEES = {"simultanee": "simultanée", "decalee": "décalée"}
FLUX_LECTURES = {flux_cameras.TENU: "tenu", flux_cameras.SUIVI: "suivi", flux_cameras.NON_SUIVI: "non suivi",
                 flux_cameras.INCOMPLETE: "incomplète"}
FLUX_EN_BREF = {flux_cameras.TENU: "budget tenu, attente comprise",
                flux_cameras.SUIVI: "flux suivi, budget par image dépassé une fois l'attente comptée",
                flux_cameras.NON_SUIVI: "flux non suivi", flux_cameras.INCOMPLETE: "lecture incomplète"}
FLUX_RANGS = {"1": "première servie", "2": "deuxième", "3": "troisième"}


def _flux_lire(m):
    """(protocole de l'étape 11, protocole de l'étape 5, synthèse des répétitions). La synthèse vaut None tant
    qu'aucune répétition n'est mesurée, ou pour un autre découpage que celui de la mesure."""
    protocole, etape5, _ = flux_cameras.charger_protocoles()
    mesure, decoupage = protocole["mesure"], etape5["mesure"]["decoupage"]
    synthese = m.lire(f"{decoupage}/{mesure['dossier']}/{mesure['synthese']}", commun=True)
    return protocole, etape5, synthese if m.decoupage == decoupage else None


def _flux_plage(valeurs, unite=" ms", decimales=1):
    """« 43,1 à 44,0 ms », ou « 43,5 ms » quand toutes les valeurs s'écrivent pareil; « non mesuré » sans valeur."""
    if not valeurs:
        return "non mesuré"
    bas, haut = (nombre(x, decimales) if isinstance(x, float) else nombre(x) for x in (min(valeurs), max(valeurs)))
    return f"{bas}{unite}" if bas == haut else f"{bas} à {haut}{unite}"


def _flux_nom(protocole, etape5, traitement):
    """« Core ML INT8, une image à la fois », « PyTorch, par lots de 3 images au plus »."""
    reglage = protocole["traitements"][traitement]
    moteur = "PyTorch" if reglage["moteur"] == REFERENCE else _variante(etape5["moteur"]["nom"], reglage["moteur"])
    return moteur + (", une image à la fois" if reglage["lot_max"] == 1 else
                     f", par lots de {reglage['lot_max']} images au plus")


def _flux_ecartees(c):
    ecartees = c["images"]["ecartees_tampon_plein"]
    return "aucune" if not any(ecartees) else _flux_plage(ecartees, "")


def _flux_lecture(protocole, s, nom):
    """La lecture de l'étape 11 selon la grille fixée dans configs/latence_flux.toml, en une phrase."""
    lecture, prevues = s["lecture"], s["repetitions_prevues"]
    lue = s["combinaisons"][f"{lecture['traitement']}/{lecture['arrivee']}"]
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    ou = f"Pour {nom}, les trois caméras livrant au même instant"
    if lecture["etape"] == flux_cameras.INCOMPLETE:
        return (f"**lecture incomplète**. {ou}, {sur(lue['mesurees'], prevues)} répétitions sont mesurées : la grille "
                "ne se lit pas")
    hors_ligne = "les verdicts sont ceux que ce moteur rend hors ligne"
    p95, conditions = _flux_plage(lue["total"]["p95"]), lue["conditions"]
    if lecture["etape"] == flux_cameras.TENU:
        return (f"**budget tenu de la livraison au résultat**. {ou}, le 95e centile du total ({p95}) reste dans le "
                f"budget de {budget} ms à chacune des {prevues} répétitions, aucune image n'est perdue et {hors_ligne}")
    if lecture["etape"] == flux_cameras.SUIVI:
        tenues = conditions["budget_par_image"]
        return (f"**flux suivi, budget par image dépassé une fois l'attente comptée**. {ou}, aucune image n'est perdue, "
                f"{hors_ligne} et le 95e centile du total ({p95}) reste sous la période d'une caméra ({periode} ms) à "
                f"chacune des {prevues} répétitions : 95 résultats sur 100 au moins sortent avant l'image suivante de la "
                f"même caméra. Ce 95e centile dépasse le budget de {budget} ms par image à "
                + (f"chacune des {prevues} répétitions" if not tenues else f"{sur(prevues - tenues, prevues)} répétitions"))
    manques = [texte.format(n=sur(prevues - conditions[condition], prevues)) for condition, texte in (
        ("aucune_image_perdue", "des images sont perdues à {n} répétitions"),
        ("memes_verdicts", "les verdicts ne sont pas ceux que ce moteur rend hors ligne à {n} répétitions"),
        ("avant_l_image_suivante", f"le 95e centile du total ({p95}) dépasse la période d'une caméra ({periode} ms) à "
                                   "{n} répétitions")) if conditions[condition] < prevues]
    return f"**flux non suivi**. {ou}, {_liste(manques)}"


def _jo_flux_ligne(m):
    """La ligne que l'étape 11 ajoute au tableau du journal : au départ, l'inspection en direct publiée à l'étape 0;
    aujourd'hui, le traitement que la grille lit, les trois caméras livrant au même instant. None tant que rien n'est
    mesuré."""
    protocole, etape5, s = _flux_lire(m)
    if not s:
        return None
    lecture = s["lecture"]
    lue = s["combinaisons"][f"{lecture['traitement']}/{lecture['arrivee']}"]
    nom, depart = _flux_nom(protocole, etape5, lecture["traitement"]), m.lire(flux_cameras.PUBLICATION_ETAPE_0)
    au_depart = "à mesurer"
    if depart and depart.get("latence_ms"):
        l, ecartees = depart["latence_ms"], depart["images"]["ecartees_tampon_plein"]
        au_depart = (f"{nombre(l['mediane'], 1)} ms à la médiane et {nombre(l['p95'], 1)} ms au 95e centile sur "
                     f"{depart['appareil']} avec PyTorch, par lots de {depart['reglages']['lot_max']} images au plus; "
                     + ("aucune image perdue" if not ecartees else f"{pluriel(ecartees, 'image perdue', 'images perdues')}"))
    aujourd_hui = f"**{FLUX_EN_BREF[lecture['etape']]}**, sur {s['materiel']} avec {nom}"
    if lue["mesurees"]:
        perdues = sum(lue["images"]["ecartees_tampon_plein"])
        aujourd_hui += (f", {pluriel(lue['mesurees'], 'répétition')} : {_flux_plage(lue['total']['mediane'])} à la médiane "
                        f"et {_flux_plage(lue['total']['p95'])} au 95e centile; "
                        + ("aucune image perdue" if not perdues else
                           f"{pluriel(perdues, 'image perdue', 'images perdues')} sur l'ensemble des répétitions"))
    etape = protocole["mesure"]["etape_du_journal"]
    return ((f"De la livraison de l'image au résultat, les trois caméras ensemble : budget de "
             f"{nombre(s['budget_ms_par_image'], 1)} ms par image", au_depart, aujourd_hui,
             _jo_etape(etape) if etape in ETAPES_JOURNAL else "—"), lecture["etape"])


def _jo_flux(m):
    """Étape 11 : de la livraison de l'image au résultat, les trois caméras livrant ensemble, pour chaque traitement
    et chaque façon de livrer les images, et la lecture qu'en donne la grille fixée d'avance."""
    protocole, etape5, s = _flux_lire(m)
    if not s:
        return a_mesurer(f"{protocole['mesure']['commande']} mesurer",
                         "la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, pour "
                         "chaque traitement et chaque façon de livrer les images")
    lecture, prevues, mesurees = s["lecture"], s["repetitions_prevues"], s["repetitions_mesurees"]
    cle_lue = f"{lecture['traitement']}/{lecture['arrivee']}"
    lue, nom = s["combinaisons"][cle_lue], _flux_nom(protocole, etape5, lecture["traitement"])
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    texte = (f"**Vérifier.** Sur {s['materiel']} pour Core ML et sur {s['materiel_de_la_reference']} pour les poids "
             "PyTorch, "
             + (f"{prevues} répétitions" if mesurees == prevues else f"{prevues} répétitions prévues, {mesurees} mesurées")
             + (", toutes avec les mêmes fichiers de modèles." if s["memes_modeles"] else
                ". Les répétitions n'ont pas toutes chargé les mêmes fichiers de modèles : les comparer ne dit rien du "
                "flux.")
             + f" Chacune rejoue les {s['passages']} passages de test comme le flux de trois caméras, pour chaque "
               f"traitement et chaque façon de livrer les images. De la livraison de l'image au résultat, budget de "
               f"{budget} ms par image, une image par caméra toutes les {periode} ms; chaque case donne la plus petite "
               "et la plus grande valeur des répétitions :\n\n")
    lignes = []
    for cle, c in s["combinaisons"].items():
        gras = "**" if cle == cle_lue else ""
        lignes.append((f"{gras}{_flux_nom(protocole, etape5, c['traitement'])}{gras}", FLUX_ARRIVEES[c["arrivee"]],
                       _flux_plage(c["file"]["mediane"]), _flux_plage(c["calcul"]["mediane"]),
                       _flux_plage(c["total"]["mediane"]), _flux_plage(c["total"]["p95"]), _flux_ecartees(c),
                       sur(c["conditions"]["memes_verdicts"], c["mesurees"]) if c["mesurees"] else "—",
                       f"{gras}{FLUX_LECTURES[c['lecture']]}{gras}"))
    texte += tableau(["Traitement", "Arrivée des images", "Attente dans la file, médiane", "Calcul, médiane",
                      "Total, médiane", "Total, 95e centile", "Images écartées par le tampon",
                      "Répétitions avec les verdicts du moteur hors ligne", "Lecture"], lignes)
    texte += ("\n\nLe total va de la livraison de l'image par le fil de la caméra au résultat de la chaîne pour cette "
              "image : l'attente dans la file, le calcul, et ce que la boucle fait entre les deux. Aucune image traitée "
              "n'est écartée des centiles. « Tenu » : aucune image perdue, les verdicts du moteur hors ligne et un "
              f"95e centile du total dans le budget, à chaque répétition. « Suivi » : aucune image perdue, les mêmes "
              f"verdicts et un 95e centile du total sous {periode} ms, à chaque répétition, sans que le budget tienne à "
              f"chacune. La grille se lit sur {nom}, en arrivée simultanée : c'est le traitement que le budget suppose, "
              "et les caméras du jeu de données sont synchronisées. L'arrivée décalée est un contrôle simulé, hors de "
              "la grille.")
    if lue["mesurees"]:
        rangs = lue["total_par_rang_de_service"]
        if rangs:
            texte += (" Pour cette combinaison, total à la médiane selon le rang de service de l'image parmi celles du "
                      "même instant : " + "; ".join(f"{FLUX_RANGS.get(rang, f'rang {rang}')}, {_flux_plage(valeurs)}"
                                                    for rang, valeurs in rangs.items()) + ".")
        texte += (f" Images dont le total reste dans le budget : {_flux_plage(lue['images_sous_le_budget'], '')} sur "
                  f"{_flux_plage(lue['images']['traitees'], '')} traitées.")
        texte += f" Total le plus long de chaque répétition : {_flux_plage(lue['total']['max'])}."
        if lue["delai_verdict_ms"]:
            texte += (f" Le verdict d'une pièce sort, à la médiane, {_flux_plage(lue['delai_verdict_ms'], ' ms', 0)} après "
                      "sa dernière image, par construction : ce délai n'entre pas dans le total par image.")
    e10 = (s.get("etape_10") or {}).get("moteurs", {}).get(lue["moteur"])
    if e10 and all(chiffre in e10 for chiffre in ("mediane", "p95")):
        texte += (f" Une image à la fois, à l'étape 10, la médiane de ce moteur allait de "
                  f"{nombre(e10['mediane']['min'], 1)} à {nombre(e10['mediane']['max'], 1)} ms et son 95e centile de "
                  f"{nombre(e10['p95']['min'], 1)} à {nombre(e10['p95']['max'], 1)} ms.")
    e0 = s.get("etape_0")
    if e0:
        texte += (f" L'inspection en direct publiée à l'étape 0 (PyTorch, par lots de {e0['lot_max']} images au plus) "
                  f"donnait {nombre(e0['mediane'], 1)} ms à la médiane et {nombre(e0['p95'], 1)} ms au 95e centile, de "
                  "la livraison au résultat.")
    retards = {cle: sum(c["images"]["livrees_en_retard"]) for cle, c in s["combinaisons"].items()}
    if any(retards.values()):
        texte += (f" Les fils de caméra ont livré {pluriel(sum(retards.values()), 'image')} plus d'une demi-période après "
                  f"l'instant prévu, sur l'ensemble des exécutions, dont {retards[cle_lue]} pour la combinaison que la "
                  "grille lit : le rejeu lui-même a pris du retard à ces moments-là.")
    else:
        texte += " Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près."
    echecs = [f"{_flux_nom(protocole, etape5, c['traitement'])} en arrivée {FLUX_ARRIVEES[c['arrivee']]} "
              f"({pluriel(c['echecs'], 'échec')})" for c in s["combinaisons"].values() if c["echecs"]]
    if echecs:
        texte += f" Exécutions qui ont échoué, publiées avec leur échec : {_liste(echecs)}."
    etat = s.get("etat_de_la_machine")
    if etat:
        texte += (" Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : "
                  f"{_flux_plage(list(etat['processeur_occupe_pct'].values()), ' %')}. Mémoire disponible : "
                  f"{_flux_plage(list(etat['memoire_disponible_pct'].values()), ' %')}. Processus : "
                  f"{_flux_plage(list(etat['processus'].values()), '')}.")
    dates = [r for r in s["meta"]["repetitions"].values() if r.get("date") and r.get("fin")]
    if dates:
        texte += f" Répétitions mesurées du {dates[0]['date']} au {dates[-1]['fin']}."
    return texte + f" Lecture, selon la grille fixée avant la mesure : {_flux_lecture(protocole, s, nom)}."


# ------------------------------------------------------------------ étape 12 : la chaîne avec moins de pixels
PIXELS_LECTURES = {moins_de_pixels.INCOMPLETE: "incomplète", moins_de_pixels.VERDICTS_CHANGES: "verdicts changés",
                   moins_de_pixels.PAS_PLUS_RAPIDE: "pas plus rapide",
                   moins_de_pixels.PLUS_RAPIDE: "plus rapide, mêmes verdicts",
                   moins_de_pixels.PLUS_RAPIDE_BUDGET_TENU: "plus rapide, mêmes verdicts",
                   moins_de_pixels.PLUS_RAPIDE_BUDGET_DEPASSE: "plus rapide, mêmes verdicts"}
PIXELS_ADOPTABLES = (moins_de_pixels.PLUS_RAPIDE_BUDGET_TENU, moins_de_pixels.PLUS_RAPIDE_BUDGET_DEPASSE)


def _pixels_lire(m):
    """(protocole de l'étape 12, protocole de l'étape 5, synthèse des répétitions). La synthèse vaut None tant
    qu'aucune répétition n'est mesurée, ou pour un autre découpage que celui de la mesure."""
    protocole, etape5, _, _ = moins_de_pixels.charger_protocoles()
    mesure, decoupage = protocole["mesure"], etape5["mesure"]["decoupage"]
    synthese = m.lire(f"{decoupage}/{mesure['dossier']}/{mesure['synthese']}", commun=True)
    return protocole, etape5, synthese if m.decoupage == decoupage else None


def _pixels_chaine(tailles):
    """« 320 px, 640 px » : la taille de l'étape 1, puis celle de l'étape 2."""
    return f"{tailles['etape1']} px, {tailles['etape2']} px"


def _pixels_compte(valeurs, total):
    """« 25 sur 25 », « 23 à 25 sur 25 » : un compte par répétition, face au même total."""
    valeurs = [v for v in valeurs if v is not None]
    return f"{_flux_plage(valeurs, '')} sur {nombre(total)}" if valeurs else "non mesuré"


def _pixels_manques_du_flux(c, prevues, periode):
    """Ce qui manque à un rejeu pour que le flux soit dit suivi, comme l'étape 11 l'écrit."""
    conditions = c["conditions"]
    return [texte.format(n=sur(prevues - conditions[condition], prevues)) for condition, texte in (
        ("aucune_image_perdue", "des images sont perdues à {n} répétitions"),
        ("memes_verdicts", "les verdicts ne sont pas ceux que la chaîne rend une image à la fois à {n} répétitions"),
        ("avant_l_image_suivante", f"le 95e centile du total ({_flux_plage(c['total']['p95'])}) dépasse la période d'une "
                                   f"caméra ({periode} ms) à " + "{n} répétitions")) if conditions[condition] < prevues]


def _pixels_lecture(s):
    """La lecture de l'étape 12 selon la grille fixée dans configs/moins_de_pixels.toml, en une phrase."""
    lecture, prevues, attendus = s["lecture"], s["repetitions_prevues"], s["passages_de_test"]
    lue, reference = s["chaines"][lecture["chaine"]], s["chaines"][lecture["reference"]]
    rejeu, rejeu_reference = s["flux"][lecture["chaine"]], s["flux"][lecture["reference"]]
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    quoi = f"Avec l'étape 1 à {lue['tailles']['etape1']} px et l'étape 2 inchangée"
    if lecture["etape"] == moins_de_pixels.INCOMPLETE:
        return (f"**lecture incomplète**. {quoi}, la chaîne est mesurée à {sur(lue['mesurees'], prevues)} répétitions, sa "
                f"référence à {sur(reference['mesurees'], prevues)} et son rejeu dans le flux à "
                f"{sur(rejeu['mesurees'], prevues)} : la grille ne se lit pas")
    temps = (f"médiane {_flux_plage(lue['mediane'])} contre {_flux_plage(reference['mediane'])} pour la référence, "
             f"95e centile {_flux_plage(lue['p95'])} contre {_flux_plage(reference['p95'])}")
    if lecture["etape"] == moins_de_pixels.VERDICTS_CHANGES:
        changees = sum(v != attendus for v in lue["verdicts_identiques"])
        return (f"**verdicts changés**. {quoi}, la chaîne ne rend pas les {attendus} verdicts de la référence à "
                f"{sur(changees, prevues)} répétitions ({_pixels_compte(lue['verdicts_identiques'], attendus)}) : quel "
                f"que soit le temps gagné ({temps}), ce n'est plus la même chaîne")
    memes = f"la chaîne rend les {attendus} verdicts de la référence à chacune des {prevues} répétitions"
    if lecture["etape"] == moins_de_pixels.PAS_PLUS_RAPIDE:
        manquent = [nom for chiffre, nom in (("mediane", "sa médiane"), ("p95", "son 95e centile"))
                    if lecture[chiffre] != repetitions.PLUS_BAS]
        return (f"**pas plus rapide**. {quoi}, {memes}, mais {_liste(manquent)} ne se "
                f"{'sépare' if len(manquent) == 1 else 'séparent'} pas de la référence vers le bas : {temps}")
    une_a_la_fois = (f"{quoi}, {memes}, et sa médiane comme son 95e centile sont sous ceux de la référence à chaque "
                     f"répétition : {temps}")
    if lecture["etape"] == moins_de_pixels.PLUS_RAPIDE_BUDGET_TENU:
        return (f"**plus rapide, mêmes verdicts, budget tenu de la livraison au résultat**. {une_a_la_fois}. Les trois "
                f"caméras ensemble, le 95e centile du total ({_flux_plage(rejeu['total']['p95'])}) reste dans le budget de "
                f"{budget} ms à chacune des {prevues} répétitions, aucune image n'est perdue et les verdicts sont ceux que "
                "la chaîne rend une image à la fois")
    texte = (f"**plus rapide, mêmes verdicts, budget dépassé de la livraison au résultat**. {une_a_la_fois}. Les trois "
             f"caméras ensemble, le budget de {budget} ms par image ne tient pas à chacune des {prevues} répétitions : le "
             f"95e centile du total va de {nombre(min(rejeu['total']['p95']), 1)} à "
             f"{nombre(max(rejeu['total']['p95']), 1)} ms")
    if rejeu_reference["total"]["p95"]:
        texte += (f", contre {_flux_plage(rejeu_reference['total']['p95'])} pour la référence rejouée dans les mêmes "
                  "répétitions")
    if rejeu["lecture"] == flux_cameras.SUIVI:
        return texte + (f". Le flux est suivi : aucune image perdue, les verdicts que la chaîne rend une image à la fois, "
                        f"et un 95e centile sous la période d'une caméra ({periode} ms) à chaque répétition")
    return texte + f". Le flux n'est pas suivi : {_liste(_pixels_manques_du_flux(rejeu, prevues, periode))}"


def _pixels_va(valeurs):
    """« va de 11,0 à 11,2 ms », ou « reste à 11,0 ms » quand toutes les répétitions s'écrivent pareil."""
    plage = _flux_plage(valeurs)
    return f"va de {plage}" if " à " in plage else f"reste à {plage}"


def _jo_pixels_tableau(m):
    """Ce que l'étape 12 ajoute au tableau du journal quand sa grille dit « plus rapide, mêmes verdicts » : la chaîne
    lue à côté des mesures des étapes 5, 10 et 11, une image à la fois puis les trois caméras ensemble. None pour toute
    autre lecture : le tableau ne change pas."""
    protocole, etape5, s = _pixels_lire(m)
    if not s or s["lecture"]["etape"] not in PIXELS_ADOPTABLES:
        return None
    lecture, prevues = s["lecture"], s["repetitions_prevues"]
    lue, rejeu = s["chaines"][lecture["chaine"]], s["flux"][lecture["chaine"]]
    nom, etape = _variante(etape5["moteur"]["nom"], s["variante"]), protocole["mesure"]["etape_du_journal"]
    quoi = f"l'étape 1 de la chaîne à {lue['tailles']['etape1']} px"
    tenu = lecture["etape"] == moins_de_pixels.PLUS_RAPIDE_BUDGET_TENU
    return {"cadence": (f"Avec {quoi} à l'étape {etape}, {prevues} répétitions et les verdicts de la chaîne à "
                        f"{s['chaines'][lecture['reference']]['tailles']['etape1']} px à chacune, la médiane de {nom} "
                        f"{_pixels_va(lue['mediane'])} et son 95e centile {_pixels_va(lue['p95'])}; la chaîne publiée "
                        "garde 640 px"),
            "flux": (f"Avec {quoi} à l'étape {etape}, {_flux_plage(rejeu['total']['mediane'])} à la médiane et "
                     f"{_flux_plage(rejeu['total']['p95'])} au 95e centile : budget par image "
                     + ("tenu, attente comprise" if tenu else "encore dépassé")),
            "etape": etape}


def _jo_pixels(m):
    """Étape 12 : les neuf chaînes une image à la fois, trois d'entre elles dans le flux des trois caméras, et la
    lecture qu'en donne la grille fixée d'avance."""
    protocole, etape5, s = _pixels_lire(m)
    if not s:
        return a_mesurer(f"{protocole['mesure']['commande']} mesurer",
                         "les verdicts et la latence de la chaîne quand ses deux étapes reçoivent moins de pixels, une "
                         "image à la fois puis les trois caméras ensemble (la sous-commande « exporter » d'abord)")
    lecture, prevues, mesurees = s["lecture"], s["repetitions_prevues"], s["repetitions_mesurees"]
    attendus, nom = s["passages_de_test"], _variante(etape5["moteur"]["nom"], s["variante"])
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    texte = (f"**Vérifier.** Sur {s['materiel']}, avec {nom}, "
             + (f"{prevues} répétitions" if mesurees == prevues else f"{prevues} répétitions prévues, {mesurees} mesurées")
             + (", toutes avec les mêmes fichiers de modèles." if s["memes_modeles"] else
                ". Les répétitions n'ont pas toutes chargé les mêmes fichiers de modèles : les comparer ne dit rien des "
                "pixels.")
             + " Aucun modèle n'est réentraîné : les poids publiés reçoivent des images plus petites. Une image à la "
               "fois, sur la validation puis sur le test, chaque chaîne choisissant son seuil sur la validation; chaque "
               "case donne la plus petite et la plus grande valeur des répétitions :\n\n")
    lignes = []
    for cle, c in s["chaines"].items():
        gras = "**" if cle == lecture["chaine"] else ""
        parties = [_flux_plage(c["parties"][partie]["mediane"], " ms", 2) for partie in repetitions.ETAPES_DE_LA_CHAINE]
        est_la_reference = cle == lecture["reference"]
        situee = c["etape1"]["images_avec_piece"]
        lignes.append((f"{gras}{_pixels_chaine(c['tailles'])}{gras}", *parties, _flux_plage(c["mediane"]),
                       _flux_plage(c["p95"]),
                       "la référence" if est_la_reference else _pixels_compte(c["verdicts_identiques"], attendus),
                       (f"{_pixels_compte(c['nok_detectees'], max(c['nok']))}; {_pixels_compte(c['ok_acceptees'], max(c['ok']))}"
                        if c["mesurees"] else "non mesuré"),
                       _pixels_compte(c["etape1"]["pieces_trouvees"], max(x for x in situee if x is not None))
                       if any(x is not None for x in situee) else "non mesuré",
                       "—" if est_la_reference else f"{gras}{PIXELS_LECTURES[c['lecture']]}{gras}"))
    texte += tableau(["Étape 1, étape 2", "Étape 1, médiane", "Recadrage, médiane", "Étape 2, médiane", "Chaîne, médiane",
                      "Chaîne, 95e centile", f"Verdicts de la référence, sur {attendus} passages",
                      "Défectueuses interceptées; conformes acceptées", "Images où l'étape 1 situe la pièce", "Lecture"],
                     lignes)
    lue, reference = s["chaines"][lecture["chaine"]], s["chaines"][lecture["reference"]]
    texte += ("\n\nLa latence de la chaîne compte l'étape 1, le recadrage et l'étape 2, lecture du fichier exclue, les 5 "
              "premières images exclues. « Verdicts de la référence » : parmi les passages de test, ceux qui reçoivent le "
              "verdict que la chaîne à 640 px rend dans la même répétition. « Images où l'étape 1 situe la pièce » : "
              "celles où sa détection la plus confiante recouvre la pièce annotée, rapport de l'intersection à l'union "
              f"d'au moins {nombre(protocole['localisation']['iou_min'], 1)}")
    recouvrements = [(c, [x for x in c["etape1"]["iou_mediane"] if x is not None]) for c in (reference, lue)]
    if all(valeurs for _, valeurs in recouvrements):
        texte += (" (médiane de ce rapport : " + "; ".join(
            f"{_flux_plage(valeurs, '', 2)} avec l'étape 1 à {c['tailles']['etape1']} px" for c, valeurs in recouvrements) + ")")
    texte += (". « Plus rapide » : les médianes et les 95e centiles de la chaîne sont tous sous ceux de la référence, lus à "
              "0,1 ms. La grille se lit sur la chaîne en gras, nommée avant la mesure. Les autres sont jugées avec les "
              "mêmes conditions et ne changent pas la lecture de l'étape; aucune n'est adoptée ici.")
    texte += (f"\n\nLes trois caméras ensemble, avec le rejeu de l'étape 11 ({nom}, une image à la fois, arrivée "
              f"simultanée) : de la livraison de l'image au résultat, budget de {budget} ms par image, une image par "
              f"caméra toutes les {periode} ms :\n\n")
    lignes = []
    for cle, c in s["flux"].items():
        gras = "**" if cle == lecture["chaine"] else ""
        troisieme = c["total_par_rang_de_service"].get("3")
        lignes.append((f"{gras}{_pixels_chaine(c['tailles'])}{gras}", _flux_plage(c["file"]["mediane"]),
                       _flux_plage(c["calcul"]["mediane"]), _flux_plage(c["total"]["mediane"]), _flux_plage(c["total"]["p95"]),
                       _flux_plage(troisieme) if troisieme else "non mesuré",
                       _flux_ecartees(c) if c["mesurees"] else "non mesuré",
                       sur(c["conditions"]["memes_verdicts"], c["mesurees"]) if c["mesurees"] else "—",
                       f"{gras}{FLUX_LECTURES[c['lecture']]}{gras}"))
    texte += tableau(["Étape 1, étape 2", "Attente dans la file, médiane", "Calcul, médiane", "Total, médiane",
                      "Total, 95e centile", "Troisième image servie, total à la médiane", "Images écartées par le tampon",
                      "Répétitions avec les verdicts de la chaîne une image à la fois", "Lecture du flux"], lignes)
    texte += ("\n\nDans le flux, chaque chaîne garde le seuil qu'elle a choisi une image à la fois dans la même "
              "répétition, et ses verdicts se comparent à ceux qu'elle y a rendus. « Tenu », « suivi » et « non suivi » "
              "sont les lectures de la grille de l'étape 11, telle quelle.")
    rejeu = s["flux"][lecture["chaine"]]
    if rejeu["mesurees"]:
        texte += (f" Pour la chaîne lue, images dont le total reste dans le budget : "
                  f"{_flux_plage(rejeu['images_sous_le_budget'], '')} sur {_flux_plage(rejeu['images']['traitees'], '')} "
                  f"traitées; total le plus long de chaque répétition : {_flux_plage(rejeu['total']['max'])}.")
    echecs = ([f"la chaîne {_pixels_chaine(c['tailles'])} une image à la fois ({pluriel(c['echecs'], 'échec')})"
               for c in s["chaines"].values() if c["echecs"]]
              + [f"le rejeu de la chaîne {_pixels_chaine(c['tailles'])} ({pluriel(c['echecs'], 'échec')})"
                 for c in s["flux"].values() if c["echecs"]])
    if echecs:
        texte += f" Exécutions qui ont échoué, publiées avec leur échec : {_liste(echecs)}."
    etat = s.get("etat_de_la_machine")
    if etat:
        texte += (" Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : "
                  f"{_flux_plage(list(etat['processeur_occupe_pct'].values()), ' %')}. Mémoire disponible : "
                  f"{_flux_plage(list(etat['memoire_disponible_pct'].values()), ' %')}. Processus : "
                  f"{_flux_plage(list(etat['processus'].values()), '')}.")
    dates = [r for r in s["meta"]["repetitions"].values() if r.get("date") and r.get("fin")]
    if dates:
        texte += f" Répétitions mesurées du {dates[0]['date']} au {dates[-1]['fin']}."
    return texte + f" Lecture, selon la grille fixée avant la mesure : {_pixels_lecture(s)}."


# ------------------------------------------------------------------ étape 13 : la chaîne à 320 px dans les plis
LIBELLES_PIXELS_PLIS = {pixels_plis.CONFIRMEE: "chaîne à 320 px confirmée", pixels_plis.NON_CONFIRMEE: "chaîne à 320 px non confirmée",
                        pixels_plis.INCOMPLETE: "incomplète"}
QUOI_PIXELS_PLIS = ("ce que la chaîne à 320 px perd ou garde face à la chaîne à 640 px, quand les modèles des 4 plis "
                    "officiels jugent (la sous-commande « exporter » d'abord)")
LISTES_PIXELS_PLIS = {"defectueuses_perdues": "pièce défectueuse perdue", "conformes_perdues": "pièce conforme perdue",
                      "defectueuses_gagnees": "pièce défectueuse gagnée", "conformes_retablies": "pièce conforme rétablie"}


def _plis320_lire(m):
    """(protocole de l'étape 13, protocole de l'étape 5, rapport de la mesure). Le rapport vaut None tant que la
    mesure n'est pas faite."""
    protocole, _, etape5 = pixels_plis.charger_protocoles()
    mesure = protocole["mesure"]
    return protocole, etape5, m.lire(f"{mesure['dossier']}/{mesure['rapport']}", commun=True)


def _plis320_provenance():
    """Les fichiers de l'étape 13 du journal : la fiche des modèles, le rapport et les détections brutes."""
    mesure = pixels_plis.charger_protocoles()[0]["mesure"]
    commande = mesure["commande"].removeprefix("python ")
    return [(f"{mesure['dossier']}/{mesure['modeles']}", f"{commande} exporter", True),
            (f"{mesure['dossier']}/{mesure['rapport']}", f"{commande} mesurer", True),
            (f"{mesure['dossier']}/{Path(mesure['brut']).parts[0]}/", f"{commande} mesurer", True)]


def _plis320_perte(n, feminin=True, nom=None):
    """« aucune n'est perdue », « 1 est perdue », « 2 sont perdues » : jamais adouci. Avec `nom`, (singulier, pluriel),
    ce qui est perdu est nommé : « 1 pièce défectueuse est perdue »."""
    e = "e" if feminin else ""
    un, plusieurs = (f" {mot}" for mot in nom) if nom else ("", "")
    return (f"aucun{e}{un} n'est perdu{e}" if not n else f"1{un} est perdu{e}" if n == 1 else f"{n}{plusieurs} sont perdu{e}s")


def _plis320_gain(n, un, plusieurs):
    """« , 1 de plus est interceptée » : ce que la chaîne rattrape et que la référence rate; rien si elle ne rattrape rien."""
    return f", {n} de plus {un if n < 2 else plusieurs}" if n else ""


def _plis320_phrase(b, tailles):
    """Les plis réunis, pour une chaîne face à la référence : ce qu'elle intercepte et accepte, ce qu'elle perd."""
    return (f"avec {_pixels_chaine(tailles)}, {sur(b['defectueuses_interceptees'], b['defectueuses_jugees'])} jugements de "
            f"passages défectueux interceptés, contre {b['defectueuses_interceptees_reference']} pour la référence : "
            f"{_plis320_perte(b['defectueuses_perdues'])}"
            f"{_plis320_gain(b['defectueuses_gagnees'], 'est interceptée', 'sont interceptées')}; "
            f"{sur(b['conformes_acceptees'], b['conformes'])} passages conformes acceptés, contre "
            f"{b['conformes_acceptees_reference']} : {_plis320_perte(b['conformes_perdues'], feminin=False)}"
            f"{_plis320_gain(b['conformes_retablies'], 'est accepté', 'sont acceptés')}")


def _plis320_passage(pli, liste, passage, ou=None):
    """Un passage dont le verdict change : lequel (la pièce et son défaut, la condition de prise de vue), puis ses deux
    scores et leurs seuils, de quoi voir de combien. Quand le score et le seuil s'écrivent pareil au centième, l'écart
    est donné au millième. `ou` : le nom du découpage tel qu'il s'écrit, quand ce n'est pas un pli."""
    morceaux = passage["cle"].split("/")
    condition = f"condition « {LIBELLES_CONDITION.get(passage['condition'], passage['condition'])} »"
    lequel = condition
    if "NOK" in morceaux[1:2]:
        defaut = ", ".join(LIBELLES_DEFAUT.get(t, t) for t in passage["types_defaut"])
        lequel = ", ".join(mot for mot in (f"pièce {morceaux[3]}", defaut, condition) if mot)

    def cote(qui, ou):
        c = passage[qui]
        if c["score"] is None:
            return f"{LIBELLES_VERDICT[c['verdict']]} {ou}"
        seuil = c["score"] - c["ecart_au_seuil"]
        texte = f"{score(c['score'])} pour un seuil de {score(seuil)} {ou}"
        if score(c["score"]) == score(seuil):
            texte += f", soit {nombre(abs(c['ecart_au_seuil']), 3)} {'au-dessus' if c['ecart_au_seuil'] >= 0 else 'en dessous'}"
        return texte
    return (f"{LISTES_PIXELS_PLIS[liste]} ({ou or _po_pli(pli)}, {lequel}) : score de {cote('reference', 'à 640 px')}, de "
            f"{cote('chaine', 'ici')}")


def _jo_pixels_plis(m):
    """Étape 13 : dans les 4 plis officiels, la chaîne à 320 px face à la chaîne à 640 px, et la lecture qu'en donne
    la grille fixée d'avance."""
    protocole, etape5, r = _plis320_lire(m)
    if not r:
        return a_mesurer(f"{protocole['mesure']['commande']} mesurer", QUOI_PIXELS_PLIS)
    chaines, plis, lecture = r["chaines"], r["plis"], r["lecture"]["etape"]
    lue, reference, nom = chaines["lue"], chaines["reference"], _variante(etape5["moteur"]["nom"], r["variante"])
    version = protocole["a_cote"]["version_de_la_chaine"]
    tailles = {chaine: dict(zip(pixels_plis.ETAPES, moins_de_pixels.tailles(chaine))) for chaine in protocole["chaines"]["ordre"]}
    texte = (f"**Vérifier.** Sur {r['materiel']}, avec {nom}, dans les {len(plis)} plis officiels : chaque chaîne passe une "
             "fois sur la validation puis sur le test de chaque pli, avec les modèles du pli, et choisit son seuil sur "
             "sa validation. Aucun modèle n'est réentraîné, et aucune durée n'est lue.")
    echecs = [(pli, chaine, c["echec"]) for pli, p in plis.items() for chaine, c in p["chaines"].items() if "echec" in c]
    if lecture == pixels_plis.INCOMPLETE:
        texte += (" La mesure est incomplète : " + ("; ".join(f"{_po_pli(pli)}, {_pixels_chaine(tailles[chaine])}, échec"
                                                             for pli, chaine, _ in echecs) or "des passages manquent")
                  + ". Aucune autre lecture n'est donnée.")
    else:
        texte += (f" Face à la chaîne à 640 px, la référence, les {len(plis)} plis réunis : "
                  + _plis320_phrase(r["bilan"][lue], tailles[lue]) + ".")
        changes = [_plis320_passage(pli, liste, passage) for liste in LISTES_PIXELS_PLIS for pli, p in plis.items()
                   for passage in p["comparaisons"].get(lue, {}).get(liste, [])]
        if changes:
            texte += " Passage par passage : " + "; ".join(changes) + "."
    lignes = []
    for pli, p in plis.items():
        for chaine, c in p["chaines"].items():
            gras = "**" if chaine == lue else ""
            debut = (_po_pli(pli), f"{gras}{_pixels_chaine(tailles[chaine])}{gras}")
            if "echec" in c:
                lignes.append((*debut, "échec", "—", "—", "—", "—", "—"))
                continue
            v, e1, comparaison = c["verdicts"], c["etape1"], p["comparaisons"].get(chaine)
            perdues = gagnees = "la référence" if chaine == reference else "—"
            if comparaison:
                perdues = f"{len(comparaison['defectueuses_perdues'])}; {len(comparaison['conformes_perdues'])}"
                gagnees = f"{len(comparaison['defectueuses_gagnees'])}; {len(comparaison['conformes_retablies'])}"
            lignes.append((*debut, score(v["seuil"]), sur(v["nok"] - v["nok_acceptees"], v["nok"]),
                           sur(v["ok_acceptees"], v["ok"]), perdues, gagnees,
                           sur(nombre(e1["pieces_trouvees"]), nombre(e1["images_avec_piece"])) if e1 else "—"))
    texte += "\n\n" + tableau(["Pli", "Étape 1, étape 2", "Seuil (validation)", "Défectueuses interceptées",
                               "Conformes acceptées", "Perdues : défectueuses; conformes",
                               "Gagnées : défectueuses; conformes", "Images où l'étape 1 situe la pièce"], lignes,
                              droite=(2, 3, 4, 5, 6, 7))
    texte += ("\n\n« Perdue » : une pièce défectueuse que la référence du même pli intercepte et que la chaîne accepte, ou "
              "une pièce conforme que la référence accepte et que la chaîne n'accepte plus. « Gagnée » : l'inverse. La "
              "grille se lit sur la chaîne en gras, nommée avant la mesure; l'autre est montrée à côté et ne change pas "
              "la lecture.")
    if lecture != pixels_plis.INCOMPLETE:
        a_cote = [f"{_plis320_phrase(r['bilan'][chaine], tailles[chaine])}" for chaine in chaines["a_cote"] if chaine in r["bilan"]]
        if a_cote:
            texte += " À côté : " + "; ".join(a_cote) + "."
        relu = r[f"bilan_version_{version}"][lue]
        texte += (f" Relue sur les mêmes détections avec la règle de la version {version} de la chaîne : "
                  + _plis320_phrase(relu, tailles[lue]) + ".")
        accords = [p["reference_et_pli_publie"] for p in plis.values() if p["reference_et_pli_publie"]]
        if len(accords) == len(plis):
            texte += (f" La référence de cette étape, avec {nom}, rend le verdict que les plis ont publié à l'étape 0 "
                      f"avec PyTorch pour {sur(sum(a['verdicts_identiques'] for a in accords), sum(a['passages'] for a in accords))} "
                      "passages; un écart sur ce point ne change pas la lecture.")
    return texte + (f" Lecture, selon la grille fixée avant la mesure : {LIBELLES_PIXELS_PLIS[lecture]}.")


# ------------------------------------------------------------------ étape 14 : le détecteur de défauts réentraîné à 320 px
LIBELLES_PIXELS_REENTRAINE = {pixels_reentraine.CONFIRMEE: "chaîne à 320 px réentraînée confirmée",
                              pixels_reentraine.NON_CONFIRMEE: "chaîne à 320 px réentraînée non confirmée",
                              pixels_reentraine.INCOMPLETE: "incomplète"}
QUOI_PIXELS_REENTRAINE = ("ce que la chaîne à 320 px perd ou garde face à la chaîne à 640 px, quand son étape 2 est "
                          "réentraînée à 320 px (les sous-commandes « entrainer » puis « exporter » d'abord)")


def _reentraine_lire(m):
    """(protocole de l'étape 14, protocole de l'étape 5, rapport de la mesure). Le rapport vaut None tant que la
    mesure n'est pas faite."""
    protocole, _, etape5 = pixels_reentraine.charger_protocoles()
    mesure = protocole["mesure"]
    return protocole, etape5, m.lire(f"{mesure['dossier']}/{mesure['rapport']}", commun=True)


def _reentraine_provenance():
    """Les fichiers de l'étape 14 du journal : l'entraînement à 320 px de chaque découpage, la fiche des modèles, le
    rapport et les détections brutes."""
    protocole = pixels_reentraine.charger_protocoles()[0]
    mesure, commande = protocole["mesure"], protocole["mesure"]["commande"].removeprefix("python ")
    entrainement = f"entrainement_{pixels_reentraine.nom_reentraine(protocole)}.json"
    return [*((f"{decoupage}/{entrainement}", f"{commande} entrainer", True) for decoupage in protocole["decoupages"]["noms"]),
            (f"{mesure['dossier']}/{mesure['modeles']}", f"{commande} exporter", True),
            (f"{mesure['dossier']}/{mesure['rapport']}", f"{commande} mesurer", True),
            (f"{mesure['dossier']}/{Path(mesure['brut']).parts[0]}/", f"{commande} mesurer", True)]


def _reentraine_decoupage(nom, protocole):
    """« pli 0 », « découpage principal » : un découpage, tel qu'il s'écrit dans les pages."""
    return "découpage principal" if nom == protocole["decoupages"]["principal"] else _po_pli(nom)


def _reentraine_chaine(chaine, protocole):
    """« 320 px, 320 px réentraînée » : la taille de l'étape 1, puis celle de l'étape 2, et le mot qui dit que l'étape
    2 est celle qui a été réentraînée à cette taille."""
    tailles = dict(zip(pixels_reentraine.ETAPES, moins_de_pixels.tailles(chaine)))
    return _pixels_chaine(tailles) + (" réentraînée" if chaine == protocole["chaines"]["lue"] else "")


def _reentraine_perdues(n, feminin=True):
    """« aucune perdue », « 1 perdue », « 2 perdues » : jamais adouci."""
    e = "e" if feminin else ""
    return f"aucun{e} perdu{e}" if not n else f"{n} perdu{e}{'s' if n > 1 else ''}"


def _reentraine_comptes(b):
    """Les découpages réunis, pour une chaîne face à la référence : ce qu'elle intercepte et accepte, ce qu'elle
    perd. Un passage jugé dans plusieurs découpages y compte autant de fois : ce sont des jugements."""
    return (f"{sur(b['defectueuses_interceptees'], b['defectueuses_jugees'])} jugements de passages défectueux "
            f"interceptés, contre {b['defectueuses_interceptees_reference']} pour la référence : "
            f"{_plis320_perte(b['defectueuses_perdues'])}"
            f"{_plis320_gain(b['defectueuses_gagnees'], 'est interceptée', 'sont interceptées')}; "
            f"{sur(b['conformes_acceptees'], b['conformes'])} jugements de passages conformes acceptés, contre "
            f"{b['conformes_acceptees_reference']} : {_plis320_perte(b['conformes_perdues'], feminin=False)}"
            f"{_plis320_gain(b['conformes_retablies'], 'est accepté', 'sont acceptés')}")


def _reentraine_entrainement(e):
    """Ce qu'un entraînement de l'étape 2 a publié, pour une ligne du tableau : époques faites, durée, puis mAP50 et
    mAP50-95 sur la validation et sur le test."""
    if not e:
        return ("—",) * 4

    def cartes(partition):
        p = e.get(partition) or {}
        return f"{nombre(p.get('map50'), 3)} / {nombre(p.get('map50_95'), 3)}"
    return (sur(e.get("epoques_faites") or "—", e.get("epoques_demandees") or "—"), nombre(e.get("duree_min"), 1),
            cartes("validation"), cartes("test"))


def _jo_pixels_reentraine(m):
    """Étape 14 : dans les 4 plis officiels et dans le découpage principal, la chaîne à 320 px face à la chaîne à
    640 px, sans réentraînement puis avec son étape 2 réentraînée à 320 px, et la lecture qu'en donne la grille fixée
    d'avance."""
    protocole, etape5, r = _reentraine_lire(m)
    if not r:
        return a_mesurer(f"{protocole['mesure']['commande']} mesurer", QUOI_PIXELS_REENTRAINE)
    chaines, decoupages, lecture = r["chaines"], r["decoupages"], r["lecture"]["etape"]
    lue, reference, nom = chaines["lue"], chaines["reference"], _variante(etape5["moteur"]["nom"], r["variante"])
    version, taille = protocole["a_cote"]["version_de_la_chaine"], protocole["entrainement"]["taille"]
    plis = sum(d != protocole["decoupages"]["principal"] for d in decoupages)

    def ou(decoupage):
        return _reentraine_decoupage(decoupage, protocole)

    def qui(chaine):
        return (f"Avec l'étape 2 réentraînée à {taille} px" if chaine == lue else
                f"Sans réentraînement, les mêmes poids servis à {taille} px")
    texte = (f"**Vérifier.** Sur {r['materiel']}, avec {nom}, dans {len(decoupages)} découpages, les {plis} plis officiels "
             f"puis le découpage principal. L'étape 2 de chaque découpage est réentraînée à {taille} px, avec la recette "
             "que ce découpage a publiée à 640 px; l'étape 1 n'est pas réentraînée. Chaque chaîne passe ensuite une fois "
             "sur la validation puis sur le test de chaque découpage, avec les modèles du découpage, et choisit son "
             "seuil sur sa validation.")
    echecs = [(d, chaine) for d, juge in decoupages.items() for chaine, c in juge["chaines"].items() if "echec" in c]
    if lecture == pixels_reentraine.INCOMPLETE:
        texte += (" La mesure est incomplète : "
                  + ("; ".join(f"{ou(d)}, {_reentraine_chaine(chaine, protocole)}, échec" for d, chaine in echecs)
                     or "des passages manquent") + ". Aucune autre lecture n'est donnée.")
    else:
        texte += f" Face à la chaîne à 640 px, la référence, les {len(decoupages)} découpages réunis."
        for chaine in (lue, *chaines["a_cote"]):
            if chaine not in r["bilan"]:
                continue
            texte += f" {qui(chaine)} : {_reentraine_comptes(r['bilan'][chaine])}."
            changes = [_plis320_passage(d, liste, passage, ou(d)) for liste in LISTES_PIXELS_PLIS
                       for d, juge in decoupages.items() for passage in juge["comparaisons"].get(chaine, {}).get(liste, [])]
            if changes:
                texte += " Passage par passage : " + "; ".join(changes) + "."
    lignes = []
    for d, juge in decoupages.items():
        for chaine, c in juge["chaines"].items():
            gras = "**" if chaine == lue else ""
            debut = (ou(d), f"{gras}{_reentraine_chaine(chaine, protocole)}{gras}")
            if "echec" in c:
                lignes.append((*debut, "échec", "—", "—", "—", "—", "—", "—"))
                continue
            v, e1, comparaison, duree = c["verdicts"], c["etape1"], juge["comparaisons"].get(chaine), c.get("duree_par_image")
            perdues = gagnees = "la référence" if chaine == reference else "—"
            if comparaison:
                perdues = f"{len(comparaison['defectueuses_perdues'])}; {len(comparaison['conformes_perdues'])}"
                gagnees = f"{len(comparaison['defectueuses_gagnees'])}; {len(comparaison['conformes_retablies'])}"
            lignes.append((*debut, score(v["seuil"]), sur(v["nok"] - v["nok_acceptees"], v["nok"]),
                           sur(v["ok_acceptees"], v["ok"]), perdues, gagnees,
                           sur(nombre(e1["pieces_trouvees"]), nombre(e1["images_avec_piece"])) if e1 else "—",
                           f"{nombre(float(duree['mediane']), 1)}; {nombre(float(duree['p95']), 1)}" if duree else "—"))
    texte += "\n\n" + tableau(["Découpage", "Étape 1, étape 2", "Seuil (validation)", "Défectueuses interceptées",
                               "Conformes acceptées", "Perdues : défectueuses; conformes",
                               "Gagnées : défectueuses; conformes", "Images où l'étape 1 situe la pièce",
                               "Durée par image : médiane; 95e centile (ms)"], lignes, droite=(2, 3, 4, 5, 6, 7, 8))
    texte += ("\n\n« Perdue » : une pièce défectueuse que la référence du même découpage intercepte et que la chaîne "
              "accepte, ou une pièce conforme que la référence accepte et que la chaîne n'accepte plus. « Gagnée » : "
              "l'inverse. La grille se lit sur la chaîne en gras, nommée avant la mesure; la chaîne non réentraînée est "
              "montrée à côté et ne change pas la lecture. La durée par image est celle de cette seule passe, premières "
              "images exclues, sur une machine qui n'est pas tenue au calme : une indication, dont la grille ne lit rien.")
    if lecture != pixels_reentraine.INCOMPLETE:
        relu = r[f"bilan_version_{version}"][lue]
        texte += (f" Relue sur les mêmes détections avec la règle de la version {version} de la chaîne, avec l'étape 2 "
                  f"réentraînée : {_reentraine_comptes(relu)}.")
        accords = [juge["reference_et_evaluation_publiee"] for juge in decoupages.values()
                   if juge["reference_et_evaluation_publiee"]]
        if len(accords) == len(decoupages):
            texte += (f" La référence de cette étape, avec {nom}, rend le verdict que les découpages ont publié à l'étape "
                      f"0 avec PyTorch pour {sur(sum(a['verdicts_identiques'] for a in accords), sum(a['passages'] for a in accords))} "
                      "jugements; un écart sur ce point ne change pas la lecture.")
    entrainements = r.get("entrainements") or {}
    if entrainements:
        lignes = [(ou(d), f"{e[cle]['taille']} px" if e.get(cle) else a_la_taille, *_reentraine_entrainement(e.get(cle)))
                  for d, e in entrainements.items() for cle, a_la_taille in (("recette", "640 px"), ("reentraine", f"{taille} px"))]
        texte += "\n\n" + tableau(["Découpage", "Étape 2 entraînée à", "Époques faites, sur celles demandées", "Durée (min)",
                                   "Validation : mAP50 / mAP50-95", "Test : mAP50 / mAP50-95"], lignes, droite=(2, 3, 4, 5))
        texte += ("\n\nCe que chaque entraînement a mesuré de l'étape 2 seule, sur les recadrages, à la taille de son "
                  "entraînement : ce ne sont pas des verdicts de pièce, et la grille n'en lit rien.")
    return texte + f" Lecture, selon la grille fixée avant la mesure : {LIBELLES_PIXELS_REENTRAINE[lecture]}."


# ------------------------------------------------------------------ étape 15 : les trois images d'un instant en un seul appel
LIBELLES_UN_SEUL_APPEL = {un_seul_appel.TENU: "budget tenu en un seul appel",
                          un_seul_appel.PLUS_COURT: "plus court en un seul appel, budget dépassé",
                          un_seul_appel.PAS_PLUS_COURT: "pas plus court en un seul appel",
                          un_seul_appel.NON_SUIVI: "flux non suivi en un seul appel",
                          un_seul_appel.INCOMPLETE: "lecture incomplète"}
QUOI_UN_SEUL_APPEL = ("la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, quand les "
                      "images d'un même instant sont données au moteur en un seul appel")


def _appel_lire(m):
    """(protocole de l'étape 15, protocole que lisent les fonctions de l'étape 11, protocole de l'étape 5, synthèse
    des répétitions). La synthèse vaut None tant qu'aucune répétition n'est mesurée, ou pour un autre découpage que
    celui de la mesure."""
    protocole, etape11, etape5, _ = un_seul_appel.charger_protocoles()
    mesure, decoupage = protocole["mesure"], etape5["mesure"]["decoupage"]
    synthese = m.lire(f"{decoupage}/{mesure['dossier']}/{mesure['synthese']}", commun=True)
    return (protocole, un_seul_appel.protocole_du_flux(protocole, etape11), etape5,
            synthese if m.decoupage == decoupage else None)


def _appel_provenance():
    """Les fichiers de l'étape 15 du journal : un rapport et un détail par répétition, la synthèse avec la dernière."""
    protocole = un_seul_appel.charger_protocoles()[0]
    mesure, prevues = protocole["mesure"], protocole["repetitions"]["nombre"]
    commande = f"{mesure['commande'].removeprefix('python ')} mesurer"
    return [(", ".join(f"{mesure['dossier']}/{mesure[cle].format(numero=numero)}" for cle in ("rapport", "detail"))
             + (f", {mesure['dossier']}/{mesure['synthese']}" if numero == prevues else ""), commande, False)
            for numero in range(1, prevues + 1)]


def _appel_les_deux(s):
    """(le traitement que la grille lit, sa référence), tels que la synthèse les met côte à côte."""
    lecture = s["lecture"]
    return tuple(s["combinaisons"][f"{lecture[cle]}/{lecture['arrivee']}"] for cle in ("traitement", "reference"))


def _appel_a_combien(manquees, prevues):
    """« chacune des 5 répétitions », « 3 sur 5 répétitions » : à combien de répétitions une condition manque."""
    return f"chacune des {prevues} répétitions" if manquees == prevues else f"{sur(manquees, prevues)} répétitions"


def _appel_lecture(s):
    """La lecture de l'étape 15 selon la grille fixée dans configs/un_seul_appel.toml, en une phrase."""
    lecture, prevues = s["lecture"], s["repetitions_prevues"]
    lue, reference = _appel_les_deux(s)
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    libelle, ou = f"**{LIBELLES_UN_SEUL_APPEL[lecture['etape']]}**", "Les trois caméras livrant au même instant"
    if lecture["etape"] == un_seul_appel.INCOMPLETE:
        return (f"{libelle}. {sur(lue['mesurees'], prevues)} répétitions sont mesurées en un seul appel et "
                f"{sur(reference['mesurees'], prevues)} une image à la fois : la grille ne se lit pas")
    hors_ligne = "les verdicts sont ceux que ce moteur rend hors ligne"
    p95, p95_reference, conditions = _flux_plage(lue["total"]["p95"]), _flux_plage(reference["total"]["p95"]), lue["conditions"]
    if lecture["etape"] == un_seul_appel.NON_SUIVI:
        manques = [texte.format(n=sur(prevues - conditions[condition], prevues)) for condition, texte in (
            ("aucune_image_perdue", "des images sont perdues à {n} répétitions"),
            ("memes_verdicts", "les verdicts ne sont pas ceux que ce moteur rend hors ligne à {n} répétitions"),
            ("avant_l_image_suivante", f"le 95e centile du total ({p95}) dépasse la période d'une caméra ({periode} ms) à "
                                       "{n} répétitions")) if conditions[condition] < prevues]
        return f"{libelle}. {ou}, en un seul appel, {_liste(manques)}"
    if lecture["etape"] == un_seul_appel.TENU:
        return (f"{libelle}. {ou}, le 95e centile du total en un seul appel ({p95}) reste dans le budget de {budget} ms à "
                f"chacune des {prevues} répétitions, aucune image n'est perdue et {hors_ligne}. Une image à la fois, dans "
                f"les mêmes répétitions : {p95_reference}")
    suivi = (f"Aucune image n'est perdue, {hors_ligne} et ce 95e centile reste sous la période d'une caméra ({periode} ms) "
             f"à chacune des {prevues} répétitions; il dépasse le budget de {budget} ms par image à "
             f"{_appel_a_combien(prevues - conditions['budget_par_image'], prevues)}")
    if lecture["etape"] == un_seul_appel.PLUS_COURT:
        return (f"{libelle}. {ou}, les {prevues} 95e centiles du total en un seul appel ({p95}) sont tous sous les "
                f"{prevues} du traitement une image à la fois ({p95_reference}), mesurés dans les mêmes répétitions. {suivi}")
    return (f"{libelle}. {ou}, les {prevues} 95e centiles du total en un seul appel ({p95}) ne sont pas tous sous les "
            f"{prevues} du traitement une image à la fois ({p95_reference}), mesurés dans les mêmes répétitions et lus à "
            f"{nombre(lecture['precision_ms'], 1)} ms. {suivi}")


def _appel_instants(s):
    """À côté, hors de la grille : les durées des instants complets (une image traitée par caméra), puis celles des
    autres instants, où le lot ne se complète pas. Vide tant que la synthèse ne les porte pas."""
    lue, reference = _appel_les_deux(s)
    constat = s.get("instants_complets")
    if not constat or not lue.get("instants") or not reference.get("instants"):
        return ""
    complets, incomplets = (tuple(c["instants"][groupe] for c in (lue, reference))
                            for groupe in (un_seul_appel.COMPLETS, un_seul_appel.INCOMPLETS))
    if not complets[0]["total"]["p95"] or not complets[1]["total"]["p95"]:
        return ""
    tous = [a + b for a, b in zip(complets[0]["instants"], incomplets[0]["instants"])]
    prevues = s["repetitions_prevues"]
    texte = (" À côté, hors de la grille : sur une ligne, des caméras qui filment en continu livrent chacune une image à "
             "chaque instant; dans le test, le jeu de données ne garde pas toujours les trois. Aux instants complets, ceux "
             f"dont les {constat['images_par_instant']} caméras ont une image traitée "
             f"({_flux_plage(complets[0]['instants'], '')} instants sur {_flux_plage(tous, '')}), le total en un seul appel "
             f"est de {_flux_plage(complets[0]['total']['mediane'])} à la médiane et de "
             f"{_flux_plage(complets[0]['total']['p95'])} au 95e centile, contre "
             f"{_flux_plage(complets[1]['total']['mediane'])} et {_flux_plage(complets[1]['total']['p95'])} une image à la "
             "fois.")
    if constat["plus_court"] is not None:
        texte += (f" Sur ces seules images, les {prevues} 95e centiles du total en un seul appel "
                  + ("sont tous" if constat["plus_court"] else "ne sont pas tous")
                  + f" sous les {prevues} du traitement une image à la fois.")
    if incomplets[0]["total"]["p95"] and incomplets[1]["total"]["p95"]:
        texte += (" Aux autres instants, la boucle attend un lot qui ne se complète pas : en un seul appel, les images y "
                  f"attendent {_flux_plage(incomplets[0]['file']['mediane'])} dans la file à la médiane, pour un total de "
                  f"{_flux_plage(incomplets[0]['total']['mediane'])} à la médiane et de "
                  f"{_flux_plage(incomplets[0]['total']['p95'])} au 95e centile, contre "
                  f"{_flux_plage(incomplets[1]['total']['mediane'])} et {_flux_plage(incomplets[1]['total']['p95'])} une "
                  "image à la fois.")
    return texte + " La lecture de l'étape ne se fait pas sur ce constat."


def _jo_un_seul_appel(m):
    """Étape 15 : de la livraison de l'image au résultat, les trois caméras livrant ensemble, une image à la fois puis
    les images d'un même instant en un seul appel, et la lecture qu'en donne la grille fixée d'avance."""
    protocole, fusion, etape5, s = _appel_lire(m)
    if not s:
        return a_mesurer(f"{protocole['mesure']['commande']} mesurer", QUOI_UN_SEUL_APPEL)
    lecture, prevues, mesurees = s["lecture"], s["repetitions_prevues"], s["repetitions_mesurees"]
    lue, reference = _appel_les_deux(s)
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    texte = (f"**Vérifier.** Sur {s['materiel']}, "
             + (f"{prevues} répétitions" if mesurees == prevues else f"{prevues} répétitions prévues, {mesurees} mesurées")
             + (", toutes avec les mêmes fichiers de modèles." if s["memes_modeles"] else
                ". Les répétitions n'ont pas toutes chargé les mêmes fichiers de modèles : les comparer ne dit rien du "
                "traitement.")
             + f" Chacune rejoue les {s['passages']} passages de test comme le flux de trois caméras qui livrent au même "
               f"instant, une fois avec chaque traitement. De la livraison de l'image au résultat, budget de {budget} ms "
               f"par image, une image par caméra toutes les {periode} ms; chaque case donne la plus petite et la plus "
               "grande valeur des répétitions :\n\n")
    lignes = []
    for c in (reference, lue):
        gras = "**" if c is lue else ""
        lignes.append((f"{gras}{_flux_nom(fusion, etape5, c['traitement'])}{gras}", _flux_plage(c["file"]["mediane"]),
                       _flux_plage(c["calcul"]["mediane"]), _flux_plage(c["total"]["mediane"]),
                       f"{gras}{_flux_plage(c['total']['p95'])}{gras}", _flux_ecartees(c) if c["mesurees"] else "—",
                       sur(c["conditions"]["memes_verdicts"], c["mesurees"]) if c["mesurees"] else "—",
                       FLUX_LECTURES[c["lecture"]]))
    texte += tableau(["Traitement", "Attente dans la file, médiane", "Calcul, médiane", "Total, médiane",
                      "Total, 95e centile", "Images écartées par le tampon",
                      "Répétitions avec les verdicts du moteur hors ligne", "Selon la grille de l'étape 11"], lignes)
    texte += ("\n\nLes deux traitements chargent les mêmes fichiers de modèles; seule change la façon de leur donner les "
              "images. Le total va de la livraison de l'image par le fil de la caméra au résultat de la chaîne pour cette "
              "image. Dans un lot, les images partagent le calcul : chacune porte la durée du lot entier, et son résultat "
              "sort quand le lot est fini. Aucune image traitée n'est écartée des centiles. La dernière colonne applique à "
              "chaque traitement la grille de l'étape 11; la lecture de cette étape compare les deux, sur le 95e centile "
              "du total.")
    if lue["mesurees"] and reference["mesurees"]:
        def rangs(c):
            return "; ".join(f"{FLUX_RANGS.get(rang, f'rang {rang}')}, {_flux_plage(valeurs)}"
                             for rang, valeurs in c["total_par_rang_de_service"].items())
        texte += (" Total à la médiane selon le rang de service de l'image parmi celles du même instant. Une image à la "
                  f"fois : {rangs(reference)}. En un seul appel : {rangs(lue)}.")
        tailles = (lue.get("lots") or {}).get("tailles")
        if tailles:
            texte += (f" Lots de chaque répétition : {_flux_plage(lue['lots']['nombre'], '')}, dont "
                      + _liste(f"{_flux_plage(comptes, '')} " + ("d'une seule image" if taille == "1" else f"de {taille} images")
                               for taille, comptes in sorted(tailles.items(), reverse=True)) + ".")
        texte += (f" Images dont le total reste dans le budget : {_flux_plage(lue['images_sous_le_budget'], '')} sur "
                  f"{_flux_plage(lue['images']['traitees'], '')} traitées en un seul appel, "
                  f"{_flux_plage(reference['images_sous_le_budget'], '')} sur "
                  f"{_flux_plage(reference['images']['traitees'], '')} une image à la fois. Total le plus long de chaque "
                  f"répétition : {_flux_plage(lue['total']['max'])}, contre {_flux_plage(reference['total']['max'])}.")
    e11 = s.get("etape_11")
    if e11:
        texte += (f" À l'étape 11, le traitement une image à la fois donnait {nombre(e11['total']['mediane']['min'], 1)} à "
                  f"{nombre(e11['total']['mediane']['max'], 1)} ms à la médiane et {nombre(e11['total']['p95']['min'], 1)} à "
                  f"{nombre(e11['total']['p95']['max'], 1)} ms au 95e centile.")
    texte += _appel_instants(s)
    retards = sum(sum(c["images"]["livrees_en_retard"]) for c in (lue, reference))
    if retards:
        texte += (f" Les fils de caméra ont livré {pluriel(retards, 'image')} plus d'une demi-période après l'instant "
                  f"prévu, sur l'ensemble des exécutions, dont {sum(lue['images']['livrees_en_retard'])} pour le traitement "
                  "que la grille lit : le rejeu lui-même a pris du retard à ces moments-là.")
    else:
        texte += " Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près."
    echecs = [f"{_flux_nom(fusion, etape5, c['traitement'])} ({pluriel(c['echecs'], 'échec')})"
              for c in (reference, lue) if c["echecs"]]
    if echecs:
        texte += f" Exécutions qui ont échoué, publiées avec leur échec : {_liste(echecs)}."
    etat = s.get("etat_de_la_machine")
    if etat:
        texte += (" Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : "
                  f"{_flux_plage(list(etat['processeur_occupe_pct'].values()), ' %')}. Mémoire disponible : "
                  f"{_flux_plage(list(etat['memoire_disponible_pct'].values()), ' %')}. Processus : "
                  f"{_flux_plage(list(etat['processus'].values()), '')}.")
    dates = [r for r in s["meta"]["repetitions"].values() if r.get("date") and r.get("fin")]
    if dates:
        texte += f" Répétitions mesurées du {dates[0]['date']} au {dates[-1]['fin']}."
    return texte + f" Lecture, selon la grille fixée avant la mesure : {_appel_lecture(s)}."


# ------------------------------------------------------------------ étapes 16 à 19 : un ou plusieurs traitements face à la même référence
PLUSIEURS_EN_BREF = {un_seul_appel.TENU: "tenu", un_seul_appel.PLUS_COURT: "plus court, budget dépassé",
                     un_seul_appel.PAS_PLUS_COURT: "pas plus court", un_seul_appel.NON_SUIVI: "non suivi",
                     un_seul_appel.INCOMPLETE: "incomplète"}


def _lot_exporte_modeles(s):
    """Étape 16 : ce que la fiche des modèles exportés dit de leur entrée et des unités de calcul, en une phrase."""
    modeles = s.get("modeles")
    if not modeles:
        return ""

    def operations(modele):
        annoncees = (modele.get("unites_de_calcul") or {}).get("operations")
        if not annoncees:
            return "non annoncé"
        return sur(annoncees.get("moteur_neuronal", 0), sum(annoncees.values()))
    entrees = {etape: " × ".join(str(cote) for cote in modele["entree"])
               for etape, modele in next(iter(modeles["exports"].values())).items()}
    return (f" Les modèles exportés reçoivent {modeles['lot']} images dans une seule entrée, de forme {entrees['etape1']} "
            f"à l'étape 1 et {entrees['etape2']} à l'étape 2. Opérations que Core ML annonce pour le moteur neuronal, à "
            "l'étape 1 puis à l'étape 2 : "
            + "; ".join(f"{ETAPE_16['noms'][export][0].lower()}{ETAPE_16['noms'][export][1:]}, "
                        f"{operations(etapes['etape1'])} et {operations(etapes['etape2'])}"
                        for export, etapes in modeles["exports"].items()) + ".")


ETAPE_16 = {
    "numero": 16, "module": lot_exporte, "bloc": "lot_exporte", "exporter": True,
    "quoi": "la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, avec des modèles "
            "exportés pour un lot de trois images",
    "quoi_en_bref": "la latence de la livraison au résultat avec des modèles exportés pour recevoir les trois images "
                    "d'un instant",
    "libelles": {un_seul_appel.TENU: "budget tenu avec un modèle exporté pour trois images",
                 un_seul_appel.PLUS_COURT: "plus court avec un modèle exporté pour trois images, budget dépassé",
                 un_seul_appel.PAS_PLUS_COURT: "pas plus court avec un modèle exporté pour trois images",
                 un_seul_appel.NON_SUIVI: "flux non suivi avec un modèle exporté pour trois images",
                 un_seul_appel.INCOMPLETE: "lecture incomplète"},
    "noms": {"coreml_int8": "Une image à la fois", "coreml_int8_lot3": "Modèle exporté pour 3 images, traversé ensemble",
             "coreml_int8_tours3": "Modèle exporté pour 3 images, traversé à tour de rôle"},
    "explication": (
        "Les trois traitements portent les mêmes poids, rangés de la même façon; seule change l'entrée des modèles. Les "
        "deux exports reçoivent les trois images d'un instant dans une seule entrée : dans le premier, elles traversent "
        "le réseau ensemble; dans le second, chacune le traverse seule, à son tour, dans le modèle. Un lot incomplet est "
        "complété par des images noires : il coûte un lot entier. Le total va de la livraison de l'image par le fil de "
        "la caméra au résultat de la chaîne pour cette image. Dans un lot, les images partagent le calcul : chacune "
        "porte la durée du lot entier, et son résultat sort quand le lot est fini. Aucune image traitée n'est écartée "
        "des centiles. Les verdicts se comparent à ceux que la référence rend hors ligne, avec son seuil : aucune "
        "évaluation hors ligne n'est refaite avec les modèles exportés."),
    "en_plus": _lot_exporte_modeles}
ETAPE_17 = {
    "numero": 17, "module": copies_du_moteur, "bloc": "copies_du_moteur", "exporter": False,
    "quoi": "la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, avec une copie du "
            "moteur par caméra",
    "quoi_en_bref": "la latence de la livraison au résultat quand chaque caméra a sa copie des deux modèles",
    "libelles": {un_seul_appel.TENU: "budget tenu avec une copie du moteur par caméra",
                 un_seul_appel.PLUS_COURT: "plus court avec une copie du moteur par caméra, budget dépassé",
                 un_seul_appel.PAS_PLUS_COURT: "pas plus court avec une copie du moteur par caméra",
                 un_seul_appel.NON_SUIVI: "flux non suivi avec une copie du moteur par caméra",
                 un_seul_appel.INCOMPLETE: "lecture incomplète"},
    "noms": {"coreml_int8": "Une seule copie du moteur", "coreml_int8_fils": "Une copie par caméra, dans trois fils",
             "coreml_int8_processus": "Une copie par caméra, dans trois processus"},
    "explication": (
        "Les trois traitements chargent les mêmes fichiers de modèles; seuls changent le nombre de copies du moteur et "
        "qui les appelle. Avec une seule copie, une image attend le calcul de celles des autres caméras. Avec une copie "
        "par caméra, chaque caméra a son tampon, son fil et sa copie des deux modèles : dans le premier traitement, les "
        "copies sont dans le processus du rejeu; dans le second, chacune est dans un processus à elle, et l'image lui est "
        "remise par une mémoire partagée. Aucun lot n'est formé. Le total va de la livraison de l'image par le fil de la "
        "caméra au résultat de la chaîne en ligne pour cette image; avec une copie par caméra, le calcul va de la remise "
        "de l'image à la copie au retour de son résultat, remise comprise. Aucune image traitée n'est écartée des "
        "centiles. Les verdicts se comparent à ceux que les mêmes modèles rendent hors ligne, une image à la fois."),
    "en_plus": lambda s: ""}


def _copies_a_320_rappels(s):
    """Étape 18 : ce que les étapes 17 et 12 ont publié, rappelé à côté de la mesure, en deux phrases."""
    def plage(valeurs):
        return _flux_plage([valeurs["min"], valeurs["max"]])
    e17, e12, texte = s.get("etape_17"), s.get("etape_12"), ""
    if e17:
        seule, fils, processus = (e17["traitements"][e17[cle]] for cle in ("une_copie", "fils", "processus"))
        texte += (" À l'étape 17, avec la chaîne à 640 px, au 95e centile du total puis pour le calcul d'une image à la "
                  f"médiane : une seule copie du moteur, {plage(seule['total']['p95'])} et "
                  f"{plage(seule['calcul']['mediane'])}; trois copies dans trois fils, {plage(fils['total']['p95'])} et "
                  f"{plage(fils['calcul']['mediane'])}; trois copies dans trois processus, "
                  f"{plage(processus['total']['p95'])} et {plage(processus['calcul']['mediane'])}.")
    if e12:
        publiee, legere = (e12["chaines"][e12[cle]] for cle in ("reference", "chaine"))
        texte += (" À l'étape 12, avec une seule copie du moteur, l'étape 1 à 320 px donnait "
                  f"{plage(legere['total']['p95'])} au 95e centile du total, contre {plage(publiee['total']['p95'])} à "
                  f"640 px, pour un calcul de {plage(legere['calcul']['mediane'])} à la médiane, contre "
                  f"{plage(publiee['calcul']['mediane'])}.")
    return texte


ETAPE_18 = {
    "numero": 18, "module": copies_a_320, "bloc": "copies_a_320", "exporter": False,
    "quoi": "la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, avec une copie du "
            "moteur par caméra et l'étape 1 à 320 px",
    "quoi_en_bref": "la latence de la livraison au résultat quand chaque caméra a sa copie des deux modèles et que "
                    "l'étape 1 reçoit 320 px",
    "libelles": {un_seul_appel.TENU: "budget tenu avec une copie par caméra et l'étape 1 à 320 px",
                 un_seul_appel.PLUS_COURT: "plus court avec l'étape 1 à 320 px, budget dépassé",
                 un_seul_appel.PAS_PLUS_COURT: "pas plus court avec l'étape 1 à 320 px",
                 un_seul_appel.NON_SUIVI: "flux non suivi avec l'étape 1 à 320 px",
                 un_seul_appel.INCOMPLETE: "lecture incomplète"},
    "noms": {"coreml_int8_processus": "Une copie par caméra, chaîne à 640 px",
             "coreml_int8_processus_320": "Une copie par caméra, étape 1 à 320 px"},
    "explication": (
        "Les deux traitements tiennent une copie du moteur par caméra dans trois processus, comme à l'étape 17 : chaque "
        "caméra a son tampon, son fil et sa copie des deux modèles, et l'image est remise à la copie par une mémoire "
        "partagée. Seule change la taille de l'image que reçoit l'étape 1 de chaque copie : 640 px pour la référence, "
        "320 px pour l'autre traitement, avec le fichier que l'étape 12 a exporté. L'étape 2 est la même, à 640 px, sur "
        "le recadrage lu dans l'image d'origine. Rien n'est exporté ni réentraîné. Le total va de la livraison de "
        "l'image par le fil de la caméra au résultat de la chaîne en ligne pour cette image; le calcul va de la remise "
        "de l'image à la copie au retour de son résultat, remise comprise. Aucune image traitée n'est écartée des "
        "centiles. Chaque traitement garde le seuil de sa chaîne, et ses verdicts se comparent à ceux que la même chaîne "
        "rend hors ligne, à l'étape 10 pour la référence et à l'étape 12 pour l'étape 1 à 320 px : pour les 25 passages, "
        "ce sont les mêmes verdicts."),
    "en_plus": lambda s: "", "rappels": _copies_a_320_rappels}

# étape 19 : les parts du calcul d'une image, dans l'ordre où le journal les écrit
PARTS_DU_CALCUL = (
    (parts_du_calcul.CALCUL, "**Calcul d'une image**"),
    (parts_du_calcul.MOTEUR, "**Appels au moteur**, les deux étapes"),
    (parts_du_calcul.AUTOUR, "**Autour des appels**, dans la copie"),
    (parts_du_calcul.REMISE, "**Remise** de l'image et retour du résultat"),
    ("chaine", "Chaîne entière, dans la copie"),
    ("etape1", "Étape 1, appel entier"), ("etape1_preparation", "Étape 1 : préparation de l'image"),
    ("etape1_moteur", "Étape 1 : appel au moteur"), ("etape1_suite", "Étape 1 : suite de l'appel"),
    ("recadrage", "Recadrage"),
    ("etape2", "Étape 2, appel entier"), ("etape2_preparation", "Étape 2 : préparation de l'image"),
    ("etape2_moteur", "Étape 2 : appel au moteur"), ("etape2_suite", "Étape 2 : suite de l'appel"))


def _parts_ecart(valeurs):
    """« +3,9 à +4,2 ms » : l'écart entre deux traitements, avec son signe, la plus petite et la plus grande valeur
    des répétitions; un écart qui s'écrit zéro n'a pas de signe."""
    def signe(x):
        ecrit = nombre(abs(float(x)), 1)
        return ecrit if set(ecrit) <= set("0,") else ("+" if x > 0 else "−") + ecrit
    if not valeurs:
        return "non mesuré"
    bas, haut = signe(min(valeurs)), signe(max(valeurs))
    return f"{bas} ms" if bas == haut else f"{bas} à {haut} ms"


def _parts_du_calcul_les_trois(s):
    """(la seule copie, la référence, le décodage décalé), tels que la synthèse les met côte à côte; None tant que
    les parts ne sont pas publiées pour les trois."""
    parts = s.get("parts")
    if not parts:
        return None
    return tuple(s["combinaisons"][f"{parts[cle]}/{s['lecture']['arrivee']}"] for cle in ("une_copie", "reference", "decale"))


def _parts_du_calcul_en_plus(s):
    """Étape 19 : à côté de la grille, le calcul d'une image part par part dans les trois exécutions, la seule copie
    rejouée à côté, et ce que le rejeu a relevé en livrant."""
    trois = _parts_du_calcul_les_trois(s)
    if not trois:
        # sans les parts des trois exécutions, la page le dit, avec les échecs de la seule copie, que la grille ne lit pas
        lus = {s["lecture"]["reference"], *s["lecture"]["traitements"]}
        seule = next((c for c in s["combinaisons"].values() if c["traitement"] not in lus), None)
        texte = ""
        if seule and seule["echecs"]:
            texte = (" La seule copie du moteur, rejouée à côté, a échoué à "
                     f"{sur(seule['echecs'], seule['echecs'] + seule['mesurees'])} répétitions, publiées avec leur échec.")
        return texte + (" Le calcul d'une image part par part, relevé à côté, n'est pas donné : il lui faut les trois "
                        "exécutions.")
    seule, reference, decale = trois
    parts = s["parts"]
    lignes = [(titre, *(_flux_plage(c["parts"][part]) for c in trois), _parts_ecart(parts["allongement"][part]),
               _parts_ecart([-valeur for valeur in parts["retire"][part]])) for part, titre in PARTS_DU_CALCUL]
    texte = ("\n\n**À côté, hors de la grille : le calcul d'une image, part par part.** Dans les trois exécutions, chaque "
             "copie relève elle-même ce que prend chaque part de son calcul; le rejeu relève le calcul entier, de la "
             "remise de l'image à la copie au retour du résultat. Médianes sur les images des instants complets "
             f"({_flux_plage(reference['parts']['images'], '')} par répétition), la plus petite et la plus grande valeur "
             "des répétitions; les deux dernières colonnes comparent les médianes d'une même répétition :\n\n")
    texte += tableau(["Part du calcul, médiane", "Une seule copie", "Trois copies, décodage pendant le calcul",
                      "Trois copies, décodage après le calcul", "Ce que trois copies ajoutent",
                      "Ce que change le décodage après le calcul"], lignes)
    texte += ("\n\nLes appels au moteur sont ce que la bibliothèque relève pour l'inférence de chaque appel : l'image "
              "remise à Core ML et ses sorties reprises. Ce qui les entoure est le reste de la chaîne dans la copie : "
              "la préparation de l'image, la suite de chaque appel, le recadrage et ce que la bibliothèque fait autour. "
              "La remise est le calcul relevé par le rejeu moins la chaîne relevée dans la copie : le dépôt de l'image "
              "dans la mémoire partagée, sa prise par le processus de la copie et le retour du résultat; une seule "
              "copie est appelée directement, sans remise. Les médianes des parts ne s'additionnent pas exactement, et "
              "aucune règle ne se lit sur ces chiffres.")
    ecartees = sum(seule["images"]["ecartees_tampon_plein"])
    texte += (f" La seule copie, rejouée à côté dans les mêmes répétitions, donne un total de "
              f"{_flux_plage(seule['total']['mediane'])} à la médiane et de {_flux_plage(seule['total']['p95'])} au 95e "
              "centile, " + ("sans image écartée" if not ecartees else f"avec {pluriel(ecartees, 'image écartée', 'images écartées')}")
              + f", et rend les verdicts hors ligne à {sur(seule['conditions']['memes_verdicts'], seule['mesurees'])} "
                "répétitions.")
    if seule["echecs"]:
        texte += (f" Elle a échoué à {pluriel(seule['echecs'], 'répétition')}, "
                  + ("publiée avec son échec" if seule["echecs"] == 1 else "publiées avec leur échec") + ".")
    if all(c.get("livraisons") and c["livraisons"]["decodage"]["mediane"] for c in trois):
        def livraison(c, duree, chiffre):
            return _flux_plage(c["livraisons"][duree][chiffre])
        texte += (f" Le rejeu décode une image en {livraison(reference, 'decodage', 'mediane')} à la médiane "
                  f"({livraison(reference, 'decodage', 'p95')} au 95e centile) quand il décode pendant le calcul, et en "
                  f"{livraison(decale, 'decodage', 'mediane')} ({livraison(decale, 'decodage', 'p95')}) quand il décode "
                  "après. Retard d'une livraison sur l'instant prévu, au 95e centile : "
                  f"{livraison(reference, 'retard', 'p95')}, puis {livraison(decale, 'retard', 'p95')}; avec une seule "
                  f"copie, {livraison(seule, 'retard', 'p95')}. Temps entre la première et la dernière livraison d'un "
                  f"même instant, au 95e centile : {livraison(reference, 'ecart', 'p95')}, puis "
                  f"{livraison(decale, 'ecart', 'p95')}.")
    return texte


def _parts_du_calcul_rappels(s):
    """Étape 19 : ce que l'étape 18 a publié pour le traitement qui sert ici de référence, en une phrase."""
    e18 = s.get("etape_18")
    if not e18:
        return ""
    def plage(valeurs):
        return _flux_plage([valeurs["min"], valeurs["max"]])
    return (f" À l'étape 18, le même traitement que la référence donnait {plage(e18['total']['p95'])} au 95e centile du "
            f"total et {plage(e18['total']['mediane'])} à la médiane, pour un calcul de "
            f"{plage(e18['calcul']['mediane'])} à la médiane.")


ETAPE_19 = {
    "numero": 19, "module": parts_du_calcul, "bloc": "parts_du_calcul", "exporter": False,
    "quoi": "le calcul d'une image part par part avec une copie du moteur par caméra, et la latence de la livraison au "
            "résultat quand le rejeu décode l'image suivante après le calcul",
    "quoi_en_bref": "le calcul d'une image part par part avec une copie par caméra, et la latence quand le rejeu décode "
                    "l'image suivante après le calcul",
    "libelles": {un_seul_appel.TENU: "budget tenu quand le rejeu décode après le calcul",
                 un_seul_appel.PLUS_COURT: "plus court quand le rejeu décode après le calcul, budget dépassé",
                 un_seul_appel.PAS_PLUS_COURT: "pas plus court quand le rejeu décode après le calcul",
                 un_seul_appel.NON_SUIVI: "flux non suivi quand le rejeu décode après le calcul",
                 un_seul_appel.INCOMPLETE: "lecture incomplète"},
    "noms": {"coreml_int8_processus_320": "Une copie par caméra, décodage pendant le calcul",
             "coreml_int8_processus_320_decodage_decale": "Une copie par caméra, décodage après le calcul",
             "coreml_int8_320_une_copie": "Une seule copie du moteur"},
    "explication": (
        "Les deux traitements tiennent une copie du moteur par caméra dans trois processus et chargent la chaîne dont "
        "l'étape 1 reçoit 320 px, comme le traitement que l'étape 18 propose : mêmes fichiers, même seuil, mêmes "
        "verdicts hors ligne. Seul change le moment où le rejeu décode le fichier de l'image suivante. Pour la "
        "référence, le fil de chaque caméra le décode aussitôt l'image courante livrée, comme depuis l'étape 11 : "
        "trois décodages tournent pendant que les trois copies calculent. Pour l'autre traitement, il attend une "
        "demi-période après la livraison. Sur une ligne, aucun fichier n'est décodé : ce travail est celui du banc, et "
        "le déplacer ne change rien à l'inspection. Le total va de la livraison de l'image par le fil de la caméra au "
        "résultat de la chaîne en ligne pour cette image; le calcul va de la remise de l'image à la copie au retour "
        "de son résultat, remise comprise. Aucune image traitée n'est écartée des centiles. Les verdicts se comparent "
        "à ceux que la même chaîne rend hors ligne, à l'étape 12."),
    "en_plus": _parts_du_calcul_en_plus, "rappels": _parts_du_calcul_rappels}

# étape 20 : sa grille lit d'abord « plus court », parce que sa référence tient déjà le budget
RECADRAGE_FILS_EN_BREF = {recadrage_fils.PLUS_COURT_TENU: "plus court, budget tenu",
                          recadrage_fils.PLUS_COURT: "plus court, budget dépassé",
                          recadrage_fils.PAS_PLUS_COURT: "pas plus court", recadrage_fils.NON_SUIVI: "non suivi",
                          recadrage_fils.INCOMPLETE: "incomplète"}
CAMERAS_DU_FLUX = ("première caméra", "deuxième", "troisième")


def _recadrage_fils_les_deux(s):
    """(le recadrage sur un fil, le recadrage sur plusieurs fils), tels que la synthèse les met côte à côte; None
    tant que les parts ne sont pas publiées pour les deux."""
    parts = s.get("parts")
    if not parts:
        return None
    return tuple(s["combinaisons"][f"{parts[cle]}/{s['lecture']['arrivee']}"] for cle in ("reference", "fils"))


def _recadrage_fils_lecture_d_un(s, nom, lue, reference):
    """La lecture du recadrage sur plusieurs fils face à la référence, selon la grille de l'étape 20, en une phrase :
    elle dit d'abord si le 95e centile est plus court, puis ce qu'il en est du budget, tenu ou non."""
    lecture, prevues = s["lecture"]["traitements"][nom]["lecture"], s["repetitions_prevues"]
    if lecture in (recadrage_fils.INCOMPLETE, recadrage_fils.NON_SUIVI):
        return _plusieurs_lecture_d_un(s, nom, lue, reference)
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    hors_ligne = "les verdicts sont ceux que la référence rend hors ligne"
    p95, p95_reference, conditions = _flux_plage(lue["total"]["p95"]), _flux_plage(reference["total"]["p95"]), lue["conditions"]
    if lecture == recadrage_fils.PLUS_COURT_TENU:
        return (f"**plus court, budget tenu**, les {prevues} 95e centiles du total ({p95}) sont tous sous les {prevues} de "
                f"la référence ({p95_reference}), mesurés dans les mêmes répétitions, et restent dans le budget de {budget} "
                f"ms à chacune; aucune image n'est perdue et {hors_ligne}")
    suivi = (f"aucune image n'est perdue, {hors_ligne} et ce 95e centile reste sous la période d'une caméra ({periode} ms) "
             f"à chacune des {prevues} répétitions; ")
    suivi += (f"il reste dans le budget de {budget} ms par image à chacune des {prevues} répétitions"
              if conditions["budget_par_image"] == prevues else
              f"il dépasse le budget de {budget} ms par image à "
              f"{_appel_a_combien(prevues - conditions['budget_par_image'], prevues)}")
    if lecture == recadrage_fils.PLUS_COURT:
        return (f"**plus court, budget dépassé**, les {prevues} 95e centiles du total ({p95}) sont tous sous les {prevues} "
                f"de la référence ({p95_reference}), mesurés dans les mêmes répétitions; {suivi}")
    return (f"**pas plus court**, les {prevues} 95e centiles du total ({p95}) ne sont pas tous sous les {prevues} de la "
            f"référence ({p95_reference}), mesurés dans les mêmes répétitions et lus à "
            f"{nombre(s['lecture']['precision_ms'], 1)} ms; {suivi}")


def _recadrage_fils_en_plus(s):
    """Étape 20 : à côté de la grille, le calcul d'une image part par part dans les deux exécutions, ce que plusieurs
    fils y changent, le recadrage par caméra, et ce que le rejeu a relevé en livrant."""
    deux = _recadrage_fils_les_deux(s)
    if not deux:
        return (" Le calcul d'une image part par part, relevé à côté, n'est pas donné : il lui faut les deux "
                "exécutions.")
    reference, fils = deux
    retire = s["parts"]["retire"]
    lignes = [(titre, *(_flux_plage(c["parts"][part]) for c in deux), _parts_ecart([-valeur for valeur in retire[part]]))
              for part, titre in PARTS_DU_CALCUL]
    texte = ("\n\n**À côté, hors de la grille : le calcul d'une image, part par part.** Dans les deux exécutions, chaque "
             "copie relève elle-même ce que prend chaque part de son calcul; le rejeu relève le calcul entier, de la "
             "remise de l'image à la copie au retour du résultat. Médianes sur les images des instants complets "
             f"({_flux_plage(reference['parts']['images'], '')} par répétition), la plus petite et la plus grande valeur "
             "des répétitions; la dernière colonne compare les médianes d'une même répétition :\n\n")
    texte += tableau(["Part du calcul, médiane", "Recadrage sur un fil", "Recadrage sur plusieurs fils",
                      "Ce que changent plusieurs fils"], lignes)
    texte += ("\n\nPour le second traitement, OpenCV a ses fils dans chaque copie : le recadrage se calcule sur "
              "plusieurs fils, et aussi la mise à l'échelle que la bibliothèque fait avant chaque appel d'un modèle, "
              "comptée dans ce qui entoure les appels au moteur. "
              "Les appels au moteur sont ce que la bibliothèque relève pour l'inférence de chaque appel; ce "
              "qui les entoure est le reste de la chaîne dans la copie, recadrage compris; la remise est le calcul "
              "relevé par le rejeu moins la chaîne relevée dans la copie. Les médianes des parts ne s'additionnent pas "
              "exactement, et aucune règle ne se lit sur ces chiffres.")
    cameras = [camera for camera in reference.get("recadrage_par_camera", {}) if camera in fils.get("recadrage_par_camera", {})]
    if cameras and len(cameras) <= len(CAMERAS_DU_FLUX):
        texte += (" Le recadrage par caméra, à la médiane, sur un fil puis sur plusieurs : "
                  + "; ".join(f"{CAMERAS_DU_FLUX[rang]}, {_flux_plage(reference['recadrage_par_camera'][camera])} puis "
                              f"{_flux_plage(fils['recadrage_par_camera'][camera])}" for rang, camera in enumerate(cameras))
                  + ".")
    if all(c.get("livraisons") and c["livraisons"]["decodage"]["mediane"] for c in deux):
        def livraison(c, duree, chiffre):
            return _flux_plage(c["livraisons"][duree][chiffre])
        texte += (" Dans les deux exécutions, le rejeu décode l'image suivante après le calcul : une image en "
                  f"{livraison(reference, 'decodage', 'mediane')} à la médiane, puis en "
                  f"{livraison(fils, 'decodage', 'mediane')}. Retard d'une livraison sur l'instant prévu, au 95e centile : "
                  f"{livraison(reference, 'retard', 'p95')}, puis {livraison(fils, 'retard', 'p95')}. Temps entre la "
                  "première et la dernière livraison d'un même instant, au 95e centile : "
                  f"{livraison(reference, 'ecart', 'p95')}, puis {livraison(fils, 'ecart', 'p95')}.")
    return texte


def _recadrage_fils_rappels(s):
    """Étape 20 : ce que l'étape 19 a publié pour le traitement qui sert ici de référence, en une phrase."""
    e19 = s.get("etape_19")
    if not e19:
        return ""
    def plage(valeurs):
        return _flux_plage([valeurs["min"], valeurs["max"]])
    texte = (f" À l'étape 19, le même traitement que la référence donnait {plage(e19['total']['p95'])} au 95e centile du "
             f"total et {plage(e19['total']['mediane'])} à la médiane, pour un calcul de "
             f"{plage(e19['calcul']['mediane'])} à la médiane")
    if e19.get("parts"):
        texte += f", dont un recadrage de {plage(e19['parts'][recadrage_fils.RECADRAGE])} aux instants complets"
    return texte + "."


ETAPE_20 = {
    "numero": 20, "module": recadrage_fils, "bloc": "recadrage_fils", "exporter": False,
    "quoi": "la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, quand le recadrage "
            "entre les deux modèles est calculé sur plusieurs fils",
    "quoi_en_bref": "la latence de la livraison au résultat quand le recadrage entre les deux modèles est calculé sur "
                    "plusieurs fils",
    "libelles": {recadrage_fils.PLUS_COURT_TENU: "plus court avec le recadrage sur plusieurs fils, budget tenu",
                 recadrage_fils.PLUS_COURT: "plus court avec le recadrage sur plusieurs fils, budget dépassé",
                 recadrage_fils.PAS_PLUS_COURT: "pas plus court avec le recadrage sur plusieurs fils",
                 recadrage_fils.NON_SUIVI: "flux non suivi avec le recadrage sur plusieurs fils",
                 recadrage_fils.INCOMPLETE: "lecture incomplète"},
    "noms": {"coreml_int8_processus_320_decodage_decale": "Une copie par caméra, recadrage sur un fil",
             "coreml_int8_processus_320_recadrage_fils": "Une copie par caméra, recadrage sur plusieurs fils"},
    "explication": (
        "Les deux traitements tiennent une copie du moteur par caméra dans trois processus, chargent la chaîne dont "
        "l'étape 1 reçoit 320 px et décodent l'image suivante après le calcul, comme le traitement que l'étape 19 a "
        "lu : mêmes fichiers, même seuil, mêmes verdicts hors ligne. Seul change le nombre de fils dont OpenCV se sert "
        "dans chaque copie. Pour la référence, le recadrage entre les deux modèles est calculé sur un seul fil, comme "
        "dans la chaîne publiée : en se chargeant, Ultralytics demande à OpenCV de n'en utiliser qu'un. Pour l'autre "
        "traitement, chaque copie rend à OpenCV ses fils une fois ses modèles chargés : le recadrage se calcule sur "
        "plusieurs fils, comme la mise à l'échelle de l'image que la bibliothèque fait avant chaque appel d'un modèle. "
        "Le carré recadré est le même, octet pour octet : les deux modèles reçoivent les mêmes images. Le total va de "
        "la livraison de l'image par le fil "
        "de la caméra au résultat de la chaîne en ligne pour cette image; le calcul va de la remise de l'image à la "
        "copie au retour de son résultat, remise comprise. Aucune image traitée n'est écartée des centiles. Les "
        "verdicts se comparent à ceux que la même chaîne rend hors ligne, à l'étape 12."),
    "en_plus": _recadrage_fils_en_plus, "rappels": _recadrage_fils_rappels,
    "en_bref": RECADRAGE_FILS_EN_BREF, "lecture_d_un": _recadrage_fils_lecture_d_un}
PLUSIEURS = {16: ETAPE_16, 17: ETAPE_17, 18: ETAPE_18, 19: ETAPE_19, 20: ETAPE_20}


def _plusieurs_lire(m, etape):
    """(protocole de l'étape, protocole que lisent les fonctions de l'étape 11, protocole de l'étape 5, synthèse des
    répétitions). La synthèse vaut None tant qu'aucune répétition n'est mesurée, ou pour un autre découpage que celui
    de la mesure."""
    protocole, etape11, etape5, _ = etape["module"].charger_protocoles()
    mesure, decoupage = protocole["mesure"], etape5["mesure"]["decoupage"]
    synthese = m.lire(f"{decoupage}/{mesure['dossier']}/{mesure['synthese']}", commun=True)
    return (protocole, etape["module"].protocole_du_flux(protocole, etape11), etape5,
            synthese if m.decoupage == decoupage else None)


def _plusieurs_provenance(etape):
    """Les fichiers d'une de ces étapes : la fiche des modèles si l'étape en exporte, puis un rapport et un détail par
    répétition, la synthèse avec la dernière."""
    protocole = etape["module"].charger_protocoles()[0]
    mesure, prevues = protocole["mesure"], protocole["repetitions"]["nombre"]
    commande = mesure["commande"].removeprefix("python ")
    fiche = [(f"{mesure['dossier']}/{mesure['modeles']}", f"{commande} exporter", False)] if etape.get("exporter") else []
    return fiche + [(", ".join(f"{mesure['dossier']}/{mesure[cle].format(numero=numero)}" for cle in ("rapport", "detail"))
                     + (f", {mesure['dossier']}/{mesure['synthese']}" if numero == prevues else ""),
                     f"{commande} mesurer", False) for numero in range(1, prevues + 1)]


def _plusieurs_les_traitements(s):
    """(la référence, {traitement lu: sa combinaison}), tels que la synthèse les met côte à côte."""
    lecture = s["lecture"]
    return (s["combinaisons"][f"{lecture['reference']}/{lecture['arrivee']}"],
            {nom: s["combinaisons"][f"{nom}/{lecture['arrivee']}"] for nom in lecture["traitements"]})


def _plusieurs_lecture_d_un(s, nom, lue, reference):
    """La lecture d'un traitement face à la référence, selon la grille fixée avant la mesure, en une phrase."""
    lecture, prevues = s["lecture"]["traitements"][nom]["lecture"], s["repetitions_prevues"]
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    if lecture == un_seul_appel.INCOMPLETE:
        return (f"**incomplète**, {sur(lue['mesurees'], prevues)} répétitions sont mesurées pour ce traitement et "
                f"{sur(reference['mesurees'], prevues)} pour la référence : la grille ne se lit pas")
    hors_ligne = "les verdicts sont ceux que la référence rend hors ligne"
    p95, p95_reference, conditions = _flux_plage(lue["total"]["p95"]), _flux_plage(reference["total"]["p95"]), lue["conditions"]
    if lecture == un_seul_appel.NON_SUIVI:
        manques = [texte.format(n=sur(prevues - conditions[condition], prevues)) for condition, texte in (
            ("aucune_image_perdue", "des images sont perdues à {n} répétitions"),
            ("memes_verdicts", "les verdicts ne sont pas ceux que la référence rend hors ligne à {n} répétitions"),
            ("avant_l_image_suivante", f"le 95e centile du total ({p95}) dépasse la période d'une caméra ({periode} ms) à "
                                       "{n} répétitions")) if conditions[condition] < prevues]
        return f"**non suivi**, {_liste(manques)}; son 95e centile du total est de {p95}, contre {p95_reference}"
    if lecture == un_seul_appel.TENU:
        return (f"**tenu**, le 95e centile du total ({p95}) reste dans le budget de {budget} ms à chacune des {prevues} "
                f"répétitions, aucune image n'est perdue et {hors_ligne}; la référence, dans les mêmes répétitions : "
                f"{p95_reference}")
    suivi = (f"aucune image n'est perdue, {hors_ligne} et ce 95e centile reste sous la période d'une caméra ({periode} ms) "
             f"à chacune des {prevues} répétitions; il dépasse le budget de {budget} ms par image à "
             f"{_appel_a_combien(prevues - conditions['budget_par_image'], prevues)}")
    if lecture == un_seul_appel.PLUS_COURT:
        return (f"**plus court, budget dépassé**, les {prevues} 95e centiles du total ({p95}) sont tous sous les {prevues} "
                f"de la référence ({p95_reference}), mesurés dans les mêmes répétitions; {suivi}")
    return (f"**pas plus court**, les {prevues} 95e centiles du total ({p95}) ne sont pas tous sous les {prevues} de la "
            f"référence ({p95_reference}), mesurés dans les mêmes répétitions et lus à "
            f"{nombre(s['lecture']['precision_ms'], 1)} ms; {suivi}")


def _plusieurs_instants(s, etape):
    """À côté, hors de la grille : les durées des instants complets (une image traitée par caméra), pour chaque
    traitement. Vide tant que la synthèse ne les porte pas."""
    reference, lus = _plusieurs_les_traitements(s)
    constat, noms = s.get("instants_complets"), etape["noms"]
    if not constat or not all(c.get("instants") for c in (reference, *lus.values())):
        return ""
    complets = {nom: c["instants"][un_seul_appel.COMPLETS] for nom, c in lus.items()}
    de_reference = reference["instants"][un_seul_appel.COMPLETS]
    if not de_reference["total"]["p95"] or not all(c["total"]["p95"] for c in complets.values()):
        return ""
    tous = [a + b for a, b in zip(de_reference["instants"], reference["instants"][un_seul_appel.INCOMPLETS]["instants"])]
    prevues = s["repetitions_prevues"]
    texte = (" À côté, hors de la grille : sur une ligne, des caméras qui filment en continu livrent chacune une image à "
             "chaque instant; dans le test, le jeu de données ne garde pas toujours les trois. Aux instants complets, ceux "
             f"dont les {constat['images_par_instant']} caméras ont une image traitée "
             f"({_flux_plage(de_reference['instants'], '')} instants sur {_flux_plage(tous, '')}), le total est de "
             f"{_flux_plage(de_reference['total']['mediane'])} à la médiane et de "
             f"{_flux_plage(de_reference['total']['p95'])} au 95e centile pour la référence.")
    for nom, c in complets.items():
        dessous = constat["plus_court"].get(nom)
        texte += (f" {noms[nom]} : {_flux_plage(c['total']['mediane'])} et {_flux_plage(c['total']['p95'])}"
                  + ("" if dessous is None else
                     f"; sur ces seules images, ses {prevues} 95e centiles "
                     + ("sont tous" if dessous else "ne sont pas tous") + f" sous les {prevues} de la référence") + ".")
    return texte + " La lecture de l'étape ne se fait pas sur ce constat."


def _jo_plusieurs(m, etape):
    """Étapes 16 à 18 : de la livraison de l'image au résultat, les trois caméras livrant ensemble, la référence puis
    chaque traitement de l'étape, et la lecture qu'en donne la grille fixée d'avance."""
    protocole, fusion, etape5, s = _plusieurs_lire(m, etape)
    if not s:
        return a_mesurer(f"{protocole['mesure']['commande']} mesurer", etape["quoi"])
    lecture, prevues, mesurees = s["lecture"], s["repetitions_prevues"], s["repetitions_mesurees"]
    reference, lus = _plusieurs_les_traitements(s)
    noms, tous = etape["noms"], {lecture["reference"]: reference, **lus}
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    texte = (f"**Vérifier.** Sur {s['materiel']}, "
             + (f"{prevues} répétitions" if mesurees == prevues else f"{prevues} répétitions prévues, {mesurees} mesurées")
             + (", toutes avec les mêmes fichiers de modèles." if s["memes_modeles"] else
                ". Les répétitions n'ont pas toutes chargé les mêmes fichiers de modèles : les comparer ne dit rien des "
                "traitements.")
             + f" Chacune rejoue les {s['passages']} passages de test comme le flux de trois caméras qui livrent au même "
               f"instant, une fois avec chaque traitement. De la livraison de l'image au résultat, budget de {budget} ms "
               f"par image, une image par caméra toutes les {periode} ms; chaque case donne la plus petite et la plus "
               "grande valeur des répétitions :\n\n")
    lignes = []
    for nom, c in tous.items():
        gras = "**" if c is not reference else ""
        lignes.append((f"{gras}{noms[nom]}{gras}", _flux_plage(c["file"]["mediane"]),
                       _flux_plage(c["calcul"]["mediane"]), _flux_plage(c["total"]["mediane"]),
                       f"{gras}{_flux_plage(c['total']['p95'])}{gras}", _flux_ecartees(c) if c["mesurees"] else "—",
                       sur(c["conditions"]["memes_verdicts"], c["mesurees"]) if c["mesurees"] else "—",
                       FLUX_LECTURES[c["lecture"]],
                       "référence" if c is reference
                       else etape.get("en_bref", PLUSIEURS_EN_BREF)[lecture["traitements"][nom]["lecture"]]))
    texte += tableau(["Traitement", "Attente dans la file, médiane", "Calcul, médiane", "Total, médiane",
                      "Total, 95e centile", "Images écartées par le tampon",
                      "Répétitions avec les verdicts de la référence hors ligne", "Selon la grille de l'étape 11",
                      "Selon la grille de cette étape"], lignes)
    texte += "\n\n" + etape["explication"] + etape["en_plus"](s)
    if all(c["mesurees"] for c in tous.values()):
        def rangs(c):
            return "; ".join(f"{FLUX_RANGS.get(rang, f'rang {rang}')}, {_flux_plage(valeurs)}"
                             for rang, valeurs in c["total_par_rang_de_service"].items())
        texte += (" Total à la médiane selon le rang de service de l'image parmi celles du même instant. "
                  + " ".join(f"{noms[nom]} : {rangs(c)}." for nom, c in tous.items()))
        par_lots = {nom: c["lots"] for nom, c in lus.items() if (c.get("lots") or {}).get("tailles")}
        for rang, (nom, lots) in enumerate(par_lots.items()):
            if rang and lots == next(iter(par_lots.values())):
                continue                                        # les mêmes lots que le premier traitement : dits une fois
            pour = ("" if len(par_lots) == 1 else
                    f" ({noms[nom][0].lower()}{noms[nom][1:]})" if any(l != lots for l in par_lots.values()) else
                    ", pour chaque export")
            texte += (f" Lots de chaque répétition{pour} : {_flux_plage(lots['nombre'], '')}, dont "
                      + _liste(f"{_flux_plage(comptes, '')} " + ("d'une seule image" if taille == "1" else f"de {taille} images")
                               for taille, comptes in sorted(lots["tailles"].items(), reverse=True)) + ".")
        texte += (" Images dont le total reste dans le budget, sur "
                  f"{_flux_plage([n for c in tous.values() for n in c['images']['traitees']], '')} traitées : "
                  + "; ".join(f"{noms[nom][0].lower()}{noms[nom][1:]}, {_flux_plage(c['images_sous_le_budget'], '')}"
                              for nom, c in tous.items())
                  + ". Total le plus long de chaque répétition : "
                  + "; ".join(f"{noms[nom][0].lower()}{noms[nom][1:]}, {_flux_plage(c['total']['max'])}"
                              for nom, c in tous.items()) + ".")
        changes = [f"{noms[nom][0].lower()}{noms[nom][1:]}, {_flux_plage(c['memes_verdicts'], '')} sur {s['passages']}"
                   for nom, c in tous.items() if c["conditions"]["memes_verdicts"] < c["mesurees"]]
        if changes:
            texte += (" Passages où le verdict du flux est celui que la référence rend hors ligne, selon la répétition : "
                      + "; ".join(changes) + ".")
    e11, e15 = s.get("etape_11"), s.get("etape_15")
    if e11:
        texte += (f" À l'étape 11, le traitement une image à la fois donnait {nombre(e11['total']['mediane']['min'], 1)} à "
                  f"{nombre(e11['total']['mediane']['max'], 1)} ms à la médiane et {nombre(e11['total']['p95']['min'], 1)} à "
                  f"{nombre(e11['total']['p95']['max'], 1)} ms au 95e centile.")
    if e15:
        texte += (" À l'étape 15, les images d'un instant données en un seul appel aux modèles exportés pour une image "
                  f"donnaient {nombre(e15['total']['mediane']['min'], 1)} à {nombre(e15['total']['mediane']['max'], 1)} ms à "
                  f"la médiane et {nombre(e15['total']['p95']['min'], 1)} à {nombre(e15['total']['p95']['max'], 1)} ms au "
                  f"95e centile, pour un calcul de {nombre(e15['calcul']['mediane']['min'], 1)} à "
                  f"{nombre(e15['calcul']['mediane']['max'], 1)} ms à la médiane.")
    texte += etape.get("rappels", lambda s: "")(s)       # ce que d'autres étapes ont publié, pour l'étape qui le rappelle
    texte += _plusieurs_instants(s, etape)
    retards = sum(sum(c["images"]["livrees_en_retard"]) for c in tous.values())
    if retards:
        texte += (f" Les fils de caméra ont livré {pluriel(retards, 'image')} plus d'une demi-période après l'instant "
                  "prévu, sur l'ensemble des exécutions : le rejeu lui-même a pris du retard à ces moments-là.")
    else:
        texte += " Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près."
    echecs = [f"{noms[nom][0].lower()}{noms[nom][1:]} ({pluriel(c['echecs'], 'échec')})"
              for nom, c in tous.items() if c["echecs"]]
    if echecs:
        texte += f" Exécutions qui ont échoué, publiées avec leur échec : {_liste(echecs)}."
    etat = s.get("etat_de_la_machine")
    if etat:
        texte += (" Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : "
                  f"{_flux_plage(list(etat['processeur_occupe_pct'].values()), ' %')}. Mémoire disponible : "
                  f"{_flux_plage(list(etat['memoire_disponible_pct'].values()), ' %')}. Processus : "
                  f"{_flux_plage(list(etat['processus'].values()), '')}.")
    dates = [r for r in s["meta"]["repetitions"].values() if r.get("date") and r.get("fin")]
    if dates:
        texte += f" Répétitions mesurées du {dates[0]['date']} au {dates[-1]['fin']}."
    return (texte + f" Lecture, selon la grille fixée avant la mesure : **{etape['libelles'][lecture['etape']]}**. "
            + " ".join(f"{noms[nom]} : {etape.get('lecture_d_un', _plusieurs_lecture_d_un)(s, nom, lue, reference)}."
                       for nom, lue in lus.items()))


def _jo_lot_exporte(m):
    return _jo_plusieurs(m, ETAPE_16)


def _jo_copies_du_moteur(m):
    return _jo_plusieurs(m, ETAPE_17)


def _jo_copies_a_320(m):
    return _jo_plusieurs(m, ETAPE_18)


def _jo_parts_du_calcul(m):
    return _jo_plusieurs(m, ETAPE_19)


def _jo_recadrage_fils(m):
    return _jo_plusieurs(m, ETAPE_20)


# ------------------------------------------------------------------ étape 21 : le traitement proposé dans les plis
LIBELLES_TRAITEMENT_PLIS = {traitement_plis.CONFIRME_TENU: "traitement confirmé dans les plis, budget tenu",
                            traitement_plis.CONFIRME_DEPASSE: "traitement confirmé dans les plis, budget dépassé",
                            traitement_plis.NON_CONFIRME: "traitement non confirmé dans les plis",
                            traitement_plis.INCOMPLETE: "lecture incomplète"}
TRAITEMENT_PLIS_EN_BREF = {traitement_plis.CONFIRME_TENU: "confirmé, budget tenu",
                           traitement_plis.CONFIRME_DEPASSE: "confirmé, budget dépassé",
                           traitement_plis.NON_CONFIRME: "non confirmé", traitement_plis.INCOMPLETE: "incomplète"}
QUOI_TRAITEMENT_PLIS = ("la latence de la livraison de l'image au résultat et les verdicts, les trois caméras livrant "
                        "ensemble, quand le traitement proposé est rejoué dans les 4 plis officiels avec les modèles de "
                        "chaque pli")
QUOI_TRAITEMENT_PLIS_EN_BREF = ("la latence de la livraison au résultat et les verdicts du traitement proposé, dans les 4 "
                                "plis officiels")
TITRE_REFERENCE_PLIS, TITRE_TRAITEMENT_PLIS = "La chaîne publiée, une seule copie", "Le traitement proposé, une copie par caméra"


def _traitement_plis_lire(m):
    """(protocole de l'étape 21, protocole de l'étape 5, synthèse des plis). La synthèse vaut None tant qu'aucune
    répétition n'est mesurée."""
    protocole, _, etape5, _ = traitement_plis.charger_protocoles()
    mesure = protocole["mesure"]
    return protocole, etape5, m.lire(f"{mesure['dossier']}/{mesure['synthese']}", commun=True)


def _traitement_plis_provenance():
    """Les fichiers de l'étape 21 du journal : dans chaque pli, un rapport et un détail par répétition; la synthèse
    des plis réunis avec la dernière."""
    protocole = traitement_plis.charger_protocoles()[0]
    mesure, prevues = protocole["mesure"], protocole["repetitions"]["nombre"]
    commande, plis = f"{mesure['commande'].removeprefix('python ')} mesurer", list(traitement_plis.plis(protocole))
    lignes = []
    for pli in plis:
        for numero in range(1, prevues + 1):
            noms = [f"{pli}/{mesure['dossier']}/{mesure[cle].format(numero=numero)}" for cle in ("rapport", "detail")]
            if (pli, numero) == (plis[-1], prevues):
                noms.append(f"{mesure['dossier']}/{mesure['synthese']}")
            lignes.append((", resultats/".join(noms), commande, True))
    return lignes


def _traitement_plis_les_deux(s, pli):
    """(la chaîne publiée, le traitement proposé), tels que la synthèse les met côte à côte dans un pli."""
    lecture = s["lecture"]
    return tuple(s["plis"][pli]["combinaisons"][f"{lecture[cle]}/{lecture['arrivee']}"] for cle in ("reference", "traitement"))


def _traitement_plis_bornes(valeurs):
    """« 14,8 à 15,3 ms », pour un chiffre que la synthèse garde par sa plus petite et sa plus grande valeur."""
    return _flux_plage([valeurs["min"], valeurs["max"]])


def _traitement_plis_lecture(s):
    """La lecture de l'étape 21 selon la grille fixée dans configs/traitement_dans_les_plis.toml, en une phrase : ce
    qui est vrai dans chacun des plis quand le traitement est confirmé, et sinon les plis où il ne l'est pas, avec ce
    qui y manque."""
    lecture, prevus, prevues = s["lecture"], s["plis_prevus"], s["repetitions_prevues"]
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    etape = lecture["etape"]
    if etape == traitement_plis.INCOMPLETE:
        manques = []
        for pli in prevus:
            if pli not in s["plis"]:
                manques.append(f"{_po_pli(pli)}, aucune répétition")
            elif lecture["plis"][pli] == traitement_plis.INCOMPLETE:
                reference, lu = _traitement_plis_les_deux(s, pli)
                manques.append(f"{_po_pli(pli)}, {sur(lu['mesurees'], prevues)} répétitions mesurées pour le traitement "
                               f"proposé et {sur(reference['mesurees'], prevues)} pour la chaîne publiée")
        return "des répétitions manquent (" + "; ".join(manques) + ") : la grille ne se lit pas"
    hors_ligne = "chaque passage reçoit le verdict que sa chaîne rend hors ligne dans le pli"
    if etape == traitement_plis.NON_CONFIRME:
        pas = []
        for pli in prevus:
            if lecture["plis"][pli] != traitement_plis.NON_CONFIRME:
                continue
            reference, lu = _traitement_plis_les_deux(s, pli)
            conditions = lu["conditions"]
            raisons = [texte.format(n=sur(prevues - conditions[condition], prevues)) for condition, texte in (
                ("aucune_image_perdue", "des images sont perdues à {n} répétitions"),
                ("memes_verdicts", "des passages ne reçoivent pas le verdict que la chaîne rend hors ligne à {n} répétitions"),
                ("avant_l_image_suivante", f"le 95e centile du total dépasse la période d'une caméra ({periode} ms) à "
                                           "{n} répétitions")) if conditions[condition] < prevues]
            if not s["plis"][pli]["lecture"]["plus_court"]:
                raisons.append(f"les {prevues} 95e centiles du total ({_flux_plage(lu['total']['p95'])}) ne sont pas tous "
                               f"sous les {prevues} de la chaîne publiée ({_flux_plage(reference['total']['p95'])}), lus à "
                               f"{nombre(lecture['precision_ms'], 1)} ms")
            pas.append(f"{_po_pli(pli)}, {_liste(raisons)}")
        return ("le traitement proposé n'est pas confirmé dans " + pluriel(len(pas), "pli") + f" sur {len(prevus)} : "
                + "; ".join(pas))
    debut = (f"dans chacun des {len(prevus)} plis, les {prevues} 95e centiles du total du traitement proposé sont tous sous "
             f"les {prevues} de la chaîne publiée, mesurés dans les mêmes répétitions; aucune image n'est perdue, {hors_ligne}")
    if etape == traitement_plis.CONFIRME_TENU:
        return debut + f", et ce 95e centile reste dans le budget de {budget} ms par image à chaque répétition"
    depasse = []
    for pli in prevus:
        _, lu = _traitement_plis_les_deux(s, pli)
        manquees = prevues - lu["conditions"]["budget_par_image"]
        if manquees:
            depasse.append(f"{_po_pli(pli)}, à {_appel_a_combien(manquees, prevues)}")
    return (debut + f", et ce 95e centile reste sous la période d'une caméra ({periode} ms); il dépasse le budget de "
            f"{budget} ms par image dans " + pluriel(len(depasse), "pli") + f" sur {len(prevus)} : " + "; ".join(depasse))


def _jo_traitement_plis(m):
    """Étape 21 : dans les 4 plis officiels, de la livraison de l'image au résultat, les trois caméras livrant
    ensemble, la chaîne publiée puis le traitement proposé, et la lecture qu'en donne la grille fixée d'avance."""
    protocole, etape5, s = _traitement_plis_lire(m)
    if not s:
        return a_mesurer(f"{protocole['mesure']['commande']} mesurer", QUOI_TRAITEMENT_PLIS)
    lecture, prevus, prevues = s["lecture"], s["plis_prevus"], s["repetitions_prevues"]
    mesures = [pli for pli in prevus if pli in s["plis"]]
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    titres = {lecture["reference"]: TITRE_REFERENCE_PLIS, lecture["traitement"]: TITRE_TRAITEMENT_PLIS}
    passages = _liste(str(s["plis"][pli]["passages"]) for pli in mesures)
    memes = all(s["plis"][pli]["memes_modeles"] for pli in mesures)
    completes = all(s["plis"][pli]["repetitions_mesurees"] == prevues for pli in mesures) and len(mesures) == len(prevus)
    texte = (f"**Vérifier.** Sur {s['materiel']}, dans les {len(prevus)} plis officiels, "
             + (f"{prevues} répétitions par pli" if completes else
                f"{prevues} répétitions prévues par pli, "
                + _liste(str(s["plis"][pli]["repetitions_mesurees"]) if pli in s["plis"] else "aucune" for pli in prevus)
                + " mesurées")
             + (", toutes avec les mêmes fichiers de modèles dans un même pli." if memes else
                ". Dans un pli au moins, les répétitions n'ont pas toutes chargé les mêmes fichiers de modèles : les "
                "comparer ne dit rien des traitements.")
             + f" Chacune rejoue les passages de test de son pli ({passages}) comme le flux de trois caméras qui livrent "
               "au même instant, une fois avec la chaîne publiée et une fois avec le traitement proposé, avec les modèles "
               f"du pli. De la livraison de l'image au résultat, budget de {budget} ms par image, une image par caméra "
               f"toutes les {periode} ms; chaque case donne la plus petite et la plus grande valeur des répétitions :\n\n")
    lignes = []
    for pli in mesures:
        reference, lu = _traitement_plis_les_deux(s, pli)
        for c in (reference, lu):
            gras = "**" if c is lu else ""
            attendus = s["plis"][pli]["passages"] * c["mesurees"]
            lignes.append((_po_pli(pli), f"{gras}{titres[c['traitement']]}{gras}", _flux_plage(c["calcul"]["mediane"]),
                           _flux_plage(c["total"]["mediane"]), f"{gras}{_flux_plage(c['total']['p95'])}{gras}",
                           _flux_ecartees(c) if c["mesurees"] else "—",
                           sur(sum(c["memes_verdicts"]), attendus) if c["mesurees"] else "—",
                           FLUX_LECTURES[c["lecture"]],
                           "référence" if c is reference else TRAITEMENT_PLIS_EN_BREF[lecture["plis"][pli]]))
    for nom, e in s["ensemble"].items():
        gras = "**" if nom == lecture["traitement"] else ""
        lignes.append((f"les {len(mesures)} plis", f"{gras}{titres[nom]}{gras}", _traitement_plis_bornes(e["calcul"]["mediane"]),
                       _traitement_plis_bornes(e["total"]["mediane"]), f"{gras}{_traitement_plis_bornes(e['total']['p95'])}{gras}",
                       "aucune" if not e["images_ecartees"] else nombre(e["images_ecartees"]),
                       sur(e["memes_verdicts"], e["passages"]), "—",
                       "référence" if nom == lecture["reference"] else f"**{TRAITEMENT_PLIS_EN_BREF[lecture['etape']]}**"))
    texte += tableau(["Pli", "Traitement", "Calcul, médiane", "Total, médiane", "Total, 95e centile",
                      "Images écartées par le tampon", "Passages au verdict attendu", "Selon la grille de l'étape 11",
                      "Selon la grille de cette étape"], lignes)
    texte += ("\n\nDans chaque pli, les deux traitements chargent les modèles du pli, exportés à l'étape 13, et rejouent "
              "ses passages de test. La chaîne publiée, la référence : une seule copie des deux modèles, les deux étapes à "
              "640 px, le recadrage calculé sur un fil, une image à la fois. Le traitement proposé, celui que l'étape 20 "
              "a lu : une copie des deux modèles par caméra dans trois processus, l'étape 1 à 320 px, le recadrage "
              "calculé sur plusieurs fils. Dans les deux cas, le rejeu décode l'image suivante une demi-période après la "
              "livraison. Le total va de la livraison de l'image par le fil de la caméra au résultat de la chaîne en "
              "ligne pour cette image; le calcul va de la remise de l'image à la copie au retour de son résultat. Aucune "
              "image traitée n'est écartée des centiles. Le verdict attendu d'un passage est celui que la même chaîne "
              "rend hors ligne dans ce pli, avec le seuil qu'elle choisit sur la validation du pli : seuils et verdicts "
              "sont recalculés à partir des détections que l'étape 13 a publiées. Les passages au verdict attendu se "
              "comptent sur toutes les répétitions. La dernière colonne lit le traitement proposé dans chaque pli, puis "
              "sur les plis réunis.")
    e_reference, e_lu = (s["ensemble"].get(lecture[cle]) or {} for cle in ("reference", "traitement"))
    if e_reference.get("instants_complets") and e_lu.get("instants_complets") and e_reference.get("parts") and e_lu.get("parts"):
        cameras = protocole["instants_complets"]["images"]
        texte += (f" À côté, hors de la grille, sur les images des instants complets, ceux dont les {cameras} caméras ont une "
                  "image traitée : le total au 95e centile est de "
                  f"{_traitement_plis_bornes(e_reference['instants_complets']['total']['p95'])} pour la chaîne publiée et de "
                  f"{_traitement_plis_bornes(e_lu['instants_complets']['total']['p95'])} pour le traitement proposé; le "
                  f"calcul d'une image, à la médiane, de {_traitement_plis_bornes(e_reference['parts'][traitement_plis.CALCUL])} "
                  f"puis de {_traitement_plis_bornes(e_lu['parts'][traitement_plis.CALCUL])}; le recadrage, de "
                  f"{_traitement_plis_bornes(e_reference['parts'][traitement_plis.RECADRAGE])} puis de "
                  f"{_traitement_plis_bornes(e_lu['parts'][traitement_plis.RECADRAGE])}. La lecture de l'étape ne se fait "
                  "pas sur ces chiffres.")
    deux = [_traitement_plis_les_deux(s, pli) for pli in mesures]
    if deux and all(c.get("livraisons") and c["livraisons"]["decodage"]["mediane"] for paire in deux for c in paire):
        def livraison(rang, duree, chiffre):
            return _flux_plage([valeur for paire in deux for valeur in paire[rang]["livraisons"][duree][chiffre]])
        texte += (f" Le rejeu décode une image en {livraison(0, 'decodage', 'mediane')} à la médiane avec la chaîne "
                  f"publiée, en {livraison(1, 'decodage', 'mediane')} avec le traitement proposé. Retard d'une livraison "
                  f"sur l'instant prévu, au 95e centile : {livraison(0, 'retard', 'p95')}, puis "
                  f"{livraison(1, 'retard', 'p95')}.")
    e13, e20 = s.get("etape_13"), s.get("etape_20")
    if e13:
        texte += (f" À l'étape 13, hors ligne et à côté de sa grille, la chaîne dont l'étape 1 passe à 320 px rendait dans les "
                  f"{e13['plis']} plis le verdict de la chaîne à 640 px pour {sur(e13['verdicts_identiques'], e13['passages'])} "
                  "passages.")
    if e20:
        texte += (" À l'étape 20, sur les passages de test du découpage principal, le traitement proposé donnait "
                  f"{_traitement_plis_bornes(e20['total']['p95'])} au 95e centile du total et "
                  f"{_traitement_plis_bornes(e20['total']['mediane'])} à la médiane.")
    retards = sum(e["images_livrees_en_retard"] for e in s["ensemble"].values())
    if retards:
        texte += (f" Les fils de caméra ont livré {pluriel(retards, 'image')} plus d'une demi-période après l'instant "
                  "prévu, sur l'ensemble des exécutions : le rejeu lui-même a pris du retard à ces moments-là.")
    else:
        texte += " Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près."
    echecs = [f"{_po_pli(pli)}, {titres[c['traitement']][0].lower()}{titres[c['traitement']][1:]} ({pluriel(c['echecs'], 'échec')})"
              for pli, paire in zip(mesures, deux) for c in paire if c["echecs"]]
    if echecs:
        texte += f" Exécutions qui ont échoué, publiées avec leur échec : {'; '.join(echecs)}."
    etats = [s["plis"][pli]["etat_de_la_machine"] for pli in mesures if s["plis"][pli].get("etat_de_la_machine")]
    if etats:
        def etat(cle, unite):
            return _flux_plage([valeur for e in etats for valeur in e[cle].values()], unite)
        texte += (" Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : "
                  f"{etat('processeur_occupe_pct', ' %')}. Mémoire disponible : {etat('memoire_disponible_pct', ' %')}. "
                  f"Processus : {etat('processus', '')}.")
    dates = [r for pli in mesures for r in s["meta"]["repetitions"][pli].values() if r.get("date") and r.get("fin")]
    if dates:
        texte += f" Répétitions mesurées du {dates[0]['date']} au {dates[-1]['fin']}."
    return (texte + f" Lecture, selon la grille fixée avant la mesure, sur les {len(prevus)} plis réunis : "
            f"**{LIBELLES_TRAITEMENT_PLIS[lecture['etape']]}**. {_traitement_plis_lecture(s)[0].upper()}"
            f"{_traitement_plis_lecture(s)[1:]}.")


# ------------------------------------------------------------------ étape 22 : l'adoption du traitement
LIBELLES_TRAITEMENT_ADOPTE = {traitement_adopte.ADOPTE: "traitement adopté",
                              traitement_adopte.NON_ADOPTE: "traitement non adopté",
                              traitement_adopte.INCOMPLETE: "lecture incomplète"}
QUOI_TRAITEMENT_ADOPTE = ("la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, avec le "
                          "rejeu fixé, pour le point de départ, pour la chaîne publiée avec Core ML et pour le traitement, "
                          "puis l'inspection en direct lancée avec le traitement")
QUOI_TRAITEMENT_ADOPTE_EN_BREF = ("la latence de la livraison au résultat avec le rejeu fixé, pour le traitement et ses "
                                  "deux références, puis l'inspection en direct lancée avec le traitement")
# dans l'ordre du protocole : le point de départ, la chaîne publiée avec Core ML, le traitement
TITRES_TRAITEMENT_ADOPTE = ("Le point de départ, PyTorch par lots", "La chaîne publiée avec Core ML, une seule copie",
                            "Le traitement, une copie par caméra")


def _traitement_adopte_manques_du_controle(s):
    """Ce qui manque à l'inspection en direct lancée avec le traitement, condition par condition, avec son chiffre."""
    controle = s["controle"]
    images, passages = controle["images"], controle["passages"]
    textes = {
        "une_piece_par_passage": f"ne rend pas une pièce par passage ({pluriel(controle['pieces'], 'pièce')} pour {passages})",
        "memes_verdicts": ("ne rend pas le verdict attendu pour chaque passage "
                           f"({sur(controle['memes_verdicts'], passages)})"),
        "aucune_image_perdue": f"perd {pluriel(images['ecartees_tampon_plein'], 'image')}",
        "budget_par_image": (f"dépasse le budget de {nombre(s['budget_ms_par_image'], 1)} ms au 95e centile de sa latence "
                             f"({nombre((controle['latence_ms'] or {}).get('p95'), 1)} ms)")}
    return [texte for condition, texte in textes.items() if not controle["conditions"][condition]]


def _traitement_adopte_lire(m):
    """(protocole de l'étape 22, protocole de l'étape 5, synthèse des répétitions et du contrôle). La synthèse vaut
    None tant qu'aucune répétition n'est mesurée, ou pour un autre découpage que celui de la mesure."""
    protocole, _, etape5, _ = traitement_adopte.charger_protocoles()
    mesure, decoupage = protocole["mesure"], etape5["mesure"]["decoupage"]
    synthese = m.lire(f"{decoupage}/{mesure['dossier']}/{mesure['synthese']}", commun=True)
    return protocole, etape5, synthese if m.decoupage == decoupage else None


def _traitement_adopte_provenance():
    """Les fichiers de l'étape 22 du journal : un rapport et un détail par répétition, la synthèse avec la dernière;
    puis le rapport et le détail du contrôle, que la commande d'inspection en direct écrit."""
    protocole = traitement_adopte.charger_protocoles()[0]
    mesure, prevues, controle = protocole["mesure"], protocole["repetitions"]["nombre"], protocole["commande"]
    commande = mesure["commande"].removeprefix("python ")
    return [*((", ".join(f"{mesure['dossier']}/{mesure[cle].format(numero=numero)}" for cle in ("rapport", "detail"))
               + (f", {mesure['dossier']}/{mesure['synthese']}" if numero == prevues else ""), f"{commande} mesurer", False)
              for numero in range(1, prevues + 1)),
            (", ".join(f"{mesure['dossier']}/{controle[cle]}" for cle in ("rapport", "detail")),
             f"{controle['script']} {controle['option']}", False)]


def _traitement_adopte_les_trois(s):
    """(le point de départ, la chaîne publiée avec Core ML, le traitement), tels que la synthèse les met côte à côte."""
    lecture = s["lecture"]
    return tuple(s["combinaisons"][f"{nom}/{lecture['arrivee']}"] for nom in (*lecture["references"], lecture["traitement"]))


def _traitement_adopte_manques(s):
    """Ce qui manque au traitement pour être adopté, condition par condition, dans l'ordre de la grille."""
    lecture, prevues = s["lecture"], s["repetitions_prevues"]
    depart, publiee, lu = _traitement_adopte_les_trois(s)
    budget, periode, p95 = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1), _flux_plage(lu["total"]["p95"])

    def repetitions_sans(condition):
        return f"à {sur(prevues - lu['conditions'][condition], prevues)} répétitions"
    textes = {
        "aucune_image_perdue": lambda: f"des images sont perdues {repetitions_sans('aucune_image_perdue')}",
        "memes_verdicts": lambda: ("les passages ne reçoivent pas tous le verdict attendu "
                                   f"{repetitions_sans('memes_verdicts')}"),
        "avant_l_image_suivante": lambda: (f"le 95e centile du total ({p95}) dépasse la période d'une caméra ({periode} ms) "
                                           f"{repetitions_sans('avant_l_image_suivante')}"),
        "budget_par_image": lambda: (f"le 95e centile du total ({p95}) dépasse le budget de {budget} ms "
                                     f"{repetitions_sans('budget_par_image')}"),
        traitement_adopte.PLUS_COURT: lambda: (
            f"les {prevues} 95e centiles du total ({p95}) ne sont pas tous sous les {prevues} "
            + _liste([f"{quoi} ({_flux_plage(c['total']['p95'])})" for nom, quoi, c in (
                (lecture["references"][0], "du point de départ", depart),
                (lecture["references"][1], "de la chaîne publiée avec une seule copie", publiee))
                if not lecture[traitement_adopte.PLUS_COURT][nom]])
            + f", lus à {nombre(lecture['precision_ms'], 1)} ms"),
        traitement_adopte.LA_COMMANDE: lambda: (
            "l'inspection en direct lancée avec le traitement " + _liste(_traitement_adopte_manques_du_controle(s)))}
    return [textes[condition]() for condition in lecture["manque"]]


def _traitement_adopte_lecture(s):
    """La lecture de l'étape 22 selon la grille fixée dans configs/traitement_adopte.toml, en une phrase : ce que le
    traitement tient, ou la condition qui manque."""
    lecture, prevues, passages = s["lecture"], s["repetitions_prevues"], s["passages"]
    depart, publiee, lu = _traitement_adopte_les_trois(s)
    budget, controle = nombre(s["budget_ms_par_image"], 1), s.get("controle")
    libelle = f"**{LIBELLES_TRAITEMENT_ADOPTE[lecture['etape']]}**"
    if lecture["etape"] == traitement_adopte.INCOMPLETE:
        return (f"{libelle}. Le point de départ est mesuré à {sur(depart['mesurees'], prevues)} répétitions, la chaîne "
                f"publiée avec Core ML à {sur(publiee['mesurees'], prevues)}, le traitement à {sur(lu['mesurees'], prevues)}, "
                "et le contrôle de la commande " + ("est fait" if controle else "n'est pas allé au bout")
                + " : la grille ne se lit pas")
    if lecture["etape"] == traitement_adopte.NON_ADOPTE:
        return (f"{libelle}. Il manque à la grille : {'; '.join(_traitement_adopte_manques(s))}. Le traitement reste "
                "proposé, et le tableau ne change pas")
    return (f"{libelle}. À chacune des {prevues} répétitions, le traitement ne perd aucune image, rend le verdict attendu "
            f"pour chacun des {passages} passages et garde le 95e centile du total ({_flux_plage(lu['total']['p95'])}) dans "
            f"le budget de {budget} ms; ses {prevues} valeurs sont toutes sous celles du point de départ "
            f"({_flux_plage(depart['total']['p95'])}) et sous celles de la chaîne publiée avec une seule copie "
            f"({_flux_plage(publiee['total']['p95'])}); et l'inspection en direct lancée avec lui rend une pièce par passage "
            f"avec le verdict attendu, sans perdre d'image, pour une latence de {nombre(controle['latence_ms']['p95'], 1)} ms "
            "au 95e centile")


def _traitement_adopte_controle(s):
    """Le contrôle de la commande, en une phrase : ce que l'inspection en direct a rendu avec le traitement."""
    controle = s.get("controle")
    if not controle:
        return (" Le contrôle de la commande n'est pas allé au bout : l'inspection en direct lancée avec le traitement n'a "
                "pas écrit de rapport.")
    images, latence, calcul = controle["images"], controle["latence_ms"] or {}, controle["calcul_ms"] or {}
    perdues = images["ecartees_tampon_plein"]
    return (f" Le contrôle de la commande, `{controle['commande']}`, lancée une fois, le {controle['date']} : "
            f"{pluriel(controle['pieces'], 'pièce rendue', 'pièces rendues')} pour {pluriel(controle['passages'], 'passage')}, "
            f"{sur(controle['memes_verdicts'], controle['passages'])} au verdict attendu; {nombre(images['traitees'])} images "
            f"traitées sur {nombre(images['livrees'])} livrées, "
            + ("aucune écartée par un tampon" if not perdues else f"{nombre(perdues)} écartées par un tampon")
            + f"; latence de {nombre(latence['mediane'], 1)} ms à la médiane et de {nombre(latence['p95'], 1)} ms au 95e "
              f"centile, pour un calcul de {nombre(calcul['mediane'], 1)} ms à la médiane. Selon la grille : "
            + ("**tenu**." if controle["tenu"] else "**non tenu**."))


def _jo_traitement_adopte(m):
    """Étape 22 : avec le rejeu fixé, de la livraison de l'image au résultat, les trois caméras livrant ensemble, le
    point de départ, la chaîne publiée avec Core ML et le traitement; le contrôle de la commande d'inspection en
    direct; et la lecture qu'en donne la grille fixée d'avance."""
    protocole, etape5, s = _traitement_adopte_lire(m)
    if not s:
        return a_mesurer(f"{protocole['mesure']['commande']} mesurer", QUOI_TRAITEMENT_ADOPTE)
    lecture, prevues, mesurees = s["lecture"], s["repetitions_prevues"], s["repetitions_mesurees"]
    trois = _traitement_adopte_les_trois(s)
    depart, publiee, lu = trois
    budget, periode = nombre(s["budget_ms_par_image"], 1), nombre(s["periode_ms"], 1)
    texte = (f"**Vérifier.** Sur {s['materiel']} pour Core ML et sur {s['materiel_de_la_reference']} pour les poids "
             "PyTorch, "
             + (f"{prevues} répétitions" if mesurees == prevues else f"{prevues} répétitions prévues, {mesurees} mesurées")
             + (", toutes avec les mêmes fichiers de modèles." if s["memes_modeles"] else
                ". Les répétitions n'ont pas toutes chargé les mêmes fichiers de modèles : les comparer ne dit rien des "
                "traitements.")
             + f" Chacune rejoue les {s['passages']} passages de test comme le flux de trois caméras qui livrent au même "
               "instant, de trois façons, toutes avec le rejeu fixé : le fil de chaque caméra décode l'image suivante une "
               f"demi-période après la livraison. De la livraison de l'image au résultat, budget de {budget} ms par image, "
               f"une image par caméra toutes les {periode} ms; chaque case donne la plus petite et la plus grande valeur "
               "des répétitions :\n\n")
    lignes = []
    for titre, c in zip(TITRES_TRAITEMENT_ADOPTE, trois):
        gras = "**" if c is lu else ""
        lignes.append((f"{gras}{titre}{gras}", _flux_plage(c["file"]["mediane"]), _flux_plage(c["calcul"]["mediane"]),
                       _flux_plage(c["total"]["mediane"]), f"{gras}{_flux_plage(c['total']['p95'])}{gras}",
                       _flux_ecartees(c) if c["mesurees"] else "—",
                       sur(sum(c["memes_verdicts"]), s["passages"] * c["mesurees"]) if c["mesurees"] else "—",
                       FLUX_LECTURES[c["lecture"]]))
    texte += tableau(["Traitement", "Attente, médiane", "Calcul, médiane", "Total, médiane", "Total, 95e centile",
                      "Images écartées par le tampon", "Passages au verdict attendu", "Selon la grille de l'étape 11"],
                     lignes)
    texte += ("\n\nLe point de départ : l'inspection en direct telle que l'étape 0 l'a publiée, les poids PyTorch sur le GPU "
              f"Apple, les deux étapes à 640 px, par lots de {depart['lot_max']} images au plus; son calcul est celui d'un "
              "lot. La chaîne publiée avec Core ML : une seule copie des deux modèles, les deux étapes à 640 px, le "
              "recadrage calculé sur un fil, une image à la fois. Le traitement, celui que les étapes 20 et 21 ont lu : une "
              "copie des deux modèles par caméra dans trois processus, l'étape 1 à 320 px, le recadrage calculé sur "
              "plusieurs fils. Le total va de la livraison de l'image par le fil de la caméra au résultat de la chaîne en "
              "ligne pour cette image. Aucune image traitée n'est écartée des centiles. Le verdict attendu d'un passage "
              "est celui que le même moteur rend hors ligne, avec le seuil qu'il a choisi sur la validation : ceux de "
              "l'étape 10 pour les deux références, ceux de l'étape 12 pour la chaîne du traitement. Les passages au "
              "verdict attendu se comptent sur toutes les répétitions. La grille de cette étape ne lit que le traitement; "
              "les deux références y servent à dire s'il est plus court, et la dernière colonne les lit à côté, selon la "
              "grille de l'étape 11.")
    texte += _traitement_adopte_controle(s)
    complets = s.get("instants_complets") or {}
    if all(nom in complets for nom in (*lecture["references"], lecture["traitement"])) and publiee.get("parts") and lu.get("parts"):
        cameras = protocole["instants_complets"]["images"]

        def complet(nom):
            return _flux_plage(complets[nom]["total"]["p95"])
        texte += (f" À côté, hors de la grille, sur les images des instants complets, ceux dont les {cameras} caméras ont une "
                  f"image traitée : le total au 95e centile est de {complet(lecture['references'][0])} pour le point de "
                  f"départ, de {complet(lecture['references'][1])} pour la chaîne publiée avec Core ML et de "
                  f"{complet(lecture['traitement'])} pour le traitement; le calcul d'une image, à la médiane, de "
                  f"{_flux_plage(publiee['parts'][traitement_plis.CALCUL])} avec la chaîne publiée puis de "
                  f"{_flux_plage(lu['parts'][traitement_plis.CALCUL])} avec le traitement; le recadrage, de "
                  f"{_flux_plage(publiee['parts'][traitement_plis.RECADRAGE])} puis de "
                  f"{_flux_plage(lu['parts'][traitement_plis.RECADRAGE])}. La lecture de l'étape ne se fait pas sur ces "
                  "chiffres.")
    if all(c.get("livraisons") and c["livraisons"]["decodage"]["mediane"] for c in (publiee, lu)):
        texte += (f" Le rejeu décode une image en {_flux_plage(publiee['livraisons']['decodage']['mediane'])} à la médiane "
                  f"avec la chaîne publiée, en {_flux_plage(lu['livraisons']['decodage']['mediane'])} avec le traitement. "
                  "Retard d'une livraison sur l'instant prévu, au 95e centile : "
                  f"{_flux_plage(publiee['livraisons']['retard']['p95'])}, puis {_flux_plage(lu['livraisons']['retard']['p95'])}.")
    e0, e11, e20, e21 = (s.get(cle) for cle in ("etape_0", "etape_11", "etape_20", "etape_21"))

    def bornes(valeurs):
        return _flux_plage([valeurs["min"], valeurs["max"]])
    if e0:
        texte += (f" Ce que les mesures publiées donnaient, rappelé sans être réécrit. L'inspection en direct de l'étape 0 "
                  f"(PyTorch, par lots de {e0['lot_max']} images au plus) : {nombre(e0['mediane'], 1)} ms à la médiane et "
                  f"{nombre(e0['p95'], 1)} ms au 95e centile.")
    if e11:
        r_depart, r_publiee = (e11[nom] for nom in lecture["references"])
        texte += (" À l'étape 11, avec le rejeu qui décodait l'image suivante pendant le calcul, mesurés un autre jour : "
                  f"{bornes(r_depart['total']['mediane'])} à la médiane et {bornes(r_depart['total']['p95'])} au 95e centile "
                  f"pour le point de départ, {bornes(r_publiee['total']['mediane'])} et {bornes(r_publiee['total']['p95'])} "
                  "pour la chaîne publiée avec Core ML.")
    if e20:
        texte += (f" À l'étape 20, le traitement donnait {bornes(e20['total']['mediane'])} à la médiane et "
                  f"{bornes(e20['total']['p95'])} au 95e centile.")
    if e21:
        texte += (f" À l'étape 21, dans les {e21['plis']} plis officiels, son 95e centile allait de "
                  f"{bornes(e21['total'][lecture['traitement']]['p95'])}.")
    retards = sum(sum(c["images"]["livrees_en_retard"]) for c in trois)
    if retards:
        texte += (f" Les fils de caméra ont livré {pluriel(retards, 'image')} plus d'une demi-période après l'instant "
                  "prévu, sur l'ensemble des exécutions : le rejeu lui-même a pris du retard à ces moments-là.")
    else:
        texte += " Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près."
    echecs = [f"{titre[0].lower()}{titre[1:]} ({pluriel(c['echecs'], 'échec')})"
              for titre, c in zip(TITRES_TRAITEMENT_ADOPTE, trois) if c["echecs"]]
    if echecs:
        texte += f" Exécutions qui ont échoué, publiées avec leur échec : {'; '.join(echecs)}."
    etat = s.get("etat_de_la_machine")
    if etat:
        texte += (" Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : "
                  f"{_flux_plage(list(etat['processeur_occupe_pct'].values()), ' %')}. Mémoire disponible : "
                  f"{_flux_plage(list(etat['memoire_disponible_pct'].values()), ' %')}. Processus : "
                  f"{_flux_plage(list(etat['processus'].values()), '')}.")
    dates = [r for r in s["meta"]["repetitions"].values() if r.get("date") and r.get("fin")]
    if dates:
        texte += f" Répétitions mesurées du {dates[0]['date']} au {dates[-1]['fin']}."
    return texte + f" Lecture, selon la grille fixée avant la mesure : {_traitement_adopte_lecture(s)}."


def _traitement_adopte_retenu(m):
    """La synthèse de l'étape 22 quand sa grille lit « adopté » pour le découpage de la page; sinon None : le tableau
    du journal et le résumé du README ne changent que dans ce cas (configs/traitement_adopte.toml, point 14)."""
    _, _, s = _traitement_adopte_lire(m)
    return s if s and s["lecture"]["etape"] == traitement_adopte.ADOPTE else None


def _jo_traitement_adopte_ligne(m):
    """Ce que l'étape 22 fait de la ligne des trois caméras ensemble quand sa grille lit « adopté » : à côté du point
    de départ, qui reste celui de l'étape 0, ce qu'il donne avec le rejeu fixé; dans « Aujourd'hui », le traitement,
    la chaîne publiée rejouée dans les mêmes répétitions et l'inspection en direct lancée avec le traitement. None pour
    toute autre lecture : la ligne ne change pas."""
    s = _traitement_adopte_retenu(m)
    if not s:
        return None
    protocole = traitement_adopte.charger_protocoles()[0]
    depart, publiee, lu = _traitement_adopte_les_trois(s)
    etape, latence = protocole["mesure"]["etape_du_journal"], s["controle"]["latence_ms"]
    perdues = sum(lu["images"]["ecartees_tampon_plein"])
    return {"au_depart": (f"avec le rejeu fixé à l'étape {etape}, {_flux_plage(depart['total']['mediane'])} à la médiane "
                          f"et {_flux_plage(depart['total']['p95'])} au 95e centile"),
            "aujourd_hui": (
                f"**{FLUX_EN_BREF[flux_cameras.TENU]}**, avec le traitement adopté à l'étape {etape}, sur {s['materiel']} : "
                f"{_variante('coreml', lu['moteur'].removesuffix('_320'))}, une copie des deux modèles par caméra, "
                f"l'étape 1 à {lu['tailles']['etape1']} px, le recadrage sur plusieurs fils, "
                f"{pluriel(lu['mesurees'], 'répétition')} : {_flux_plage(lu['total']['mediane'])} à la médiane et "
                f"{_flux_plage(lu['total']['p95'])} au 95e centile; "
                + ("aucune image perdue" if not perdues else f"{pluriel(perdues, 'image perdue', 'images perdues')}")
                + f". La chaîne publiée avec une seule copie, dans les mêmes répétitions : "
                  f"{_flux_plage(publiee['total']['mediane'])} à la médiane et {_flux_plage(publiee['total']['p95'])} au 95e "
                  f"centile. L'inspection en direct lancée avec le traitement : {nombre(latence['mediane'], 1)} ms à la "
                  f"médiane et {nombre(latence['p95'], 1)} ms au 95e centile"),
            "etape": etape}


def _traitement_adopte_lien(m):
    """Le lien vers l'étape 22 du journal, depuis la page en cours, ou None tant qu'elle n'y a pas sa section."""
    etape = traitement_adopte.charger_protocoles()[0]["mesure"]["etape_du_journal"]
    return f"{m.lien(PAGE_JOURNAL)}#{ETAPES_JOURNAL[etape]}" if etape in ETAPES_JOURNAL else None


def _resume_traitement_adopte(m):
    """La ligne que l'étape 22 ajoute au résumé du README quand sa grille lit « adopté » : l'inspection en direct
    lancée avec le traitement, telle que le contrôle de la commande l'a mesurée. None pour toute autre lecture. Elle
    reste courte : le README renvoie au journal pour le détail."""
    s = _traitement_adopte_retenu(m)
    if not s:
        return None
    lu, controle, lien = _traitement_adopte_les_trois(s)[2], s["controle"], _traitement_adopte_lien(m)
    images, latence = controle["images"], controle["latence_ms"]
    etape = f"étape {traitement_adopte.charger_protocoles()[0]['mesure']['etape_du_journal']}"
    return (f"Inspection en direct avec le traitement adopté à l'{f'[{etape}]({lien})' if lien else etape} : "
            f"{_variante('coreml', lu['moteur'].removesuffix('_320'))}, une copie par caméra, sur {s['materiel']}",
            f"{nombre(images['traitees'])} images inspectées sur {nombre(images['livrees'])} livrées, latence médiane de "
            f"bout en bout {nombre(latence['mediane'], 0)} ms, {nombre(latence['p95'], 0)} ms au 95e centile; "
            f"{sur(controle['memes_verdicts'], controle['passages'])} verdicts identiques au calcul hors ligne")


def _jo_surveillance(m):
    """Ce que le premier scénario du cycle a montré, en une phrase, ou None sans ses mesures."""
    s = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['scenario']}")
    fenetres = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['fenetres']}") or []
    if not s:
        return None
    faits = []
    if any(f["constat"]["derive_forte"] for f in fenetres) and any(e["type"] == "alerte" for e in s["evenements"]):
        faits.append("dérive des images repérée sans étiquette")
    if any(e["type"] == "refus" for e in s["evenements"]):
        faits.append("version insuffisante refusée par la porte de qualité")
    if any(e["type"] == "retour_arriere" for e in s["evenements"]):
        faits.append("version dégradée retirée sans intervention")
    return ", ".join(faits) + f" ({EN_LABORATOIRE})" if faits else None


def _jo_defaut_nouveau(m):
    """Ce que le second scénario a donné, en une phrase, ou None tant qu'aucune version réentraînée n'est promue."""
    s = _re_lire(m, "scenario")
    if not s or s.get("arret") or not s["reentrainements"]:
        return None
    nouvelles, r = _re_au_nouveau_defaut(m, s), s["reentrainements"][-1]
    if not nouvelles or not r["suite"].startswith("promue"):
        return None
    avant, apres = _re_acceptees(nouvelles, s["porte"][0]["version"]), _re_acceptees(nouvelles, r["version"])
    return (f"le modèle de départ accepte {avant[0]} des {avant[1]} pièces qui le portent; le cycle réentraîne, et la "
            f"version promue en accepte {sur(*apres)} ({EN_LABORATOIRE})")


def _jo_essai_anomalies(m, seule=True):
    """Ce que la branche d'anomalies, essayée à part, a fait du défaut jamais vu, ou "" tant que sa grille de lecture
    ne peut pas être lue. Le protocole le fixe d'avance : quel que soit le résultat, elle n'est pas ajoutée à la chaîne.
    `seule` : aucune autre méthode n'est citée à sa suite."""
    _, base, conclusion, _ = _an_lire(m)
    principal = (conclusion or {}).get(PRINCIPALE)
    if not base or not principal or principal["conclusion"] is None:
        return ""
    return (f"une branche d'anomalies essayée à part rejette {principal['interceptes']} de ces "
            f"{principal['passages_de_la_piece']} passages, et {principal['conformes_du_test_rejetees']} des "
            f"{principal['conformes_du_test']} passages conformes du test"
            + ("; elle n'est pas ajoutée à la chaîne" if seule else ""))


def _jo_tableau(m):
    """Les chiffres clés : au départ, aujourd'hui, et l'étape qui a fait bouger la ligne. « Au départ » se lit dans les
    mesures de la première chaîne, qui ne sont jamais réécrites; une ligne ne change que si une étape l'a mesuré."""
    e, donnees = m.lire("evaluation.json"), m.lire("donnees.json")
    if not e or not donnees:
        return a_mesurer("python reproduire.py", "les chiffres du point de départ")
    t, mc = e["test"], e["test"]["matrice_confusion"]
    vus, nouveaux, jamais_vus = vus_et_jamais_vus(e, donnees)
    # Étape 9 : quand sa grille fait de la version 2 la chaîne d'aujourd'hui, une ligne de pièces défectueuses ne bouge
    # que si la version 2 n'en intercepte pas le même nombre sur le test.
    evaluation_v2 = _v2_adoptee(m)[1]
    vus_v2, nouveaux_v2 = vus_et_jamais_vus(evaluation_v2, donnees)[:2] if evaluation_v2 else (vus, nouveaux)
    avec_v2, etape_9 = " avec la version 2 de la chaîne", [_jo_etape(9)] if 9 in ETAPES_JOURNAL else []
    lignes = [("Pièces défectueuses interceptées, défaut d'un type vu à l'entraînement", f"**{sur(*vus)}**",
               *((INCHANGE, "—") if vus_v2 == vus else (f"**{sur(*vus_v2)}**{avec_v2}", ", ".join(etape_9) or "—")))]
    if nouveaux[1]:
        second = _jo_essai_dinomaly(m) if _jo_essai_anomalies(m) else ""
        essai = _jo_essai_anomalies(m, seule=not second)
        if second:                            # deux méthodes essayées à part : aucune n'entre dans la chaîne
            essai += f"; {second}; aucune n'est ajoutée à la chaîne"
        etapes = [_jo_etape(n) for n, lu in ((4, essai), (6, second)) if lu and n in ETAPES_JOURNAL]
        aujourd_hui = INCHANGE if nouveaux_v2 == nouveaux else f"**{sur(*nouveaux_v2)}**{avec_v2}"
        etapes += [] if nouveaux_v2 == nouveaux else etape_9
        lignes.append((f"Pièces défectueuses interceptées, défaut d'un type jamais vu ({libelle_types(sorted(jamais_vus))})",
                       f"**{sur(*nouveaux)}**", aujourd_hui + ((" : " if nouveaux_v2 == nouveaux else "; ") + essai if essai else ""),
                       ", ".join(etapes) if etapes else "—"))
    regle, version_2 = _jo_essai_position(m), _jo_version_2(m)
    if version_2:                             # étape 9 : la ligne bouge, ou la version 2 reste une proposition
        aujourd_hui = version_2[0] if version_2[1] else f"{INCHANGE} : {version_2[0]}"
    else:
        aujourd_hui = INCHANGE + (" : " + regle if regle else "")
    etapes = [_jo_etape(n) for n, lu in ((7, regle), (9, version_2)) if lu and n in ETAPES_JOURNAL]
    lignes.append(("Pièces conformes acceptées", f"**{sur(mc[OK][OK], t['ok'])}**", aujourd_hui, ", ".join(etapes) or "—"))
    cadence_ = _jo_cadence(m)
    if cadence_:
        budget, etat, detail = cadence_
        aujourd_hui, mesure = _jo_cadence_aujourd_hui(m, _jo_latences(m))
        repetee = _jo_repetitions_tableau(m) if mesure else None     # étape 10 : à côté de la mesure de l'étape 5
        legere = _jo_pixels_tableau(m) if mesure else None           # étape 12 : la chaîne lue, si sa grille le dit
        etapes = [_jo_etape(n) for n, lu in ((5, mesure), (10, repetee), (12, legere)) if lu and n in ETAPES_JOURNAL]
        ensemble = _jo_flux_ligne(m)            # étape 11 : les trois caméras ensemble, sur une ligne à elle
        une_a_la_fois = ""
        if ensemble:
            une_a_la_fois = (". Ces mesures valent pour une image à la fois : les trois caméras ensemble, "
                             + ("le flux n'est pas suivi (ligne suivante)" if ensemble[1] == flux_cameras.NON_SUIVI
                                else "voir la ligne suivante"))
        lignes.append((f"Cadence : budget de {nombre(budget, 1)} ms par image",
                       f"**{etat}** : {detail}" if etat else detail,
                       aujourd_hui + (f". {repetee}" if repetee else "") + (f". {legere['cadence']}" if legere else "")
                       + une_a_la_fois,
                       ", ".join(etapes) or "—"))
        adopte = _jo_traitement_adopte_ligne(m) if ensemble else None    # étape 22 : si sa grille lit « adopté »
        if adopte:
            quoi, au_depart, _, etape = ensemble[0]
            suite = f", {_jo_etape(adopte['etape'])}" if adopte["etape"] in ETAPES_JOURNAL else ""
            lignes.append((quoi, f"{au_depart}; {adopte['au_depart']}", adopte["aujourd_hui"], etape + suite))
        elif ensemble and legere:
            quoi, au_depart, aujourd_hui, etape = ensemble[0]
            suite = f", {_jo_etape(legere['etape'])}" if legere["etape"] in ETAPES_JOURNAL else ""
            lignes.append((quoi, au_depart, f"{aujourd_hui}. {legere['flux']}", etape + suite))
        elif ensemble:
            lignes.append(ensemble[0])
    else:
        lignes.append(("Cadence", "à mesurer", "—", "—"))
    surveillance, defaut = _jo_surveillance(m), _jo_defaut_nouveau(m)
    lignes.append(("Un modèle qui se dégrade en service", "aucune vigilance",
                   surveillance or "à mesurer", _jo_etape(1) if surveillance else "—"))
    lignes.append(("Un type de défaut nouveau qui arrive en service", "aucun réentraînement",
                   defaut or "à mesurer", _jo_etape(3) if defaut else "—"))
    return tableau(["Ce que l'on regarde", "Au départ", "Aujourd'hui", "Étape"], lignes)


def _jo_depart(m):
    """Étape 0 : ce que la première chaîne a mesuré."""
    e, donnees = m.lire("evaluation.json"), m.lire("donnees.json")
    if not e or not donnees:
        return a_mesurer("python reproduire.py", "les mesures du point de départ")
    t, mc, suivi = e["test"], e["test"]["matrice_confusion"], e["suivi"]["ensemble"]
    vus, nouveaux, jamais_vus = vus_et_jamais_vus(e, donnees)
    texte = (f"**Vérifier.** {sur(mc[NOK][NOK], t['nok'])} pièces défectueuses interceptées : {sur(*vus)} pour les types "
             "de défaut vus à l'entraînement")
    if nouveaux[1]:
        texte += f", {sur(*nouveaux)} pour le type jamais vu ({libelle_types(sorted(jamais_vus))})"
    texte += (f". {sur(mc[OK][OK], t['ok'])} pièces conformes acceptées. Pièce retrouvée dans "
              f"{sur(suivi['pieces_trouvees'], suivi['vues'])} vues, {suivi['id_en_trop']} identifiant en trop.")
    cadence_ = _jo_cadence(m)
    if cadence_:
        budget, etat, detail = cadence_
        texte += (f" Budget de cadence de {nombre(budget, 1)} ms par image" + (f" {etat}" if etat else "")
                  + f" : {detail}.")
    return texte


def _jo_essai_dinomaly(m):
    """Ce que la seconde méthode, essayée à part elle aussi, a fait du défaut jamais vu, ou "" tant que sa grille de
    lecture ne peut pas être lue."""
    _, base, conclusion, _ = _dn_lire(m)
    principal = (conclusion or {}).get(PRINCIPALE)
    if not base or not principal or principal["conclusion"] is None:
        return ""
    return (f"une seconde méthode, Dinomaly, en rejette {principal['interceptes']}, et "
            f"{principal['conformes_du_test_rejetees']} des {principal['conformes_du_test']} passages conformes du test")


def _jo_dinomaly(m):
    """Étape 6 : ce que Dinomaly a mesuré, et la lecture qu'en donne la grille fixée d'avance."""
    protocole, base, conclusion, _ = _dn_lire(m)
    principal = (conclusion or {}).get(PRINCIPALE)
    if not base or not principal:
        return a_mesurer(COMMANDE_DINOMALY, "la seconde expérience de la branche d'anomalies (Dinomaly)")
    piece, classe = _an_piece(protocole)
    texte = (f"**Vérifier.** Dinomaly rejette {principal['interceptes']} des {principal['passages_de_la_piece']} "
             f"passages de la pièce {piece} ({classe}), et {principal['conformes_du_test_rejetees']} des "
             f"{principal['conformes_du_test']} passages conformes du test")
    if principal["conformes_jamais_vues_rejetees"] is not None:
        texte += (f"; dans les plis, {principal['conformes_jamais_vues_rejetees']} des "
                  f"{principal['conformes_jamais_vus']} passages conformes dont il n'a jamais vu le connecteur")
    e = base["encre"]
    if e["images"]:
        combien = f"{e['sur_l_encre']} d'entre elles" if e["sur_l_encre"] else "aucune"
        texte += (f". Sur les {e['images']} images qui font le score de la pièce, la zone la plus anormale touche "
                  f"l'encre dans {combien}")
    return texte + f". Lecture, selon la grille fixée avant la mesure : {_an_lecture(protocole, principal)}."


def _jo_anomalies(m):
    """Étape 4 : ce que la branche d'anomalies a mesuré, et la lecture qu'en donne la grille fixée d'avance."""
    protocole, base, conclusion, _ = _an_lire(m)
    principal = (conclusion or {}).get(PRINCIPALE)
    if not base or not principal:
        return a_mesurer(COMMANDE_ANOMALIES, "la branche d'anomalies")
    piece, classe = _an_piece(protocole)
    texte = (f"**Vérifier.** La branche rejette {principal['interceptes']} des {principal['passages_de_la_piece']} "
             f"passages de la pièce {piece} ({classe}), et {principal['conformes_du_test_rejetees']} des "
             f"{principal['conformes_du_test']} passages conformes du test")
    if principal["conformes_jamais_vues_rejetees"] is not None:
        texte += (f"; dans les plis, {principal['conformes_jamais_vues_rejetees']} des "
                  f"{principal['conformes_jamais_vus']} passages conformes dont elle n'a jamais vu le connecteur")
    e = base["encre"]
    if e["images"]:
        combien = f"{e['sur_l_encre']} d'entre elles" if e["sur_l_encre"] else "aucune"
        texte += (f". Sur les {e['images']} images qui font le score de la pièce, la zone la plus anormale touche "
                  f"l'encre dans {combien}")
    return texte + f". Lecture, selon la grille fixée avant la mesure : {_an_lecture(protocole, principal)}."


# Étape 7 : un défaut ne compte que s'il est sur la pièce (configs/defaut_sur_la_piece.toml)
PROTOCOLE_POSITION = RACINE / "configs" / "defaut_sur_la_piece.toml"
LIBELLES_POSITION = {"confirmee": "règle confirmée", "sans_effet": "règle sans effet",
                     "non_confirmee": "règle non confirmée"}


def _po_lire(m):
    """Le protocole de l'étape 7 et le rapport de sa mesure, ou None tant qu'elle n'est pas faite."""
    protocole = tomllib.loads(PROTOCOLE_POSITION.read_text())
    mesure = protocole["mesure"]
    return protocole, m.lire(f"{mesure['decoupage']}/{mesure['dossier']}/{mesure['rapport']}", commun=True)


def _po_pli(nom):
    return nom.rsplit("_", 1)[-1].replace("fold", "pli ")


def _po_ligne(nom, p):
    """Une ligne du tableau de l'étape 7 : un découpage, sans la règle puis avec elle."""
    def lire(r):
        return (score(r["seuil"]), sur(r["nok"] - r["nok_acceptees"], r["nok"]), sur(r["ok_rejetees"], r["ok"]),
                nombre(r["auroc"], 2))
    change = p["vues"]["score_change"]
    return (nom, *(f"{sans} · {avec}" for sans, avec in zip(lire(p["sans"]), lire(p["avec"]))),
            sur(change[NOK] + change[OK], p["vues"]["test"]))


def _jo_essai_position(m):
    """Ce que la règle de l'étape 7, essayée à part, change aux pièces conformes, ou "" tant qu'elle n'est pas
    mesurée. Le protocole le fixe d'avance : quelle que soit la lecture, la chaîne publiée ne change pas."""
    _, rapport = _po_lire(m)
    if not rapport:
        return ""
    b, rappel = rapport["bilan"], rapport["rappel"]["avec"]
    debut = "une règle essayée à part, qui ne compte un défaut que s'il est sur la pièce, "
    if rapport["lecture"] != "confirmee":
        return debut + f"n'est pas retenue ({LIBELLES_POSITION[rapport['lecture']]} dans les plis)"
    return (debut + f"en accepte {sur(rappel['ok_acceptees'], rappel['ok'])}, et "
            f"{sur(b['conformes_acceptees_avec'], b['conformes'])} dans les plis, sans perdre une pièce défectueuse; "
            "elle n'est pas dans la chaîne publiée")


def _jo_position(m):
    """Étape 7 : ce que la règle change dans les 4 plis, et la lecture qu'en donne la grille fixée d'avance."""
    protocole, rapport = _po_lire(m)
    if not rapport:
        return a_mesurer(protocole["mesure"]["commande"],
                         "la règle « un défaut ne compte que s'il est sur la pièce », dans les 4 plis officiels")
    b, plis = rapport["bilan"], rapport["plis"]
    perdues = ("aucune n'est perdue" if not b["defectueuses_perdues"] else
               f"{b['defectueuses_perdues']} {'est perdue' if b['defectueuses_perdues'] < 2 else 'sont perdues'}")
    texte = (f"**Vérifier.** Dans les {b['plis']} plis, les mêmes {b['defectueuses_jugees'] // b['plis']} passages "
             f"défectueux sont jugés par {b['plis']} paires de modèles : la chaîne publiée en intercepte "
             f"{sur(b['defectueuses_interceptees_sans'], b['defectueuses_jugees'])}, et avec la règle {perdues}")
    if b["defectueuses_gagnees"]:
        texte += f" ({b['defectueuses_gagnees']} de plus {'est interceptée' if b['defectueuses_gagnees'] < 2 else 'sont interceptées'})"
    texte += (f". Passages conformes dont le modèle n'a jamais vu le connecteur : "
              f"{sur(b['conformes_rejetees_avec'], b['conformes'])} rejeté avec la règle, contre "
              f"{b['conformes_rejetees_sans']} sans elle")
    if b["conformes_perdues"]:
        accord = "ne l'est plus" if b["conformes_perdues"] < 2 else "ne le sont plus"
        texte += f"; {pluriel(b['conformes_perdues'], 'passage')} que la chaîne publiée accepte {accord}"
    for nom, p in plis.items():
        for passage in p["conformes_retablies"]:
            texte += (f". Le passage rétabli ({_po_pli(nom)}, {LIBELLES_CONDITION.get(passage['condition'], passage['condition'])}) "
                      f"garde un score de {score(passage['score_avec'])} pour un seuil de {score(p['seuil']['avec'])}, "
                      f"soit {nombre(p['seuil']['avec'] - passage['score_avec'], 3)} d'écart")
        for passage in p["conformes_encore_rejetees"]:
            texte += (f". Un passage conforme reste rejeté ({_po_pli(nom)}, "
                      f"{LIBELLES_CONDITION.get(passage['condition'], passage['condition'])}) : score de "
                      f"{score(passage['score_avec'])} pour un seuil de {score(p['seuil']['avec'])}")
    change, ecartees = b["vues_dont_le_score_change"], b["detections_ecartees"]
    texte += (f". Le score change dans {sur(change[NOK] + change[OK], b['vues'])} vues, dont {change[NOK]} de pièces "
              f"défectueuses. Sur les pièces défectueuses, la règle écarte la détection la plus confiante de "
              f"{pluriel(ecartees[NOK]['images'], 'image')}, dont {ecartees[NOK]['sur_un_defaut_annote']} où elle "
              "touchait un défaut annoté")
    rappel, seuil = rapport["rappel"]["avec"], rapport["rappel"]["seuil"]["avec"]
    texte += (f". Sur le test du découpage principal, connu avant la mesure : "
              f"{sur(rappel['nok_detectees'], rappel['nok'])} pièces défectueuses détectées et "
              f"{sur(rappel['ok_rejetees'], rappel['ok'])} conforme rejetée avec la règle")
    for passage in rapport["rappel"]["conformes_retablies"]:
        texte += (f"; le passage rétabli y garde un score de {score(passage['score_avec'])} pour un seuil de "
                  f"{score(seuil)}, soit {nombre(seuil - passage['score_avec'], 3)} d'écart")
    texte += f". Lecture, selon la grille fixée avant la mesure : {LIBELLES_POSITION[rapport['lecture']]}."
    lignes = [_po_ligne(_po_pli(nom), p) for nom, p in plis.items()]
    lignes.append(_po_ligne("test du découpage principal (rappel)", rapport["rappel"]))
    return (texte + "\n\nDans chaque case : sans la règle · avec la règle.\n\n"
            + tableau(["Découpage", "Seuil (validation)", "Défectueuses interceptées", "Conformes rejetées", "AUROC",
                       "Vues dont le score change"], lignes, droite=(1, 2, 3, 4, 5)))


# Étape 8 : la branche d'anomalies ne note que la pièce (configs/branche_anomalies_contour.toml)
PROTOCOLE_CONTOUR = RACINE / "configs" / "branche_anomalies_contour.toml"
LIBELLES_CONTOUR = {"confirmee": "cause confirmée", "coute": "le contour coûte", "non_confirmee": "cause non confirmée"}
VERDICTS_CONTOUR = {OK: "accepté", NOK: "encore rejeté", NON_CONCLUANT: "non concluant"}


def _co_groupe(groupe):
    return "pièces conformes" if groupe == "conformes" else f"pièce {groupe}"


def _co_images_qui_decident(m, protocole, r):
    """Ajouté après la mesure, à partir des notes publiées image par image : sur la caméra qui décide du passage
    conforme encore rejeté avec le contour, combien d'images dépassent le seuil avec le contour et avec la boîte, et
    où sont dans le suivi celles qui font le score. None si les notes manquent ou si le passage n'est plus rejeté."""
    mesure, connu, seuils = protocole["mesure"], r["connu"], r["seuil"]
    fichier = m.resultats / mesure["decoupage"] / mesure["dossier"] / mesure["notes"]
    if connu["verdict"] != NOK or not connu.get("camera_decisive") or not fichier.exists():
        return None
    with gzip.open(fichier, "rt", encoding="utf-8") as f:
        vues = json.load(f)["vues"]
    vue = next((v for v in vues if v["cle"] == connu["cle"] and v["camera"] == connu["camera_decisive"]), None)
    if vue is None:
        return None
    images = sorted(vue["images"], key=lambda image: image["n"])
    retenues = tomllib.loads((RACINE / protocole["depart"]["protocole"]).read_text())["score"]["images_retenues"]
    notees = sorted(((image["score"], rang) for rang, image in enumerate(images, 1) if image["score"] is not None),
                    key=lambda note: (-note[0], note[1]))[:retenues]
    rangs = sorted(rang for _, rang in notees)
    contour = sum(1 for image in images if image["score"] is not None and image["score"] > seuils["contour"]["seuil"])
    boite = sum(1 for image in images if image["score_boite"] > seuils["boite"]["seuil"])
    ou = (f"les {len(rangs)} premières du suivi" if rangs == list(range(1, len(rangs) + 1))
          else f"aux rangs {_liste([str(rang) for rang in rangs])} du suivi")
    return (f"Sur la caméra qui décide ({libelle_camera(vue['camera'])}), {contour} des {len(images)} images suivies "
            f"{'dépasse' if contour == 1 else 'dépassent'} le seuil avec le contour, contre {boite} avec la boîte; "
            f"les {len(rangs)} images qui font le score sont {ou}")


def _jo_contour(m):
    """Étape 8 : ce que le contour de la pièce change aux verdicts de la seconde branche d'anomalies, et la lecture
    qu'en donne la grille fixée d'avance."""
    protocole = tomllib.loads(PROTOCOLE_CONTOUR.read_text())
    mesure, encre_ = protocole["mesure"], protocole["connu"]["piece_a_marque_d_encre"]
    r = m.lire(f"{mesure['decoupage']}/{mesure['dossier']}/{mesure['rapport']}", commun=True)
    if not r:
        return a_mesurer(mesure["commande"], "la seconde branche d'anomalies quand elle ne note que la pièce")
    boite, contour, depart, connu = r["bilan"]["boite"], r["bilan"]["contour"], r["depart"], r["connu"]

    def rejetes(bilan, groupe):
        return f"{bilan[groupe]['rejetes']} des {bilan[groupe]['passages']} passages"
    texte = (f"**Vérifier.** Avec la boîte, la commande retrouve l'étape 6 "
             f"({nombre(depart['notes_comparees'])} {'notes comparées' if depart['notes_comparees'] > 1 else 'note comparée'}, "
             f"{nombre(depart['ecart_de_note_le_plus_grand'], 3)} d'écart au plus, les mêmes verdicts) : Dinomaly rejette "
             f"{rejetes(boite, encre_)} de la pièce {encre_} (marque d'encre), et {rejetes(boite, 'conformes')} "
             f"conformes du test. Avec le contour de la pièce : {rejetes(contour, encre_)}, et "
             f"{rejetes(contour, 'conformes')} conformes. Le passage conforme rejeté à l'étape 6 "
             f"({LIBELLES_CONDITION.get(connu['condition'], connu['condition'])}) est "
             f"{VERDICTS_CONTOUR[connu['verdict']]} avec le contour")
    if connu["score"] is not None:
        texte += f" : score de {score(connu['score'])} pour un seuil de {score(connu['seuil'])}"
        if connu["verdict"] == OK:
            texte += f", soit {nombre(connu['ecart_au_seuil'], 3)} d'écart"
        elif connu["verdict"] == NOK:
            texte += f", soit {nombre(-connu['ecart_au_seuil'], 3)} au-dessus"
    if connu["score_boite"] is not None:        # ajouté après la mesure, comme l'écart d'un passage encore rejeté
        texte += f"; avec la boîte, {score(connu['score_boite'])} pour un seuil de {score(r['seuil']['boite']['seuil'])}"
    images_du_passage = _co_images_qui_decident(m, protocole, r)
    if images_du_passage:
        texte += f". {images_du_passage}"
    for cle, quoi in (("defectueux_perdus", "Passages défectueux rejetés avec la boîte et qui ne le sont plus avec le "
                                            "contour"),
                      ("conformes_perdus", "Passages conformes acceptés avec la boîte et qui ne le sont plus avec le "
                                           "contour")):
        par_groupe = {}
        for p in r[cle]:
            par_groupe[p["groupe"]] = par_groupe.get(p["groupe"], 0) + 1
        detail = ", ".join(f"{_co_groupe(g)} : {n}" for g, n in sorted(par_groupe.items()))
        texte += f". {quoi} : {len(r[cle])}" + (f" ({detail})" if detail and cle == "defectueux_perdus" else "")
    images = r["images"]
    suivies = sum(images[partition]["suivies"] for partition in images)
    sans_point = sum(images[partition]["sans_point_sur_la_piece"] for partition in images)
    texte += f". Images suivies : {nombre(suivies)}, dont {sans_point} sans aucun point sur la pièce, non notées avec le contour"
    encre = r["encre"]
    if encre["images"]:
        texte += (f". Sur les {encre['images']} images qui font le score de la pièce {encre_}, la zone la plus anormale "
                  f"touche l'encre dans {encre['sur_l_encre']}")
    texte += f". Lecture, selon la grille fixée avant la mesure : {LIBELLES_CONTOUR[r['lecture']]}."
    lignes = [(_co_groupe(groupe), boite[groupe]["passages"], boite[groupe]["rejetes"],
               contour[groupe]["rejetes"], contour[groupe]["non_concluants"]) for groupe in boite]
    seuils = r["seuil"]
    return (texte + f"\n\nSeuil, rechoisi sur la validation : {score(seuils['boite']['seuil'])} avec la boîte, "
            f"{score(seuils['contour']['seuil'])} avec le contour.\n\n"
            + tableau(["Sur le test", "Passages", "Rejetés avec la boîte", "Rejetés avec le contour",
                       "Non concluants avec le contour"], lignes, droite=(1, 2, 3, 4)))


# Étape 9 : la chaîne, version 2 (configs/chaine_v2.toml)
PROTOCOLE_CHAINE_V2 = RACINE / "configs" / "chaine_v2.toml"
LIBELLES_CHAINE_V2 = {"tenue": "tenue", "tenue_pour_la_chaine": "tenue pour la chaîne, pas partout",
                      "non_tenue": "non tenue"}
CHAINE_V2_ADOPTEE = ("tenue", "tenue_pour_la_chaine")       # lectures où la ligne du tableau bouge (protocole, point 9)
V1, V2 = "v1", "v2"
SCENARIOS_CHAINE_V2 = {"mlops": "premier scénario du cycle", "reentrainement": "second scénario du cycle"}
PARTIES_CHAINE_V2 = ("non_perturbes", "perturbes")
PERDUES_CHAINE_V2 = ("defectueuses_perdues", "conformes_perdues")
CHANGEMENTS_CHAINE_V2 = (("defectueuses_perdues", "pièce défectueuse perdue", "pièces défectueuses perdues"),
                         ("conformes_perdues", "pièce conforme perdue", "pièces conformes perdues"),
                         ("conformes_retablies", "pièce conforme rétablie", "pièces conformes rétablies"),
                         ("defectueuses_gagnees", "pièce défectueuse gagnée", "pièces défectueuses gagnées"))
REGLE_CHAINE_V2 = "la version 2 de la chaîne, qui ne compte un défaut que s'il est sur la pièce"


def _v2_lire(m, fichier="rapport"):
    """Le protocole de l'étape 9 et le rapport de sa mesure (ou, avec fichier="evaluation", l'évaluation complète de
    la version 2), None tant que la mesure n'est pas faite."""
    protocole = tomllib.loads(PROTOCOLE_CHAINE_V2.read_text())
    mesure = protocole["mesure"]
    return protocole, m.lire(f"{mesure['decoupage']}/{mesure['dossier']}/{mesure[fichier]}", commun=True)


def _v2_comptes(r):
    """(pièces défectueuses interceptées, pièces conformes acceptées) d'un résumé de verdicts. Comme dans le protocole,
    une pièce défectueuse est interceptée quand son verdict n'est pas OK."""
    return r["nok"] - r["nok_acceptees"], r["ok_acceptees"]


def _v2_lien(m):
    """Le lien vers l'étape 9 du journal depuis la page en cours, ou None tant que l'étape n'y est pas écrite."""
    return f"{m.lien(PAGE_JOURNAL)}#{ETAPES_JOURNAL[9]}" if 9 in ETAPES_JOURNAL else None


def _v2_source(s, decoupage):
    """D'où vient un jugement : le test d'un découpage, ou le flux d'un modèle dans un scénario du cycle. Un modèle du
    cycle est une « version » de son registre : la page dit « modèle », pour ne pas le confondre avec la chaîne."""
    if s.get("version") is None:
        return "test du découpage principal" if s["source"] == decoupage else "test du " + _po_pli(s["source"])
    nom = (f"flux du {SCENARIOS_CHAINE_V2.get(s['source'], s['source'])}, modèle "
           f"« {LIBELLES_VERSION.get(s['version'], s['version'])} »")
    return nom + (", sous perturbation synthétique" if s["perturbe"] else "")


def _v2_condition(passage):
    morceaux = passage.split("/")
    return LIBELLES_CONDITION.get(morceaux[2], morceaux[2]) if len(morceaux) > 2 else passage


def _v2_passage(j, decoupage):
    """Un passage dont le verdict change : d'où il vient, sa condition, et son score sous chaque version."""
    texte = f"{_v2_source(j, decoupage)}, condition « {_v2_condition(j['passage'])} »"
    if j["perturbe"] and j.get("variante"):
        texte += f", perturbation « {_perturbation(j['variante'])} »"
    notes = [f"{score(j['score'][v])} pour un seuil de {score(j['seuil'][v])} avec la version {numero}"
             for v, numero in ((V1, 1), (V2, 2))]
    return f"{texte} (score de {notes[0]}, de {notes[1]})"


def _v2_perdues(pieces):
    """{partie: nombre de pièces perdues, défectueuses ou conformes}."""
    return {partie: sum(len(pieces[partie][nom]) for nom in PERDUES_CHAINE_V2) for partie in PARTIES_CHAINE_V2}


def _v2_lignes(quoi, lignes):
    """Une phrase pour des lignes jugées avec les deux versions, [(nom, résumé version 1, résumé version 2)] : combien
    gardent leurs comptes, combien interceptent ou acceptent une pièce de plus sans en perdre, et, nommées, celles qui
    en perdent une."""
    memes, mieux, moins = 0, 0, []
    for nom, avant, apres in lignes:
        (nok1, ok1), (nok2, ok2) = _v2_comptes(avant), _v2_comptes(apres)
        if nok2 < nok1 or ok2 < ok1:
            moins.append(f"{nom} (pièces défectueuses interceptées : {nok1} puis {nok2}; pièces conformes acceptées : "
                         f"{ok1} puis {ok2})")
        elif (nok2, ok2) == (nok1, ok1):
            memes += 1
        else:
            mieux += 1
    texte = (f"{quoi} : sur {pluriel(len(lignes), 'ligne')}, {memes} {'garde' if memes < 2 else 'gardent'} les comptes "
             f"de la version 1, {mieux} {'intercepte ou accepte' if mieux < 2 else 'interceptent ou acceptent'} au moins "
             f"une pièce de plus sans en perdre, {len(moins)} en {'perd' if len(moins) < 2 else 'perdent'}")
    return texte + (" : " + "; ".join(moins) if moins else "")


def _v2_evenement(e):
    return LIBELLES_EVENEMENT.get(e["type"], e["type"]) + (f" à la fenêtre {e['fenetre']}" if "fenetre" in e else "")


def _v2_conformes_des_moteurs(r, noms):
    """Ajouté après la mesure : ce que les variantes exportées en dessous de leur référence font des pièces conformes
    avec chaque version, à côté de leur référence. "" si le rapport n'a pas leurs comptes."""
    comptes = {}
    for nom in noms:
        banc = r.get("moteurs", {}).get(nom.rsplit("_", 1)[0])
        if not banc or nom not in banc["variantes"]:
            return ""
        variante, reference = banc["variantes"][nom], banc["reference"]
        cle = tuple(variante[v]["verdicts"]["ok_acceptees"] for v in (V1, V2)) + (variante[V2]["verdicts"]["ok"],) \
            + tuple(reference[v]["ok_acceptees"] for v in (V1, V2))
        comptes.setdefault(cle, []).append(_variante(*nom.rsplit("_", 1)))

    def phrase(cle, sa):
        return (f"{cle[0]} puis {sur(cle[1], cle[2])} {'pièce conforme' if cle[2] < 2 else 'pièces conformes'}, "
                f"quand {sa} référence en accepte {cle[3]} puis {cle[4]}")
    if len(comptes) == 1:
        (cle, variantes), = comptes.items()
        seule = len(variantes) == 1
        return f"; {'cette variante accepte' if seule else 'ces variantes acceptent'} {phrase(cle, 'sa' if seule else 'leur')}"
    return "; pièces conformes acceptées : " + "; ".join(
        f"{_liste(variantes)}, {phrase(cle, 'sa' if len(variantes) == 1 else 'leur')}" for cle, variantes in comptes.items())


def _v2_controles(r):
    """Les trois contrôles de cohérence du protocole (point 6), une phrase chacun."""
    def tenu(controle):
        return "tenu" if controle["tenu"] else "**non tenu**"
    c = r["controles"]
    en_ligne, moteurs = c["en_ligne"], c["moteurs"]
    phrases = [f"En ligne ({tenu(en_ligne)}) : l'inspection rejouée rend le verdict de l'évaluation de la version 2 pour "
               f"{sur(en_ligne['memes_verdicts'][V2] or 0, en_ligne['passages'])} passages du test, et celui de la "
               f"version 1 pour {en_ligne['memes_verdicts'][V1] or 0}"]
    texte = (f"Moteurs ({tenu(moteurs)}) : {sur(moteurs['variantes'] - len(moteurs['en_dessous']), moteurs['variantes'])} "
             "variantes exportées rendent le verdict de leur référence pour autant de passages avec la version 2 qu'avec "
             "la version 1")
    if moteurs["en_dessous"]:
        texte += "; en dessous : " + ", ".join(
            f"{_variante(*nom.rsplit('_', 1))} ({n[V1]} puis {sur(n[V2], moteurs['passages'])})"
            for nom, n in moteurs["en_dessous"].items()) + _v2_conformes_des_moteurs(r, list(moteurs["en_dessous"]))
    phrases.append(texte)
    morceaux = []
    for scenario, tenu_ in c["cycle"]["scenarios"].items():
        s = r["cycle"][scenario]
        morceau = (f"{SCENARIOS_CHAINE_V2.get(scenario, scenario)}, {pluriel(s['evenements'][V1], 'évènement')} avec la "
                   f"version 1 et {s['evenements'][V2]} avec la version 2, "
                   + ("les mêmes aux mêmes fenêtres" if s["memes_evenements"] else "qui ne sont pas les mêmes"))
        for v, numero in ((V1, 1), (V2, 2)):
            seuls = s[f"seulement_{v}"]
            if seuls:
                morceau += f"; seulement avec la version {numero} : " + ", ".join(_v2_evenement(e) for e in seuls)
        if s["interruption"][V2]:
            morceau += f"; le rejeu avec la version 2 s'interrompt ({s['interruption'][V2]})"
        morceaux.append(morceau)
    phrases.append(f"Cycle ({tenu(c['cycle'])}) : " + "; ".join(morceaux))
    return ". ".join(phrases)


def _v2_test_du_cycle(r):
    """Ce que chaque modèle du second scénario fait des passages du test, par pièce physique : une phrase, qui nomme
    chaque groupe dont les verdicts changent avec la version 2. "" quand le scénario n'a pas ce bilan."""
    ecarts, groupes = [], 0
    for scenario in r["cycle"].values():
        for nom, bilans in scenario.get("test", {}).items():
            for groupe, avant in bilans[V1].items():
                groupes += 1
                apres = bilans[V2][groupe]
                if avant != apres:
                    ecarts.append(f"modèle « {LIBELLES_VERSION.get(nom, nom)} », {_co_groupe(groupe)} : {avant[OK]} puis "
                                  f"{sur(apres[OK], apres['passages'])} {'passage accepté' if apres[OK] < 2 else 'passages acceptés'}")
    if not groupes:
        return ""
    return ("Second scénario, passages du test par pièce physique : "
            + ("; ".join(ecarts) if ecarts else "les mêmes verdicts avec les deux versions, pour chaque modèle"))


def _v2_tableau_des_sources(r, decoupage):
    """Chaque source de jugements : son seuil, ses pièces défectueuses interceptées et ses pièces conformes acceptées,
    avec la version 1 puis avec la version 2."""
    def paire(avant, apres, total=None):
        return f"{avant} · {apres}" + (f" sur {total}" if total is not None else "")
    lignes = []
    for s in r["pieces"]["par_source"]:
        if s["version"] is None:
            resumes = r["evaluation"] if s["source"] == decoupage else r["plis"][s["source"]]
            seuils, aurocs = [resumes[v]["seuil"] for v in (V1, V2)], [nombre(resumes[v]["auroc"], 2) for v in (V1, V2)]
        else:
            seuils, aurocs = [r["cycle"][s["source"]]["versions"][s["version"]][v]["seuil"] for v in (V1, V2)], None
        lignes.append((_v2_source(s, decoupage), s["jugements"], paire(*(score(x) for x in seuils)),
                       paire(*(s["defectueuses_interceptees"][v] for v in (V1, V2)), s["defectueuses"])
                       if s["defectueuses"] else "—",
                       paire(*(s["conformes_acceptees"][v] for v in (V1, V2)), s["conformes"]) if s["conformes"] else "—",
                       paire(*aurocs) if aurocs else "—"))
    return tableau(["Passages jugés", "Nombre", "Seuil (validation)", "Défectueuses interceptées", "Conformes acceptées",
                    "AUROC"], lignes, droite=(1, 2, 3, 4, 5))


def _v2_tableau_du_cycle(r):
    def modele(nom):
        return "aucun" if nom is None else f"« {LIBELLES_VERSION.get(nom, nom)} »"
    lignes = [(SCENARIOS_CHAINE_V2.get(scenario, scenario), f"{s['evenements'][V1]} · {s['evenements'][V2]}",
               "oui" if s["memes_evenements"] else "non",
               f"{modele(s['champion_a_la_fin'][V1])} · {modele(s['champion_a_la_fin'][V2])}",
               f"{nombre(s['pieces_du_flux'][V1])} · {nombre(s['pieces_du_flux'][V2])}")
              for scenario, s in r["cycle"].items()]
    return tableau(["Cycle MLOps rejoué", "Évènements", "Les mêmes, aux mêmes fenêtres", "Modèle en service à la fin",
                    "Pièces du flux"], lignes, droite=(1, 4))


def _jo_chaine_v2(m):
    """Étape 9 : la version 2 de la chaîne à côté de la version 1, les pièces comptées passage par passage, les trois
    contrôles de cohérence et la lecture qu'en donne la grille fixée d'avance."""
    protocole, r = _v2_lire(m)
    mesure = protocole["mesure"]
    if not r:
        return a_mesurer(mesure["commande"], "la version 2 de la chaîne à côté de la version 1, pour tout ce que le dépôt "
                                             "mesure en rendant un verdict")
    decoupage, e, pieces = mesure["decoupage"], r["evaluation"], r["pieces"]
    (nok1, ok1), (nok2, ok2) = _v2_comptes(e[V1]), _v2_comptes(e[V2])
    vues, images = [e[v]["vues"] for v in (V1, V2)], [e[v]["images"]["localisation"] for v in (V1, V2)]
    texte = (f"**Vérifier.** Avec la version 1, la commande retrouve d'abord les {len(r['depart']['fichiers'])} fichiers "
             f"publiés qu'elle refait. Sur le test du découpage principal, la version 2 intercepte "
             f"{sur(nok2, e[V2]['nok'])} pièces défectueuses (version 1 : {nok1}) et accepte {sur(ok2, e[V2]['ok'])} "
             f"pièces conformes (version 1 : {ok1}). Seuil choisi sur la validation : {score(e[V1]['seuil'])} puis "
             f"{score(e[V2]['seuil'])}; AUROC : {nombre(e[V1]['auroc'], 2)} puis {nombre(e[V2]['auroc'], 2)}. Par vue, un "
             f"défaut annoté est signalé dans {vues[0]['defaut_annote_et_signale']} puis "
             f"{sur(vues[1]['defaut_annote_et_signale'], vues[1]['avec_defaut_annote'])} vues; par image, dans "
             f"{nombre(images[0]['defaut_signale'])} puis "
             f"{sur(nombre(images[1]['defaut_signale']), nombre(images[1]['images_avec_defaut_annote']))} images.")
    quoi = {"non_perturbes": "Passages non perturbés (le test, les 4 plis, le flux de chaque modèle des deux scénarios du "
                             "cycle)",
            "perturbes": "Passages sous une perturbation synthétique du premier scénario, comptés à part"}
    for partie in PARTIES_CHAINE_V2:
        b = pieces[partie]
        texte += (f" {quoi[partie]} : {pluriel(b['jugements'], 'jugement comparé', 'jugements comparés')}, "
                  + ", ".join(pluriel(len(b[cle]), un, plusieurs) for cle, un, plusieurs in CHANGEMENTS_CHAINE_V2) + ".")
    for cle, un, _ in CHANGEMENTS_CHAINE_V2:
        if cle == "conformes_retablies":
            continue
        for partie in PARTIES_CHAINE_V2:
            for j in pieces[partie][cle]:
                texte += f" {un.capitalize()} : {_v2_passage(j, decoupage)}."
    retablies = [j for partie in PARTIES_CHAINE_V2 for j in pieces[partie]["conformes_retablies"]]
    if retablies:
        enregistrements = sorted({j["passage"] for j in retablies})
        conditions = ", ".join(sorted({f"« {_v2_condition(p)} »" for p in enregistrements}))
        texte += (f" Les {pluriel(len(retablies), 'jugement rétabli', 'jugements rétablis')} "
                  f"{'porte' if len(retablies) < 2 else 'portent'} sur "
                  f"{pluriel(len(enregistrements), 'enregistrement distinct', 'enregistrements distincts')} "
                  f"(condition {conditions})")
        marges = [(j["seuil"][V2] - j["score"][V2], j) for j in retablies
                  if j["seuil"][V2] is not None and j["score"][V2] is not None]
        if marges:
            marge, j = min(marges, key=lambda x: x[0])
            texte += (f"; le plus petit écart au seuil est de {nombre(marge, 3)} ({_v2_source(j, decoupage)}, score de "
                      f"{score(j['score'][V2])} pour un seuil de {score(j['seuil'][V2])})")
        texte += "."
    texte += " Contrôles de cohérence. " + _v2_controles(r) + "."
    ablations = [(f"« {a['variante']} »", a[V1], a[V2]) for groupe in r["ablations"].values() for a in groupe
                 if "nok" in a[V1] and "nok" in a[V2]]             # une variante sans détections publiées n'a pas de ligne
    suiveurs = [(LIBELLES_SUIVEUR.get(nom, nom), s[V1], s[V2]) for nom, s in r["suiveurs"]["suiveurs"].items()]
    suiveurs += [(f"{LIBELLES_SUIVEUR.get(nom, nom)} à 1 image sur {pas}", s[V1], s[V2])
                 for pas, par_suiveur in r["suiveurs"]["cadence"].items() for nom, s in par_suiveur.items()]
    moteurs = [(f"référence du banc {MOTEURS[moteur]['nom']}", b["reference"][V1], b["reference"][V2])
               for moteur, b in r["moteurs"].items()]
    moteurs += [(_variante(moteur, nom), variante[V1]["verdicts"], variante[V2]["verdicts"])
                for moteur, b in r["moteurs"].items() for nom, variante in b["variantes"].items()]
    texte += (" Rapporté à côté, hors de la grille. "
              + _v2_lignes("Ablations, refaites avec la version 2 pour base", ablations) + ". "
              + _v2_lignes("Suiveurs et cadences simulées", suiveurs) + ". "
              + _v2_lignes("Moteurs exportés et références de leurs bancs", moteurs) + ".")
    du_cycle = _v2_test_du_cycle(r)
    texte += (f" {du_cycle}." if du_cycle else "")
    texte += f" Lecture, selon la grille fixée avant la mesure : {LIBELLES_CHAINE_V2[r['lecture']]}."
    rapport = m.lien(Path("resultats") / decoupage / mesure["dossier"] / mesure["rapport"])
    return (texte + "\n\nDans chaque case : version 1 · version 2.\n\n" + _v2_tableau_des_sources(r, decoupage)
            + "\n\n" + _v2_tableau_du_cycle(r)
            + f"\n\nChaque ligne des ablations, des suiveurs et des moteurs, et les mesures de la porte de qualité, à "
              f"côté de celles de la version 1 : [`{mesure['rapport']}`]({rapport}).")


def _jo_version_2(m):
    """Ce que l'étape 9 fait de la ligne « pièces conformes acceptées » : (texte, la ligne bouge-t-elle), ou None tant
    que la version 2 n'est pas mesurée. Le protocole le fixe d'avance (point 9) : la ligne bouge pour les lectures
    « tenue » et « tenue pour la chaîne, pas partout »; sinon la version 2 reste une proposition, et la raison est dite."""
    _, r = _v2_lire(m)
    if not r:
        return None
    e, pieces, controles = r["evaluation"][V2], r["pieces"], r["controles"]
    acceptees, perdues = sur(e["ok_acceptees"], e["ok"]), _v2_perdues(pieces)
    plis = sur(sum(p[V2]["ok_acceptees"] for p in r["plis"].values()), sum(p[V2]["ok"] for p in r["plis"].values()))
    if r["lecture"] not in CHAINE_V2_ADOPTEE:
        raisons = []
        if perdues["non_perturbes"]:
            raisons.append(f"{pluriel(perdues['non_perturbes'], 'pièce perdue', 'pièces perdues')} sur les passages non "
                           "perturbés")
        if not controles["en_ligne"]["tenu"]:
            raisons.append("une inspection en ligne qui ne rend pas partout le verdict de l'évaluation")
        return (f"{REGLE_CHAINE_V2}, en accepte {acceptees} mais reste une proposition : " + " et ".join(raisons)), False
    texte = f"**{acceptees}** avec {REGLE_CHAINE_V2} ({plis} dans les plis); "
    if r["lecture"] == "tenue":
        return texte + (f"aucune pièce perdue, défectueuse ou conforme, sur "
                        f"{nombre(sum(pieces[partie]['jugements'] for partie in PARTIES_CHAINE_V2))} jugements comparés"), True
    ecarts = []
    if perdues["perturbes"]:
        ecarts.append(f"{pluriel(perdues['perturbes'], 'pièce perdue', 'pièces perdues')} sous une perturbation "
                      "synthétique du cycle")
    if not controles["moteurs"]["tenu"]:
        ecarts.append("un accord moins bon avec leur référence pour "
                      + ", ".join(_variante(*nom.rsplit("_", 1)) for nom in controles["moteurs"]["en_dessous"]))
    for scenario, tenu in controles["cycle"]["scenarios"].items():
        if not tenu:
            ecarts.append(f"d'autres évènements dans le {SCENARIOS_CHAINE_V2.get(scenario, scenario)}")
    return texte + (f"aucune pièce perdue sur {nombre(pieces['non_perturbes']['jugements'])} jugements de passages non "
                    f"perturbés. Écarts : {'; '.join(ecarts)}. Ces parties restent présentées avec la version 1"), True


def _v2_adoptee(m):
    """(rapport de l'étape 9, évaluation complète de la version 2) quand la grille fait de la version 2 la chaîne
    d'aujourd'hui pour le découpage de la page; sinon (None, None)."""
    protocole, r = _v2_lire(m)
    if not r or r["lecture"] not in CHAINE_V2_ADOPTEE or m.decoupage != protocole["mesure"]["decoupage"]:
        return None, None
    return r, _v2_lire(m, "evaluation")[1]


def _v2_verdicts(m):
    """{passage du test: verdict de la version 2}, dès que l'étape 9 est mesurée, quelle que soit sa lecture : une
    page qui montre un verdict de la version 1 que la version 2 ne rend pas le dit à côté (protocole, point 10)."""
    protocole, e = _v2_lire(m, "evaluation")
    if not e or m.decoupage != protocole["mesure"]["decoupage"]:
        return {}
    return {ligne["cle"]: ligne["verdict"] for ligne in e["passages_test"]}


SECTIONS_JOURNAL = {"tableau": _jo_tableau, "depart": _jo_depart, "anomalies": _jo_anomalies,
                    "coreml": _jo_latence_coreml, "dinomaly": _jo_dinomaly, "position": _jo_position,
                    "contour": _jo_contour, "chaine_v2": _jo_chaine_v2, "repetitions": _jo_repetitions,
                    "flux": _jo_flux, "pixels": _jo_pixels, "pixels_plis": _jo_pixels_plis,
                    "pixels_reentraine": _jo_pixels_reentraine, "un_seul_appel": _jo_un_seul_appel,
                    "lot_exporte": _jo_lot_exporte, "copies_du_moteur": _jo_copies_du_moteur,
                    "copies_a_320": _jo_copies_a_320, "parts_du_calcul": _jo_parts_du_calcul,
                    "recadrage_fils": _jo_recadrage_fils, "traitement_plis": _jo_traitement_plis,
                    "traitement_adopte": _jo_traitement_adopte}


def bloc_journal(m, section=None):
    """Le journal d'amélioration continue (« tableau » par défaut) : les chiffres du point de départ, ceux d'aujourd'hui
    et ce que chaque étape a mesuré, relus dans les fichiers de mesures de chaque étape."""
    return SECTIONS_JOURNAL[section or "tableau"](m)


# ------------------------------------------------------------------ les étapes en images (README)
DOSSIER_AVANCEES = "journal"                     # docs/medias/journal/ : une figure par étape, et les films des étapes
COMMANDE_AVANCEES = "python scripts/tracer_journal.py"
COMMANDE_FILMS = "python scripts/tracer_journal.py --films"
FICHE_FILMS = "films.json"                       # écrite à la main à côté des films : ce sont des montages faits à part
BON, ATTENTION, CRITIQUE, NEUTRE = "bon", "attention", "critique", "neutre"      # la couleur d'une lecture dans sa figure
AV_COREML = {"tenu": ("budget tenu", BON), "partagé": ("résultat partagé", ATTENTION),
             "non tenu": ("budget non tenu", CRITIQUE)}
AV_BRANCHE = {"voit_la_marque": BON, "partage": ATTENTION, "n_intercepte_pas": CRITIQUE}
AV_POSITION = {"confirmee": BON, "sans_effet": ATTENTION, "non_confirmee": CRITIQUE}
AV_CONTOUR = {"confirmee": BON, "coute": CRITIQUE, "non_confirmee": ATTENTION}
AV_CHAINE_V2 = {"tenue": BON, "tenue_pour_la_chaine": ATTENTION, "non_tenue": CRITIQUE}
AV_REPETITIONS = {repetitions.PLUS_RAPIDE: ("plus rapide sur la machine dédiée", BON),
                  repetitions.PLUS_LENTE: ("plus lente sur la machine dédiée", ATTENTION),
                  repetitions.PAS_DE_DIFFERENCE_MESURABLE: ("pas de différence mesurable", NEUTRE),
                  repetitions.PARTAGE: ("résultat partagé", NEUTRE), repetitions.INCOMPLETE: ("lecture incomplète", NEUTRE)}
AV_FLUX = {flux_cameras.TENU: BON, flux_cameras.SUIVI: ATTENTION, flux_cameras.NON_SUIVI: CRITIQUE,
           flux_cameras.INCOMPLETE: NEUTRE}
AV_PIXELS = {      # les mots de la grille du protocole, tels quels
    moins_de_pixels.INCOMPLETE: ("incomplète", NEUTRE),
    moins_de_pixels.VERDICTS_CHANGES: ("verdicts changés", CRITIQUE),
    moins_de_pixels.PAS_PLUS_RAPIDE: ("pas plus rapide", ATTENTION),
    moins_de_pixels.PLUS_RAPIDE_BUDGET_TENU: (
        "plus rapide, mêmes verdicts, budget tenu de la livraison au résultat", BON),
    moins_de_pixels.PLUS_RAPIDE_BUDGET_DEPASSE: (
        "plus rapide, mêmes verdicts, budget dépassé de la livraison au résultat", ATTENTION)}


AV_PIXELS_PLIS = {pixels_plis.CONFIRMEE: BON, pixels_plis.NON_CONFIRMEE: CRITIQUE, pixels_plis.INCOMPLETE: NEUTRE}
AV_PIXELS_REENTRAINE = {pixels_reentraine.CONFIRMEE: BON, pixels_reentraine.NON_CONFIRMEE: CRITIQUE,
                        pixels_reentraine.INCOMPLETE: NEUTRE}
AV_UN_SEUL_APPEL = {un_seul_appel.TENU: BON, un_seul_appel.PLUS_COURT: ATTENTION, un_seul_appel.PAS_PLUS_COURT: CRITIQUE,
                    un_seul_appel.NON_SUIVI: CRITIQUE, un_seul_appel.INCOMPLETE: NEUTRE}
AV_PLUSIEURS = AV_UN_SEUL_APPEL        # les étapes 16 à 19 lisent chaque traitement avec la grille de l'étape 15
AV_RECADRAGE_FILS = {recadrage_fils.PLUS_COURT_TENU: BON, recadrage_fils.PLUS_COURT: ATTENTION,
                     recadrage_fils.PAS_PLUS_COURT: CRITIQUE, recadrage_fils.NON_SUIVI: CRITIQUE,
                     recadrage_fils.INCOMPLETE: NEUTRE}
AV_TRAITEMENT_PLIS = {traitement_plis.CONFIRME_TENU: BON, traitement_plis.CONFIRME_DEPASSE: ATTENTION,
                      traitement_plis.NON_CONFIRME: CRITIQUE, traitement_plis.INCOMPLETE: NEUTRE}
AV_TRAITEMENT_ADOPTE = {traitement_adopte.ADOPTE: BON, traitement_adopte.NON_ADOPTE: CRITIQUE,
                        traitement_adopte.INCOMPLETE: NEUTRE}


def _av_surveillance(m):
    """Étape 1 : ce que le premier scénario du cycle a fait seul, fenêtre par fenêtre."""
    s, fenetres = m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['scenario']}"), m.lire(f"{DOSSIER_CYCLE}/{FICHIERS['fenetres']}")
    if not s or not fenetres:
        return None
    evenements = s["evenements"]
    derive = [f["numero"] for f in fenetres if f["constat"]["derive_forte"]]

    def fenetre(sorte, depuis=0):
        return next((e["fenetre"] for e in evenements if e["type"] == sorte and e["fenetre"] >= depuis), None)
    retour = next((e for e in evenements if e["type"] == "retour_arriere"), None)
    forcee = next((e["fenetre"] for e in evenements
                   if retour and e["type"] == "promotion_forcee" and e["vers"] == retour["de"]), None)
    alerte = fenetre("alerte", derive[0]) if derive else None
    complet = bool(derive and alerte and retour)
    return {"etat": BON if complet else ATTENTION,
            "lecture": "dérive repérée, version dégradée retirée" if complet else "scénario sans retour arrière",
            "fenetres": len(fenetres), "pieces_par_fenetre": s["flux"]["taille_fenetre"],
            "versions": [f["version"] for f in fenetres], "derive": derive, "alerte": alerte,
            "demande": fenetre("demande_reentrainement", derive[0]) if derive else None, "refus": fenetre("refus"),
            "promotion_forcee": forcee, "retour_arriere": retour and retour["fenetre"],
            "retiree": retour and retour["de"], "retablie": retour and retour["vers"]}


def _av_poids(_):
    """Étape 2 : les poids publiés à part, version par version, d'après la liste que le dépôt versionne
    (configs/poids_publies.json, tenue à chaque publication : ce n'est pas un fichier de mesures)."""
    versions = json.loads((RACINE / "configs" / "poids_publies.json").read_text())["versions"]
    return {"etat": BON, "lecture": "des mesures qu'on refait sans entraîner",
            "versions": [{"nom": nom, "fichiers": len(v["fichiers"]),
                          "octets": sum(f["octets"] for f in v["fichiers"].values())} for nom, v in versions.items()]}


def _av_reentrainement(m):
    """Étape 3 : les pièces au défaut qui arrive, jugées par le modèle de départ puis par la version réentraînée."""
    s = _re_lire(m, "scenario")
    if not s or s.get("arret") or not s["reentrainements"]:
        return None
    nouvelles, r = _re_au_nouveau_defaut(m, s), s["reentrainements"][-1]
    if not nouvelles:
        return None
    promue = r["suite"].startswith("promue")

    def fenetre(sorte):
        return next((e["fenetre"] for e in s["evenements"] if e["type"] == sorte and e["fenetre"] > 0), None)
    return {"etat": BON if promue else ATTENTION,
            "lecture": "version réentraînée promue par le cycle" if promue else "version réentraînée refusée par la porte",
            "defaut": _re_classes(s)[1], "fenetres": s["flux"]["fenetres"], "promue": promue,
            "avant": list(_re_acceptees(nouvelles, s["porte"][0]["version"])),
            "apres": list(_re_acceptees(nouvelles, r["version"])) if promue else None,
            "alerte": fenetre("alerte"), "demande": fenetre("demande_reentrainement"),
            "reentrainement": fenetre("reentrainement"), "promotion": fenetre("promotion") if promue else None,
            "duree_min": r["entrainement"]["duree_totale_min"]}


def _av_branche(lus):
    """Étapes 4 et 6 : ce qu'une branche d'anomalies fait de la pièce à marque d'encre, des pièces conformes du test,
    et où tombe sa zone la plus anormale. `lus` : ce que rend `_an_lire` ou `_dn_lire`."""
    _, base, conclusion, _ = lus
    if not base or not conclusion:
        return None
    c, encre = conclusion[PRINCIPALE], base["encre"]
    return {"interceptes": [c["interceptes"], c["passages_de_la_piece"]],
            "conformes_rejetees": [c["conformes_du_test_rejetees"], c["conformes_du_test"]],
            "sur_l_encre": [encre["sur_l_encre"], encre["images"]], "conclusion": c["conclusion"]}


def _av_anomalies(m):
    f = _av_branche(_an_lire(m))
    return f and {"etat": AV_BRANCHE[f["conclusion"]], "lecture": LIBELLES_LECTURE[f["conclusion"]], "methode": "PatchCore",
                  **f}


def _av_dinomaly(m):
    f = _av_branche(_dn_lire(m))
    return f and {"etat": AV_BRANCHE[f["conclusion"]], "lecture": LIBELLES_LECTURE[f["conclusion"]], "methode": "Dinomaly",
                  **f, "avant": _av_branche(_an_lire(m))}


def _av_coreml(m):
    """Étape 5 : la latence de la chaîne avec chaque variante du banc Core ML, face au budget de cadence."""
    banc, lecture = _jo_coreml(m)
    if not banc:
        return None
    citee = (lecture["sous_le_budget_avec_d_autres_verdicts"][0] if lecture["lecture"] == "partagé"
             else lecture["variante_citee"])
    mesurees = {cle: v for cle, v in banc["variantes"].items() if v.get("latence")}
    a = mesurees[citee].get("accord_avec_la_reference")
    return {"etat": AV_COREML[lecture["lecture"]][1], "lecture": AV_COREML[lecture["lecture"]][0],
            "materiel": banc["materiel"], "budget": mesurees[citee]["latence"]["budget_ms_par_image"],
            "citee": _rep_nom(banc["moteur"], citee),
            "variantes": [{"nom": _rep_nom(banc["moteur"], cle), "reference": cle == REFERENCE, "citee": cle == citee,
                           "mediane": v["latence"]["chaine_sans_lecture"]["mediane"],
                           "p95": v["latence"]["chaine_sans_lecture"]["p95"]} for cle, v in mesurees.items()],
            "verdicts": [a["verdicts_identiques"], a["passages"]] if a else None}


def _av_position(m):
    """Étape 7 : la règle « un défaut ne compte que s'il est sur la pièce », dans les plis officiels."""
    _, r = _po_lire(m)
    if not r:
        return None
    b = r["bilan"]
    return {"etat": AV_POSITION[r["lecture"]], "lecture": LIBELLES_POSITION[r["lecture"]], "plis": b["plis"],
            "defectueuses": [b["defectueuses_interceptees_sans"],
                             b["defectueuses_interceptees_sans"] - b["defectueuses_perdues"] + b["defectueuses_gagnees"],
                             b["defectueuses_jugees"]],
            "perdues": b["defectueuses_perdues"],
            "conformes_rejetees": [b["conformes_rejetees_sans"], b["conformes_rejetees_avec"], b["conformes"]]}


def _av_contour(m):
    """Étape 8 : le score du passage conforme que la branche rejette, avec la boîte puis avec le seul contour."""
    mesure = tomllib.loads(PROTOCOLE_CONTOUR.read_text())["mesure"]
    r = m.lire(f"{mesure['decoupage']}/{mesure['dossier']}/{mesure['rapport']}", commun=True)
    if not r:
        return None
    c = r["connu"]
    return {"etat": AV_CONTOUR[r["lecture"]], "lecture": LIBELLES_CONTOUR[r["lecture"]], "score_boite": c["score_boite"],
            "score": c["score"], "seuil": c["seuil"], "seuil_boite": r["seuil"]["boite"]["seuil"],
            "rejete": c["verdict"] == NOK,
            "verdicts_changes": sum(p["verdict"] != p["verdict_boite"] for p in r["passages_test"])}


def _av_chaine_v2(m):
    """Étape 9 : la version 2 de la chaîne à côté de la version 1, sur le test, et partout où le dépôt rend un verdict."""
    _, r = _v2_lire(m)
    if not r:
        return None
    e, moteurs, pieces = r["evaluation"], r["controles"]["moteurs"], r["pieces"]
    return {"etat": AV_CHAINE_V2[r["lecture"]], "lecture": LIBELLES_CHAINE_V2[r["lecture"]],
            "conformes": [e[V1]["ok_acceptees"], e[V2]["ok_acceptees"], e[V2]["ok"]],
            "defectueuses": [_v2_comptes(e[V1])[0], _v2_comptes(e[V2])[0], e[V2]["nok"]],
            "jugements": sum(pieces[partie]["jugements"] for partie in PARTIES_CHAINE_V2),
            "perdues": sum(_v2_perdues(pieces).values()),
            "moteurs": [moteurs["variantes"] - len(moteurs["en_dessous"]), moteurs["variantes"]]}


def _av_repetitions(m):
    """Étape 10 : la médiane et le 95e centile de chaque répétition, machine ordinaire puis machine dédiée."""
    _, etape5, s = _rep_lire(m)
    if not s:
        return None
    etats, lue = (repetitions.ORDINAIRE, repetitions.DEDIE), s["variantes"][s["lecture"]["variante"]]
    if not all(lue[chiffre][etat] for chiffre in repetitions.CHIFFRES for etat in etats):
        return None
    tenu = lue.get("tient_le_budget") or {}
    libelle, etat = AV_REPETITIONS[s["lecture"]["etape"]]
    return {"etat": etat, "lecture": libelle, "nom": _rep_nom(etape5["moteur"]["nom"], s["lecture"]["variante"]),
            "budget": s["budget_ms_par_image"],
            **{chiffre: {e: lue[chiffre][e] for e in etats} for chiffre in repetitions.CHIFFRES},
            "budget_tenu": [sum(tenu.values()), sum(s["repetitions_mesurees"].values())]}


def _av_flux(m):
    """Étape 11 : de la livraison de l'image au résultat, les trois caméras livrant au même instant."""
    protocole, etape5, s = _flux_lire(m)
    if not s:
        return None
    lecture = s["lecture"]
    lue = s["combinaisons"][f"{lecture['traitement']}/{lecture['arrivee']}"]
    if not lue["mesurees"] or not lue["total_par_rang_de_service"]:
        return None
    decalee = s["combinaisons"].get(f"{lecture['traitement']}/decalee") or {}
    return {"etat": AV_FLUX[lecture["etape"]], "lecture": FLUX_EN_BREF[lecture["etape"]],
            "nom": _flux_nom(protocole, etape5, lecture["traitement"]), "repetitions": lue["mesurees"],
            "budget": s["budget_ms_par_image"], "periode": s["periode_ms"], "rangs": lue["total_par_rang_de_service"],
            "mediane": lue["total"]["mediane"], "p95": lue["total"]["p95"], "max": lue["total"]["max"],
            "calcul": lue["calcul"]["mediane"], "perdues": sum(lue["images"]["ecartees_tampon_plein"]),
            "decalee_p95": (decalee.get("total") or {}).get("p95") or None}


def _av_pixels(m):
    """Étape 12 : la chaîne que la grille lit, à côté de sa référence, une image à la fois puis dans le flux."""
    _, etape5, s = _pixels_lire(m)
    if not s:
        return None
    lecture = s["lecture"]
    lue, reference = s["chaines"][lecture["chaine"]], s["chaines"][lecture["reference"]]
    rejeu = s["flux"][lecture["chaine"]]
    if lecture["etape"] == moins_de_pixels.INCOMPLETE or not (lue["mediane"] and reference["mediane"]):
        return None
    libelle, etat = AV_PIXELS[lecture["etape"]]
    return {"etat": etat, "lecture": libelle, "nom": _variante(etape5["moteur"]["nom"], s["variante"]),
            "repetitions": s["repetitions_prevues"], "budget": s["budget_ms_par_image"], "periode": s["periode_ms"],
            "passages": s["passages_de_test"],
            "reference": {"tailles": reference["tailles"], "mediane": reference["mediane"], "p95": reference["p95"]},
            "lue": {"tailles": lue["tailles"], "mediane": lue["mediane"], "p95": lue["p95"],
                    "verdicts_identiques": lue["verdicts_identiques"]},
            "flux_p95": rejeu["total"]["p95"] or None, "flux_suivi": rejeu["lecture"] == flux_cameras.SUIVI,
            "plus_rapide": lecture["etape"] in PIXELS_ADOPTABLES}


def _av_pixels_plis(m):
    """Étape 13 : dans les plis officiels, la chaîne à 320 px face à la chaîne à 640 px."""
    protocole, etape5, r = _plis320_lire(m)
    if not r or r["lecture"]["etape"] == pixels_plis.INCOMPLETE:
        return None
    lecture, b = r["lecture"]["etape"], r["bilan"][r["chaines"]["lue"]]
    tailles = {qui: dict(zip(pixels_plis.ETAPES, moins_de_pixels.tailles(r["chaines"][qui]))) for qui in ("reference", "lue")}
    # les plis jugent les mêmes passages défectueux : leurs jugements se comptent, les passages aussi
    defectueux = {p["cle"] for juge in r["plis"].values() for p in juge["chaines"][r["chaines"]["reference"]]["passages"]
                  if p["verite"] == NOK}
    return {"etat": AV_PIXELS_PLIS[lecture], "lecture": LIBELLES_PIXELS_PLIS[lecture],
            "nom": _variante(etape5["moteur"]["nom"], r["variante"]), "plis": b["plis"], "tailles": tailles,
            "passages_defectueux": len(defectueux),
            "defectueuses": [b["defectueuses_interceptees_reference"], b["defectueuses_interceptees"], b["defectueuses_jugees"]],
            "defectueuses_perdues": b["defectueuses_perdues"], "defectueuses_gagnees": b["defectueuses_gagnees"],
            "conformes": [b["conformes_acceptees_reference"], b["conformes_acceptees"], b["conformes"]],
            "conformes_perdues": b["conformes_perdues"], "conformes_retablies": b["conformes_retablies"]}


def _av_pixels_reentraine(m):
    """Étape 14 : dans les découpages réunis, la chaîne à 320 px face à la chaîne à 640 px, sans réentraînement puis
    avec son étape 2 réentraînée."""
    protocole, etape5, r = _reentraine_lire(m)
    if not r or r["lecture"]["etape"] == pixels_reentraine.INCOMPLETE:
        return None
    chaines, lecture = r["chaines"], r["lecture"]["etape"]
    lue, reference, b = chaines["lue"], chaines["reference"], r["bilan"][chaines["lue"]]
    # les découpages jugent en partie les mêmes passages : leurs jugements se comptent, les passages aussi
    passages = {p["cle"]: p["verite"] for juge in r["decoupages"].values() for p in juge["chaines"][reference]["passages"]}

    def comptes(bilan):
        return {"defectueuses": bilan["defectueuses_interceptees"], "conformes": bilan["conformes_acceptees"],
                **{cle: bilan[cle] for cle in (*pixels_reentraine.PERDUES, *pixels_reentraine.A_COTE)}}
    # la chaîne non réentraînée ne se met à côté que si elle a été jugée dans les mêmes découpages
    sans = next((r["bilan"][c] for c in chaines["a_cote"] if r["bilan"].get(c, {}).get("decoupages") == b["decoupages"]), None)
    return {"etat": AV_PIXELS_REENTRAINE[lecture], "lecture": LIBELLES_PIXELS_REENTRAINE[lecture],
            "nom": _variante(etape5["moteur"]["nom"], r["variante"]), "decoupages": b["decoupages"],
            "plis": sum(d != protocole["decoupages"]["principal"] for d in r["decoupages"]),
            "taille": protocole["entrainement"]["taille"], "taille_reference": moins_de_pixels.tailles(reference)[1],
            "passages_defectueux": sum(v == NOK for v in passages.values()),
            "passages_conformes": sum(v == OK for v in passages.values()),
            "defectueuses_jugees": b["defectueuses_jugees"], "conformes_jugees": b["conformes"],
            "reference": {"defectueuses": b["defectueuses_interceptees_reference"],
                          "conformes": b["conformes_acceptees_reference"]},
            "sans": comptes(sans) if sans else None, "reentrainee": comptes(b)}


def _av_un_seul_appel(m):
    """Étape 15 : le total d'une image, de sa livraison au résultat, une image à la fois puis les images d'un même
    instant en un seul appel, dans les mêmes répétitions."""
    _, fusion, etape5, s = _appel_lire(m)
    if not s or s["lecture"]["etape"] == un_seul_appel.INCOMPLETE:
        return None
    lecture = s["lecture"]
    lue, reference = _appel_les_deux(s)

    def chiffres(c):
        complets = ((c.get("instants") or {}).get(un_seul_appel.COMPLETS) or {}).get("total") or {}
        return {"mediane": c["total"]["mediane"], "p95": c["total"]["p95"], "complets_p95": complets.get("p95") or None}
    return {"etat": AV_UN_SEUL_APPEL[lecture["etape"]], "lecture": LIBELLES_UN_SEUL_APPEL[lecture["etape"]],
            "nom": _variante(etape5["moteur"]["nom"], lue["moteur"]), "repetitions": lue["mesurees"],
            "budget": s["budget_ms_par_image"], "lot_max": fusion["traitements"][lecture["traitement"]]["lot_max"],
            "plus_court": lecture["plus_court"], "perdues": sum(lue["images"]["ecartees_tampon_plein"]),
            "en_un_appel": chiffres(lue), "une_a_la_fois": chiffres(reference)}


def _av_plusieurs(m, etape, etats=AV_PLUSIEURS):
    """Étapes 16 à 20 : le total d'une image, de sa livraison au résultat, avec la référence puis avec chaque
    traitement de l'étape, dans les mêmes répétitions. `etats` : l'état que chaque lecture de la grille donne à la
    fiche; l'étape qui a sa propre grille donne les siens, et ses mots (« en_bref »)."""
    _, fusion, etape5, s = _plusieurs_lire(m, etape)
    if not s or s["lecture"]["etape"] == un_seul_appel.INCOMPLETE:
        return None
    lecture, en_bref = s["lecture"], etape.get("en_bref", PLUSIEURS_EN_BREF)
    reference, lus = _plusieurs_les_traitements(s)

    def chiffres(nom, c):
        complets = ((c.get("instants") or {}).get(un_seul_appel.COMPLETS) or {}).get("total") or {}
        return {"titre": etape["noms"][nom], "mediane": c["total"]["mediane"], "p95": c["total"]["p95"],
                "complets_p95": complets.get("p95") or None, "perdues": sum(c["images"]["ecartees_tampon_plein"])}
    return {"etat": etats[lecture["etape"]], "lecture": etape["libelles"][lecture["etape"]],
            "nom": _variante(etape5["moteur"]["nom"], reference["moteur"]), "repetitions": reference["mesurees"],
            "budget": s["budget_ms_par_image"], "cameras": fusion["flux"]["cameras"],
            "reference": chiffres(lecture["reference"], reference),
            "traitements": [{**chiffres(nom, c), "lecture": en_bref[lecture["traitements"][nom]["lecture"]],
                             "etat": etats[lecture["traitements"][nom]["lecture"]],
                             "plus_court": lecture["traitements"][nom]["plus_court"],
                             "memes_verdicts": c["conditions"]["memes_verdicts"]} for nom, c in lus.items()]}


def _av_lot_exporte(m):
    return _av_plusieurs(m, ETAPE_16)


def _av_copies_du_moteur(m):
    return _av_plusieurs(m, ETAPE_17)


def _av_copies_a_320(m):
    return _av_plusieurs(m, ETAPE_18)


def _av_parts_du_calcul(m):
    """Étape 19 : les faits des étapes 16 à 18 pour le décodage décalé face à la référence, et, à côté, le calcul
    d'une image et ses trois familles dans les trois exécutions, avec ce que trois copies ajoutent."""
    faits = _av_plusieurs(m, ETAPE_19)
    if not faits:
        return None
    _, _, etape5, s = _plusieurs_lire(m, ETAPE_19)
    reference, _ = _plusieurs_les_traitements(s)
    # les trois traitements chargent la chaîne dont l'étape 1 passe à 320 px : le moteur porte le nom de la variante
    faits["nom"] = _variante(etape5["moteur"]["nom"], reference["moteur"].rsplit("_", 1)[0])
    trois = _parts_du_calcul_les_trois(s)
    if trois:
        familles = (parts_du_calcul.CALCUL, *parts_du_calcul.FAMILLES)
        faits["parts"] = {
            **{cle: {part: c["parts"][part] for part in familles}
               for cle, c in zip(("une_copie", "reference", "decale"), trois)},
            "allongement": {part: s["parts"]["allongement"][part] for part in familles},
            "retire": {part: s["parts"]["retire"][part] for part in familles}}
    return faits


RECADRAGE_FILS_FAITS = (recadrage_fils.CALCUL, recadrage_fils.RECADRAGE, parts_du_calcul.MOTEUR)


def _av_recadrage_fils(m):
    """Étape 20 : les faits des étapes 16 à 19 pour le recadrage sur plusieurs fils face à la référence, avec la
    grille de l'étape, et, à côté, le calcul d'une image, son recadrage et ses appels au moteur dans les deux
    exécutions, avec ce que plusieurs fils retirent."""
    faits = _av_plusieurs(m, ETAPE_20, AV_RECADRAGE_FILS)
    if not faits:
        return None
    _, _, etape5, s = _plusieurs_lire(m, ETAPE_20)
    reference, _ = _plusieurs_les_traitements(s)
    # les deux traitements chargent la chaîne dont l'étape 1 passe à 320 px : le moteur porte le nom de la variante
    faits["nom"] = _variante(etape5["moteur"]["nom"], reference["moteur"].rsplit("_", 1)[0])
    deux = _recadrage_fils_les_deux(s)
    if deux:
        faits["parts"] = {**{cle: {part: c["parts"][part] for part in RECADRAGE_FILS_FAITS}
                             for cle, c in zip(("reference", "fils"), deux)},
                          "retire": {part: s["parts"]["retire"][part] for part in RECADRAGE_FILS_FAITS}}
    return faits


def _av_traitement_plis(m):
    """Étape 21 : dans chaque pli, le total d'une image avec la chaîne publiée puis avec le traitement proposé, et la
    lecture du pli; puis les plis réunis. Rien tant que la lecture est incomplète."""
    protocole, etape5, s = _traitement_plis_lire(m)
    if not s or s["lecture"]["etape"] == traitement_plis.INCOMPLETE:
        return None
    lecture, plis = s["lecture"], []
    for pli in s["plis_prevus"]:
        reference, lu = _traitement_plis_les_deux(s, pli)
        plis.append({"pli": _po_pli(pli), "passages": s["plis"][pli]["passages"],
                     "lecture": TRAITEMENT_PLIS_EN_BREF[lecture["plis"][pli]], "etat": AV_TRAITEMENT_PLIS[lecture["plis"][pli]],
                     **{cle: {chiffre: c["total"][chiffre] for chiffre in ("mediane", "p95")}
                        for cle, c in (("reference", reference), ("traitement", lu))},
                     "memes_verdicts": sum(lu["memes_verdicts"]), "attendus": s["plis"][pli]["passages"] * lu["mesurees"]})
    e_reference, e_lu = (s["ensemble"][lecture[cle]] for cle in ("reference", "traitement"))
    return {"etat": AV_TRAITEMENT_PLIS[lecture["etape"]], "lecture": LIBELLES_TRAITEMENT_PLIS[lecture["etape"]],
            "nom": _variante(etape5["moteur"]["nom"], reference["moteur"]), "repetitions": s["repetitions_prevues"],
            "budget": s["budget_ms_par_image"], "cameras": protocole["instants_complets"]["images"],
            "titres": {"reference": TITRE_REFERENCE_PLIS, "traitement": TITRE_TRAITEMENT_PLIS}, "plis": plis,
            "ensemble": {**{cle: {chiffre: [e["total"][chiffre]["min"], e["total"][chiffre]["max"]] for chiffre in ("mediane", "p95")}
                            for cle, e in (("reference", e_reference), ("traitement", e_lu))},
                         "passages": e_lu["passages"], "memes_verdicts": e_lu["memes_verdicts"],
                         "perdues": e_reference["images_ecartees"] + e_lu["images_ecartees"]}}


def _av_traitement_adopte(m):
    """Étape 22 : le total d'une image avec le rejeu fixé, pour le point de départ, la chaîne publiée avec Core ML et
    le traitement; la latence de l'inspection en direct lancée avec le traitement; et la lecture. Rien tant que la
    lecture est incomplète."""
    _, _, s = _traitement_adopte_lire(m)
    if not s or s["lecture"]["etape"] == traitement_adopte.INCOMPLETE:
        return None
    lecture, trois, controle = s["lecture"], _traitement_adopte_les_trois(s), s["controle"]
    lu = trois[2]
    return {"etat": AV_TRAITEMENT_ADOPTE[lecture["etape"]], "lecture": LIBELLES_TRAITEMENT_ADOPTE[lecture["etape"]],
            "repetitions": s["repetitions_prevues"], "budget": s["budget_ms_par_image"], "passages": s["passages"],
            "traitements": [{"titre": titre, "lu": c is lu, **{chiffre: c["total"][chiffre] for chiffre in ("mediane", "p95")}}
                            for titre, c in zip(TITRES_TRAITEMENT_ADOPTE, trois)],
            "controle": {**{chiffre: controle["latence_ms"][chiffre] for chiffre in ("mediane", "p95")},
                         "passages": controle["passages"], "memes_verdicts": controle["memes_verdicts"],
                         "perdues": controle["images"]["ecartees_tampon_plein"],
                         "etat": BON if controle["tenu"] else CRITIQUE},
            "memes_verdicts": sum(lu["memes_verdicts"]), "attendus": s["passages"] * lu["mesurees"],
            "perdues": sum(lu["images"]["ecartees_tampon_plein"])}


def _av_bilan(m):
    """Le chemin parcouru, d'un coup d'œil : pour chaque étape mesurée, son numéro, son titre court et sa lecture."""
    etapes = [{"numero": numero, "titre": TITRES_AVANCEES[numero], "etat": f["etat"], "lecture": f["lecture"]}
              for numero, lire in FAITS_AVANCEES.items() for f in [lire(m)] if f]
    return {"etapes": etapes} if etapes else None


TITRES_AVANCEES = {1: "Surveiller le modèle après le déploiement", 2: "Des chiffres que chacun peut vérifier",
                   3: "Le cycle réentraîne pour de bon", 4: "Une branche d'anomalies : PatchCore",
                   5: "Le budget de cadence avec Core ML", 6: "Le défaut jamais vu avec Dinomaly",
                   7: "Un défaut ne compte que sur la pièce", 8: "La branche ne note que la pièce",
                   9: "La chaîne, version 2", 10: "La latence avec Core ML, répétée",
                   11: "Les trois caméras livrent ensemble", 12: "La chaîne avec moins de pixels",
                   13: "La chaîne à 320 px dans les plis", 14: "Le détecteur réentraîné à 320 px",
                   15: "Trois images en un seul appel", 16: "Un modèle exporté pour trois images",
                   17: "Une copie du moteur par caméra", 18: "Une copie par caméra, l'étape 1 à 320 px",
                   19: "Ce qui s'allonge avec trois copies", 20: "Le recadrage sur plusieurs fils",
                   21: "Le traitement proposé dans les plis", 22: "L'adoption du traitement"}
FAITS_AVANCEES = {1: _av_surveillance, 2: _av_poids, 3: _av_reentrainement, 4: _av_anomalies, 5: _av_coreml,
                  6: _av_dinomaly, 7: _av_position, 8: _av_contour, 9: _av_chaine_v2, 10: _av_repetitions,
                  11: _av_flux, 12: _av_pixels, 13: _av_pixels_plis, 14: _av_pixels_reentraine,
                  15: _av_un_seul_appel, 16: _av_lot_exporte, 17: _av_copies_du_moteur, 18: _av_copies_a_320,
                  19: _av_parts_du_calcul, 20: _av_recadrage_fils, 21: _av_traitement_plis,
                  22: _av_traitement_adopte}


def faits_des_avancees(m):
    """{nom de figure: faits}, pour chaque figure dont les mesures existent : « bilan », puis « etape1 », « etape2 »...
    C'est ce que scripts/tracer_journal.py dessine, et ce que les blocs du README écrivent : une seule lecture des
    fichiers de mesures pour les deux. Les faits passent par JSON pour se comparer à ceux qu'une figure a dessinés."""
    faits = {"bilan": _av_bilan(m), **{f"etape{numero}": lire(m) for numero, lire in FAITS_AVANCEES.items()}}
    return {nom: json.loads(json.dumps(f)) for nom, f in faits.items() if f}


def _av_fenetre(n):
    return f"la fenêtre {n}"


def _av_plage(valeurs):
    """« 14,1 à 15,1 ms » : la plus petite et la plus grande valeur des répétitions."""
    return _flux_plage(valeurs)


def _av_texte_1(f):
    texte = (f"**Mesuré**, sur un scénario rejoué {EN_LABORATOIRE} ({f['fenetres']} fenêtres de {f['pieces_par_fenetre']} "
             "pièces).")
    if f["derive"]:
        texte += f" La dérive des images est repérée sans étiquette dès {_av_fenetre(f['derive'][0])}"
        if f["alerte"]:
            texte += f" : alerte à {_av_fenetre(f['alerte'])}"
            if f["demande"]:
                texte += f", demande de réentraînement à {_av_fenetre(f['demande'])}"
        texte += "."
    if f["refus"]:
        texte += f" La porte de qualité refuse une version insuffisante avant {_av_fenetre(f['refus'])}."
    if f["retour_arriere"]:
        texte += (" Une version dégradée"
                  + (f", promue à dessein avant {_av_fenetre(f['promotion_forcee'])}," if f["promotion_forcee"] else "")
                  + f" est retirée sans intervention à la fin de {_av_fenetre(f['retour_arriere'])}.")
    return texte


def _av_texte_2(f):
    versions = f["versions"]
    fichiers, octets = sum(v["fichiers"] for v in versions), sum(v["octets"] for v in versions)
    return (f"**Publié.** {pluriel(len(versions), 'version')} de poids ({_liste('`' + v['nom'] + '`' for v in versions)}), "
            f"{pluriel(fichiers, 'fichier')}, {nombre(octets / 1e6, 0)} Mo en tout, chacun avec son empreinte SHA-256. "
            "`python scripts/telecharger_poids.py` refuse un fichier dont l'empreinte ne correspond pas, et les pages "
            "écrivent chaque grandeur avec une seule précision.")


def _av_texte_3(f):
    texte = (f"**Mesuré**, sur un scénario rejoué {EN_LABORATOIRE} ({f['fenetres']} fenêtres). Un défaut jamais vu arrive "
             f"({f['defaut']}) : le modèle de départ accepte {f['avant'][0]} des {f['avant'][1]} pièces qui le portent.")
    if f["alerte"] and f["demande"]:
        texte += (f" Le cycle le remarque (alerte à {_av_fenetre(f['alerte'])}), demande un réentraînement "
                  f"({_av_fenetre(f['demande'])[3:]}) et le lance lui-même.")
    if f["promue"]:
        return texte + (f" La version réentraînée passe la porte de qualité et entre en service avant "
                        f"{_av_fenetre(f['promotion'])} : elle accepte {sur(*f['apres'])} de ces pièces.")
    return texte + " La porte de qualité refuse la version réentraînée : le modèle de départ reste en service."


def _av_phrase_branche(f):
    return (f"{f['methode']} rejette la pièce à marque d'encre à {f['interceptes'][0]} de ses {f['interceptes'][1]} "
            f"passages, et {f['conformes_rejetees'][0]} des {f['conformes_rejetees'][1]} passages conformes du test. Sur "
            f"les {f['sur_l_encre'][1]} images qui font le score de la pièce, la zone la plus anormale touche l'encre "
            f"dans {f['sur_l_encre'][0]}.")


def _av_texte_4(f):
    return f"**Mesuré.** {_av_phrase_branche(f)}"


def _av_texte_5(f):
    reference = next((v for v in f["variantes"] if v["reference"]), None)
    citee = next(v for v in f["variantes"] if v["citee"])
    texte = (f"**Mesuré**, sur {f['materiel']}, pour un budget de {nombre(f['budget'], 1)} ms par image. {citee['nom']} : "
             f"{nombre(citee['mediane'], 1)} ms à la médiane et {nombre(citee['p95'], 1)} ms au 95e centile")
    if reference:
        texte += (f", contre {nombre(reference['mediane'], 1)} ms et {nombre(reference['p95'], 1)} ms pour la référence "
                  "PyTorch remesurée dans la même exécution")
    if f["verdicts"]:
        texte += f"; le verdict de la référence pour {sur(*f['verdicts'])} passages de test"
    return texte + "."


def _av_texte_6(f):
    texte = f"**Mesuré.** {_av_phrase_branche(f)}"
    if f["avant"]:
        a = f["avant"]
        texte += (f" À l'étape 4 : {a['conformes_rejetees'][0]} des {a['conformes_rejetees'][1]} passages conformes "
                  f"rejetés, et l'encre touchée dans {a['sur_l_encre'][0]} image sur {a['sur_l_encre'][1]}.")
    return texte


def _av_texte_7(f):
    sans, avec, jugees = f["defectueuses"]
    rejetees_sans, rejetees_avec, conformes = f["conformes_rejetees"]
    return (f"**Mesuré**, dans les {f['plis']} plis officiels, sans rien réentraîner. Pièces défectueuses interceptées : "
            f"{sur(sans, jugees)} sans la règle, {sur(avec, jugees)} avec elle. Passages conformes rejetés : "
            f"{sur(rejetees_sans, conformes)} sans la règle, {sur(rejetees_avec, conformes)} avec elle.")


def _av_texte_8(f):
    return ("**Mesuré**, sur le passage conforme que la branche rejette. En ne notant que la pièce, son score passe de "
            f"{score(f['score_boite'])} à {score(f['score'])}, pour un seuil de {score(f['seuil'])} : il "
            + ("reste rejeté" if f["rejete"] else "est accepté") + ". "
            + ("Aucun verdict du test ne change." if not f["verdicts_changes"] else
               f"{pluriel(f['verdicts_changes'], 'verdict')} du test "
               f"{'change' if f['verdicts_changes'] == 1 else 'changent'}."))


def _av_texte_9(f):
    c, d, (suivent, variantes) = f["conformes"], f["defectueuses"], f["moteurs"]
    return (f"**Mesuré**, sans rien réentraîner. Sur le test, la version 2 accepte {sur(c[1], c[2])} pièces conformes "
            f"(version 1 : {c[0]}) et intercepte {sur(d[1], d[2])} pièces défectueuses (version 1 : {d[0]}). Sur "
            f"{nombre(f['jugements'])} jugements comparés partout où le dépôt rend un verdict, "
            + ("aucune pièce n'est perdue" if not f["perdues"] else f"{pluriel(f['perdues'], 'pièce perdue', 'pièces perdues')}")
            + f". Du côté des moteurs exportés, {sur(suivent, variantes)} variantes rétablissent le passage conforme.")


def _av_texte_10(f):
    ordinaire, dedie = repetitions.ORDINAIRE, repetitions.DEDIE
    return (f"**Mesuré**, {len(f['mediane'][ordinaire])} répétitions par état de la machine, avec {f['nom']}. Médiane : "
            f"{_av_plage(f['mediane'][ordinaire])} sur la machine ordinaire, {_av_plage(f['mediane'][dedie])} sur la "
            f"machine dédiée. 95e centile : {_av_plage(f['p95'][ordinaire])}, puis {_av_plage(f['p95'][dedie])}. Le budget "
            f"de {nombre(f['budget'], 1)} ms par image est tenu à {sur(*f['budget_tenu'])} répétitions.")


def _av_texte_11(f):
    rangs = "; ".join(f"{FLUX_RANGS.get(rang, f'rang {rang}')}, {_av_plage(valeurs)}" for rang, valeurs in f["rangs"].items())
    texte = (f"**Mesuré**, {pluriel(f['repetitions'], 'répétition')}, avec {f['nom']}, les trois caméras livrant au même "
             f"instant. Total à la médiane selon le rang de service de l'image : {rangs}. 95e centile du total : "
             f"{_av_plage(f['p95'])}, pour un budget de {nombre(f['budget'], 1)} ms par image et une image par caméra "
             f"toutes les {nombre(f['periode'], 1)} ms. "
             + ("Aucune image perdue." if not f["perdues"] else f"{pluriel(f['perdues'], 'image perdue', 'images perdues')}."))
    if f["decalee_p95"]:
        texte += (f" Contrôle simulé, caméras décalées : {_av_plage(f['decalee_p95'])} au 95e centile, sans rien conclure "
                  "pour une ligne réelle.")
    return texte


def _av_texte_12(f):
    lue, reference = f["lue"], f["reference"]
    memes = all(v == f["passages"] for v in lue["verdicts_identiques"])
    texte = (f"**Mesuré**, {pluriel(f['repetitions'], 'répétition')}, avec {f['nom']}, sans rien réentraîner. Avec l'étape 1 "
             f"de la chaîne à {lue['tailles']['etape1']} px et l'étape 2 inchangée : médiane de {_av_plage(lue['mediane'])} "
             f"contre {_av_plage(reference['mediane'])} pour la chaîne à {reference['tailles']['etape1']} px, 95e centile "
             f"de {_av_plage(lue['p95'])} contre {_av_plage(reference['p95'])}; "
             + (f"les {f['passages']} verdicts de la référence à chaque répétition." if memes else
                f"{_pixels_compte(lue['verdicts_identiques'], f['passages'])} verdicts de la référence."))
    if f["plus_rapide"] and f["flux_p95"]:
        texte += (f" Les trois caméras ensemble, le 95e centile du total {_pixels_va(f['flux_p95'])}, pour un budget de "
                  f"{nombre(f['budget'], 1)} ms par image.")
    return texte


def _av_texte_13(f):
    avant, apres, jugees = f["defectueuses"]
    acceptes_avant, acceptes_apres, conformes = f["conformes"]
    return (f"**Mesuré**, dans les {f['plis']} plis officiels, avec {f['nom']}, sans rien réentraîner : d'autres modèles "
            f"jugent. Les {f['passages_defectueux']} passages défectueux y sont jugés {jugees} fois en tout : la chaîne à "
            f"{f['tailles']['reference']['etape1']} px les intercepte {avant} fois, les deux étapes à "
            f"{f['tailles']['lue']['etape1']} px {apres} fois; "
            f"{_plis320_perte(f['defectueuses_perdues'], nom=('pièce défectueuse', 'pièces défectueuses'))}"
            f"{_plis320_gain(f['defectueuses_gagnees'], 'est interceptée', 'sont interceptées')}. Passages conformes "
            f"acceptés : {sur(acceptes_avant, conformes)}, puis {sur(acceptes_apres, conformes)}; "
            f"{_plis320_perte(f['conformes_perdues'], feminin=False)}"
            f"{_plis320_gain(f['conformes_retablies'], 'est accepté', 'sont acceptés')}.")


def _av_texte_14(f):
    sans, avec, reference = f["sans"], f["reentrainee"], f["reference"]

    def chaines(cle, feminin):
        """« 72 fois sans réentraînement (1 perdue) et 73 fois avec l'étape 2 réentraînée (aucune perdue) »."""
        morceaux = [f"{c[cle]} fois {comment} ({_reentraine_perdues(c[f'{cle}_perdues'], feminin)})"
                    for c, comment in ((sans, "sans réentraînement"), (avec, "avec l'étape 2 réentraînée")) if c]
        return " et ".join(morceaux)
    return (f"**Mesuré**, dans {f['decoupages']} découpages, les {f['plis']} plis officiels et le découpage principal, avec "
            f"{f['nom']} : l'étape 2 y est réentraînée à {f['taille']} px, avec la recette de {f['taille_reference']} px. Les "
            f"{f['passages_defectueux']} passages défectueux y sont jugés {f['defectueuses_jugees']} fois en tout : la "
            f"chaîne à {f['taille_reference']} px les intercepte {reference['defectueuses']} fois; à {f['taille']} px, "
            f"{chaines('defectueuses', True)}. Les {f['passages_conformes']} passages conformes y sont jugés "
            f"{f['conformes_jugees']} fois : acceptés {reference['conformes']} fois à {f['taille_reference']} px; à "
            f"{f['taille']} px, {chaines('conformes', False)}.")


def _av_texte_15(f):
    lots, seule = f["en_un_appel"], f["une_a_la_fois"]
    texte = (f"**Mesuré**, {pluriel(f['repetitions'], 'répétition')}, avec {f['nom']}, les trois caméras livrant au même "
             f"instant. Les images d'un même instant données au moteur en un seul appel : 95e centile du total de "
             f"{_av_plage(lots['p95'])}, contre {_av_plage(seule['p95'])} une image à la fois, dans les mêmes répétitions, "
             f"pour un budget de {nombre(f['budget'], 1)} ms par image; médiane de {_av_plage(lots['mediane'])}, contre "
             f"{_av_plage(seule['mediane'])}. "
             + ("Aucune image perdue." if not f["perdues"] else f"{pluriel(f['perdues'], 'image perdue', 'images perdues')}."))
    if lots["complets_p95"] and seule["complets_p95"]:
        texte += (f" Aux instants où les {f['lot_max']} caméras ont livré une image, hors de la grille : "
                  f"{_av_plage(lots['complets_p95'])} au 95e centile, contre {_av_plage(seule['complets_p95'])}.")
    return texte


def _av_texte_plusieurs(f):
    """Étapes 16 à 18 : la référence puis chaque traitement, au 95e centile du total et à la médiane."""
    reference, traitements = f["reference"], f["traitements"]

    def lu(t):
        change = "" if t["memes_verdicts"] == f["repetitions"] else ", verdicts changés"
        return (f"{t['titre']} : {_av_plage(t['p95'])}, puis {_av_plage(t['mediane'])} (**{t['lecture']}**{change}).")
    perdues = reference["perdues"] + sum(t["perdues"] for t in traitements)
    texte = (f"**Mesuré**, {pluriel(f['repetitions'], 'répétition')}, avec {f['nom']}, les trois caméras livrant au même "
             f"instant, pour un budget de {nombre(f['budget'], 1)} ms par image. Total de la livraison au résultat, au 95e "
             f"centile puis à la médiane. {reference['titre']} : {_av_plage(reference['p95'])}, puis "
             f"{_av_plage(reference['mediane'])}. " + " ".join(lu(t) for t in traitements) + " "
             + ("Aucune image perdue." if not perdues else f"{pluriel(perdues, 'image perdue', 'images perdues')}."))
    if reference["complets_p95"] and all(t["complets_p95"] for t in traitements):
        texte += (f" Aux instants où les {f['cameras']} caméras ont livré une image, hors de la grille, 95e centile : "
                  f"{_av_plage(reference['complets_p95'])} pour la référence, puis "
                  + _liste(_av_plage(t["complets_p95"]) for t in traitements) + ".")
    return texte


def _av_texte_19(f):
    """Étape 19 : la phrase des étapes 16 à 18, puis, hors de la grille, ce que trois copies ajoutent au calcul."""
    texte, parts = _av_texte_plusieurs(f), f.get("parts")
    if not parts:
        return texte
    calcul, moteur, autour, remise = (parts_du_calcul.CALCUL, *parts_du_calcul.FAMILLES)
    return (texte + " Hors de la grille aussi, le calcul d'une image à ces instants, à la médiane : "
            f"{_av_plage(parts['une_copie'][calcul])} avec une seule copie, {_av_plage(parts['reference'][calcul])} avec "
            f"trois. Ce que trois copies ajoutent : {_parts_ecart(parts['allongement'][moteur])} dans les appels au "
            f"moteur, {_parts_ecart(parts['allongement'][autour])} autour des appels, "
            f"{_parts_ecart(parts['allongement'][remise])} pour la remise entre processus.")


def _av_texte_20(f):
    """Étape 20 : la phrase des étapes 16 à 19, puis, hors de la grille, le recadrage et le calcul d'une image sur un
    fil puis sur plusieurs."""
    texte, parts = _av_texte_plusieurs(f), f.get("parts")
    if not parts:
        return texte
    calcul, recadrage = recadrage_fils.CALCUL, recadrage_fils.RECADRAGE
    return (texte + " Hors de la grille aussi, à ces instants, à la médiane : le recadrage prend "
            f"{_av_plage(parts['reference'][recadrage])} sur un fil, {_av_plage(parts['fils'][recadrage])} sur plusieurs; "
            f"le calcul d'une image, {_av_plage(parts['reference'][calcul])} puis {_av_plage(parts['fils'][calcul])}.")


def _av_texte_21(f):
    """Étape 21 : les plis réunis, la chaîne publiée puis le traitement proposé, puis chaque pli avec sa lecture."""
    ensemble, titres = f["ensemble"], f["titres"]
    texte = (f"**Mesuré**, dans les {len(f['plis'])} plis officiels, {pluriel(f['repetitions'], 'répétition')} par pli, avec "
             f"{f['nom']} et les modèles de chaque pli, les trois caméras livrant au même instant, pour un budget de "
             f"{nombre(f['budget'], 1)} ms par image. Total de la livraison au résultat sur les plis réunis, au 95e centile "
             "puis à la médiane. "
             + " ".join(f"{titres[cle]} : {_av_plage(ensemble[cle]['p95'])}, puis {_av_plage(ensemble[cle]['mediane'])}."
                        for cle in ("reference", "traitement"))
             + " Pli par pli, au 95e centile, la chaîne publiée puis le traitement proposé : "
             + "; ".join(f"{pli['pli']}, {_av_plage(pli['reference']['p95'])} puis {_av_plage(pli['traitement']['p95'])} "
                         f"(**{pli['lecture']}**)" for pli in f["plis"])
             + ". Passages qui reçoivent le verdict attendu avec le traitement proposé, toutes répétitions comptées : "
             f"{sur(ensemble['memes_verdicts'], ensemble['passages'])}. ")
    perdues = ensemble["perdues"]
    return texte + ("Aucune image perdue." if not perdues else f"{pluriel(perdues, 'image perdue', 'images perdues')}.")


def _av_texte_22(f):
    """Étape 22 : le point de départ, la chaîne publiée avec Core ML puis le traitement, avec le rejeu fixé; puis
    l'inspection en direct lancée avec le traitement."""
    controle = f["controle"]
    texte = (f"**Mesuré**, {pluriel(f['repetitions'], 'répétition')} sur les {f['passages']} passages de test, les trois "
             "caméras livrant au même instant, avec le rejeu fixé, pour un budget de "
             f"{nombre(f['budget'], 1)} ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. "
             + " ".join(f"{t['titre']} : {_av_plage(t['p95'])}, puis {_av_plage(t['mediane'])}." for t in f["traitements"])
             + f" L'inspection en direct lancée avec le traitement : {nombre(controle['p95'], 1)} ms, puis "
               f"{nombre(controle['mediane'], 1)} ms, et {sur(controle['memes_verdicts'], controle['passages'])} verdicts "
               "attendus"
             + ("" if not controle["perdues"] else f", {pluriel(controle['perdues'], 'image perdue', 'images perdues')}")
             + ". Passages qui reçoivent le verdict attendu avec le traitement, toutes répétitions comptées : "
             f"{sur(f['memes_verdicts'], f['attendus'])}. ")
    perdues = f["perdues"]
    return texte + ("Aucune image perdue dans les répétitions." if not perdues else
                    f"{pluriel(perdues, 'image perdue', 'images perdues')} dans les répétitions.")


TEXTES_AVANCEES = {1: _av_texte_1, 2: _av_texte_2, 3: _av_texte_3, 4: _av_texte_4, 5: _av_texte_5, 6: _av_texte_6,
                   7: _av_texte_7, 8: _av_texte_8, 9: _av_texte_9, 10: _av_texte_10, 11: _av_texte_11, 12: _av_texte_12,
                   13: _av_texte_13, 14: _av_texte_14, 15: _av_texte_15,
                   16: _av_texte_plusieurs, 17: _av_texte_plusieurs, 18: _av_texte_plusieurs, 19: _av_texte_19,
                   20: _av_texte_20, 21: _av_texte_21, 22: _av_texte_22}
GRILLE_AVANT_LA_MESURE = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)     # fixée avant la mesure
DESCRIPTIONS_AVANCEES = {
    "bilan": "Le chemin parcouru : chaque étape du journal et la lecture de sa mesure",
    1: "Le scénario du cycle fenêtre par fenêtre : dérive repérée, alerte, version refusée, retour arrière",
    2: "Schéma : les poids publiés, leur empreinte vérifiée, puis les mesures refaites sans entraîner",
    3: "Les pièces au défaut jamais vu : acceptées par le modèle de départ, rejetées par la version réentraînée",
    4: "Ce que la branche d'anomalies PatchCore rejette, et où tombe sa zone la plus anormale",
    5: "Latence de la chaîne avec PyTorch et avec Core ML, face au budget de cadence",
    6: "PatchCore puis Dinomaly : pièces conformes rejetées et images où l'encre est touchée",
    7: "Schéma de la règle : un défaut ne compte que s'il est sur la pièce, et ce qu'elle change dans les plis",
    8: "Le score du passage conforme rejeté, avec la boîte puis avec le seul contour de la pièce, face au seuil",
    9: "Version 1 puis version 2 de la chaîne : pièces conformes acceptées, pièces défectueuses, moteurs exportés",
    10: "La médiane et le 95e centile de chaque répétition, machine ordinaire et machine dédiée, face au budget",
    11: "Trois images livrées au même instant : ce que chacune attend selon son rang de service, face au budget",
    12: "La chaîne avec moins de pixels à côté de sa référence, face au budget",
    13: "Dans les plis : ce que la chaîne à 320 px intercepte et accepte, à côté de la chaîne à 640 px",
    14: "Ce que la chaîne à 320 px intercepte et accepte, sans réentraînement puis avec son étape 2 réentraînée, à "
        "côté de la chaîne à 640 px",
    15: "Le total d'une image, de sa livraison au résultat : une image à la fois, puis les images d'un instant en un "
        "seul appel, face au budget",
    16: "Le total d'une image, de sa livraison au résultat : une image à la fois, puis avec chacun des deux modèles "
        "exportés pour trois images, face au budget",
    17: "Le total d'une image, de sa livraison au résultat : une seule copie du moteur, puis une copie par caméra, "
        "dans trois fils et dans trois processus, face au budget",
    18: "Le total d'une image, de sa livraison au résultat, avec une copie du moteur par caméra : la chaîne à 640 px, "
        "puis l'étape 1 à 320 px, face au budget",
    19: "Le total d'une image avec une copie du moteur par caméra, le rejeu décodant pendant le calcul puis après, face "
        "au budget; dessous, le calcul d'une image avec une seule copie puis avec trois, part par part",
    20: "Le total d'une image avec une copie du moteur par caméra, le recadrage calculé sur un fil puis sur plusieurs, "
        "face au budget; dessous, le calcul d'une image dans les deux cas, avec la part du recadrage",
    21: "Dans chacun des 4 plis officiels, le total d'une image avec la chaîne publiée puis avec le traitement proposé, "
        "face au budget, et la lecture de chaque pli",
    22: "Le total d'une image avec le rejeu fixé, pour le point de départ, la chaîne publiée avec Core ML et le "
        "traitement, puis la latence de l'inspection en direct lancée avec le traitement, face au budget"}


def _av_index(m):
    fichier = m.medias / DOSSIER_AVANCEES / "index.json"
    return json.loads(fichier.read_text()) if fichier.exists() else {}


def _av_figure(m, nom, faits, description, largeur=720):
    """La figure d'une étape, en deux thèmes, seulement si elle a été tracée à partir des faits qu'on lit aujourd'hui
    dans les fichiers de mesures; sinon, la commande qui la retrace."""
    clair = m.chemin_media(DOSSIER_AVANCEES, f"{nom}.png")
    sombre = m.chemin_media(DOSSIER_AVANCEES, f"{nom}_sombre.png")
    if not clair or (_av_index(m).get("figures") or {}).get(nom) != faits:
        return a_mesurer(COMMANDE_AVANCEES, "la figure de cette étape" if nom != "bilan" else "la figure du chemin parcouru")
    return _image_deux_themes(clair, sombre, description, largeur)


def _av_films(m, numero):
    """Les films d'une étape, s'il y en a : des montages faits à part, notés dans la fiche écrite à côté d'eux. Chacun
    paraît en animation, qui joue seule dans la page, avec un lien vers le fichier vidéo. Rien sans le fichier."""
    fichier = m.medias / DOSSIER_AVANCEES / FICHE_FILMS
    films = [f for f in (json.loads(fichier.read_text()) if fichier.exists() else {}).get("films", [])
             if f["etape"] == numero and m.chemin_media(DOSSIER_AVANCEES, f["fichier"])]
    if not films:
        return ""
    images, liens = [], []
    for film in films:
        video = m.chemin_media(DOSSIER_AVANCEES, film["fichier"])
        animation = m.chemin_media(DOSSIER_AVANCEES, Path(film["fichier"]).with_suffix(".webp").name)
        if not animation:
            return "\n\n" + a_mesurer(COMMANDE_FILMS, "l'animation du film de cette étape")
        largeur = 'width="360"' if len(films) == 1 else 'width="48%"'
        images.append(f'<a href="{video}"><img src="{animation}" alt="{film["titre"]}" {largeur}></a>')
        liens.append(f"[▶ {film['titre']}, en vidéo ({nombre(film['duree_s'], 0)} s)]({video})")
    return ('\n\n<p align="center">\n  ' + "\n  ".join(images) + "\n</p>\n\n" + " · ".join(liens)
            + (" · montages faits à part" if len(films) > 1 else " · montage fait à part"))


def _av_etape(m, numero):
    faits = FAITS_AVANCEES[numero](m)
    if not faits:
        return a_mesurer(COMMANDES_AVANCEES[numero], QUOI_AVANCEES[numero])
    faits = json.loads(json.dumps(faits))
    texte = TEXTES_AVANCEES[numero](faits)
    if numero in GRILLE_AVANT_LA_MESURE:
        texte += f" Lecture, selon la grille fixée avant la mesure : **{faits['lecture']}**."
    return (_av_figure(m, f"etape{numero}", faits, DESCRIPTIONS_AVANCEES[numero]) + "\n\n" + texte
            + _av_films(m, numero))


def _av_chemin(m):
    faits = _av_bilan(m)
    if not faits:
        return a_mesurer("python reproduire.py", "les étapes du journal")
    faits = json.loads(json.dumps(faits))
    return _av_figure(m, "bilan", faits, DESCRIPTIONS_AVANCEES["bilan"])


COMMANDES_AVANCEES = {1: COMMANDE_CYCLE, 3: "python reproduire.py --depuis cycle", 4: "python scripts/branche_anomalies.py",
                      5: "python scripts/banc_coreml.py", 6: "python scripts/branche_anomalies_dinomaly.py",
                      7: "python scripts/defaut_sur_la_piece.py", 8: "python scripts/branche_anomalies_contour.py",
                      9: "python scripts/chaine_v2.py", 10: "python scripts/banc_coreml_repete.py dedie",
                      11: "python scripts/banc_flux.py mesurer", 12: "python scripts/banc_pixels.py mesurer",
                      13: "python scripts/banc_pixels_plis.py mesurer",
                      14: "python scripts/banc_pixels_reentraine.py mesurer",
                      15: "python scripts/banc_un_seul_appel.py mesurer",
                      16: "python scripts/banc_lot_exporte.py mesurer",
                      17: "python scripts/banc_copies_du_moteur.py mesurer",
                      18: "python scripts/banc_copies_a_320.py mesurer",
                      19: "python scripts/banc_parts_du_calcul.py mesurer",
                      20: "python scripts/banc_recadrage_fils.py mesurer",
                      21: "python scripts/banc_traitement_plis.py mesurer",
                      22: "python scripts/banc_traitement_adopte.py mesurer"}
QUOI_AVANCEES = {1: "le scénario du cycle MLOps",
                 3: "le second scénario du cycle, où un défaut jamais vu arrive",
                 4: "la branche d'anomalies sur la pièce à marque d'encre",
                 5: "la latence et la justesse de la chaîne avec Core ML",
                 6: "la seconde branche d'anomalies sur la pièce à marque d'encre",
                 7: "la règle « un défaut ne compte que s'il est sur la pièce » dans les plis officiels",
                 8: "la seconde branche d'anomalies quand elle ne note que la pièce",
                 9: "la version 2 de la chaîne à côté de la version 1",
                 10: "la latence de la chaîne avec Core ML, répétée sur la machine ordinaire puis dédiée",
                 11: "la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble",
                 12: "les verdicts et la latence de la chaîne quand ses deux étapes reçoivent moins de pixels",
                 13: "la chaîne à 320 px face à la chaîne à 640 px, dans les plis officiels",
                 14: "la chaîne à 320 px face à la chaîne à 640 px, avec son étape 2 réentraînée à 320 px",
                 15: "la latence de la livraison au résultat quand les trois images d'un instant sont données au moteur "
                     "en un seul appel",
                 16: ETAPE_16["quoi_en_bref"], 17: ETAPE_17["quoi_en_bref"], 18: ETAPE_18["quoi_en_bref"],
                 19: ETAPE_19["quoi_en_bref"], 20: ETAPE_20["quoi_en_bref"], 21: QUOI_TRAITEMENT_PLIS_EN_BREF,
                 22: QUOI_TRAITEMENT_ADOPTE_EN_BREF}
SECTIONS_AVANCEES = {"chemin": _av_chemin, **{f"etape{numero}": (lambda m, n=numero: _av_etape(m, n))
                                              for numero in FAITS_AVANCEES}}


def bloc_avancees(m, section=None):
    """Les étapes du journal en images, dans le README (« chemin » par défaut : le chemin parcouru d'un coup d'œil;
    « etapeN » : la figure d'une étape, ce qu'elle a mesuré, et ses films). Rien n'y est écrit sans fichier de mesures,
    et une figure ne paraît que si elle a été tracée à partir des faits qu'on lit aujourd'hui."""
    return SECTIONS_AVANCEES[section or "chemin"](m)


def _lire_index(self):
    fichier = self.medias / "index.json"
    return json.loads(fichier.read_text()) if fichier.exists() else None


Mesures.lire_index = _lire_index

BLOCS = {"resume": bloc_resume, "en_bref": bloc_en_bref, "donnees": bloc_donnees, "entrainement": bloc_entrainement, "seuil": bloc_seuil,
         "verdicts": bloc_verdicts, "vues_images": bloc_vues_images, "suivi": bloc_suivi, "suiveurs": bloc_suiveurs,
         "ablations": bloc_ablations, "plis": bloc_plis, "latence": bloc_latence, "quantification": bloc_quantification,
         "en_ligne": bloc_en_ligne, "cycle": bloc_cycle, "reentrainement": bloc_reentrainement,
         "anomalies": bloc_anomalies, "dinomaly": bloc_dinomaly, "journal": bloc_journal, "avancees": bloc_avancees,
         "medias": bloc_medias, "etapes": bloc_etapes, "provenance": bloc_provenance, "limites": bloc_limites}


def remplir(texte, mesures, base=None):
    """Texte d'une page avec tous ses blocs régénérés. `base` : dossier de la page, pour écrire les liens par rapport
    à lui (par défaut, la racine du dépôt). Un nom de bloc inconnu est une erreur (faute de frappe)."""
    def remplacer(trouve):
        debut, nom, argument, fin = trouve.group(1), trouve.group(2), trouve.group(3), trouve.group(5)
        if nom not in BLOCS:
            raise KeyError(f"bloc inconnu dans la page : {nom}")
        return f"{debut}\n{BLOCS[nom](mesures, argument).strip()}\n{fin}"
    mesures.base = Path(base) if base else mesures.racine
    try:
        return BLOC.sub(remplacer, texte)
    finally:
        mesures.base = mesures.racine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", nargs="+", default=[str(RACINE / p) for p in PAGES], help="pages à remplir")
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--resultats", default=str(RESULTATS), help="dossier des fichiers de mesures")
    ap.add_argument("--medias", default=str(MEDIAS), help="dossier des vidéos, des affiches et des graphiques")
    ap.add_argument("--verifier", action="store_true", help="ne rien écrire; code 1 si une page n'est pas à jour")
    a = ap.parse_args()
    mesures, perimees = Mesures(a.decoupage, a.resultats, a.medias), []
    for fichier in map(Path, a.pages):
        ancien = fichier.read_text()
        nouveau = remplir(ancien, mesures, fichier.resolve().parent)
        if a.verifier:
            if nouveau != ancien:
                perimees.append(fichier.name)
            continue
        fichier.write_text(nouveau)
        blocs = BLOC.findall(nouveau)
        restants = sum(1 for b in blocs if "à mesurer" in b[3].lower())
        print(f"{fichier.name} : {len(blocs)} blocs remplis, dont {restants} avec au moins une mesure « à mesurer »")
    if perimees:
        sys.exit(f"{', '.join(perimees)} : ne correspond plus aux fichiers de mesures; lancer "
                 "« python scripts/remplir_readme.py »")
    if a.verifier:
        print(f"{len(a.pages)} pages correspondent aux fichiers de mesures")


if __name__ == "__main__":
    main()
