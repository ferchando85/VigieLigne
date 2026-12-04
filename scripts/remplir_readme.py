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
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, JEU_ETAPE2, MEDIAS, RACINE, RESULTATS  # noqa: E402
from inspection.conveyorad import LIBELLES_CONDITION, LIBELLES_DEFAUT  # noqa: E402
from inspection.passage import NOK, NON_CONCLUANT, OK  # noqa: E402
from inspection.quantification import MOTEURS, REFERENCE  # noqa: E402

BLOC = re.compile(r"(<!-- debut:(\w+)(?: ([\w-]+))? -->)(.*?)(<!-- fin:\2 -->)", re.S)
PAGES = ("README.md", "docs/fonctionnement.md", "docs/resultats.md", "docs/reproduire.md")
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

def nombre(x, decimales=2):
    """Nombre à la française : virgule décimale, espace fine entre les milliers."""
    if x is None:
        return "—"
    if isinstance(x, int):
        return f"{x:,}".replace(",", FINE)
    return f"{x:,.{decimales}f}".replace(",", FINE).replace(".", ",")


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

    def video(self, fichier, description):
        """Une vidéo dans la page, ou None si le fichier manque : l'adresse de téléversement si elle est connue
        (GitHub y affiche un lecteur), sinon l'affiche, qui mène au fichier MP4."""
        chemin = self.chemin_media(fichier)
        if not chemin:
            return None
        adresse = (self.lire_televersements() or {}).get(fichier)
        if adresse:
            return adresse
        affiche = self.chemin_media(Path(fichier).with_suffix(".jpg").name)
        return f"[![{description}]({affiche})]({chemin})" if affiche else f"**[▶ {description}]({chemin})**"

    def lire_televersements(self):
        fichier = self.medias / "televersements.json"
        return json.loads(fichier.read_text()) if fichier.exists() else None

    def graphique(self, nom, description, largeur=860):
        """Graphique en deux versions : GitHub affiche celle qui correspond au thème clair ou sombre du lecteur."""
        clair, sombre = self.chemin_media("graphiques", f"{nom}.png"), self.chemin_media("graphiques", f"{nom}_sombre.png")
        if not clair:
            return ""
        source = f'  <source media="(prefers-color-scheme: dark)" srcset="{sombre}">\n' if sombre else ""
        return f'\n\n<picture>\n{source}  <img alt="{description}" src="{clair}" width="{largeur}">\n</picture>'


# ------------------------------------------------------------------ blocs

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
        jamais_vus = set(donnees["types_de_defaut_absents_de_l_entrainement"])
        vus, nouveaux = [0, 0], [0, 0]
        for nom, c in e["test_par_type_de_defaut"].items():
            cible = nouveaux if nom in jamais_vus else vus
            cible[0] += c["nok_detectees"]
            cible[1] += c["nok"]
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
                           f"(budget temps réel : {nombre(r['budget_ms_par_image'], 1)} ms)"))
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
        jamais_vus = set(donnees["types_de_defaut_absents_de_l_entrainement"])
        vus, nouveaux = [0, 0], [0, 0]
        for nom, c in e["test_par_type_de_defaut"].items():
            cible = nouveaux if nom in jamais_vus else vus
            cible[0] += c["nok_detectees"]
            cible[1] += c["nok"]
        detail = f" : {sur(*vus)} pour les types de défaut vus à l'entraînement"
        if nouveaux[1]:
            detail += f", {sur(*nouveaux)} pour le type jamais vu ({libelle_types(sorted(jamais_vus))})"
    lignes += [("Pièces défectueuses interceptées", f"**{sur(mc[NOK][NOK], t['nok'])}**{detail}"),
               ("Pièces conformes acceptées", f"**{sur(mc[OK][OK], t['ok'])}**"),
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
    else:
        lignes.append(("Inspection en direct", "à mesurer"))
    rt = m.lire("tensorrt.json")
    reference, *precisions = [(rt or {}).get("variantes", {}).get(cle) or {}
                              for cle in (REFERENCE, "tensorrt_fp32", "tensorrt_fp16", "tensorrt_int8")]
    if all(v.get("latence") for v in (reference, *precisions)):
        ms = [nombre(v["latence"]["chaine_sans_lecture"]["mediane"], 1) for v in (reference, *precisions)]
        memes = [v["accord_avec_la_reference"] for v in precisions]
        tous = all(a["verdicts_identiques"] == a["passages"] for a in memes)
        lignes.append((f"Latence médiane de la chaîne par image, sur {rt['materiel']}",
                       f"PyTorch {ms[0]} ms (même exécution que TensorRT); TensorRT FP32 {ms[1]} ms, FP16 {ms[2]} ms, "
                       f"INT8 {ms[3]} ms (budget temps "
                       f"réel : {nombre(reference['latence']['budget_ms_par_image'], 1)} ms)"
                       + ("; mêmes verdicts que PyTorch dans les trois précisions" if tous else
                          "; verdicts identiques à PyTorch : " + ", ".join(
                              sur(a["verdicts_identiques"], a["passages"]) for a in memes))))
    else:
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
    lignes, classes = [], []
    for jeu in ("etape1", JEU_ETAPE2, "etape2", "direct"):
        r = m.lire(f"entrainement_{jeu}.json")
        if not r:
            if jeu in ("etape1", JEU_ETAPE2):
                lignes.append((LIBELLES_MODELE[jeu],) + ("à mesurer",) * 8)
            continue
        v, t = r["validation"], r["test"]
        lignes.append((LIBELLES_MODELE[jeu], nombre(r["parametres"]), f"{r['taille']} px",
                       f"{r['epoques_faites']} (max. {r['epoques_demandees']}, patience {r['patience']})",
                       f"{nombre(r['duree_min'], 1)} min",
                       f"{nombre(v['map50'], 3)} / {nombre(v['map50_95'], 3)}",
                       f"{nombre(t['map50'], 3)} / {nombre(t['map50_95'], 3)}",
                       nombre(t["precision"], 3), nombre(t["rappel"], 3)))
        par_classe = t.get("par_classe") or {}
        for nom, c in (par_classe.items() if len(par_classe) > 1 else ()):
            classes.append((LIBELLES_MODELE[jeu], LIBELLES_CLASSE.get(nom, nom), nombre(c["ap50"], 3),
                            nombre(c["ap50_95"], 3)))
    texte = tableau(["Modèle (YOLO26n)", "Paramètres", "Image", "Époques", "Durée", "mAP50 / mAP50-95 validation",
                     "mAP50 / mAP50-95 test", "Précision test", "Rappel test"], lignes, droite=(1, 2, 3, 4, 5, 6, 7, 8))
    r = m.lire("entrainement_etape1.json") or m.lire(f"entrainement_{JEU_ETAPE2}.json")
    if r:
        texte += (f"\n\nMatériel d'entraînement : {r['appareil']}. Graine {r['graine']}, lot de {r['lot']}, poids de départ "
                  f"`{r['modele_de_depart']}` (préentraînés sur COCO). « Patience » : nombre d'époques sans progrès sur la "
                  "validation avant l'arrêt anticipé; les poids gardés sont ceux de la meilleure époque de validation.")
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
    return (f"Seuil de décision : **{nombre(s['seuil'], 3)}**, choisi sur la validation seulement "
            f"({s['passages_nok']} passages défectueux, {s['passages_ok']} conformes) : c'est le milieu entre le score de la "
            f"pièce défectueuse la moins suspecte ({nombre(s['plus_basse_nok'], 3)}) et celui de la pièce conforme la plus "
            f"suspecte ({nombre(s['plus_haute_ok_dessous'], 3)}). Réglages fixés avant de regarder le test : suiveur "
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
                       f"est {nombre(plus_haut, 2)} pour un seuil de {nombre(seuil, 2)}, {lecture}.")
    for l in rejetees:
        annonce = LIBELLES_CLASSE.get(l["type_predit"], l["type_predit"] or "défaut")
        phrases.append(f"Pièce conforme rejetée à tort : condition « {LIBELLES_CONDITION.get(l['condition'], l['condition'])} », "
                       f"défaut annoncé « {annonce} » par la {libelle_camera(l['camera_decisive'])}, score "
                       f"{nombre(l['score'], 2)} (passage `{l['cle']}`).")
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


def bloc_ablations(m, _=None):
    r = m.lire("ablations.json")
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
            lignes.append((nom, nombre(v["seuil"], 3), sur(v["nok_detectees"], v["nok"]), v["nok_acceptees"],
                           sur(v["ok_rejetees"], v["ok"]), v["nok_non_concluantes"] + v["ok_non_concluantes"],
                           nombre(v["auroc"], 2)))
        morceaux.append(f"**{titre}**\n\n" + tableau(
            [colonne.capitalize(), "Seuil (validation)", "Défectueuses détectées", "Défectueuses acceptées à tort",
             "Conformes rejetées à tort", "Non concluantes", "AUROC"], lignes, droite=(1, 2, 3, 4, 5, 6)))
        for v in variantes:
            if not v.get("a_mesurer") and v["seuil"] == 0:
                morceaux[-1] += (f"\n\n*« {v['variante']} » : seuil de 0,000. Sur la validation, cette règle ne sépare "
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
        lignes.append((nom.rsplit("_", 1)[-1].replace("fold", "pli "), nombre(p["seuil"], 3), sur(p["nok_detectees"], p["nok"]),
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


def bloc_latence(m, _=None):
    lignes, budget = [], None
    for nom in ("mps", "cpu", "cuda"):
        r = m.lire(f"latence_{nom}.json")
        if r:
            budget = r["budget_ms_par_image"]
            lignes.append(_ligne_latence("PyTorch FP32", r["appareil"], r["latence_ms"], budget))
    if not lignes:
        lignes.append(("PyTorch FP32", "machine de mesure", *["à mesurer" if i == 3 else "—" for i in range(7)]))
    vide = ["à mesurer" if i == 3 else "—" for i in range(7)]
    deja = {ligne[1] for ligne in lignes}         # matériels dont la latence PyTorch est déjà dans le tableau
    remesures = []                                # références PyTorch des bancs, laissées hors du tableau
    for moteur, attendues, materiel in (("onnxruntime", ("fp32", "fp16", "int8"), "processeur"),
                                        ("tensorrt", ("fp32", "fp16", "int8"), "GPU NVIDIA")):
        banc, nom = m.lire(f"{moteur}.json"), MOTEURS[moteur]["nom"]
        variantes = (banc or {}).get("variantes", {})
        if not variantes:
            lignes += [(f"{nom} {p.upper()}", materiel, *vide) for p in attendues]
            continue
        for cle, v in variantes.items():
            libelle = "PyTorch FP32" if cle == REFERENCE else f"{nom} {cle.rsplit('_', 1)[-1].upper()}"
            if cle == REFERENCE and banc["materiel"] in deja:
                if v.get("latence"):                   # même matériel que la ligne PyTorch, mais une autre exécution
                    remesures.append((banc["materiel"], v["latence"]["chaine_sans_lecture"]["mediane"]))
                continue
            if v.get("latence"):
                budget = v["latence"]["budget_ms_par_image"]
                lignes.append(_ligne_latence(libelle, banc["materiel"], v["latence"], budget))
            else:
                lignes.append((libelle, banc["materiel"], *[f"échec : {v.get('echec', '')[:80]}" if i == 3 else "—"
                                                             for i in range(7)]))
    rt = m.lire("tensorrt.json")
    entetes = ["Moteur", "Matériel", "Étape 1 (ms)", "Recadrage (ms)", "Étape 2 (ms)", "Chaîne, médiane (ms)",
               "Chaîne, p95 (ms)", "Images/s", f"Tient le budget au p95{INSECABLE}?"]
    texte = tableau(entetes, lignes, droite=(2, 3, 4, 5, 6, 7))
    if budget is None:
        texte += "\n\n" + a_mesurer("python scripts/mesurer_latence.py", "la latence PyTorch")
    else:
        texte += (f"\n\nBudget temps réel : {nombre(budget, 1)} ms par image (3 caméras à 15 images/s traitées en série "
                  "par un seul accélérateur). Lot de 1, images déjà en mémoire, premières images d'échauffement exclues; "
                  "une latence ne se compare que sur le même matériel.")
        if len(remesures) == 1:
            materiel, mediane = remesures[0]
            texte += (f" Le banc de quantification remesure les poids PyTorch dans sa propre exécution, sur {materiel} : "
                      f"{nombre(mediane, 1)} ms de médiane. C'est à cette référence que ses variantes se comparent.")
        elif remesures:
            texte += (" Chaque banc de quantification remesure les poids PyTorch dans sa propre exécution : "
                      + ", ".join(f"{nombre(mediane, 1)} ms de médiane sur {materiel}" for materiel, mediane in remesures)
                      + ". C'est à ces références que leurs variantes se comparent.")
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
    return texte + m.graphique("latence", "Latence de la chaîne par étape, comparée au budget temps réel")


def _taille(v):
    return v["etape1"]["taille_mo"] + v["etape2"]["taille_mo"]


def _lecture_du_budget(banc, budget):
    """Dit quelles variantes d'un banc tiennent le budget temps réel, à la médiane puis au 95e centile : une latence
    médiane sous le budget ne suffit pas si une image sur vingt le dépasse."""
    mesurees = [("les poids PyTorch" if cle == REFERENCE else cle.rsplit("_", 1)[-1].upper(),
                 v["latence"]["chaine_sans_lecture"]) for cle, v in banc["variantes"].items() if v.get("latence")]
    if not budget or not mesurees:
        return ""

    def liste(noms):
        return noms[0] if len(noms) == 1 else ", ".join(noms[:-1]) + " et " + noms[-1]

    a_la_mediane = [nom for nom, l in mesurees if l["mediane"] <= budget]
    au_p95 = [nom for nom, l in mesurees if l["p95"] <= budget]
    debut = f" Budget temps réel de {nombre(budget, 1)} ms par image, sur ce matériel : "
    if not a_la_mediane:
        return debut + "aucune variante ne le tient, même à la médiane."
    if len(au_p95) == len(mesurees):
        return debut + "toutes les variantes le tiennent, 95e centile compris."
    texte = debut + ("toutes les variantes le tiennent à la médiane" if len(a_la_mediane) == len(mesurees)
                     else f"tenu à la médiane par {liste(a_la_mediane)}")
    return texte + (f", et au 95e centile par {liste(au_p95)} seulement." if au_p95
                    else ", mais dépassé au 95e centile par toutes les variantes.")


def bloc_quantification(m, moteur=None):
    """Justesse et latence de chaque précision, côte à côte, pour un moteur du banc (inspection/quantification.py)."""
    moteur = moteur or "tensorrt"
    banc, nom = m.lire(f"{moteur}.json"), MOTEURS[moteur]["nom"]
    if not banc:
        if moteur == "tensorrt":
            return ("*À mesurer.* TensorRT, justesse et latence de chaque précision (FP32, FP16 et INT8) : "
                    "`python scripts/banc_tensorrt.py` sur un GPU NVIDIA, ou le notebook Kaggle T4.")
        return a_mesurer(f"python scripts/banc_{moteur}.py", f"la quantification avec {nom}")
    lignes = []
    for cle, v in banc["variantes"].items():
        libelle = "PyTorch FP32 (référence)" if cle == REFERENCE else f"{nom} {cle.rsplit('_', 1)[-1].upper()}"
        if v.get("echec"):
            lignes.append((libelle, f"échec : {v['echec'][:100]}", "", "", "", "", "", "", ""))
            continue
        d, l, a = v["verdicts"], v["latence"]["chaine_sans_lecture"], v.get("accord_avec_la_reference")
        lignes.append((f"**{libelle}**" if cle.endswith("int8") else libelle,
                       f"{nombre(v['etape1']['map50'], 3)} / {nombre(v['etape1']['map50_95'], 3)}",
                       f"{nombre(v['etape2']['map50'], 3)} / {nombre(v['etape2']['map50_95'], 3)}",
                       nombre(d["seuil"], 3), sur(d["nok_detectees"], d["nok"]), sur(d["ok_acceptees"], d["ok"]),
                       sur(a["verdicts_identiques"], a["passages"]) if a else "—",
                       f"{nombre(l['mediane'], 1)} / {nombre(l['p95'], 1)}", f"{nombre(_taille(v), 1)} Mo"))
    c, versions = banc["calibration_int8"], banc["versions"]
    moteurs = (f"ONNX Runtime {versions.get('onnxruntime')}, ONNX {versions.get('onnx')}" if moteur == "onnxruntime"
               else f"TensorRT {versions.get('tensorrt')}"
               + (f" (paquet `{versions['paquet_tensorrt']}`)" if versions.get("paquet_tensorrt") else "")
               + f", PyTorch {versions.get('torch')}")
    texte = tableau(["Variante", "Étape 1 : mAP50 / mAP50-95", "Étape 2 : mAP50 / mAP50-95", "Seuil (validation)",
                     "Défectueuses détectées", "Conformes acceptées", "Mêmes verdicts que la référence",
                     "Chaîne : médiane / p95 (ms)", "Taille des deux modèles"], lignes, droite=tuple(range(1, 9)))
    texte += (f"\n\nMatériel : {banc['materiel']}; {moteurs}, Ultralytics {versions.get('ultralytics')}. Toutes les "
              "variantes sont mesurées dans la même exécution, sur les mêmes images; pour chacune, le seuil est choisi de "
              f"nouveau sur la validation avec la même règle. Calibration INT8 : partition « {c['partition']} » seulement "
              f"({pourcent(c['fraction'])} des images d'entraînement), aucune image de validation ni de test. Ultralytics "
              "enregistre les poids PyTorch en demi-précision : leur fichier est donc plus petit que l'export FP32.")
    reference, fp32, int8 = [banc["variantes"].get(cle) or {} for cle in (REFERENCE, f"{moteur}_fp32", f"{moteur}_int8")]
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


def _ecran_du_poste(m):
    """La vidéo de l'écran du poste d'inspection et sa légende, ou None si elle n'a pas été enregistrée."""
    ecran = m.lire("en_ligne_ecran.json")
    e = (ecran or {}).get("enregistrement") or {}
    video = m.video(e["fichier"], "Écran du poste d'inspection pendant une exécution en direct") if e.get("fichier") else None
    if not video:
        return None
    i, g, accord = ecran["images"], ecran["reglages"], ecran.get("accord_hors_ligne")
    lecture = ("lu à la vitesse réelle" if e.get("ralenti", 1) == 1
               else f"lu {cadence(e['ralenti'])} fois plus lentement qu'il n'a été capté")
    verdicts = ", ".join(LIBELLES_VERDICT.get(p["verdict"], p["verdict"]) for p in ecran.get("pieces") or [])
    return (f"{video}\n\n"
            f"*Inspection en direct : l'écran du poste d'inspection, {lecture} ({nombre(e['duree_s'], 0)} s).* La chaîne "
            f"traite {pluriel(ecran['passages_rejoues'], 'passage')} de test, livrés par {g['cameras']} fils de caméra à "
            f"{cadence(g['cadence'])} images/s" + (f" (verdicts rendus, dans l'ordre : {verdicts})" if verdicts else "")
            + f". Pendant cet enregistrement : latence médiane de bout en bout "
            f"{nombre(ecran['latence_ms']['mediane'], 0)} ms, "
            f"{pluriel(i['ecartees_tampon_plein'], 'image écartée', 'images écartées')} par le tampon sur "
            f"{nombre(i['livrees'])}"
            + (f", {sur(accord['memes_verdicts'], accord['pieces_comparees'])} verdicts identiques au calcul hors ligne"
               if accord else "")
            + f". [Fichier MP4]({m.chemin_media(e['fichier'])})")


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


def _legende_video(m, media, seuil):
    """Sous une vidéo courte : sa durée, son ralenti, puis chaque passage avec sa vérité, son verdict et son score."""
    passages = []
    for p in media["passages"]:
        if p["verite"] == OK:
            piece = "Pièce conforme"
        else:
            piece = f"Pièce défectueuse ({libelle_types(p.get('types_defaut') or [])})"
        condition = LIBELLES_CONDITION.get(p.get("condition"), p.get("condition"))
        score = "—" if p["score"] is None else nombre(p["score"], 2)
        issue = ("correct" if p["verdict"] == p["verite"] else
                 "pièce renvoyée au contrôle manuel" if p["verdict"] == NON_CONCLUANT else "**erreur**")
        passages.append(f"{piece}, condition « {condition} » : verdict **{LIBELLES_VERDICT[p['verdict']]}**, "
                        f"score {score}, {issue}.")
    ralenti = (f"ralentie {cadence(media['ralenti'])} fois ({cadence(media['images_par_seconde'])} images/s), avec un arrêt "
               "sur image quand un défaut dépasse le seuil, puis sur le verdict" if media.get("ralenti", 1) > 1
               else "à la vitesse réelle")
    return (f"*{media['titre']}.* Vidéo de {nombre(media['duree_s'], 0)} s, {ralenti}. Seuil de décision : "
            f"{nombre(seuil, 2)}. [Fichier MP4]({m.chemin_media(media['fichier'])})\n\n"
            + "\n".join(f"{rang}. {x}" for rang, x in enumerate(passages, 1)))


def bloc_medias(m, section=None):
    if section == "direct":
        return _ecran_du_poste(m) or a_mesurer(COMMANDE_ECRAN, "l'enregistrement de l'écran du poste d'inspection")
    index = m.lire_index()
    if not index:
        return a_mesurer("python reproduire.py --depuis medias", "les vidéos")
    seuil = index["source"]["seuil"]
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
    video = m.video(fichier, media["titre"]) if media else None
    if not video:
        return a_mesurer(f"python scripts/generer_medias.py --seulement {Path(fichier).stem}", "cette vidéo")
    morceaux = [video, _legende_video(m, media, seuil)]
    if section == "echecs":
        e = m.lire("evaluation.json")
        if e:
            mc = e["test"]["matrice_confusion"]
            morceaux.append(
                f"Sur tout le test : {pluriel(mc[NOK][OK], 'pièce défectueuse acceptée', 'pièces défectueuses acceptées')} "
                f"à tort, {pluriel(mc[OK][NOK], 'bonne pièce rejetée', 'bonnes pièces rejetées')} à tort, "
                f"{pluriel(e['test']['non_concluantes'], 'passage non concluant', 'passages non concluants')}.")
    return "\n\n".join(morceaux)


def bloc_provenance(m, _=None):
    sources = [
        ("donnees.json", "scripts/conveyorad_vers_yolo.py", False),
        ("entrainement_etape1.json", "scripts/entrainer.py --jeu etape1", False),
        (f"entrainement_{JEU_ETAPE2}.json", f"scripts/entrainer.py --jeu {JEU_ETAPE2}", False),
        ("brut/val.json.gz, brut/test.json.gz", "scripts/inferer_passages.py", False),
        ("evaluation.json", "scripts/evaluer_passages.py", False),
        ("suiveurs.json", "scripts/comparer_suiveurs.py", False),
        ("ablations.json", "scripts/ablations.py", False),
        ("latence_mps.json", "scripts/mesurer_latence.py", False),
        ("latence_cpu.json", "scripts/mesurer_latence.py --appareil cpu", False),
        ("latence_cuda.json", "scripts/mesurer_latence.py --appareil 0", False),
        ("onnxruntime.json", "scripts/banc_onnxruntime.py", False),
        ("tensorrt.json", "scripts/banc_tensorrt.py", False),
        ("mouvement.json", "scripts/mesurer_mouvement.py", False),
        ("en_ligne_rejoue.json", "scripts/inspecter_en_direct.py --rejouer", False),
        ("en_ligne.json", "scripts/inspecter_en_direct.py", False),
        ("en_ligne_arret.json", "scripts/inspecter_en_direct.py --arret 2 --suffixe _arret", False),
        ("en_ligne_ecran.json", COMMANDE_ECRAN.removeprefix("python "), False),
        ("plis.json", "reproduire.py --plis", True),
    ]
    lignes = []
    for nom, commande, commun in sources:
        premier = nom.split(",")[0]
        dossier = m.resultats if commun else m.resultats / m.decoupage
        present = (dossier / premier).exists()
        r = m.lire(premier, commun) if present and premier.endswith(".json") else None
        date = (r or {}).get("date") or ((r or {}).get("brut") or {}).get("date") or ("présent" if present else "à mesurer")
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
        if e:
            trouves = sum(e["test_par_type_de_defaut"][t]["nok_detectees"] for t in absents if t in e["test_par_type_de_defaut"])
            total = sum(e["test_par_type_de_defaut"][t]["nok"] for t in absents if t in e["test_par_type_de_defaut"])
            phrase += (f" : ici, aucun de ces {total} passages n'est détecté" if not trouves else
                       f" : ici, {trouves} de ces {total} passages sont détectés")
        lignes.append(phrase + ". C'est la limite la plus importante de l'approche, et c'est aussi une question réelle "
                               "quand un système passe d'une usine à une autre.")
    communs = d["pieces_defectueuses_communes"]["train_val"]
    phrase = f"- **Le seuil repose sur {p['val']['passages']} passages de validation**"
    if communs:
        phrase += (f", dont les pièces défectueuses ({', '.join(communs)}) sont aussi dans l'entraînement (ce sont "
                   "d'autres passages des mêmes pièces)")
    lignes.append(phrase + ". Le seuil est donc probablement optimiste; une usine le réglerait sur beaucoup plus de pièces.")
    return "\n".join(lignes)


def _lire_index(self):
    fichier = self.medias / "index.json"
    return json.loads(fichier.read_text()) if fichier.exists() else None


Mesures.lire_index = _lire_index

BLOCS = {"resume": bloc_resume, "en_bref": bloc_en_bref, "donnees": bloc_donnees, "entrainement": bloc_entrainement, "seuil": bloc_seuil,
         "verdicts": bloc_verdicts, "vues_images": bloc_vues_images, "suivi": bloc_suivi, "suiveurs": bloc_suiveurs,
         "ablations": bloc_ablations, "plis": bloc_plis, "latence": bloc_latence, "quantification": bloc_quantification,
         "en_ligne": bloc_en_ligne,
         "medias": bloc_medias, "provenance": bloc_provenance, "limites": bloc_limites}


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
