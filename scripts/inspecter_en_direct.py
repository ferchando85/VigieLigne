"""Inspection en direct : rejoue les passages du test comme le flux de trois caméras, à leur cadence réelle, et
laisse la chaîne en ligne rendre un verdict par pièce.

  python scripts/inspecter_en_direct.py                 # tout le test : 3 caméras à 15 images/s, modèles sur GPU
  python scripts/inspecter_en_direct.py --afficher      # en plus : poste d'inspection sur http://127.0.0.1:8765
  python scripts/inspecter_en_direct.py --arret 2       # la ligne s'arrête 2 s au milieu de chaque passage
  python scripts/inspecter_en_direct.py --rejouer       # sans modèle ni GPU : détections déjà enregistrées
  python scripts/inspecter_en_direct.py --chaine 2      # la version 2 de la chaîne, avec son seuil (étape 9 du journal)
  python scripts/inspecter_en_direct.py --copie-par-camera
                                                        # Core ML, une copie des deux modèles par caméra (étape 22 du journal)
  python scripts/inspecter_en_direct.py --limite 4 --ordre alterne --pause 1.5 --suffixe _ecran \
      --hors-index docs/medias/index.json --enregistrer docs/medias/en_direct.mp4 --ralenti 2
                                                        # enregistre l'écran du poste pour le README

Un fil par caméra lit ses images et les dépose dans un tampon borné au moment où la caméra les aurait livrées.
Le fil principal retire jusqu'à `--lot` images, les passe dans les deux modèles en un seul lot, met le suivi à
jour et rend le verdict quand la pièce n'est plus vue depuis `--fin-piece` secondes. Les passages se suivent,
séparés par une pause sans image. La chaîne ne reçoit ni la clé du passage ni la vérité terrain : ces repères
ne servent qu'à comparer ses verdicts, après coup, à la vérité et à l'évaluation hors ligne.

Mesures écrites dans resultats/<découpage>/en_ligne.json (ou en_ligne_rejoue.json avec --rejouer) :
  - images livrées, écartées par le tampon plein, écartées parce que la ligne est arrêtée, traitées;
  - latence de bout en bout : de la livraison de l'image par la caméra au résultat de la chaîne;
  - délai de l'alerte (premier dépassement du seuil) et délai du verdict après la dernière image de la pièce;
  - accord des verdicts avec l'évaluation hors ligne, pièce par pièce.
Les images sont décodées en avance : le disque ne compte pas dans la latence, comme pour une caméra qui livre
une image prête. Avec --rejouer il n'y a ni fil ni attente : les latences ne veulent rien dire et ne sont pas
écrites; ce mode sert à vérifier, sans GPU, que le traitement en ligne rend les mêmes verdicts que l'évaluation.
Chaque pièce est notée dans un journal SQLite, et les pièces signalées vont dans une file de révision
(recadrages et pré-annotations), sous executions/<découpage>/en_ligne/.
Sans --chaine, c'est la version 1 de la chaîne, celle des mesures publiées. Avec --chaine 2, la règle de la
version 2 est appliquée image après image, le seuil et les verdicts hors ligne sont ceux de son évaluation
(resultats/<découpage>/chaine_v2/evaluation.json, écrite par scripts/chaine_v2.py), et les mesures vont dans le
même dossier : aucun fichier de la version 1 n'est réécrit.
Avec --copie-par-camera, c'est le traitement de l'étape 22 du journal (configs/traitement_adopte.toml) : Core ML
INT8, une copie des deux modèles par caméra dans trois processus, l'étape 1 à 320 px, le recadrage calculé sur
plusieurs fils. Chaque caméra a son tampon, et sa copie traite ses images une à une; le fil de chaque caméra décode
l'image suivante une demi-période après la livraison. Les deux fichiers de modèles, le seuil et les verdicts hors
ligne sont ceux de la chaîne dont l'étape 1 passe à 320 px (étape 12 du journal). Il faut un Mac à puce Apple et
l'environnement à part de l'étape 5. Les mesures vont dans resultats/<découpage>/traitement_adopte/en_ligne.json, et
les trois durées de chaque image dans en_ligne_detail.json.gz : aucun fichier de l'étape 0 n'est réécrit. L'option
refuse ce qui n'a été ni jugé ni mesuré avec ce traitement : la version 2 de la chaîne, un autre découpage, d'autres
fichiers de modèles, le rejeu sans modèle, le poste d'inspection et l'enregistrement de son écran.
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import VERSION_DE_DEPART, VERSIONS, dossier_de_la_version, reglages_de_la_version  # noqa: E402
from inspection.chemins import (DECOUPAGE_PAR_DEFAUT, DONNEES_BRUTES, EXECUTIONS, JEU_ETAPE2, POIDS,  # noqa: E402
                                RESULTATS, appareil_auto, fichier_decoupage, nom_appareil, versions)
from inspection.conveyorad import charger_decoupage, decomposer_cle, iterer_vues  # noqa: E402
from inspection.en_ligne import (CAMERAS, DetecteurArret, ImageCamera, InspectionEnLigne, TamponBorne,  # noqa: E402
                                 resumer_latences_ms)
from inspection.evaluation import BUDGET_MS, charger_brut  # noqa: E402
from inspection.journal import Journal, enregistrer_a_revoir  # noqa: E402
from inspection.passage import NOK, NON_CONCLUANT, OK  # noqa: E402


def ordonner(cles, ordre):
    """Ordre de passage des pièces. « cle » : l'ordre des clés. « alterne » : une pièce défectueuse, puis une
    conforme, et ainsi de suite; dans chaque famille, les conditions nominales d'abord et les pièces physiques à
    tour de rôle. Règle fixe : un enregistrement d'écran court montre ainsi les deux verdicts sans choix à la main."""
    if ordre == "cle":
        return sorted(cles)

    def a_tour_de_role(etiquette):
        groupes = {}
        for cle in sorted(cles):
            c = decomposer_cle(cle)
            if c["etiquette"] == etiquette:
                groupes.setdefault((c["condition"] != "nominal", c["condition"], c["piece"]), []).append(cle)
        files, sortie = [groupes[k] for k in sorted(groupes)], []
        while any(files):
            sortie += [f.pop(0) for f in files if f]
        return sortie

    nok, ok, sortie = a_tour_de_role(NOK), a_tour_de_role(OK), []
    while nok or ok:
        sortie += [f.pop(0) for f in (nok, ok) if f]
    return sortie


def images_du_disque(racine, cles):
    """{clé: {caméra: {numéro d'image: fichier}}} lu dans le jeu de données."""
    return {cle: {v.camera: {a.numero: a.image for a in v.images} for v in iterer_vues(racine, [cle])} for cle in cles}


def images_du_brut(brut, cles):
    """La même table, tirée des détections brutes versionnées : pas de fichier, donc pas besoin du jeu de données."""
    table = {cle: {} for cle in cles}
    for v in brut["vues"]:
        if v["cle"] in table:
            table[v["cle"]][v["camera"]] = {img["n"]: None for img in v["images"]}
    return table


def programme(images, cles, cadence, pause_s, arret_s):
    """Le flux à rejouer : liste de (tic, caméra, fichier, (clé, numéro d'origine)), tics croissants.

    images : {clé: {caméra: {numéro: fichier}}} (voir images_du_disque et images_du_brut).
    Le tic est le compteur commun aux trois caméras (un tic = 1/cadence seconde). Les passages se suivent,
    séparés par `pause_s` sans image. arret_s : au milieu de chaque passage, la même image est livrée pendant
    cette durée, compteur en marche (la ligne s'arrête, les caméras continuent)."""
    evenements, tic = [], 0
    for cle in cles:
        fichiers = images[cle]
        numeros = sorted({n for f in fichiers.values() for n in f})
        for rang, n in enumerate(numeros):
            repetitions = 1 + (round(arret_s * cadence) if arret_s and rang == len(numeros) // 2 else 0)
            for _ in range(repetitions):
                tic += 1
                evenements += [(tic, camera, f[n], (cle, n)) for camera, f in sorted(fichiers.items()) if n in f]
        tic += round(pause_s * cadence)
    return evenements


class FilCamera(threading.Thread):
    """Une caméra rejouée : décode chaque image en avance et la dépose dans le tampon à l'instant prévu.

    Sans autre réglage, le fil décode l'image suivante aussitôt la courante livrée. `decodage_apres_s` (étape 19 du
    journal) : le temps qu'il attend après une livraison avant de décoder la suivante. `releves` : une liste qui
    reçoit, pour chaque image livrée, (instant, durée du décodage en ms, retard de la livraison sur l'instant prévu
    en ms); le décodage vaut 0 quand la même image est relivrée."""

    def __init__(self, camera, evenements, tampon, depart, cadence, decodage_apres_s=0.0, releves=None):
        super().__init__(daemon=True, name=camera)
        self.camera, self.evenements, self.tampon, self.depart, self.cadence = camera, evenements, tampon, depart, cadence
        self.decodage_apres_s, self.releves = decodage_apres_s, releves
        self.retards = 0                    # images livrées plus d'une demi-période après l'instant prévu

    def run(self):
        dernier_fichier, pixels = None, None
        for tic, _, fichier, source in self.evenements:
            decodage = 0.0
            if fichier != dernier_fichier:  # une ligne arrêtée relivre la même image : inutile de la relire
                debut = time.perf_counter()
                pixels, dernier_fichier = cv2.imread(str(fichier)), fichier
                decodage = time.perf_counter() - debut
            prevu = self.depart + tic / self.cadence
            attente = prevu - time.perf_counter()
            if attente > 0:
                time.sleep(attente)
            elif -attente > 0.5 / self.cadence:
                self.retards += 1
            livraison = time.perf_counter()
            self.tampon.deposer(ImageCamera(self.camera, tic, livraison, pixels, source))
            if self.releves is not None:
                self.releves.append((tic, decodage * 1000, (livraison - prevu) * 1000))
            if self.decodage_apres_s:       # le décodage de l'image suivante attend : il ne tombe plus dans le calcul
                time.sleep(self.decodage_apres_s)


def rejouer(brut, cles, seuil, cadence=15.0, pause=1.0, fin_piece=0.5, a_la_cloture=None, **options):
    """Le mode --rejouer : les détections enregistrées dans `brut` passent dans la chaîne en ligne, sans modèle,
    sans fil et sans attente. options : les réglages d'une autre version de la chaîne que la première
    (chaine.reglages_de_la_version). Renvoie la chaîne en ligne, avec ses pièces rendues, et le nombre d'images
    livrées."""
    evenements = programme(images_du_brut(brut, cles), cles, cadence, pause, 0.0)
    par_image = {(v["cle"], v["camera"], img["n"]): img["detections"] for v in brut["vues"] for img in v["images"]}
    horloge = [0.0]
    chaine = InspectionEnLigne(lambda lot: [{"detections": par_image[(i.source[0], i.camera, i.source[1])]} for i in lot],
                               seuil, CAMERAS, fin_piece_s=fin_piece, noms_defaut=brut["meta"].get("noms_defaut"),
                               horloge=lambda: horloge[0], a_la_cloture=a_la_cloture, **options)
    rejouer_sans_modele(evenements, chaine, horloge, cadence)
    return chaine, len(evenements)


def rejouer_sans_modele(evenements, chaine, horloge, cadence):
    """Mode --rejouer : mêmes images, même ordre, mais sans fil ni attente (horloge simulée)."""
    par_tic = {}
    for tic, camera, _, source in evenements:
        par_tic.setdefault(tic, []).append(ImageCamera(camera, tic, tic / cadence, None, source))
    dernier = 0
    for tic in sorted(par_tic):
        if tic - dernier > 1:               # pause entre deux passages : le tampon est vide, la pièce est sortie
            horloge[0] = (tic - 1) / cadence
            chaine.verifier_fin()
        horloge[0] = tic / cadence
        chaine.traiter(par_tic[tic])
        dernier = tic
    horloge[0] = dernier / cadence + chaine.fin_piece_s
    chaine.verifier_fin()


IPS_ECRAN = 8          # images par seconde de l'écran du poste et de son enregistrement


def boucle_affichage(chaine, diffuseur, arret, cameras, pied, cellule, enregistrement, ips=IPS_ECRAN):
    """Fil d'affichage : dessine l'écran du poste à partir de l'état de la chaîne, sans jamais la ralentir
    volontairement (il saute des images d'écran s'il est en retard)."""
    from inspection.montage import image_direct
    import numpy as np
    while not arret.is_set():
        debut = time.perf_counter()
        ecran = image_direct(chaine.instantane(), chaine.seuil, chaine.noms_defaut, cameras, cellule, pied(),
                             maintenant=debut)
        tableau = np.asarray(ecran)
        if diffuseur is not None:
            diffuseur.publier(cv2.imencode(".jpg", cv2.cvtColor(tableau, cv2.COLOR_RGB2BGR),
                                           [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
        if enregistrement is not None:
            enregistrement.append(ecran)
        arret.wait(max(0.0, 1 / ips - (time.perf_counter() - debut)))


def comparer(pieces, cles, hors_ligne):
    """Accord pièce par pièce avec la vérité et avec l'évaluation hors ligne (si son fichier existe)."""
    matrice = {reel: {v: 0 for v in (OK, NOK, NON_CONCLUANT)} for reel in (OK, NOK)}
    differences, propres = [], 0
    for piece in pieces:
        if len(piece["sources"]) != 1:
            continue
        propres += 1
        cle = piece["sources"][0]
        matrice[NOK if "/NOK/" in cle else OK][piece["verdict"]] += 1
        attendu = hors_ligne.get(cle)
        if attendu is not None and attendu != piece["verdict"]:
            differences.append({"cle": cle, "en_ligne": piece["verdict"], "hors_ligne": attendu})
    vus = [p["sources"][0] for p in pieces if len(p["sources"]) == 1]
    resume = {"passages_rejoues": len(cles), "pieces_rendues": len(pieces),
              "une_piece_par_passage": propres == len(pieces) == len(cles) and sorted(vus) == sorted(cles),
              "matrice_confusion": matrice}
    if hors_ligne:
        resume["accord_hors_ligne"] = {"pieces_comparees": sum(1 for c in vus if c in hors_ligne),
                                       "memes_verdicts": sum(1 for c in vus if c in hors_ligne) - len(differences),
                                       "differences": differences}
    return resume


def mesures_direct(chaine, livrees, ecartees, retards, lots, duree_s):
    """Les mesures d'une exécution en direct. lots : liste de (nombre d'images, durée de l'inférence en ms)."""
    return {
        "duree_s": round(duree_s, 1),
        "images": {"livrees": livrees, "ecartees_tampon_plein": ecartees, "livrees_en_retard": retards,
                   **chaine.compteurs},
        "latence_ms": resumer_latences_ms(chaine.latences_ms),      # de la livraison de l'image au résultat de la chaîne
        "lots": {"nombre": len(lots), "taille_moyenne": round(sum(n for n, _ in lots) / max(1, len(lots)), 2),
                 "inference_ms": resumer_latences_ms([ms for _, ms in lots])},
        "budget_ms_par_image": round(BUDGET_MS, 1),
        "alerte_apres_ms": resumer_latences_ms([p["alerte_apres_ms"] for p in chaine.pieces
                                                if p["alerte_apres_ms"] is not None]),
        "duree_piece_ms": resumer_latences_ms([p["duree_ms"] for p in chaine.pieces]),
        "delai_verdict_ms": resumer_latences_ms([p["delai_verdict_ms"] for p in chaine.pieces])}


# ------------------------------------------------------------------ une copie des deux modèles par caméra (étape 22)

# ce que --copie-par-camera refuse (configs/traitement_adopte.toml, point 5) : l'option, puis l'argument qui la porte
REFUS_AVEC_UNE_COPIE_PAR_CAMERA = {
    "--chaine 2": "chaine", "--decoupage": "decoupage", "--partition": "partition", "--etape1": "etape1",
    "--etape2": "etape2", "--appareil": "appareil", "--lot": "lot", "--regroupement": "regroupement",
    "--rejouer": "rejouer", "--afficher": "afficher", "--enregistrer": "enregistrer", "--hors-index": "hors_index"}


def options_refusees(a, ap):
    """Les options données avec --copie-par-camera qu'il refuse : celles dont la valeur n'est plus celle par défaut."""
    return [option for option, nom in REFUS_AVEC_UNE_COPIE_PAR_CAMERA.items() if getattr(a, nom) != ap.get_default(nom)]


def lire_le_traitement():
    """Ce que --copie-par-camera lance (inspection.traitement_adopte.pour_la_commande) : le réglage du traitement,
    ses deux fichiers, reconnus à leur empreinte, son seuil et ses verdicts hors ligne. Arrête sans rien écrire si
    Core ML manque, ou si un fichier n'est pas celui des fiches publiées."""
    from inspection import traitement_adopte
    from scripts import banc_coreml_repete
    etape5 = traitement_adopte.charger_protocoles()[2]
    manques = banc_coreml_repete.ce_qui_manque(etape5)
    if manques:
        sys.exit("Le traitement ne peut pas être lancé ici : " + "; ".join(manques) + ". Installer l'environnement à "
                 f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
    try:
        return traitement_adopte.pour_la_commande()
    except traitement_adopte.Arret as arret:
        sys.exit(f"Arrêt : {arret}. Rien n'a été écrit.")


def inspecter_avec_une_copie_par_camera(evenements, seuil, traitement, cadence, tampon, fin_piece_s, detecteur_arret,
                                        a_la_cloture, reglages, fabriquer=None):
    """Le flux rejoué avec une copie des deux modèles par caméra : chaque caméra a son tampon, son fil et sa copie,
    et la boucle est celle de inspection.copies_du_moteur.servir, comme dans les mesures des étapes 17 à 22. Le
    tampon garde le même nombre d'images, partagé entre les caméras. Rend (la chaîne en ligne, les tampons, les fils
    des caméras, les relevés par image traitée, la durée du flux en secondes). `fabriquer` : pour les tests, ce qui
    tient lieu de inspection.copies_du_moteur.Copies."""
    from inspection import copies_du_moteur
    reglage, chemins = traitement["reglage"], traitement["chemins"]
    # Core ML choisit lui-même ses unités de calcul : comme aux étapes 5 et 10, l'appareil demandé est le processeur
    copies = (fabriquer or copies_du_moteur.Copies)(
        reglage["copies"], len(CAMERAS), (str(chemins["etape1"]), str(chemins["etape2"]), "cpu", *traitement["tailles"]),
        reglage["parts"])
    releves = []
    try:
        chaine = InspectionEnLigne(None, seuil, CAMERAS, fin_piece_s=fin_piece_s, noms_defaut=copies.noms_defaut,
                                   detecteur_arret=detecteur_arret, a_la_cloture=a_la_cloture, **reglages)
        copies.echauffer(cv2.imread(str(evenements[0][2])))             # avant le départ du flux, hors mesure
        tampons = [TamponBorne(tampon // len(CAMERAS)) for _ in CAMERAS]
        depart = time.perf_counter() + 0.5
        apres = reglage["decodage_apres_periodes"] / cadence            # le rejeu fixé à l'étape 22
        cameras = [FilCamera(camera, [e for e in evenements if e[1] == camera], le_sien, depart, cadence, apres)
                   for camera, le_sien in zip(CAMERAS, tampons)]
        for fil in cameras:
            fil.start()
        copies_du_moteur.servir(chaine, copies, tampons, cameras, releves)
        time.sleep(fin_piece_s)
        chaine.verifier_fin(forcer=True)
        duree = time.perf_counter() - depart
    finally:
        copies.fermer()
    return chaine, tampons, cameras, releves, duree


def mesures_avec_une_copie_par_camera(chaine, tampons, cameras, detail, duree_s, budget_ms):
    """Les mesures d'une exécution avec une copie par caméra. Les durées sont calculées à partir du détail écrit à
    côté du rapport, pour qu'elles s'y recalculent : la latence, de la livraison de l'image au résultat de la
    chaîne, puis l'attente dans le tampon et le calcul."""
    from inspection import traitement_adopte
    return {
        "duree_s": round(duree_s, 1),
        "images": {"livrees": sum(t.deposees for t in tampons), "ecartees_tampon_plein": sum(t.ecartees for t in tampons),
                   "livrees_en_retard": sum(fil.retards for fil in cameras), **chaine.compteurs},
        **traitement_adopte.durees_de_la_commande(detail),
        "budget_ms_par_image": round(budget_ms, 1),
        "alerte_apres_ms": resumer_latences_ms([p["alerte_apres_ms"] for p in chaine.pieces
                                                if p["alerte_apres_ms"] is not None]),
        "duree_piece_ms": resumer_latences_ms([p["duree_ms"] for p in chaine.pieces]),
        "delai_verdict_ms": resumer_latences_ms([p["delai_verdict_ms"] for p in chaine.pieces])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--partition", default="test")
    ap.add_argument("--appareil", default="auto")
    ap.add_argument("--cadence", type=float, default=15.0, help="images par seconde et par caméra")
    ap.add_argument("--lot", type=int, default=3, help="images traitées ensemble, au plus (3 = une par caméra)")
    ap.add_argument("--tampon", type=int, default=6, help="capacité du tampon; plein, il écarte la plus vieille image")
    ap.add_argument("--regroupement", type=float, default=10.0,
                    help="millisecondes d'attente, au plus, pour réunir dans un même lot les caméras d'un même instant")
    ap.add_argument("--fin-piece", type=float, default=0.5, help="secondes sans voir la pièce avant de rendre le verdict")
    ap.add_argument("--pause", type=float, default=1.0, help="secondes sans image entre deux passages")
    ap.add_argument("--arret", type=float, default=0.0, help="secondes d'arrêt de la ligne au milieu de chaque passage")
    ap.add_argument("--sans-detecteur-arret", action="store_true", help="traiter aussi les images immobiles")
    ap.add_argument("--ordre", choices=("cle", "alterne"), default="cle",
                    help="ordre des passages : celui des clés, ou une pièce défectueuse puis une conforme")
    ap.add_argument("--limite", type=int, help="nombre de passages (essai rapide)")
    ap.add_argument("--hors-index", help="index des vidéos (docs/medias/index.json) : les passages que les vidéos "
                                         "courtes montrent déjà sont écartés, pour ne pas montrer deux fois le même")
    ap.add_argument("--rejouer", action="store_true", help="sans modèle : détections de resultats/<découpage>/brut")
    ap.add_argument("--chaine", type=int, choices=sorted(VERSIONS), default=VERSION_DE_DEPART,
                    help="version de la chaîne (1 : celle des mesures publiées; 2 : étape 9 du journal)")
    ap.add_argument("--copie-par-camera", action="store_true",
                    help="avec Core ML, une copie des deux modèles par caméra : le traitement de l'étape 22 du journal")
    ap.add_argument("--afficher", action="store_true", help="poste d'inspection dans le navigateur")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--enregistrer", help="écrit l'écran du poste dans ce fichier .mp4, avec son affiche .jpg")
    ap.add_argument("--ralenti", type=float, default=1.0,
                    help="l'enregistrement est lu ce nombre de fois plus lentement qu'il n'a été capté (1 = vitesse réelle)")
    ap.add_argument("--suffixe", default="", help="ajouté au nom du fichier de mesures (ex. _arret)")
    ap.add_argument("--etape1")
    ap.add_argument("--etape2")
    ap.add_argument("--sortie", help=argparse.SUPPRESS)     # un essai de scripts/banc_traitement_adopte.py
    a = ap.parse_args()

    traitement = None
    if a.copie_par_camera:
        refusees = options_refusees(a, ap)
        if refusees:
            sys.exit(f"--copie-par-camera ne se combine pas avec {', '.join(refusees)} : rien n'en a été jugé ni mesuré "
                     "avec ce traitement (configs/traitement_adopte.toml, point 5).")
        traitement = lire_le_traitement()
    elif a.sortie:
        sys.exit("--sortie ne se donne qu'avec --copie-par-camera.")

    if a.rejouer and a.arret:
        sys.exit("--arret demande les images (le détecteur d'arrêt compare des pixels) : à utiliser sans --rejouer")
    partitions, _ = charger_decoupage(fichier_decoupage(a.decoupage))
    cles = partitions[a.partition]
    if a.hors_index:
        deja = {p["cle"] for m in json.loads(Path(a.hors_index).read_text())["medias"] if not m.get("complet")
                for p in m["passages"]}
        cles = [c for c in cles if c not in deja]
    cles = ordonner(cles, a.ordre)[:a.limite]
    reglages, mesures = reglages_de_la_version(a.chaine), RESULTATS / a.decoupage / dossier_de_la_version(a.chaine)
    if traitement:                      # le seuil et les verdicts hors ligne de sa chaîne (étape 12 du journal)
        mesures, seuil, hors_ligne = traitement["dossier"], traitement["seuil"], traitement["verdicts"]
        reglages = reglages_de_la_version(traitement["chaine_en_ligne"])
    else:
        evaluation = mesures / "evaluation.json"
        if not evaluation.exists():
            sys.exit(f"{evaluation} manque : lancer d'abord scripts/"
                     f"{'evaluer_passages' if a.chaine == VERSION_DE_DEPART else 'chaine_v2'}.py (le seuil vient de la "
                     "validation)")
        rapport_hors_ligne = json.loads(evaluation.read_text())
        seuil = rapport_hors_ligne["seuil"]["seuil"]
        hors_ligne = {l["cle"]: l["verdict"] for l in rapport_hors_ligne.get(f"passages_{a.partition}", [])}

    dossier = EXECUTIONS / a.decoupage / (mesures.name if traitement else dossier_de_la_version(a.chaine)) \
        / ("en_ligne_rejoue" if a.rejouer else "en_ligne")
    journal_fichier = dossier / "journal.sqlite"
    journal_fichier.unlink(missing_ok=True)             # une exécution = un journal
    journal = Journal(journal_fichier)

    def a_la_cloture(piece, vues, analyses):
        a_revoir = None
        if piece["verdict"] != OK and not a.rejouer:
            a_revoir = str(enregistrer_a_revoir(dossier / "a_revoir", piece, vues, analyses).relative_to(dossier))
        journal.noter(piece, a_revoir)
        print(f"pièce {piece['numero']:>3} : {piece['verdict']:<13} score "
              f"{'—' if piece['score'] is None else format(piece['score'], '.2f')}  ({piece['sources'][0] if piece['sources'] else '?'})",
              flush=True)

    if a.rejouer:
        brut = charger_brut(a.decoupage, a.partition)
        chaine, livrees = rejouer(brut, cles, seuil, a.cadence, a.pause, a.fin_piece, a_la_cloture, **reglages)
        rapport = {"decoupage": a.decoupage, "partition": a.partition, "mode": "rejoue",
                   "detections": f"brut/{a.partition}.json.gz", "seuil": round(seuil, 4),
                   "reglages": {"cadence": a.cadence, "fin_piece_s": a.fin_piece, "pause_s": a.pause, "arret_s": a.arret,
                                **reglages},
                   "images": {"livrees": livrees, **chaine.compteurs},
                   **comparer(chaine.pieces, cles, hors_ligne), "pieces": chaine.pieces,
                   "date": time.strftime("%Y-%m-%d %H:%M")}
        sortie = mesures / f"en_ligne_rejoue{a.suffixe}.json"
    elif traitement:
        from inspection import traitement_adopte
        from inspection.quantification import MOTEURS, versions_moteur
        evenements = programme(images_du_disque(a.racine, cles), cles, a.cadence, a.pause, a.arret)
        chaine, tampons, cameras, releves, duree = inspecter_avec_une_copie_par_camera(
            evenements, seuil, traitement, a.cadence, a.tampon, a.fin_piece,
            None if a.sans_detecteur_arret else DetecteurArret(), a_la_cloture, reglages)
        detail = traitement_adopte.detail_de_la_commande(releves, chaine.latences_ms)
        etape5, commande = traitement["etape5"], traitement["protocole"]["commande"]
        rapport = {
            "decoupage": a.decoupage, "partition": a.partition, "mode": "direct",
            "traitement": {"nom": traitement["nom"], "reglage": traitement["reglage"],
                           "etape_du_journal": traitement["protocole"]["mesure"]["etape_du_journal"]},
            "materiel": nom_appareil("cpu", MOTEURS[etape5["moteur"]["nom"]].get("unites")), "moteur": "Core ML",
            "modeles": {etape: dict(modele) for etape, modele in traitement["fiche"].items()},
            "seuil": round(seuil, 4),
            "reglages": {"cameras": len(CAMERAS), "cadence": a.cadence, "copies": len(cameras),
                         "tailles": dict(zip(("etape1", "etape2"), traitement["tailles"])),
                         "tampon_par_camera": a.tampon // len(CAMERAS), "fin_piece_s": a.fin_piece, "pause_s": a.pause,
                         "arret_s": a.arret, "detecteur_arret": not a.sans_detecteur_arret,
                         "decodage_apres_periodes": traitement["reglage"]["decodage_apres_periodes"],
                         "ordre": a.ordre, **reglages},
            **mesures_avec_une_copie_par_camera(chaine, tampons, cameras, detail, duree, traitement["budget_ms"]),
            **comparer(chaine.pieces, cles, hors_ligne), "pieces": chaine.pieces,
            "versions": dict(versions(), **versions_moteur(etape5["moteur"]["nom"])),
            "date": time.strftime("%Y-%m-%d %H:%M")}
        if a.limite:
            rapport["limite_passages"] = a.limite        # essai : pas une mesure à publier
        en_ligne = Path(commande["rapport"]).stem
        sortie = Path(a.sortie) if a.sortie else mesures / f"{en_ligne}{a.suffixe}.json"
        # le détail s'écrit d'abord : un rapport présent dit que l'exécution est allée au bout
        sortie.parent.mkdir(parents=True, exist_ok=True)
        traitement_adopte.ecrire_le_detail_de_la_commande(
            sortie.with_name(commande["detail"].replace(en_ligne, sortie.name.removesuffix(".json"), 1)), detail)
    else:
        from inspection.chaine import ChaineInspection
        evenements = programme(images_du_disque(a.racine, cles), cles, a.cadence, a.pause, a.arret)
        appareil = appareil_auto(a.appareil)
        poids = POIDS / a.decoupage
        modeles = ChaineInspection(a.etape1 or poids / "etape1.pt", a.etape2 or poids / f"{JEU_ETAPE2}.pt", appareil)
        lots = []

        def inferer(lot):
            debut = time.perf_counter()
            resultats = modeles.traiter_lot([image.pixels for image in lot])
            lots.append((len(lot), (time.perf_counter() - debut) * 1000))
            return resultats

        chaine = InspectionEnLigne(inferer, seuil, CAMERAS, fin_piece_s=a.fin_piece, noms_defaut=modeles.noms_defaut,
                                   detecteur_arret=None if a.sans_detecteur_arret else DetecteurArret(),
                                   a_la_cloture=a_la_cloture, **reglages)
        modeles.echauffer(cv2.imread(str(evenements[0][2])), a.lot)     # initialisation du GPU, hors mesure

        tampon = TamponBorne(a.tampon)
        arret_affichage, enregistrement, serveur, fil_affichage = threading.Event(), None, None, None
        if a.afficher or a.enregistrer:
            from inspection.affichage import Diffuseur, demarrer_serveur
            diffuseur = Diffuseur() if a.afficher else None
            enregistrement = [] if a.enregistrer else None
            if a.afficher:
                serveur = demarrer_serveur(diffuseur, journal, a.port)
                print(f"poste d'inspection : http://127.0.0.1:{a.port}", flush=True)

            def pied():
                latence = resumer_latences_ms(chaine.latences_ms[-300:])
                bilan = {v: sum(p["verdict"] == v for p in chaine.pieces) for v in (NOK, OK, NON_CONCLUANT)}
                return (f"pièces : {len(chaine.pieces)} · NOK : {bilan[NOK]} · OK : {bilan[OK]} · non concluantes : "
                        f"{bilan[NON_CONCLUANT]} · latence médiane : "
                        f"{'—' if latence is None else format(latence['mediane'], '.0f')} ms · images écartées : "
                        f"{tampon.ecartees}")

            fil_affichage = threading.Thread(target=boucle_affichage, daemon=True, args=(
                chaine, diffuseur, arret_affichage, CAMERAS, pied, 360, enregistrement))
            fil_affichage.start()

        depart = time.perf_counter() + 0.5
        cameras = [FilCamera(c, [e for e in evenements if e[1] == c], tampon, depart, a.cadence) for c in CAMERAS]
        for fil in cameras:
            fil.start()
        while True:
            lot = tampon.retirer(a.lot, attente=0.02, regroupement=a.regroupement / 1000)
            if lot:
                chaine.traiter(lot)
            else:
                chaine.verifier_fin()
                if not any(fil.is_alive() for fil in cameras) and len(tampon) == 0:
                    break
        time.sleep(a.fin_piece)
        chaine.verifier_fin(forcer=True)
        duree = time.perf_counter() - depart
        if fil_affichage is not None:
            time.sleep(1.0)                             # le dernier verdict reste à l'écran
            arret_affichage.set()
            fil_affichage.join()
        ecran = None
        if enregistrement:
            from inspection.dessin import affiche_video, ecrire_video
            fichier = Path(a.enregistrer)
            # l'écran est capté à sa vitesse réelle; « ralenti » ne change que la vitesse de lecture du fichier
            ips = IPS_ECRAN / a.ralenti
            ecrire_video(enregistrement, fichier, ips=ips, crf=22)
            affiche_video(enregistrement[-1], fichier.with_suffix(".jpg"))
            ecran = {"fichier": fichier.name, "affiche": fichier.with_suffix(".jpg").name,
                     "images_captees_par_seconde": IPS_ECRAN, "images_par_seconde": round(ips, 2),
                     "ralenti": a.ralenti, "duree_captee_s": round(len(enregistrement) / IPS_ECRAN, 1),
                     "duree_s": round(len(enregistrement) / ips, 1)}
            print(f"-> {fichier}")
        if serveur is not None:
            serveur.shutdown()

        rapport = {
            "decoupage": a.decoupage, "partition": a.partition, "mode": "direct", "appareil": nom_appareil(appareil),
            "moteur": "PyTorch", "poids": {"etape1": Path(a.etape1 or poids / "etape1.pt").name,
                                           "etape2": Path(a.etape2 or poids / f"{JEU_ETAPE2}.pt").name},
            "seuil": round(seuil, 4),
            "reglages": {"cameras": len(CAMERAS), "cadence": a.cadence, "lot_max": a.lot, "tampon": a.tampon,
                         "regroupement_ms": a.regroupement,
                         "fin_piece_s": a.fin_piece, "pause_s": a.pause, "arret_s": a.arret,
                         "detecteur_arret": not a.sans_detecteur_arret, "affichage": bool(a.afficher or a.enregistrer),
                         "ordre": a.ordre, **reglages},
            **mesures_direct(chaine, tampon.deposees, tampon.ecartees, sum(fil.retards for fil in cameras), lots, duree),
            **comparer(chaine.pieces, cles, hors_ligne), "pieces": chaine.pieces,
            "versions": versions(), "date": time.strftime("%Y-%m-%d %H:%M")}
        if ecran:
            rapport["enregistrement"] = ecran
        sortie = mesures / f"en_ligne{a.suffixe}.json"
    journal.fermer()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rapport.items() if k != "pieces"}, indent=1, ensure_ascii=False))
    print(f"-> {sortie}")


if __name__ == "__main__":
    main()
