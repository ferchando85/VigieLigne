"""Ce qui s'allonge quand trois copies calculent ensemble : l'étape 19 du journal (configs/parts_du_calcul.toml).

À l'étape 18, chaque caméra a sa copie des deux modèles dans un processus à elle, l'étape 1 de chaque copie reçoit
320 px, et le calcul d'une image prend plus de temps qu'avec une seule copie de la même chaîne. Ici, le même flux est
rejoué de trois façons, avec les mêmes fichiers de modèles : le traitement de l'étape 18, la référence; le même, le
rejeu décodant l'image suivante une demi-période après la livraison, hors du calcul, que la grille lit; et une seule
copie, à côté. Dans les trois, chaque copie relève son calcul part par part, et le rejeu relève la durée de chaque
décodage et le retard de chaque livraison.

  - ChaineChronometree : la chaîne publiée, qui garde en plus les trois durées que la bibliothèque relève à chaque
    appel d'un modèle, et la durée de la chaîne entière.
  - protocole_du_flux : le protocole que lisent les fonctions de l'étape 11, tiré de celui de l'étape 18.
  - mesurer : les répétitions du protocole, avec la fonction de l'étape 11 (inspection.flux.mesurer). Une
    répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et refaite.
  - synthese : les répétitions côte à côte, la grille des étapes 15 à 18 pour le décodage décalé face à la
    référence; à côté, hors de la grille, les durées des instants complets, le calcul part par part et les
    livraisons. Une fonction pure : elle ne lit que les rapports et leur détail.
  - relire : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse.

La copie par caméra et la boucle qui sert le flux sont celles de l'étape 17 (inspection.copies_du_moteur); la chaîne,
ses fichiers, son seuil et ses verdicts hors ligne, ceux de l'étape 18 (inspection.copies_a_320). Aucun fichier des
étapes 10 à 18 n'est réécrit : tout s'écrit dans resultats/<découpage>/parts_du_calcul/.
"""
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from . import copies_a_320, copies_du_moteur, flux, pixels, repetitions
from .chaine import ChaineInspection
from .chemins import EXECUTIONS, RACINE, RESULTATS
# la grille, ses lectures et la lecture d'un traitement face à la référence : celles des étapes 15 à 18
from .lot_exporte import LECTURES, combinaison, lire_plusieurs_traitements
from .un_seul_appel import INCOMPLETE, NON_SUIVI, PAS_PLUS_COURT, PLUS_COURT, TENU, _plage

PROTOCOLE = RACINE / "configs" / "parts_du_calcul.toml"
COMMANDE = RACINE / "scripts" / "banc_parts_du_calcul.py"
ETAPES = pixels.ETAPES
Arret = flux.Arret

# ce que la chaîne relève pour chaque image, en ms, dans l'ordre du détail publié : la chaîne entière, puis chaque
# étape avec les trois durées que la bibliothèque relève elle-même, le recadrage, et le nombre d'appels à l'étape 2
COLONNES = ("chaine", "etape1", "etape1_preparation", "etape1_moteur", "etape1_suite", "recadrage", "etape2",
            "etape2_preparation", "etape2_moteur", "etape2_suite", "appels_etape2")
DE_LA_BIBLIOTHEQUE = {"preparation": "preprocess", "moteur": "inference", "suite": "postprocess"}
CALCUL, MOTEUR, AUTOUR, REMISE = "calcul", "moteur", "autour", "remise"
FAMILLES = (MOTEUR, AUTOUR, REMISE)     # leur somme redonne le calcul d'une image
PARTS = (CALCUL, *FAMILLES, *COLONNES[:-1])
LIVRAISONS = ("instant", "camera", "decodage", "retard")


# ------------------------------------------------------------------ la chaîne qui relève son calcul part par part

def parts_d_une_image(chaine, ms, appels):
    """Les parts d'une image, dans l'ordre de COLONNES. `chaine` : la durée de la chaîne entière, en ms; `ms` : ce
    que la chaîne publiée relève déjà (l'étape 1, le recadrage, l'étape 2); `appels` : pour chaque appel d'un modèle,
    dans l'ordre, les trois durées que la bibliothèque a relevées. Le premier appel est celui de l'étape 1; les
    suivants, un par pièce repérée, ceux de l'étape 2, dont les durées s'additionnent."""
    premier, suivants = appels[0], appels[1:]
    parts = {"chaine": chaine, "etape1": ms["etape1"], "recadrage": ms["recadrage"], "etape2": ms["etape2"],
             "appels_etape2": len(suivants)}
    for part, cle in DE_LA_BIBLIOTHEQUE.items():
        parts[f"etape1_{part}"] = premier[cle]
        parts[f"etape2_{part}"] = sum(appel[cle] for appel in suivants)
    return {colonne: round(float(parts[colonne]), 3) for colonne in COLONNES}


class ChaineChronometree(ChaineInspection):
    """La chaîne publiée, qui relève en plus son calcul part par part. Elle fait les mêmes appels aux modèles, avec
    les mêmes arguments, et rend les mêmes détections : elle garde en plus les durées que la bibliothèque relève à
    chaque appel, et lit l'horloge au début et à la fin de chaque image. Les parts sont rendues avec les durées de
    l'image, sous « parts »."""

    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)
        self._appels = []

    def _predire(self, modele, image, taille, conf):
        r = modele.predict(image, imgsz=taille, conf=conf, device=self.appareil, verbose=False)[0]
        self._appels.append(dict(r.speed))
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)

    def traiter(self, image):
        self._appels = []
        debut = time.perf_counter()
        resultat = super().traiter(image)
        chaine = (time.perf_counter() - debut) * 1000
        resultat["ms"]["parts"] = parts_d_une_image(chaine, resultat["ms"], self._appels)
        return resultat


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 19, puis ceux des étapes 11, 5 et 10) : le premier ne redéfinit rien de ce que fixent
    les trois autres."""
    import tomllib
    protocole = tomllib.loads(Path(chemin).read_text())
    return (protocole, *flux.charger_protocoles(Path(chemin).parent / protocole["etape_11"]["protocole"]))


def protocole_lu(protocole, configs=None):
    """Le protocole de l'étape 18, que cette étape lit pour la copie par caméra, la chaîne, son seuil et ses
    verdicts, dans le même dossier que le sien."""
    import tomllib
    configs = Path(configs) if configs else PROTOCOLE.parent
    return tomllib.loads((configs / protocole["etape_18"]["protocole"]).read_text())


def traitements(protocole):
    """(la référence, le traitement que la grille lit, celui qui est rejoué à côté)."""
    t = protocole["traitements"]
    if len(t["lus"]) != 1 or len(t["a_cote"]) != 1:
        raise Arret("cette étape lit un seul traitement face à la référence, et en rejoue un seul à côté")
    return t["reference"], t["lus"][0], t["a_cote"][0]


def protocole_du_flux(protocole, etape11, configs=None):
    """Le protocole que lisent les fonctions de l'étape 11 (inspection.flux), pour cette étape. De l'étape 18, tels
    quels : le flux, la chaîne en ligne, les étapes 5 et 10, l'état de la machine, la précision, et son traitement à
    une copie par caméra dont l'étape 1 passe à 320 px, la référence. De cette étape : le dossier des mesures, le
    traitement dont le rejeu décode après le calcul, la seule copie rejouée à côté, les répétitions et leur ordre.
    Les trois traitements chargent la chaîne qui relève ses parts. Une seule arrivée."""
    etape18 = protocole_lu(protocole, configs)
    e11, e18, t = protocole["etape_11"], protocole["etape_18"], protocole["traitements"]
    if (e11["protocole"], e11["arrivee"]) != (etape18["etape_11"]["protocole"], etape18["etape_11"]["arrivee"]):
        raise Arret("le flux et l'arrivée ne sont pas ceux que l'étape 18 lit dans le protocole de l'étape 11")
    fusion = copies_a_320.protocole_du_flux(etape18, etape11, configs)
    reference, lu, seule = traitements(protocole)
    de_reference = fusion["traitements"].get(reference) or {}
    if reference != e18["traitement"] or reference != copies_a_320.traitement_lu(etape18) \
            or de_reference.get("copies") != copies_du_moteur.PROCESSUS:
        raise Arret(f"la référence « {reference} » n'est pas le traitement que l'étape 18 a lu : une copie par caméra "
                    "dans trois processus, l'étape 1 à 320 px")
    memes = ("moteur", "chaine", "lot_max", "regroupement_ms")
    if any(t[lu].get(cle) != de_reference.get(cle) for cle in (*memes, "copies")):
        raise Arret(f"le traitement « {lu} » ne tient pas ses copies ou sa chaîne comme la référence")
    if not 0 < t[lu].get("decodage_apres_periodes", 0) < 1:
        raise Arret(f"le traitement « {lu} » ne dit pas quelle part de la période le rejeu attend avant de décoder")
    if t[seule].get("copies") or t[seule].get("decodage_apres_periodes") \
            or any(t[seule].get(cle) != de_reference.get(cle) for cle in memes):
        raise Arret(f"le traitement « {seule} » n'est pas la chaîne de la référence avec une seule copie du moteur")
    if tuple(protocole["parts"]["colonnes"]) != COLONNES or tuple(protocole["parts"]["familles"]) != FAMILLES \
            or tuple(protocole["livraisons"]["colonnes"]) != LIVRAISONS:
        raise Arret("les parts ou les livraisons du protocole ne sont pas celles que la commande relève")
    releve = protocole["parts"]["releve"]
    return {**fusion, "mesure": protocole["mesure"],
            "traitements": {"noms": [reference, lu, seule], reference: {**de_reference, "parts": releve},
                            lu: {**t[lu], "parts": releve}, seule: {**t[seule], "parts": releve}},
            "repetitions": protocole["repetitions"], "ordre": protocole["ordre"],
            "lecture": {"traitement": lu, "arrivee": e11["arrivee"], "precision_ms": fusion["lecture"]["precision_ms"]}}


def tailles_du_rejeu(protocole, etape11, traitement, configs=None):
    """(taille de l'étape 1, taille de l'étape 2) à donner au rejeu : celles de la chaîne, la même pour les trois
    traitements."""
    return pixels.tailles(protocole_du_flux(protocole, etape11, configs)["traitements"][traitement]["chaine"])


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : le journal et la file de révision de chaque rejeu, les essais."""
    return EXECUTIONS / "parts_du_calcul"


# ------------------------------------------------------------------ ce que l'étape 18 gardait déjà pour la chaîne

def lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine=RESULTATS, configs=None):
    """Ce que la mesure de l'étape 11 relit pour le moteur des trois traitements : la fiche de ses deux fichiers,
    son seuil et ses verdicts hors ligne. Ce sont ceux que l'étape 18 gardait pour la chaîne dont l'étape 1 passe à
    320 px, lus dans les fichiers publiés de l'étape 12; toutes les vérifications de l'étape 18 sont refaites, et la
    première qui manque arrête."""
    fusion, etape18 = protocole_du_flux(protocole, etape11, configs), protocole_lu(protocole, configs)
    lus = copies_a_320.lire_les_modeles_et_les_verdicts(etape18, etape11, etape5, racine, configs)
    moteur = fusion["traitements"][protocole["traitements"]["reference"]]["moteur"]
    return {"fiche": {**lus["fiche"], "modeles": {moteur: lus["fiche"]["modeles"][moteur]}},
            "seuils": {moteur: lus["seuils"][moteur]}, "verdicts": {moteur: lus["verdicts"][moteur]}}


# ------------------------------------------------------------------ la mesure

def executer_dans_un_processus(protocole_flux, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
    """Un rejeu du flux, dans un processus à lui (scripts/banc_parts_du_calcul.py executer) : rend ce qu'il a relevé.
    Le processus relit le protocole de cette étape : `protocole_flux` ne lui est pas transmis."""
    sortie = Path(travail) / "execution.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.unlink(missing_ok=True)
    commande = [sys.executable, str(COMMANDE), "executer", "--traitement", traitement, "--arrivee", arrivee,
                "--etape1", str(modeles["etape1"]), "--etape2", str(modeles["etape2"]), "--seuil", repr(float(seuil)),
                "--sortie", str(sortie)] + (["--limite", str(limite)] if limite else [])
    code = subprocess.run(commande, timeout=flux.DELAI_D_UNE_EXECUTION_S).returncode
    if code != 0 or not sortie.exists():
        raise RuntimeError(f"le rejeu du flux a échoué (code {code})")
    return json.loads(sortie.read_text())


def mesurer(protocole, etape5, etape11, racine=RESULTATS, limite=None, travail=None, dossier_poids=None,
            executer=executer_dans_un_processus, relever=repetitions.etat_de_la_machine,
            verifier_la_chaine=pixels.verifier_les_modeles, chemin=PROTOCOLE):
    """Les répétitions du protocole, avec la fonction de mesure de l'étape 11 : elle relève l'état de la machine,
    vérifie avant chaque répétition l'empreinte des deux fichiers de la chaîne, ceux de l'étape 12, suit l'ordre
    écrit, ne refait jamais une répétition complète et met de côté une répétition interrompue. Avec `limite`, c'est
    un essai, écrit hors des mesures publiées. Rend les rapports des répétitions mesurées dans cet appel."""
    fusion, etape18 = protocole_du_flux(protocole, etape11), protocole_lu(protocole)
    moteur = fusion["traitements"][protocole["traitements"]["reference"]]["moteur"]
    chaine = etape18["etape_12"]["chaine"]

    def lire(fusion, etape5, racine):
        return lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine)

    def verifier(fiche, etape5, dossier_poids):
        de_la_chaine = verifier_la_chaine(copies_a_320.lire_l_etape_12(etape18, etape5, racine)["fiche"], etape5,
                                          dossier_poids)
        return {moteur: pixels.modeles_de_la_chaine(de_la_chaine, chaine)}
    return flux.mesurer(fusion, etape5, racine, limite, travail or dossier_de_travail(), dossier_poids, executer,
                        relever, verifier, chemin, lire)


# ------------------------------------------------------------------ le calcul part par part et les livraisons

def _instants_complets(images, cameras):
    """Les instants dont chaque caméra a une ligne. `images` : des lignes qui commencent par l'instant."""
    tailles = Counter(image[0] for image in images)
    return {instant for instant, taille in tailles.items() if taille == cameras}


def parts_d_une_execution(detail, cameras):
    """{part: médiane en ms} sur les images des instants complets d'une exécution, à partir de son détail publié :
    le calcul que le rejeu a relevé, les trois familles dont la somme le redonne image par image (les appels au
    moteur, ce qui les entoure dans la copie, la remise), puis chaque part que la chaîne a relevée. Rend aussi le
    nombre de ces images. None si l'exécution ne porte pas de parts."""
    images, parts = detail.get("images") or [], detail.get("parts")
    if not parts or not images:
        return None
    if tuple(parts["colonnes"]) != COLONNES or len(parts["images"]) != len(images):
        raise Arret("le détail publié ne porte pas une ligne de parts par image traitée, dans les colonnes du protocole")
    complets = _instants_complets(images, cameras)
    series = {part: [] for part in PARTS}
    for image, ligne in zip(images, parts["images"]):
        if image[0] not in complets:
            continue
        part = dict(zip(COLONNES, ligne))
        moteur = part["etape1_moteur"] + part["etape2_moteur"]
        series[CALCUL].append(image[3])
        series[MOTEUR].append(moteur)
        series[AUTOUR].append(part["chaine"] - moteur)
        series[REMISE].append(image[3] - part["chaine"])
        for colonne in COLONNES[:-1]:
            series[colonne].append(part[colonne])
    if not series[CALCUL]:
        return None
    return {"images": len(series[CALCUL]), **{part: flux.resumer(valeurs)["mediane"] for part, valeurs in series.items()}}


def livraisons_d_une_execution(detail, cameras):
    """Ce que le rejeu a relevé en livrant, à partir du détail publié d'une exécution : la durée d'un décodage (les
    images relivrées, non décodées, sont laissées de côté), le retard d'une livraison sur l'instant prévu, et, pour
    chaque instant où chaque caméra a livré, le temps entre la première et la dernière livraison. None si
    l'exécution ne porte pas de livraisons."""
    livraisons = detail.get("livraisons")
    if not livraisons or not livraisons.get("images"):
        return None
    if tuple(livraisons["colonnes"]) != LIVRAISONS:
        raise Arret("le détail publié ne porte pas les livraisons dans les colonnes du protocole")
    lignes = livraisons["images"]
    complets, par_instant = _instants_complets(lignes, cameras), {}
    for instant, _, _, retard in lignes:
        if instant in complets:
            par_instant.setdefault(instant, []).append(retard)
    return {"livrees": len(lignes), "decodees": sum(ligne[2] > 0 for ligne in lignes),
            "decodage_ms": flux.resumer([ligne[2] for ligne in lignes if ligne[2] > 0]),
            "retard_ms": flux.resumer([ligne[3] for ligne in lignes]),
            "ecart_ms": flux.resumer([round(max(retards) - min(retards), 2) for retards in par_instant.values()])}


def _ecarts(grandes, petites):
    """{part: [écart par répétition]} entre deux traitements, pour les répétitions où les deux sont mesurés."""
    communes = sorted(set(grandes) & set(petites))
    return {"repetitions": communes,
            **{part: [round(grandes[numero][part] - petites[numero][part], 2) for numero in communes] for part in PARTS}}


def lire_les_parts(resultat, protocole, rapports, details):
    """Ajoute à la synthèse ce que cette étape publie à côté de la grille. Pour chaque traitement, le nombre de
    copies et, à partir du détail, la médiane de chaque part du calcul aux instants complets et ce que le rejeu a
    relevé en livrant, une valeur par répétition. Puis, répétition par répétition : l'allongement, soit ce que
    chaque médiane gagne de la seule copie aux trois copies de la référence; et ce que le décodage décalé retire à
    chacune. Aucune règle ne se lit sur ces chiffres."""
    reference, lu, seule = traitements(protocole)
    cameras, par_traitement = protocole["instants_complets"]["images"], {}
    for rapport, detail in zip(rapports, details):
        for execution in rapport["executions"]:
            if not execution.get("conditions"):
                continue
            publie = next(d for d in detail["executions"] if d["rang"] == execution["rang"])
            parts, livraisons = parts_d_une_execution(publie, cameras), livraisons_d_une_execution(publie, cameras)
            if parts and livraisons:
                par_traitement.setdefault(execution["traitement"], {})[rapport["numero"]] = (parts, livraisons)
    for nom, mesurees in par_traitement.items():
        c, numeros = resultat["combinaisons"][combinaison(protocole, nom)], sorted(mesurees)
        c["parts"] = {"repetitions": numeros, "images": [mesurees[n][0]["images"] for n in numeros],
                      **{part: [mesurees[n][0][part] for n in numeros] for part in PARTS}}
        c["livraisons"] = {
            "repetitions": numeros, **{cle: [mesurees[n][1][cle] for n in numeros] for cle in ("livrees", "decodees")},
            **{duree: {chiffre: [mesurees[n][1][f"{duree}_ms"][chiffre] for n in numeros if mesurees[n][1][f"{duree}_ms"]]
                       for chiffre in flux.CHIFFRES} for duree in ("decodage", "retard", "ecart")}}
    if not all(nom in par_traitement for nom in (reference, lu, seule)):
        return resultat
    medianes = {nom: {numero: parts for numero, (parts, _) in mesurees.items()} for nom, mesurees in par_traitement.items()}
    resultat["parts"] = {
        "note": "à côté, hors de la grille : la médiane de chaque part du calcul d'une image, en ms, sur les images des "
                "instants complets; aucune règle ne se lit sur ces chiffres",
        "parts": list(PARTS), "familles": list(FAMILLES), "une_copie": seule, "reference": reference, "decale": lu,
        "allongement": _ecarts(medianes[reference], medianes[seule]),
        "retire": _ecarts(medianes[reference], medianes[lu])}
    return resultat


# ------------------------------------------------------------------ la synthèse

def rappel_de_l_etape_18(protocole, synthese_18):
    """Ce que l'étape 18 a publié pour le traitement qui sert ici de référence, à rappeler à côté sans le réécrire."""
    e18 = protocole["etape_18"]
    c = (synthese_18 or {}).get("combinaisons", {}).get(combinaison(protocole, e18["traitement"]))
    if not c or not c.get("mesurees"):
        return None
    return {"fichier": f"{e18['dossier']}/{e18['synthese']}", "traitement": e18["traitement"],
            "arrivee": protocole["etape_11"]["arrivee"], "repetitions": c["mesurees"],
            "total": {chiffre: _plage(c["total"][chiffre]) for chiffre in ("mediane", "p95")},
            "calcul": {"mediane": _plage(c["calcul"]["mediane"])},
            "note": "la mesure publiée de l'étape 18, avec le même traitement : elle n'est pas réécrite"}


def synthese(protocole, etape5, etape11, rapports, etape_18=None, details=None, chemin=PROTOCOLE):
    """Les répétitions côte à côte et la grille de lecture. La synthèse de l'étape 11 fait le tableau des trois
    traitements, avec ses quatre conditions; la lecture du décodage décalé face à la référence est celle des étapes
    16 à 18 (inspection.lot_exporte) : la grille de l'étape 15, la lecture de l'étape et, à côté, les durées par
    instant. Cette étape y ajoute, à côté, le calcul part par part et les livraisons. `etape_18` : la synthèse
    publiée de l'étape 18, rappelée à côté; `details` : le détail publié de chaque rapport, dans le même ordre.
    Rien ne dépend du moment où la synthèse est faite : relue, elle redonne le même fichier."""
    fusion, etape17 = protocole_du_flux(protocole, etape11), copies_a_320.protocoles_lus(protocole_lu(protocole))[0]
    resultat = flux.synthese(fusion, etape5, rapports, None, None, chemin)
    if resultat.get("materiel_de_la_reference") is None:
        resultat.pop("materiel_de_la_reference", None)      # aucun traitement de cette étape n'utilise les poids PyTorch
    lire_plusieurs_traitements(resultat, protocole, fusion, rapports, details)
    for c in resultat["combinaisons"].values():
        reglage = fusion["traitements"][c["traitement"]]
        c["copies"] = ({"nombre": etape17["copies"]["nombre"], "dans": reglage["copies"]} if reglage.get("copies")
                       else {"nombre": 1})
        c["tailles"] = dict(zip(ETAPES, pixels.tailles(reglage["chaine"])))
        c["decodage_apres_periodes"] = reglage.get("decodage_apres_periodes", 0.0)
    if details:
        lire_les_parts(resultat, protocole, rapports, details)
    rappel = rappel_de_l_etape_18(protocole, etape_18)
    if rappel:
        resultat["etape_18"] = rappel
    return resultat


# ------------------------------------------------------------------ relire ce qui est publié

def relire(protocole, etape5, etape10, etape11, racine=RESULTATS, chemin=PROTOCOLE):
    """Refait la synthèse à partir des rapports publiés, sans rien mesurer, après avoir vérifié que chaque chiffre se
    recalcule à partir du détail publié. Rend (synthèse, nombre de chiffres vérifiés)."""
    fusion = protocole_du_flux(protocole, etape11)
    publies = flux.rapports_publies(fusion, etape5, racine)
    if not publies:
        raise Arret("aucune répétition complète n'est mesurée : pas de synthèse")
    budget, periode = flux.budget_ms(etape5), flux.periode_ms(fusion)
    decimales = flux.decimales_de_la_grille(fusion)
    attendus, verifies = lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine)["verdicts"], 0
    for rapport, detail in publies:
        ecarts, nombre = flux.ecarts_avec_le_detail(rapport, detail, attendus, budget, periode, decimales)
        if ecarts:
            raise Arret("le détail publié ne redonne pas le rapport : " + "; ".join(ecarts[:5]))
        verifies += nombre
    e18 = protocole["etape_18"]
    publiee = Path(racine) / etape5["mesure"]["decoupage"] / e18["dossier"] / e18["synthese"]
    resultat = synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                        json.loads(publiee.read_text()) if publiee.exists() else None,
                        [detail for _, detail in publies], chemin)
    (dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["synthese"]).write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
