"""Le recadrage sur plusieurs fils : l'étape 20 du journal (configs/recadrage_fils.toml).

À l'étape 19, le recadrage entre les deux modèles est la plus grosse part du calcul d'une image hors des appels au
moteur, et il est calculé sur un seul fil. Ici, le même flux est rejoué de deux façons, avec les mêmes fichiers de
modèles, une copie par caméra dans trois processus et le rejeu qui décode après le calcul : le traitement que
l'étape 19 a lu, la référence; et le même, OpenCV ayant ses fils dans chaque copie, donc le recadrage calculé sur
plusieurs fils, que la grille lit. Le carré recadré est le même, octet pour octet : les deux modèles reçoivent les
mêmes images.

  - rendre_ses_fils_a_opencv : rend à OpenCV, pour tout le processus et une fois pour toutes, les fils qu'Ultralytics
    lui retire en se chargeant.
  - ChaineAuRecadrageEnFils : la chaîne qui relève ses parts (étape 19), qui rend ses fils à OpenCV une fois ses
    modèles chargés.
  - protocole_du_flux : le protocole que lisent les fonctions de l'étape 11, tiré de celui de l'étape 19.
  - mesurer : les répétitions du protocole, avec la fonction de l'étape 11 (inspection.flux.mesurer). Une
    répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et refaite.
  - lecture : la grille de cette étape, qui lit d'abord si les résultats sortent plus tôt, puis le budget.
  - synthese : les répétitions côte à côte et la grille; à côté, hors de la grille, les durées des instants
    complets, le calcul part par part, le recadrage par caméra et les livraisons. Une fonction pure : elle ne lit
    que les rapports et leur détail.
  - relire : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse.

La copie par caméra et la boucle qui sert le flux sont celles de l'étape 17 (inspection.copies_du_moteur); la chaîne,
ses fichiers, son seuil et ses verdicts hors ligne, ceux de l'étape 18 (inspection.copies_a_320); les parts et le
rejeu qui décode après le calcul, ceux de l'étape 19 (inspection.parts_du_calcul). Aucun fichier des étapes 10 à 19
n'est réécrit : tout s'écrit dans resultats/<découpage>/recadrage_fils/.
"""
import json
import subprocess
import sys
import threading
from pathlib import Path

import cv2

from . import copies_a_320, copies_du_moteur, flux, parts_du_calcul, pixels, repetitions
from .chemins import EXECUTIONS, RACINE, RESULTATS
# la lecture d'un traitement face à la référence et les durées par instant : celles des étapes 15 à 19
from .lot_exporte import combinaison, lire_plusieurs_traitements
from .parts_du_calcul import (CALCUL, COLONNES, FAMILLES, LIVRAISONS, PARTS, ChaineChronometree, _ecarts,
                              _instants_complets, livraisons_d_une_execution, parts_d_une_execution)
from .un_seul_appel import INCOMPLETE, NON_SUIVI, PAS_PLUS_COURT, PLUS_COURT, _plage, plus_court

PROTOCOLE = RACINE / "configs" / "recadrage_fils.toml"
COMMANDE = RACINE / "scripts" / "banc_recadrage_fils.py"
ETAPES = pixels.ETAPES
Arret = flux.Arret
RECADRAGE = "recadrage"
EN_FILS = "fils"                        # ce que le traitement lu écrit sous « recadrage »
# la grille de cette étape : la référence tient déjà le budget, elle lit donc d'abord si les résultats sortent plus tôt
PLUS_COURT_TENU = "plus_court_budget_tenu"
LECTURES = (PLUS_COURT_TENU, PLUS_COURT, PAS_PLUS_COURT, NON_SUIVI, INCOMPLETE)


# ------------------------------------------------------------------ la chaîne au recadrage sur plusieurs fils

_UN_REGLAGE_A_LA_FOIS = threading.Lock()


def rendre_ses_fils_a_opencv():
    """En se chargeant, Ultralytics demande à OpenCV de ne se servir que d'un fil, dans tout le processus. Rend à
    OpenCV les fils qu'il se donne lui-même, pour tout le processus et une fois pour toutes : rien ne les lui retire
    ensuite, et rien n'est réglé pendant qu'une image se calcule. Si OpenCV a déjà ses fils, rien n'est touché. Rend
    (le nombre de fils avant, le nombre de fils après)."""
    with _UN_REGLAGE_A_LA_FOIS:         # deux copies d'un même processus ne règlent pas OpenCV en même temps
        avant = cv2.getNumThreads()
        if avant <= 1:
            cv2.setNumThreads(-1)       # les fils qu'OpenCV se donne lui-même
        return avant, cv2.getNumThreads()


class ChaineAuRecadrageEnFils(ChaineChronometree):
    """La chaîne qui relève son calcul part par part, dans un processus où OpenCV a ses fils. Une fois ses deux
    modèles chargés, donc Ultralytics chargé, elle rend à OpenCV les fils qu'il se donne lui-même
    (rendre_ses_fils_a_opencv). Deux calculs de la chaîne passent par OpenCV : le recadrage entre les deux modèles
    (inspection.recadrage.recadrer), et la mise à l'échelle de l'image que la bibliothèque fait avant chaque appel
    d'un modèle. Sur un fil ou sur plusieurs, ils rendent les mêmes octets : la chaîne fait les mêmes appels aux
    modèles, avec les mêmes arguments et les mêmes images. Le réglage vaut pour tout le processus, et il n'est pas
    défait : c'est celui d'une copie qui a son processus à elle."""

    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)             # la chaîne publiée charge Ultralytics ici
        self.fils_d_opencv = rendre_ses_fils_a_opencv()     # (avant, après)


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 20, puis ceux des étapes 11, 5 et 10) : le premier ne redéfinit rien de ce que fixent
    les trois autres."""
    import tomllib
    protocole = tomllib.loads(Path(chemin).read_text())
    return (protocole, *flux.charger_protocoles(Path(chemin).parent / protocole["etape_11"]["protocole"]))


def protocole_lu(protocole, configs=None):
    """Le protocole de l'étape 19, que cette étape lit pour la copie par caméra, la chaîne, son seuil, ses verdicts,
    le rejeu qui décode après le calcul et les parts, dans le même dossier que le sien."""
    import tomllib
    configs = Path(configs) if configs else PROTOCOLE.parent
    return tomllib.loads((configs / protocole["etape_19"]["protocole"]).read_text())


def traitements(protocole):
    """(la référence, le traitement que la grille lit)."""
    t = protocole["traitements"]
    if len(t["lus"]) != 1:
        raise Arret("cette étape lit un seul traitement face à la référence")
    return t["reference"], t["lus"][0]


def protocole_du_flux(protocole, etape11, configs=None):
    """Le protocole que lisent les fonctions de l'étape 11 (inspection.flux), pour cette étape. De l'étape 19, tels
    quels : le flux, la chaîne en ligne, les étapes 5 et 10, l'état de la machine, la précision, et le traitement
    qu'elle a lu, une copie par caméra dont le rejeu décode après le calcul, la référence. De cette étape : le
    dossier des mesures, le traitement dont le recadrage est calculé sur plusieurs fils, les répétitions et leur
    ordre. Les deux traitements relèvent leurs parts; seul le second charge la chaîne au recadrage sur plusieurs
    fils. Une seule arrivée."""
    etape19 = protocole_lu(protocole, configs)
    e11, e19, t = protocole["etape_11"], protocole["etape_19"], protocole["traitements"]
    if (e11["protocole"], e11["arrivee"]) != (etape19["etape_11"]["protocole"], etape19["etape_11"]["arrivee"]):
        raise Arret("le flux et l'arrivée ne sont pas ceux que l'étape 19 lit dans le protocole de l'étape 11")
    fusion = parts_du_calcul.protocole_du_flux(etape19, etape11, configs)
    reference, lu = traitements(protocole)
    de_reference = fusion["traitements"].get(reference) or {}
    if reference != e19["traitement"] or reference != parts_du_calcul.traitements(etape19)[1] \
            or de_reference.get("copies") != copies_du_moteur.PROCESSUS or not de_reference.get("decodage_apres_periodes"):
        raise Arret(f"la référence « {reference} » n'est pas le traitement que l'étape 19 a lu : une copie par caméra "
                    "dans trois processus, le rejeu décodant après le calcul")
    memes = ("moteur", "chaine", "copies", "lot_max", "regroupement_ms", "decodage_apres_periodes")
    if any(t[lu].get(cle) != de_reference.get(cle) for cle in memes):
        raise Arret(f"le traitement « {lu} » ne tient pas ses copies, sa chaîne ou son rejeu comme la référence")
    if t[lu].get(RECADRAGE) != EN_FILS:
        raise Arret(f"le traitement « {lu} » ne dit pas que son recadrage est calculé sur plusieurs fils")
    if tuple(protocole["parts"]["colonnes"]) != COLONNES or tuple(protocole["parts"]["familles"]) != FAMILLES \
            or tuple(protocole["livraisons"]["colonnes"]) != LIVRAISONS:
        raise Arret("les parts ou les livraisons du protocole ne sont pas celles que la commande relève")
    releve, chaine = protocole["parts"]["releve"], protocole[RECADRAGE]["chaine"]
    if releve != de_reference.get("parts") or chaine == releve:
        raise Arret("la référence ne charge pas la chaîne qui relève ses parts à l'étape 19, ou le traitement lu ne "
                    "nomme pas la sienne")
    return {**fusion, "mesure": protocole["mesure"],
            "traitements": {"noms": [reference, lu], reference: de_reference,
                            lu: {**{cle: t[lu][cle] for cle in memes}, RECADRAGE: EN_FILS, "parts": chaine}},
            "repetitions": protocole["repetitions"], "ordre": protocole["ordre"],
            "lecture": {"traitement": lu, "arrivee": e11["arrivee"], "precision_ms": fusion["lecture"]["precision_ms"]}}


def tailles_du_rejeu(protocole, etape11, traitement, configs=None):
    """(taille de l'étape 1, taille de l'étape 2) à donner au rejeu : celles de la chaîne, la même pour les deux
    traitements."""
    return pixels.tailles(protocole_du_flux(protocole, etape11, configs)["traitements"][traitement]["chaine"])


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : le journal et la file de révision de chaque rejeu, les essais."""
    return EXECUTIONS / "recadrage_fils"


# ------------------------------------------------------------------ ce que l'étape 19 gardait déjà pour la chaîne

def lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine=RESULTATS, configs=None):
    """Ce que la mesure de l'étape 11 relit pour le moteur des deux traitements : la fiche de ses deux fichiers, son
    seuil et ses verdicts hors ligne. Ce sont ceux que l'étape 19 gardait, lus dans les fichiers publiés de
    l'étape 12; toutes ses vérifications sont refaites, et la première qui manque arrête."""
    protocole_du_flux(protocole, etape11, configs)
    return parts_du_calcul.lire_les_modeles_et_les_verdicts(protocole_lu(protocole, configs), etape11, etape5, racine,
                                                            configs)


# ------------------------------------------------------------------ la mesure

def executer_dans_un_processus(protocole_flux, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
    """Un rejeu du flux, dans un processus à lui (scripts/banc_recadrage_fils.py executer) : rend ce qu'il a relevé.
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
    fusion = protocole_du_flux(protocole, etape11)
    etape18 = parts_du_calcul.protocole_lu(protocole_lu(protocole))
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


# ------------------------------------------------------------------ la lecture, fixée avant la mesure

def lecture(lue, reference, prevues, decimales=1):
    """La grille du protocole. `lue`, `reference` : les deux traitements tels que la synthèse de l'étape 11 les met
    côte à côte, avec sa propre lecture (« tenu », « suivi », « non suivi »). « incomplète » : moins de répétitions
    mesurées que prévu pour l'un des deux; aucune autre lecture n'est alors donnée. « non suivi » : une image perdue,
    un verdict changé ou un résultat après l'image suivante, à une répétition au moins du traitement lu. Sinon le
    flux est suivi, et la grille lit d'abord si le 95e centile du total est plus court qu'avec la référence, à
    chaque répétition : « pas plus court » s'il ne l'est pas, que le budget soit tenu ou non; s'il l'est, « plus
    court, budget tenu » quand le budget par image tient à chaque répétition, « plus court, budget dépassé »
    autrement."""
    if lue["mesurees"] < prevues or reference["mesurees"] < prevues:
        return INCOMPLETE
    if lue["lecture"] == flux.NON_SUIVI:
        return NON_SUIVI
    if not plus_court(lue, reference, prevues, decimales):
        return PAS_PLUS_COURT
    return PLUS_COURT_TENU if lue["lecture"] == flux.TENU else PLUS_COURT


# ------------------------------------------------------------------ le calcul part par part et le recadrage par caméra

def recadrage_par_camera(detail, cameras):
    """{caméra: médiane du recadrage en ms} sur les images des instants complets d'une exécution, à partir de son
    détail publié. None si l'exécution ne porte pas de parts."""
    images, parts = detail.get("images") or [], detail.get("parts")
    if not parts or not images:
        return None
    complets, rang, series = _instants_complets(images, cameras), COLONNES.index(RECADRAGE), {}
    for image, ligne in zip(images, parts["images"]):
        if image[0] in complets:
            series.setdefault(str(image[1]), []).append(ligne[rang])
    return {camera: flux.resumer(valeurs)["mediane"] for camera, valeurs in sorted(series.items())} or None


def lire_les_parts(resultat, protocole, rapports, details):
    """Ajoute à la synthèse ce que cette étape publie à côté de la grille. Pour chaque traitement, à partir du
    détail : la médiane de chaque part du calcul aux instants complets, la médiane du recadrage pour chaque caméra
    et ce que le rejeu a relevé en livrant, une valeur par répétition. Puis, répétition par répétition, ce que le
    recadrage sur plusieurs fils retire à chaque part. Aucune règle ne se lit sur ces chiffres."""
    reference, lu = traitements(protocole)
    cameras, par_traitement = protocole["instants_complets"]["images"], {}
    for rapport, detail in zip(rapports, details):
        for execution in rapport["executions"]:
            if not execution.get("conditions"):
                continue
            publie = next(d for d in detail["executions"] if d["rang"] == execution["rang"])
            parts, livraisons = parts_d_une_execution(publie, cameras), livraisons_d_une_execution(publie, cameras)
            if parts and livraisons:
                par_traitement.setdefault(execution["traitement"], {})[rapport["numero"]] = (
                    parts, livraisons, recadrage_par_camera(publie, cameras))
    for nom, mesurees in par_traitement.items():
        c, numeros = resultat["combinaisons"][combinaison(protocole, nom)], sorted(mesurees)
        c["parts"] = {"repetitions": numeros, "images": [mesurees[n][0]["images"] for n in numeros],
                      **{part: [mesurees[n][0][part] for n in numeros] for part in PARTS}}
        c["recadrage_par_camera"] = {camera: [mesurees[n][2][camera] for n in numeros]
                                     for camera in sorted(set.intersection(*(set(mesurees[n][2]) for n in numeros)))}
        c["livraisons"] = {
            "repetitions": numeros, **{cle: [mesurees[n][1][cle] for n in numeros] for cle in ("livrees", "decodees")},
            **{duree: {chiffre: [mesurees[n][1][f"{duree}_ms"][chiffre] for n in numeros if mesurees[n][1][f"{duree}_ms"]]
                       for chiffre in flux.CHIFFRES} for duree in ("decodage", "retard", "ecart")}}
    if not all(nom in par_traitement for nom in (reference, lu)):
        return resultat
    medianes = {nom: {numero: parts for numero, (parts, _, _) in mesurees.items()} for nom, mesurees in par_traitement.items()}
    resultat["parts"] = {
        "note": "à côté, hors de la grille : la médiane de chaque part du calcul d'une image, en ms, sur les images des "
                "instants complets; aucune règle ne se lit sur ces chiffres",
        "parts": list(PARTS), "familles": list(FAMILLES), "reference": reference, "fils": lu,
        "retire": _ecarts(medianes[reference], medianes[lu])}
    return resultat


# ------------------------------------------------------------------ la synthèse

def rappel_de_l_etape_19(protocole, synthese_19):
    """Ce que l'étape 19 a publié pour le traitement qui sert ici de référence, à rappeler à côté sans le réécrire."""
    e19 = protocole["etape_19"]
    c = (synthese_19 or {}).get("combinaisons", {}).get(combinaison(protocole, e19["traitement"]))
    if not c or not c.get("mesurees"):
        return None
    rappel = {"fichier": f"{e19['dossier']}/{e19['synthese']}", "traitement": e19["traitement"],
              "arrivee": protocole["etape_11"]["arrivee"], "repetitions": c["mesurees"],
              "total": {chiffre: _plage(c["total"][chiffre]) for chiffre in ("mediane", "p95")},
              "calcul": {"mediane": _plage(c["calcul"]["mediane"])},
              "note": "la mesure publiée de l'étape 19, avec le même traitement : elle n'est pas réécrite"}
    if c.get("parts"):
        rappel["parts"] = {part: _plage(c["parts"][part]) for part in (CALCUL, RECADRAGE)}
    return rappel


def synthese(protocole, etape5, etape11, rapports, etape_19=None, details=None, chemin=PROTOCOLE):
    """Les répétitions côte à côte et la grille de lecture. La synthèse de l'étape 11 fait le tableau des deux
    traitements, avec ses quatre conditions; les durées par instant et la règle « plus court » sont celles des étapes
    16 à 19 (inspection.lot_exporte); la lecture du traitement et celle de l'étape suivent la grille de cette étape
    (lecture). À côté : le calcul part par part, le recadrage par caméra et les livraisons. `etape_19` : la synthèse
    publiée de l'étape 19, rappelée à côté; `details` : le détail publié de chaque rapport, dans le même ordre.
    Rien ne dépend du moment où la synthèse est faite : relue, elle redonne le même fichier."""
    fusion = protocole_du_flux(protocole, etape11)
    etape17 = copies_a_320.protocoles_lus(parts_du_calcul.protocole_lu(protocole_lu(protocole)))[0]
    resultat = flux.synthese(fusion, etape5, rapports, None, None, chemin)
    if resultat.get("materiel_de_la_reference") is None:
        resultat.pop("materiel_de_la_reference", None)      # aucun traitement de cette étape n'utilise les poids PyTorch
    lire_plusieurs_traitements(resultat, protocole, fusion, rapports, details)
    # la grille de cette étape, à la place de celle des étapes 15 à 19 : elle lit d'abord « plus court »
    regle, prevues, decimales = protocole["lecture"], protocole["repetitions"]["nombre"], flux.decimales_de_la_grille(fusion)
    reference = resultat["combinaisons"][combinaison(protocole, regle["reference"])]
    lectures = {nom: lecture(resultat["combinaisons"][combinaison(protocole, nom)], reference, prevues, decimales)
                for nom in regle["traitements"]}
    for nom, lue in lectures.items():
        resultat["lecture"]["traitements"][nom]["lecture"] = lue
    resultat["lecture"]["etape"] = lectures[traitements(protocole)[1]]
    resultat["lecture"]["retenus"] = [nom for nom, lue in lectures.items() if lue in (PLUS_COURT_TENU, PLUS_COURT)]
    for c in resultat["combinaisons"].values():
        reglage = fusion["traitements"][c["traitement"]]
        c["copies"] = {"nombre": etape17["copies"]["nombre"], "dans": reglage["copies"]}
        c["tailles"] = dict(zip(ETAPES, pixels.tailles(reglage["chaine"])))
        c["decodage_apres_periodes"] = reglage["decodage_apres_periodes"]
        c[RECADRAGE] = {"fils": reglage.get(RECADRAGE) == EN_FILS}
    if details:
        lire_les_parts(resultat, protocole, rapports, details)
    rappel = rappel_de_l_etape_19(protocole, etape_19)
    if rappel:
        resultat["etape_19"] = rappel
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
    e19 = protocole["etape_19"]
    publiee = Path(racine) / etape5["mesure"]["decoupage"] / e19["dossier"] / e19["synthese"]
    resultat = synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                        json.loads(publiee.read_text()) if publiee.exists() else None,
                        [detail for _, detail in publies], chemin)
    (dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["synthese"]).write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
