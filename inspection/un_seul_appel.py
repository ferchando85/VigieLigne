"""Les trois images d'un instant en un seul appel : l'étape 15 du journal (configs/un_seul_appel.toml).

À l'étape 11, les trois caméras livrant ensemble, Core ML traite une image à la fois : la troisième image servie
attend le calcul des deux autres. Ici, le même flux est rejoué avec les mêmes fichiers de modèles, de deux façons :
une image à la fois, la référence, et les images d'un même instant en un seul appel de chaque modèle. Rien n'est
exporté : la bibliothèque remet le lot à Core ML dans une seule requête de prédiction.

  - mesurer : les répétitions du protocole, avec la fonction de l'étape 11 (inspection.flux.mesurer). Pour chacune,
    l'état de la machine, puis les deux traitements dans l'ordre écrit dans le protocole, chacun dans un processus à
    lui. Une répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et refaite.
  - synthese : les répétitions côte à côte, les quatre conditions de l'étape 11 pour chaque traitement, et la grille
    de cette étape; à côté, hors de la grille, les durées des instants complets (une image traitée par caméra) et des
    autres. Une fonction pure : elle ne lit que les rapports et leur détail, et redonne le même fichier chaque fois.
  - relire : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse.

Ce module ne charge aucun modèle : le rejeu du flux est celui de l'étape 11 (scripts/banc_flux.py), auquel seul le
traitement est donné. Le flux, la chaîne, les modèles, les seuils et les verdicts hors ligne sont ceux des étapes 10
et 11 : aucun de leurs fichiers n'est réécrit, tout s'écrit dans resultats/<découpage>/un_seul_appel/.
"""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from . import flux, repetitions
from .chemins import EXECUTIONS, RACINE, RESULTATS

PROTOCOLE = RACINE / "configs" / "un_seul_appel.toml"
COMMANDE = RACINE / "scripts" / "banc_un_seul_appel.py"
TENU, PLUS_COURT, PAS_PLUS_COURT = "tenu", "plus_court_budget_depasse", "pas_plus_court"
NON_SUIVI, INCOMPLETE = "non_suivi", "incomplete"
LECTURES = (TENU, PLUS_COURT, PAS_PLUS_COURT, NON_SUIVI, INCOMPLETE)
COMPLETS, INCOMPLETS = "complets", "incomplets"   # les instants, selon que chaque caméra y a une image traitée ou non
Arret = flux.Arret


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 15, puis ceux des étapes 11, 5 et 10) : le premier ne redéfinit rien de ce que fixent
    les trois autres."""
    import tomllib
    protocole = tomllib.loads(Path(chemin).read_text())
    return (protocole, *flux.charger_protocoles(Path(chemin).parent / protocole["etape_11"]["protocole"]))


def traitements(protocole):
    """La référence, une image à la fois, puis le traitement que la grille lit."""
    return [protocole["traitements"]["reference"], protocole["traitements"]["lu"]]


def combinaison(protocole, traitement):
    """« traitement/arrivée », comme l'étape 11 nomme une exécution; l'arrivée est la seule que cette étape rejoue."""
    return f"{traitement}/{protocole['etape_11']['arrivee']}"


def protocole_du_flux(protocole, etape11):
    """Le protocole que lisent les fonctions de l'étape 11 (inspection.flux), pour cette étape : son flux, sa chaîne,
    ses étapes 5 et 10, son état de la machine, sa précision et son traitement une image à la fois, tels quels; de
    cette étape, le dossier des mesures, le traitement par lots, les répétitions et leur ordre. Une seule arrivée."""
    e11, t = protocole["etape_11"], protocole["traitements"]
    reference, lu, arrivee = t["reference"], t["lu"], e11["arrivee"]
    if reference != e11["traitement"] or reference not in etape11["traitements"]["noms"]:
        raise Arret(f"la référence « {reference} » n'est pas le traitement que la grille de l'étape 11 lisait")
    if arrivee not in etape11["arrivees"]["noms"]:
        raise Arret(f"l'arrivée « {arrivee} » n'est pas une arrivée de l'étape 11")
    return {"mesure": protocole["mesure"], "etape_5": etape11["etape_5"], "etape_10": etape11["etape_10"],
            "flux": etape11["flux"],
            "traitements": {"noms": [reference, lu], reference: etape11["traitements"][reference], lu: t[lu]},
            "arrivees": {"noms": [arrivee], arrivee: etape11["arrivees"][arrivee],
                         "decalage_en_periodes": {arrivee: etape11["arrivees"]["decalage_en_periodes"][arrivee]}},
            "repetitions": protocole["repetitions"], "ordre": protocole["ordre"],
            "etat_de_la_machine": etape11["etat_de_la_machine"],
            "lecture": {"traitement": protocole["lecture"]["traitement"], "arrivee": arrivee,
                        "precision_ms": etape11["lecture"]["precision_ms"]}}


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : le journal et la file de révision de chaque rejeu, les essais."""
    return EXECUTIONS / "un_seul_appel"


# ------------------------------------------------------------------ la mesure

def executer_dans_un_processus(protocole_flux, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
    """Un rejeu du flux, dans un processus à lui (scripts/banc_un_seul_appel.py executer) : rend ce qu'il a relevé.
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
            verifier=repetitions.verifier_les_modeles, chemin=PROTOCOLE):
    """Les répétitions du protocole, avec la fonction de mesure de l'étape 11 : elle relève l'état de la machine,
    vérifie l'empreinte des modèles avant chaque répétition, suit l'ordre écrit, ne refait jamais une répétition
    complète et met de côté une répétition interrompue. Avec `limite`, c'est un essai, écrit hors des mesures
    publiées. Rend les rapports des répétitions mesurées dans cet appel."""
    return flux.mesurer(protocole_du_flux(protocole, etape11), etape5, racine, limite, travail or dossier_de_travail(),
                        dossier_poids, executer, relever, verifier, chemin)


# ------------------------------------------------------------------ la lecture, fixée avant la mesure

def tous_dessous(valeurs, references, prevues, decimales=1):
    """La règle de séparation : toutes les valeurs sous toutes celles de la référence, lues à la précision de la
    grille (deux valeurs qui s'écrivent pareil se chevauchent). None tant que l'un des deux côtés n'a pas toutes ses
    répétitions."""
    a, b = ([round(valeur, decimales) for valeur in liste] for liste in (valeurs, references))
    if len(a) < prevues or len(b) < prevues:
        return None
    return max(a) < min(b)


def plus_court(lue, reference, prevues, decimales=1):
    """La condition (e) : les 95e centiles du total du traitement par lots sont tous sous ceux de la référence."""
    return tous_dessous(lue["total"]["p95"], reference["total"]["p95"], prevues, decimales)


def lecture(lue, reference, prevues, decimales=1):
    """La grille du protocole. `lue`, `reference` : les deux traitements tels que la synthèse de l'étape 11 les met
    côte à côte, avec sa propre lecture (« tenu », « suivi », « non suivi »). « incomplète » : moins de répétitions
    mesurées que prévu pour l'un des deux; aucune autre lecture n'est alors donnée. « non suivi » : une image perdue,
    un verdict changé ou un résultat après l'image suivante, à une répétition au moins du traitement par lots.
    « tenu » : le budget par image à chaque répétition. Sinon le flux est suivi, et la lecture dit si le 95e centile
    du total est plus court qu'avec une image à la fois, à chaque répétition."""
    if lue["mesurees"] < prevues or reference["mesurees"] < prevues:
        return INCOMPLETE
    if lue["lecture"] == flux.NON_SUIVI:
        return NON_SUIVI
    if lue["lecture"] == flux.TENU:
        return TENU
    return PLUS_COURT if plus_court(lue, reference, prevues, decimales) else PAS_PLUS_COURT


def chiffres_par_instant(images, cameras):
    """Les images d'une exécution, selon que leur instant est complet (une image traitée par caméra) ou non : pour
    chaque groupe, le nombre d'instants et d'images, l'attente dans la file et le total. `images` : les lignes du
    détail publié, [instant, caméra, file, calcul, total]. Sur une ligne, des caméras qui filment en continu livrent
    chacune une image à chaque instant; dans le test, le jeu de données ne garde pas toujours les trois."""
    tailles = Counter(image[0] for image in images)
    resultat = {}
    for nom, garder in ((COMPLETS, lambda taille: taille == cameras), (INCOMPLETS, lambda taille: taille != cameras)):
        groupe = [image for image in images if garder(tailles[image[0]])]
        resultat[nom] = {"instants": len({image[0] for image in groupe}), "images": len(groupe),
                         "file_ms": flux.resumer([image[2] for image in groupe]),
                         "total_ms": flux.resumer([image[4] for image in groupe])}
    return resultat


def _instants(executions, cameras):
    """Les chiffres par instant de plusieurs exécutions d'un même traitement, côte à côte (une valeur par
    répétition)."""
    par_execution = [chiffres_par_instant(images, cameras) for images in executions]
    resultat = {}
    for nom in (COMPLETS, INCOMPLETS):
        groupes = [chiffres[nom] for chiffres in par_execution]
        resultat[nom] = {"instants": [g["instants"] for g in groupes], "images": [g["images"] for g in groupes],
                         "file": {"mediane": [g["file_ms"]["mediane"] for g in groupes if g["file_ms"]]},
                         "total": {chiffre: [g["total_ms"][chiffre] for g in groupes if g["total_ms"]]
                                   for chiffre in flux.CHIFFRES}}
    return resultat


def _plage(valeurs):
    return {"min": min(valeurs), "max": max(valeurs)} if valeurs else None


def rappel_de_l_etape_11(protocole, synthese_11):
    """Ce que l'étape 11 a publié pour le traitement de référence, à rappeler à côté sans le réécrire."""
    e11 = protocole["etape_11"]
    c = (synthese_11 or {}).get("combinaisons", {}).get(f"{e11['traitement']}/{e11['arrivee']}")
    if not c or not c.get("mesurees"):
        return None
    return {"fichier": f"{e11['dossier']}/{e11['synthese']}", "traitement": e11["traitement"], "arrivee": e11["arrivee"],
            "repetitions": c["mesurees"],
            "total": {chiffre: _plage(c["total"][chiffre]) for chiffre in ("mediane", "p95")},
            "calcul": {"mediane": _plage(c["calcul"]["mediane"])},
            "total_par_rang_de_service": {rang: _plage(valeurs) for rang, valeurs in c["total_par_rang_de_service"].items()},
            "note": "la mesure publiée de l'étape 11 pour le traitement de référence : elle n'est pas réécrite"}


def synthese(protocole, etape5, etape11, rapports, etape_10=None, etape_11=None, details=None, chemin=PROTOCOLE):
    """Les répétitions côte à côte et la grille de lecture. La synthèse de l'étape 11 fait le tableau des deux
    traitements, avec ses quatre conditions; cette étape y ajoute la taille des lots, sa propre lecture et, à côté,
    les durées par instant. `etape_10` : la synthèse publiée de l'étape 10; `etape_11` : celle de l'étape 11,
    rappelée à côté; `details` : le détail publié de chaque rapport, dans le même ordre, d'où viennent les durées par
    instant et la taille de chaque lot. Rien ne dépend du moment où la synthèse est faite : relue, elle redonne le
    même fichier."""
    fusion = protocole_du_flux(protocole, etape11)
    resultat = flux.synthese(fusion, etape5, rapports, None, etape_10, chemin)
    if resultat.get("materiel_de_la_reference") is None:
        resultat.pop("materiel_de_la_reference", None)      # aucun traitement de cette étape n'utilise les poids PyTorch
    cameras = protocole["instants_complets"]["images"]
    for c in resultat["combinaisons"].values():
        mesurees = [(e, detail) for r, detail in zip(rapports, details or [None] * len(rapports)) for e in r["executions"]
                    if (e["traitement"], e["arrivee"]) == (c["traitement"], c["arrivee"]) and e.get("conditions")]
        lots = [e["lots"] for e, _ in mesurees if e.get("lots")]
        if lots:
            c["lots"] = {cle: [lot[cle] for lot in lots] for cle in ("nombre", "taille_moyenne")}
        if not details:
            continue
        publies = [next(d for d in detail["executions"] if d["rang"] == e["rang"]) for e, detail in mesurees]
        c["instants"] = _instants([d["images"] for d in publies], cameras)
        if lots:
            tailles = [Counter(d.get("lots") or []) for d in publies]
            c["lots"]["tailles"] = {str(taille): [compte[taille] for compte in tailles]
                                    for taille in range(1, fusion["traitements"][c["traitement"]]["lot_max"] + 1)}
    regle, prevues = protocole["lecture"], protocole["repetitions"]["nombre"]
    decimales = flux.decimales_de_la_grille(fusion)
    lue = resultat["combinaisons"][combinaison(protocole, regle["traitement"])]
    reference = resultat["combinaisons"][combinaison(protocole, regle["reference"])]
    resultat["lecture"] = {"traitement": regle["traitement"], "reference": regle["reference"], "arrivee": regle["arrivee"],
                           "precision_ms": fusion["lecture"]["precision_ms"],
                           "selon_la_grille_de_l_etape_11": {regle["traitement"]: lue["lecture"],
                                                             regle["reference"]: reference["lecture"]},
                           "plus_court": plus_court(lue, reference, prevues, decimales),
                           "etape": lecture(lue, reference, prevues, decimales)}
    if details:
        resultat["instants_complets"] = {
            "note": "à côté, hors de la grille : les seules images des instants où chaque caméra a une image traitée",
            "images_par_instant": cameras,
            "plus_court": tous_dessous(lue["instants"][COMPLETS]["total"]["p95"],
                                       reference["instants"][COMPLETS]["total"]["p95"], prevues, decimales)}
    rappel = rappel_de_l_etape_11(protocole, etape_11)
    if rappel:
        resultat["etape_11"] = rappel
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
    attendus, verifies = flux.lire_l_etape_10(fusion, etape5, racine)["verdicts"], 0
    for rapport, detail in publies:
        ecarts, nombre = flux.ecarts_avec_le_detail(rapport, detail, attendus, budget, periode, decimales)
        if ecarts:
            raise Arret("le détail publié ne redonne pas le rapport : " + "; ".join(ecarts[:5]))
        verifies += nombre
    decoupage, e11 = Path(racine) / etape5["mesure"]["decoupage"], protocole["etape_11"]
    synthese_10 = decoupage / fusion["etape_10"]["dossier"] / etape10["mesure"]["synthese"]
    synthese_11 = decoupage / e11["dossier"] / e11["synthese"]
    resultat = synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                        json.loads(synthese_10.read_text()) if synthese_10.exists() else None,
                        json.loads(synthese_11.read_text()) if synthese_11.exists() else None,
                        [detail for _, detail in publies], chemin)
    (dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["synthese"]).write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
