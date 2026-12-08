"""Répétitions de la latence de la chaîne avec Core ML : l'étape 10 du journal (configs/latence_coreml_repetee.toml).

L'étape 5 a publié une exécution du banc, sur une machine au repos mais pas dédiée. Ici, la chaîne repasse plusieurs
fois, avec les mêmes fichiers de modèles, dans deux états de la machine nommés d'avance : « ordinaire », puis
« dédié ». D'une répétition à l'autre, seuls l'état de la machine et le moment changent.

  - exporter_les_modeles : une fois, les deux étapes dans chaque variante, dans un dossier à elles, avec leur
    empreinte. Les modèles de l'étape 5 ne sont pas remplacés.
  - mesurer_un_bloc : les répétitions d'un état. Pour chacune, l'état de la machine, puis la référence et chaque
    variante dans un processus à elle, avec la commande d'inférence du banc.
  - synthese : les deux blocs côte à côte et la grille de lecture du protocole. Une fonction pure : elle ne lit que
    les deux rapports, et redonne le même fichier chaque fois.

Les détections brutes des répétitions s'écrivent dans le dossier de travail, hors du dépôt : rien de ce que l'étape 5
a publié n'est réécrit. Ce qui est publié : un rapport par bloc, le détail par image et par passage, la synthèse.
"""
import gzip
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

from .chaine import resumer_latences
from .chemins import DONNEES_YOLO, EXECUTIONS, JEU_ETAPE2, POIDS, RACINE, RESULTATS, nom_appareil, versions
from .quantification import (MOTEURS, REFERENCE, accord, commande_de_la_chaine, exporter, forme_fixe,
                             lecture_du_budget, octets, passages_du_bilan, sans_chemins, suffixe_brut,
                             tailles_des_images, tailles_des_passages, unites_de_calcul, versions_moteur)

PROTOCOLE = RACINE / "configs" / "latence_coreml_repetee.toml"
ORDINAIRE, DEDIE = "ordinaire", "dedie"
CHIFFRES = ("mediane", "p95")
ETAPES_DE_LA_CHAINE = ("etape1", "recadrage", "etape2")
PLUS_BAS, PLUS_HAUT, PAS_DE_DIFFERENCE = "plus_bas", "plus_haut", "pas_de_difference"
PLUS_RAPIDE, PLUS_LENTE, PARTAGE, INCOMPLETE = "plus_rapide", "plus_lente", "partage", "incomplete"
PAS_DE_DIFFERENCE_MESURABLE = "pas_de_difference_mesurable"
DOSSIER_DES_MODELES = "repetitions_coreml"       # dans poids/<découpage>/ : à côté des modèles de l'étape 5
ECHAUFFEMENT = 5                                 # premières images exclues de la latence, comme dans tout le dépôt


class Arret(RuntimeError):
    """La mesure ne peut pas se faire comme le protocole la décrit : la commande s'arrête en le disant."""


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 10, protocole de l'étape 5) : le premier ne redéfinit rien de ce que fixe le second."""
    import tomllib
    protocole = tomllib.loads(Path(chemin).read_text())
    return protocole, tomllib.loads((Path(chemin).parent / protocole["etape_5"]["protocole"]).read_text())


def moteurs_du_protocole(protocole, etape5):
    """[(nom dans les rapports, précision; None pour la référence)], dans l'ordre fixé par le protocole."""
    nom = etape5["moteur"]["nom"]
    return [(REFERENCE, None) if m == "reference" else (f"{nom}_{m}", m)
            for m in protocole["repetitions"]["ordre_des_moteurs"]]


def variante_lue(protocole, etape5):
    return f"{etape5['moteur']['nom']}_{protocole['lecture']['variante']}"


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : les détections brutes de chaque répétition et les essais."""
    return EXECUTIONS / "coreml_repetitions"


def empreinte(chemin):
    """SHA-256 d'un fichier, ou d'un dossier (un modèle Core ML en est un) : le nom et le contenu de chacun de ses
    fichiers, dans l'ordre des noms. Les fichiers cachés du système ne comptent pas."""
    chemin, h = Path(chemin), hashlib.sha256()
    if chemin.is_dir():
        fichiers = sorted(f for f in chemin.rglob("*") if f.is_file() and not f.name.startswith("."))
    else:
        fichiers = [chemin]
    for fichier in fichiers:
        if chemin.is_dir():
            h.update(fichier.relative_to(chemin).as_posix().encode("utf-8") + b"\0")
        with open(fichier, "rb") as flux:
            for bloc in iter(lambda: flux.read(1 << 20), b""):
                h.update(bloc)
    return h.hexdigest()


def meta(protocole, sous_commande, chemin=PROTOCOLE):
    from .registre import commit_actuel
    return {"protocole": Path(chemin).name, "protocole_sha256": hashlib.sha256(Path(chemin).read_bytes()).hexdigest(),
            "commande": f"{protocole['mesure']['commande']} {sous_commande}", "code": commit_actuel()}


# ------------------------------------------------------------------ l'état de la machine

def etat_de_la_machine(fenetre_s):
    """Ce que la commande relève avant chaque répétition, pendant `fenetre_s` secondes : la part du processeur
    occupée, la part de la mémoire disponible, la charge moyenne sur une minute et le nombre de processus. Aucun nom
    de processus : le rapport est publié, pas ce qui tourne sur la machine."""
    import psutil
    occupe = psutil.cpu_percent(interval=fenetre_s)
    memoire = psutil.virtual_memory()
    return {"fenetre_s": fenetre_s, "processeur_occupe_pct": round(float(occupe), 1),
            "memoire_disponible_pct": round(100 * memoire.available / memoire.total, 1),
            "charge_1_min": round(os.getloadavg()[0], 2), "processus": len(psutil.pids())}


# ------------------------------------------------------------------ les modèles : exportés une fois

def _poids_publies(etape5):
    """{étape: (fichier des poids, empreinte publiée)} pour la version que le protocole de l'étape 5 nomme."""
    poids = etape5["poids"]
    publies = json.loads((RACINE / "configs" / "poids_publies.json").read_text())["versions"][poids["version"]]["fichiers"]
    return {etape: (poids[etape], publies[poids[etape]]["sha256"]) for etape in ("etape1", "etape2")}


def verifier_les_poids(etape5, dossier=None):
    """Les poids PyTorch sur le disque sont ceux de la version publiée; rend {étape: chemin}. Sinon, arrêt."""
    dossier = Path(dossier) if dossier else POIDS / etape5["mesure"]["decoupage"]
    chemins = {}
    for etape, (nom, attendue) in _poids_publies(etape5).items():
        chemins[etape] = dossier / nom
        if not chemins[etape].exists():
            raise Arret(f"les poids {nom} manquent dans le dossier des poids")
        if empreinte(chemins[etape]) != attendue:
            raise Arret(f"les poids {nom} ne sont pas ceux de la version {etape5['poids']['version']} publiée")
    return chemins


def formes_fixes(etape5):
    """Les formes d'export de l'étape 5, recalculées comme son banc les calcule : (formes, ce que le rapport en dit)."""
    moteur, decoupage = etape5["moteur"], etape5["mesure"]["decoupage"]
    cameras = tailles_des_passages(decoupage)
    jeu = tailles_des_images(DONNEES_YOLO / "decoupages" / decoupage, "etape1")
    formes = {"etape1": forme_fixe(cameras | jeu, moteur["taille_etape1"]),
              "etape2": (moteur["taille_etape2"], moteur["taille_etape2"])}
    return formes, {"images_des_cameras": sorted(list(t) for t in cameras),
                    "images_du_jeu_de_l_etape1": sorted(list(t) for t in jeu),
                    **{etape: list(forme) for etape, forme in formes.items()}}


def exporter_les_modeles(protocole, etape5, racine=RESULTATS, dossier_poids=None):
    """Exporte une fois les deux étapes dans chaque variante de l'étape 5, avec la fonction et les réglages de son
    banc, dans un dossier à elles; écrit la fiche des modèles (leur empreinte) et la rend. Si la fiche existe, rien
    n'est refait : des répétitions déjà mesurées ne porteraient plus sur les mêmes fichiers."""
    sortie = dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["modeles"]
    if sortie.exists():
        raise Arret(f"les modèles de cette étape sont déjà exportés ({sortie.name} existe) : rien n'est refait")
    moteur, decoupage = etape5["moteur"], etape5["mesure"]["decoupage"]
    regles = MOTEURS[moteur["nom"]]
    poids = verifier_les_poids(etape5, dossier_poids)
    cible = poids["etape1"].parent / DOSSIER_DES_MODELES
    cible.mkdir(parents=True, exist_ok=True)
    formes, description = formes_fixes(etape5)
    fiche = {"meta": {**meta(protocole, "exporter"), "date": time.strftime("%Y-%m-%d %H:%M")},
             "decoupage": decoupage, "materiel": nom_appareil("cpu", regles.get("unites")),
             "versions": dict(versions(), **versions_moteur(moteur["nom"])), "formes_fixes": description,
             "int8": regles["int8"], "dossier": f"poids/{decoupage}/{DOSSIER_DES_MODELES}",
             "modeles": {REFERENCE: {etape: {"fichier": chemin.name, "sha256": empreinte(chemin)}
                                     for etape, chemin in poids.items()}}}
    for precision in moteur["variantes"]:
        nom = f"{moteur['nom']}_{precision}"
        fiche["modeles"][nom] = {}
        for etape, chemin in poids.items():
            modele = cible / f"{chemin.stem}_{precision}{regles['extension']}"
            if modele.exists():
                raise Arret(f"{modele.name} existe déjà dans le dossier des modèles de cette étape, sans sa fiche : "
                            "le déplacer avant d'exporter, rien n'est remplacé ici")
            duree = exporter(chemin, moteur["nom"], precision, formes[etape], None, 0.5, modele, "cpu")
            fiche["modeles"][nom][etape] = {"fichier": modele.name, "sha256": empreinte(modele),
                                            "taille_mo": round(octets(modele) / 1e6, 1), "export_s": duree,
                                            "unites_de_calcul": unites_de_calcul(modele)}
            print(f"{nom} {etape} : {modele.name}, {fiche['modeles'][nom][etape]['taille_mo']} Mo, {duree} s", flush=True)
    fiche["versions"].update(versions_moteur(moteur["nom"]))
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(fiche, indent=1, ensure_ascii=False))
    print(f"-> {sortie}")
    return fiche


def verifier_les_modeles(fiche, etape5, dossier_poids=None):
    """Les fichiers sur le disque sont ceux de la fiche écrite à l'export; rend {moteur: {étape: chemin}}. Un fichier
    manquant ou changé arrête le bloc : les répétitions ne porteraient plus sur les mêmes modèles."""
    poids = verifier_les_poids(etape5, dossier_poids)
    cible, chemins = poids["etape1"].parent / DOSSIER_DES_MODELES, {}
    for nom, etapes in fiche["modeles"].items():
        chemins[nom] = {}
        for etape, modele in etapes.items():
            chemin = poids[etape] if nom == REFERENCE else cible / modele["fichier"]
            if not chemin.exists():
                raise Arret(f"{modele['fichier']} manque : les modèles de la fiche ne sont plus tous là")
            if empreinte(chemin) != modele["sha256"]:
                raise Arret(f"{modele['fichier']} n'est plus le fichier de la fiche (empreinte différente)")
            chemins[nom][etape] = chemin
    return chemins


# ------------------------------------------------------------------ une répétition, un bloc

def durees_par_image(vues):
    """{étape de la chaîne: [durée en ms de chaque image, dans l'ordre du passage]} : ce dont la latence se recalcule."""
    images = [image["ms"] for vue in vues for image in vue["images"] if "ms" in image]
    return {etape: [m.get(etape, 0.0) for m in images] for etape in ETAPES_DE_LA_CHAINE}


def latence_des_durees(durees):
    """La latence de la chaîne recalculée à partir des durées publiées, comme inspection.chaine.resumer_latences la
    calcule sur les détections brutes : les premières images exclues, puis la médiane et le 95e centile."""
    images = [{"ms": dict(zip(ETAPES_DE_LA_CHAINE, valeurs))} for valeurs in zip(*(durees[e] for e in ETAPES_DE_LA_CHAINE))]
    resume = resumer_latences([{"images": images}], echauffement=ECHAUFFEMENT)
    return resume and {cle: resume[cle] for cle in ("images", *ETAPES_DE_LA_CHAINE, "chaine_sans_lecture")}


def empreinte_des_passages(passages):
    """Empreinte courte des verdicts et des scores d'une variante : la même d'une répétition à l'autre si rien ne bouge."""
    canonique = json.dumps(sorted(passages, key=lambda p: p["cle"]), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonique.encode("utf-8")).hexdigest()[:16]


def mesurer_un_moteur(etape5, nom, precision, modeles, racine_brut, limite=None):
    """Un moteur, dans un processus à lui, avec la commande d'inférence du banc : la validation puis le test. Rend
    (ce que le rapport en garde, le détail par image et par passage)."""
    from .evaluation import charger_brut, evaluer, latence, resume_court
    moteur, decoupage = etape5["moteur"], etape5["mesure"]["decoupage"]
    suffixe = suffixe_brut(moteur["nom"], precision)
    appareil = etape5["reference"]["appareil"] if precision is None else "cpu"      # Core ML choisit ses unités de calcul
    commande = commande_de_la_chaine(decoupage, modeles, moteur["taille_etape1"], moteur["taille_etape2"], suffixe,
                                     appareil, limite)
    code = subprocess.run(commande, env={**os.environ, "VIGIELIGNE_RESULTATS": str(racine_brut)}).returncode
    if code != 0:
        raise RuntimeError(f"l'inférence des passages a échoué (code {code})")
    val, test = (charger_brut(decoupage, partition, suffixe, racine_brut) for partition in ("val", "test"))
    bilan = evaluer(val["vues"], test["vues"])
    passages = passages_du_bilan(bilan)
    return ({"latence": latence(test["vues"]), "verdicts": resume_court(bilan),
             "passages_sha256": empreinte_des_passages(passages)},
            {"ms": durees_par_image(test["vues"]), "passages": passages})


def mesurer_une_repetition(protocole, etape5, chemins, racine_brut, limite=None, mesurer=mesurer_un_moteur,
                           relever=etat_de_la_machine):
    """L'état de la machine, puis la référence et chaque variante dans l'ordre du protocole. Un moteur qui échoue
    est noté avec son échec; les autres sont mesurés quand même. Rend (répétition du rapport, son détail)."""
    debut = time.time()
    repetition = {"debut": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "etat_de_la_machine": relever(protocole["etat_de_la_machine"]["fenetre_s"]), "variantes": {}}
    detail, passages_reference = {}, None
    for nom, precision in moteurs_du_protocole(protocole, etape5):
        try:
            resultat, detail[nom] = mesurer(etape5, nom, precision, chemins[nom], racine_brut, limite)
            if precision is None:
                passages_reference = detail[nom]["passages"]
            elif passages_reference:
                resultat["accord_avec_la_reference"] = accord(passages_reference, detail[nom]["passages"])
        except Exception as erreur:  # noqa: BLE001  (un moteur qui échoue ne doit pas faire perdre les autres)
            resultat = {"echec": sans_chemins(f"{type(erreur).__name__}: {erreur}")[:500]}
        repetition["variantes"][nom] = resultat
    repetition["duree_s"] = round(time.time() - debut, 1)
    return repetition, detail


def ecrire_le_detail(chemin, etat, repetitions):
    with gzip.open(chemin, "wt", encoding="utf-8") as f:
        json.dump({"etat": etat, "note": "pour chaque image de test, la durée en ms de chaque étape de la chaîne, dans "
                                         "l'ordre des passages; pour chaque passage de test, le verdict et le score",
                   "repetitions": repetitions}, f, ensure_ascii=False, separators=(",", ":"))


def lire_le_detail(chemin):
    with gzip.open(chemin, "rt", encoding="utf-8") as f:
        return json.load(f)


def _mettre_de_cote(dossier, mesure, etat):
    """Un bloc interrompu n'est pas effacé : son rapport et son détail sont renommés, et le bloc repart de zéro."""
    numero = 1
    while (dossier / mesure["rapport"].format(etat=f"{etat}_abandonne_{numero}")).exists():
        numero += 1
    for cle in ("rapport", "detail"):
        ancien = dossier / mesure[cle].format(etat=etat)
        if ancien.exists():
            ancien.rename(dossier / mesure[cle].format(etat=f"{etat}_abandonne_{numero}"))
    return numero


def mesurer_un_bloc(protocole, etape5, etat, racine=RESULTATS, limite=None, dossier_poids=None, travail=None,
                    mesurer=mesurer_un_moteur, relever=etat_de_la_machine, verifier=verifier_les_modeles):
    """Les répétitions d'un état, dans l'ordre du protocole : « ordinaire » d'abord, « dédié » ensuite. Le rapport
    et le détail sont réécrits après chaque répétition. Un bloc complet n'est jamais refait; un bloc interrompu est
    mis de côté et refait en entier. Avec `limite`, c'est un essai : une répétition, écrite hors des mesures publiées."""
    mesure, etats = protocole["mesure"], protocole["etats"]["ordre"]
    if etat not in etats:
        raise Arret(f"état inconnu : {etat}; le protocole nomme {' et '.join(etats)}")
    publie = dossier_des_mesures(protocole, etape5, racine)
    travail = Path(travail) if travail else dossier_de_travail()
    fiche_des_modeles = publie / mesure["modeles"]
    if not fiche_des_modeles.exists():
        raise Arret("les modèles de cette étape ne sont pas encore exportés : lancer d'abord la sous-commande « exporter »")
    fiche = json.loads(fiche_des_modeles.read_text())
    for precedent in etats[:etats.index(etat)]:
        rapport = publie / mesure["rapport"].format(etat=precedent)
        if not limite and not (rapport.exists() and json.loads(rapport.read_text()).get("complet")):
            raise Arret(f"le protocole fixe l'ordre des blocs : « {precedent} » se mesure avant « {etat} »")
    if limite:
        travail = travail / "essai"
    dossier = travail if limite else publie
    sortie, sortie_detail = (dossier / mesure[cle].format(etat=etat) for cle in ("rapport", "detail"))
    if sortie.exists() and not limite:
        if json.loads(sortie.read_text()).get("complet"):
            raise Arret(f"le bloc « {etat} » est déjà mesuré ({sortie.name}) : le protocole fixe le nombre de "
                        "répétitions, et aucune n'est refaite")
        numero = _mettre_de_cote(dossier, mesure, etat)
        print(f"bloc « {etat} » interrompu : mis de côté sous le numéro {numero}, le bloc repart de zéro", flush=True)
    chemins = verifier(fiche, etape5, dossier_poids)
    moteur, prevues = etape5["moteur"], 1 if limite else protocole["repetitions"]["par_etat"]
    debut = time.time()
    rapport = {"meta": {**meta(protocole, etat), "date": time.strftime("%Y-%m-%d %H:%M")},
               "etat": etat, "definition": protocole["etats"][etat], "decoupage": etape5["mesure"]["decoupage"],
               "materiel": nom_appareil("cpu", MOTEURS[moteur["nom"]].get("unites")),
               "materiel_de_la_reference": nom_appareil(etape5["reference"]["appareil"]),
               "versions": dict(versions(), **versions_moteur(moteur["nom"]), psutil=_version("psutil")),
               "modeles": {nom: {etape: modele["sha256"] for etape, modele in etapes.items()}
                           for nom, etapes in fiche["modeles"].items()},
               "repetitions_prevues": prevues, "repetitions": [], "complet": False}
    if limite:
        rapport["limite_vues"] = limite          # essai : pas une mesure à publier
    dossier.mkdir(parents=True, exist_ok=True)
    details = []
    for numero in range(1, prevues + 1):
        repetition, detail = mesurer_une_repetition(protocole, etape5, chemins, travail / f"{etat}_{numero}", limite,
                                                    mesurer, relever)
        rapport["repetitions"].append({"numero": numero, **repetition})
        details.append({"numero": numero, "variantes": detail})
        sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
        ecrire_le_detail(sortie_detail, etat, details)
        print(f"{etat} {numero}/{prevues} : " + _ligne(repetition, variante_lue(protocole, etape5)), flush=True)
    rapport["etat_final_de_la_machine"] = relever(protocole["etat_de_la_machine"]["fenetre_s"])
    rapport["meta"]["fin"], rapport["meta"]["duree_s"] = time.strftime("%Y-%m-%d %H:%M"), round(time.time() - debut, 1)
    rapport["complet"] = True
    sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
    print(f"-> {sortie}\n-> {sortie_detail}")
    return rapport


def _version(paquet):
    from importlib import metadata
    try:
        return metadata.version(paquet)
    except metadata.PackageNotFoundError:
        return None


def _ligne(repetition, variante):
    v, etat = repetition["variantes"].get(variante) or {}, repetition["etat_de_la_machine"]
    if not v.get("latence"):
        return f"{variante}, échec; processeur occupé à {etat['processeur_occupe_pct']} %"
    c = v["latence"]["chaine_sans_lecture"]
    return (f"{variante}, {c['mediane']} ms à la médiane et {c['p95']} ms au 95e centile; processeur occupé à "
            f"{etat['processeur_occupe_pct']} %, mémoire disponible à {etat['memoire_disponible_pct']} %")


# ------------------------------------------------------------------ la lecture, fixée avant la mesure

def valeurs(bloc, variante, chiffre, decimales=1):
    """Un chiffre de la latence de la chaîne (« mediane », « p95 »), une valeur par répétition mesurée du bloc, à la
    précision à laquelle la grille le lit : 0,1 ms, celle des pages."""
    return [round(r["variantes"][variante]["latence"]["chaine_sans_lecture"][chiffre], decimales)
            for r in bloc["repetitions"] if (r["variantes"].get(variante) or {}).get("latence")]


def decimales_de_la_grille(protocole):
    """0,1 ms -> 1 : le nombre de décimales auquel la grille lit une latence."""
    return max(0, -round(math.log10(protocole["lecture"]["precision_ms"])))


def separation(ordinaire, dedie):
    """La règle du protocole pour un chiffre : « plus bas » si toutes les valeurs du bloc dédié sont sous toutes
    celles du bloc ordinaire, « plus haut » si elles sont toutes au-dessus, « pas de différence » si les deux blocs
    se chevauchent (une égalité est un chevauchement). None si un bloc n'a aucune valeur."""
    if not ordinaire or not dedie:
        return None
    if max(dedie) < min(ordinaire):
        return PLUS_BAS
    if min(dedie) > max(ordinaire):
        return PLUS_HAUT
    return PAS_DE_DIFFERENCE


def lecture_de_l_etape(separations, complet=True):
    """La lecture de l'étape à partir des séparations de la médiane et du 95e centile de la variante lue."""
    if not complet or None in separations.values():
        return INCOMPLETE
    lues = set(separations.values())
    if lues == {PLUS_BAS}:
        return PLUS_RAPIDE
    if lues == {PLUS_HAUT}:
        return PLUS_LENTE
    if lues == {PAS_DE_DIFFERENCE}:
        return PAS_DE_DIFFERENCE_MESURABLE
    return PARTAGE


def _budget(blocs):
    """Le budget de cadence écrit par le banc dans chaque latence, lu dans la première répétition mesurée."""
    return next((v["latence"]["budget_ms_par_image"] for bloc in blocs.values() for r in bloc["repetitions"]
                 for v in r["variantes"].values() if v.get("latence")), None)


def _position(valeur, bloc):
    """Où une valeur tombe par rapport à celles d'un bloc : « sous », « dans » ou « au-dessus »."""
    return "sous" if valeur < min(bloc) else "au_dessus" if valeur > max(bloc) else "dans"


def _etendue(releves):
    return {cle: {"min": min(r[cle] for r in releves), "max": max(r[cle] for r in releves)}
            for cle in releves[0] if cle != "fenetre_s"}


def synthese(protocole, etape5, blocs, mesure_etape5=None, chemin=PROTOCOLE):
    """Les deux blocs côte à côte et la grille de lecture. `blocs` : {état: rapport du bloc}. `mesure_etape5` : le
    rapport publié de l'étape 5, pour dire où ses deux chiffres tombent par rapport au bloc ordinaire, sans en tirer
    de lecture. Rien ne dépend du moment où la synthèse est faite : relue, elle redonne le même fichier."""
    prevues, lue = protocole["repetitions"]["par_etat"], variante_lue(protocole, etape5)
    ordinaire, dedie, decimales = blocs[ORDINAIRE], blocs[DEDIE], decimales_de_la_grille(protocole)
    variantes = {}
    for nom, precision in moteurs_du_protocole(protocole, etape5):
        v = {}
        for chiffre in CHIFFRES:
            o, d = valeurs(ordinaire, nom, chiffre, decimales), valeurs(dedie, nom, chiffre, decimales)
            v[chiffre] = {ORDINAIRE: o, DEDIE: d, "separation": separation(o, d)}
        empreintes = {r["variantes"][nom].get("passages_sha256") for bloc in blocs.values() for r in bloc["repetitions"]
                      if nom in r["variantes"]}
        v["verdicts_et_scores_identiques"] = len(empreintes) == 1 and None not in empreintes
        if precision is not None:
            v["tient_le_budget"] = {etat: sum(nom in (lecture_du_budget({"variantes": r["variantes"]}) or
                                                        {"tiennent_le_budget": []})["tiennent_le_budget"]
                                                 for r in bloc["repetitions"])
                                    for etat, bloc in blocs.items()}
        variantes[nom] = v
    separations = {chiffre: variantes[lue][chiffre]["separation"] for chiffre in CHIFFRES}
    complet = all(bloc.get("complet") and len(variantes[lue]["p95"][etat]) == prevues for etat, bloc in blocs.items())
    resultat = {
        "meta": {"protocole": Path(chemin).name, "commande": f"{protocole['mesure']['commande']} relire",
                 "blocs": {etat: {cle: bloc["meta"].get(cle) for cle in ("protocole_sha256", "date", "fin", "code")}
                           for etat, bloc in blocs.items()}},
        "decoupage": ordinaire["decoupage"], "materiel": ordinaire["materiel"],
        "materiel_de_la_reference": ordinaire.get("materiel_de_la_reference"),
        "repetitions_par_etat": prevues, "budget_ms_par_image": _budget(blocs),
        "repetitions_mesurees": {etat: len(bloc["repetitions"]) for etat, bloc in blocs.items()},
        "memes_modeles": ordinaire["modeles"] == dedie["modeles"],
        "etat_de_la_machine": {etat: _etendue([r["etat_de_la_machine"] for r in bloc["repetitions"]])
                               for etat, bloc in blocs.items() if bloc["repetitions"]},
        "variantes": variantes,
        "lecture": {"variante": lue, "precision_ms": protocole["lecture"]["precision_ms"], **separations,
                    "etape": lecture_de_l_etape(separations, complet)}}
    citee = ((mesure_etape5 or {}).get("variantes") or {}).get(lue) or {}
    if citee.get("latence") and variantes[lue]["p95"][ORDINAIRE]:
        c = {chiffre: round(citee["latence"]["chaine_sans_lecture"][chiffre], decimales) for chiffre in CHIFFRES}
        resultat["etape_5"] = {"variante": lue, "date": mesure_etape5.get("date"), **c,
                               "par_rapport_au_bloc_ordinaire": {chiffre: _position(c[chiffre], variantes[lue][chiffre][ORDINAIRE])
                                                                 for chiffre in CHIFFRES},
                               "note": "mesurée à la fin d'une exécution complète du banc (exports et mAP d'abord) : "
                                       "aucune lecture n'en est tirée"}
    return resultat


def ecarts_avec_le_detail(bloc, detail):
    """Chaque chiffre de latence du rapport d'un bloc, recalculé à partir des durées publiées, et chaque empreinte de
    passages, recalculée à partir des verdicts publiés. Rend (ce qui ne se retrouve pas, nombre de chiffres vérifiés)."""
    ecarts, verifies, par_numero = [], 0, {r["numero"]: r["variantes"] for r in detail["repetitions"]}
    for repetition in bloc["repetitions"]:
        for nom, v in repetition["variantes"].items():
            if not v.get("latence"):
                continue
            publie = (par_numero.get(repetition["numero"]) or {}).get(nom)
            if not publie:
                ecarts.append(f"répétition {repetition['numero']}, {nom} : détail absent")
                continue
            recalcule = latence_des_durees(publie["ms"])
            for cle, attendu in recalcule.items():
                verifies += len(attendu) if isinstance(attendu, dict) else 1
                if v["latence"].get(cle) != attendu:
                    ecarts.append(f"répétition {repetition['numero']}, {nom}, {cle} : {v['latence'].get(cle)} dans le "
                                  f"rapport, {attendu} recalculé")
            if empreinte_des_passages(publie["passages"]) != v.get("passages_sha256"):
                ecarts.append(f"répétition {repetition['numero']}, {nom} : l'empreinte des passages ne se retrouve pas")
    return ecarts, verifies


def relire(protocole, etape5, racine=RESULTATS, chemin=PROTOCOLE):
    """Refait la synthèse à partir des deux rapports publiés, sans rien mesurer, après avoir vérifié que chaque
    chiffre de latence se recalcule à partir du détail publié. Rend (synthèse, nombre de chiffres vérifiés)."""
    mesure, dossier = protocole["mesure"], dossier_des_mesures(protocole, etape5, racine)
    blocs, verifies = {}, 0
    for etat in protocole["etats"]["ordre"]:
        rapport = dossier / mesure["rapport"].format(etat=etat)
        if not rapport.exists():
            raise Arret(f"le bloc « {etat} » n'est pas mesuré : pas de synthèse sans les deux blocs")
        blocs[etat] = json.loads(rapport.read_text())
        ecarts, nombre = ecarts_avec_le_detail(blocs[etat], lire_le_detail(dossier / mesure["detail"].format(etat=etat)))
        if ecarts:
            raise Arret("le détail publié ne redonne pas le rapport : " + "; ".join(ecarts[:5]))
        verifies += nombre
    fichier_etape5 = Path(racine) / etape5["mesure"]["decoupage"] / protocole["etape_5"]["rapport"]
    mesure_etape5 = json.loads(fichier_etape5.read_text()) if fichier_etape5.exists() else None
    resultat = synthese(protocole, etape5, blocs, mesure_etape5, chemin)
    (dossier / mesure["synthese"]).write_text(json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
