"""La chaîne avec moins de pixels : l'étape 12 du journal (configs/moins_de_pixels.toml).

Depuis l'étape 0, l'étape 1 de la chaîne reçoit l'image entière réduite à 640 px et l'étape 2 un recadrage de 640 px.
Ici, chacune de ces deux tailles prend trois valeurs (640, 480 et 320 px) : neuf chaînes, nommées par leurs deux
tailles, celle de l'étape 1 d'abord. « 640_640 » est la chaîne publiée, avec les fichiers de modèles des étapes 10 et
11. Rien d'autre ne change : ni les poids, ni le moteur, ni le recadrage, ni la machine.

  - exporter_les_modeles : une fois, les deux étapes aux deux tailles nouvelles, avec la fonction d'export de
    l'étape 5, dans un dossier à elles; la fiche des modèles porte l'empreinte des six fichiers.
  - mesurer : les répétitions du protocole. Pour chacune, l'état de la machine, les neuf chaînes une image à la fois
    (comme aux étapes 5 et 10), puis trois d'entre elles dans le flux des trois caméras (comme à l'étape 11), dans
    l'ordre tiré au sort et écrit dans le protocole, chaque exécution dans un processus à elle.
  - synthese : les répétitions côte à côte et la grille de lecture. Une fonction pure : elle ne lit que les rapports
    des répétitions, et redonne le même fichier chaque fois.
  - relire : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse.

Ce module ne charge aucun modèle : l'inférence est celle du banc (scripts/inferer_passages.py) et le rejeu du flux
celui de l'étape 11 (scripts/banc_flux.py), auxquels seules les deux tailles sont données. Aucun fichier des étapes
0, 5, 10 et 11 n'est réécrit : tout s'écrit dans resultats/<découpage>/moins_de_pixels/.
"""
import gzip
import hashlib
import json
import os
import shutil
import statistics
import string
import subprocess
import time
from pathlib import Path

from . import flux, repetitions
from .chemins import EXECUTIONS, RACINE, RESULTATS, nom_appareil, versions
from .quantification import (MOTEURS, accord, commande_de_la_chaine, exporter, forme_fixe, octets, passages_du_bilan,
                             sans_chemins, tailles_des_passages, unites_de_calcul, versions_moteur)

PROTOCOLE = RACINE / "configs" / "moins_de_pixels.toml"
ETAPES = ("etape1", "etape2")
CHIFFRES = repetitions.CHIFFRES                   # la médiane et le 95e centile de la latence de la chaîne
INCOMPLETE, VERDICTS_CHANGES, PAS_PLUS_RAPIDE = "incomplete", "verdicts_changes", "pas_plus_rapide"
PLUS_RAPIDE_BUDGET_TENU, PLUS_RAPIDE_BUDGET_DEPASSE = "plus_rapide_budget_tenu", "plus_rapide_budget_depasse"
PLUS_RAPIDE = "plus_rapide"                       # pour une chaîne qui ne passe pas dans le flux : rien n'y est lu
ORIGINE_ETAPE_10 = "étape 10 : le fichier n'est pas réexporté"
Arret = repetitions.Arret


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 12, puis ceux des étapes 5, 10 et 11) : le premier ne redéfinit rien de ce que fixent
    les trois autres."""
    import tomllib
    protocole, dossier = tomllib.loads(Path(chemin).read_text()), Path(chemin).parent
    return (protocole, *(tomllib.loads((dossier / protocole[etape]["protocole"]).read_text())
                         for etape in ("etape_5", "etape_10", "etape_11")))


def tailles(chaine):
    """« 320_640 » -> (320, 640) : la taille de l'étape 1, puis celle de l'étape 2. Une lettre après une taille
    (« 320_320r », à l'étape 14) nomme un autre modèle servi à cette taille, pas une autre taille."""
    etape1, etape2 = (cle.rstrip(string.ascii_letters) for cle in chaine.split("_"))
    return int(etape1), int(etape2)


def variante(protocole, etape5):
    """Le nom, dans les rapports des étapes 5, 10 et 11, de la variante mesurée ici."""
    return f"{etape5['moteur']['nom']}_{protocole['etape_5']['variante']}"


def formes(protocole):
    """{taille: {étape: (hauteur, largeur)}} : la forme fixe de chaque modèle, telle que le protocole l'écrit."""
    return {taille: {"etape1": tuple(protocole["pixels"]["forme_de_l_etape1"][str(taille)]), "etape2": (taille, taille)}
            for taille in protocole["pixels"]["tailles"]}


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : les détections brutes de chaque répétition, le journal de
    chaque rejeu du flux, les essais."""
    return EXECUTIONS / "moins_de_pixels"


def meta(protocole, sous_commande, chemin=PROTOCOLE):
    from .registre import commit_actuel
    return {"protocole": Path(chemin).name, "protocole_sha256": hashlib.sha256(Path(chemin).read_bytes()).hexdigest(),
            "commande": f"{protocole['mesure']['commande']} {sous_commande}", "code": commit_actuel()}


# ------------------------------------------------------------------ les modèles : ceux de l'étape 10, et quatre exports

def modeles_de_l_etape_10(protocole, etape5, racine=RESULTATS):
    """{étape: ce que la fiche de l'étape 10 publie du fichier} pour la variante mesurée ici. Une fiche absente
    arrête la mesure : la référence de cette étape est faite de ces fichiers-là, rien n'en est réexporté."""
    e10 = protocole["etape_10"]
    fichier = Path(racine) / etape5["mesure"]["decoupage"] / e10["dossier"] / e10["modeles"]
    if not fichier.exists():
        raise Arret(f"{e10['modeles']} manque dans les mesures publiées de l'étape 10 : la référence de cette étape "
                    "est faite de ses fichiers de modèles")
    publies = json.loads(fichier.read_text())["modeles"].get(variante(protocole, etape5))
    if not publies or set(publies) != set(ETAPES):
        raise Arret(f"l'étape 10 n'a pas publié les deux modèles de {variante(protocole, etape5)}")
    return publies


def exporter_les_modeles(protocole, etape5, racine=RESULTATS, dossier_poids=None):
    """Exporte une fois les deux étapes aux tailles nouvelles, avec la fonction et les réglages du banc de l'étape 5,
    dans un dossier à elles; vérifie que les deux fichiers de l'étape 10 sont bien ceux qu'elle a publiés; écrit la
    fiche des six modèles (leur empreinte) et la rend. Si la fiche existe, rien n'est refait : des répétitions déjà
    mesurées ne porteraient plus sur les mêmes fichiers."""
    sortie = dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["modeles"]
    if sortie.exists():
        raise Arret(f"les modèles de cette étape sont déjà exportés ({sortie.name} existe) : rien n'est refait")
    moteur, decoupage, pixels = etape5["moteur"], etape5["mesure"]["decoupage"], protocole["pixels"]
    regles, precision = MOTEURS[moteur["nom"]], protocole["etape_5"]["variante"]
    publies = modeles_de_l_etape_10(protocole, etape5, racine)
    poids = repetitions.verifier_les_poids(etape5, dossier_poids)
    dossiers = {True: repetitions.DOSSIER_DES_MODELES, False: pixels["dossier_des_modeles"]}
    cameras = tailles_des_passages(decoupage)
    prevues = formes(protocole)
    for taille, forme in prevues.items():
        try:
            calculee = forme_fixe(cameras, taille)
        except ValueError as erreur:
            raise Arret(str(erreur)) from erreur
        if calculee != forme["etape1"]:
            raise Arret(f"à {taille} px, les images des caméras mènent à la forme {list(calculee)}, et le protocole "
                        f"écrit {list(forme['etape1'])}")
    fiche = {"meta": {**meta(protocole, "exporter"), "date": time.strftime("%Y-%m-%d %H:%M")},
             "decoupage": decoupage, "materiel": nom_appareil("cpu", regles.get("unites")),
             "versions": dict(versions(), **versions_moteur(moteur["nom"])), "variante": variante(protocole, etape5),
             "quantification": regles.get(precision),
             "images_des_cameras": sorted(list(t) for t in cameras), "modeles": {}}
    (poids["etape1"].parent / dossiers[False]).mkdir(parents=True, exist_ok=True)
    for taille in pixels["tailles"]:
        fiche["modeles"][str(taille)] = {}
        for etape in ETAPES:
            publiee = taille == pixels["publiee"]
            commun = {"dossier": f"poids/{decoupage}/{dossiers[publiee]}", "forme": list(prevues[taille][etape])}
            if publiee:
                modele = poids[etape].parent / dossiers[True] / publies[etape]["fichier"]
                if not modele.exists():
                    raise Arret(f"{modele.name} manque : la référence est faite des fichiers de modèles de l'étape 10")
                if repetitions.empreinte(modele) != publies[etape]["sha256"]:
                    raise Arret(f"{modele.name} n'est plus le fichier que l'étape 10 a publié (empreinte différente)")
                fiche["modeles"][str(taille)][etape] = {**publies[etape], **commun, "origine": ORIGINE_ETAPE_10}
                continue
            modele = poids[etape].parent / dossiers[False] / f"{poids[etape].stem}_{precision}_{taille}{regles['extension']}"
            if modele.exists():
                raise Arret(f"{modele.name} existe déjà dans le dossier des modèles de cette étape, sans sa fiche : "
                            "le déplacer avant d'exporter, rien n'est remplacé ici")
            duree = exporter(poids[etape], moteur["nom"], precision, prevues[taille][etape], None, 0.5, modele, "cpu")
            fiche["modeles"][str(taille)][etape] = {
                "fichier": modele.name, "sha256": repetitions.empreinte(modele), "taille_mo": round(octets(modele) / 1e6, 1),
                "export_s": duree, "unites_de_calcul": unites_de_calcul(modele), **commun}
            print(f"{etape} à {taille} px : {modele.name}, {list(prevues[taille][etape])}, {duree} s", flush=True)
    fiche["versions"].update(versions_moteur(moteur["nom"]))
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(fiche, indent=1, ensure_ascii=False))
    print(f"-> {sortie}")
    return fiche


def verifier_les_modeles(fiche, etape5, dossier_poids=None):
    """Les fichiers sur le disque sont ceux de la fiche; rend {taille: {étape: chemin}}. Un fichier manquant ou
    changé arrête la répétition : elle ne porterait plus sur les mêmes modèles."""
    poids = repetitions.verifier_les_poids(etape5, dossier_poids)
    chemins = {}
    for taille, etapes in fiche["modeles"].items():
        chemins[taille] = {}
        for etape, modele in etapes.items():
            chemin = poids[etape].parent / Path(modele["dossier"]).name / modele["fichier"]
            if not chemin.exists():
                raise Arret(f"{modele['fichier']} manque : les modèles de la fiche ne sont plus tous là")
            if repetitions.empreinte(chemin) != modele["sha256"]:
                raise Arret(f"{modele['fichier']} n'est plus le fichier de la fiche (empreinte différente)")
            chemins[taille][etape] = chemin
    return chemins


def modeles_de_la_chaine(chemins, chaine):
    """Les deux fichiers d'une chaîne : l'étape 1 à sa taille, l'étape 2 à la sienne. `chemins` se lit par les deux
    morceaux du nom de la chaîne : une taille, ou une taille suivie de la lettre d'un autre modèle."""
    return {etape: chemins[cle][etape] for etape, cle in zip(ETAPES, chaine.split("_"))}


# ------------------------------------------------------------------ une chaîne, une image à la fois

def iou_de_l_etape1(vues):
    """Pour chaque image qui montre une pièce annotée, dans l'ordre des passages : le rapport de l'intersection à
    l'union entre la détection la plus confiante de l'étape 1 et la pièce annotée; None si l'étape 1 ne détecte rien."""
    from .suiveur import matrice_iou
    rapports = []
    for vue in vues:
        for image in vue["images"]:
            if not image.get("objet_reel"):
                continue
            detections = image.get("detections") or []      # la chaîne les range de la plus confiante à la moins
            rapports.append(round(float(matrice_iou([detections[0]["boite"]], [image["objet_reel"]])[0, 0]), 4)
                            if detections else None)
    return rapports


def localisation(rapports, iou_min):
    """Ce que fait l'étape 1, à partir des rapports publiés dans le détail : sur combien d'images sa détection la
    plus confiante recouvre la pièce annotée, et la médiane du rapport (une image sans détection compte pour 0)."""
    if not rapports:
        return None
    return {"images_avec_piece": len(rapports), "sans_detection": sum(r is None for r in rapports),
            "pieces_trouvees": sum(r is not None and r >= iou_min for r in rapports), "iou_min": iou_min,
            "iou_mediane": round(float(statistics.median(r or 0.0 for r in rapports)), 4)}


def mesurer_une_chaine(protocole, etape5, chaine, modeles, racine_brut, limite=None):
    """Une chaîne, dans un processus à elle, avec la commande d'inférence du banc : la validation puis le test. Rend
    (ce que le rapport en garde, le détail par image et par passage). Le détail garde le seuil tel qu'il a été
    choisi, sans l'arrondir : c'est lui que la chaîne garde dans le flux."""
    from .evaluation import charger_brut, evaluer, latence, resume_court
    decoupage, (taille1, taille2) = etape5["mesure"]["decoupage"], tailles(chaine)
    # Core ML choisit lui-même ses unités de calcul : comme aux étapes 5 et 10, l'appareil demandé est le processeur
    commande = commande_de_la_chaine(decoupage, modeles, taille1, taille2, f"_{chaine}", "cpu", limite)
    code = subprocess.run(commande, env={**os.environ, "VIGIELIGNE_RESULTATS": str(racine_brut)}).returncode
    if code != 0:
        raise RuntimeError(f"l'inférence des passages a échoué (code {code})")
    val, test = (charger_brut(decoupage, partition, f"_{chaine}", racine_brut) for partition in ("val", "test"))
    bilan = evaluer(val["vues"], test["vues"])
    passages, rapports = passages_du_bilan(bilan), iou_de_l_etape1(test["vues"])
    return ({"tailles": dict(zip(ETAPES, (taille1, taille2))), "latence": latence(test["vues"]),
             "verdicts": resume_court(bilan), "passages_sha256": repetitions.empreinte_des_passages(passages),
             "etape1": localisation(rapports, protocole["localisation"]["iou_min"])},
            {"ms": repetitions.durees_par_image(test["vues"]), "passages": passages,
             "seuil": float(bilan["seuil"]["seuil"]), "iou": rapports})


# ------------------------------------------------------------------ une répétition

def _echec(erreur):
    return sans_chemins(f"{type(erreur).__name__}: {erreur}")[:500]


def mesurer_les_chaines(protocole, etape5, ordre, chemins, racine_brut, limite=None, mesurer=mesurer_une_chaine,
                        ecrire=None):
    """Les neuf chaînes, une image à la fois, dans l'ordre donné. Une chaîne qui échoue est notée avec son échec;
    les autres sont mesurées quand même. L'accord avec la référence de la même répétition est calculé une fois que
    toutes ont passé : la référence n'est pas toujours la première. Rend ({chaîne: rapport}, {chaîne: détail})."""
    resultats, details = {}, {}
    for rang, chaine in enumerate(ordre, 1):
        try:
            resultat, details[chaine] = mesurer(protocole, etape5, chaine, modeles_de_la_chaine(chemins, chaine),
                                                racine_brut, limite)
        except Exception as erreur:  # noqa: BLE001  (une chaîne qui échoue ne doit pas faire perdre les autres)
            resultat = {"tailles": dict(zip(ETAPES, tailles(chaine))), "echec": _echec(erreur)}
        resultats[chaine] = {"rang": rang, **resultat}
        if ecrire:
            ecrire(chaine, resultats, details)
    reference = details.get(protocole["chaines"]["reference"])
    for chaine, detail in details.items():
        if reference:
            resultats[chaine]["accord_avec_la_reference"] = accord(reference["passages"], detail["passages"])
    return resultats, details


def rejouer_les_flux(protocole, etape5, etape11, ordre, chemins, details, travail, limite=None,
                     executer=flux.executer_dans_un_processus, ecrire=None):
    """Les chaînes du flux, dans l'ordre donné, avec le rejeu de l'étape 11 : son traitement, son arrivée, et les
    deux tailles de la chaîne. Chacune garde le seuil qu'elle a choisi une image à la fois dans la même répétition,
    et ses verdicts se comparent à ceux qu'elle y a rendus. Rend ([exécution du rapport], [son détail])."""
    e11 = protocole["etape_11"]
    budget, periode = flux.budget_ms(etape5), flux.periode_ms(etape11)
    decimales = repetitions.decimales_de_la_grille(protocole)
    executions, traces = [], []
    for rang, chaine in enumerate(ordre, 1):
        commun = {"rang": rang, "chaine": chaine, "tailles": dict(zip(ETAPES, tailles(chaine)))}
        try:
            if chaine not in details:
                raise RuntimeError("la chaîne n'a pas été mesurée une image à la fois dans cette répétition : elle "
                                   "n'a ni seuil ni verdicts à comparer")
            brut = executer(etape11, etape5, e11["traitement"], e11["arrivee"], modeles_de_la_chaine(chemins, chaine),
                            details[chaine]["seuil"], travail, limite, tailles=tailles(chaine))
            attendus = {p["cle"]: p["verdict"] for p in details[chaine]["passages"]}
            execution, trace = flux.execution_du_rapport(brut, attendus, budget, periode, decimales)
        except Exception as erreur:  # noqa: BLE001  (un rejeu qui échoue ne doit pas faire perdre les autres)
            execution, trace = {"traitement": e11["traitement"], "arrivee": e11["arrivee"], "echec": _echec(erreur)}, None
        executions.append({**commun, **execution})
        traces.append({"rang": rang, "chaine": chaine, **(trace or {"echec": True})})
        if ecrire:
            ecrire(chaine, executions, traces)
    return executions, traces


def ecrire_le_detail(chemin, numero, chaines, rejeux):
    with gzip.open(chemin, "wt", encoding="utf-8") as f:
        json.dump({"numero": numero,
                   "note": "pour chaque chaîne : pour chaque image de test, la durée en ms de chaque partie de la "
                           "chaîne, dans l'ordre des passages; pour chaque passage de test, le verdict et le score; "
                           "le seuil choisi sur la validation, sans arrondi; pour chaque image de test qui montre une "
                           "pièce annotée, le rapport de l'intersection à l'union entre la détection la plus "
                           "confiante de l'étape 1 et cette pièce (null sans détection). Pour chaque rejeu du flux : "
                           "ce que le détail de l'étape 11 publie (une ligne par image traitée, [instant, rang de la "
                           "caméra, attente dans la file, calcul, total], les passages rejoués, les pièces rendues)",
                   "chaines": chaines, "flux": rejeux}, f, ensure_ascii=False, separators=(",", ":"))


def _fichiers(mesure, numero):
    return tuple(mesure[cle].format(numero=numero) for cle in ("rapport", "detail"))


def _ligne_d_une_chaine(resultat):
    if not resultat.get("latence"):
        return f"échec ({resultat.get('echec', '')[:80]})"
    c, v = resultat["latence"]["chaine_sans_lecture"], resultat["verdicts"]
    return (f"{c['mediane']} ms à la médiane et {c['p95']} ms au 95e centile; {v['nok_detectees']} défectueuses "
            f"interceptées sur {v['nok']}, {v['ok_acceptees']} conformes acceptées sur {v['ok']}")


def publier_le_brut(protocole, etape5, racine_brut, publie):
    """Copie dans les mesures publiées les détections brutes d'une répétition, pour chaque chaîne mesurée : de quoi
    relire les verdicts autrement sans rien remesurer. Rend le nombre de fichiers copiés."""
    copies, decoupage = 0, etape5["mesure"]["decoupage"]
    for chaine in protocole["chaines"]["noms"]:
        for partition in protocole["repetitions"]["partitions"]:
            source = Path(racine_brut) / decoupage / "brut" / f"{partition}_{chaine}.json.gz"
            if source.exists():
                cible = publie / protocole["mesure"]["brut"].format(partition=partition, chaine=chaine)
                cible.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, cible)
                copies += 1
    return copies


def mesurer(protocole, etape5, etape11, racine=RESULTATS, limite=None, travail=None, dossier_poids=None,
            mesurer_chaine=mesurer_une_chaine, executer=flux.executer_dans_un_processus,
            relever=repetitions.etat_de_la_machine, verifier=verifier_les_modeles, chemin=PROTOCOLE):
    """Les répétitions du protocole, dans l'ordre. Le rapport et le détail d'une répétition sont réécrits après
    chaque exécution. Une répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et
    refaite en entier. Avec `limite`, c'est un essai : la première répétition, sur ce nombre de vues par partition
    (et le tiers de ce nombre en passages dans le flux, dont les verdicts ne se comparent alors à rien), écrite hors
    des mesures publiées. Rend les rapports des répétitions mesurées dans cet appel."""
    mesure = protocole["mesure"]
    publie = dossier_des_mesures(protocole, etape5, racine)
    travail = Path(travail) if travail else dossier_de_travail()
    fiche_des_modeles = publie / mesure["modeles"]
    if not fiche_des_modeles.exists():
        raise Arret("les modèles de cette étape ne sont pas encore exportés : lancer d'abord la sous-commande « exporter »")
    fiche = json.loads(fiche_des_modeles.read_text())
    dossier = travail / "essai" if limite else publie
    moteur, faits = etape5["moteur"]["nom"], []
    for numero in range(1, (1 if limite else protocole["repetitions"]["nombre"]) + 1):
        sortie, sortie_detail = (dossier / nom for nom in _fichiers(mesure, numero))
        if sortie.exists() and not limite:
            if json.loads(sortie.read_text()).get("complete"):
                print(f"répétition {numero} : déjà mesurée ({sortie.name}), elle n'est pas refaite", flush=True)
                continue
            rang = flux._mettre_de_cote(dossier, mesure, numero)
            print(f"répétition {numero} interrompue : mise de côté sous le numéro {rang}, elle est refaite en entier",
                  flush=True)
        chemins = verifier(fiche, etape5, dossier_poids)                    # avant chaque répétition
        dossier.mkdir(parents=True, exist_ok=True)
        racine_brut = (travail / "essai" if limite else travail) / f"repetition_{numero}"
        if racine_brut.exists():                 # les détections d'une répétition interrompue ne se mêlent pas à celle-ci
            reste = 1
            while racine_brut.with_name(f"{racine_brut.name}_abandonnee_{reste}").exists():
                reste += 1
            racine_brut.rename(racine_brut.with_name(f"{racine_brut.name}_abandonnee_{reste}"))
        debut = time.time()
        ordre = {cle: list(protocole["ordre"][cle][numero - 1]) for cle in ("chaines", "flux")}
        rapport = {"meta": {**meta(protocole, "mesurer", chemin), "date": time.strftime("%Y-%m-%d %H:%M")},
                   "numero": numero, "decoupage": etape5["mesure"]["decoupage"],
                   "materiel": nom_appareil("cpu", MOTEURS[moteur].get("unites")),
                   "versions": dict(versions(), **versions_moteur(moteur), psutil=repetitions._version("psutil")),
                   "variante": variante(protocole, etape5),
                   "modeles": {taille: {etape: modele["sha256"] for etape, modele in etapes.items()}
                               for taille, etapes in fiche["modeles"].items()},
                   "budget_ms_par_image": round(flux.budget_ms(etape5), 1),
                   "periode_ms": round(flux.periode_ms(etape11), 1),
                   "etat": protocole["etat_de_la_machine"]["etat"],
                   "etat_de_la_machine": relever(protocole["etat_de_la_machine"]["fenetre_s"]),
                   "ordre": ordre, "chaines": {}, "flux": [], "complete": False}
        if limite:
            rapport["limite_vues"] = limite          # essai : pas une mesure à publier
        details = {"chaines": {}, "flux": []}

        def ecrire():
            sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
            ecrire_le_detail(sortie_detail, numero, details["chaines"], details["flux"])

        def apres_une_chaine(chaine, resultats, traces):
            rapport["chaines"], details["chaines"] = resultats, traces
            ecrire()
            print(f"répétition {numero}, chaîne {resultats[chaine]['rang']}/{len(ordre['chaines'])}, {chaine} : "
                  f"{_ligne_d_une_chaine(resultats[chaine])}", flush=True)

        def apres_un_rejeu(chaine, executions, traces):
            rapport["flux"], details["flux"] = executions, traces
            ecrire()
            print(f"répétition {numero}, flux {executions[-1]['rang']}/{len(ordre['flux'])}, {chaine} : "
                  f"{flux._ligne(executions[-1])}", flush=True)

        rapport["chaines"], details["chaines"] = mesurer_les_chaines(
            protocole, etape5, ordre["chaines"], chemins, racine_brut, limite, mesurer_chaine, apres_une_chaine)
        rapport["flux"], details["flux"] = rejouer_les_flux(
            protocole, etape5, etape11, ordre["flux"], chemins, details["chaines"], racine_brut / "flux",
            max(1, limite // 3) if limite else None, executer, apres_un_rejeu)
        rapport["meta"]["fin"], rapport["meta"]["duree_s"] = time.strftime("%Y-%m-%d %H:%M"), round(time.time() - debut, 1)
        rapport["complete"] = True
        ecrire()
        print(f"-> {sortie}\n-> {sortie_detail}", flush=True)
        if numero == 1 and not limite:
            copies = publier_le_brut(protocole, etape5, racine_brut, publie)
            print(f"-> {copies} fichiers de détections brutes de la répétition 1 dans {publie.name}/brut", flush=True)
        faits.append(rapport)
    return faits


# ------------------------------------------------------------------ la lecture, fixée avant la mesure

def lecture_d_une_chaine(complet, memes_verdicts, plus_rapide, lecture_du_flux=None):
    """La grille du protocole. « incomplète » : moins de répétitions mesurées que le protocole n'en fixe, pour la
    chaîne, pour la référence ou, quand la chaîne passe dans le flux, pour son rejeu; aucune autre lecture n'est
    alors donnée. « verdicts changés » : un verdict de la référence manque à une répétition au moins. « pas plus
    rapide » : les mêmes verdicts, mais la médiane ou le 95e centile ne se sépare pas de la référence vers le bas.
    Sinon, « plus rapide, mêmes verdicts » : budget tenu de la livraison au résultat si le flux se lit « tenu »,
    dépassé autrement. `lecture_du_flux` vaut None pour une chaîne qui ne passe pas dans le flux."""
    if not complet or lecture_du_flux == flux.INCOMPLETE:
        return INCOMPLETE
    if not memes_verdicts:
        return VERDICTS_CHANGES
    if not plus_rapide:
        return PAS_PLUS_RAPIDE
    if lecture_du_flux is None:
        return PLUS_RAPIDE
    return PLUS_RAPIDE_BUDGET_TENU if lecture_du_flux == flux.TENU else PLUS_RAPIDE_BUDGET_DEPASSE


def _mesurees(rapports, chaine):
    return [r["chaines"][chaine] for r in rapports if (r["chaines"].get(chaine) or {}).get("latence")]


def _chiffres_d_une_chaine(mesurees, decimales):
    c = {chiffre: [round(m["latence"]["chaine_sans_lecture"][chiffre], decimales) for m in mesurees]
         for chiffre in CHIFFRES}
    c["parties"] = {partie: {chiffre: [m["latence"][partie][chiffre] for m in mesurees] for chiffre in CHIFFRES}
                    for partie in repetitions.ETAPES_DE_LA_CHAINE}
    c["seuil"] = [m["verdicts"]["seuil"] for m in mesurees]
    for cle in ("nok", "nok_detectees", "ok", "ok_acceptees", "auroc"):
        c[cle] = [m["verdicts"][cle] for m in mesurees]
    c["etape1"] = {cle: [(m.get("etape1") or {}).get(cle) for m in mesurees]
                   for cle in ("images_avec_piece", "sans_detection", "pieces_trouvees", "iou_mediane")}
    return c


def _rejeux(rapports, chaine):
    return [e for r in rapports for e in r["flux"] if e["chaine"] == chaine]


def _chiffres_d_un_rejeu(toutes, prevues):
    mesurees = [e for e in toutes if e.get("conditions")]
    c = {"mesurees": len(mesurees), "echecs": len(toutes) - len(mesurees)}
    for duree in flux.DUREES:
        c[duree] = {chiffre: flux._valeurs(mesurees, f"{duree}_ms", chiffre) for chiffre in flux.CHIFFRES}
    rangs = sorted({rang for e in mesurees for rang in e["total_par_rang_de_service"]})
    c["total_par_rang_de_service"] = {rang: [e["total_par_rang_de_service"][rang]["mediane"] for e in mesurees
                                             if rang in e["total_par_rang_de_service"]] for rang in rangs}
    c["images"] = {cle: [e["images"][cle] for e in mesurees]
                   for cle in ("livrees", "ecartees_tampon_plein", "livrees_en_retard", "traitees")}
    c["images_sous_le_budget"] = [e["images_sous_le_budget"] for e in mesurees]
    c["memes_verdicts"] = [e["pieces"]["memes_verdicts"] for e in mesurees]
    c["delai_verdict_ms"] = flux._valeurs(mesurees, "delai_verdict_ms", "mediane")
    c["conditions"] = {condition: sum(e["conditions"][condition] for e in mesurees) for condition in flux.CONDITIONS}
    c["lecture"] = flux.lecture(mesurees, prevues)
    return c


def synthese(protocole, etape5, etape11, rapports, chemin=PROTOCOLE):
    """Les répétitions côte à côte et la grille de lecture. `rapports` : ceux des répétitions complètes, dans
    l'ordre. Chaque chaîne est jugée avec les mêmes conditions; la lecture de l'étape est celle de la chaîne que le
    protocole nomme. Rien ne dépend du moment où la synthèse est faite : relue, elle redonne le même fichier."""
    prevues, lue, reference = protocole["repetitions"]["nombre"], protocole["lecture"]["chaine"], protocole["chaines"]["reference"]
    decimales, attendus = repetitions.decimales_de_la_grille(protocole), protocole["lecture"]["passages_de_test"]
    resultat = {
        "meta": {"protocole": Path(chemin).name, "commande": f"{protocole['mesure']['commande']} relire",
                 "repetitions": {str(r["numero"]): {cle: r["meta"].get(cle) for cle in ("protocole_sha256", "date", "fin", "code")}
                                 for r in rapports}},
        "decoupage": etape5["mesure"]["decoupage"], "materiel": rapports[0]["materiel"] if rapports else None,
        "variante": variante(protocole, etape5),
        "budget_ms_par_image": round(flux.budget_ms(etape5), 1), "periode_ms": round(flux.periode_ms(etape11), 1),
        "passages_de_test": attendus, "repetitions_prevues": prevues, "repetitions_mesurees": len(rapports),
        "memes_modeles": len({json.dumps(r["modeles"], sort_keys=True) for r in rapports}) == 1,
        "etat_de_la_machine": flux._etendue([r["etat_de_la_machine"] for r in rapports]) if rapports else None,
        "chaines": {}, "flux": {}}
    de_la_reference = _chiffres_d_une_chaine(_mesurees(rapports, reference), decimales)
    for chaine in protocole["chaines"]["flux"]:
        resultat["flux"][chaine] = {"tailles": dict(zip(ETAPES, tailles(chaine))),
                                    **_chiffres_d_un_rejeu(_rejeux(rapports, chaine), prevues)}
    for chaine in protocole["chaines"]["noms"]:
        mesurees = _mesurees(rapports, chaine)
        c = {"tailles": dict(zip(ETAPES, tailles(chaine))), "mesurees": len(mesurees),
             "echecs": sum(chaine in r["chaines"] for r in rapports) - len(mesurees),
             **_chiffres_d_une_chaine(mesurees, decimales)}
        resultat["chaines"][chaine] = c
        if chaine == reference:
            continue
        accords = [m.get("accord_avec_la_reference") for m in mesurees]
        c["verdicts_identiques"] = [a["verdicts_identiques"] if a else None for a in accords]
        c["ecart_de_score_max"] = [a["ecart_de_score_max"] if a else None for a in accords]
        c["separation"] = {chiffre: repetitions.separation(de_la_reference[chiffre], c[chiffre]) for chiffre in CHIFFRES}
        complet = len(rapports) == prevues and len(mesurees) == prevues and len(de_la_reference["p95"]) == prevues
        c["memes_verdicts"] = bool(accords) and all(
            a and a["passages"] == attendus and a["verdicts_identiques"] == attendus for a in accords)
        c["plus_rapide"] = all(c["separation"][chiffre] == repetitions.PLUS_BAS for chiffre in CHIFFRES)
        c["lecture"] = lecture_d_une_chaine(complet, c["memes_verdicts"], c["plus_rapide"],
                                            (resultat["flux"].get(chaine) or {}).get("lecture"))
    resultat["lecture"] = {"chaine": lue, "reference": reference, "precision_ms": protocole["lecture"]["precision_ms"],
                           "memes_verdicts": resultat["chaines"][lue]["memes_verdicts"],
                           **resultat["chaines"][lue]["separation"],
                           "flux": resultat["flux"][lue]["lecture"], "flux_de_la_reference": resultat["flux"][reference]["lecture"],
                           "etape": resultat["chaines"][lue]["lecture"]}
    return resultat


# ------------------------------------------------------------------ relire ce qui est publié

def ecarts_avec_le_detail(protocole, etape5, etape11, rapport, detail):
    """Chaque chiffre d'un rapport de répétition, recalculé à partir du détail publié : les latences, l'empreinte des
    passages, ce que fait l'étape 1, l'accord avec la référence, puis, pour chaque rejeu du flux, ce que l'étape 11
    recalcule. Rend (ce qui ne se retrouve pas, nombre de chiffres vérifiés)."""
    ecarts, verifies, ou = [], 0, f"répétition {rapport['numero']}"
    reference = (detail["chaines"].get(protocole["chaines"]["reference"]) or {}).get("passages")
    for chaine, resultat in rapport["chaines"].items():
        if not resultat.get("latence"):
            continue
        publie = detail["chaines"].get(chaine)
        if not publie:
            ecarts.append(f"{ou}, {chaine} : détail absent")
            continue
        recalcule = {"latence": repetitions.latence_des_durees(publie["ms"]),
                     "etape1": localisation(publie["iou"], protocole["localisation"]["iou_min"]),
                     "passages_sha256": repetitions.empreinte_des_passages(publie["passages"])}
        if reference:
            recalcule["accord_avec_la_reference"] = accord(reference, publie["passages"])
        for cle, attendu in recalcule.items():
            lu = resultat.get(cle)
            if cle == "latence":            # le banc y ajoute le budget : seules les durées se recalculent
                lu = {k: (lu or {}).get(k) for k in attendu}
            verifies += flux._compter(attendu) or 1
            if lu != attendu:
                ecarts.append(f"{ou}, {chaine}, {cle} : {lu} dans le rapport, {attendu} recalculé")
    budget, periode = flux.budget_ms(etape5), flux.periode_ms(etape11)
    decimales = repetitions.decimales_de_la_grille(protocole)
    traces = {t["rang"]: t for t in detail["flux"]}
    for execution in rapport["flux"]:
        if execution.get("echec"):
            continue
        chaine, trace = execution["chaine"], traces.get(execution["rang"])
        attendus = {p["cle"]: p["verdict"] for p in (detail["chaines"].get(chaine) or {}).get("passages", [])}
        ecarts_du_rejeu, nombre = flux.ecarts_avec_le_detail(
            {"numero": rapport["numero"], "executions": [execution]}, {"executions": [trace] if trace else []},
            {execution["moteur"]: attendus}, budget, periode, decimales)
        ecarts += [f"flux de la chaîne {chaine}, {ecart}" for ecart in ecarts_du_rejeu]
        verifies += nombre
    return ecarts, verifies


def rapports_publies(protocole, etape5, racine=RESULTATS):
    """[(rapport, détail)] des répétitions complètes publiées, dans l'ordre de leur numéro."""
    mesure, dossier = protocole["mesure"], dossier_des_mesures(protocole, etape5, racine)
    publies = []
    for numero in range(1, protocole["repetitions"]["nombre"] + 1):
        rapport, detail = (dossier / nom for nom in _fichiers(mesure, numero))
        if rapport.exists() and json.loads(rapport.read_text()).get("complete"):
            if not detail.exists():
                raise Arret(f"{detail.name} manque : le rapport de la répétition {numero} ne peut pas être vérifié")
            publies.append((json.loads(rapport.read_text()), repetitions.lire_le_detail(detail)))
    return publies


def relire(protocole, etape5, etape11, racine=RESULTATS, chemin=PROTOCOLE):
    """Refait la synthèse à partir des rapports publiés, sans rien mesurer, après avoir vérifié que chaque chiffre se
    recalcule à partir du détail publié. Rend (synthèse, nombre de chiffres vérifiés)."""
    publies = rapports_publies(protocole, etape5, racine)
    if not publies:
        raise Arret("aucune répétition complète n'est mesurée : pas de synthèse")
    verifies = 0
    for rapport, detail in publies:
        ecarts, nombre = ecarts_avec_le_detail(protocole, etape5, etape11, rapport, detail)
        if ecarts:
            raise Arret("le détail publié ne redonne pas le rapport : " + "; ".join(ecarts[:5]))
        verifies += nombre
    resultat = synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies], chemin)
    (dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["synthese"]).write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
