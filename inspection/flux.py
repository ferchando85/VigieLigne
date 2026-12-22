"""De la livraison de l'image au résultat, les trois caméras ensemble : l'étape 11 du journal
(configs/latence_flux.toml).

Les étapes 5 et 10 ont mesuré la latence de la chaîne une image à la fois. Ici, le flux de l'inspection en direct est
rejoué : trois fils de caméra livrent leurs images à la cadence des caméras, et la chaîne les traite comme elles
arrivent. Pour chaque image traitée, trois durées : l'attente dans la file, le calcul, et le total, de la livraison au
résultat. La grille du protocole se lit sur le total.

  - mesurer : les répétitions du protocole. Pour chacune, l'état de la machine, puis les 8 combinaisons (un
    traitement, une arrivée) dans l'ordre tiré au sort et écrit dans le protocole, chacune dans un processus à elle.
    Une répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et refaite en entier.
  - synthese : les répétitions côte à côte et la grille de lecture. Une fonction pure : elle ne lit que les rapports
    des répétitions, et redonne le même fichier chaque fois.
  - relire : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse.

Ce module ne charge aucun modèle : le rejeu du flux, avec ses fils et ses modèles, est dans scripts/banc_flux.py.
Les modèles, les seuils et les verdicts hors ligne sont ceux que l'étape 10 a publiés : rien n'est exporté ici, et
aucun fichier des étapes 0, 5 et 10 n'est réécrit.
"""
import gzip
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import repetitions
from .chemins import EXECUTIONS, RACINE, RESULTATS, nom_appareil, versions
from .metriques import centile_95
from .quantification import MOTEURS, REFERENCE, sans_chemins, versions_moteur

PROTOCOLE = RACINE / "configs" / "latence_flux.toml"
COMMANDE = RACINE / "scripts" / "banc_flux.py"
CONDITIONS = ("aucune_image_perdue", "memes_verdicts", "avant_l_image_suivante", "budget_par_image")
TENU, SUIVI, NON_SUIVI, INCOMPLETE = "tenu", "suivi", "non_suivi", "incomplete"
DUREES = ("file", "calcul", "total")              # dans cet ordre dans le détail de chaque image
CHIFFRES = ("mediane", "p95", "max")
PUBLICATION_ETAPE_0 = "en_ligne.json"             # l'inspection en direct publiée à l'étape 0 : jamais réécrite
DELAI_D_UNE_EXECUTION_S = 900                     # un rejeu dure moins de 2 minutes : au-delà, il est compté en échec
Arret = repetitions.Arret


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 11, protocole de l'étape 5, protocole de l'étape 10) : le premier ne redéfinit rien de
    ce que fixent les deux autres."""
    import tomllib
    protocole, dossier = tomllib.loads(Path(chemin).read_text()), Path(chemin).parent
    return (protocole, tomllib.loads((dossier / protocole["etape_5"]["protocole"]).read_text()),
            tomllib.loads((dossier / protocole["etape_10"]["protocole"]).read_text()))


def combinaisons(protocole):
    """« traitement/arrivée », dans l'ordre des noms du protocole."""
    return [f"{t}/{a}" for t in protocole["traitements"]["noms"] for a in protocole["arrivees"]["noms"]]


def combinaison_lue(protocole):
    return f"{protocole['lecture']['traitement']}/{protocole['lecture']['arrivee']}"


def budget_ms(etape5):
    """Le budget de cadence de l'étape 5 : le temps par image pour servir les caméras en série."""
    return 1000 / (etape5["budget"]["cameras"] * etape5["budget"]["images_par_seconde"])


def periode_ms(protocole):
    """Le temps entre deux images de la même caméra."""
    return 1000 / protocole["flux"]["images_par_seconde"]


def decimales_de_la_grille(protocole):
    """0,1 ms -> 1 : le nombre de décimales auquel la grille lit une durée."""
    return max(0, -round(math.log10(protocole["lecture"]["precision_ms"])))


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : le journal et la file de révision de chaque rejeu, les essais."""
    return EXECUTIONS / "flux_cameras"


def meta(protocole, sous_commande, chemin=PROTOCOLE):
    from .registre import commit_actuel
    return {"protocole": Path(chemin).name, "protocole_sha256": hashlib.sha256(Path(chemin).read_bytes()).hexdigest(),
            "commande": f"{protocole['mesure']['commande']} {sous_commande}", "code": commit_actuel()}


# ------------------------------------------------------------------ ce que l'étape 10 a publié

def lire_l_etape_10(protocole, etape5, racine=RESULTATS):
    """Ce que cette étape relit de l'étape 10, pour les moteurs rejoués seulement : la fiche des modèles (leur
    empreinte), le seuil que chaque moteur a choisi sur la validation, et le verdict qu'il a rendu hors ligne pour
    chaque passage de test. Un fichier manquant arrête la mesure : rien n'est exporté ni réévalué ici."""
    e10 = protocole["etape_10"]
    dossier = Path(racine) / etape5["mesure"]["decoupage"] / e10["dossier"]
    for nom in (e10["modeles"], e10["seuils_et_verdicts"], e10["detail"]):
        if not (dossier / nom).exists():
            raise Arret(f"{nom} manque dans les mesures publiées de l'étape 10 : cette étape en relit les modèles, les "
                        "seuils et les verdicts")
    fiche = json.loads((dossier / e10["modeles"]).read_text())
    numero = e10["repetition_lue"]
    lue = next((r for r in json.loads((dossier / e10["seuils_et_verdicts"]).read_text())["repetitions"]
                if r["numero"] == numero), None)
    detail = next((r for r in repetitions.lire_le_detail(dossier / e10["detail"])["repetitions"]
                   if r["numero"] == numero), None)
    moteurs = sorted({protocole["traitements"][nom]["moteur"] for nom in protocole["traitements"]["noms"]})
    for moteur in moteurs:
        if moteur not in fiche["modeles"] or not lue or not detail or not (lue["variantes"].get(moteur) or {}).get("verdicts") \
                or not (detail["variantes"].get(moteur) or {}).get("passages"):
            raise Arret(f"l'étape 10 n'a pas publié le seuil et les verdicts de {moteur} à sa répétition {numero}")
    return {"fiche": {**fiche, "modeles": {moteur: fiche["modeles"][moteur] for moteur in moteurs}},
            "seuils": {moteur: lue["variantes"][moteur]["verdicts"]["seuil"] for moteur in moteurs},
            "verdicts": {moteur: {p["cle"]: p["verdict"] for p in detail["variantes"][moteur]["passages"]}
                         for moteur in moteurs}}


# ------------------------------------------------------------------ les chiffres d'une exécution

def resumer(valeurs):
    """Médiane, 95e centile et maximum d'une liste de durées en ms; None si la liste est vide."""
    if not valeurs:
        return None
    triees = sorted(valeurs)
    return {"mediane": round(float(statistics.median(triees)), 2), "p95": round(centile_95(triees), 2),
            "max": round(triees[-1], 2), "mesures": len(triees)}


def rangs_de_service(images):
    """Le rang de chaque image parmi celles du même instant, dans l'ordre où la chaîne les a traitées : 1 pour la
    première servie, 3 pour celle qui a attendu les deux autres."""
    servies, rangs = {}, []
    for image in images:
        servies[image[0]] = servies.get(image[0], 0) + 1
        rangs.append(servies[image[0]])
    return rangs


def chiffres_des_images(images, budget, periode, decimales=1):
    """Les chiffres d'une exécution qui se recalculent à partir du détail publié. `images` : une ligne par image
    traitée, dans l'ordre du traitement, [instant (le compteur commun aux caméras), rang de la caméra, attente dans
    la file, calcul, total], les durées en ms."""
    resultat = {f"{duree}_ms": resumer([image[2 + rang] for image in images]) for rang, duree in enumerate(DUREES)}
    par_rang = {}
    for image, rang in zip(images, rangs_de_service(images)):
        par_rang.setdefault(rang, []).append(image[4])
    resultat["total_par_rang_de_service"] = {str(rang): resumer(par_rang[rang]) for rang in sorted(par_rang)}
    # comptées à la précision de la grille : une image dont le total s'écrit comme le budget ne le dépasse pas
    resultat["images_sous_le_budget"] = sum(round(image[4], decimales) <= round(budget, decimales) for image in images)
    resultat["images_sous_la_periode"] = sum(round(image[4], decimales) <= round(periode, decimales) for image in images)
    return resultat


def accord_des_pieces(pieces, attendus):
    """Pièce par pièce : le flux rend-il le verdict que ce moteur rend hors ligne pour le même passage ? `pieces` :
    celles que la chaîne a rendues, avec leurs passages d'origine (« sources »); `attendus` : {clé: verdict}."""
    propres = [p for p in pieces if len(p["sources"]) == 1]
    vus = [p["sources"][0] for p in propres]
    differences = [{"cle": p["sources"][0], "dans_le_flux": p["verdict"], "hors_ligne": attendus.get(p["sources"][0])}
                   for p in propres if attendus.get(p["sources"][0]) != p["verdict"]]
    return {"passages": len(attendus), "pieces_rendues": len(pieces),
            "une_piece_par_passage": len(propres) == len(pieces) == len(attendus) and sorted(vus) == sorted(attendus),
            "memes_verdicts": len(propres) - len(differences), "differences": differences}


def chiffres_des_pieces(pieces, attendus):
    return {"pieces": accord_des_pieces(pieces, attendus),
            "alerte_apres_ms": resumer([p["alerte_apres_ms"] for p in pieces if p["alerte_apres_ms"] is not None]),
            "delai_verdict_ms": resumer([p["delai_verdict_ms"] for p in pieces])}


def conditions_d_une_execution(execution, budget, periode, decimales=1):
    """Les quatre conditions de la grille pour une exécution. Les durées se lisent à la précision de la grille : un
    95e centile qui s'écrit comme le budget ne le dépasse pas."""
    p95 = round(execution["total_ms"]["p95"], decimales) if execution.get("total_ms") else None
    pieces = execution["pieces"]
    return {"aucune_image_perdue": execution["images"]["ecartees_tampon_plein"] == 0,
            "memes_verdicts": bool(pieces["une_piece_par_passage"]) and pieces["memes_verdicts"] == pieces["passages"],
            "avant_l_image_suivante": p95 is not None and p95 <= round(periode, decimales),
            "budget_par_image": p95 is not None and p95 <= round(budget, decimales)}


def execution_du_rapport(brut, attendus, budget, periode, decimales=1):
    """Ce qu'un rejeu a relevé -> (ce que le rapport de la répétition en garde, son détail par image et par pièce)."""
    passages = list(brut["passages"])
    images = [[image[0], image[1], *(round(float(duree), 2) for duree in image[2:5])] for image in brut["par_image"]]
    pieces = [{cle: p[cle] for cle in ("sources", "verdict", "score", "alerte_apres_ms", "delai_verdict_ms")}
              for p in brut["pieces"]]
    execution = {cle: brut[cle] for cle in ("traitement", "arrivee", "moteur", "materiel", "seuil", "debut", "flux_s")}
    execution["images"] = brut["images"]
    execution.update(chiffres_des_images(images, budget, periode, decimales))
    detail = {"passages": passages, "images": images, "pieces": pieces}
    if brut.get("copies"):
        execution["copies"] = brut["copies"]
    if brut.get("lots"):
        detail["lots"] = brut["lots"]
        execution["lots"] = {"nombre": len(brut["lots"]), "taille_moyenne": round(sum(brut["lots"]) / len(brut["lots"]), 2)}
    if brut.get("decodage_apres_periodes"):
        execution["decodage_apres_periodes"] = brut["decodage_apres_periodes"]
    if brut.get("parts"):               # étape 19 du journal : le calcul part par part, une ligne par image traitée
        detail["parts"] = {"colonnes": list(brut["parts"]["colonnes"]),
                           "images": [[round(float(valeur), 2) for valeur in ligne] for ligne in brut["parts"]["images"]]}
    if brut.get("livraisons"):          # et, pour chaque image livrée, son décodage et le retard de sa livraison
        detail["livraisons"] = {"colonnes": ["instant", "camera", "decodage", "retard"],
                                "images": [[instant, camera, round(float(decodage), 2), round(float(retard), 2)]
                                           for instant, camera, decodage, retard in brut["livraisons"]]}
    execution.update(chiffres_des_pieces(pieces, {cle: attendus.get(cle) for cle in passages}))
    execution["conditions"] = conditions_d_une_execution(execution, budget, periode, decimales)
    return execution, detail


# ------------------------------------------------------------------ la lecture, fixée avant la mesure

def lecture(executions, prevues):
    """La grille du protocole pour une combinaison. `executions` : une par répétition complète. « tenu » : aucune
    image perdue, les mêmes verdicts et le budget par image, à chaque répétition. « suivi » : aucune image perdue,
    les mêmes verdicts et le résultat avant l'image suivante, à chaque répétition, mais pas le budget par image à
    chacune. « non suivi » : une de ces trois conditions manque à une répétition au moins. « incomplète » : moins de
    répétitions mesurées que le protocole n'en fixe; aucune des autres lectures n'est alors donnée."""
    mesurees = [e["conditions"] for e in executions if e.get("conditions")]
    if len(mesurees) < prevues:
        return INCOMPLETE
    if all(c["aucune_image_perdue"] and c["memes_verdicts"] and c["budget_par_image"] for c in mesurees):
        return TENU
    if all(c["aucune_image_perdue"] and c["memes_verdicts"] and c["avant_l_image_suivante"] for c in mesurees):
        return SUIVI
    return NON_SUIVI


def _etendue(releves):
    return {cle: {"min": min(r[cle] for r in releves), "max": max(r[cle] for r in releves)}
            for cle in releves[0] if cle != "fenetre_s"}


def _valeurs(executions, cle, chiffre):
    return [e[cle][chiffre] for e in executions if e.get(cle)]


def _plage_de_l_etape_10(synthese_10, moteur):
    """{chiffre: {min, max}} : la latence image par image d'un moteur, sur toutes les répétitions de l'étape 10."""
    plage = {}
    for chiffre in repetitions.CHIFFRES:
        valeurs = [v for etat in (repetitions.ORDINAIRE, repetitions.DEDIE)
                   for v in synthese_10["variantes"][moteur][chiffre].get(etat) or []]
        if valeurs:
            plage[chiffre] = {"min": min(valeurs), "max": max(valeurs)}
    return plage


def synthese(protocole, etape5, rapports, etape_0=None, etape_10=None, chemin=PROTOCOLE):
    """Les répétitions côte à côte et la grille de lecture. `rapports` : ceux des répétitions complètes, dans l'ordre.
    `etape_0` : l'inspection en direct publiée (en_ligne.json), pour la rappeler à côté sans la réécrire. `etape_10` :
    la synthèse publiée de l'étape 10, pour rappeler la latence image par image de chaque moteur. Rien ne dépend du
    moment où la synthèse est faite : relue, elle redonne le même fichier."""
    prevues, lue = protocole["repetitions"]["nombre"], combinaison_lue(protocole)
    resultat = {
        "meta": {"protocole": Path(chemin).name, "commande": f"{protocole['mesure']['commande']} relire",
                 "repetitions": {str(r["numero"]): {cle: r["meta"].get(cle) for cle in ("protocole_sha256", "date", "fin", "code")}
                                 for r in rapports}},
        "decoupage": etape5["mesure"]["decoupage"],
        "materiel": rapports[0]["materiel"] if rapports else None,
        "materiel_de_la_reference": rapports[0].get("materiel_de_la_reference") if rapports else None,
        "budget_ms_par_image": round(budget_ms(etape5), 1), "periode_ms": round(periode_ms(protocole), 1),
        "passages": protocole["flux"]["passages"],
        "repetitions_prevues": prevues, "repetitions_mesurees": len(rapports),
        "memes_modeles": len({json.dumps(r["modeles"], sort_keys=True) for r in rapports}) == 1,
        "etat_de_la_machine": _etendue([r["etat_de_la_machine"] for r in rapports]) if rapports else None,
        "combinaisons": {}}
    for combinaison in combinaisons(protocole):
        traitement, arrivee = combinaison.split("/")
        toutes = [e for r in rapports for e in r["executions"] if (e["traitement"], e["arrivee"]) == (traitement, arrivee)]
        mesurees = [e for e in toutes if e.get("conditions")]
        c = {"traitement": traitement, "arrivee": arrivee, "moteur": protocole["traitements"][traitement]["moteur"],
             "mesurees": len(mesurees), "echecs": len(toutes) - len(mesurees)}
        for duree in DUREES:
            c[duree] = {chiffre: _valeurs(mesurees, f"{duree}_ms", chiffre) for chiffre in CHIFFRES}
        rangs = sorted({rang for e in mesurees for rang in e["total_par_rang_de_service"]})
        c["total_par_rang_de_service"] = {rang: [e["total_par_rang_de_service"][rang]["mediane"] for e in mesurees
                                                 if rang in e["total_par_rang_de_service"]] for rang in rangs}
        c["images"] = {cle: [e["images"][cle] for e in mesurees]
                       for cle in ("livrees", "ecartees_tampon_plein", "livrees_en_retard", "traitees")}
        c["images_sous_le_budget"] = [e["images_sous_le_budget"] for e in mesurees]
        c["memes_verdicts"] = [e["pieces"]["memes_verdicts"] for e in mesurees]
        c["delai_verdict_ms"] = _valeurs(mesurees, "delai_verdict_ms", "mediane")
        c["conditions"] = {condition: sum(e["conditions"][condition] for e in mesurees) for condition in CONDITIONS}
        c["lecture"] = lecture(mesurees, prevues)
        resultat["combinaisons"][combinaison] = c
    resultat["lecture"] = {"traitement": protocole["lecture"]["traitement"], "arrivee": protocole["lecture"]["arrivee"],
                           "precision_ms": protocole["lecture"]["precision_ms"],
                           "etape": resultat["combinaisons"][lue]["lecture"]}
    if etape_0 and etape_0.get("latence_ms"):
        resultat["etape_0"] = {"fichier": PUBLICATION_ETAPE_0, "date": etape_0.get("date"), "appareil": etape_0.get("appareil"),
                               "moteur": etape_0.get("moteur"), "lot_max": etape_0["reglages"]["lot_max"],
                               "mediane": etape_0["latence_ms"]["mediane"], "p95": etape_0["latence_ms"]["p95"],
                               "images_ecartees": etape_0["images"]["ecartees_tampon_plein"],
                               "note": "la mesure publiée de l'inspection en direct, de la livraison au résultat : "
                                       "elle n'est pas réécrite"}
    if etape_10:
        resultat["etape_10"] = {
            "note": "la latence de chaque moteur une image à la fois, la plus petite et la plus grande valeur des "
                    "répétitions de l'étape 10 : elle n'est pas réécrite",
            "moteurs": {moteur: _plage_de_l_etape_10(etape_10, moteur)
                        for moteur in sorted({c["moteur"] for c in resultat["combinaisons"].values()})
                        if moteur in etape_10.get("variantes", {})}}
    return resultat


# ------------------------------------------------------------------ la mesure

def executer_dans_un_processus(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None,
                               tailles=None):
    """Un rejeu du flux, dans un processus à lui (scripts/banc_flux.py executer) : rend ce qu'il a relevé.
    `tailles` : (taille de l'étape 1, taille de l'étape 2), pour l'étape 12 du journal seulement; sans elles, le
    rejeu garde les tailles de l'étape 5, celles de toutes les mesures de l'étape 11."""
    sortie = Path(travail) / "execution.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.unlink(missing_ok=True)
    commande = [sys.executable, str(COMMANDE), "executer", "--traitement", traitement, "--arrivee", arrivee,
                "--etape1", str(modeles["etape1"]), "--etape2", str(modeles["etape2"]), "--seuil", repr(float(seuil)),
                "--sortie", str(sortie)] + (["--limite", str(limite)] if limite else [])
    if tailles:
        commande += ["--taille-etape1", str(tailles[0]), "--taille-etape2", str(tailles[1])]
    code = subprocess.run(commande, timeout=DELAI_D_UNE_EXECUTION_S).returncode
    if code != 0 or not sortie.exists():
        raise RuntimeError(f"le rejeu du flux a échoué (code {code})")
    return json.loads(sortie.read_text())


def ecrire_le_detail(chemin, numero, executions):
    with gzip.open(chemin, "wt", encoding="utf-8") as f:
        json.dump({"numero": numero,
                   "note": "pour chaque exécution : une ligne par image traitée, dans l'ordre du traitement, [instant "
                           "(le compteur commun aux caméras), rang de la caméra, attente dans la file, calcul, total], "
                           "les durées en ms; les passages rejoués, dans l'ordre; pour chaque pièce rendue, ses "
                           "passages d'origine, son verdict, son score et ses délais; pour un traitement par lots, la "
                           "taille de chaque lot, dans l'ordre",
                   "executions": executions}, f, ensure_ascii=False, separators=(",", ":"))


def _fichiers(mesure, numero):
    return tuple(mesure[cle].format(numero=numero) for cle in ("rapport", "detail"))


def _mettre_de_cote(dossier, mesure, numero):
    """Une répétition interrompue n'est pas effacée : son rapport et son détail sont renommés, et elle est refaite."""
    rang = 1
    while (dossier / mesure["rapport"].format(numero=f"{numero}_abandonnee_{rang}")).exists():
        rang += 1
    for ancien, nouveau in zip(_fichiers(mesure, numero), _fichiers(mesure, f"{numero}_abandonnee_{rang}")):
        if (dossier / ancien).exists():
            (dossier / ancien).rename(dossier / nouveau)
    return rang


def _ligne(execution):
    if execution.get("echec"):
        return f"échec ({execution['echec'][:80]})"
    t, i = execution["total_ms"], execution["images"]
    return (f"de la livraison au résultat {t['mediane']} ms à la médiane et {t['p95']} ms au 95e centile; "
            f"{i['ecartees_tampon_plein']} image(s) écartée(s) sur {i['livrees']}; "
            f"{execution['pieces']['memes_verdicts']} verdicts sur {execution['pieces']['passages']}")


def mesurer(protocole, etape5, racine=RESULTATS, limite=None, travail=None, dossier_poids=None,
            executer=executer_dans_un_processus, relever=repetitions.etat_de_la_machine,
            verifier=repetitions.verifier_les_modeles, chemin=PROTOCOLE, lire=None):
    """Les répétitions du protocole, dans l'ordre. Le rapport et le détail d'une répétition sont réécrits après chaque
    exécution. Une répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et refaite en
    entier. Avec `limite`, c'est un essai : la première répétition, sur ce nombre de passages, écrite hors des mesures
    publiées. Rend les rapports des répétitions mesurées dans cet appel. `lire` : pour une étape qui ajoute ses
    propres fichiers de modèles (l'étape 16 du journal), la fonction qui rend la fiche, les seuils et les verdicts
    hors ligne de chaque moteur; sans elle, ceux que l'étape 10 a publiés."""
    mesure = protocole["mesure"]
    publie = dossier_des_mesures(protocole, etape5, racine)
    travail = Path(travail) if travail else dossier_de_travail()
    etape10 = (lire or lire_l_etape_10)(protocole, etape5, racine)
    dossier = travail / "essai" if limite else publie
    budget, periode, decimales = budget_ms(etape5), periode_ms(protocole), decimales_de_la_grille(protocole)
    moteur_coreml = etape5["moteur"]["nom"]
    faits = []
    for numero in range(1, (1 if limite else protocole["repetitions"]["nombre"]) + 1):
        sortie, sortie_detail = (dossier / nom for nom in _fichiers(mesure, numero))
        if sortie.exists() and not limite:
            if json.loads(sortie.read_text()).get("complete"):
                print(f"répétition {numero} : déjà mesurée ({sortie.name}), elle n'est pas refaite", flush=True)
                continue
            rang = _mettre_de_cote(dossier, mesure, numero)
            print(f"répétition {numero} interrompue : mise de côté sous le numéro {rang}, elle est refaite en entier",
                  flush=True)
        chemins = verifier(etape10["fiche"], etape5, dossier_poids)          # avant chaque répétition
        dossier.mkdir(parents=True, exist_ok=True)
        debut = time.time()
        rapport = {"meta": {**meta(protocole, "mesurer", chemin), "date": time.strftime("%Y-%m-%d %H:%M")},
                   "numero": numero, "decoupage": etape5["mesure"]["decoupage"],
                   "materiel": nom_appareil("cpu", MOTEURS[moteur_coreml].get("unites")),
                   "materiel_de_la_reference": nom_appareil(etape5["reference"]["appareil"]),
                   "versions": dict(versions(), **versions_moteur(moteur_coreml),
                                    psutil=repetitions._version("psutil")),
                   "modeles": {moteur: {etape: modele["sha256"] for etape, modele in etapes.items()}
                               for moteur, etapes in etape10["fiche"]["modeles"].items()},
                   "budget_ms_par_image": round(budget, 1), "periode_ms": round(periode, 1),
                   "etat": protocole["etat_de_la_machine"]["etat"],
                   "etat_de_la_machine": relever(protocole["etat_de_la_machine"]["fenetre_s"]),
                   "ordre": list(protocole["ordre"]["repetitions"][numero - 1]), "executions": [], "complete": False}
        if all(protocole["traitements"][c.split("/")[0]]["moteur"] != REFERENCE for c in rapport["ordre"]):
            del rapport["materiel_de_la_reference"]      # aucun traitement de cette mesure ne tourne avec ces poids
        if limite:
            rapport["limite_passages"] = limite          # essai : pas une mesure à publier
        details = []
        for rang, combinaison in enumerate(rapport["ordre"], 1):
            traitement, arrivee = combinaison.split("/")
            moteur = protocole["traitements"][traitement]["moteur"]
            try:
                brut = executer(protocole, etape5, traitement, arrivee, chemins[moteur], etape10["seuils"][moteur],
                                travail, limite)
                execution, detail = execution_du_rapport(brut, etape10["verdicts"][moteur], budget, periode, decimales)
            except Exception as erreur:  # noqa: BLE001  (un traitement qui échoue ne doit pas faire perdre les autres)
                execution = {"traitement": traitement, "arrivee": arrivee, "moteur": moteur,
                             "echec": sans_chemins(f"{type(erreur).__name__}: {erreur}")[:500]}
                detail = None
            rapport["executions"].append({"rang": rang, **execution})
            details.append({"rang": rang, "traitement": traitement, "arrivee": arrivee, **(detail or {"echec": True})})
            sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
            ecrire_le_detail(sortie_detail, numero, details)
            print(f"répétition {numero}, {rang}/{len(rapport['ordre'])}, {combinaison} : {_ligne(execution)}", flush=True)
        rapport["meta"]["fin"], rapport["meta"]["duree_s"] = time.strftime("%Y-%m-%d %H:%M"), round(time.time() - debut, 1)
        rapport["complete"] = True
        sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
        print(f"-> {sortie}\n-> {sortie_detail}", flush=True)
        faits.append(rapport)
    return faits


# ------------------------------------------------------------------ relire ce qui est publié

def ecarts_avec_le_detail(rapport, detail, attendus, budget, periode, decimales=1):
    """Chaque chiffre d'un rapport de répétition, recalculé à partir du détail publié : les durées, les comptes
    d'images, l'accord des verdicts et les quatre conditions. Rend (ce qui ne se retrouve pas, nombre de chiffres
    vérifiés). `attendus` : {moteur: {clé: verdict hors ligne}}."""
    ecarts, verifies = [], 0
    par_rang = {d["rang"]: d for d in detail["executions"]}
    for execution in rapport["executions"]:
        if execution.get("echec"):
            continue
        ou = f"répétition {rapport['numero']}, {execution['traitement']}/{execution['arrivee']}"
        publie = par_rang.get(execution["rang"])
        if not publie or "images" not in publie:
            ecarts.append(f"{ou} : détail absent")
            continue
        hors_ligne = attendus[execution["moteur"]]
        recalcule = {**chiffres_des_images(publie["images"], budget, periode, decimales),
                     **chiffres_des_pieces(publie["pieces"], {cle: hors_ligne.get(cle) for cle in publie["passages"]})}
        recalcule["conditions"] = conditions_d_une_execution({**recalcule, "images": execution["images"]}, budget,
                                                             periode, decimales)
        if publie.get("lots"):
            recalcule["lots"] = {"nombre": len(publie["lots"]),
                                 "taille_moyenne": round(sum(publie["lots"]) / len(publie["lots"]), 2)}
        if execution["images"]["traitees"] != len(publie["images"]):
            ecarts.append(f"{ou} : {execution['images']['traitees']} images traitées dans le rapport, "
                          f"{len(publie['images'])} dans le détail")
        for cle, attendu in recalcule.items():
            verifies += _compter(attendu)
            if execution.get(cle) != attendu:
                ecarts.append(f"{ou}, {cle} : {execution.get(cle)} dans le rapport, {attendu} recalculé")
    return ecarts, verifies


def _compter(valeur):
    """Nombre de chiffres dans une valeur recalculée (un dictionnaire en porte plusieurs)."""
    if isinstance(valeur, dict):
        return sum(_compter(v) for v in valeur.values())
    return 0 if valeur is None or isinstance(valeur, list) else 1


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


def relire(protocole, etape5, etape10, racine=RESULTATS, chemin=PROTOCOLE):
    """Refait la synthèse à partir des rapports publiés, sans rien mesurer, après avoir vérifié que chaque chiffre se
    recalcule à partir du détail publié. Rend (synthèse, nombre de chiffres vérifiés)."""
    publies = rapports_publies(protocole, etape5, racine)
    if not publies:
        raise Arret("aucune répétition complète n'est mesurée : pas de synthèse")
    budget, periode, decimales = budget_ms(etape5), periode_ms(protocole), decimales_de_la_grille(protocole)
    attendus, verifies = lire_l_etape_10(protocole, etape5, racine)["verdicts"], 0
    for rapport, detail in publies:
        ecarts, nombre = ecarts_avec_le_detail(rapport, detail, attendus, budget, periode, decimales)
        if ecarts:
            raise Arret("le détail publié ne redonne pas le rapport : " + "; ".join(ecarts[:5]))
        verifies += nombre
    decoupage = Path(racine) / etape5["mesure"]["decoupage"]
    etape_0 = decoupage / PUBLICATION_ETAPE_0
    synthese_10 = decoupage / protocole["etape_10"]["dossier"] / etape10["mesure"]["synthese"]
    resultat = synthese(protocole, etape5, [rapport for rapport, _ in publies],
                        json.loads(etape_0.read_text()) if etape_0.exists() else None,
                        json.loads(synthese_10.read_text()) if synthese_10.exists() else None, chemin)
    (dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["synthese"]).write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
