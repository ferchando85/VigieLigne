"""La chaîne à 320 px dans les plis : l'étape 13 du journal (configs/moins_de_pixels_plis.toml).

À l'étape 12, la chaîne dont les deux étapes passent à 320 px est la plus rapide, mais ses verdicts changent sur le
test : elle n'y a pas été adoptée. Ici, elle est jugée ailleurs que sur ce test, dans les 4 plis officiels, par les
modèles de chaque pli : trois chaînes de l'étape 12 y passent, la référence à 640 px, la chaîne lue à 320 px, et
celle que la grille de l'étape 12 lisait, montrée à côté. Rien d'autre ne change : ni le moteur, ni le recadrage.

  - exporter_les_modeles : une fois, les deux étapes de chaque pli aux deux tailles, avec la fonction d'export de
    l'étape 5; la fiche porte l'empreinte des poids de chaque pli et celle de chaque modèle exporté.
  - mesurer : dans chaque pli, chaque chaîne passe une fois sur la validation puis sur le test, dans un processus à
    elle, avec la commande d'inférence du banc; ses détections brutes sont copiées dans les mesures publiées.
  - juger_les_plis : les verdicts, les comptes et la grille de lecture. Une fonction pure : elle ne lit que les
    détections brutes publiées et les verdicts que les plis ont publiés à l'étape 0, et redonne le même résultat
    chaque fois.
  - relire : refait ce jugement à partir des détections brutes publiées et le compare au rapport publié.

Ce module ne charge aucun modèle : l'inférence est celle du banc (scripts/inferer_passages.py), à qui seules les
deux tailles sont données. Aucune durée n'est lue. Aucun fichier des plis de l'étape 0 ni de l'étape 12 n'est
réécrit : tout s'écrit dans resultats/moins_de_pixels_plis/.
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import pixels, repetitions
from .chaine import VERSIONS
from .chemins import EXECUTIONS, POIDS, RACINE, RESULTATS, nom_appareil, versions
from .passage import NOK, OK
from .quantification import (MOTEURS, commande_de_la_chaine, exporter, forme_fixe, octets, passages_du_bilan,
                             sans_chemins, tailles_des_passages, unites_de_calcul, versions_moteur)

PROTOCOLE = RACINE / "configs" / "moins_de_pixels_plis.toml"
ETAPES = pixels.ETAPES
INCOMPLETE, NON_CONFIRMEE, CONFIRMEE = "incomplete", "non_confirmee", "confirmee"
PERDUES = ("defectueuses_perdues", "conformes_perdues")           # ce que la grille de lecture compte
A_COTE = ("defectueuses_gagnees", "conformes_retablies")          # ce qui bouge dans l'autre sens : rapporté
SANS_BRUT = "les détections brutes de cette chaîne manquent"
Arret = repetitions.Arret


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 13, puis ceux des étapes 12 et 5) : le premier ne redéfinit rien de ce que fixent les
    deux autres."""
    import tomllib
    protocole, dossier = tomllib.loads(Path(chemin).read_text()), Path(chemin).parent
    etape12 = tomllib.loads((dossier / protocole["etape_12"]["protocole"]).read_text())
    return protocole, etape12, tomllib.loads((dossier / etape12["etape_5"]["protocole"]).read_text())


def chaines_comparees(protocole):
    """Les chaînes qui se comparent à la référence : celle que la grille lit, puis celles qui sont montrées à côté."""
    return [protocole["chaines"]["lue"], *protocole["chaines"]["a_cote"]]


def tailles_des_modeles(protocole):
    """Les tailles auxquelles les deux étapes sont exportées, de la plus grande à la plus petite."""
    return sorted({taille for chaine in protocole["chaines"]["ordre"] for taille in pixels.tailles(chaine)}, reverse=True)


def dossier_des_mesures(protocole, racine=RESULTATS):
    return Path(racine) / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : ce que la commande d'inférence écrit, et les essais."""
    return EXECUTIONS / "moins_de_pixels_plis"


def fichier_brut(protocole, dossier, pli, partition, chaine):
    return Path(dossier) / protocole["mesure"]["brut"].format(pli=pli, partition=partition, chaine=chaine)


def _echec(erreur):
    return sans_chemins(f"{type(erreur).__name__}: {erreur}")[:500]


# ------------------------------------------------------------------ les modèles : quatre exports par pli

def poids_des_plis(protocole, etape5, dossier_poids=None):
    """{pli: {étape: fichier des poids PyTorch}}. Les poids des plis ne sont pas publiés : il n'y a pas d'empreinte
    à laquelle les comparer, seulement des fichiers qui doivent être là. Un fichier absent arrête tout."""
    racine, chemins = Path(dossier_poids) if dossier_poids else POIDS, {}
    for pli in protocole["plis"]["noms"]:
        chemins[pli] = {etape: racine / pli / etape5["poids"][etape] for etape in ETAPES}
        for chemin in chemins[pli].values():
            if not chemin.exists():
                raise Arret(f"les poids {chemin.name} du pli {pli} manquent dans le dossier des poids")
    return chemins


def exporter_les_modeles(protocole, etape12, etape5, racine=RESULTATS, dossier_poids=None):
    """Exporte une fois les deux étapes de chaque pli aux deux tailles, avec la fonction et les réglages de l'étape
    5 et les formes de l'étape 12, dans un dossier à elles, à côté des poids du pli; écrit la fiche des modèles
    (l'empreinte des poids et celle de chaque modèle) et la rend. Si la fiche existe, rien n'est refait : une mesure
    déjà faite ne porterait plus sur les mêmes fichiers."""
    sortie = dossier_des_mesures(protocole, racine) / protocole["mesure"]["modeles"]
    if sortie.exists():
        raise Arret(f"les modèles de cette étape sont déjà exportés ({sortie.name} existe) : rien n'est refait")
    moteur, precision = etape5["moteur"], etape12["etape_5"]["variante"]
    regles, prevues = MOTEURS[moteur["nom"]], pixels.formes(etape12)
    poids = poids_des_plis(protocole, etape5, dossier_poids)                 # les 8 fichiers, avant le premier export
    fiche = {"meta": {**pixels.meta(protocole, "exporter", PROTOCOLE), "date": time.strftime("%Y-%m-%d %H:%M")},
             "materiel": nom_appareil("cpu", regles.get("unites")),
             "versions": dict(versions(), **versions_moteur(moteur["nom"])),
             "variante": pixels.variante(etape12, etape5), "quantification": regles.get(precision), "plis": {}}
    for pli, chemins in poids.items():
        cameras = tailles_des_passages(pli)
        dossier = chemins["etape1"].parent / protocole["plis"]["dossier_des_modeles"]
        dossier.mkdir(parents=True, exist_ok=True)
        modeles = {}
        for taille in tailles_des_modeles(protocole):
            try:
                calculee = forme_fixe(cameras, taille)
            except ValueError as erreur:
                raise Arret(str(erreur)) from erreur
            if calculee != prevues[taille]["etape1"]:
                raise Arret(f"à {taille} px, les images des caméras du pli {pli} mènent à la forme {list(calculee)}, et "
                            f"le protocole de l'étape 12 écrit {list(prevues[taille]['etape1'])}")
            modeles[str(taille)] = {}
            for etape in ETAPES:
                modele = dossier / f"{chemins[etape].stem}_{precision}_{taille}{regles['extension']}"
                if modele.exists():
                    raise Arret(f"{modele.name} existe déjà dans le dossier des modèles du pli {pli}, sans sa fiche : "
                                "le déplacer avant d'exporter, rien n'est remplacé ici")
                duree = exporter(chemins[etape], moteur["nom"], precision, prevues[taille][etape], None, 0.5, modele, "cpu")
                modeles[str(taille)][etape] = {
                    "fichier": modele.name, "sha256": repetitions.empreinte(modele),
                    "taille_mo": round(octets(modele) / 1e6, 1), "export_s": duree,
                    "unites_de_calcul": unites_de_calcul(modele),
                    "dossier": f"poids/{pli}/{protocole['plis']['dossier_des_modeles']}",
                    "forme": list(prevues[taille][etape])}
                print(f"{pli}, {etape} à {taille} px : {modele.name}, {list(prevues[taille][etape])}, {duree} s", flush=True)
        fiche["plis"][pli] = {
            "images_des_cameras": sorted(list(t) for t in cameras),
            "poids": {etape: {"fichier": chemins[etape].name, "sha256": repetitions.empreinte(chemins[etape]),
                              "note": "poids non publiés, restés sur la machine de mesure depuis l'entraînement du pli"}
                      for etape in ETAPES},
            "modeles": modeles}
    fiche["versions"].update(versions_moteur(moteur["nom"]))
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(fiche, indent=1, ensure_ascii=False))
    print(f"-> {sortie}")
    return fiche


def verifier_les_modeles(fiche, protocole, etape5, dossier_poids=None):
    """Les poids et les modèles sur le disque sont ceux de la fiche; rend {pli: {taille: {étape: chemin}}}. Un
    fichier manquant ou changé arrête la mesure : elle ne porterait plus sur les mêmes modèles."""
    poids, chemins = poids_des_plis(protocole, etape5, dossier_poids), {}
    for pli in protocole["plis"]["noms"]:
        if pli not in fiche["plis"]:
            raise Arret(f"la fiche des modèles ne dit rien du pli {pli}")
        for etape, publie in fiche["plis"][pli]["poids"].items():
            if repetitions.empreinte(poids[pli][etape]) != publie["sha256"]:
                raise Arret(f"les poids {publie['fichier']} du pli {pli} ne sont plus ceux de la fiche (empreinte différente)")
        chemins[pli] = {}
        for taille, etapes in fiche["plis"][pli]["modeles"].items():
            chemins[pli][taille] = {}
            for etape, modele in etapes.items():
                chemin = poids[pli][etape].parent / Path(modele["dossier"]).name / modele["fichier"]
                if not chemin.exists():
                    raise Arret(f"{modele['fichier']} manque pour le pli {pli} : les modèles de la fiche ne sont plus tous là")
                if repetitions.empreinte(chemin) != modele["sha256"]:
                    raise Arret(f"{modele['fichier']} du pli {pli} n'est plus le fichier de la fiche (empreinte différente)")
                chemins[pli][taille][etape] = chemin
    return chemins


# ------------------------------------------------------------------ une chaîne dans un pli

def mesurer_une_chaine(pli, chaine, modeles, racine_brut, limite=None):
    """Une chaîne, dans un processus à elle, avec la commande d'inférence du banc : la validation du pli puis son
    test. Les détections brutes s'écrivent sous `racine_brut`, comme le banc les range."""
    taille1, taille2 = pixels.tailles(chaine)
    # Core ML choisit lui-même ses unités de calcul : comme aux étapes 5, 10 et 12, l'appareil demandé est le processeur
    commande = commande_de_la_chaine(pli, modeles, taille1, taille2, f"_{chaine}", "cpu", limite)
    code = subprocess.run(commande, env={**os.environ, "VIGIELIGNE_RESULTATS": str(racine_brut)}).returncode
    if code != 0:
        raise RuntimeError(f"l'inférence des passages a échoué (code {code})")


def publier_le_brut(protocole, racine_brut, dossier, pli, chaine):
    """Copie dans le dossier des mesures les détections brutes d'une chaîne dans un pli, validation et test."""
    for partition in protocole["plis"]["partitions"]:
        source = Path(racine_brut) / pli / "brut" / f"{partition}_{chaine}.json.gz"
        if not source.exists():
            raise RuntimeError(f"la commande d'inférence n'a pas écrit les détections de la partition {partition}")
        cible = fichier_brut(protocole, dossier, pli, partition, chaine)
        cible.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, cible)


def lire_le_brut(protocole, dossier, pli, chaine):
    """(validation, test) : les détections brutes d'une chaîne dans un pli, ou None si un fichier manque."""
    import gzip
    lus = []
    for partition in protocole["plis"]["partitions"]:
        fichier = fichier_brut(protocole, dossier, pli, partition, chaine)
        if not fichier.exists():
            return None
        with gzip.open(fichier, "rt", encoding="utf-8") as f:
            lus.append(json.load(f))
    return tuple(lus)


# ------------------------------------------------------------------ le jugement : une fonction des détections brutes

def _arrondi(x):
    return None if x is None else round(float(x), 4)


def _passages(bilan, verite):
    return [{"cle": p["cle"], "verite": verite[p["cle"]], "verdict": p["verdict"], "score": _arrondi(p["score"])}
            for p in sorted(passages_du_bilan(bilan), key=lambda p: p["cle"])]


def comparer(avant, apres, vues_test):
    """Un pli, passage par passage, entre la référence (`avant`) et une autre chaîne (`apres`), toutes deux avec le
    seuil qu'elles ont choisi sur la validation du pli. Une pièce défectueuse est perdue si la référence
    l'intercepte (verdict autre que OK) et que l'autre chaîne l'accepte; une pièce conforme est perdue si la
    référence l'accepte et que l'autre chaîne ne l'accepte plus. Les pièces gagnées et rétablies vont dans l'autre
    sens. Chaque passage cité porte son score avec les deux chaînes et son écart au seuil de chacune."""
    from .evaluation import verite_passages
    verite, infos = verite_passages(vues_test), {}
    for vue in vues_test:
        info = infos.setdefault(vue["cle"], {"condition": vue["condition"], "types_defaut": set()})
        info["types_defaut"].update(vue["types_defaut"])
    seuils = {"reference": avant["seuil"]["seuil"], "chaine": apres["seuil"]["seuil"]}
    listes, identiques = {nom: [] for nom in (*PERDUES, *A_COTE)}, 0
    for cle in sorted(verite):
        rendus = {"reference": avant["verdicts_test"][cle], "chaine": apres["verdicts_test"][cle]}
        a, b = rendus["reference"]["verdict"], rendus["chaine"]["verdict"]
        identiques += a == b
        if verite[cle] == NOK:
            nom = ("defectueuses_perdues" if a != OK and b == OK else
                   "defectueuses_gagnees" if a == OK and b != OK else None)
        else:
            nom = ("conformes_perdues" if a == OK and b != OK else
                   "conformes_retablies" if a != OK and b == OK else None)
        if nom:
            ligne = {"cle": cle, "condition": infos[cle]["condition"], "types_defaut": sorted(infos[cle]["types_defaut"])}
            for qui, rendu in rendus.items():
                score = rendu["score"]
                ligne[qui] = {"verdict": rendu["verdict"], "score": _arrondi(score),
                              "ecart_au_seuil": None if score is None else _arrondi(score - seuils[qui])}
            listes[nom].append(ligne)
    return {"passages": len(verite), "verdicts_identiques": identiques, **listes}


def accord_avec_le_pli_publie(protocole, pli, bilan, racine_publiee=RESULTATS):
    """La référence de cette étape (Core ML) face aux verdicts que le pli a publiés à l'étape 0 (PyTorch), passage
    par passage. Rapporté à côté : un écart ne change pas la lecture. None si le pli n'a rien publié."""
    fichier = Path(racine_publiee) / pli / protocole["plis"]["evaluation_publiee"]
    if not fichier.exists():
        return None
    publie = json.loads(fichier.read_text())
    attendus = {p["cle"]: p for p in publie["passages_test"]}
    communs = [(attendus[p["cle"]], p) for p in sorted(passages_du_bilan(bilan), key=lambda p: p["cle"])
               if p["cle"] in attendus]
    return {"passages": len(communs), "verdicts_identiques": sum(a["verdict"] == b["verdict"] for a, b in communs),
            "seuil_publie": _arrondi(publie["seuil"]["seuil"]), "seuil": _arrondi(bilan["seuil"]["seuil"]),
            "differents": [{"cle": b["cle"], "publie": {"verdict": a["verdict"], "score": _arrondi(a["score"])},
                            "reference": {"verdict": b["verdict"], "score": _arrondi(b["score"])}}
                           for a, b in communs if a["verdict"] != b["verdict"]]}


def juger_un_pli(protocole, etape12, pli, dossier, racine_publiee=RESULTATS, echecs=None):
    """Un pli : pour chaque chaîne, le seuil qu'elle choisit sur la validation, ses verdicts pour les passages de
    test et ce que fait son étape 1; puis chaque chaîne comparée à la référence, avec la version 1 de la chaîne (la
    grille) et relue avec la règle de la version nommée par le protocole (à côté). Une chaîne dont les détections
    manquent, ou qui ne peut pas choisir de seuil, est notée avec son échec et ne se compare à rien."""
    from .evaluation import evaluer, resume_court, verite_passages
    chaines, version = protocole["chaines"], protocole["a_cote"]["version_de_la_chaine"]
    reference, cle_version = chaines["reference"], f"version_{version}"
    resultats, bilans, relus, vues = {}, {}, {}, {}
    for chaine in chaines["ordre"]:
        commun = {"tailles": dict(zip(ETAPES, pixels.tailles(chaine)))}
        brut = lire_le_brut(protocole, dossier, pli, chaine)
        if brut is None:
            resultats[chaine] = {**commun, "echec": (echecs or {}).get((pli, chaine)) or SANS_BRUT}
            continue
        val, test = brut
        try:
            bilan, relu = evaluer(val["vues"], test["vues"]), evaluer(val["vues"], test["vues"], **VERSIONS[version])
        except Exception as erreur:  # noqa: BLE001  (une chaîne sans seuil ne doit pas faire perdre les autres)
            resultats[chaine] = {**commun, "echec": _echec(erreur)}
            continue
        bilans[chaine], relus[chaine], vues[chaine] = bilan, relu, test["vues"]
        verite = verite_passages(test["vues"])
        passages = _passages(bilan, verite)
        resultats[chaine] = {
            **commun, "verdicts": resume_court(bilan), "passages_sha256": repetitions.empreinte_des_passages(passages),
            "etape1": pixels.localisation(pixels.iou_de_l_etape1(test["vues"]), etape12["localisation"]["iou_min"]),
            cle_version: resume_court(relu), "passages": passages}
    pli_juge = {"chaines": resultats, "comparaisons": {}, f"comparaisons_{cle_version}": {},
                "reference_et_pli_publie": None}
    if reference in bilans:
        pli_juge["passages_de_test"] = len(resultats[reference]["passages"])
        pli_juge["reference_et_pli_publie"] = accord_avec_le_pli_publie(protocole, pli, bilans[reference], racine_publiee)
        for chaine in chaines_comparees(protocole):
            if chaine in bilans:
                pli_juge["comparaisons"][chaine] = comparer(bilans[reference], bilans[chaine], vues[reference])
                pli_juge[f"comparaisons_{cle_version}"][chaine] = comparer(relus[reference], relus[chaine], vues[reference])
    return pli_juge


def faire_le_bilan(protocole, plis, chaine, comparaisons="comparaisons", verdicts="verdicts"):
    """Les plis réunis, pour une chaîne face à la référence : ce que la grille de lecture regarde, puis ce qui est
    rapporté à côté. Seuls comptent les plis où les deux chaînes ont rendu leurs verdicts."""
    reference = protocole["chaines"]["reference"]
    juges = [p for p in plis.values() if chaine in p[comparaisons]]

    def total(qui, champ):
        return sum(p["chaines"][qui][verdicts][champ] for p in juges)

    def interceptees(qui):
        return total(qui, "nok") - total(qui, "nok_acceptees")
    return {"plis": len(juges), "passages": sum(p[comparaisons][chaine]["passages"] for p in juges),
            "verdicts_identiques": sum(p[comparaisons][chaine]["verdicts_identiques"] for p in juges),
            "defectueuses_jugees": total(reference, "nok"),
            "defectueuses_interceptees_reference": interceptees(reference), "defectueuses_interceptees": interceptees(chaine),
            "conformes": total(reference, "ok"), "conformes_acceptees_reference": total(reference, "ok_acceptees"),
            "conformes_acceptees": total(chaine, "ok_acceptees"),
            **{nom: sum(len(p[comparaisons][chaine][nom]) for p in juges) for nom in (*PERDUES, *A_COTE)}}


def lecture_de_l_etape(protocole, plis):
    """La grille du protocole, sur les plis réunis. « incomplète » : un pli manque, ou une des deux chaînes comparées
    n'y a pas rendu ses verdicts pour tous ses passages de test; aucune autre lecture n'est alors donnée. « non
    confirmée » : au moins une pièce perdue, défectueuse ou conforme, dans un pli au moins. « confirmée » : aucune."""
    lue, noms = protocole["chaines"]["lue"], protocole["plis"]["noms"]
    attendus = dict(zip(noms, protocole["plis"]["passages_de_test"]))
    if any(pli not in plis or lue not in plis[pli]["comparaisons"]
           or plis[pli]["comparaisons"][lue]["passages"] != attendus[pli] for pli in noms):
        return INCOMPLETE
    perdues = sum(len(plis[pli]["comparaisons"][lue][nom]) for pli in noms for nom in PERDUES)
    return NON_CONFIRMEE if perdues else CONFIRMEE


def juger_les_plis(protocole, etape12, dossier, racine_publiee=RESULTATS, echecs=None):
    """Ce que le rapport dit des plis : chacun jugé, puis les bilans des plis réunis et la lecture de l'étape."""
    chaines, cle_version = protocole["chaines"], f"version_{protocole['a_cote']['version_de_la_chaine']}"
    plis = {pli: juger_un_pli(protocole, etape12, pli, dossier, racine_publiee, echecs) for pli in protocole["plis"]["noms"]}
    compares = chaines_comparees(protocole)
    return {"chaines": {"reference": chaines["reference"], "lue": chaines["lue"], "a_cote": list(chaines["a_cote"])},
            "plis": plis,
            "bilan": {chaine: faire_le_bilan(protocole, plis, chaine) for chaine in compares},
            f"bilan_{cle_version}": {chaine: faire_le_bilan(protocole, plis, chaine, f"comparaisons_{cle_version}", cle_version)
                                     for chaine in compares},
            "lecture": {"chaine": chaines["lue"], "reference": chaines["reference"],
                        "etape": lecture_de_l_etape(protocole, plis)}}


# ------------------------------------------------------------------ la mesure

def _ligne_d_un_pli(pli_juge, chaine):
    resultat = pli_juge["chaines"][chaine]
    if "echec" in resultat:
        return f"échec ({resultat['echec'][:80]})"
    v = resultat["verdicts"]
    return (f"seuil {v['seuil']}; {v['nok'] - v['nok_acceptees']} défectueuses interceptées sur {v['nok']}, "
            f"{v['ok_acceptees']} conformes acceptées sur {v['ok']}")


def _mettre_de_cote(chemin, travail, nom):
    """Rien n'est effacé : ce qu'une mesure interrompue a laissé est déplacé dans le dossier de travail."""
    rang = 1
    while (travail / f"{nom}_{rang}").exists():
        rang += 1
    travail.mkdir(parents=True, exist_ok=True)
    shutil.move(str(chemin), str(travail / f"{nom}_{rang}"))
    return rang


def mesurer(protocole, etape12, etape5, racine=RESULTATS, limite=None, travail=None, dossier_poids=None,
            mesurer_chaine=mesurer_une_chaine, verifier=verifier_les_modeles, chemin=PROTOCOLE, racine_publiee=RESULTATS):
    """La mesure du protocole : dans chaque pli, chaque chaîne une fois, dans l'ordre écrit. Elle n'est faite qu'une
    fois : si le rapport existe, rien n'est refait. Une mesure interrompue avant son rapport est refaite en entier,
    et ce qui en était écrit est mis de côté. Une chaîne qui échoue est notée avec son échec, les autres passent
    quand même. Avec `limite`, c'est un essai : ce nombre de vues par partition, écrit hors des mesures publiées.
    Rend le rapport."""
    mesure, publie = protocole["mesure"], dossier_des_mesures(protocole, racine)
    travail = Path(travail) if travail else dossier_de_travail()
    fiche_des_modeles = publie / mesure["modeles"]
    if not fiche_des_modeles.exists():
        raise Arret("les modèles de cette étape ne sont pas encore exportés : lancer d'abord la sous-commande « exporter »")
    fiche = json.loads(fiche_des_modeles.read_text())
    dossier = travail / "essai" if limite else publie
    sortie = dossier / mesure["rapport"]
    if sortie.exists() and not limite:
        raise Arret(f"la mesure est déjà faite ({sortie.name} existe) : rien n'est refait")
    racine_brut = dossier / "banc" if limite else travail / "banc"
    ancien_brut = dossier / Path(mesure["brut"]).parts[0]
    for reste, nom in ((racine_brut, "banc_abandonne"), (ancien_brut, "brut_abandonne")):
        if reste.exists():                       # les détections d'une mesure interrompue ne se mêlent pas à celle-ci
            rang = _mettre_de_cote(reste, travail / "mis_de_cote", nom)
            print(f"mesure interrompue ou essai précédent : {reste.name} mis de côté sous le numéro {rang}", flush=True)
    chemins = verifier(fiche, protocole, etape5, dossier_poids)
    dossier.mkdir(parents=True, exist_ok=True)
    moteur, ordre, debut, echecs = etape5["moteur"]["nom"], protocole["chaines"]["ordre"], time.time(), {}
    rapport = {"meta": {**pixels.meta(protocole, "mesurer", chemin), "date": time.strftime("%Y-%m-%d %H:%M")},
               "materiel": nom_appareil("cpu", MOTEURS[moteur].get("unites")),
               "versions": dict(versions(), **versions_moteur(moteur)), "variante": pixels.variante(etape12, etape5),
               "modeles": {pli: {taille: {etape: modele["sha256"] for etape, modele in etapes.items()}
                                 for taille, etapes in fiche["plis"][pli]["modeles"].items()}
                           for pli in protocole["plis"]["noms"]}}
    if limite:
        rapport["limite_vues"] = limite          # essai : pas une mesure à publier
    for pli in protocole["plis"]["noms"]:
        for chaine in ordre:
            try:
                mesurer_chaine(pli, chaine, pixels.modeles_de_la_chaine(chemins[pli], chaine), racine_brut, limite)
                publier_le_brut(protocole, racine_brut, dossier, pli, chaine)
            except Exception as erreur:  # noqa: BLE001  (une chaîne qui échoue ne doit pas faire perdre les autres)
                echecs[(pli, chaine)] = _echec(erreur)
        pli_juge = juger_un_pli(protocole, etape12, pli, dossier, racine_publiee, echecs)
        for rang, chaine in enumerate(ordre, 1):
            print(f"{pli}, chaîne {rang}/{len(ordre)}, {chaine} : {_ligne_d_un_pli(pli_juge, chaine)}", flush=True)
    rapport.update(juger_les_plis(protocole, etape12, dossier, racine_publiee, echecs))
    rapport["meta"]["fin"], rapport["meta"]["duree_s"] = time.strftime("%Y-%m-%d %H:%M"), round(time.time() - debut, 1)
    sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
    print(f"-> {sortie}", flush=True)
    return rapport


# ------------------------------------------------------------------ relire : les verdicts refaits sans rien mesurer

def rapport_publie(protocole, racine=RESULTATS):
    fichier = dossier_des_mesures(protocole, racine) / protocole["mesure"]["rapport"]
    return json.loads(fichier.read_text()) if fichier.exists() else None


def relire(protocole, etape12, racine=RESULTATS, racine_publiee=RESULTATS):
    """Refait le jugement à partir des détections brutes publiées, sans rien mesurer, et le compare au rapport
    publié : les verdicts, les comptes et la lecture doivent s'y retrouver tels quels. Rend (rapport, nombre de
    verdicts refaits). Un écart arrête tout : le rapport ne serait plus celui des détections publiées."""
    rapport = rapport_publie(protocole, racine)
    if rapport is None:
        raise Arret("la mesure n'est pas faite : pas de rapport à relire")
    echecs = {(pli, chaine): resultat["echec"] for pli, juge in rapport["plis"].items()
              for chaine, resultat in juge["chaines"].items() if "echec" in resultat}
    refait = json.loads(json.dumps(juger_les_plis(protocole, etape12, dossier_des_mesures(protocole, racine),
                                                  racine_publiee, echecs)))
    ecarts = [cle for cle, valeur in refait.items() if rapport.get(cle) != valeur]
    if ecarts:
        raise Arret("les détections brutes publiées ne redonnent pas le rapport : " + ", ".join(ecarts))
    return rapport, sum(len(resultat.get("passages", [])) for juge in refait["plis"].values()
                        for resultat in juge["chaines"].values())
