"""Étape 9 du journal : la chaîne, version 2, mesurée à côté de la version 1. Mesure ce que décrit, avant toute
mesure, configs/chaine_v2.toml.

  python scripts/chaine_v2.py

La version 2 garde les poids, les détections brutes, le suivi, le vote, la fusion et la règle de choix du seuil de
la version 1. Elle n'ajoute qu'un réglage, jugé à l'étape 7 : un défaut ne compte que s'il est sur la pièce. Cette
commande refait avec elle tout ce que le dépôt mesure en rendant un verdict, à partir de fichiers déjà publiés :
l'évaluation du découpage principal et des 4 plis, les ablations, la comparaison des suiveurs, les moteurs
exportés, l'inspection en ligne rejouée et les deux scénarios du cycle MLOps. Chaque mesure est faite deux fois, avec
la version 1 et avec la version 2, le seuil étant rechoisi sur la validation pour chacune.

Elle vérifie d'abord qu'avec la version 1 elle retrouve chaque fichier publié qu'elle refait. Sinon elle s'arrête
sans rien écrire. Puis elle compte les pièces perdues, rétablies et gagnées, passage par passage, fait les trois
contrôles de cohérence du protocole et lit sa grille.

Aucun GPU, aucune image, aucun entraînement. Écrit, dans resultats/<découpage principal>/chaine_v2/ :
evaluation.json (l'évaluation complète de la version 2, au format de celle de la version 1) et comparaison.json (la
version 2 à côté de la version 1, et la lecture). Aucun fichier de la version 1 n'est réécrit.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import reglages_de_la_version  # noqa: E402
from inspection.chemins import RACINE, RESULTATS, fichier_decoupage  # noqa: E402
from inspection.cycle import (FICHIERS, REENTRAINEMENT, SCENARIOS, Cycle, VersionRejouee, bilan_du_test,  # noqa: E402
                              charger_brut_cycle, charger_reglages, charger_versions, dossier_du_scenario)
from inspection.evaluation import charger_brut, evaluer, resume_court  # noqa: E402
from inspection.journal import JournalCycle  # noqa: E402
from inspection.passage import NOK, NON_CONCLUANT, OK  # noqa: E402
from inspection.quantification import REFERENCE, accord, passages_du_bilan  # noqa: E402
from inspection.registre import CHAMPION, RegistreMemoire, commit_actuel  # noqa: E402
from scripts import comparer_suiveurs, inspecter_en_direct  # noqa: E402
from scripts.ablations import construire_groupes  # noqa: E402
from scripts.cycle_mlops import fabriquer_reentraineur  # noqa: E402
from scripts.evaluer_passages import construire_rapport  # noqa: E402

PROTOCOLE = RACINE / "configs" / "chaine_v2.toml"
V1, V2 = "v1", "v2"
TENUE, TENUE_POUR_LA_CHAINE, NON_TENUE = "tenue", "tenue_pour_la_chaine", "non_tenue"
PERDUES = ("defectueuses_perdues", "conformes_perdues")
CHANGEMENTS = (*PERDUES, "conformes_retablies", "defectueuses_gagnees")
MESURES_DE_LA_PORTE = ("seuil", "seuil_impose", "marge", "auroc", "nok_acceptees", "ok_rejetees", "non_concluantes")


def charger_protocole(chemin=PROTOCOLE):
    return tomllib.loads(Path(chemin).read_text())


def empreinte_du_protocole(chemin=PROTOCOLE):
    return hashlib.sha256(Path(chemin).read_bytes()).hexdigest()


def reglages_des_versions(protocole):
    """{V1: réglages de la version de départ, V2: ceux de la version mesurée}, lus dans le code de la chaîne. La
    version 2 du code doit être celle du protocole : la règle de l'étape 7, et rien d'autre."""
    version = protocole["version"]
    reglages = {V1: reglages_de_la_version(version["part_de"]), V2: reglages_de_la_version(version["numero"])}
    if reglages != {V1: {}, V2: {version["option"]: True}}:
        sys.exit(f"la version {version['numero']} de inspection/chaine.py n'est pas celle du protocole : {reglages[V2]}")
    return reglages


def _normal(contenu):
    """Le contenu tel qu'il se relit d'un fichier JSON (listes, clés en texte) : ce qui se compare à un fichier publié."""
    return json.loads(json.dumps(contenu))


def _lire(fichier):
    return json.loads(Path(fichier).read_text())


def _arrondi(x):
    """Un score ou un seuil tel qu'il s'écrit dans le rapport; sans valeur (ou sans seuil possible), None."""
    return None if x is None or x != x or x in (float("inf"), float("-inf")) else round(x, 4)


# ------------------------------------------------------------------ les pièces, passage par passage

def jugement(source, passage, verite, verdicts, scores, seuils, perturbe=False, **precisions):
    """Un passage jugé par le même modèle avec les deux versions de la chaîne, chacune avec son seuil."""
    return {"source": source, **precisions, "passage": passage, "verite": verite, "perturbe": perturbe,
            "verdict": dict(verdicts), "score": {v: _arrondi(s) for v, s in scores.items()},
            "seuil": {v: _arrondi(s) for v, s in seuils.items()}}


def changement(j):
    """Ce que la version 2 change au verdict d'un passage, selon le protocole (point 5), ou None.
    Une pièce défectueuse est interceptée quand son verdict n'est pas OK; une pièce conforme n'est acceptée qu'avec OK."""
    avant, apres = j["verdict"][V1] == OK, j["verdict"][V2] == OK
    if avant == apres:
        return None
    if j["verite"] == NOK:
        return "defectueuses_perdues" if apres else "defectueuses_gagnees"
    return "conformes_retablies" if apres else "conformes_perdues"


def compter(jugements):
    """Le bilan d'une liste de jugements : combien de passages comparés, et chaque passage dont le verdict change."""
    bilan = {"jugements": len(jugements), "defectueuses": sum(j["verite"] == NOK for j in jugements),
             "conformes": sum(j["verite"] == OK for j in jugements),
             "defectueuses_interceptees": {v: sum(j["verite"] == NOK and j["verdict"][v] != OK for j in jugements)
                                           for v in (V1, V2)},
             "conformes_acceptees": {v: sum(j["verite"] == OK and j["verdict"][v] == OK for j in jugements)
                                     for v in (V1, V2)},
             **{nom: [] for nom in CHANGEMENTS}}
    for j in jugements:
        nom = changement(j)
        if nom:
            bilan[nom].append(dict(j))
    return bilan


def bilan_des_pieces(jugements):
    """Les pièces comptées : passages non perturbés, passages perturbés, puis les comptes de chaque source (un
    découpage, ou une version d'un scénario du cycle, avec et sans perturbation)."""
    par_source = {}
    for j in jugements:
        par_source.setdefault((j["source"], j.get("version"), j["perturbe"]), []).append(j)
    sources = [{"source": source, "version": version, "perturbe": perturbe,
                **{c: (len(v) if c in CHANGEMENTS else v) for c, v in compter(liste).items()}}
               for (source, version, perturbe), liste in par_source.items()]
    return {"non_perturbes": compter([j for j in jugements if not j["perturbe"]]),
            "perturbes": compter([j for j in jugements if j["perturbe"]]), "par_source": sources}


# ------------------------------------------------------------------ l'évaluation : découpage principal et plis

def resume_du_rapport(rapport):
    """Les chiffres d'evaluation.resume_court, relus dans un rapport d'évaluation complet."""
    t, mc = rapport["test"], rapport["test"]["matrice_confusion"]
    return {"seuil": rapport["seuil"]["seuil"], "ok_validation_rejetees": rapport["validation"]["bonnes_pieces_rejetees"],
            "nok": t["nok"], "nok_detectees": mc[NOK][NOK], "nok_acceptees": t["pieces_defectueuses_acceptees"],
            "nok_non_concluantes": mc[NOK][NON_CONCLUANT], "ok": t["ok"], "ok_acceptees": mc[OK][OK],
            "ok_rejetees": t["bonnes_pieces_rejetees"], "ok_non_concluantes": mc[OK][NON_CONCLUANT], "auroc": t["auroc"]}


def evaluer_un_decoupage(decoupage, racine, reglages):
    """Les rapports d'évaluation complets d'un découpage, {V1: ..., V2: ...}, à partir de ses détections brutes."""
    val, test = charger_brut(decoupage, "val", racine=racine), charger_brut(decoupage, "test", racine=racine)
    return {v: _normal(construire_rapport(decoupage, val, test, **reglages[v])[0]) for v in (V1, V2)}


def jugements_d_un_decoupage(source, rapports):
    lignes = {v: {l["cle"]: l for l in rapports[v]["passages_test"]} for v in (V1, V2)}
    seuils = {v: rapports[v]["seuil"]["seuil"] for v in (V1, V2)}
    return [jugement(source, cle, ligne["verite"], {v: lignes[v][cle]["verdict"] for v in (V1, V2)},
                     {v: lignes[v][cle]["score"] for v in (V1, V2)}, seuils) for cle, ligne in lignes[V1].items()]


def section_evaluation(rapports):
    return {v: {**resume_du_rapport(r), "vues": r["vues"], "images": r["images"]} for v, r in rapports.items()}


# ------------------------------------------------------------------ ablations et suiveurs

def mesurer_les_ablations(decoupage, racine, reglages):
    val, test = charger_brut(decoupage, "val", racine=racine)["vues"], charger_brut(decoupage, "test", racine=racine)["vues"]
    return {v: _normal(construire_groupes(val, test, lambda partition, suffixe: charger_brut(
        decoupage, partition, suffixe, racine)["vues"], **reglages[v])) for v in (V1, V2)}


def section_ablations(groupes):
    """Chaque variante, avec la version 1 et avec la version 2. « reference » : la ligne dont part chaque version."""
    section = {}
    for groupe, variantes in groupes[V1].items():
        section[groupe] = [{"variante": a["variante"], V1: {c: v for c, v in a.items() if c != "variante"},
                            V2: {c: v for c, v in b.items() if c != "variante"}}
                           for a, b in zip(variantes, groupes[V2][groupe])]
    return section


def mesurer_les_suiveurs(decoupage, racine, reglages, pas):
    val, test = charger_brut(decoupage, "val", racine=racine)["vues"], charger_brut(decoupage, "test", racine=racine)["vues"]
    return {v: _normal(comparer_suiveurs.comparer(val, test, pas, chronometrer=False, **reglages[v])) for v in (V1, V2)}


def section_suiveurs(mesures):
    suiveurs, cadence = {}, {}
    for nom in mesures[V1][0]:
        suiveurs[nom] = {v: mesures[v][0][nom]["verdicts"] for v in (V1, V2)}
    for pas, par_suiveur in mesures[V1][1].items():
        cadence[pas] = {nom: {v: mesures[v][1][pas][nom]["verdicts"] for v in (V1, V2)} for nom in par_suiveur}
    return {"suiveurs": suiveurs, "cadence": cadence}


# ------------------------------------------------------------------ les moteurs exportés

def mesurer_les_moteurs(decoupage, racine, reglages, protocole):
    """Pour chaque banc publié : la référence du banc et chaque variante exportée, jugées avec les deux versions;
    et, pour chaque variante, son accord avec la référence jugée par la même version."""
    regles, moteurs = protocole["refait"]["moteurs"], {}
    for fichier in regles["depart"]:
        banc = _lire(Path(racine) / decoupage / fichier)
        moteur = banc["moteur"]

        def juger(suffixe):
            val = charger_brut(decoupage, "val", f"_{moteur}_{suffixe}", racine)["vues"]
            test = charger_brut(decoupage, "test", f"_{moteur}_{suffixe}", racine)["vues"]
            return {v: evaluer(val, test, **reglages[v]) for v in (V1, V2)}

        reference = juger("reference")
        variantes = {}
        for precision in regles["precisions"]:
            bilans = juger(precision)
            variantes[f"{moteur}_{precision}"] = {
                v: {"verdicts": resume_court(bilans[v]),
                    "accord_avec_la_reference": accord(passages_du_bilan(reference[v]), passages_du_bilan(bilans[v]))}
                for v in (V1, V2)}
        moteurs[moteur] = {"fichier": fichier, "materiel": banc.get("materiel"),
                           "reference": {v: resume_court(reference[v]) for v in (V1, V2)}, "variantes": variantes}
    return _normal(moteurs)


# ------------------------------------------------------------------ l'inspection en ligne, rejouée

def mesurer_en_ligne(decoupage, racine, reglages, rapports):
    """Le traitement en ligne, rejoué à partir des détections du test. Comme scripts/inspecter_en_direct.py, il
    reçoit le seuil écrit dans le rapport d'évaluation de sa version, et ses verdicts sont comparés aux siens."""
    brut = charger_brut(decoupage, "test", racine=racine)
    cles = sorted({vue["cle"] for vue in brut["vues"]})
    mesures = {}
    for v in (V1, V2):
        hors_ligne = {l["cle"]: l for l in rapports[v]["passages_test"]}
        chaine, livrees = inspecter_en_direct.rejouer(brut, cles, rapports[v]["seuil"]["seuil"], **reglages[v])
        compare = inspecter_en_direct.comparer(chaine.pieces, cles, {c: l["verdict"] for c, l in hors_ligne.items()})
        ecarts = [abs(p["score"] - hors_ligne[p["sources"][0]]["score"]) for p in chaine.pieces
                  if len(p["sources"]) == 1 and p["score"] is not None and hors_ligne[p["sources"][0]]["score"] is not None]
        mesures[v] = {"seuil": rapports[v]["seuil"]["seuil"], "images": {"livrees": livrees, **chaine.compteurs},
                      **compare, "ecart_de_score_max": _arrondi(max(ecarts)) if ecarts else None,
                      "pieces": chaine.pieces}
    return _normal(mesures)


# ------------------------------------------------------------------ le cycle MLOps, rejoué

def versions_decrites(reglages, decoupage, racine, options):
    """{nom: VersionRejouee} pour chaque version que le scénario décrit et dont les détections sont publiées : celles
    qu'il présente, et celle qu'un réentraînement a produite."""
    versions, dossier = {}, dossier_du_scenario(reglages)
    for nom, decrite in reglages["versions"].items():
        source = decrite.get("detections", nom)
        try:
            lus = [charger_brut_cycle(decoupage, source, lot, racine, dossier) for lot in ("val", "flux")]
        except FileNotFoundError:
            continue
        versions[nom] = VersionRejouee(nom, *lus, seuil=decrite.get("seuil"), options=options)
    return versions


def rejouer_le_scenario(scenario, decoupage, racine, options):
    """Un scénario du cycle rejoué en mémoire, sans orchestrateur ni registre MLflow, avec les réglages d'une version
    de la chaîne. Renvoie le cycle, son rapport (None si le rejeu s'est interrompu) et la raison de l'interruption."""
    reglages = charger_reglages(SCENARIOS[scenario])
    versions = charger_versions(reglages, decoupage, racine, options=options)
    journal, muet = JournalCycle(":memory:"), lambda *_: None
    if REENTRAINEMENT in reglages:              # second scénario : le découpage dérivé dit quels passages arrivent
        initiale = reglages["scenario"]["champion_initial"]
        depart = _lire(fichier_decoupage(reglages["versions"][initiale]["decoupage"]))
        reentraineur = fabriquer_reentraineur(reglages, scenario, decoupage, False, options=options, resultats=racine)
        cycle = Cycle(reglages, versions, RegistreMemoire(), journal, dire=muet, decoupage=depart, reentraineur=reentraineur)
    else:
        cycle = Cycle(reglages, versions, RegistreMemoire(), journal, dire=muet)
    try:
        rapport, interruption = _normal(cycle.derouler()), None
    except RuntimeError as erreur:              # la porte refuse la version initiale, ou le rejeu demande un autre
        rapport, interruption = None, str(erreur)  # entraînement que celui qui a été fait : c'est le résultat, écrit tel quel
    finally:
        journal.fermer()
    return cycle, rapport, interruption


def evenements_compares(cycle, champs):
    """Ce que le protocole compare d'un évènement : son type, sa fenêtre et les versions concernées, sans les scores."""
    return [{c: e[c] for c in champs if c in e} for e in _normal(cycle.registre.evenements)]


def jugements_du_cycle(scenario, versions, origine):
    """Chaque passage du flux de chaque version, jugé avec les deux versions de la chaîne. Un passage sous une
    perturbation synthétique (toute variante autre que `origine`) est compté à part."""
    jugements = []
    for nom, version in versions[V1].items():
        for variante in version.variantes():
            for cle in version.passages(variante):
                pieces = {v: versions[v][nom].piece(variante, cle) for v in (V1, V2)}
                jugements.append(jugement(scenario, cle, version.verite(variante, cle),
                                          {v: p["verdict"] for v, p in pieces.items()},
                                          {v: p["score"] for v, p in pieces.items()},
                                          {v: versions[v][nom].seuil for v in (V1, V2)},
                                          perturbe=variante != origine, version=nom, variante=variante))
    return jugements


def mesurer_le_cycle(scenario, decoupage, racine, reglages, protocole):
    """Un scénario avec les deux versions de la chaîne : (ce que la version 1 a rejoué, la section du rapport, les
    jugements passage par passage)."""
    regles, du_scenario = protocole["refait"]["cycle"], charger_reglages(SCENARIOS[scenario])
    rejeux = {v: rejouer_le_scenario(scenario, decoupage, racine, reglages[v]) for v in (V1, V2)}
    suites = {v: evenements_compares(rejeux[v][0], regles["compare"]) for v in (V1, V2)}
    decrites = {v: versions_decrites(du_scenario, decoupage, racine, reglages[v]) for v in (V1, V2)}

    def champion(cycle):
        numero = cycle.registre.version(CHAMPION)
        return None if numero is None else cycle.noms[numero]

    section = {
        "evenements": {v: len(suites[v]) for v in (V1, V2)}, "memes_evenements": suites[V1] == suites[V2],
        "seulement_v1": [e for e in suites[V1] if e not in suites[V2]],
        "seulement_v2": [e for e in suites[V2] if e not in suites[V1]],
        "suite": suites, "interruption": {v: rejeux[v][2] for v in (V1, V2)},
        "arret": {v: (rejeux[v][1] or {}).get("arret") for v in (V1, V2)},
        "champion_a_la_fin": {v: champion(rejeux[v][0]) for v in (V1, V2)},
        "porte": {v: [{"version": j["nom"], "fenetre": j["fenetre"], "suite": j["suite"],
                       **{c: _arrondi(j["candidat"][c]) if isinstance(j["candidat"][c], float) else j["candidat"][c]
                          for c in MESURES_DE_LA_PORTE}} for j in _normal(rejeux[v][0].jugements)] for v in (V1, V2)},
        "versions": {nom: {v: {c: _arrondi(decrites[v][nom].validation[c]) if isinstance(decrites[v][nom].validation[c], float)
                               else decrites[v][nom].validation[c] for c in MESURES_DE_LA_PORTE} for v in (V1, V2)}
                     for nom in decrites[V1]},
        "pieces_du_flux": {v: len(rejeux[v][0].pieces) for v in (V1, V2)}}
    if REENTRAINEMENT in du_scenario:           # ce que chaque version fait des passages du test, par pièce physique
        initiale = du_scenario["scenario"]["champion_initial"]
        test = _lire(fichier_decoupage(du_scenario["versions"][initiale]["decoupage"]))["splits"]["test"]
        section["test"] = {nom: {v: bilan_du_test(decrites[v][nom], test) for v in (V1, V2)} for nom in decrites[V1]}
    return rejeux[V1], _normal(section), jugements_du_cycle(scenario, decrites, regles["variante_non_perturbee"])


# ------------------------------------------------------------------ le point de départ, puis la lecture

def verifier_le_depart(protocole, decoupage, racine, mesures):
    """La version 1 de chaque mesure refaite est-elle celle du fichier publié ? Renvoie la liste des écarts : vide
    quand tout est retrouvé. `mesures` : ce que la commande a calculé avec la version 1."""
    principal, refait, ecarts = Path(racine) / decoupage, protocole["refait"], []

    def comparer(nom, calcule, publie):
        if calcule != publie:
            ecarts.append(nom)

    for nom, rapports in mesures["evaluations"].items():
        comparer(f"{nom}/{refait['evaluation']['depart']}", rapports[V1], _lire(Path(racine) / nom / refait["evaluation"]["depart"]))
    comparer(refait["ablations"]["depart"], mesures["ablations"][V1], _lire(principal / refait["ablations"]["depart"])["groupes"])
    publie = _lire(principal / refait["suiveurs"]["depart"])
    suiveurs, cadence = mesures["suiveurs"][V1]
    comparer(refait["suiveurs"]["depart"] + " (suiveurs)", suiveurs,
             {nom: {c: v for c, v in s.items() if c != "microsecondes_par_image"} for nom, s in publie["suiveurs"].items()})
    comparer(refait["suiveurs"]["depart"] + " (cadence)", cadence, publie["cadence"])
    for moteur, m in mesures["moteurs"].items():
        publiees = _lire(principal / m["fichier"])["variantes"]
        comparer(f"{m['fichier']} (référence)", m["reference"][V1], publiees[REFERENCE]["verdicts"])
        for nom, variante in m["variantes"].items():
            comparer(f"{m['fichier']} ({nom})", variante[V1],
                     {c: publiees[nom][c] for c in ("verdicts", "accord_avec_la_reference")})
    publie, en_ligne = _lire(principal / refait["en_ligne"]["depart"]), mesures["en_ligne"][V1]
    comparer(refait["en_ligne"]["depart"], {c: en_ligne[c] for c in ("seuil", "images", "accord_hors_ligne", "pieces")},
             {c: publie[c] for c in ("seuil", "images", "accord_hors_ligne", "pieces")})
    for scenario, (cycle, rapport, interruption) in mesures["cycle"].items():
        dossier = principal / dossier_du_scenario(charger_reglages(SCENARIOS[scenario]))
        if interruption or rapport is None:
            ecarts.append(f"{dossier.name} (rejeu interrompu : {interruption})")
            continue
        publie = _lire(dossier / FICHIERS["scenario"])
        sans_date = lambda evenements: [{c: v for c, v in e.items() if c != "date"} for e in evenements]  # noqa: E731
        comparer(f"{dossier.name}/{FICHIERS['scenario']} (évènements)", sans_date(rapport["evenements"]),
                 sans_date(publie["evenements"]))
        for cle in ("porte", "alias", "demandes"):
            comparer(f"{dossier.name}/{FICHIERS['scenario']} ({cle})", rapport[cle], publie[cle])
        comparer(f"{dossier.name}/{FICHIERS['fenetres']}", _normal(cycle.faites), _lire(dossier / FICHIERS["fenetres"]))
    return ecarts


def controler(protocole, moteurs, en_ligne, cycles):
    """Les trois contrôles de cohérence du protocole (point 6) : {nom: {"tenu": ..., détail}}."""
    refait = protocole["refait"]
    accord_v2 = en_ligne[V2].get("accord_hors_ligne", {})
    controle_en_ligne = {
        "tenu": bool(en_ligne[V2]["une_piece_par_passage"] and accord_v2.get("differences") == []
                     and accord_v2.get("memes_verdicts") == accord_v2.get("pieces_comparees") == en_ligne[V2]["passages_rejoues"]),
        "passages": en_ligne[V2]["passages_rejoues"],
        "memes_verdicts": {v: en_ligne[v].get("accord_hors_ligne", {}).get("memes_verdicts") for v in (V1, V2)}}
    variantes = {nom: {v: variante[v]["accord_avec_la_reference"]["verdicts_identiques"] for v in (V1, V2)}
                 for m in moteurs.values() for nom, variante in m["variantes"].items()}
    controle_moteurs = {"tenu": all(n[V2] >= n[V1] for n in variantes.values()), "variantes": len(variantes),
                        "passages": refait["moteurs"]["passages_identiques_sans_la_regle"],
                        "en_dessous": {nom: n for nom, n in variantes.items() if n[V2] < n[V1]}}
    controle_cycle = {"tenu": all(c["memes_evenements"] and not c["interruption"][V2] for c in cycles.values()),
                      "scenarios": {nom: c["memes_evenements"] and not c["interruption"][V2] for nom, c in cycles.items()}}
    return {"en_ligne": controle_en_ligne, "moteurs": controle_moteurs, "cycle": controle_cycle}


def lire_la_grille(protocole, pieces, controles):
    """La lecture fixée avant la mesure (configs/chaine_v2.toml, point 8)."""
    au_plus = protocole["lecture"]["pieces_perdues_au_plus"]
    perdues = {partie: sum(len(pieces[partie][nom]) for nom in PERDUES) for partie in ("non_perturbes", "perturbes")}
    if perdues["non_perturbes"] > au_plus or not controles["en_ligne"]["tenu"]:
        return NON_TENUE
    if perdues["perturbes"] > au_plus or not controles["moteurs"]["tenu"] or not controles["cycle"]["tenu"]:
        return TENUE_POUR_LA_CHAINE
    return TENUE


# ------------------------------------------------------------------ la commande

def calculer(protocole, racine=RESULTATS):
    """Tout ce que la commande refait, avec les deux versions de la chaîne, à partir des détections publiées sous
    `racine` : les mesures de chaque partie, et les jugements passage par passage."""
    mesure, refait = protocole["mesure"], protocole["refait"]
    decoupage, reglages = mesure["decoupage"], reglages_des_versions(protocole)
    evaluations = {nom: evaluer_un_decoupage(nom, racine, reglages) for nom in [decoupage, *mesure["plis"]]}
    calcule = {"evaluations": evaluations, "ablations": mesurer_les_ablations(decoupage, racine, reglages),
               "suiveurs": mesurer_les_suiveurs(decoupage, racine, reglages, refait["suiveurs"]["pas"]),
               "moteurs": mesurer_les_moteurs(decoupage, racine, reglages, protocole),
               "en_ligne": mesurer_en_ligne(decoupage, racine, reglages, evaluations[decoupage]),
               "cycle": {}, "cycles": {}, "jugements": []}
    for nom in evaluations:
        calcule["jugements"] += jugements_d_un_decoupage(nom, evaluations[nom])
    for scenario in refait["cycle"]["scenarios"]:
        calcule["cycle"][scenario], calcule["cycles"][scenario], du_cycle = mesurer_le_cycle(
            scenario, decoupage, racine, reglages, protocole)
        calcule["jugements"] += du_cycle
    return calcule


def mesurer(protocole, racine=RESULTATS):
    """Toute la mesure : (rapport de comparaison, évaluation complète de la version 2). S'arrête, sans rien rendre, si
    la version 1 ne redonne pas les fichiers publiés."""
    mesure, refait = protocole["mesure"], protocole["refait"]
    decoupage, reglages, calcule = mesure["decoupage"], reglages_des_versions(protocole), calculer(protocole, racine)
    evaluations, ablations, suiveurs, moteurs, en_ligne, cycles, jugements = (calcule[nom] for nom in (
        "evaluations", "ablations", "suiveurs", "moteurs", "en_ligne", "cycles", "jugements"))
    ecarts = verifier_le_depart(protocole, decoupage, racine, calcule)
    if ecarts:
        sys.exit("point de départ non retrouvé, rien n'est écrit : avec la version 1, la commande ne redonne pas "
                 + "; ".join(ecarts))
    pieces = bilan_des_pieces(jugements)
    controles = controler(protocole, moteurs, en_ligne, cycles)
    rapport = {
        "version": {**protocole["version"], "reglages": reglages[V2]},
        "depart": {"retrouve": True, "note": "avec la version 1, la commande redonne chaque fichier publié qu'elle refait",
                   "fichiers": [f"{nom}/{refait['evaluation']['depart']}" for nom in evaluations]
                   + [refait["ablations"]["depart"], refait["suiveurs"]["depart"], *refait["moteurs"]["depart"],
                      refait["en_ligne"]["depart"]]
                   + [f"{dossier_du_scenario(charger_reglages(SCENARIOS[s]))}/{f}" for s in refait["cycle"]["scenarios"]
                      for f in refait["cycle"]["depart"]]},
        "evaluation": section_evaluation(evaluations[decoupage]),
        "plis": {nom: {v: resume_du_rapport(r) for v, r in evaluations[nom].items()} for nom in mesure["plis"]},
        "ablations": section_ablations(ablations), "suiveurs": section_suiveurs(suiveurs),
        "moteurs": moteurs,
        "en_ligne": {v: {c: valeur for c, valeur in en_ligne[v].items() if c != "pieces"} for v in (V1, V2)},
        "cycle": cycles, "pieces": pieces, "controles": controles,
        "lecture": lire_la_grille(protocole, pieces, controles)}
    return _normal(rapport), evaluations[decoupage][V2]


def main(arguments=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--racine", default=str(RESULTATS), help="dossier des mesures à relire et à écrire (essais)")
    a = ap.parse_args(arguments)

    protocole, debut = charger_protocole(), time.time()
    mesure, racine = protocole["mesure"], Path(a.racine)
    rapport, evaluation = mesurer(protocole, racine)
    import numpy
    rapport = {"meta": {"protocole": PROTOCOLE.name, "protocole_sha256": empreinte_du_protocole(),
                        "commande": mesure["commande"], "code": commit_actuel(),
                        "versions": {"python": platform.python_version(), "numpy": numpy.__version__},
                        "date": time.strftime("%Y-%m-%d %H:%M"), "duree_s": round(time.time() - debut, 1),
                        "note": "aucun GPU, aucune image, aucun entraînement : les détections publiées, relues avec "
                                "les deux versions de la chaîne"}, **rapport}
    dossier = racine / mesure["decoupage"] / mesure["dossier"]
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / mesure["evaluation"]).write_text(json.dumps(evaluation, indent=1, ensure_ascii=False))
    (dossier / mesure["rapport"]).write_text(json.dumps(rapport, indent=1, ensure_ascii=False))

    e, p, c = rapport["evaluation"], rapport["pieces"], rapport["controles"]
    print(f"Test du découpage principal, version 1 puis version 2 : pièces défectueuses interceptées "
          f"{e[V1]['nok_detectees']} et {e[V2]['nok_detectees']} sur {e[V2]['nok']}; pièces conformes acceptées "
          f"{e[V1]['ok_acceptees']} et {e[V2]['ok_acceptees']} sur {e[V2]['ok']}")
    for partie, titre in (("non_perturbes", "Passages non perturbés"), ("perturbes", "Passages perturbés")):
        b = p[partie]
        print(f"{titre} : {b['jugements']} jugements comparés; " + ", ".join(
            f"{nom.replace('_', ' ')} {len(b[nom])}" for nom in CHANGEMENTS))
    print("Contrôles : " + ", ".join(f"{nom.replace('_', ' ')} {'tenu' if controle['tenu'] else 'NON TENU'}"
                                     for nom, controle in c.items()))
    print(f"Lecture, selon la grille fixée avant la mesure : {rapport['lecture']}")
    print(f"-> {dossier / mesure['rapport']}\n-> {dossier / mesure['evaluation']}")


if __name__ == "__main__":
    main()
