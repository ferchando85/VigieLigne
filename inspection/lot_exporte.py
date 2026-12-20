"""Un modèle exporté pour un lot de trois images : l'étape 16 du journal (configs/lot_exporte.toml).

À l'étape 15, les trois images d'un instant étaient données en un seul appel aux fichiers de modèles des étapes 10
et 11, exportés pour une image : la bibliothèque les remettait à Core ML comme une liste de trois entrées, et le lot
coûtait près de trois calculs. Ici, les deux modèles de la chaîne sont exportés pour recevoir les trois images dans
une seule entrée, de deux façons : les trois images traversent le réseau ensemble, ou chacune le traverse seule, à
son tour, dans le modèle. Le même flux est rejoué avec chacun, face au traitement une image à la fois.

  - exporter_les_modeles : une fois, les deux étapes de la chaîne dans chacun des deux exports, dans un dossier à
    eux; la fiche des modèles porte leur empreinte, leur forme et les unités de calcul que Core ML annonce.
  - mesurer : les répétitions du protocole, avec la fonction de l'étape 11 (inspection.flux.mesurer). Pour chacune,
    l'état de la machine, puis les trois traitements dans l'ordre écrit dans le protocole, chacun dans un processus
    à lui. Une répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et refaite.
  - synthese : les répétitions côte à côte, les quatre conditions de l'étape 11 pour chaque traitement, la grille de
    l'étape 15 pour chacun des deux exports face à la référence, et la lecture de l'étape; à côté, hors de la
    grille, les durées des instants complets. Une fonction pure : elle ne lit que les rapports et leur détail.
  - relire : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse.

Ce module ne charge aucun modèle pour mesurer : le rejeu du flux est celui de l'étape 11 (scripts/banc_flux.py). Le
flux, la chaîne, les poids, les seuils et les verdicts hors ligne sont ceux des étapes 5, 10 et 11 : aucun de leurs
fichiers n'est réécrit, tout s'écrit dans resultats/<découpage>/lot_exporte/.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from . import flux, repetitions
from .chemins import EXECUTIONS, RACINE, RESULTATS, nom_appareil, versions
from .quantification import MOTEURS, octets, options_export, unites_de_calcul, versions_moteur
from .un_seul_appel import (COMPLETS, INCOMPLETE, NON_SUIVI, PAS_PLUS_COURT, PLUS_COURT, TENU, _instants, _plage,
                            lecture, plus_court, rappel_de_l_etape_11, tous_dessous)

PROTOCOLE = RACINE / "configs" / "lot_exporte.toml"
COMMANDE = RACINE / "scripts" / "banc_lot_exporte.py"
ETAPES = ("etape1", "etape2")
ENSEMBLE, A_TOUR_DE_ROLE = "ensemble", "a_tour_de_role"     # comment les images d'un lot traversent le réseau
PASSAGES = (ENSEMBLE, A_TOUR_DE_ROLE)
ORDRE_DES_LECTURES = (TENU, PLUS_COURT, PAS_PLUS_COURT, NON_SUIVI)      # de la meilleure à la moins bonne
LECTURES = (*ORDRE_DES_LECTURES, INCOMPLETE)
Arret = flux.Arret


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 16, puis ceux des étapes 11, 5 et 10) : le premier ne redéfinit rien de ce que fixent
    les trois autres."""
    import tomllib
    protocole = tomllib.loads(Path(chemin).read_text())
    return (protocole, *flux.charger_protocoles(Path(chemin).parent / protocole["etape_11"]["protocole"]))


def traitements(protocole):
    """La référence, une image à la fois, puis les traitements que la grille lit : un par export."""
    return [protocole["traitements"]["reference"], *protocole["traitements"]["lus"]]


def combinaison(protocole, traitement):
    """« traitement/arrivée », comme l'étape 11 nomme une exécution; l'arrivée est la seule que cette étape rejoue."""
    return f"{traitement}/{protocole['etape_11']['arrivee']}"


def protocole_du_flux(protocole, etape11):
    """Le protocole que lisent les fonctions de l'étape 11 (inspection.flux), pour cette étape : son flux, sa chaîne,
    ses étapes 5 et 10, son état de la machine, sa précision et son traitement une image à la fois, tels quels; de
    cette étape, le dossier des mesures, un traitement par export, les répétitions et leur ordre. Une seule arrivée."""
    e11, t, export = protocole["etape_11"], protocole["traitements"], protocole["export"]
    reference, arrivee = t["reference"], e11["arrivee"]
    if reference != e11["traitement"] or reference not in etape11["traitements"]["noms"]:
        raise Arret(f"la référence « {reference} » n'est pas le traitement que la grille de l'étape 11 lisait")
    if arrivee not in etape11["arrivees"]["noms"]:
        raise Arret(f"l'arrivée « {arrivee} » n'est pas une arrivée de l'étape 11")
    if list(t["lus"]) != list(export["noms"]):
        raise Arret("les traitements lus ne sont pas les exports du protocole, un traitement par export")
    for nom in t["lus"]:
        if t[nom]["moteur"] != nom or export[nom]["passage"] not in PASSAGES:
            raise Arret(f"le traitement « {nom} » ne charge pas les modèles de l'export du même nom")
        if not t[nom]["lot_fixe"] == t[nom]["lot_max"] == export["lot"] == etape11["flux"]["cameras"]:
            raise Arret(f"le lot du traitement « {nom} » n'est pas celui de l'export : une image par caméra")
    return {"mesure": protocole["mesure"], "etape_5": etape11["etape_5"], "etape_10": etape11["etape_10"],
            "flux": etape11["flux"],
            "traitements": {"noms": [reference, *t["lus"]], reference: etape11["traitements"][reference],
                            **{nom: t[nom] for nom in t["lus"]}},
            "arrivees": {"noms": [arrivee], arrivee: etape11["arrivees"][arrivee],
                         "decalage_en_periodes": {arrivee: etape11["arrivees"]["decalage_en_periodes"][arrivee]}},
            "repetitions": protocole["repetitions"], "ordre": protocole["ordre"],
            "etat_de_la_machine": etape11["etat_de_la_machine"],
            "lecture": {"traitement": t["lus"][0], "arrivee": arrivee,
                        "precision_ms": etape11["lecture"]["precision_ms"]}}


def moteur_de_la_reference(protocole, etape11):
    """Le moteur de l'étape 10 dont viennent les poids, la quantification, le seuil et les verdicts hors ligne."""
    return etape11["traitements"][protocole["traitements"]["reference"]]["moteur"]


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : le journal et la file de révision de chaque rejeu, les essais."""
    return EXECUTIONS / "lot_exporte"


# ------------------------------------------------------------------ les modèles exportés pour un lot

def exporter_pour_trois_images(poids, forme, lot, cible, passage, moteur="coreml", precision="int8"):
    """L'export de la bibliothèque avec les réglages du banc de l'étape 5, pour une entrée de forme fixe de `lot`
    images : (lot, 3, hauteur, largeur). La bibliothèque n'exporte un lot qu'avec des dimensions libres; pendant
    l'export, sa fonction de conversion reçoit ici la forme fixe à la place, et rien d'autre n'est changé. `passage` :
    « ensemble », les images traversent le réseau ensemble; « a_tour_de_role », chaque image le traverse seule, dans
    le modèle, et les sorties sont mises bout à bout. L'export se fait sur une copie des poids, dans un dossier
    provisoire : rien n'est écrit à côté des poids. Range le modèle dans `cible`."""
    import coremltools as ct
    import torch
    import ultralytics.utils.export.coreml as conversion
    from ultralytics import YOLO

    class ATourDeRole(torch.nn.Module):
        def __init__(self, reseau):
            super().__init__()
            self.reseau = reseau

        def forward(self, images):
            return torch.cat([self.reseau(images[rang:rang + 1]) for rang in range(lot)], 0)

    de_la_bibliotheque = conversion.torch2coreml

    def a_forme_fixe(model, inputs, im, *arguments, **options):
        return de_la_bibliotheque(ATourDeRole(model) if passage == A_TOUR_DE_ROLE else model,
                                  [ct.TensorType("image", shape=tuple(im.shape))], im, *arguments, **options)
    options = {**options_export(moteur, precision, tuple(forme), None, 0.5, "cpu"), "batch": lot, "dynamic": True}
    with tempfile.TemporaryDirectory(dir=Path(cible).parent, prefix="export_") as provisoire:
        copie = Path(shutil.copy(poids, provisoire))
        conversion.torch2coreml = a_forme_fixe
        try:
            produit = Path(YOLO(str(copie)).export(**options))
        finally:
            conversion.torch2coreml = de_la_bibliotheque
        shutil.move(str(produit), str(cible))


def description_du_modele(modele):
    """Ce qu'un modèle Core ML déclare : la forme de son entrée et de sa sortie, et ce que la bibliothèque y a écrit
    à l'export (le lot, la forme des images, si le modèle choisit lui-même les boîtes, les réglages)."""
    import coremltools as ct
    charge = ct.models.MLModel(str(modele), skip_model_load=True)
    description, fiche = charge.get_spec().description, dict(charge.user_defined_metadata)
    return {"entree": list(description.input[0].type.multiArrayType.shape),
            "sortie": list(description.output[0].type.multiArrayType.shape),
            "fiche_de_la_bibliotheque": {cle: fiche.get(cle) for cle in ("batch", "imgsz", "end2end", "args")}}


def formes_de_l_etape_10(protocole, etape11, etape5, racine=RESULTATS):
    """{étape: (hauteur, largeur)} : la forme des modèles de la référence, lue dans la fiche de l'étape 10."""
    e10 = etape11["etape_10"]
    fichier = Path(racine) / etape5["mesure"]["decoupage"] / e10["dossier"] / e10["modeles"]
    if not fichier.exists():
        raise Arret(f"{e10['modeles']} manque dans les mesures publiées de l'étape 10 : la forme des modèles en vient")
    formes = json.loads(fichier.read_text())["formes_fixes"]
    return {etape: tuple(formes[etape]) for etape in ETAPES}


def nom_du_modele(protocole, poids, export):
    """Le nom du fichier d'un modèle exporté pour un lot : celui des poids, la précision, puis le suffixe de l'export."""
    regles = protocole["export"]
    return f"{Path(poids).stem}_{regles['precision']}_{regles[export]['suffixe']}{MOTEURS[regles['moteur']]['extension']}"


def exporter_les_modeles(protocole, etape5, etape11, racine=RESULTATS, dossier_poids=None,
                         exporter=exporter_pour_trois_images, decrire=description_du_modele, unites=unites_de_calcul,
                         chemin=PROTOCOLE):
    """Exporte une fois les deux étapes de la chaîne dans chacun des exports du protocole, dans un dossier à eux, à
    partir des poids publiés (empreinte vérifiée) et à la forme des modèles de l'étape 10; écrit la fiche des modèles
    et la rend. Si la fiche existe, rien n'est refait : des répétitions déjà mesurées ne porteraient plus sur les
    mêmes fichiers."""
    protocole_du_flux(protocole, etape11)               # le protocole se tient, avant d'écrire quoi que ce soit
    sortie = dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["modeles"]
    if sortie.exists():
        raise Arret(f"les modèles de cette étape sont déjà exportés ({sortie.name} existe) : rien n'est refait")
    regles, decoupage = protocole["export"], etape5["mesure"]["decoupage"]
    moteur, lot = regles["moteur"], regles["lot"]
    formes = formes_de_l_etape_10(protocole, etape11, etape5, racine)
    poids = repetitions.verifier_les_poids(etape5, dossier_poids)
    cible = poids["etape1"].parent / regles["dossier_des_modeles"]
    cible.mkdir(parents=True, exist_ok=True)
    fiche = {"meta": {**flux.meta(protocole, "exporter", chemin), "date": time.strftime("%Y-%m-%d %H:%M")},
             "decoupage": decoupage, "materiel": nom_appareil("cpu", MOTEURS[moteur].get("unites")),
             "versions": dict(versions(), **versions_moteur(moteur)),
             "int8": MOTEURS[moteur].get(regles["precision"]), "lot": lot,
             "formes": {etape: list(forme) for etape, forme in formes.items()},
             "dossier": f"poids/{decoupage}/{regles['dossier_des_modeles']}", "modeles": {}}
    for export in regles["noms"]:
        fiche["modeles"][export] = {}
        for etape in ETAPES:
            modele = cible / nom_du_modele(protocole, poids[etape], export)
            if modele.exists():
                raise Arret(f"{modele.name} existe déjà dans le dossier des modèles de cette étape, sans sa fiche : "
                            "le déplacer avant d'exporter, rien n'est remplacé ici")
            debut = time.time()
            exporter(poids[etape], formes[etape], lot, modele, regles[export]["passage"], moteur, regles["precision"])
            fiche["modeles"][export][etape] = {
                "fichier": modele.name, "sha256": repetitions.empreinte(modele), "taille_mo": round(octets(modele) / 1e6, 1),
                "export_s": round(time.time() - debut, 1), "passage": regles[export]["passage"], **decrire(modele),
                "unites_de_calcul": unites(modele)}
            print(f"{export} {etape} : {modele.name}, entrée {fiche['modeles'][export][etape]['entree']}, "
                  f"{fiche['modeles'][export][etape]['taille_mo']} Mo", flush=True)
    fiche["versions"].update(versions_moteur(moteur))
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(fiche, indent=1, ensure_ascii=False))
    print(f"-> {sortie}")
    return fiche


def lire_la_fiche(protocole, etape5, racine=RESULTATS):
    """La fiche des modèles exportés pour un lot. Absente, elle arrête la mesure : rien n'est exporté en mesurant."""
    fichier = dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["modeles"]
    if not fichier.exists():
        raise Arret(f"{fichier.name} manque : les modèles de cette étape ne sont pas exportés "
                    f"({protocole['mesure']['commande']} exporter)")
    fiche = json.loads(fichier.read_text())
    if set(fiche["modeles"]) != set(protocole["export"]["noms"]):
        raise Arret(f"{fichier.name} ne porte pas les exports du protocole ({', '.join(protocole['export']['noms'])})")
    return fiche


def verifier_les_modeles(fiche, etape5, dossier_poids=None):
    """Les fichiers sur le disque sont ceux de la fiche écrite à l'export; rend {export: {étape: chemin}}. Un fichier
    manquant ou changé arrête la répétition : elle ne porterait plus sur les mêmes modèles."""
    poids = repetitions.verifier_les_poids(etape5, dossier_poids)
    dossier, chemins = poids["etape1"].parent / Path(fiche["dossier"]).name, {}
    for export, etapes in fiche["modeles"].items():
        chemins[export] = {}
        for etape, modele in etapes.items():
            chemin = dossier / modele["fichier"]
            if not chemin.exists():
                raise Arret(f"{modele['fichier']} manque : les modèles de la fiche ne sont plus tous là")
            if repetitions.empreinte(chemin) != modele["sha256"]:
                raise Arret(f"{modele['fichier']} n'est plus le fichier de la fiche (empreinte différente)")
            chemins[export][etape] = chemin
    return chemins


def verdicts_hors_ligne(protocole, etape11, etape5, racine=RESULTATS):
    """Ce que l'étape 10 a publié pour la référence, et que cette étape garde pour ses trois traitements : rend
    (ce que flux.lire_l_etape_10 rend pour la référence seule, {moteur de chaque traitement: {clé: verdict}}). Les
    modèles exportés pour un lot portent les mêmes poids, avec la même quantification : ils gardent le seuil de la
    référence, et le verdict de chaque pièce du flux se compare à celui que la référence a rendu hors ligne. Aucune
    évaluation hors ligne n'est refaite avec eux."""
    fusion, reference = protocole_du_flux(protocole, etape11), protocole["traitements"]["reference"]
    seule = {**fusion, "traitements": {"noms": [reference], reference: fusion["traitements"][reference]}}
    etape10, moteur = flux.lire_l_etape_10(seule, etape5, racine), moteur_de_la_reference(protocole, etape11)
    return etape10, {fusion["traitements"][nom]["moteur"]: etape10["verdicts"][moteur] for nom in traitements(protocole)}


def lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine=RESULTATS):
    """Ce que la mesure de l'étape 11 relit pour chaque moteur, étendu aux exports de cette étape : la fiche des
    modèles (ceux de l'étape 10 pour la référence, ceux de cette étape pour les autres), le seuil et les verdicts
    hors ligne (ceux de la référence pour tous)."""
    etape10, verdicts = verdicts_hors_ligne(protocole, etape11, etape5, racine)
    fiche, moteur = lire_la_fiche(protocole, etape5, racine), moteur_de_la_reference(protocole, etape11)
    modeles = {moteur: etape10["fiche"]["modeles"][moteur],
               **{export: {etape: {cle: modele[cle] for cle in ("fichier", "sha256")} for etape, modele in etapes.items()}
                  for export, etapes in fiche["modeles"].items()}}
    return {"fiche": {**etape10["fiche"], "modeles": modeles}, "verdicts": verdicts,
            "seuils": {nom: etape10["seuils"][moteur] for nom in verdicts}}


# ------------------------------------------------------------------ la mesure

def executer_dans_un_processus(protocole_flux, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
    """Un rejeu du flux, dans un processus à lui (scripts/banc_lot_exporte.py executer) : rend ce qu'il a relevé.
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


def tailles_du_rejeu(protocole, etape11, etape5, traitement, racine=RESULTATS):
    """(taille de l'étape 1, taille de l'étape 2) à donner au rejeu, ou None pour la référence. Un modèle exporté
    pour un lot reçoit un tenseur : la bibliothèque ne lit plus la forme des images dans le fichier, et l'étape 1
    doit recevoir la forme de la chaîne (hauteur, largeur) plutôt que son plus grand côté."""
    if traitement == protocole["traitements"]["reference"]:
        return None
    formes = formes_de_l_etape_10(protocole, etape11, etape5, racine)
    return list(formes["etape1"]), etape5["moteur"]["taille_etape2"]


def mesurer(protocole, etape5, etape11, racine=RESULTATS, limite=None, travail=None, dossier_poids=None,
            executer=executer_dans_un_processus, relever=repetitions.etat_de_la_machine,
            verifier=repetitions.verifier_les_modeles, verifier_les_exports=verifier_les_modeles, chemin=PROTOCOLE):
    """Les répétitions du protocole, avec la fonction de mesure de l'étape 11 : elle relève l'état de la machine,
    vérifie l'empreinte des modèles avant chaque répétition (ceux de l'étape 10 et ceux de cette étape), suit l'ordre
    écrit, ne refait jamais une répétition complète et met de côté une répétition interrompue. Avec `limite`, c'est
    un essai, écrit hors des mesures publiées. Rend les rapports des répétitions mesurées dans cet appel."""
    exports, reference = lire_la_fiche(protocole, etape5, racine), moteur_de_la_reference(protocole, etape11)

    def lire(fusion, etape5, racine):
        return lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine)

    def verifier_tout(fiche, etape5, dossier_poids):
        publies = verifier({**fiche, "modeles": {reference: fiche["modeles"][reference]}}, etape5, dossier_poids)
        return {**publies, **verifier_les_exports(exports, etape5, dossier_poids)}
    return flux.mesurer(protocole_du_flux(protocole, etape11), etape5, racine, limite, travail or dossier_de_travail(),
                        dossier_poids, executer, relever, verifier_tout, chemin, lire)


# ------------------------------------------------------------------ la lecture, fixée avant la mesure

def lecture_de_l_etape(lectures):
    """La lecture de l'étape, à partir de celle de chaque traitement lu : « incomplète » si l'une l'est; sinon la
    meilleure, dans l'ordre « tenu », « plus court, budget dépassé », « pas plus court », « non suivi ». La question
    de l'étape est de savoir si les résultats sortent plus tôt : il suffit qu'un traitement le fasse sans changer
    les verdicts."""
    if INCOMPLETE in lectures.values():
        return INCOMPLETE
    return next(nom for nom in ORDRE_DES_LECTURES if nom in lectures.values())


def rappel_de_l_etape_15(protocole, synthese_15):
    """Ce que l'étape 15 a publié pour les images d'un instant en un seul appel, à rappeler à côté sans le réécrire."""
    e15 = protocole["etape_15"]
    c = (synthese_15 or {}).get("combinaisons", {}).get(f"{e15['traitement']}/{protocole['etape_11']['arrivee']}")
    if not c or not c.get("mesurees"):
        return None
    return {"fichier": f"{e15['dossier']}/{e15['synthese']}", "traitement": e15["traitement"],
            "arrivee": protocole["etape_11"]["arrivee"], "repetitions": c["mesurees"],
            "total": {chiffre: _plage(c["total"][chiffre]) for chiffre in ("mediane", "p95")},
            "calcul": {"mediane": _plage(c["calcul"]["mediane"])},
            "note": "la mesure publiée de l'étape 15, les images d'un instant en un seul appel aux modèles exportés "
                    "pour une image : elle n'est pas réécrite"}


def lire_plusieurs_traitements(resultat, protocole, fusion, rapports, details=None):
    """Ajoute à la synthèse de l'étape 11 ce que les étapes 16 et 17 lisent de la même façon, quand plusieurs
    traitements se lisent face à la même référence : pour chaque traitement, la taille des lots s'il en forme et les
    durées par instant; la grille de l'étape 15 pour chaque traitement lu; la lecture de l'étape, la meilleure; et,
    à côté, la règle « plus court » sur les seuls instants complets. `details` : le détail publié de chaque rapport,
    dans le même ordre."""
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
    reference = resultat["combinaisons"][combinaison(protocole, regle["reference"])]
    lus = {nom: resultat["combinaisons"][combinaison(protocole, nom)] for nom in regle["traitements"]}
    lectures = {nom: lecture(lue, reference, prevues, decimales) for nom, lue in lus.items()}
    resultat["lecture"] = {
        "reference": regle["reference"], "arrivee": regle["arrivee"], "precision_ms": fusion["lecture"]["precision_ms"],
        "selon_la_grille_de_l_etape_11": {nom: c["lecture"] for nom, c in ((regle["reference"], reference), *lus.items())},
        "traitements": {nom: {"plus_court": plus_court(lue, reference, prevues, decimales), "lecture": lectures[nom]}
                        for nom, lue in lus.items()},
        "etape": lecture_de_l_etape(lectures)}
    resultat["lecture"]["retenus"] = [nom for nom in lus if lectures[nom] == resultat["lecture"]["etape"]]
    if details:
        resultat["instants_complets"] = {
            "note": "à côté, hors de la grille : les seules images des instants où chaque caméra a une image traitée",
            "images_par_instant": cameras,
            "plus_court": {nom: tous_dessous(lue["instants"][COMPLETS]["total"]["p95"],
                                             reference["instants"][COMPLETS]["total"]["p95"], prevues, decimales)
                           for nom, lue in lus.items()}}
    return resultat


def synthese(protocole, etape5, etape11, rapports, etape_10=None, etape_11=None, etape_15=None, details=None, fiche=None,
             chemin=PROTOCOLE):
    """Les répétitions côte à côte et la grille de lecture. La synthèse de l'étape 11 fait le tableau des trois
    traitements, avec ses quatre conditions; cette étape y ajoute la taille des lots, la grille de l'étape 15 pour
    chacun des deux exports face à la référence, la lecture de l'étape et, à côté, les durées par instant. `etape_10`,
    `etape_11`, `etape_15` : les synthèses publiées de ces étapes, rappelées à côté; `details` : le détail publié de
    chaque rapport, dans le même ordre; `fiche` : la fiche des modèles exportés, dont la synthèse reprend la forme et
    les unités de calcul. Rien ne dépend du moment où la synthèse est faite : relue, elle redonne le même fichier."""
    fusion = protocole_du_flux(protocole, etape11)
    resultat = flux.synthese(fusion, etape5, rapports, None, etape_10, chemin)
    if resultat.get("materiel_de_la_reference") is None:
        resultat.pop("materiel_de_la_reference", None)      # aucun traitement de cette étape n'utilise les poids PyTorch
    lire_plusieurs_traitements(resultat, protocole, fusion, rapports, details)
    if fiche:
        resultat["modeles"] = {
            "fichier": f"{protocole['mesure']['dossier']}/{protocole['mesure']['modeles']}", "lot": fiche["lot"],
            "exports": {export: {etape: {cle: modele.get(cle) for cle in ("passage", "entree", "sortie", "unites_de_calcul")}
                                 for etape, modele in etapes.items()} for export, etapes in fiche["modeles"].items()}}
    for cle, rappel in (("etape_11", rappel_de_l_etape_11(protocole, etape_11)),
                        ("etape_15", rappel_de_l_etape_15(protocole, etape_15))):
        if rappel:
            resultat[cle] = rappel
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
    attendus, verifies = verdicts_hors_ligne(protocole, etape11, etape5, racine)[1], 0
    for rapport, detail in publies:
        ecarts, nombre = flux.ecarts_avec_le_detail(rapport, detail, attendus, budget, periode, decimales)
        if ecarts:
            raise Arret("le détail publié ne redonne pas le rapport : " + "; ".join(ecarts[:5]))
        verifies += nombre
    decoupage, e11, e15 = Path(racine) / etape5["mesure"]["decoupage"], protocole["etape_11"], protocole["etape_15"]

    def lue(fichier):
        return json.loads(fichier.read_text()) if fichier.exists() else None
    resultat = synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                        lue(decoupage / fusion["etape_10"]["dossier"] / etape10["mesure"]["synthese"]),
                        lue(decoupage / e11["dossier"] / e11["synthese"]),
                        lue(decoupage / e15["dossier"] / e15["synthese"]),
                        [detail for _, detail in publies], lire_la_fiche(protocole, etape5, racine), chemin)
    (dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["synthese"]).write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
