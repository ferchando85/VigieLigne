"""Cycle MLOps : vigilance du modèle en service -> décision -> promotion, retour arrière ou demande de
réentraînement. Tout se rejoue sans GPU, à partir des détections enregistrées par scripts/inferer_derive.py.

C'est un cycle démontré en laboratoire : le « flux de production » est un tirage de passages de test de ConveyorAD
(avec remise, graine fixe), l'« inspecteur » qui confirme ou corrige les verdicts est la vérité terrain du jeu de
données, livrée avec retard, et la dérive vient des conditions non nominales du jeu de données puis de
perturbations synthétiques déclarées. Ce n'est pas une vigilance en production.

Déroulement (classe Cycle) :
  preparer   : la version initiale passe la porte de qualité et devient champion; la période de rodage fixe la
               référence (signaux sans étiquette, puis comptes de pièces mal jugées quand les étiquettes arrivent);
  proposer   : une version candidate est enregistrée (challenger), jugée par la porte, promue ou refusée;
  vigiler    : une fenêtre de pièces est jugée par le champion et comparée à la référence;
  decider    : le Gardien (inspection/decision.py) dit quoi faire;
  appliquer  : le registre déplace les alias, ou une demande de réentraînement est ouverte;
  conclure   : le rapport du scénario.
Les réglages viennent de configs/cycle_mlops.toml, écrit et versionné avant de lancer le scénario.

Second scénario (configs/cycle_reentrainement.toml, écrit avant tout entraînement) : un nouveau type de défaut
arrive, et la boucle se ferme. Le flux vient de réservoirs de passages (inspection/arrivee.py) au lieu des
conditions et des perturbations; une demande de réentraînement est suivie d'effet :
  reentrainer : après l'attente fixée, le cycle assemble le jeu de réentraînement (les passages arrivés que
                l'inspecteur a étiquetés, jamais un passage de test), le confie au « réentraîneur » qu'on lui a
                donné, remesure le champion sur la validation de la nouvelle version, et présente celle-ci à la
                porte de qualité;
  nouveau rodage : si elle est promue, les pièces suivantes forment une nouvelle référence.
Le réentraîneur est fourni par scripts/cycle_mlops.py : il lance l'entraînement pour de bon, ou relit celui
qui a été fait et vérifie que le jeu assemblé est bien celui qui l'a entraîné.
"""
import gzip
import json
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np

from .arrivee import jeu_de_reentrainement, passages_arrives, passages_du_reservoir
from .chemins import RACINE, RESULTATS
from .conveyorad import groupe_physique
from .decision import DEMANDE_REENTRAINEMENT, RETOUR_ARRIERE, RETOUR_AU_CALME, Gardien
from .derive import ALARME, AVERTISSEMENT, GRAVITE, HAUSSE, NORMAL, comparer_proportion
from .passage import INFINI, NOK, NON_CONCLUANT, OK
from .perturbations import ORIGINE
from .porte import juger, mesurer_candidat
from .registre import CHAMPION, PRECEDENT, commit_actuel, empreinte_donnees, maintenant
from .vigilance import (NOK_ACCEPTEES, OK_REJETEES, PART_NOK, PART_NON_CONCLUANT, SCORE_PIECE, SIGNAUX_DE_DERIVE,
                        SIGNAUX_IMAGE, Reference, compter_etiquetees, constater, mesurer_etiquettes, mesurer_fenetre,
                        mesurer_piece, signaux_en_rodage)

REGLAGES = RACINE / "configs" / "cycle_mlops.toml"
# les scénarios du dépôt : « mlops » (dérive, challenger refusé, retour arrière) et « reentrainement » (un nouveau
# défaut arrive, le cycle réentraîne). Le second emprunte ses seuils au premier.
SCENARIOS = {"mlops": REGLAGES, "reentrainement": RACINE / "configs" / "cycle_reentrainement.toml"}
SECTIONS_DE_SEUILS = ("registre", "porte", "vigilance", "decision")
DOSSIER_CYCLE = "cycle"                 # sous resultats/<découpage>/ : les mesures du cycle
CONDITION_NOMINALE = "nominal"
RODAGE = "rodage"
SOURCES = ("nominal", "conditions", "perturbations")
SOURCE_RESERVOIRS = "reservoirs"        # second scénario : chaque phase nomme ses réservoirs de passages
REENTRAINEMENT = "reentrainement"       # évènement : le réentraînement qu'une demande a déclenché
FICHIERS = {"scenario": "scenario.json", "fenetres": "fenetres.json", "pieces": "pieces.json.gz",
            "sensibilite": "sensibilite.json", "demandes": "demandes_reentrainement.json"}
# les types d'évènements du journal, écrits en clair (graphiques, tableau de bord, pages)
# le nom d'une version de configs/cycle_mlops.toml, tel qu'on l'écrit dans les pages et sur les graphiques
LIBELLES_VERSION = {"publiee": "publiée", "ecourtee": "écourtée", "deregle": "déréglée",
                    "depart": "de départ", "reentrainee": "réentraînée"}
LIBELLES_EVENEMENT = {"promotion": "promotion", "attente": "promotion en attente", "reference": "référence fixée",
                      "avis": "avis", "alerte": "alerte",
                      "retour_au_calme": "retour au calme", "demande_reentrainement": "demande de réentraînement",
                      "refus": "refus de la porte de qualité", "promotion_forcee": "promotion forcée",
                      "retour_arriere": "retour arrière automatique", REENTRAINEMENT: "réentraînement lancé"}
# Ces évènements ont lieu avant la première pièce de la fenêtre qu'ils portent; les autres, après sa dernière pièce.
AVANT_LA_FENETRE = ("promotion", "promotion_forcee", "refus", "attente", "reference", REENTRAINEMENT)


def avant_la_fenetre(evenement):
    """L'évènement a-t-il lieu avant la première pièce de sa fenêtre ? La référence du rodage initial est fixée
    avant la fenêtre 1; celle d'un nouveau rodage (second scénario) l'est après la dernière pièce de sa fenêtre."""
    return evenement["type"] in AVANT_LA_FENETRE and not (evenement["type"] == "reference" and evenement["fenetre"] > 0)


def charger_reglages(fichier=REGLAGES):
    """Les réglages d'un scénario. Un scénario peut emprunter ses seuils à un autre fichier (« scenario.seuils ») :
    les sections « registre », « porte », « vigilance » et « decision » viennent alors de ce fichier, telles
    quelles, et le scénario n'a pas le droit de les réécrire."""
    with open(fichier, "rb") as f:
        reglages = tomllib.load(f)
    emprunt = reglages.get("scenario", {}).get("seuils")
    if emprunt:
        reecrites = sorted(set(SECTIONS_DE_SEUILS) & set(reglages))
        if reecrites:
            raise ValueError(f"{Path(fichier).name} emprunte ses seuils à {emprunt} et ne peut pas réécrire : "
                             + ", ".join(reecrites))
        with open(Path(fichier).parent / emprunt, "rb") as f:
            seuils = tomllib.load(f)
        reglages.update({section: seuils[section] for section in SECTIONS_DE_SEUILS})
        reglages.setdefault("perturbations", {})
    return reglages


def dossier_du_scenario(reglages):
    """Le dossier des mesures du scénario, sous resultats/<découpage>/."""
    return reglages.get("scenario", {}).get("dossier", DOSSIER_CYCLE)


def charger_brut_cycle(decoupage, version, lot, racine=RESULTATS, dossier=DOSSIER_CYCLE):
    """Relit resultats/<découpage>/<dossier>/brut/<version>_<lot>.json.gz (lot : « val », « flux »...)."""
    chemin = Path(racine) / decoupage / dossier / "brut" / f"{version}_{lot}.json.gz"
    with gzip.open(chemin, "rt", encoding="utf-8") as f:
        return json.load(f)


def versions_du_scenario(reglages):
    """Noms des versions que le scénario met en jeu, dans l'ordre : le champion initial, puis les versions
    présentées à la porte de qualité ou promues à dessein."""
    noms = [reglages["scenario"]["champion_initial"]]
    noms += [p[c] for p in reglages["scenario"]["phases"] for c in ("challenger", "promotion_forcee") if p.get(c)]
    return list(dict.fromkeys(noms))


def charger_versions(reglages, decoupage, racine=RESULTATS, options=None):
    """{nom: VersionRejouee} pour les versions du scénario, à partir des détections enregistrées.
    options : les réglages d'une autre version de la chaîne que la première (voir VersionRejouee)."""
    versions, lus, dossier = {}, {}, dossier_du_scenario(reglages)
    for nom in versions_du_scenario(reglages):
        decrite = reglages["versions"][nom]
        source = decrite.get("detections", nom)
        if source not in lus:
            lus[source] = (charger_brut_cycle(decoupage, source, "val", racine, dossier),
                           charger_brut_cycle(decoupage, source, "flux", racine, dossier))
        versions[nom] = VersionRejouee(nom, *lus[source], seuil=decrite.get("seuil"), options=options)
    return versions


class VersionRejouee:
    """Une version de la chaîne telle que le cycle la rejoue : ses détections enregistrées sur la validation et sur
    le flux, son seuil (choisi sur la validation seulement) et les pièces qu'elle a déjà jugées.
    options : les réglages de chaine.analyser_vue propres à une autre version de la chaîne que la première
    (chaine.reglages_de_la_version). Le seuil est alors choisi, et chaque pièce jugée, avec ces réglages."""

    def __init__(self, nom, validation, flux, seuil=None, options=None):
        self.nom, self.meta, self.options = nom, flux["meta"], dict(options or {})
        self.validation = mesurer_candidat(validation["vues"], seuil=seuil, **self.options)
        # sans pièce défectueuse notée en validation, aucun seuil n'existe : la version ne déclare jamais NOK
        self.seuil = INFINI if self.validation["seuil"] is None else self.validation["seuil"]
        self._vues, self._pieces = {}, {}
        for vue in flux["vues"]:
            self._vues.setdefault((vue.get("variante", ORIGINE), vue["cle"]), []).append(vue)

    def variantes(self):
        """Les variantes du flux enregistré : « origine » d'abord, puis les perturbations."""
        return sorted({variante for variante, _ in self._vues}, key=lambda v: (v != ORIGINE, v))

    def passages(self, variante=ORIGINE, nominal=None):
        """Clés des passages enregistrés sous une variante. nominal=True : condition nominale seulement;
        nominal=False : conditions non nominales seulement."""
        return sorted(cle for (v, cle), vues in self._vues.items() if v == variante
                      and (nominal is None or (vues[0]["condition"] == CONDITION_NOMINALE) == nominal))

    def piece(self, variante, cle):
        """Verdict et signaux de la pièce, comme la ligne les mesurerait : sans la vérité terrain."""
        if (variante, cle) not in self._pieces:
            if (variante, cle) not in self._vues:
                raise KeyError(f"la version « {self.nom} » n'a pas été inférée sur {cle} (variante « {variante} ») : "
                               "voir scripts/inferer_derive.py")
            self._pieces[(variante, cle)] = mesurer_piece(self._vues[(variante, cle)], self.seuil, **self.options)
        return self._pieces[(variante, cle)]

    def verite(self, variante, cle):
        """Ce que l'inspecteur dira de cette pièce, plus tard : l'étiquette du jeu de données."""
        return self._vues[(variante, cle)][0]["etiquette"]

    def condition(self, variante, cle):
        return self._vues[(variante, cle)][0]["condition"]


def fiche_version(nom, reglages, version, decoupage, resultats=RESULTATS):
    """La fiche d'une version, écrite dans le registre : poids, entraînements (réglages, mesures, empreinte des
    données, commit), seuil et mesures de validation. Un entraînement antérieur au registre n'a pas noté son
    commit : la fiche le dit au lieu de l'inventer. Une version du second scénario nomme le découpage qui l'a
    entraînée (« decoupage ») : ses entraînements et l'empreinte de ses données sont lus là."""
    decrite = reglages["versions"][nom]
    decoupage = decrite.get("decoupage", decoupage)
    try:
        empreinte = empreinte_donnees(decoupage)
    except OSError:                                             # découpage d'essai, sans fichier dans configs/
        empreinte = None
    entrainements = {}
    for etape in ("etape1", "etape2"):
        fichier = Path(resultats) / decoupage / f"entrainement_{decrite[etape]}.json"
        if not fichier.exists():
            continue
        e = json.loads(fichier.read_text())
        entrainements[etape] = {
            "poids": f"{decrite[etape]}.pt", "epoques_demandees": e.get("epoques_demandees"),
            "epoques_faites": e.get("epoques_faites"), "taille": e.get("taille"), "graine": e.get("graine"),
            "appareil": e.get("appareil"), "date": e.get("date"),
            "validation_map50": (e.get("validation") or {}).get("map50"), "test_map50": (e.get("test") or {}).get("map50"),
            "empreinte_donnees": e.get("empreinte_donnees"),
            "commit": (e.get("code") or {}).get("commit") or "non noté (entraînement antérieur au registre)"}
    return {"nom": nom, "description": decrite["description"], "decoupage": decoupage,
            "poids": {etape: f"{decrite[etape]}.pt" for etape in ("etape1", "etape2")},
            "entrainements": entrainements, "empreinte_donnees": empreinte, "code": version.meta.get("code"),
            "inference": {c: version.meta.get(c) for c in ("appareil", "date", "versions")},
            "seuil": version.validation["seuil"], "validation": version.validation}


def planifier(reglages, nominaux, conditions):
    """Le flux du scénario, tiré une fois pour toutes par la graine : la période de rodage, puis les fenêtres de
    chaque phase. Il ne dépend d'aucune décision : deux exécutions jugent les mêmes pièces dans le même ordre."""
    alea = np.random.default_rng(reglages["scenario"]["graine"])
    taille = reglages["vigilance"]["taille_fenetre"]

    def tirer(reservoir, nombre, variante=ORIGINE):
        if not reservoir:
            raise ValueError("aucun passage enregistré pour cette source du flux")
        return [(variante, reservoir[int(i)]) for i in alea.integers(0, len(reservoir), nombre)]

    rodage = tirer(nominaux, reglages["vigilance"]["pieces_reference"])
    fenetres = []
    for phase in reglages["scenario"]["phases"]:
        if phase["source"] not in SOURCES:
            raise ValueError(f"source inconnue pour la phase « {phase['nom']} » : {phase['source']}")
        for rang in range(phase["fenetres"]):
            variante = ORIGINE
            if phase["source"] == "perturbations":
                variante = phase["perturbations"][rang % len(phase["perturbations"])]
            reservoir = conditions if phase["source"] == "conditions" else nominaux
            fenetres.append({"numero": len(fenetres) + 1, "phase": phase["nom"], "source": phase["source"],
                             "variante": variante, "pieces": tirer(reservoir, taille, variante),
                             "challenger": phase.get("challenger") if rang == 0 else None,
                             "promotion_forcee": phase.get("promotion_forcee") if rang == 0 else None})
    return rodage, fenetres


def planifier_par_reservoirs(reglages, decoupage):
    """Le flux du second scénario, tiré une fois pour toutes par la graine : la période de rodage, puis les
    fenêtres de chaque phase. Chaque phase nomme ses réservoirs de passages (inspection/arrivee.py). Le tirage se
    fait par permutations : les passages de la phase sont parcourus en entier dans un ordre tiré au hasard, puis de
    nouveau dans un autre ordre. Tout passage d'une phase assez longue passe donc au moins une fois, et le jeu de
    réentraînement ne dépend pas d'un coup de chance. Le plan ne dépend d'aucune décision."""
    scenario = reglages["scenario"]
    if scenario.get("tirage") != "permutations":
        raise ValueError(f"tirage inconnu pour un flux par réservoirs : {scenario.get('tirage')!r}")
    alea = np.random.default_rng(scenario["graine"])
    taille = reglages["vigilance"]["taille_fenetre"]

    def tirer(noms, nombre):
        reservoir = [cle for nom in noms for cle in passages_du_reservoir(reglages["reservoirs"][nom], decoupage)]
        if not reservoir:
            raise ValueError(f"aucun passage dans les réservoirs {noms}")
        tires = []
        while len(tires) < nombre:
            tires += [reservoir[int(i)] for i in alea.permutation(len(reservoir))]
        return [(ORIGINE, cle) for cle in tires[:nombre]]

    rodage = tirer(scenario["rodage"], reglages["vigilance"]["pieces_reference"])
    fenetres = []
    for phase in scenario["phases"]:
        pieces = tirer(phase["reservoirs"], phase["fenetres"] * taille)
        for rang in range(phase["fenetres"]):
            fenetres.append({"numero": len(fenetres) + 1, "phase": phase["nom"], "source": SOURCE_RESERVOIRS,
                             "variante": ORIGINE, "pieces": pieces[rang * taille:(rang + 1) * taille],
                             "challenger": None, "promotion_forcee": None})
    return rodage, fenetres


def _mesures_a_plat(signaux, etiquettes=None, comptes=None):
    """Les mesures d'une fenêtre sous forme de nombres, pour accompagner un évènement dans le registre."""
    plat = {}
    for nom, m in signaux.items():
        if m.get("valeur") is not None:
            plat[f"{m['methode']}_{nom}"] = m["valeur"]
    for nom, m in (etiquettes or {}).items():
        plat[nom], plat[f"{nom}_sur"] = m["cas"], m["total"]
    if comptes:
        plat["pieces_etiquetees"] = comptes["pieces"]
    return plat


class Cycle:
    """Le cycle complet sur un flux rejoué. `versions` : {nom: VersionRejouee}; `fiches` : {nom: fiche};
    `registre` : RegistreMemoire ou Registre (MLflow); `journal` : JournalCycle (SQLite).
    Second scénario : `decoupage` est le contenu du découpage dérivé (ses passages retenus sont les seuls
    entraînables) et `reentraineur` la fonction qui entraîne, ou relit, la version qu'une demande réclame :
    reentraineur(jeu, nom du champion) -> {"version": VersionRejouee, "fiche": {...}, "revalidation": détections
    du champion sur la validation de la nouvelle version, "entrainement": {...}}."""

    def __init__(self, reglages, versions, registre, journal, fiches=None, dire=print, decoupage=None,
                 reentraineur=None):
        self.reglages, self.versions, self.registre, self.journal = reglages, versions, registre, journal
        self.decoupage, self.reentraineur = decoupage, reentraineur
        self.entrainables = set(passages_arrives(decoupage)) if decoupage and decoupage.get("arrivee") else set()
        # second scénario : le réentraînement en attente, ceux qui ont eu lieu, le rodage d'une nouvelle
        # référence, et la référence dont les étiquettes ne sont pas encore toutes arrivées
        self.attente, self.reentrainements, self.rodage_en_cours, self.reference_a_etiqueter = None, [], None, None
        self.references = []
        self.fiches = fiches or {nom: {"nom": nom, "description": reglages["versions"][nom]["description"]}
                                 for nom in versions}
        self.dire = dire
        self.niveaux = reglages["vigilance"]["niveaux"]
        decision = reglages["decision"]
        self.gardien = Gardien(decision["fenetres_alarme"], decision["fenetres_calme"], decision["fenetres_gel"],
                               decision["fenetres_derive_persistante"])
        self.noms = {}                          # numéro de version dans le registre -> nom
        self.jugements, self.faites, self.demandes, self.pieces, self._verites = [], [], [], [], {}
        self.numero_piece, self.debut_version, self.debut_suivi, self.debut_episode = 0, 1, 1, None
        self.reference, self.rodage, self.plan, self.arret = None, [], [], None

    # ---------------------------------------------------------------- préparation

    def preparer(self):
        """Champion initial par la porte de qualité, puis période de rodage : la référence."""
        initial = self.versions[self.reglages["scenario"]["champion_initial"]]
        if "reservoirs" in self.reglages:
            self.rodage, self.plan = planifier_par_reservoirs(self.reglages, self.decoupage)
        else:
            self.rodage, self.plan = planifier(self.reglages, initial.passages(nominal=True), initial.passages(nominal=False))
        self.proposer(initial.nom, fenetre=0)
        champion = self.registre.version(CHAMPION)
        if champion is None and REENTRAINEMENT in self.reglages:
            # second scénario, point 7 du protocole : le modèle de départ n'entre pas en service, le scénario s'arrête
            # là, et c'est ce qui est publié. Aucune pièce n'est jugée : il n'y a ni rodage ni fenêtre.
            self.arret = {"raison": "le modèle de départ n'a pas passé la porte de qualité du premier champion : "
                                    "il n'entre pas en service et le scénario s'arrête avant la première pièce",
                          "motifs": list(self.jugements[-1]["motifs"])}
            self.plan = []
            self.dire("scénario arrêté : " + " ; ".join(self.arret["motifs"]))
            return self.plan
        if champion is None:
            raise RuntimeError("la version initiale n'a pas passé la porte de qualité : " +
                               " ; ".join(self.jugements[-1]["motifs"]))
        jugees = [self._inspecter(variante, cle, 0, RODAGE) for variante, cle in self.rodage]
        for piece in jugees:                    # le rodage est terminé : toutes ses étiquettes sont arrivées
            self._etiqueter(piece["numero"])
        self.reference = Reference([p["mesure"] for p in jugees], self.reglages["vigilance"]["classes_psi"])
        self.reference.etiquettes = compter_etiquetees(self.journal.etiquetees(champion, 1, len(jugees)))
        self.debut_suivi = self.debut_version = self.numero_piece + 1
        self.references.append({"fenetre": 0, "version": champion, "pieces": [1, len(jugees)], "reference": self.reference})
        self.registre.noter("reference", f"période de rodage : {len(jugees)} pièces jugées par la version {champion}",
                            0, dict(self.reference.etiquettes), version=champion)
        self.dire(f"référence fixée sur {len(jugees)} pièces ({self.reference.images} images)")
        return self.plan

    # ---------------------------------------------------------------- versions

    def proposer(self, nom, fenetre, forcee=False, reference=None, reponse=False):
        """Une version candidate : enregistrée (elle devient le challenger), jugée par la porte de qualité, puis
        promue ou refusée avec le motif. forcee=True : promue quoi qu'ait dit la porte; le scénario le fait une
        fois, à dessein, et l'évènement le dit.
        Second scénario. `reference` : les mesures du champion à comparer quand ce ne sont pas celles de sa propre
        validation (le champion remesuré sur la validation, plus grande, de la version réentraînée). reponse=True :
        la version répond à une demande de réentraînement; le Gardien peut la laisser entrer pendant l'alarme."""
        candidate, fiche = self.versions[nom], self.fiches[nom]
        entrainements = fiche.get("entrainements") or {}
        seuil = candidate.validation["seuil"]
        parametres = {"nom": nom, "seuil": None if seuil is None else round(seuil, 4),
                      **{f"poids_{e}": p for e, p in (fiche.get("poids") or {}).items()},
                      **{f"epoques_{e}": t["epoques_faites"] for e, t in entrainements.items()
                         if t.get("epoques_faites") is not None}}
        metriques = {f"validation_{c}": v for c, v in candidate.validation.items() if c not in ("passages", "seuil_impose")}
        metriques.update({f"{e}_{c}": t[c] for e, t in entrainements.items()
                          for c in ("validation_map50", "test_map50") if t.get(c) is not None})
        numero = self.registre.enregistrer(nom, fiche, parametres, metriques)
        self.noms[numero] = nom
        tenant = self.registre.version(CHAMPION)
        remesure = tenant is not None and reference is not None
        reference = None if tenant is None else reference or self.versions[self.noms[tenant]].validation
        jugement = {"version": numero, "nom": nom, "contre": tenant, "fenetre": fenetre,
                    "candidat": candidate.validation, "champion": reference,
                    **juger(candidate.validation, reference, self.reglages["porte"])}
        if remesure:
            jugement["champion_remesure"] = True
        mesures = {c: v for c, v in candidate.validation.items() if c not in ("passages", "seuil_impose")}
        permise = self.gardien.promotion_permise(reponse_a_la_demande=True) if reponse else self.gardien.promotion_permise()
        if jugement["accepte"] and (tenant is None or permise):
            motif = "premier champion : minimums de la porte respectés" if tenant is None else "porte de qualité passée"
            if reponse and tenant is not None:
                motif += " par la version réentraînée que la demande attendait"
            self.registre.promouvoir(numero, motif, fenetre=fenetre, mesures=mesures)
            jugement["suite"] = "promue"
            self._changer_de_version(tenant)
        elif jugement["accepte"]:
            self.registre.noter("attente", "porte de qualité passée, mais aucune promotion automatique pendant un gel "
                                           "ou tant que la ligne n'est pas revenue au calme", fenetre, mesures, version=numero)
            jugement["suite"] = "en attente"
        else:
            self.registre.refuser(numero, " ; ".join(jugement["motifs"]), fenetre, mesures)
            jugement["suite"] = "refusée"
        if forcee and self.registre.version(CHAMPION) != numero:
            self.registre.promouvoir(numero, f"version promue à dessein pour la démonstration (porte : {jugement['suite']})",
                                     forcee=True, fenetre=fenetre, mesures=mesures)
            jugement["suite"] += ", puis promue de force"
            self._changer_de_version(tenant)
        self.jugements.append(jugement)
        self.dire(f"version {numero} « {nom} » : {jugement['suite']}"
                  + ("" if jugement["accepte"] else " (" + " ; ".join(jugement["motifs"]) + ")"))
        return jugement

    def presenter(self, plan):
        """Au début d'une fenêtre : la version que le scénario présente à la porte de qualité, puis celle qu'il
        promeut de force. Renvoie les jugements de la porte."""
        jugements = []
        if self.reentrainement_attendu(plan["numero"]):
            jugement = self.reentrainer(plan["numero"])
            jugements += [jugement] if jugement else []
        if plan.get("challenger"):
            jugements.append(self.proposer(plan["challenger"], plan["numero"]))
        if plan.get("promotion_forcee"):
            jugements.append(self.proposer(plan["promotion_forcee"], plan["numero"], forcee=True))
        return jugements

    # ---------------- second scénario : le réentraînement qu'une demande a réclamé

    def reentrainement_attendu(self, fenetre):
        """Un réentraînement doit-il être lancé au début de cette fenêtre ?"""
        return self.attente is not None and fenetre >= self.attente["presentation"]

    def passages_arrives(self):
        """Les passages entraînables déjà passés dans le flux : (tous, ceux que l'inspecteur a étiquetés)."""
        arrives = {p["passage"] for p in self.pieces if p["passage"] in self.entrainables}
        return arrives, {p["passage"] for p in self.pieces if p["passage"] in arrives and p["inspecteur"] is not None}

    def reentrainer(self, fenetre):
        """Le réentraînement réclamé par la demande en attente. Le cycle assemble le jeu de données (le découpage
        de départ, plus les passages arrivés que l'inspecteur a étiquetés; un passage de test y est refusé), le
        confie au réentraîneur, remesure le champion sur la validation de la nouvelle version avec le seuil qu'il a
        en service, puis présente la nouvelle version à la porte de qualité. Renvoie le jugement de la porte, ou
        None si aucun passage arrivé n'est étiqueté : il n'y aurait rien de nouveau à apprendre."""
        regle, attente, self.attente = self.reglages[REENTRAINEMENT], self.attente, None
        tenant = self.registre.version(CHAMPION)
        champion = self.versions[self.noms[tenant]]
        arrives, etiquetes = self.passages_arrives()
        if not etiquetes:
            self.registre.noter(REENTRAINEMENT, f"demande n° {attente['demande']} : aucun passage arrivé n'est étiqueté, "
                                                "il n'y a rien de nouveau à apprendre; aucun entraînement n'est lancé",
                                fenetre, {"passages_ajoutes": 0}, demande=attente["demande"], version=tenant)
            self.dire(f"fenêtre {fenetre} : réentraînement sans objet, aucun passage arrivé n'est étiqueté")
            return None
        jeu = jeu_de_reentrainement(self.decoupage, etiquetes, regle["decoupage"])
        nom = regle["version"]
        self.dire(f"fenêtre {fenetre} : réentraînement, {len(etiquetes)} passages arrivés et étiquetés rejoignent "
                  f"les données de la version {tenant}")
        produit = self.reentraineur(jeu, champion.nom)
        self.versions[nom], self.fiches[nom] = produit["version"], produit["fiche"]
        remesure = mesurer_candidat(produit["revalidation"]["vues"], seuil=champion.seuil, **champion.options)
        bilan = {"numero": len(self.reentrainements) + 1, "date": maintenant(), "demande": attente["demande"],
                 "fenetre": fenetre, "version_en_service": {"numero": tenant, "nom": champion.nom},
                 "decoupage": jeu["name"], "empreinte_donnees": empreinte_donnees(jeu),
                 "passages": {p: len(jeu["splits"][p]) for p in ("train", "val", "test")},
                 "passages_ajoutes": {p: [c for c in self.decoupage["arrivee"][p] if c in etiquetes]
                                      for p in ("train", "val")},
                 "passages_arrives_sans_etiquette": sorted(arrives - etiquetes),
                 "passages_pas_encore_arrives": sorted(self.entrainables - arrives),
                 "entrainement": produit.get("entrainement"), "champion_remesure": remesure}
        self.registre.noter(REENTRAINEMENT, f"demande n° {attente['demande']} : version « {nom} » entraînée avec "
                                            f"{len(etiquetes)} passages arrivés et étiquetés, en plus des données "
                                            f"de la version {tenant}",
                            fenetre, {"passages_ajoutes": len(etiquetes), "passages_entrainement": bilan["passages"]["train"],
                                      "passages_validation": bilan["passages"]["val"]},
                            demande=attente["demande"], version=tenant, decoupage=jeu["name"])
        jugement = self.proposer(nom, fenetre, reference=remesure,
                                 reponse=bool(regle.get("promotion_pendant_l_alarme")))
        bilan["version"], bilan["suite"] = jugement["version"], jugement["suite"]
        if self.registre.version(CHAMPION) == jugement["version"] and regle.get("nouveau_rodage"):
            # la référence décrivait l'ancienne version : les pièces suivantes en forment une nouvelle
            self.rodage_en_cours = {"premiere_piece": self.numero_piece + 1, "mesures": []}
        self.reentrainements.append(bilan)
        return jugement

    def _avancer_le_rodage(self, fenetre, champion):
        """À la fin d'une fenêtre de rodage : dès que la période est complète, la nouvelle référence est fixée. Ses
        comptes avec étiquettes restent ceux de l'ancienne référence tant que les étiquettes des pièces de ce rodage
        ne sont pas toutes arrivées."""
        rodage, nombre = self.rodage_en_cours, self.reglages["vigilance"]["pieces_reference"]
        if len(rodage["mesures"]) < nombre:
            return
        ancienne, debut = self.reference, rodage["premiere_piece"]
        self.reference = Reference(rodage["mesures"][:nombre], self.reglages["vigilance"]["classes_psi"])
        self.reference.etiquettes = ancienne.etiquettes
        self.references.append({"fenetre": fenetre, "version": champion, "pieces": [debut, debut + nombre - 1],
                                "reference": self.reference})
        self.rodage_en_cours = None
        self.reference_a_etiqueter = {"debut": debut, "fin": debut + nombre - 1, "version": champion}
        self.registre.noter("reference", f"nouveau rodage : {nombre} pièces jugées par la version {champion}; les "
                                         "signaux sans étiquette sont de nouveau comparés", fenetre, {}, version=champion,
                            partie="signaux")
        self.dire(f"fenêtre {fenetre} : nouvelle référence fixée sur {nombre} pièces de la version {champion}")

    def _fixer_les_etiquettes_de_reference(self, fenetre):
        """Les étiquettes des pièces du nouveau rodage sont-elles toutes arrivées ? Alors les comptes de pièces mal
        jugées de la référence deviennent ceux de ce rodage."""
        attente = self.reference_a_etiqueter
        if attente is None:
            return
        pieces = self.pieces[attente["debut"] - 1:attente["fin"]]
        if all(p["inspecteur"] is not None for p in pieces):
            self.reference.etiquettes = compter_etiquetees([(p["verdict"], p["inspecteur"]) for p in pieces])
            self.reference_a_etiqueter = None
            self.registre.noter("reference", "étiquettes du nouveau rodage toutes arrivées : les comptes de pièces mal "
                                             "jugées de la référence sont fixés", fenetre,
                                dict(self.reference.etiquettes), version=attente["version"], partie="etiquettes")

    def _reprendre_la_reference(self, version):
        """Après un retour arrière : un rodage en cours est abandonné, et la référence redevient celle de la
        version reprise."""
        self.rodage_en_cours = self.reference_a_etiqueter = None
        for ancienne in reversed(self.references):
            if ancienne["version"] == version:
                self.reference = ancienne["reference"]
                return

    def _changer_de_version(self, ancien):
        """Les pièces suivantes sont jugées par une autre version : les mesures avec étiquettes repartent de là."""
        self.debut_version = self.numero_piece + 1
        if ancien is not None:                  # une première mise en service ne remplace rien : pas de gel
            self.gardien.changement_de_version()

    # ---------------------------------------------------------------- pièces et étiquettes tardives

    def _inspecter(self, variante, cle, fenetre, phase):
        """Une pièce du flux : jugée par le champion, notée au journal. L'étiquette d'une pièce plus ancienne
        arrive au même moment (retard fixé dans les réglages)."""
        self.numero_piece += 1
        numero, champion = self.numero_piece, self.registre.version(CHAMPION)
        version = self.versions[self.noms[champion]]
        mesure = version.piece(variante, cle)
        self.journal.noter_piece(numero, mesure, fenetre, phase, champion, variante, cle)
        self._verites[numero] = version.verite(variante, cle)
        self.pieces.append({"piece": numero, "fenetre": fenetre, "phase": phase, "version": champion,
                            "variante": variante, "passage": cle, "condition": version.condition(variante, cle),
                            "verdict": mesure["verdict"], "score": mesure["score"], "images": mesure["images"],
                            "inspecteur": None, "etiquetee_a": None,
                            **({"entrainable": cle in self.entrainables} if self.entrainables else {})})
        ancienne = numero - self.reglages["vigilance"]["etiquettes"]["retard_pieces"]
        if phase != RODAGE and ancienne >= self.debut_suivi:
            self._etiqueter(ancienne)
        return {"numero": numero, "mesure": mesure}

    def _etiqueter(self, numero):
        """L'inspecteur confirme ou corrige le verdict de la pièce `numero` (ici : la vérité du jeu de données)."""
        self.journal.etiqueter(numero, self._verites[numero], self.numero_piece)
        self.pieces[numero - 1].update(inspecteur=self._verites[numero], etiquetee_a=self.numero_piece)

    # ---------------------------------------------------------------- une fenêtre

    def vigiler(self, plan):
        """Une fenêtre de pièces jugée par le champion : signaux sans étiquette comparés à la référence, puis
        mesures réelles sur la fenêtre mobile des pièces étiquetées de cette version."""
        champion = self.registre.version(CHAMPION)
        jugees = [self._inspecter(variante, cle, plan["numero"], plan["phase"]) for variante, cle in plan["pieces"]]
        self._fixer_les_etiquettes_de_reference(plan["numero"])
        en_rodage = self.rodage_en_cours is not None            # second scénario : une nouvelle référence se constitue
        if en_rodage:
            self.rodage_en_cours["mesures"] += [p["mesure"] for p in jugees]
            signaux = signaux_en_rodage([p["mesure"] for p in jugees])
        else:
            signaux = mesurer_fenetre([p["mesure"] for p in jugees], self.reference, self.niveaux)
        tardives = self.reglages["vigilance"]["etiquettes"]
        comptes = compter_etiquetees(self.journal.etiquetees(champion, self.debut_version, tardives["fenetre_mobile"]))
        etiquettes = mesurer_etiquettes(comptes, self.reference.etiquettes, self.niveaux, tardives["minimum_pieces"])
        fiches = self.pieces[jugees[0]["numero"] - 1:jugees[-1]["numero"]]
        mesure = {"numero": plan["numero"], "phase": plan["phase"], "source": plan["source"], "variante": plan["variante"],
                  "version": champion, "nom_version": self.noms[champion],
                  "premiere_piece": jugees[0]["numero"], "derniere_piece": jugees[-1]["numero"],
                  "verdicts": {v: sum(p["mesure"]["verdict"] == v for p in jugees) for v in (OK, NOK, NON_CONCLUANT)},
                  "signaux": signaux, "etiquettes": etiquettes, "etiquetees": comptes,
                  # ce qui s'est vraiment passé dans cette fenêtre : connu ici parce que c'est un rejeu, pas en direct
                  "verite": compter_etiquetees([(f["verdict"], self._verites[f["piece"]]) for f in fiches]),
                  "constat": constater(signaux, etiquettes)}
        if en_rodage:                           # le Gardien ne compte pas cette fenêtre comme calme
            mesure["rodage"] = mesure["constat"]["rodage"] = True
            self._avancer_le_rodage(plan["numero"], champion)
        return mesure

    def decider(self, mesure):
        """Le Gardien examine le constat de la fenêtre -> liste d'actions."""
        avant = self.gardien.etat
        actions = self.gardien.examiner(mesure["constat"], self.registre.version(PRECEDENT) is not None)
        if avant == NORMAL and self.gardien.etat != NORMAL:
            self.debut_episode = mesure["numero"]
        return actions

    def appliquer(self, mesure, actions):
        """Chaque action devient un évènement daté du registre; un retour arrière déplace l'alias « champion »."""
        fenetre, plat = mesure["numero"], _mesures_a_plat(mesure["signaux"], mesure["etiquettes"], mesure["etiquetees"])
        for action in actions:
            if action["action"] == RETOUR_ARRIERE:
                quittee = self.registre.version(CHAMPION)
                self.registre.revenir(action["motif"], fenetre, plat)
                self.debut_version = self.numero_piece + 1
                self._reprendre_la_reference(self.registre.version(CHAMPION))
                self.dire(f"fenêtre {fenetre} : retour arrière, de la version {quittee} à la version "
                          f"{self.registre.version(CHAMPION)} ({action['motif']})")
            elif action["action"] == DEMANDE_REENTRAINEMENT:
                demande = self._demander_reentrainement(mesure, action["motif"])
                self.registre.noter(DEMANDE_REENTRAINEMENT, action["motif"], fenetre, plat, demande=demande["numero"],
                                    version=mesure["version"])
                self.dire(f"fenêtre {fenetre} : demande de réentraînement n° {demande['numero']} ({action['motif']})")
            else:
                self.registre.noter(action["action"], action["motif"], fenetre, plat, version=mesure["version"])
                self.dire(f"fenêtre {fenetre} : {action['action']} ({action['motif']})")
            if action["action"] == RETOUR_AU_CALME:
                self.debut_episode = None
        g = self.gardien
        faite = {**mesure, "actions": actions, "etat": g.etat,
                 "compteurs": {"alarmes": g.alarmes, "derives": g.derives, "calmes": g.calmes, "gel": g.gel},
                 "alias": self.registre.alias()}
        self.faites.append(faite)
        return faite

    def _demander_reentrainement(self, mesure, motif):
        """La demande de réentraînement : ce qui a dérivé, quelles pièces sont nouvelles, quelles corrections de
        l'inspecteur sont déjà là. Elle n'entraîne rien elle-même."""
        premiere = self.debut_episode or mesure["numero"]
        episode = [p for p in self.pieces if p["fenetre"] >= premiere]
        depuis = episode[0]["piece"]
        sources = Counter(p["condition"] if p["variante"] == ORIGINE else p["variante"] for p in episode)
        demande = {"numero": len(self.demandes) + 1, "date": maintenant(), "fenetre": mesure["numero"],
                   "episode_depuis_la_fenetre": premiere,
                   "version_en_service": {"numero": mesure["version"], "nom": mesure["nom_version"]}, "motif": motif,
                   "signaux_en_alarme": mesure["constat"]["en_alarme"],
                   "pieces_de_l_episode": len(episode), "sources": dict(sorted(sources.items())),
                   "corrections": self.journal.corrections(depuis), "etiquettes_en_attente": self.journal.en_attente(depuis),
                   "suite": "réentraîner avec ces pièces une fois annotées, puis présenter la version produite à la "
                            "porte de qualité (Cycle.proposer) : mêmes passages de validation, mêmes seuils",
                   "note": "aucun réentraînement n'est lancé ici : les pièces du flux sont des passages de TEST de "
                           "ConveyorAD, et s'en servir pour entraîner fausserait les mesures publiées"}
        if self.entrainables:                   # second scénario : des passages retenus arrivent, eux seuls entraînent
            arrives, etiquetes = self.passages_arrives()
            demande["passages_entrainables"] = {"arrives_et_etiquetes": sorted(etiquetes),
                                                "arrives_sans_etiquette": sorted(arrives - etiquetes),
                                                "pas_encore_arrives": sorted(self.entrainables - arrives)}
            demande["note"] = ("les pièces de test du flux n'entrent dans aucun entraînement : seuls les passages "
                               "retenus (« arrivee »), une fois étiquetés par l'inspecteur, rejoignent le jeu de "
                               "réentraînement")
        if self.reentraineur is not None and REENTRAINEMENT in self.reglages:
            presentation = mesure["numero"] + 1 + self.reglages[REENTRAINEMENT]["attente_fenetres"]
            self.attente = {"demande": demande["numero"], "presentation": presentation}
            demande["suite"] = (f"réentraînement au début de la fenêtre {presentation}, avec les passages arrivés que "
                                "l'inspecteur aura étiquetés d'ici là; la version produite passe par la porte de "
                                "qualité (Cycle.proposer), contre le champion remesuré sur les mêmes passages")
        self.demandes.append(demande)
        return demande

    def fenetre(self, plan):
        """Une fenêtre complète : version présentée ou promue par le scénario s'il y en a une, puis vigiler, décider,
        appliquer."""
        self.presenter(plan)
        mesure = self.vigiler(plan)
        return self.appliquer(mesure, self.decider(mesure))

    def derouler(self):
        """Tout le scénario, sans orchestrateur (scripts/cycle_mlops.py fait la même chose en flux Prefect)."""
        for plan in self.preparer():
            self.fenetre(plan)
        return self.conclure()

    # ---------------------------------------------------------------- rapport

    def etapes(self):
        """Le scénario en étapes : fenêtres de suite d'une même phase jugées par une même version."""
        etapes = []
        for f in self.faites:
            if not etapes or (etapes[-1]["phase"], etapes[-1]["version"]) != (f["phase"], f["version"]):
                etapes.append({"phase": f["phase"], "version": f["version"], "nom_version": f["nom_version"],
                               "fenetres": [f["numero"], f["numero"]], "pieces": 0, "variantes": [],
                               "verdicts": {OK: 0, NOK: 0, NON_CONCLUANT: 0}, "verite": Counter(),
                               "niveaux": {NORMAL: 0, AVERTISSEMENT: 0, ALARME: 0}, "derive_forte": 0,
                               "signaux_en_alarme": Counter(), "actions": []})
            e = etapes[-1]
            e["fenetres"][1] = f["numero"]
            e["pieces"] += f["derniere_piece"] - f["premiere_piece"] + 1
            e["variantes"] += [f["variante"]] if f["variante"] not in e["variantes"] else []
            for verdict, nombre in f["verdicts"].items():
                e["verdicts"][verdict] += nombre
            e["verite"].update(f["verite"])
            e["niveaux"][f["constat"]["niveau"]] += 1
            e["derive_forte"] += f["constat"]["derive_forte"]
            e["signaux_en_alarme"].update(f["constat"]["en_alarme"])
            e["actions"] += [{"fenetre": f["numero"], **a} for a in f["actions"]]
        for e in etapes:
            e["verite"], e["signaux_en_alarme"] = dict(e["verite"]), dict(sorted(e["signaux_en_alarme"].items()))
            e["etiquetees_a_la_fin"] = self.faites[e["fenetres"][1] - 1]["etiquetees"]
        return etapes

    def conclure(self):
        """Le rapport du scénario : réglages, versions, jugements de la porte, référence, étapes, évènements."""
        rapport = self._rapport()
        if REENTRAINEMENT in self.reglages:     # second scénario : ce que la boucle fermée a fait
            rapport["meta"]["note"] += ("; un réentraînement est lancé avant la première pièce de sa fenêtre, et la "
                                        "référence d'un nouveau rodage est fixée après la dernière pièce de la sienne")
            rapport["arret"] = self.arret
            rapport["reentrainements"] = self.reentrainements
            rapport["reentrainement_en_attente"] = self.attente
            rapport["references"] = [{"fenetre": r["fenetre"], "version": r["version"],
                                      "premiere_piece": r["pieces"][0], "derniere_piece": r["pieces"][1],
                                      **r["reference"].resume()} for r in self.references]
        return rapport

    def _rapport(self):
        return {"meta": {"date": maintenant(), "code": commit_actuel(),
                         "note": "cycle démontré en laboratoire sur un flux rejoué; les promotions ont lieu avant la "
                                 "première pièce de la fenêtre indiquée, les autres évènements après sa dernière pièce"},
                "reglages": self.reglages,
                # l'empreinte des poids reste dans le registre : elle manque sur une machine qui n'a pas les poids
                "versions": {str(numero): {"nom": nom, "etat": self.registre.etat(numero),
                                           "fiche": {c: v for c, v in self.fiches[nom].items() if c != "poids_sha256"}}
                             for numero, nom in self.noms.items()},
                "porte": self.jugements,
                "reference": self.references[0]["reference"].resume() if self.references else None,
                "flux": {"pieces": len(self.pieces), "pieces_de_rodage": self.debut_suivi - 1,
                         "fenetres": len(self.faites), "taille_fenetre": self.reglages["vigilance"]["taille_fenetre"],
                         "passages_distincts": len({(p["variante"], p["passage"]) for p in self.pieces}),
                         "images": int(sum(p["images"] for p in self.pieces))},
                "etapes": self.etapes(), "evenements": self.registre.evenements, "demandes": len(self.demandes),
                "alias": self.registre.alias(),
                "etiquettes": {"corrections": len(self.journal.corrections(self.debut_suivi)),
                               "en_attente": self.journal.en_attente(self.debut_suivi),
                               "etiquetees": sum(p["inspecteur"] is not None and p["piece"] >= self.debut_suivi
                                                 for p in self.pieces)}}


def plus_petite_degradation(reference, niveaux, pieces):
    """Avec `pieces` pièces étiquetées, réparties comme pendant le rodage, combien de pièces mal jugées faut-il pour
    atteindre l'avertissement, puis l'alarme ? C'est la plus petite dégradation que les étiquettes peuvent montrer."""
    sortie = {}
    for nom, total in ((NOK_ACCEPTEES, "nok"), (OK_REJETEES, "ok")):
        n, atteints = round(pieces * reference[total] / reference["pieces"]), {}
        for k in range(n + 1):
            niveau = comparer_proportion(reference[nom], reference[total], k, n, niveaux, sens=HAUSSE)["niveau"]
            for cible in (AVERTISSEMENT, ALARME):
                if cible not in atteints and GRAVITE[niveau] >= GRAVITE[cible]:
                    atteints[cible] = k
        sortie[nom] = {"reference": [reference[nom], reference[total]], "pieces": n,
                       AVERTISSEMENT: atteints.get(AVERTISSEMENT), ALARME: atteints.get(ALARME)}
    return sortie


def sensibilite(versions, reference, reglages, tirages=200):
    """Ce que la vigilance voit, et ce qu'elle ne peut pas voir. Pour la version en service au départ : les passages
    de chaque condition de ConveyorAD, puis les passages nominaux sous chaque perturbation, comparés à la référence;
    et le taux de fausses alertes, c'est-à-dire la part de fenêtres NOMINALES tirées au hasard qui sortent de la
    référence. Pour chaque version du scénario : ce que la porte a vu, ce que deviennent les pièces de test, et ce
    que la vigilance sans étiquette en verrait. Enfin, la plus petite dégradation que les étiquettes peuvent montrer."""
    niveaux, taille = reglages["vigilance"]["niveaux"], reglages["vigilance"]["taille_fenetre"]
    version = versions[reglages["scenario"]["champion_initial"]]

    def verites(v, variante, cles):
        return compter_etiquetees([(v.piece(variante, cle)["verdict"], v.verite(variante, cle)) for cle in cles])

    def ligne(variante, cles):
        pieces = [version.piece(variante, cle) for cle in cles]
        signaux = mesurer_fenetre(pieces, reference, niveaux)
        constat = constater(signaux, None)
        return {"pieces": len(pieces), "images": int(sum(p["images"] for p in pieces)),
                "signaux": {nom: {c: m.get(c) for c in ("methode", "valeur", "p", "niveau") if c in m}
                            for nom, m in signaux.items()},
                "derive_forte": constat["derive_forte"], "saut_non_concluant": constat["saut_non_concluant"],
                "verite": verites(version, variante, cles)}

    conditions = {}
    for cle in version.passages():
        conditions.setdefault(version.condition(ORIGINE, cle), []).append(cle)
    nominaux = conditions.get(CONDITION_NOMINALE, [])
    alea = np.random.default_rng(reglages["scenario"]["graine"] + 1)        # un autre tirage que celui du scénario
    suivis = (*SIGNAUX_IMAGE, SCORE_PIECE, PART_NOK, PART_NON_CONCLUANT)
    hors = {nom: {AVERTISSEMENT: 0, ALARME: 0} for nom in suivis}
    fenetres = {"derive_forte": 0, "au_moins_un_avertissement": 0}
    for _ in range(tirages if nominaux else 0):
        pieces = [version.piece(ORIGINE, nominaux[int(i)]) for i in alea.integers(0, len(nominaux), taille)]
        signaux = mesurer_fenetre(pieces, reference, niveaux)
        constat = constater(signaux, None)
        for nom in suivis:
            if signaux[nom]["niveau"] in hors[nom]:
                hors[nom][signaux[nom]["niveau"]] += 1
        fenetres["derive_forte"] += constat["derive_forte"]
        fenetres["au_moins_un_avertissement"] += constat["avertissement"]

    candidats = {}
    for nom, v in versions.items():
        constat = constater(mesurer_fenetre([v.piece(ORIGINE, cle) for cle in v.passages(nominal=True)], reference, niveaux), None)
        candidats[nom] = {"description": reglages["versions"][nom]["description"], "validation": v.validation,
                          "test": verites(v, ORIGINE, v.passages()),
                          "test_nominal": verites(v, ORIGINE, v.passages(nominal=True)),
                          "nominal_sans_etiquette": {"en_alarme": constat["en_alarme"],
                                                     "en_avertissement": constat["en_avertissement"],
                                                     "derive_forte": constat["derive_forte"]}}
    tardives = reglages["vigilance"]["etiquettes"]
    return {"version": version.nom,
            "conditions": {c: ligne(ORIGINE, cles) for c, cles in sorted(conditions.items())},
            "perturbations": {nom: ligne(nom, version.passages(nom)) for nom in reglages["perturbations"]
                              if version.passages(nom)},
            "fausses_alertes": {"fenetres_nominales_tirees": tirages if nominaux else 0, "taille_fenetre": taille,
                                "par_signal": hors, **fenetres, "signaux_de_derive": list(SIGNAUX_DE_DERIVE)},
            "versions": candidats,
            "plus_petite_degradation": plus_petite_degradation(reference.etiquettes, niveaux, tardives["fenetre_mobile"])}


def comparer_a_l_evaluation(version, decoupage, resultats=RESULTATS, detail=False):
    """Les verdicts rejoués par le cycle sont-ils ceux de l'évaluation publiée ? (mêmes poids, même seuil)
    detail=True (second scénario, où la version comparée est un autre entraînement) : les passages dont le verdict
    diffère sont listés, et une version sans seuil est comparée quand même."""
    fichier = Path(resultats) / decoupage / "evaluation.json"
    if not fichier.exists():
        return None
    publiee = json.loads(fichier.read_text())
    lignes = {l["cle"]: l for l in publiee.get("passages_test", [])}
    communs = [cle for cle in version.passages() if cle in lignes]
    seuil = version.validation["seuil"]
    bilan = {"passages": len(communs), "seuil_publie": round(publiee["seuil"]["seuil"], 4),
             "seuil_rejoue": round(seuil, 4) if seuil is not None or not detail else None,
             "verdicts_identiques": sum(version.piece(ORIGINE, cle)["verdict"] == lignes[cle]["verdict"] for cle in communs)}
    if detail:
        bilan["differences"] = [{"passage": cle, "verite": version.verite(ORIGINE, cle), "publiee": lignes[cle]["verdict"],
                                 "version": version.piece(ORIGINE, cle)["verdict"]}
                                for cle in communs if version.piece(ORIGINE, cle)["verdict"] != lignes[cle]["verdict"]]
    return bilan


def bilan_du_test(version, cles):
    """Ce qu'une version fait des passages de test `cles`, par pièce physique : « conformes » pour les bonnes
    pièces, puis chaque pièce défectueuse (7 et 8 sont le même connecteur). C'est ce qui montre, pour le modèle de
    départ du second scénario, ce que devient un type de défaut qu'il n'a jamais vu."""
    groupes = {}
    for cle in cles:
        verdict, defectueuse = version.piece(ORIGINE, cle)["verdict"], version.verite(ORIGINE, cle) == NOK
        g = groupes.setdefault(groupe_physique(cle) if defectueuse else "conformes",
                               {"passages": 0, "defectueuse": defectueuse, OK: 0, NOK: 0, NON_CONCLUANT: 0})
        g["passages"] += 1
        g[verdict] += 1
    return dict(sorted(groupes.items()))


def ecrire(dossier, rapport, cycle, sensibilites=None):
    """Écrit les mesures du scénario dans `dossier` (resultats/<découpage>/cycle/). Renvoie les fichiers écrits."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    contenus = {"scenario": rapport, "fenetres": cycle.faites, "demandes": cycle.demandes}
    if sensibilites is not None:
        contenus["sensibilite"] = sensibilites
    ecrits = []
    for nom, contenu in contenus.items():
        (dossier / FICHIERS[nom]).write_text(json.dumps(contenu, indent=1, ensure_ascii=False))
        ecrits.append(dossier / FICHIERS[nom])
    pieces = {"note": "une ligne par pièce du flux; « inspecteur » : l'étiquette tardive (vérité du jeu de données), "
                      "arrivée à la pièce « etiquetee_a »", "pieces": cycle.pieces}
    with open(dossier / FICHIERS["pieces"], "wb") as f:         # mtime=0 : le même flux donne le même fichier
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
            z.write(json.dumps(pieces, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return [*ecrits, dossier / FICHIERS["pieces"]]
