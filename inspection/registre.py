"""Registre de modèles : qui est en service, qui est candidat, et vers quelle version revenir.

Une « version » est une chaîne complète : les poids de l'étape 1, ceux de l'étape 2 et le seuil de décision choisi
sur la validation. Trois alias la désignent :
  champion   : la version en service;
  challenger : la version candidate, qui attend la porte de qualité;
  precedent  : le champion d'avant, gardé pour pouvoir revenir en arrière.

RegistreMemoire tient ces alias en mémoire : c'est toute la logique (promotion, refus, retour arrière), sans
dépendance. Registre fait la même chose et l'écrit dans MLflow, en local : une base SQLite et un dossier
d'artefacts, sans serveur ni compte. Chaque version y est un « run » (paramètres, mesures, empreinte des données,
commit) et une version du modèle dont la source est sa fiche (et ses poids, s'ils sont fournis). Chaque changement
d'alias y laisse un « run » daté, avec son motif et ses mesures.
"""
import hashlib
import json
import logging
import os
import subprocess
import time
from pathlib import Path

from .chemins import RACINE, TRAVAIL, fichier_decoupage
from .conveyorad import REVISION

CHAMPION, CHALLENGER, PRECEDENT = "champion", "challenger", "precedent"
ENREGISTREE, EN_SERVICE, GARDEE, REFUSEE, ECARTEE = "enregistree", "en_service", "gardee", "refusee", "ecartee"
EXPERIENCES = {"entrainement": "entrainements", "version": "versions", "evenement": "cycle"}


def dossier_registre():
    """Dossier du registre MLflow. VIGIELIGNE_REGISTRE le déplace; par défaut, il suit VIGIELIGNE_TRAVAIL."""
    return Path(os.environ.get("VIGIELIGNE_REGISTRE", TRAVAIL / "registre"))


def preparer_environnement():
    """MLflow et Prefect en local : pas de télémesure, et l'état de Prefect dans le dossier de travail plutôt que
    dans le dossier personnel. Une variable déjà définie n'est pas touchée."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
    os.environ.setdefault("PREFECT_LOGGING_TO_API_ENABLED", "false")    # le serveur est temporaire : rien à y garder
    os.environ.setdefault("PREFECT_HOME", str(TRAVAIL / "orchestration"))


def empreinte_donnees(decoupage):
    """SHA-256 de ce qui définit les données d'un entraînement : la révision figée de ConveyorAD et le contenu du
    fichier de découpage (quels passages vont à l'entraînement, à la validation et au test). `decoupage` : le nom
    d'un découpage, ou son contenu déjà lu (un jeu de réentraînement que le cycle vient d'assembler)."""
    contenu = decoupage if isinstance(decoupage, dict) else json.loads(fichier_decoupage(decoupage).read_text())
    canonique = json.dumps({"revision": REVISION, "decoupage": contenu}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonique.encode("utf-8")).hexdigest()


def commit_actuel(racine=RACINE):
    """{"commit": identifiant ou None hors d'un dépôt git, "modifie": le code ou les réglages diffèrent du commit}."""
    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=racine, capture_output=True, text=True, check=True).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        modifie = bool(git("status", "--porcelain", "--untracked-files=no", "--", "inspection", "scripts", "configs",
                           "reproduire.py", "requirements.txt"))
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "modifie": None}
    return {"commit": commit, "modifie": modifie}


def maintenant():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class RegistreMemoire:
    """La logique des alias, tenue en mémoire. Les méthodes _creer, _poser, _retirer, _etiqueter et _noter sont les
    seuls points où un registre persistant écrit quelque chose."""

    def __init__(self):
        self.versions, self._alias, self.evenements = {}, {}, []

    # ---------------------------------------------------------------- points d'écriture (redéfinis par Registre)

    def _creer(self, nom, fiche, parametres, metriques, poids):
        return len(self.versions) + 1

    def _poser(self, alias, version):
        pass

    def _retirer(self, alias):
        pass

    def _etiqueter(self, version, etiquettes):
        pass

    def _noter(self, evenement):
        pass

    # ---------------------------------------------------------------- lecture

    def version(self, alias):
        """Numéro de la version que désigne un alias, ou None."""
        return self._alias.get(alias)

    def alias(self):
        return {a: self._alias.get(a) for a in (CHAMPION, CHALLENGER, PRECEDENT)}

    def etat(self, version):
        return self.versions[version]["etat"]

    def nom(self, version):
        return None if version is None else self.versions[version]["nom"]

    # ---------------------------------------------------------------- écriture

    def _alias_vers(self, alias, version):
        if version is None:
            if self._alias.pop(alias, None) is not None:
                self._retirer(alias)
        else:
            self._alias[alias] = version
            self._poser(alias, version)

    def _marquer(self, version, etat, motif=None):
        self.versions[version]["etat"] = etat
        self._etiqueter(version, {"etat": etat, **({"motif": motif} if motif else {})})

    def noter(self, type_, motif, fenetre=None, mesures=None, **champs):
        """Un évènement du cycle, daté : gardé en mémoire et, pour un registre persistant, écrit dans MLflow."""
        evenement = {"type": type_, "date": maintenant(), "fenetre": fenetre, "motif": motif, **champs,
                     "mesures": mesures or {}}
        self.evenements.append(evenement)
        self._noter(evenement)
        return evenement

    def enregistrer(self, nom, fiche, parametres=None, metriques=None, poids=()):
        """Nouvelle version de la chaîne; elle devient le challenger. Renvoie son numéro."""
        version = self._creer(nom, fiche, parametres or {}, metriques or {}, poids)
        self.versions[version] = {"nom": nom, "etat": ENREGISTREE, "fiche": fiche}
        self._etiqueter(version, {"nom": nom, "etat": ENREGISTREE})
        self._alias_vers(CHALLENGER, version)
        return version

    def promouvoir(self, version, motif, forcee=False, fenetre=None, mesures=None):
        """`version` devient le champion; l'ancien champion est gardé sous l'alias « precedent ».
        forcee=True : promotion décidée à la main, quoi qu'ait dit la porte de qualité; l'évènement le dit."""
        ancien = self.version(CHAMPION)
        if ancien == version:
            raise ValueError(f"la version {version} est déjà le champion")
        if ancien is not None:
            self._alias_vers(PRECEDENT, ancien)
            self._marquer(ancien, GARDEE)
        self._alias_vers(CHAMPION, version)
        self._marquer(version, EN_SERVICE, motif)
        if self.version(CHALLENGER) == version:
            self._alias_vers(CHALLENGER, None)
        return self.noter("promotion_forcee" if forcee else "promotion", motif, fenetre, mesures, de=ancien, vers=version)

    def refuser(self, version, motif, fenetre=None, mesures=None):
        """Le challenger ne passe pas la porte : il reste dans le registre, marqué « refusée », avec le motif."""
        self._marquer(version, REFUSEE, motif)
        if self.version(CHALLENGER) == version:
            self._alias_vers(CHALLENGER, None)
        return self.noter("refus", motif, fenetre, mesures, version=version)

    def revenir(self, motif, fenetre=None, mesures=None):
        """Retour arrière : l'alias « champion » revient à la version précédente. La version quittée est marquée
        « écartée » : elle ne peut plus être promue sans repasser par la porte sous un nouveau numéro."""
        quittee, reprise = self.version(CHAMPION), self.version(PRECEDENT)
        if reprise is None:
            raise ValueError("aucune version précédente vers laquelle revenir")
        self._alias_vers(CHAMPION, reprise)
        self._alias_vers(PRECEDENT, None)
        self._marquer(quittee, ECARTEE, motif)
        self._marquer(reprise, EN_SERVICE, f"reprise après le retrait de la version {quittee}")
        return self.noter("retour_arriere", motif, fenetre, mesures, de=quittee, vers=reprise)


class Registre(RegistreMemoire):
    """Le même registre, écrit dans MLflow (base SQLite et artefacts dans `dossier`)."""

    def __init__(self, dossier=None, modele="vigieligne-chaine"):
        super().__init__()
        preparer_environnement()
        for bavard in ("alembic", "mlflow"):                    # la création de la base écrit une page de messages
            logging.getLogger(bavard).setLevel(logging.WARNING)
        from mlflow import MlflowClient
        self.dossier, self.modele = Path(dossier or dossier_registre()).resolve(), modele
        self.dossier.mkdir(parents=True, exist_ok=True)
        self.adresse = f"sqlite:///{self.dossier / 'mlflow.db'}"
        self.client = MlflowClient(tracking_uri=self.adresse, registry_uri=self.adresse)
        self._relire()

    def _relire(self):
        """Reprend l'état d'un registre qui existe déjà : versions, états et alias."""
        from mlflow.exceptions import MlflowException
        try:
            modele = self.client.get_registered_model(self.modele)
        except MlflowException:
            return
        for v in self.client.search_model_versions(f"name='{self.modele}'"):
            self.versions[int(v.version)] = {"nom": v.tags.get("nom"), "etat": v.tags.get("etat", ENREGISTREE), "fiche": None}
        self._alias = {alias: int(version) for alias, version in modele.aliases.items()}

    def _experience(self, role):
        nom = EXPERIENCES[role]
        trouvee = self.client.get_experiment_by_name(nom)
        return trouvee.experiment_id if trouvee else self.client.create_experiment(
            nom, artifact_location=(self.dossier / "artefacts" / nom).as_uri())

    def _executer(self, role, nom, parametres=None, metriques=None, etiquettes=None, documents=None, fichiers=()):
        """Un « run » MLflow terminé : paramètres (texte), mesures (nombres), étiquettes, documents JSON, fichiers."""
        run = self.client.create_run(self._experience(role), run_name=nom,
                                     tags={c: str(v) for c, v in (etiquettes or {}).items() if v is not None}).info.run_id
        for cle, valeur in (parametres or {}).items():
            self.client.log_param(run, cle, valeur)
        for cle, valeur in (metriques or {}).items():
            if isinstance(valeur, (int, float)) and not isinstance(valeur, bool):
                self.client.log_metric(run, cle, float(valeur))
        for chemin, contenu in (documents or {}).items():
            self.client.log_dict(run, contenu, chemin)
        for fichier in fichiers:
            self.client.log_artifact(run, str(fichier), artifact_path="modele")
        self.client.set_terminated(run)
        return run

    def brancher_ultralytics(self, nom):
        """Dès que MLflow est installé, Ultralytics y note chaque entraînement (ses réglages, les mesures de chaque
        époque, les poids). Sans réglage, il écrirait une base et un dossier là où la commande est lancée : on le
        dirige vers ce registre, dans l'expérience des entraînements. Une variable déjà définie n'est pas touchée."""
        self._experience("entrainement")
        os.environ.setdefault("MLFLOW_TRACKING_URI", self.adresse)
        os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", EXPERIENCES["entrainement"])
        os.environ.setdefault("MLFLOW_RUN", nom)

    def _run_ultralytics(self, nom, depuis):
        """Le « run » qu'Ultralytics vient d'ouvrir pour cet entraînement, s'il y en a un."""
        if depuis is None:
            return None
        runs = self.client.search_runs([self._experience("entrainement")], order_by=["attributes.start_time DESC"],
                                       max_results=5)
        return next((r for r in runs if r.info.run_name == nom and r.info.start_time >= depuis * 1000), None)

    def noter_entrainement(self, resume, depuis=None):
        """Un entraînement (le résumé qu'écrit scripts/entrainer.py) : paramètres, mesures, empreinte des données
        et commit. `depuis` (secondes) : début de l'entraînement; si Ultralytics a ouvert un « run » depuis, il est
        complété au lieu d'en créer un second. Renvoie l'identifiant du « run »."""
        nom = f"{resume['jeu']}{resume.get('suffixe', '')}"
        parametres = {c: resume[c] for c in ("jeu", "decoupage", "modele_de_depart", "taille", "epoques_demandees",
                                             "epoques_faites", "patience", "lot", "graine", "appareil", "parametres")
                      if resume.get(c) is not None}
        metriques = {f"{partition}_{c}": v for partition in ("validation", "test")
                     for c, v in (resume.get(partition) or {}).items() if isinstance(v, (int, float))}
        metriques["duree_min"] = resume.get("duree_min")
        etiquettes = {"empreinte_donnees": resume.get("empreinte_donnees") or empreinte_donnees(resume["decoupage"]),
                      "commit": (resume.get("code") or {}).get("commit"), "date": resume.get("date"),
                      **{f"version_{c}": v for c, v in (resume.get("versions") or {}).items()}}
        ouvert = self._run_ultralytics(nom, depuis)
        if ouvert is None:
            return self._executer("entrainement", nom, parametres, metriques, etiquettes, {"entrainement.json": resume})
        run = ouvert.info.run_id
        for cle, valeur in parametres.items():
            if cle not in ouvert.data.params:                   # un paramètre déjà noté ne se réécrit pas
                self.client.log_param(run, cle, valeur)
        for cle, valeur in metriques.items():
            if isinstance(valeur, (int, float)) and not isinstance(valeur, bool):
                self.client.log_metric(run, cle, float(valeur))
        for cle, valeur in etiquettes.items():
            if valeur is not None:
                self.client.set_tag(run, cle, str(valeur))
        self.client.log_dict(run, resume, "entrainement.json")
        return run

    def _creer(self, nom, fiche, parametres, metriques, poids):
        from mlflow.exceptions import MlflowException
        etiquettes = {"empreinte_donnees": fiche.get("empreinte_donnees"), "commit": (fiche.get("code") or {}).get("commit"),
                      "decoupage": fiche.get("decoupage")}
        run = self._executer("version", nom, parametres, metriques, etiquettes, {"modele/fiche.json": fiche}, poids)
        try:
            self.client.create_registered_model(
                self.modele, description="Chaîne d'inspection VigieLigne : étape 1, étape 2 et seuil de décision")
        except MlflowException:
            pass                                                # le modèle existe déjà
        version = self.client.create_model_version(self.modele, source=f"runs:/{run}/modele", run_id=run,
                                                   description=fiche.get("description"))
        return int(version.version)

    def _poser(self, alias, version):
        self.client.set_registered_model_alias(self.modele, alias, str(version))

    def _retirer(self, alias):
        self.client.delete_registered_model_alias(self.modele, alias)

    def _etiqueter(self, version, etiquettes):
        for cle, valeur in etiquettes.items():
            self.client.set_model_version_tag(self.modele, str(version), cle, str(valeur))

    def _noter(self, evenement):
        etiquettes = {c: v for c, v in evenement.items() if c != "mesures"}
        self._executer("evenement", evenement["type"], metriques=evenement["mesures"], etiquettes=etiquettes,
                       documents={"evenement.json": evenement})
