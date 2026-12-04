"""Le cycle MLOps de bout en bout, en une commande : vigiler, décider, promouvoir ou revenir en arrière.

  python scripts/cycle_mlops.py                  # flux Prefect, registre MLflow local
  python scripts/cycle_mlops.py --sans-prefect   # les mêmes étapes, en simple boucle Python
  python scripts/cycle_mlops.py --sans-mlflow    # registre tenu en mémoire : aucune base MLflow n'est écrite

Rejoue le scénario de configs/cycle_mlops.toml sans GPU ni jeu de données, à partir des détections enregistrées
dans resultats/<découpage>/cycle/brut/ par scripts/inferer_derive.py. C'est une démonstration de laboratoire sur un
flux rejoué, pas une vigilance en production.

Le flux Prefect enchaîne, pour chaque fenêtre de pièces : présenter (une version candidate passe la porte de
qualité, s'il y en a une), vigiler (signaux sans étiquette et mesures avec étiquettes tardives), décider (le
Gardien), appliquer (promotion, retour arrière ou demande de réentraînement dans le registre). Prefect tourne en
local, sans compte : il lance un serveur temporaire sur 127.0.0.1 et l'arrête à la fin.

Écrit dans resultats/<découpage>/cycle/ : scenario.json (réglages, versions, porte, étapes, évènements),
fenetres.json (une ligne par fenêtre), pieces.json.gz (une ligne par pièce), sensibilite.json (ce que chaque
signal voit de chaque dérive, fausses alertes) et demandes_reentrainement.json. Le registre MLflow et le journal
SQLite du scénario vont dans executions/<découpage>/cycle/<horodatage>/ : un dossier neuf à chaque exécution,
pour que le scénario reparte toujours d'un registre vide.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, EXECUTIONS, POIDS, RESULTATS  # noqa: E402
from inspection.cycle import (DOSSIER_CYCLE, Cycle, charger_reglages, charger_versions, comparer_a_l_evaluation,  # noqa: E402
                              ecrire, fiche_version, sensibilite)
from inspection.journal import JournalCycle  # noqa: E402
from inspection.registre import Registre, RegistreMemoire, preparer_environnement  # noqa: E402


def empreinte_fichier(chemin):
    """SHA-256 d'un fichier de poids, ou None s'il n'est pas sur cette machine (le rejeu n'en a pas besoin)."""
    if not chemin.exists():
        return None
    condense = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            condense.update(bloc)
    return condense.hexdigest()


def noter_les_entrainements(registre, fiches, decoupage):
    """Les entraînements des poids du scénario, recopiés dans le registre du scénario : tout se lit au même endroit."""
    notes = set()
    for fiche in fiches.values():
        for poids in fiche["poids"].values():
            fichier = RESULTATS / decoupage / f"entrainement_{Path(poids).stem}.json"
            if poids not in notes and fichier.exists():
                registre.noter_entrainement(json.loads(fichier.read_text()))
                notes.add(poids)
    return len(notes)


def derouler_avec_prefect(cycle):
    """Le même enchaînement que Cycle.derouler, en flux Prefect : une tâche par étape et par fenêtre."""
    preparer_environnement()                    # avant d'importer Prefect : local, sans télémesure
    from prefect import flow, task
    from prefect.cache_policies import NO_CACHE
    from prefect.runtime import flow_run
    options = {"cache_policy": NO_CACHE, "persist_result": False}       # l'état vit dans `cycle`, pas dans Prefect
    lance = {"flux": None, "taches": 0}

    def tache(nom, **noms):
        def decorer(fonction):
            prefectee = task(name=nom, **noms, **options)(fonction)

            def appeler(*arguments):
                lance["taches"] += 1
                return prefectee(*arguments)
            return appeler
        return decorer

    @tache("preparer")
    def preparer():
        return len(cycle.preparer())

    @tache("presenter", task_run_name="presenter-fenetre-{numero}")
    def presenter(numero):
        return [jugement["suite"] for jugement in cycle.presenter(cycle.plan[numero - 1])]

    @tache("vigiler", task_run_name="vigiler-fenetre-{numero}")
    def vigiler(numero):
        return cycle.vigiler(cycle.plan[numero - 1])

    @tache("decider")
    def decider(mesure):
        return cycle.decider(mesure)

    @tache("appliquer")
    def appliquer(mesure, actions):
        return cycle.appliquer(mesure, actions)["etat"]

    @tache("conclure")
    def conclure():
        return cycle.conclure()

    @flow(name="cycle-mlops")
    def cycle_mlops():
        lance["flux"] = flow_run.id
        for numero in range(1, preparer() + 1):
            plan = cycle.plan[numero - 1]
            if plan.get("challenger") or plan.get("promotion_forcee"):
                presenter(numero)
            mesure = vigiler(numero)
            appliquer(mesure, decider(mesure))
        return conclure()

    try:
        return cycle_mlops()
    finally:
        arreter_le_serveur_temporaire(**lance)


def arreter_le_serveur_temporaire(flux=None, taches=0, delai=10.0):
    """Sans serveur configuré, Prefect en lance un sur 127.0.0.1 pour la durée du flux, et l'arrêterait à la sortie
    de Python. On l'arrête dès que le flux est fini, pour ne rien laisser tourner; mais pas avant qu'il ait noté
    toutes les tâches, qui lui arrivent avec un léger différé (au plus `delai` secondes d'attente)."""
    try:
        from prefect.client.orchestration import get_client
        from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterId
        from prefect.server.api.server import SubprocessASGIServer
        serveur = SubprocessASGIServer()
        if not serveur.running:                 # un vrai serveur Prefect est configuré : il ne nous appartient pas
            return
        if flux:
            filtre, fin = FlowRunFilter(id=FlowRunFilterId(any_=[flux])), time.time() + delai
            with get_client(sync_client=True) as client:
                while time.time() < fin:
                    notees = client.read_task_runs(flow_run_filter=filtre, limit=200)
                    if sum(t.state is not None and t.state.is_final() for t in notees) >= min(taches, 200):
                        break
                    time.sleep(0.2)
        serveur.stop()
    except Exception as erreur:                 # l'arrêt est un ménage : il ne doit pas faire échouer le scénario
        print(f"serveur Prefect temporaire : arrêt laissé à la sortie de Python ({type(erreur).__name__})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--dossier", help="dossier du registre et du journal de cette exécution "
                                      "(défaut : executions/<découpage>/cycle/<horodatage>/)")
    ap.add_argument("--sans-prefect", action="store_true", help="simple boucle Python, sans orchestrateur")
    ap.add_argument("--sans-mlflow", action="store_true", help="registre en mémoire, sans base MLflow")
    a = ap.parse_args()

    preparer_environnement()                    # avant d'importer MLflow ou Prefect : local, sans télémesure
    debut = time.time()
    reglages = charger_reglages()
    versions = charger_versions(reglages, a.decoupage)
    fiches = {nom: fiche_version(nom, reglages, version, a.decoupage) for nom, version in versions.items()}
    for fiche in fiches.values():               # le lien avec les poids exacts, quand ils sont sur cette machine
        fiche["poids_sha256"] = {etape: empreinte_fichier(POIDS / a.decoupage / poids) for etape, poids in fiche["poids"].items()}
    dossier = Path(a.dossier) if a.dossier else EXECUTIONS / a.decoupage / DOSSIER_CYCLE / time.strftime("%Y%m%d_%H%M%S")
    dossier.mkdir(parents=True, exist_ok=True)
    if a.sans_mlflow:
        registre = RegistreMemoire()
    else:
        registre = Registre(dossier / "registre", reglages["registre"]["modele"])
        if registre.versions:
            sys.exit(f"le registre {registre.dossier} contient déjà des versions : le scénario part d'un registre vide")
        print(f"{noter_les_entrainements(registre, fiches, a.decoupage)} entraînements notés dans le registre du scénario")
    journal = JournalCycle(dossier / "journal.sqlite")
    cycle = Cycle(reglages, versions, registre, journal, fiches)

    rapport = cycle.derouler() if a.sans_prefect else derouler_avec_prefect(cycle)
    rapport["meta"].update(decoupage=a.decoupage, orchestrateur="aucun (boucle Python)" if a.sans_prefect else "Prefect",
                           registre="mémoire" if a.sans_mlflow else "MLflow (SQLite, local)",
                           verdicts_rejoues=comparer_a_l_evaluation(versions[reglages["scenario"]["champion_initial"]],
                                                                    a.decoupage))
    sortie = RESULTATS / a.decoupage / DOSSIER_CYCLE
    ecrits = ecrire(sortie, rapport, cycle, sensibilite(versions, cycle.reference, reglages))
    journal.fermer()

    alias = rapport["alias"]
    print(f"\n{rapport['flux']['fenetres']} fenêtres, {rapport['flux']['pieces']} pièces, {len(rapport['evenements'])} "
          f"évènements, en {time.time() - debut:.0f} s")
    print(f"champion à la fin : version {alias['champion']} « {cycle.noms[alias['champion']]} »; "
          f"{rapport['demandes']} demande(s) de réentraînement")
    print("mesures : " + ", ".join(str(f.relative_to(RESULTATS)) for f in ecrits))
    print(f"journal des pièces : {dossier / 'journal.sqlite'}")
    if not a.sans_mlflow:
        print("registre MLflow du scénario (versions, alias, évènements), à consulter en local :")
        print(f"  mlflow ui --backend-store-uri \"{registre.adresse}\" --host 127.0.0.1")


if __name__ == "__main__":
    main()
