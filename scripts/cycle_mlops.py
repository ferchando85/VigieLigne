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

Second scénario : un nouveau type de défaut arrive, et la demande de réentraînement est suivie d'effet.

  python scripts/cycle_mlops.py --scenario reentrainement --entrainer   # le cycle lance l'entraînement (GPU, données)
  python scripts/cycle_mlops.py --scenario reentrainement               # rejeu, sans GPU ni jeu de données

Le protocole est dans configs/cycle_reentrainement.toml, écrit avant tout entraînement. Avec --entrainer, quand le
Gardien ouvre une demande, le cycle écrit le jeu de réentraînement (configs/decoupages_etapes/), convertit, entraîne
l'étape 1 et l'étape 2 avec scripts/entrainer.py, puis infère la nouvelle version et remesure le champion sur la
même validation (scripts/inferer_derive.py). Sans --entrainer, il relit cet entraînement et refuse de continuer si
le jeu qu'il vient d'assembler n'est pas, passage pour passage, celui qui a entraîné la version enregistrée.
Les mesures vont dans resultats/<découpage>/cycle_reentrainement/. L'exécution qui entraîne y note aussi
reentrainement_<version>.json (quand, et combien de temps), que les rejeux relisent.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection.chemins import (DECOUPAGE_PAR_DEFAUT, DECOUPAGES, DECOUPAGES_ETAPES, EXECUTIONS, POIDS,  # noqa: E402
                                RESULTATS, fichier_decoupage)
from inspection.cycle import (REENTRAINEMENT, SCENARIOS, Cycle, VersionRejouee, bilan_du_test,  # noqa: E402
                              charger_brut_cycle, charger_reglages, charger_versions, comparer_a_l_evaluation,
                              dossier_du_scenario, ecrire, fiche_version, sensibilite)
from inspection.journal import JournalCycle  # noqa: E402
from inspection.registre import Registre, RegistreMemoire, empreinte_donnees, preparer_environnement  # noqa: E402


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
    """Les entraînements des poids du scénario, recopiés dans le registre du scénario : tout se lit au même endroit.
    Une version du second scénario a été entraînée sur son propre découpage, que sa fiche nomme."""
    notes = set()
    for fiche in fiches.values():
        propre = fiche.get("decoupage", decoupage)
        for poids in fiche["poids"].values():
            fichier = RESULTATS / propre / f"entrainement_{Path(poids).stem}.json"
            if (propre, poids) not in notes and fichier.exists():
                registre.noter_entrainement(json.loads(fichier.read_text()))
                notes.add((propre, poids))
    return len(notes)


def empreintes_des_poids(fiche, decoupage):
    """Le lien avec les poids exacts, quand ils sont sur cette machine."""
    return {etape: empreinte_fichier(POIDS / fiche.get("decoupage", decoupage) / poids)
            for etape, poids in fiche["poids"].items()}


def lancer(script, *arguments):
    """Un script du dépôt, dans un autre processus : c'est ainsi que le cycle convertit, entraîne et infère."""
    commande = [sys.executable, str(RACINE / script), *arguments]
    print("  $ " + " ".join(commande[1:]), flush=True)
    subprocess.run(commande, cwd=RACINE, check=True)


def fabriquer_reentraineur(reglages, scenario, decoupage, entrainer, registre=None, options=None, resultats=None):
    """Le réentraîneur que le cycle appelle quand une demande est suivie d'effet (Cycle.reentrainer). Il reçoit le
    jeu de réentraînement assemblé par le cycle et le nom du champion, et rend la version produite.
    entrainer=True : il écrit le découpage, convertit, entraîne les deux étapes et infère, pour de bon.
    entrainer=False : il relit un entraînement déjà fait. Dans les deux cas il vérifie que le découpage versionné
    et l'empreinte notée par chaque entraînement sont ceux du jeu reçu : une version entraînée sur d'autres passages
    ne peut pas être présentée à la porte sous ce nom.
    options : les réglages d'une autre version de la chaîne que la première (inspection.cycle.VersionRejouee).
    resultats : un autre dossier de mesures que celui du dépôt, pour un rejeu."""
    regle = reglages[REENTRAINEMENT]
    nom, dossier = regle["version"], dossier_du_scenario(reglages)
    decrite = reglages["versions"][nom]

    def racine():
        return RESULTATS if resultats is None else Path(resultats)
    # ce que l'exécution qui a entraîné note pour les rejeux : quand, et combien de temps
    note = racine() / decoupage / dossier / f"reentrainement_{nom}.json"

    def reentrainer(jeu, champion):
        fichier, debut = DECOUPAGES_ETAPES / f"{jeu['name']}.json", time.time()
        if (DECOUPAGES / f"{jeu['name']}.json").exists():
            raise RuntimeError(f"« {jeu['name']} » est le nom d'un découpage officiel : le jeu de réentraînement ne "
                               "peut pas le remplacer")
        if entrainer:
            fichier.write_text(json.dumps(jeu, indent=1, ensure_ascii=False) + "\n")
            lancer("scripts/conveyorad_vers_yolo.py", "--decoupages", jeu["name"])
            for etape in ("etape1", "etape2"):
                lancer("scripts/entrainer.py", "--jeu", decrite[etape], "--decoupage", jeu["name"])
            lancer("scripts/inferer_derive.py", "--scenario", scenario, "--version", nom, "--revalider", champion,
                   "--decoupage", decoupage)
        elif not fichier.exists():
            raise RuntimeError(f"le cycle demande un réentraînement, mais {fichier.name} n'existe pas : la version "
                               f"« {nom} » n'a pas encore été entraînée. Relancer avec --entrainer (GPU et jeu de données).")
        if json.loads(fichier.read_text()) != jeu:
            raise RuntimeError(f"le jeu de réentraînement assemblé par le cycle n'est pas celui de {fichier.name} : la "
                               f"version « {nom} » enregistrée a été entraînée sur d'autres passages. Relancer avec "
                               "--entrainer.")
        empreinte, etapes = empreinte_donnees(jeu), {}
        for etape in ("etape1", "etape2"):
            mesures = json.loads((racine() / jeu["name"] / f"entrainement_{decrite[etape]}.json").read_text())
            if mesures.get("empreinte_donnees") != empreinte:
                raise RuntimeError(f"l'entraînement de {decrite[etape]} n'a pas utilisé le jeu de réentraînement "
                                   f"assemblé par le cycle (empreinte des données différente)")
            etapes[etape] = {c: mesures.get(c) for c in ("jeu", "epoques_demandees", "epoques_faites", "duree_min",
                                                          "appareil", "date")}
            etapes[etape]["commit"] = (mesures.get("code") or {}).get("commit")
        version = VersionRejouee(nom, charger_brut_cycle(decoupage, nom, "val", racine(), dossier),
                                 charger_brut_cycle(decoupage, nom, "flux", racine(), dossier), options=options)
        revalidation = charger_brut_cycle(decoupage, champion, f"val_{nom}", racine(), dossier)
        if version.validation["passages"] != sorted(jeu["splits"]["val"]):
            raise RuntimeError(f"la version « {nom} » n'a pas été inférée sur la validation du jeu de réentraînement")
        if sorted({vue["cle"] for vue in revalidation["vues"]}) != sorted(jeu["splits"]["val"]):
            raise RuntimeError(f"le champion « {champion} » n'a pas été remesuré sur la validation du jeu de réentraînement")
        appris = set(jeu["splits"]["train"]) | set(jeu["splits"]["val"])
        if appris & set(version.passages()):
            raise RuntimeError(f"la version « {nom} » serait jugée sur des passages qui l'ont entraînée")
        fiche = fiche_version(nom, reglages, version, decoupage, racine())
        fiche["poids_sha256"] = empreintes_des_poids(fiche, decoupage)
        if registre is not None:
            noter_les_entrainements(registre, {nom: fiche}, decoupage)
        if entrainer:
            faite = {"version": nom, "decoupage": jeu["name"], "empreinte_donnees": empreinte,
                     "lance_le": time.strftime("%Y-%m-%d %H:%M", time.localtime(debut)),
                     "duree_totale_min": round((time.time() - debut) / 60, 1)}
            note.parent.mkdir(parents=True, exist_ok=True)
            note.write_text(json.dumps(faite, indent=1, ensure_ascii=False) + "\n")
        else:                                   # un rejeu redit quand l'entraînement a eu lieu, s'il a été noté
            faite = json.loads(note.read_text()) if note.exists() else {}
            if faite.get("empreinte_donnees") != empreinte:
                faite = {}
        return {"version": version, "fiche": fiche, "revalidation": revalidation,
                "entrainement": {"mode": "lancé par le cycle" if entrainer else "relu : entraînement fait lors d'une "
                                                                               "exécution précédente du cycle",
                                 "lance_le": faite.get("lance_le"), "duree_totale_min": faite.get("duree_totale_min"),
                                 "etapes": etapes}}

    return reentrainer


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

    @tache("reentrainer", task_run_name="reentrainer-fenetre-{numero}")
    def reentrainer(numero):                    # second scénario : assembler, entraîner (ou relire), passer la porte
        jugement = cycle.reentrainer(numero)
        return None if jugement is None else jugement["suite"]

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
            if cycle.reentrainement_attendu(numero):
                reentrainer(numero)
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
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="mlops",
                    help="« mlops » : configs/cycle_mlops.toml; « reentrainement » : configs/cycle_reentrainement.toml")
    ap.add_argument("--entrainer", action="store_true",
                    help="second scénario : lancer pour de bon l'entraînement qu'une demande réclame (GPU, données)")
    ap.add_argument("--dossier", help="dossier du registre et du journal de cette exécution "
                                      "(défaut : executions/<découpage>/<dossier du scénario>/<horodatage>/)")
    ap.add_argument("--sans-prefect", action="store_true", help="simple boucle Python, sans orchestrateur")
    ap.add_argument("--sans-mlflow", action="store_true", help="registre en mémoire, sans base MLflow")
    a = ap.parse_args()

    preparer_environnement()                    # avant d'importer MLflow ou Prefect : local, sans télémesure
    debut = time.time()
    reglages = charger_reglages(SCENARIOS[a.scenario])
    boucle_fermee, mesures = REENTRAINEMENT in reglages, dossier_du_scenario(reglages)
    if a.entrainer and not boucle_fermee:
        sys.exit("--entrainer ne vaut que pour un scénario qui réentraîne (--scenario reentrainement)")
    versions = charger_versions(reglages, a.decoupage)
    fiches = {nom: fiche_version(nom, reglages, version, a.decoupage) for nom, version in versions.items()}
    for fiche in fiches.values():               # le lien avec les poids exacts, quand ils sont sur cette machine
        fiche["poids_sha256"] = empreintes_des_poids(fiche, a.decoupage)
    dossier = Path(a.dossier) if a.dossier else EXECUTIONS / a.decoupage / mesures / time.strftime("%Y%m%d_%H%M%S")
    dossier.mkdir(parents=True, exist_ok=True)
    if a.sans_mlflow:
        registre = RegistreMemoire()
    else:
        registre = Registre(dossier / "registre", reglages["registre"]["modele"])
        if registre.versions:
            sys.exit(f"le registre {registre.dossier} contient déjà des versions : le scénario part d'un registre vide")
        print(f"{noter_les_entrainements(registre, fiches, a.decoupage)} entraînements notés dans le registre du scénario")
    journal = JournalCycle(dossier / "journal.sqlite")
    initiale = reglages["scenario"]["champion_initial"]
    if boucle_fermee:                           # second scénario : le découpage dérivé dit quels passages arrivent
        depart = json.loads(fichier_decoupage(reglages["versions"][initiale]["decoupage"]).read_text())
        reentraineur = fabriquer_reentraineur(reglages, a.scenario, a.decoupage, a.entrainer,
                                              None if a.sans_mlflow else registre)
        cycle = Cycle(reglages, versions, registre, journal, fiches, decoupage=depart, reentraineur=reentraineur)
    else:
        cycle = Cycle(reglages, versions, registre, journal, fiches)

    rapport = cycle.derouler() if a.sans_prefect else derouler_avec_prefect(cycle)
    rapport["meta"].update(decoupage=a.decoupage, orchestrateur="aucun (boucle Python)" if a.sans_prefect else "Prefect",
                           registre="mémoire" if a.sans_mlflow else "MLflow (SQLite, local)")
    if boucle_fermee:
        # ce que chaque version fait des 25 passages de test, par pièce physique; et, pour la version réentraînée,
        # ses verdicts à côté de ceux de la chaîne publiée, entraînée avec la même recette
        test = depart["splits"]["test"]
        rapport["test"] = {nom: bilan_du_test(version, test) for nom, version in cycle.versions.items()}
        rapport["meta"]["contre_la_chaine_publiee"] = {
            nom: comparer_a_l_evaluation(version, a.decoupage, detail=True) for nom, version in cycle.versions.items()}
        sensibilites = None
    else:
        rapport["meta"]["verdicts_rejoues"] = comparer_a_l_evaluation(versions[initiale], a.decoupage)
        sensibilites = sensibilite(versions, cycle.reference, reglages)
    sortie = RESULTATS / a.decoupage / mesures
    ecrits = ecrire(sortie, rapport, cycle, sensibilites)
    journal.fermer()

    alias = rapport["alias"]
    print(f"\n{rapport['flux']['fenetres']} fenêtres, {rapport['flux']['pieces']} pièces, {len(rapport['evenements'])} "
          f"évènements, en {time.time() - debut:.0f} s")
    champion = (f"version {alias['champion']} « {cycle.noms[alias['champion']]} »" if alias["champion"] else
                "aucun (" + rapport["arret"]["raison"] + ")")
    print(f"champion à la fin : {champion}; {rapport['demandes']} demande(s) de réentraînement"
          + (f", {len(rapport['reentrainements'])} réentraînement(s)" if boucle_fermee else ""))
    print("mesures : " + ", ".join(str(f.relative_to(RESULTATS)) for f in ecrits))
    print(f"journal des pièces : {dossier / 'journal.sqlite'}")
    if not a.sans_mlflow:
        print("registre MLflow du scénario (versions, alias, évènements), à consulter en local :")
        print(f"  mlflow ui --backend-store-uri \"{registre.adresse}\" --host 127.0.0.1")


if __name__ == "__main__":
    main()
