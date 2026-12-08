"""Le protocole de l'étape 9 (la chaîne, version 2), tel qu'il est écrit avant toute mesure : la version 2 ne change
qu'un réglage, celui que l'étape 7 a jugé; ce qui était connu d'avance se retrouve dans les fichiers publiés; chaque
mesure refaite part de fichiers déjà publiés, et de ce que la version 1 y fait; la grille de lecture n'admet aucune
pièce perdue; et le point de départ ne bouge pas."""
import inspect
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import chaine
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, RACINE, RESULTATS
from inspection.cycle import SCENARIOS, charger_reglages, dossier_du_scenario
from inspection.passage import OK

PROTOCOLE = RACINE / "configs" / "chaine_v2.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


def test_la_version_2_ne_change_qu_un_reglage_celui_que_l_etape_7_a_juge(protocole):
    mesure, version = protocole["mesure"], protocole["version"]
    assert mesure["etape_du_journal"] == 9 and mesure["decoupage"] == DECOUPAGE_PAR_DEFAUT
    assert mesure["plis"] == [f"{DECOUPAGE_PAR_DEFAUT}_fold{i}" for i in range(4)]
    assert (version["numero"], version["part_de"]) == (2, 1)
    # l'option existe dans la chaîne, éteinte par défaut : la version 1 ne l'applique pas
    assert inspect.signature(chaine.analyser_vue).parameters[version["option"]].default is False
    assert inspect.signature(chaine.resumer_vue).parameters[version["option"]].default is False
    # la règle et sa tolérance sont celles de l'étape 7, qui sont celles du code : rien n'est réglé ici
    etape7 = tomllib.loads((RACINE / "configs" / "defaut_sur_la_piece.toml").read_text())["regle"]
    assert (version["option"], version["tolerance"]) == (etape7["option"], etape7["tolerance"])
    assert inspect.signature(chaine._dans).parameters["tolerance"].default == version["tolerance"]
    # les poids sont ceux de la version 1, déjà publiés : rien n'est réappris
    publies = json.loads((RACINE / "configs" / "poids_publies.json").read_text())["versions"]
    assert version["poids"] in publies and "rechoisi sur la validation" in version["seuil"]
    texte = PROTOCOLE.read_text()
    assert "aucune autre valeur ne sera\n#     essayée" in texte and "Aucun entraînement n'est lancé" in texte


def test_ce_qui_etait_connu_d_avance_est_dans_les_fichiers_publies(protocole):
    mesure, connu = protocole["mesure"], protocole["connu"]
    etape7 = json.loads((RESULTATS / mesure["decoupage"] / connu["rapport"]).read_text())
    assert etape7["lecture"] == "confirmee"         # la décision d'adopter vient après cette lecture
    bilan, rappel = etape7["bilan"], etape7["rappel"]
    # 1a : les plis, avec et sans la règle
    assert bilan["defectueuses_interceptees_sans"] == connu["defectueuses_interceptees_des_plis"]
    assert (bilan["defectueuses_perdues"], bilan["defectueuses_gagnees"], bilan["conformes_perdues"]) == (0, 0, 0)
    assert bilan["conformes_acceptees_avec"] == bilan["conformes"] == connu["conformes_acceptees_des_plis"]
    seuils = [pli["seuil"] for pli in etape7["plis"].values()]
    assert sum(s["sans"] != s["avec"] for s in seuils) == 3 and len(seuils) == 4
    # 1a : le test du découpage principal
    sans, avec = rappel["sans"], rappel["avec"]
    assert sans["nok_detectees"] == avec["nok_detectees"] == connu["defectueuses_interceptees_du_test"]
    assert (sans["ok_acceptees"], avec["ok_acceptees"], avec["ok"]) == (4, connu["conformes_acceptees_du_test"], 5)
    assert sans["seuil"] == avec["seuil"] == 0.4275 and (sans["auroc"], avec["auroc"]) == (0.86, 0.84)
    retabli, = rappel["conformes_retablies"]
    assert retabli["cle"] == connu["passage"] and retabli["score_avec"] == 0.4197
    # 1b : la même variante dans les ablations de l'étape 0
    position = json.loads((RESULTATS / mesure["decoupage"] / "ablations.json").read_text())["groupes"]["position"]
    variante, = [v for v in position if not v["reference"]]
    assert {c: variante[c] for c in avec} == avec
    # 1c : ce que le protocole dit n'avoir jamais calculé avec la règle est bien ce que la commande refera
    assert set(connu["jamais_calcule_avec_la_regle"]) == set(protocole["refait"]) - {"evaluation", "plis"}
    # 1d : le passage à corriger est dans le flux du premier scénario du cycle, pas dans celui du second
    passages = json.loads((RESULTATS / mesure["decoupage"] / "evaluation.json").read_text())["passages_test"]
    assert [p["cle"] for p in passages if p["verite"] == OK and p["verdict"] != OK] == [connu["passage"]]
    reentrainement = charger_reglages(SCENARIOS["reentrainement"])
    assert all(r.get("conditions", ["nominal"]) == ["nominal"] for r in reentrainement["reservoirs"].values()
               if r["source"] == "test")


def test_chaque_mesure_refaite_part_de_fichiers_deja_publies(protocole):
    mesure, refait = protocole["mesure"], protocole["refait"]
    principal = RESULTATS / mesure["decoupage"]
    for nom in ("evaluation", "ablations", "suiveurs", "en_ligne"):
        assert (principal / refait[nom]["depart"]).exists(), nom
        assert all((principal / fichier).exists() for fichier in refait[nom]["detections"]), nom
    for pli in mesure["plis"]:
        assert (RESULTATS / pli / refait["plis"]["depart"]).exists(), pli
        assert all((RESULTATS / pli / fichier).exists() for fichier in refait["plis"]["detections"]), pli
    # les moteurs : les détections de chaque variante et de la référence de son banc sont publiées, et sans la
    # règle chaque variante rend le verdict de sa référence pour tous les passages du test
    moteurs = refait["moteurs"]
    for fichier in moteurs["depart"]:
        banc = json.loads((principal / fichier).read_text())
        exportees = {nom: v for nom, v in banc["variantes"].items() if "accord_avec_la_reference" in v}
        assert sorted(exportees) == sorted(f"{banc['moteur']}_{p}" for p in moteurs["precisions"]), fichier
        for nom, variante in exportees.items():
            accord = variante["accord_avec_la_reference"]
            assert accord["verdicts_identiques"] == accord["passages"] == moteurs["passages_identiques_sans_la_regle"], nom
        for suffixe in ["reference", *moteurs["precisions"]]:
            for partition in ("val", "test"):
                assert (principal / "brut" / f"{partition}_{banc['moteur']}_{suffixe}.json.gz").exists(), (fichier, suffixe)
    # l'inspection en ligne rejouée : sans la règle, le verdict de l'évaluation pour chaque passage du test
    accord = json.loads((principal / refait["en_ligne"]["depart"]).read_text())["accord_hors_ligne"]
    assert accord["memes_verdicts"] == accord["pieces_comparees"] == refait["en_ligne"]["passages_identiques_sans_la_regle"]
    assert accord["differences"] == []
    # le cycle : les deux scénarios du dépôt, leurs mesures publiées et les détections qu'ils rejouent
    cycle = refait["cycle"]
    assert cycle["scenarios"] == list(SCENARIOS)
    for scenario in cycle["scenarios"]:
        dossier = principal / dossier_du_scenario(charger_reglages(SCENARIOS[scenario]))
        assert all((dossier / fichier).exists() for fichier in cycle["depart"]), scenario
        assert list((dossier / "brut").glob("*_flux.json.gz")) and list((dossier / "brut").glob("*_val.json.gz")), scenario
        evenements = json.loads((dossier / "scenario.json").read_text())["evenements"]
        # ce qui est comparé d'un évènement existe dans les évènements publiés, et ne porte aucun score
        assert {"type", "fenetre"} <= set(cycle["compare"]) and not {"mesures", "motif", "date"} & set(cycle["compare"])
        assert all(set(e) - {"mesures", "motif", "date"} <= set(cycle["compare"]) for e in evenements)


def test_la_grille_de_lecture_n_admet_aucune_piece_perdue(protocole):
    lecture = protocole["lecture"]
    assert lecture["pieces_perdues_au_plus"] == 0
    assert {"tenue", "tenue_pour_la_chaine", "non_tenue"} <= set(lecture)
    texte = PROTOCOLE.read_text()
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    # une pièce perdue sur un passage que le jeu de données fournit tel quel écarte la version 2, quel que soit le reste
    assert "une pièce perdue sur un passage non perturbé" in lecture["non_tenue"]
    assert "verdict de l'évaluation" in lecture["non_tenue"]
    # un passage de validation n'est jamais compté : le seuil y est choisi
    assert "Un passage de validation n'est jamais compté" in texte


def test_le_point_de_depart_ne_bouge_pas(protocole):
    mesure = protocole["mesure"]
    texte = PROTOCOLE.read_text()
    assert "La version 1 reste celle que les commandes lancent sans option" in texte
    assert "les mesures de la version 1 restent publiées telles\n#     quelles" in texte
    # les mesures de la version 2 vont dans un dossier à part : aucun fichier publié de la version 1 n'y est
    assert mesure["dossier"] not in {"brut", "courbes", "cycle", "cycle_reentrainement", "defaut_sur_la_piece"}
    assert not (RESULTATS / mesure["decoupage"] / mesure["dossier"]).is_file()
    assert mesure["rapport"] != mesure["evaluation"]


# ------------------------------------------------------------------ la commande qui mesure (scripts/chaine_v2.py)
import copy  # noqa: E402
import gzip  # noqa: E402

from inspection.cycle import VersionRejouee  # noqa: E402
from inspection.evaluation import charger_brut, evaluer, resume_court  # noqa: E402
from inspection.passage import NOK, NON_CONCLUANT  # noqa: E402
from inspection.quantification import REFERENCE, accord, passages_du_bilan  # noqa: E402
from scripts import chaine_v2 as mesure_  # noqa: E402
from scripts import comparer_suiveurs, inspecter_en_direct  # noqa: E402
from scripts.ablations import construire_groupes  # noqa: E402
from scripts.evaluer_passages import construire_rapport  # noqa: E402
from tests.imitation import PASSAGES, PASSAGES_CYCLE, flux_de_cycle, validation_de_cycle, vue_brute  # noqa: E402
from tests.test_defaut_sur_la_piece import CONFORME, DEFECTUEUSE, a_cote_de_la_piece  # noqa: E402

V1, V2 = mesure_.V1, mesure_.V2
META = {"noms_defaut": ["fente_brisee", "vis_manquante", "marque_encre"]}


def des_vues(cles, cru=(), a_cote=(), images=16):
    """Des vues brutes d'imitation, avec assez d'images pour toutes les ablations (jusqu'à 15 images suivies). La
    caméra 2 ne voit jamais le défaut d'une pièce défectueuse. `cru` : les passages conformes où la caméra 1 croit
    voir un défaut. `a_cote` : les passages dont le défaut est vu à côté de la pièce, hors de sa boîte."""
    vues = []
    for cle in cles:
        for camera in ("camera_0", "camera_1", "camera_2"):
            vu = camera != "camera_2" if "/NOK/" in cle else (cle in cru and camera == "camera_1")
            vue = vue_brute(cle, camera, [(0.8 if "/NOK/" in cle else 0.7) if vu else 0.1] * images, images=images)
            if vu and cle in a_cote:
                for rang, image in enumerate(vue["images"]):
                    image["detections"][0]["defauts"][0]["boite"] = a_cote_de_la_piece(rang)
            vues.append(vue)
    return vues


def vues_retablies():
    """Le test d'imitation où la version 2 rétablit la pièce conforme : son défaut cru est à côté d'elle."""
    return des_vues([DEFECTUEUSE, CONFORME], cru=[CONFORME], a_cote=[CONFORME])


def vues_perdues():
    """Le test d'imitation où la version 2 perd la pièce défectueuse : son défaut est vu à côté d'elle."""
    return des_vues([DEFECTUEUSE, CONFORME], a_cote=[DEFECTUEUSE])


def un_jugement(verite, avant, apres, perturbe=False, source="imitation", passage="connector/x/nominal/-/exp"):
    return mesure_.jugement(source, passage, verite, {V1: avant, V2: apres}, {V1: 0.5, V2: 0.4},
                            {V1: 0.45, V2: float("inf")}, perturbe=perturbe)


def test_la_version_2_se_demande_par_son_numero(protocole):
    version = protocole["version"]
    assert chaine.VERSION_DE_DEPART == version["part_de"] == 1
    assert chaine.reglages_de_la_version() == {} and chaine.dossier_de_la_version() == ""
    assert chaine.reglages_de_la_version(version["numero"]) == {version["option"]: True}
    assert chaine.dossier_de_la_version(version["numero"]) == protocole["mesure"]["dossier"]
    chaine.reglages_de_la_version(2)["autre"] = 1                 # une copie : le code de la chaîne ne s'en trouve pas changé
    assert mesure_.reglages_des_versions(protocole) == {V1: {}, V2: {version["option"]: True}}
    with pytest.raises(ValueError):
        chaine.reglages_de_la_version(3)
    # une version 2 du code qui ferait autre chose que le protocole arrête la commande
    autre = copy.deepcopy(protocole)
    autre["version"]["option"] = "ignorer_pieces_coupees"
    with pytest.raises(SystemExit, match="n'est pas celle du protocole"):
        mesure_.reglages_des_versions(autre)


def test_une_piece_change_de_camp_selon_les_quatre_cas_du_protocole():
    cas = {(NOK, NOK, OK): "defectueuses_perdues", (NOK, NON_CONCLUANT, OK): "defectueuses_perdues",
           (OK, OK, NOK): "conformes_perdues", (OK, OK, NON_CONCLUANT): "conformes_perdues",
           (OK, NOK, OK): "conformes_retablies", (OK, NON_CONCLUANT, OK): "conformes_retablies",
           (NOK, OK, NOK): "defectueuses_gagnees", (NOK, OK, NON_CONCLUANT): "defectueuses_gagnees",
           (NOK, NOK, NON_CONCLUANT): None, (OK, NOK, NON_CONCLUANT): None, (OK, OK, OK): None, (NOK, NOK, NOK): None}
    for (verite, avant, apres), attendu in cas.items():
        assert mesure_.changement(un_jugement(verite, avant, apres)) == attendu, (verite, avant, apres)
    jugements = [un_jugement(*c) for c in cas] + [un_jugement(OK, OK, NOK, perturbe=True, source="mlops")]
    bilan = mesure_.bilan_des_pieces(jugements)
    sans, avec = bilan["non_perturbes"], bilan["perturbes"]
    assert (sans["jugements"], sans["defectueuses"], sans["conformes"]) == (12, 6, 6) and avec["jugements"] == 1
    assert {nom: len(sans[nom]) for nom in mesure_.CHANGEMENTS} == {
        "defectueuses_perdues": 2, "conformes_perdues": 2, "conformes_retablies": 2, "defectueuses_gagnees": 2}
    assert sans["defectueuses_interceptees"] == {V1: 4, V2: 4} and sans["conformes_acceptees"] == {V1: 3, V2: 3}
    assert [len(avec[nom]) for nom in mesure_.CHANGEMENTS] == [0, 1, 0, 0]
    # chaque passage qui change garde de quoi être relu : d'où il vient, ses verdicts, ses scores et ses seuils
    perdu = avec["conformes_perdues"][0]
    assert (perdu["source"], perdu["perturbe"], perdu["verdict"]) == ("mlops", True, {V1: OK, V2: NOK})
    assert perdu["score"] == {V1: 0.5, V2: 0.4} and perdu["seuil"] == {V1: 0.45, V2: None}   # aucun seuil possible : None
    # une ligne par source, perturbée ou non, avec des comptes et non la liste des passages
    assert [(s["source"], s["perturbe"], s["jugements"], s["conformes_perdues"]) for s in bilan["par_source"]] == [
        ("imitation", False, 12, 2), ("mlops", True, 1, 1)]
    json.dumps(bilan)


def test_la_grille_se_lit_comme_le_protocole_l_a_fixee(protocole):
    def lire(jugements, en_ligne=True, moteurs=True, cycle=True):
        controles = {"en_ligne": {"tenu": en_ligne}, "moteurs": {"tenu": moteurs}, "cycle": {"tenu": cycle}}
        return mesure_.lire_la_grille(protocole, mesure_.bilan_des_pieces(jugements), controles)
    retablie, gagnee = un_jugement(OK, NOK, OK), un_jugement(NOK, OK, NOK)
    assert lire([]) == lire([retablie, gagnee]) == mesure_.TENUE
    # une pièce perdue sous une perturbation synthétique, ou un contrôle des moteurs ou du cycle qui ne tient pas
    for perdue in (un_jugement(OK, OK, NOK, perturbe=True), un_jugement(NOK, NOK, OK, perturbe=True)):
        assert lire([retablie, perdue]) == mesure_.TENUE_POUR_LA_CHAINE
    assert lire([retablie], moteurs=False) == lire([retablie], cycle=False) == mesure_.TENUE_POUR_LA_CHAINE
    # une pièce perdue sur un passage non perturbé, ou une inspection en ligne qui ne suit pas : rien ne le compense
    for perdue in (un_jugement(OK, OK, NOK), un_jugement(NOK, NOK, OK)):
        assert lire([perdue] + [retablie, gagnee] * 5) == mesure_.NON_TENUE
    assert lire([retablie], en_ligne=False) == mesure_.NON_TENUE
    assert {mesure_.TENUE, mesure_.TENUE_POUR_LA_CHAINE, mesure_.NON_TENUE} <= set(protocole["lecture"])


def test_les_trois_controles_de_coherence(protocole):
    def en_ligne(memes, differences=(), une=True):
        return {v: {"une_piece_par_passage": une, "passages_rejoues": 25, "accord_hors_ligne": {
            "pieces_comparees": 25, "memes_verdicts": memes if v == V2 else 25,
            "differences": list(differences) if v == V2 else []}} for v in (V1, V2)}

    def moteurs(avec):
        return {"m": {"variantes": {"m_fp32": {v: {"accord_avec_la_reference": {"verdicts_identiques": n}}
                                               for v, n in ((V1, 24), (V2, avec))}}}}

    def cycle(memes=True, interruption=None):
        return {"mlops": {"memes_evenements": memes, "interruption": {V1: None, V2: interruption}}}
    tenus = mesure_.controler(protocole, moteurs(24), en_ligne(25), cycle())
    assert [c["tenu"] for c in tenus.values()] == [True, True, True] and list(tenus) == ["en_ligne", "moteurs", "cycle"]
    assert tenus["en_ligne"]["memes_verdicts"] == {V1: 25, V2: 25} and tenus["moteurs"]["en_dessous"] == {}
    # en ligne : un verdict différent de celui de l'évaluation, ou une pièce qui n'est pas rendue une fois par passage
    assert not mesure_.controler(protocole, moteurs(24), en_ligne(24, [{"cle": "x"}]), cycle())["en_ligne"]["tenu"]
    assert not mesure_.controler(protocole, moteurs(24), en_ligne(25, une=False), cycle())["en_ligne"]["tenu"]
    # moteurs : autant de passages qu'avec la version 1, pas moins; davantage ne gêne pas
    assert mesure_.controler(protocole, moteurs(25), en_ligne(25), cycle())["moteurs"]["tenu"]
    en_dessous = mesure_.controler(protocole, moteurs(23), en_ligne(25), cycle())["moteurs"]
    assert not en_dessous["tenu"] and en_dessous["en_dessous"] == {"m_fp32": {V1: 24, V2: 23}}
    # cycle : d'autres évènements, ou un rejeu qui s'interrompt
    for autre in (cycle(memes=False), cycle(interruption="la porte refuse la version initiale")):
        rendu = mesure_.controler(protocole, moteurs(24), en_ligne(25), autre)["cycle"]
        assert not rendu["tenu"] and rendu["scenarios"] == {"mlops": False}


def test_le_cycle_juge_chaque_passage_avec_la_version_demandee(protocole):
    """Un modèle rejoué par le cycle choisit son seuil et juge chaque pièce avec les réglages de sa version de la chaîne;
    les passages sous une perturbation synthétique sont comptés à part."""
    cible = PASSAGES_CYCLE["nominal"][1]
    assert "/OK/" in cible
    flux = flux_de_cycle()
    for vue in flux["vues"]:
        if vue["cle"] == cible and vue["camera"] == "camera_1" and vue["variante"] == "origine":
            for rang, image in enumerate(vue["images"]):          # un défaut cru, à côté de la pièce
                image["detections"][0]["defauts"] = [{"boite": a_cote_de_la_piece(rang), "conf": 0.7, "classe": 1}]
    option = protocole["version"]["option"]
    versions = {v: {"imitation": VersionRejouee("imitation", validation_de_cycle(), flux, options=reglages)}
                for v, reglages in ((V1, {}), (V2, {option: True}))}
    assert versions[V1]["imitation"].piece("origine", cible)["verdict"] == NOK
    assert versions[V2]["imitation"].piece("origine", cible)["verdict"] == OK
    assert versions[V1]["imitation"].options == {} and versions[V2]["imitation"].options == {option: True}
    jugements = mesure_.jugements_du_cycle("mlops", versions, protocole["refait"]["cycle"]["variante_non_perturbee"])
    bilan = mesure_.bilan_des_pieces(jugements)
    nominaux, autres = len(PASSAGES_CYCLE["nominal"]), len(PASSAGES_CYCLE["conditions"])
    assert bilan["non_perturbes"]["jugements"] == nominaux + autres and bilan["perturbes"]["jugements"] == 2 * nominaux
    retablie, = bilan["non_perturbes"]["conformes_retablies"]
    assert (retablie["passage"], retablie["version"], retablie["variante"]) == (cible, "imitation", "origine")
    assert all(not bilan[partie][nom] for partie in ("non_perturbes", "perturbes") for nom in mesure_.PERDUES)
    assert [(s["source"], s["version"], s["perturbe"]) for s in bilan["par_source"]] == [
        ("mlops", "imitation", False), ("mlops", "imitation", True)]
    # un seuil imposé par un scénario reste imposé, avec les deux versions
    imposes = [VersionRejouee("deregle", validation_de_cycle(), flux, seuil=0.95, options=reglages).seuil
               for reglages in ({}, {option: True})]
    assert imposes == [0.95, 0.95]


def protocole_reduit(protocole):
    """Le protocole, pour un dossier d'imitation : un seul moteur exporté, une seule précision, et pas de cycle."""
    reduit = copy.deepcopy(protocole)
    reduit["refait"]["moteurs"].update(depart=["onnxruntime.json"], precisions=["fp32"])
    reduit["refait"]["cycle"]["scenarios"] = []
    return reduit


def ecrire_le_depart(racine, protocole, test):
    """Un dossier de résultats d'imitation, tel que la version 1 de la chaîne l'aurait publié : pour chaque découpage,
    les détections brutes et l'évaluation; pour le découpage principal, les ablations, les suiveurs, un banc de moteur
    exporté et l'inspection en ligne rejouée."""
    mesure, refait = protocole["mesure"], protocole["refait"]

    def ecrire_brut(nom, partition, vues, suffixe=""):
        (racine / nom / "brut").mkdir(parents=True, exist_ok=True)
        with gzip.open(racine / nom / "brut" / f"{partition}{suffixe}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"meta": META, "vues": vues}, f)

    val = des_vues(PASSAGES["val"])
    for nom in (mesure["decoupage"], *mesure["plis"]):
        ecrire_brut(nom, "val", val)
        ecrire_brut(nom, "test", test)
        rapport, _ = construire_rapport(nom, charger_brut(nom, "val", racine=racine), charger_brut(nom, "test", racine=racine))
        (racine / nom / refait["evaluation"]["depart"]).write_text(json.dumps(rapport))
    principal = racine / mesure["decoupage"]

    def absent(partition, suffixe):
        raise FileNotFoundError(partition + suffixe)
    (principal / refait["ablations"]["depart"]).write_text(json.dumps({"groupes": construire_groupes(val, test, absent)}))
    suiveurs, cadence = comparer_suiveurs.comparer(val, test, refait["suiveurs"]["pas"], chronometrer=False)
    for suiveur in suiveurs.values():
        suiveur["microsecondes_par_image"] = 1.0                  # un temps de calcul : il n'est pas comparé
    (principal / refait["suiveurs"]["depart"]).write_text(json.dumps({"suiveurs": suiveurs, "cadence": cadence}))
    reference = evaluer(val, test)
    for fichier in refait["moteurs"]["depart"]:
        moteur = Path(fichier).stem
        variantes = {REFERENCE: {"verdicts": resume_court(reference)}}
        for suffixe in ("reference", *refait["moteurs"]["precisions"]):
            ecrire_brut(mesure["decoupage"], "val", val, f"_{moteur}_{suffixe}")
            ecrire_brut(mesure["decoupage"], "test", test, f"_{moteur}_{suffixe}")
        for precision in refait["moteurs"]["precisions"]:
            variantes[f"{moteur}_{precision}"] = {
                "verdicts": resume_court(reference),
                "accord_avec_la_reference": accord(passages_du_bilan(reference), passages_du_bilan(reference))}
        (principal / fichier).write_text(json.dumps({"moteur": moteur, "materiel": "imitation", "variantes": variantes}))
    evaluation = json.loads((principal / refait["evaluation"]["depart"]).read_text())
    en_ligne = mesure_.mesurer_en_ligne(mesure["decoupage"], racine, {V1: {}, V2: {}}, {V1: evaluation, V2: evaluation})[V1]
    (principal / refait["en_ligne"]["depart"]).write_text(json.dumps(en_ligne))


@pytest.fixture(scope="module")
def imitations(protocole, tmp_path_factory):
    """Deux dossiers d'imitation et ce que la commande y mesure : {cas: (dossier, rapport, évaluation de la version 2)}.
    « retablie » : la version 2 rétablit la pièce conforme. « perdue » : elle perd la pièce défectueuse."""
    reduit, rendus = protocole_reduit(protocole), {}
    for cas, vues in (("retablie", vues_retablies()), ("perdue", vues_perdues())):
        racine = tmp_path_factory.mktemp(cas)
        ecrire_le_depart(racine, reduit, vues)
        rendus[cas] = (racine, *mesure_.mesurer(reduit, racine))
    return rendus


def test_la_commande_retrouve_le_depart_compte_les_pieces_et_lit_la_grille(protocole, imitations):
    reduit = protocole_reduit(protocole)
    decoupages = [reduit["mesure"]["decoupage"], *reduit["mesure"]["plis"]]
    racine, r, evaluation = imitations["retablie"]
    assert r["depart"]["retrouve"] and len(r["depart"]["fichiers"]) == len(decoupages) + 4
    # la pièce conforme rejetée pour un défaut cru à côté d'elle est rétablie, dans chaque découpage; rien n'est perdu
    e, pieces = r["evaluation"], r["pieces"]
    assert (e[V1]["ok_acceptees"], e[V2]["ok_acceptees"], e[V1]["nok_acceptees"], e[V2]["nok_acceptees"]) == (0, 1, 0, 0)
    assert set(r["plis"]) == set(reduit["mesure"]["plis"]) and all(p[V2]["ok_acceptees"] == 1 for p in r["plis"].values())
    sans = pieces["non_perturbes"]
    assert sans["jugements"] == 2 * len(decoupages) and pieces["perturbes"]["jugements"] == 0
    assert [j["source"] for j in sans["conformes_retablies"]] == decoupages
    assert {j["passage"] for j in sans["conformes_retablies"]} == {CONFORME}
    assert all(j["score"][V2] < j["seuil"][V2] < j["score"][V1] for j in sans["conformes_retablies"])
    assert not any(sans[nom] for nom in (*mesure_.PERDUES, "defectueuses_gagnees"))
    assert [s["source"] for s in pieces["par_source"]] == decoupages
    # les trois contrôles : l'inspection en ligne rend le verdict de l'évaluation de la version 2 pour chaque passage
    assert all(c["tenu"] for c in r["controles"].values()) and r["lecture"] == mesure_.TENUE
    assert r["en_ligne"][V2]["accord_hors_ligne"]["memes_verdicts"] == r["en_ligne"][V2]["passages_rejoues"] == 2
    assert r["en_ligne"][V2]["matrice_confusion"][OK][OK] == 1 and r["en_ligne"][V1]["matrice_confusion"][OK][NOK] == 1
    assert r["controles"]["moteurs"]["variantes"] == 1 and "pieces" not in r["en_ligne"][V2]
    variante = r["moteurs"]["onnxruntime"]["variantes"]["onnxruntime_fp32"]
    assert variante[V2]["verdicts"]["ok_acceptees"] == 1 and variante[V2]["accord_avec_la_reference"]["verdicts_identiques"] == 2
    # ablations et suiveurs : chaque ligne avec les deux versions; la ligne « position » dit laquelle est la référence
    position = {a["variante"]: (a[V1]["reference"], a[V2]["reference"]) for a in r["ablations"]["position"]}
    assert sorted(position.values()) == [(False, True), (True, False)]
    assert all(s[V2]["ok_acceptees"] == 1 for s in r["suiveurs"]["suiveurs"].values())
    assert set(r["suiveurs"]["cadence"]) == {str(n) for n in reduit["refait"]["suiveurs"]["pas"]}
    # l'évaluation complète de la version 2 a le format de celle de la version 1, et dit son réglage
    publiee = json.loads((racine / decoupages[0] / "evaluation.json").read_text())
    assert set(evaluation) == set(publiee) and evaluation["reglages"][reduit["version"]["option"]] is True
    assert reduit["version"]["option"] not in publiee["reglages"]
    json.dumps(r)


def test_une_piece_defectueuse_perdue_se_lit_non_tenue(imitations):
    _, r, _ = imitations["perdue"]
    perdues = r["pieces"]["non_perturbes"]["defectueuses_perdues"]
    assert len(perdues) == 5 and {j["passage"] for j in perdues} == {DEFECTUEUSE}
    assert r["pieces"]["non_perturbes"]["conformes_retablies"] == [] and r["lecture"] == mesure_.NON_TENUE
    # l'inspection en ligne, elle, suit l'évaluation de la version 2 : ce contrôle-là tient, et ne rachète rien
    assert r["controles"]["en_ligne"]["tenu"]


def test_la_commande_n_ecrit_rien_tant_que_le_depart_n_est_pas_retrouve(protocole, tmp_path, monkeypatch, capsys):
    reduit = protocole_reduit(protocole)
    mesure, refait = reduit["mesure"], reduit["refait"]
    ecrire_le_depart(tmp_path, reduit, vues_retablies())
    monkeypatch.setattr(mesure_, "charger_protocole", lambda: reduit)
    principal = tmp_path / mesure["decoupage"]
    avant = {f: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    calcule = mesure_.calculer(reduit, tmp_path)
    assert mesure_.verifier_le_depart(reduit, mesure["decoupage"], tmp_path, calcule) == []
    # un fichier publié que la version 1 ne redonne plus est nommé, quel qu'il soit
    changements = ((refait["ablations"]["depart"], lambda c: c["groupes"]["fusion"][0].update(ok_acceptees=7)),
                   (refait["suiveurs"]["depart"], lambda c: c["cadence"]["2"]["iou"]["verdicts"].update(seuil=0.9)),
                   (refait["en_ligne"]["depart"], lambda c: c["pieces"][0].update(verdict=NON_CONCLUANT)),
                   ("onnxruntime.json", lambda c: c["variantes"]["onnxruntime_fp32"]["verdicts"].update(nok=9)),
                   (refait["evaluation"]["depart"], lambda c: c["seuil"].update(seuil=0.5)))
    for nom, changer in changements:
        contenu = json.loads((principal / nom).read_text())
        changer(contenu)
        (principal / nom).write_text(json.dumps(contenu))
        ecarts = mesure_.verifier_le_depart(reduit, mesure["decoupage"], tmp_path, calcule)
        assert len(ecarts) == 1 and nom in ecarts[0], (nom, ecarts)
        if nom == changements[-1][0]:           # et la commande s'arrête là, sans rien écrire
            with pytest.raises(SystemExit, match=f"point de départ non retrouvé, rien n'est écrit.*{nom}"):
                mesure_.main(["--racine", str(tmp_path)])
            assert not (principal / mesure["dossier"]).exists()
        (principal / nom).write_bytes(avant[principal / nom])
    # le départ retrouvé : deux fichiers, dans le dossier de la version 2; aucun fichier de la version 1 n'est réécrit
    mesure_.main(["--racine", str(tmp_path)])
    ecrits = {f for f in tmp_path.rglob("*") if f.is_file()} - set(avant)
    assert ecrits == {principal / mesure["dossier"] / mesure["rapport"], principal / mesure["dossier"] / mesure["evaluation"]}
    assert all(f.read_bytes() == contenu for f, contenu in avant.items())
    rapport = json.loads((principal / mesure["dossier"] / mesure["rapport"]).read_text())
    assert rapport["meta"]["protocole_sha256"] == mesure_.empreinte_du_protocole() and rapport["lecture"] == mesure_.TENUE
    assert rapport["meta"]["commande"] == mesure["commande"] and "aucun GPU" in rapport["meta"]["note"]
    assert "Lecture, selon la grille fixée avant la mesure : tenue" in capsys.readouterr().out


def test_l_inspection_en_ligne_rejouee_suit_la_version_demandee():
    brut = {"meta": META, "vues": vues_retablies()}
    cles = sorted({vue["cle"] for vue in brut["vues"]})
    seuil = evaluer(des_vues(PASSAGES["val"]), brut["vues"])["seuil"]["seuil"]
    verdicts = {}
    for nom, options in (("v1", {}), ("v2", chaine.reglages_de_la_version(2))):
        en_ligne, livrees = inspecter_en_direct.rejouer(brut, cles, seuil, **options)
        verdicts[nom] = {p["sources"][0]: p["verdict"] for p in en_ligne.pieces}
        assert livrees == sum(len(vue["images"]) for vue in brut["vues"])
    assert verdicts["v1"] == {CONFORME: NOK, DEFECTUEUSE: NOK} and verdicts["v2"] == {CONFORME: OK, DEFECTUEUSE: NOK}


def test_sur_les_fichiers_publies_la_commande_retrouve_le_depart_puis_son_rapport(protocole, monkeypatch):
    """Sur les détections publiées, sans carte graphique. Tant que la version 2 n'est pas mesurée : la commande,
    règle éteinte dans les deux versions pour ne rien mesurer d'avance, retrouve chaque fichier publié qu'elle refait.
    Ensuite : le rapport publié est celui qu'elle recalcule, et il dit de quel protocole il vient."""
    mesure, refait = protocole["mesure"], protocole["refait"]
    publie = RESULTATS / mesure["decoupage"] / mesure["dossier"] / mesure["rapport"]
    if not publie.exists():
        monkeypatch.setattr(mesure_, "reglages_des_versions", lambda _: {V1: {}, V2: {}})
    rapport, evaluation = mesure_.mesurer(protocole)
    attendus = 1 + len(mesure["plis"]) + 2 + len(refait["moteurs"]["depart"]) + 1 + 2 * len(refait["cycle"]["scenarios"])
    assert rapport["depart"]["retrouve"] and len(rapport["depart"]["fichiers"]) == attendus == 15
    pieces = rapport["pieces"]
    sources = {(s["source"], s["perturbe"]) for s in pieces["par_source"]}
    assert {(nom, False) for nom in (mesure["decoupage"], *mesure["plis"], *refait["cycle"]["scenarios"])} <= sources
    assert ("mlops", True) in sources and ("reentrainement", True) not in sources
    assert pieces["perturbes"]["jugements"] > 0 and pieces["non_perturbes"]["jugements"] > 0
    if not publie.exists():
        assert all(not pieces[partie][nom] for partie in ("non_perturbes", "perturbes") for nom in mesure_.CHANGEMENTS)
        assert all(c["tenu"] for c in rapport["controles"].values())
        return
    ecrit = json.loads(publie.read_text())
    assert ecrit["meta"]["protocole_sha256"] == mesure_.empreinte_du_protocole()
    assert ecrit["meta"]["commande"] == mesure["commande"] and ecrit["meta"]["code"]["modifie"] is False
    assert {cle: ecrit[cle] for cle in rapport} == rapport
    assert json.loads(publie.with_name(mesure["evaluation"]).read_text()) == evaluation


# ------------------------------------------------------------------ les pages qui lisent le rapport (scripts/remplir_readme.py)
from scripts import remplir_readme as pages  # noqa: E402
from scripts.remplir_readme import BLOC, Mesures, remplir  # noqa: E402

PAGE = ("<!-- debut:journal tableau -->\n<!-- fin:journal -->\n\n<!-- debut:journal chaine_v2 -->\n<!-- fin:journal -->\n\n"
        "<!-- debut:resume -->\n<!-- fin:resume -->")
ETAPE_9 = 9 in pages.ETAPES_JOURNAL             # vrai dès que le journal a sa section « Étape 9 »
REGLE = "la version 2 de la chaîne, qui ne compte un défaut que s'il est sur la pièce"


def ajouter_un_cycle(rapport):
    """Ce que le rapport porte d'un scénario du cycle : le dossier d'imitation n'en rejoue aucun."""
    rapport["cycle"] = {"mlops": {
        "evenements": {V1: 16, V2: 16}, "memes_evenements": True, "seulement_v1": [], "seulement_v2": [],
        "interruption": {V1: None, V2: None}, "champion_a_la_fin": {V1: "publiee", V2: "publiee"},
        "pieces_du_flux": {V1: 435, V2: 435}, "versions": {"publiee": {V1: {"seuil": 0.4275}, V2: {"seuil": 0.4275}}}}}
    rapport["controles"]["cycle"] = {"tenu": True, "scenarios": {"mlops": True}}
    flux = [mesure_.jugement("mlops", f"connector/{verite}/nominal/-/exp_{rang}", verite, {V1: verite, V2: verite},
                             {V1: 0.1, V2: 0.1}, {V1: 0.4275, V2: 0.4275}, version="publiee", variante="origine")
            for rang, verite in enumerate((OK, NOK, NOK))]
    rapport["pieces"]["par_source"] += mesure_.bilan_des_pieces(flux)["par_source"]


def pages_avec(tmp_path, protocole, imitations, cas=None, changer=None):
    """Le tableau du journal, le bloc de l'étape 9 et le résumé du README, remplis dans un dossier d'imitation.
    `cas` : « retablie » ou « perdue » (fixture `imitations`); None tant que rien n'est mesuré. `changer(rapport)` : ce
    que le rapport aurait porté dans un autre cas. Renvoie (ligne des pièces conformes du tableau, bloc de l'étape,
    ligne des pièces conformes du résumé, tableau entier)."""
    mesure = protocole["mesure"]
    depart, rapport, evaluation = imitations[cas or "retablie"]
    dossier = tmp_path / "resultats" / mesure["decoupage"]
    dossier.mkdir(parents=True)
    (dossier / "evaluation.json").write_text((depart / mesure["decoupage"] / "evaluation.json").read_text())
    (dossier / "donnees.json").write_text(json.dumps({"types_de_defaut_absents_de_l_entrainement": []}))
    if cas is not None:
        rapport = {"meta": {"date": "2000-01-01 00:00"}, **copy.deepcopy(rapport)}
        (changer or ajouter_un_cycle)(rapport)
        (dossier / mesure["dossier"]).mkdir()
        (dossier / mesure["dossier"] / mesure["rapport"]).write_text(json.dumps(rapport))
        (dossier / mesure["dossier"] / mesure["evaluation"]).write_text(json.dumps(evaluation))
    texte = remplir(PAGE, Mesures(mesure["decoupage"], tmp_path / "resultats", tmp_path / "medias", tmp_path))
    blocs = [contenu.strip() for _, _, _, contenu, _ in BLOC.findall(texte)]

    def conformes(bloc):
        return next(ligne for ligne in bloc.split("\n") if ligne.startswith("| Pièces conformes acceptées"))
    return conformes(blocs[0]), blocs[1], conformes(blocs[2]), blocs[0]


def etapes_citees(*numeros):
    """La dernière case d'une ligne du tableau : les étapes qui ont fait bouger la ligne, parmi celles du journal."""
    return ", ".join(pages._jo_etape(n) for n in numeros if n in pages.ETAPES_JOURNAL) or "—"


def test_les_pages_ne_disent_rien_de_la_version_2_avant_la_mesure(protocole, imitations, tmp_path):
    conformes, etape, resume, _ = pages_avec(tmp_path, protocole, imitations)
    assert conformes == "| Pièces conformes acceptées | **0 sur 1** | inchangé | — |"
    assert etape.startswith("*À mesurer : la version 2 de la chaîne à côté de la version 1")
    assert f"`{protocole['mesure']['commande']}`" in etape and "Vérifier" not in etape
    assert resume == "| Pièces conformes acceptées | **0 sur 1** |"


def test_une_version_2_tenue_devient_la_chaine_d_aujourd_hui_pour_les_pieces_conformes(protocole, imitations, tmp_path):
    conformes, etape, resume, tableau = pages_avec(tmp_path, protocole, imitations, "retablie")
    assert etape.startswith(
        "**Vérifier.** Avec la version 1, la commande retrouve d'abord les 9 fichiers publiés qu'elle refait. Sur le test "
        "du découpage principal, la version 2 intercepte 1 sur 1 pièces défectueuses (version 1 : 1) et accepte 1 sur 1 "
        "pièces conformes (version 1 : 0). Seuil choisi sur la validation : ")
    assert ("Passages non perturbés (le test, les 4 plis, le flux de chaque modèle des deux scénarios du cycle) : "
            "10 jugements comparés, 0 pièce défectueuse perdue, 0 pièce conforme perdue, 5 pièces conformes rétablies, "
            "0 pièce défectueuse gagnée.") in etape
    assert ("Passages sous une perturbation synthétique du premier scénario, comptés à part : 0 jugement comparé, "
            "0 pièce défectueuse perdue, 0 pièce conforme perdue, 0 pièce conforme rétablie, 0 pièce défectueuse gagnée.") in etape
    # ce que la mesure ne montre pas est dit avec elle : un seul enregistrement, et l'écart au seuil le plus petit
    assert ("Les 5 jugements rétablis portent sur 1 enregistrement distinct (condition « objets parasites sur le "
            "convoyeur »); le plus petit écart au seuil est de ") in etape
    assert ("Contrôles de cohérence. En ligne (tenu) : l'inspection rejouée rend le verdict de l'évaluation de la "
            "version 2 pour 2 sur 2 passages du test, et celui de la version 1 pour 2. Moteurs (tenu) : 1 sur 1 variantes "
            "exportées rendent le verdict de leur référence pour autant de passages avec la version 2 qu'avec la "
            "version 1. Cycle (tenu) : premier scénario du cycle, 16 évènements avec la version 1 et 16 avec la "
            "version 2, les mêmes aux mêmes fenêtres.") in etape
    assert "Rapporté à côté, hors de la grille. Ablations, refaites avec la version 2 pour base : sur " in etape
    assert "Suiveurs et cadences simulées : sur 24 lignes, " in etape and etape.count(", 0 en perd.") == 3
    assert ("Moteurs exportés et références de leurs bancs : sur 2 lignes, 0 garde les comptes de la version 1, "
            "2 interceptent ou acceptent au moins une pièce de plus sans en perdre, 0 en perd.") in etape
    assert "Lecture, selon la grille fixée avant la mesure : tenue." in etape
    assert "Dans chaque case : version 1 · version 2." in etape
    lignes = etape.split("\n")
    assert "| test du découpage principal | 2 | 0,45 · 0,45 | 1 · 1 sur 1 | 0 · 1 sur 1 | 1,00 · 1,00 |" in lignes
    assert sum(ligne.startswith("| test du pli ") for ligne in lignes) == 4
    assert "| flux du premier scénario du cycle, modèle « publiée » | 3 | 0,43 · 0,43 | 2 · 2 sur 2 | 1 · 1 sur 1 | — |" in lignes
    assert "| premier scénario du cycle | 16 · 16 | oui | « publiée » · « publiée » | 435 · 435 |" in lignes
    assert f"[`{protocole['mesure']['rapport']}`](resultats/" in lignes[-1]
    # le tableau : la ligne des pièces conformes bouge, celle des pièces défectueuses non; le départ reste écrit
    assert conformes == (f"| Pièces conformes acceptées | **0 sur 1** | **1 sur 1** avec {REGLE} (4 sur 4 dans les plis); "
                         "aucune pièce perdue, défectueuse ou conforme, sur 10 jugements comparés | "
                         f"{etapes_citees(9)} |")
    assert "| **1 sur 1** | inchangé | — |" in tableau
    # le résumé du README garde le chiffre de la version 1, et met celui de la version 2 à côté
    lien = "[version 2 de la chaîne](docs/amelioration_continue.md#" + pages.ETAPES_JOURNAL[9] + ")" if ETAPE_9 else \
        "version 2 de la chaîne"
    assert resume == f"| Pièces conformes acceptées | **0 sur 1**; **1 sur 1** avec la {lien} |"


def test_une_version_2_tenue_pour_la_chaine_seulement_ecrit_chaque_ecart_a_cote_de_la_ligne(protocole, imitations, tmp_path):
    def changer(rapport):
        ajouter_un_cycle(rapport)
        rapport["lecture"] = mesure_.TENUE_POUR_LA_CHAINE
        rapport["controles"]["moteurs"].update(tenu=False, en_dessous={"onnxruntime_fp32": {V1: 25, V2: 24}})
        rapport["controles"]["cycle"] = {"tenu": False, "scenarios": {"mlops": False}}
        rapport["cycle"]["mlops"].update(memes_evenements=False, evenements={V1: 16, V2: 17},
                                         seulement_v2=[{"type": "alerte", "fenetre": 7, "version": 1}])
        perdue = mesure_.jugement("mlops", CONFORME, OK, {V1: OK, V2: NOK}, {V1: 0.3, V2: 0.4}, {V1: 0.45, V2: 0.35},
                                  perturbe=True, version="publiee", variante="flou")
        rapport["pieces"]["perturbes"] = mesure_.compter([perdue])
    conformes, etape, resume, _ = pages_avec(tmp_path, protocole, imitations, "retablie", changer)
    assert ("Pièce conforme perdue : flux du premier scénario du cycle, modèle « publiée », sous perturbation "
            "synthétique, condition « objets parasites sur le convoyeur », perturbation « flou » (score de 0,30 pour un "
            "seuil de 0,45 avec la version 1, de 0,40 pour un seuil de 0,35 avec la version 2).") in etape
    assert ("Moteurs (**non tenu**) : 0 sur 1 variantes exportées rendent le verdict de leur référence pour autant de "
            "passages avec la version 2 qu'avec la version 1; en dessous : ONNX Runtime FP32 (25 puis 24 sur 25); cette "
            "variante accepte 0 puis 1 sur 1 pièce conforme, quand sa référence en accepte 0 puis 1.") in etape
    assert ("Cycle (**non tenu**) : premier scénario du cycle, 16 évènements avec la version 1 et 17 avec la version 2, "
            "qui ne sont pas les mêmes; seulement avec la version 2 : alerte à la fenêtre 7.") in etape
    assert "Lecture, selon la grille fixée avant la mesure : tenue pour la chaîne, pas partout." in etape
    assert "| premier scénario du cycle | 16 · 17 | non | « publiée » · « publiée » | 435 · 435 |" in etape
    assert conformes == (
        f"| Pièces conformes acceptées | **0 sur 1** | **1 sur 1** avec {REGLE} (4 sur 4 dans les plis); aucune pièce "
        "perdue sur 10 jugements de passages non perturbés. Écarts : 1 pièce perdue sous une perturbation synthétique du "
        "cycle; un accord moins bon avec leur référence pour ONNX Runtime FP32; d'autres évènements dans le premier "
        f"scénario du cycle. Ces parties restent présentées avec la version 1 | {etapes_citees(9)} |")
    assert "**1 sur 1** avec la " in resume
    # un rejeu du cycle qui s'interrompt avec la version 2 est écrit tel quel
    def interrompre(rapport):
        changer(rapport)
        rapport["cycle"]["mlops"]["interruption"][V2] = "la porte de qualité refuse la version initiale"
    assert ("le rejeu avec la version 2 s'interrompt (la porte de qualité refuse la version initiale)"
            in pages_avec(tmp_path / "interrompu", protocole, imitations, "retablie", interrompre)[1])


def test_une_version_2_non_tenue_reste_une_proposition_et_le_tableau_ne_bouge_pas(protocole, imitations, tmp_path):
    conformes, etape, resume, tableau = pages_avec(tmp_path, protocole, imitations, "perdue")
    assert ("10 jugements comparés, 5 pièces défectueuses perdues, 0 pièce conforme perdue, 0 pièce conforme rétablie, "
            "0 pièce défectueuse gagnée.") in etape
    assert etape.count("Pièce défectueuse perdue : test du ") == 5 and "jugements rétablis" not in etape
    assert ("Pièce défectueuse perdue : test du découpage principal, condition « convoyeur 1,55 fois plus rapide » "
            "(score de 0,80 pour un seuil de ") in etape
    assert "Lecture, selon la grille fixée avant la mesure : non tenue." in etape
    assert conformes == (f"| Pièces conformes acceptées | **1 sur 1** | inchangé : {REGLE}, en accepte 1 sur 1 mais reste "
                         f"une proposition : 5 pièces perdues sur les passages non perturbés | {etapes_citees(9)} |")
    assert "| **1 sur 1** | inchangé | — |" in tableau and resume == "| Pièces conformes acceptées | **1 sur 1** |"
    # une inspection en ligne qui ne suit pas l'évaluation est l'autre raison, écrite elle aussi

    def changer(rapport):
        ajouter_un_cycle(rapport)
        rapport["lecture"] = mesure_.NON_TENUE
        rapport["controles"]["en_ligne"].update(tenu=False, memes_verdicts={V1: 2, V2: 1})
    conformes, etape, _, _ = pages_avec(tmp_path / "en_ligne", protocole, imitations, "retablie", changer)
    assert "En ligne (**non tenu**) : " in etape and "pour 1 sur 2 passages du test" in etape
    assert conformes.endswith("en accepte 1 sur 1 mais reste une proposition : une inspection en ligne qui ne rend pas "
                              f"partout le verdict de l'évaluation | {etapes_citees(9)} |")


def test_une_ligne_de_pieces_defectueuses_ne_bouge_que_si_la_version_2_adoptee_en_intercepte_un_autre_nombre(protocole, imitations, tmp_path):
    def adopter(rapport):                       # un cas que la grille n'admet pas, pour lire ce que le tableau en ferait
        ajouter_un_cycle(rapport)
        rapport["lecture"] = mesure_.TENUE
    tableau = pages_avec(tmp_path, protocole, imitations, "perdue", adopter)[3]
    assert ("| Pièces défectueuses interceptées, défaut d'un type vu à l'entraînement | **1 sur 1** | **0 sur 1** avec la "
            f"version 2 de la chaîne | {etapes_citees(9)} |") in tableau


def test_une_video_qui_montre_un_verdict_que_la_version_2_ne_rend_pas_le_dit_a_cote():
    media = {"passages": [{"cle": CONFORME, "verite": OK, "verdict": NOK, "score": 0.5897, "condition": "with_background_objects"},
                          {"cle": DEFECTUEUSE, "verite": NOK, "verdict": OK, "score": 0.0727, "condition": "inc_speed",
                           "types_defaut": ["ink_mark"]}]}
    sans = pages._legende_video(media).split("\n")
    assert sans[0].endswith("verdict **NOK**, score 0,59, **erreur**.") and len(sans) == 2
    assert pages._legende_video(media, {CONFORME: NOK, DEFECTUEUSE: OK}).split("\n") == sans
    avec = pages._legende_video(media, {CONFORME: OK, DEFECTUEUSE: OK}, "docs/journal.md#etape-9").split("\n")
    assert avec[0] == sans[0] + " La version 2 de la chaîne ([étape 9](docs/journal.md#etape-9)) rend **OK**."
    assert avec[1] == sans[1]
    assert pages._legende_video(media, {CONFORME: OK}).split("\n")[0] == sans[0] + " La version 2 de la chaîne rend **OK**."


def test_les_variantes_sous_leur_reference_sont_dites_avec_leurs_pieces_conformes():
    """Ajouté après la mesure : à côté de chaque variante exportée en dessous de sa référence, ce qu'elle fait des
    pièces conformes avec chaque version, et ce qu'en fait sa référence."""
    def banc(reference, **variantes):
        def comptes(avant, apres):
            return {V1: {"ok_acceptees": avant, "ok": 5}, V2: {"ok_acceptees": apres, "ok": 5}}
        return {"reference": comptes(*reference),
                "variantes": {nom: {v: {"verdicts": c} for v, c in comptes(*n).items()} for nom, n in variantes.items()}}
    rapport = {"moteurs": {"onnxruntime": banc((4, 5), onnxruntime_int8=(4, 4), onnxruntime_fp16=(4, 5)),
                           "coreml": banc((4, 5), coreml_fp16=(4, 4), coreml_int8=(3, 4))}}
    assert pages._v2_conformes_des_moteurs(rapport, ["onnxruntime_int8"]) == (
        "; cette variante accepte 4 puis 4 sur 5 pièces conformes, quand sa référence en accepte 4 puis 5")
    assert pages._v2_conformes_des_moteurs(rapport, ["onnxruntime_int8", "coreml_fp16"]) == (
        "; ces variantes acceptent 4 puis 4 sur 5 pièces conformes, quand leur référence en accepte 4 puis 5")
    assert pages._v2_conformes_des_moteurs(rapport, ["onnxruntime_int8", "coreml_fp16", "coreml_int8"]) == (
        "; pièces conformes acceptées : ONNX Runtime INT8 et Core ML FP16, 4 puis 4 sur 5 pièces conformes, quand leur "
        "référence en accepte 4 puis 5; Core ML INT8, 3 puis 4 sur 5 pièces conformes, quand sa référence en accepte 4 "
        "puis 5")
    assert pages._v2_conformes_des_moteurs(rapport, ["tensorrt_fp16"]) == ""          # un banc que le rapport n'a pas
    assert pages._v2_conformes_des_moteurs({}, ["onnxruntime_int8"]) == ""


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_9_est_dans_le_rapport_publie(protocole):
    """Les phrases de l'étape 9 écrites à la main nomment une lecture, des moteurs et des modèles du cycle : le
    rapport publié dit la même chose, et le journal cite le code qui a mesuré."""
    import re
    mesure = protocole["mesure"]
    publie = RESULTATS / mesure["decoupage"] / mesure["dossier"] / mesure["rapport"]
    if not publie.exists():
        pytest.skip("la version 2 n'est pas encore mesurée")
    rapport = json.loads(publie.read_text())
    etape = (RACINE / "docs" / "amelioration_continue.md").read_text().split("### Étape 9 : ")[1].split("\n## ")[0]
    agir = etape.split("**Agir.**")[1].split("\nCommits : ")[0]
    assert agir.strip().startswith(pages.LIBELLES_CHAINE_V2[rapport["lecture"]].capitalize() + ".")
    pieces, controles = rapport["pieces"], rapport["controles"]
    # « aucune pièce n'est perdue, passages perturbés compris », « l'inspection en ligne … », « les mêmes évènements »
    assert all(not pieces[partie][nom] for partie in ("non_perturbes", "perturbes")
               for nom in ("defectueuses_perdues", "conformes_perdues"))
    assert controles["en_ligne"]["tenu"] and controles["cycle"]["tenu"] and not controles["moteurs"]["tenu"]
    # « le passage rétabli reste rejeté » par les variantes en dessous, qui « restent où la version 1 les laissait »
    en_dessous = controles["moteurs"]["en_dessous"]
    for nom in en_dessous:
        verdicts = rapport["moteurs"][nom.rsplit("_", 1)[0]]["variantes"][nom]
        assert {cle: n for cle, n in verdicts[V1]["verdicts"].items() if cle != "auroc"} == \
            {cle: n for cle, n in verdicts[V2]["verdicts"].items() if cle != "auroc"}
    # « des variantes Core ML qui tiennent le budget de cadence à l'étape 5, INT8 suit la version 2 et FP16 non »
    assert "coreml_fp16" in en_dessous and "coreml_int8" not in en_dessous
    assert en_dessous and all(not nom.endswith("_fp32") for nom in en_dessous)           # « en précision réduite »
    assert "INT8 suit la version 2 et FP16 ne la suit pas" in agir
    # « les jugements rétablis sont tous le même enregistrement », dans le test, un pli et le flux des deux scénarios
    retablis = pieces["non_perturbes"]["conformes_retablies"]
    assert len({j["passage"] for j in retablis}) == 1 and not pieces["perturbes"]["conformes_retablies"]
    sources = {j["source"] for j in retablis}
    assert sources == {mesure["decoupage"], "supervised_all_fold1", "mlops", "reentrainement"}
    # « l'aire sous la courbe ROC par pièce baisse sur le test »
    assert rapport["evaluation"][V2]["auroc"] < rapport["evaluation"][V1]["auroc"]
    # « le modèle écourtée du premier scénario et le modèle de départ du second acceptent autant de pièces conformes »
    for source, version in (("mlops", "ecourtee"), ("reentrainement", "depart")):
        ligne, = [s for s in pieces["par_source"] if (s["source"], s["version"], s["perturbe"]) == (source, version, False)]
        assert ligne["conformes_acceptees"][V1] == ligne["conformes_acceptees"][V2] < ligne["conformes"]
    # le journal cite le protocole et le code tels qu'ils étaient au moment de la mesure
    cite = re.search(r"^Commits : protocole \[`([0-9a-f]{7})`\].*code \[`([0-9a-f]{7})`\]", etape, flags=re.M)
    assert rapport["meta"]["code"]["commit"].startswith(cite.group(2)) and rapport["meta"]["code"]["modifie"] is False
    assert "Un élément du bloc qui suit a été ajouté après la mesure" in etape.split("**Réaliser.**")[1].split("<!--")[0]


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count("<!-- debut:journal chaine_v2 -->") == 1 and "(../configs/chaine_v2.toml)" in journal
    mesuree = (RESULTATS / mesure["decoupage"] / mesure["dossier"] / mesure["rapport"]).exists()
    suite = journal[journal.index("## La suite"):]
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal chaine_v2 -->" in suite) == (not mesuree) == (not ETAPE_9)
    if not mesuree:
        assert f"*À mesurer : la version 2 de la chaîne" in suite and f"`{mesure['commande']}`" in suite
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert f"`python {Path(mesure['commande'].split()[-1]).as_posix()}`" in provenance
