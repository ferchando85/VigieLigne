"""Le protocole de l'étape 7 (un défaut ne compte que s'il est sur la pièce), tel qu'il est écrit avant toute
mesure : la règle est celle du code, sans réglage; elle est jugée dans les 4 plis officiels, pas sur le test qui l'a
fait remarquer; ce qui était connu d'avance se retrouve dans les fichiers publiés; et la grille de lecture n'admet
aucune pièce perdue."""
import inspect
import json
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import chaine
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, DECOUPAGES, RACINE, RESULTATS
from inspection.passage import NOK, OK

PROTOCOLE = RACINE / "configs" / "defaut_sur_la_piece.toml"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


def test_la_regle_est_celle_du_code_sans_reglage(protocole):
    regle = protocole["regle"]
    # l'option existe dans la chaîne, éteinte par défaut : la chaîne publiée ne l'applique pas
    assert inspect.signature(chaine.analyser_vue).parameters[regle["option"]].default is False
    assert inspect.signature(chaine.resumer_vue).parameters[regle["option"]].default is False
    # la tolérance du protocole est celle du code, et le protocole dit qu'il ne la règle pas
    assert inspect.signature(chaine._dans).parameters["tolerance"].default == regle["tolerance"] == 0.05
    texte = PROTOCOLE.read_text()
    assert "aucune autre\n#     valeur ne sera essayée" in texte and "rechoisi sur la validation" in regle["seuil"]


def test_la_regle_est_jugee_dans_les_plis_officiels_pas_sur_le_test_qui_l_a_fait_remarquer(protocole):
    mesure, connu = protocole["mesure"], protocole["connu"]
    assert mesure["decoupage"] == DECOUPAGE_PAR_DEFAUT and mesure["etape_du_journal"] == 7
    assert mesure["plis"] == [f"{DECOUPAGE_PAR_DEFAUT}_fold{i}" for i in range(4)]
    decoupages = {nom: json.loads((DECOUPAGES / f"{nom}.json").read_text())["splits"] for nom in mesure["plis"]}
    # les détections brutes de chaque pli sont publiées : la mesure se refait sans GPU et sans image
    for nom in mesure["plis"]:
        assert all((RESULTATS / nom / "brut" / f"{partition}.json.gz").exists() for partition in ("val", "test")), nom
    # le côté défectueux est le même dans chaque pli; chaque passage conforme n'est testé que dans un pli
    defectueux = [sorted(c for c in d["test"] if f"/{NOK}/" in c) for d in decoupages.values()]
    assert all(d == defectueux[0] for d in defectueux) and len(defectueux[0]) == connu["passages_defectueux_par_pli"]
    conformes = [c for d in decoupages.values() for c in d["test"] if f"/{OK}/" in c]
    assert len(conformes) == len(set(conformes)) == connu["passages_conformes_des_plis"]
    # le passage à corriger n'y paraît qu'une fois, et c'est un passage du test du découpage principal
    assert [nom for nom, d in decoupages.items() if connu["passage"] in d["test"]] == [connu["pli_du_passage"]]
    principal = json.loads((DECOUPAGES / f"{mesure['decoupage']}.json").read_text())["splits"]
    assert connu["passage"] in principal["test"]


def test_ce_qui_etait_connu_d_avance_est_dans_les_fichiers_publies(protocole):
    mesure, connu = protocole["mesure"], protocole["connu"]
    # 1a : la variante d'ablation, mesurée à l'étape 0 sur le test du découpage principal
    ablations = json.loads((RESULTATS / mesure["decoupage"] / "ablations.json").read_text())["groupes"]["position"]
    reference = next(v for v in ablations if v["reference"])
    variante = next(v for v in ablations if v["variante"] == connu["ablation"])
    assert variante["nok_detectees"] == reference["nok_detectees"] and variante["ok_rejetees"] == 0
    assert (reference["ok_rejetees"], reference["ok"]) == (1, 5)
    # le passage rejeté par la chaîne publiée, sur le test et dans son pli : le même enregistrement
    for nom in (mesure["decoupage"], connu["pli_du_passage"]):
        passages = json.loads((RESULTATS / nom / "evaluation.json").read_text())["passages_test"]
        rejetes = [p["cle"] for p in passages if p["verite"] == OK and p["verdict"] != OK]
        assert rejetes == [connu["passage"]], nom
    # 1c : dans les autres plis, la chaîne publiée ne rejette aucun passage conforme
    for nom in mesure["plis"]:
        passages = json.loads((RESULTATS / nom / "evaluation.json").read_text())["passages_test"]
        if nom != connu["pli_du_passage"]:
            assert all(p["verdict"] == OK for p in passages if p["verite"] == OK), nom


def test_la_grille_de_lecture_n_admet_aucune_piece_perdue(protocole):
    lecture = protocole["lecture"]
    assert lecture["pieces_defectueuses_perdues_au_plus"] == lecture["pieces_conformes_perdues_au_plus"] == 0
    assert {"confirmee", "sans_effet", "non_confirmee"} <= set(lecture)
    texte = PROTOCOLE.read_text()
    # écrit d'avance : la chaîne publiée ne change pas dans cette étape, quelle que soit la lecture
    assert "la chaîne publiée et ses chiffres ne changent pas" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte


# ------------------------------------------------------------------ la commande qui mesure (scripts/defaut_sur_la_piece.py)
from scripts import defaut_sur_la_piece as mesure_  # noqa: E402
from scripts.evaluer_passages import construire_rapport  # noqa: E402
from inspection.evaluation import evaluer, resume_court  # noqa: E402
from tests.imitation import IMAGES, boite_piece, vue_brute, vues_brutes  # noqa: E402

CAMERAS = ("camera_0", "camera_1", "camera_2")
CONFORME, DEFECTUEUSE = "connector/OK/with_background_objects/-/exp_f", "connector/NOK/inc_speed/2/exp_e"


def a_cote_de_la_piece(rang):
    """Une boîte de défaut posée à droite de la pièce, hors de sa boîte : ce que l'étape 2 voit dans son recadrage."""
    _, y0, x1, _ = boite_piece(rang)
    return [x1 + 40, y0 + 40, x1 + 52, y0 + 52]


def vues_de_test(conforme="a_cote", defectueuse="dedans", annote=False):
    """Un passage défectueux et un passage conforme. `conforme` : où la caméra 1 croit voir un défaut sur la pièce
    conforme (« a_cote » de la boîte, ou « dedans »). `defectueuse` : où les caméras voient le défaut de l'autre."""
    vues = []
    for camera in CAMERAS:
        vue = vue_brute(DEFECTUEUSE, camera, [0.8 if camera != "camera_2" else 0.1] * IMAGES)
        if defectueuse == "a_cote":
            for rang, image in enumerate(vue["images"]):
                image["detections"][0]["defauts"][0]["boite"] = a_cote_de_la_piece(rang)
                if annote and image["defauts_reels"]:
                    image["defauts_reels"] = [a_cote_de_la_piece(rang) + ["missing_screw"]]
        vues.append(vue)
        vue = vue_brute(CONFORME, camera, [0.7 if camera == "camera_1" else 0.1] * IMAGES)
        if conforme == "a_cote" and camera == "camera_1":
            for rang, image in enumerate(vue["images"]):
                image["detections"][0]["defauts"][0]["boite"] = a_cote_de_la_piece(rang)
        vues.append(vue)
    return vues


def test_un_defaut_a_cote_de_la_piece_ne_compte_plus_et_la_piece_conforme_est_retablie(protocole):
    c = mesure_.comparer(protocole, vues_brutes("val"), vues_de_test())
    # le seuil est rechoisi sur la validation dans les deux cas; ici la règle n'y écarte rien
    assert c["seuil"] == {"sans": 0.45, "avec": 0.45}
    assert (c["sans"]["ok_rejetees"], c["avec"]["ok_rejetees"]) == (1, 0)
    assert (c["sans"]["nok_detectees"], c["avec"]["nok_detectees"]) == (1, 1)
    assert c["defectueuses_perdues"] == c["conformes_perdues"] == c["conformes_encore_rejetees"] == []
    retablie, = c["conformes_retablies"]
    assert (retablie["cle"], retablie["verdict_sans"], retablie["verdict_avec"]) == (CONFORME, NOK, OK)
    assert retablie["camera_decisive_sans"] == "camera_1" and retablie["score_sans"] == 0.7
    # avec la règle, la caméra 1 ne compte plus rien : il reste ce que les autres caméras voient dans la boîte
    assert retablie["scores_cameras_avec"] == {"camera_0": 0.1, "camera_1": 0.0, "camera_2": 0.1}
    # une seule vue change de score, celle de la pièce conforme; aucune détection écartée ne touchait un défaut annoté
    assert c["vues"] == {"test": 6, "score_change": {NOK: 0, OK: 1}}
    assert c["detections_ecartees"] == {NOK: {"images": 0, "sur_un_defaut_annote": 0},
                                        OK: {"images": IMAGES, "sur_un_defaut_annote": 0}}
    bilan = mesure_.faire_le_bilan({"pli": c})
    assert mesure_.lire_la_grille(protocole, bilan) == mesure_.CONFIRMEE
    assert (bilan["defectueuses_interceptees_sans"], bilan["conformes_rejetees_sans"], bilan["conformes_rejetees_avec"]) == (1, 1, 0)


def test_une_piece_defectueuse_perdue_ecarte_la_regle_quel_que_soit_le_reste(protocole):
    c = mesure_.comparer(protocole, vues_brutes("val"), vues_de_test(defectueuse="a_cote", annote=True))
    assert c["defectueuses_perdues"] == [DEFECTUEUSE] and len(c["conformes_retablies"]) == 1
    # le coût se lit aussi dans les détections : sur les deux caméras qui voient le défaut, celles que la règle
    # écarte touchaient un défaut annoté (la caméra 2 n'en montre pas)
    assert c["detections_ecartees"][NOK] == {"images": 3 * IMAGES, "sur_un_defaut_annote": 2 * IMAGES}
    assert c["vues"]["score_change"] == {NOK: 3, OK: 1}
    assert mesure_.lire_la_grille(protocole, mesure_.faire_le_bilan({"pli": c})) == mesure_.NON_CONFIRMEE


def test_une_piece_conforme_encore_rejetee_se_lit_sans_effet(protocole):
    c = mesure_.comparer(protocole, vues_brutes("val"), vues_de_test(conforme="dedans"))
    encore, = c["conformes_encore_rejetees"]
    assert (encore["cle"], encore["verdict_avec"], encore["score_avec"]) == (CONFORME, NOK, 0.7)
    assert c["conformes_retablies"] == [] and c["vues"]["score_change"] == {NOK: 0, OK: 0}
    assert mesure_.lire_la_grille(protocole, mesure_.faire_le_bilan({"pli": c})) == mesure_.SANS_EFFET
    # rien à rétablir : la règle n'a rien montré non plus
    rien = mesure_.comparer(protocole, vues_brutes("val"), vues_brutes("test"))
    assert mesure_.lire_la_grille(protocole, mesure_.faire_le_bilan({"pli": rien})) == mesure_.SANS_EFFET


def test_une_piece_conforme_perdue_ecarte_la_regle(protocole):
    # sur la validation, le défaut de la pièce défectueuse est à côté de la boîte : avec la règle, le seuil tombe
    val = vues_brutes("val")
    for vue in val:
        if vue["etiquette"] == NOK:
            for rang, image in enumerate(vue["images"]):
                for defaut in image["detections"][0]["defauts"]:
                    defaut["boite"] = a_cote_de_la_piece(rang)
    c = mesure_.comparer(protocole, val, vues_brutes("test"))
    assert c["seuil"]["avec"] < c["seuil"]["sans"] and c["conformes_perdues"] == ["connector/OK/closed_shutter/-/exp_f"]
    assert mesure_.lire_la_grille(protocole, mesure_.faire_le_bilan({"pli": c})) == mesure_.NON_CONFIRMEE


def ecrire_des_resultats(racine, protocole, test):
    """Un dossier de résultats d'imitation : pour chaque découpage du protocole, les détections brutes, l'évaluation
    publiée et, pour le découpage principal, le tableau d'ablations."""
    import gzip
    mesure = protocole["mesure"]
    for nom in (mesure["decoupage"], *mesure["plis"]):
        brut = {partition: {"meta": {"noms_defaut": ["fente_brisee", "vis_manquante", "marque_encre"]}, "vues": vues}
                for partition, vues in (("val", vues_brutes("val")), ("test", test))}
        (racine / nom / "brut").mkdir(parents=True)
        for partition, contenu in brut.items():
            with gzip.open(racine / nom / "brut" / f"{partition}.json.gz", "wt", encoding="utf-8") as f:
                json.dump(contenu, f)
        rapport, _ = construire_rapport(nom, brut["val"], brut["test"])
        (racine / nom / "evaluation.json").write_text(json.dumps(rapport))
    variante = dict(resume_court(evaluer(vues_brutes("val"), test, dans_la_piece=True)),
                    variante=protocole["connu"]["ablation"], reference=False)
    (racine / mesure["decoupage"] / "ablations.json").write_text(json.dumps({"groupes": {"position": [variante]}}))


def test_la_commande_retrouve_d_abord_ce_qui_est_publie_puis_lit_la_grille(protocole, tmp_path):
    ecrire_des_resultats(tmp_path, protocole, vues_de_test())
    r = mesure_.mesurer(protocole, tmp_path)
    assert r["lecture"] == mesure_.CONFIRMEE and set(r["plis"]) == set(protocole["mesure"]["plis"])
    assert "connu avant la mesure" in r["rappel"]["note"] and "verdicts_sans" not in r["rappel"]
    b = r["bilan"]
    assert (b["plis"], b["defectueuses_interceptees_sans"], b["defectueuses_perdues"]) == (4, 4, 0)
    assert (b["conformes"], b["conformes_rejetees_sans"], b["conformes_rejetees_avec"], b["conformes_retablies"]) == (4, 4, 0, 4)
    assert b["vues"] == 24 and b["vues_dont_le_score_change"] == {NOK: 0, OK: 4}
    # un seuil publié qui n'est pas celui que la commande recalcule : elle s'arrête
    pli = tmp_path / protocole["mesure"]["plis"][0] / "evaluation.json"
    publie = json.loads(pli.read_text())
    pli.write_text(json.dumps(dict(publie, seuil=dict(publie["seuil"], seuil=0.5))))
    with pytest.raises(SystemExit, match="seuil recalculé"):
        mesure_.mesurer(protocole, tmp_path)
    # un verdict publié différent : elle s'arrête aussi
    publie["passages_test"][0]["verdict"] = "NON_CONCLUANT"
    pli.write_text(json.dumps(publie))
    with pytest.raises(SystemExit, match="ne sont pas ceux publiés"):
        mesure_.mesurer(protocole, tmp_path)


def test_le_rappel_doit_retrouver_les_ablations_publiees(protocole, tmp_path):
    ecrire_des_resultats(tmp_path, protocole, vues_de_test())
    ablations = tmp_path / protocole["mesure"]["decoupage"] / "ablations.json"
    contenu = json.loads(ablations.read_text())
    contenu["groupes"]["position"][0]["ok_rejetees"] = 1
    ablations.write_text(json.dumps(contenu))
    with pytest.raises(SystemExit, match="ablations publiées"):
        mesure_.mesurer(protocole, tmp_path)
    # sur les fichiers publiés du découpage principal, dont le résultat est connu depuis l'étape 0
    from inspection.evaluation import charger_brut
    nom = protocole["mesure"]["decoupage"]
    c = mesure_.comparer(protocole, charger_brut(nom, "val")["vues"], charger_brut(nom, "test")["vues"])
    mesure_.verifier_le_point_de_depart(nom, c)
    mesure_.verifier_le_rappel(protocole, c)
    assert [p["cle"] for p in c["conformes_retablies"]] == [protocole["connu"]["passage"]]


def test_le_rapport_publie_est_celui_que_la_commande_recalcule(protocole):
    """Le rapport publié se refait à partir des détections brutes publiées, sans carte graphique : mêmes plis, même
    bilan, même lecture. Et il dit de quel protocole il vient : celui du dépôt, inchangé depuis la mesure."""
    m = protocole["mesure"]
    publie = json.loads((RESULTATS / m["decoupage"] / m["dossier"] / m["rapport"]).read_text())
    assert publie["meta"]["protocole_sha256"] == mesure_.empreinte_du_protocole()
    assert publie["meta"]["regle"] == protocole["regle"] and publie["meta"]["commande"] == m["commande"]
    recalcule = json.loads(json.dumps(mesure_.mesurer(protocole)))
    assert {cle: publie[cle] for cle in recalcule} == recalcule


# ------------------------------------------------------------------ les pages qui lisent le rapport (scripts/remplir_readme.py)
from scripts.remplir_readme import BLOC, Mesures, remplir  # noqa: E402

PAGE = "<!-- debut:journal tableau -->\n<!-- fin:journal -->\n\n<!-- debut:journal position -->\n<!-- fin:journal -->"


def pages_avec(tmp_path, protocole, test=None):
    """Le tableau du journal et le bloc de l'étape 7, remplis dans un dossier d'imitation. `test` : les vues de test
    des découpages du protocole; None tant que rien n'est mesuré."""
    racine = tmp_path / "resultats"
    brut = [{"meta": {"noms_defaut": ["fente_brisee", "vis_manquante", "marque_encre"]}, "vues": vues_brutes(partition)}
            for partition in ("val", "test")]
    (racine / "imitation").mkdir(parents=True)
    (racine / "imitation" / "evaluation.json").write_text(json.dumps(construire_rapport("imitation", *brut)[0]))
    (racine / "imitation" / "donnees.json").write_text(json.dumps({"types_de_defaut_absents_de_l_entrainement": []}))
    if test is not None:
        ecrire_des_resultats(racine, protocole, test)
        mesure = protocole["mesure"]
        sortie = racine / mesure["decoupage"] / mesure["dossier"] / mesure["rapport"]
        sortie.parent.mkdir()
        sortie.write_text(json.dumps({"meta": {"date": "2000-01-01 00:00"}, **mesure_.mesurer(protocole, racine)}))
    texte = remplir(PAGE, Mesures("imitation", racine, tmp_path / "medias", tmp_path))
    blocs = [contenu.strip() for _, _, _, contenu, _ in BLOC.findall(texte)]
    conformes = next(ligne for ligne in blocs[0].split("\n") if ligne.startswith("| Pièces conformes acceptées"))
    return conformes, blocs[1]


def test_les_pages_ne_disent_rien_de_la_regle_avant_la_mesure(protocole, tmp_path):
    conformes, etape = pages_avec(tmp_path, protocole)
    assert conformes.endswith("| inchangé | — |")
    assert etape.startswith("*À mesurer : la règle « un défaut ne compte que s'il est sur la pièce »")
    assert f"`{protocole['mesure']['commande']}`" in etape
    # la page publiée en est là tant que la mesure n'est pas dans le dépôt, et l'étape n'a pas encore de titre
    mesure = protocole["mesure"]
    if not (RESULTATS / mesure["decoupage"] / mesure["dossier"] / mesure["rapport"]).exists():
        journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
        assert "### Étape 7" not in journal and "L'étape 7 est déclarée" in journal.split("## La suite")[1]


def test_une_regle_confirmee_se_lit_dans_le_journal_sans_changer_le_point_de_depart(protocole, tmp_path):
    conformes, etape = pages_avec(tmp_path, protocole, vues_de_test())
    phrase, legende, lignes = etape.split("\n\n")
    assert phrase == (
        "**Vérifier.** Dans les 4 plis, les mêmes 1 passages défectueux sont jugés par 4 paires de modèles : la chaîne "
        "publiée en intercepte 4 sur 4, et avec la règle aucune n'est perdue. Passages conformes dont le modèle n'a "
        "jamais vu le connecteur : 0 sur 4 rejeté avec la règle, contre 4 sans elle. "
        + "".join(f"Le passage rétabli (pli {i}, objets parasites sur le convoyeur) garde un score de 0,10 pour un seuil "
                  "de 0,45, soit 0,350 d'écart. " for i in range(4))
        + "Le score change dans 4 sur 24 vues, dont 0 de pièces défectueuses. Sur les pièces défectueuses, la règle "
        "écarte la détection la plus confiante de 0 image, dont 0 où elle touchait un défaut annoté. Sur le test du "
        "découpage principal, connu avant la mesure : 1 sur 1 pièces défectueuses détectées et 0 sur 1 conforme rejetée "
        "avec la règle; le passage rétabli y garde un score de 0,10 pour un seuil de 0,45, soit 0,350 d'écart. Lecture, "
        "selon la grille fixée avant la mesure : règle confirmée.")
    # le tableau : chaque pli et le rappel, sans la règle puis avec elle, seuil et aire sous la courbe compris
    assert legende == "Dans chaque case : sans la règle · avec la règle."
    lignes = lignes.split("\n")
    assert lignes[0] == ("| Découpage | Seuil (validation) | Défectueuses interceptées | Conformes rejetées | AUROC | "
                         "Vues dont le score change |")
    assert lignes[2:] == [f"| {nom} | 0,45 · 0,45 | 1 sur 1 · 1 sur 1 | 1 sur 1 · 0 sur 1 | 1,00 · 1,00 | 1 sur 6 |"
                          for nom in ("pli 0", "pli 1", "pli 2", "pli 3", "test du découpage principal (rappel)")]
    # la ligne du tableau reste « inchangé » : la règle est essayée à part, elle n'est pas dans la chaîne publiée
    assert conformes.startswith("| Pièces conformes acceptées | **1 sur 1** | inchangé : une règle essayée à part, qui ne "
                                "compte un défaut que s'il est sur la pièce, en accepte 1 sur 1, et 4 sur 4 dans les plis, "
                                "sans perdre une pièce défectueuse; elle n'est pas dans la chaîne publiée |")


def test_une_regle_qui_coute_ou_qui_ne_change_rien_est_dite_telle_quelle(protocole, tmp_path):
    conformes, etape = pages_avec(tmp_path / "perdue", protocole, vues_de_test(defectueuse="a_cote", annote=True))
    assert "en intercepte 4 sur 4, et avec la règle 4 sont perdues." in etape
    assert "écarte la détection la plus confiante de 96 images, dont 64 où elle touchait un défaut annoté" in etape
    assert etape.split("\n\n")[0].endswith("Lecture, selon la grille fixée avant la mesure : règle non confirmée.")
    assert "| pli 0 | 0,45 · 0,45 | 1 sur 1 · 0 sur 1 | 1 sur 1 · 0 sur 1 | 1,00 · 0,00 | 4 sur 6 |" in etape
    assert "n'est pas retenue (règle non confirmée dans les plis) |" in conformes and "en accepte" not in conformes
    conformes, etape = pages_avec(tmp_path / "rien", protocole, vues_de_test(conforme="dedans"))
    assert "4 sur 4 rejeté avec la règle, contre 4 sans elle. Un passage conforme reste rejeté (pli 0, objets parasites " \
           "sur le convoyeur) : score de 0,70 pour un seuil de 0,45." in etape
    assert etape.split("\n\n")[0].endswith("Lecture, selon la grille fixée avant la mesure : règle sans effet.")
    assert "| pli 0 | 0,45 · 0,45 | 1 sur 1 · 1 sur 1 | 1 sur 1 · 1 sur 1 | 1,00 · 1,00 | 0 sur 6 |" in etape
    assert "n'est pas retenue (règle sans effet dans les plis) |" in conformes
