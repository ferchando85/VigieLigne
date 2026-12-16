"""Le protocole de l'étape 10 (la latence avec Core ML, répétée sur la machine ordinaire puis sur la machine dédiée),
tel qu'il est écrit avant toute mesure : il ne redéfinit rien de l'étape 5, le nombre de répétitions et l'ordre des
blocs sont fixés, et la grille ne dit « plus rapide » que si les deux blocs se séparent complètement. Puis la commande
qui fera la mesure, avec des moteurs d'imitation : l'ordre des blocs, un bloc complet jamais refait, un bloc
interrompu mis de côté, le détail qui redonne chaque chiffre du rapport. Enfin ce que les pages en écriront."""
import gzip
import hashlib
import json
import math
import re
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import repetitions as rep
from inspection.chemins import RACINE, RESULTATS
from inspection.evaluation import BUDGET_MS
from inspection.quantification import REFERENCE, lecture_du_budget
from scripts import banc_coreml_repete as commande
from scripts import remplir_readme as pages
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures

MOTEURS = [REFERENCE, "coreml_fp32", "coreml_fp16", "coreml_int8"]


@pytest.fixture(scope="module")
def protocoles():
    return rep.charger_protocoles()


@pytest.fixture(scope="module")
def protocole(protocoles):
    return protocoles[0]


@pytest.fixture(scope="module")
def etape5(protocoles):
    return protocoles[1]


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_de_l_etape_5(protocole, etape5):
    # les poids, les variantes, les formes, la référence, le budget et l'environnement se lisent dans l'étape 5
    assert not {"poids", "moteur", "reference", "budget", "environnement"} & set(protocole)
    assert (RACINE / "configs" / protocole["etape_5"]["protocole"]).exists()
    assert rep.moteurs_du_protocole(protocole, etape5) == [(REFERENCE, None), ("coreml_fp32", "fp32"),
                                                           ("coreml_fp16", "fp16"), ("coreml_int8", "int8")]
    ordre = protocole["repetitions"]["ordre_des_moteurs"]
    assert ordre[0] == "reference" and ordre[1:] == etape5["moteur"]["variantes"]       # la référence d'abord, comme le banc
    assert protocole["repetitions"]["partitions"] == ["val", "test"]
    # la variante lue est celle que la grille de l'étape 5 cite dans sa mesure publiée
    publie = json.loads((RESULTATS / etape5["mesure"]["decoupage"] / protocole["etape_5"]["rapport"]).read_text())
    citee = lecture_du_budget(publie)["variante_citee"]
    assert citee == rep.variante_lue(protocole, etape5) == f"coreml_{protocole['etape_5']['variante_citee']}"
    # tout s'écrit dans un dossier à part : le rapport de l'étape 5 n'est pas une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == "coreml_repetitions" and mesure["etape_du_journal"] == 10
    sorties = {mesure[cle].format(etat=etat) for cle in ("rapport", "detail") for etat in protocole["etats"]["ordre"]}
    assert sorties == {"ordinaire.json", "dedie.json", "detail_ordinaire.json.gz", "detail_dedie.json.gz"}
    assert protocole["etape_5"]["rapport"] not in sorties | {mesure["modeles"], mesure["synthese"]}


def test_le_nombre_de_repetitions_l_ordre_et_les_releves_sont_fixes_d_avance(protocole):
    assert protocole["repetitions"]["par_etat"] == 5
    assert protocole["etats"]["ordre"] == [rep.ORDINAIRE, rep.DEDIE] and set(protocole["etats"]) == {"ordre", rep.ORDINAIRE, rep.DEDIE}
    etat = protocole["etat_de_la_machine"]
    assert etat["fenetre_s"] == 10 and etat["noms_de_processus"] is False
    assert etat["releves"] == ["processeur_occupe_pct", "memoire_disponible_pct", "charge_1_min", "processus"]
    # la grille : une séparation complète, dont le hasard seul donne 2 rangements sur 252
    lecture, n = protocole["lecture"], protocole["repetitions"]["par_etat"]
    assert lecture["rangements"] == math.comb(2 * n, n) == 252 and lecture["separations_completes"] == 2
    assert lecture["chiffres"] == list(rep.CHIFFRES) and lecture["precision_ms"] == 0.1
    assert rep.decimales_de_la_grille(protocole) == 1
    assert {rep.PLUS_BAS, rep.PLUS_HAUT, rep.PAS_DE_DIFFERENCE, rep.PLUS_RAPIDE, rep.PLUS_LENTE,
            rep.PAS_DE_DIFFERENCE_MESURABLE, rep.PARTAGE, rep.INCOMPLETE} <= set(lecture)
    assert "toutes sous" in lecture["plus_bas"] and "toutes au-dessus" in lecture["plus_haut"]


def test_le_protocole_ne_promet_pas_plus_que_la_mesure():
    texte = rep.PROTOCOLE.read_text()
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    assert "n'est pas présentée comme\n#     temps réel" in texte and texte.count("temps") == 1
    for point in ("Ce qui sera publié, quoi qu'il arrive", "Ce que la mesure ne dira pas", "aucune n'est écartée",
                  "n'est donc pas tiré au sort", "la température n'est pas\n#     mesurée",
                  "Aucun nom de processus n'est relevé ni publié", "n'est pas réécrite", "moins d'une fois sur\n#     cent"):
        assert point in texte, point


# ------------------------------------------------------------------ la grille de lecture

def test_un_chiffre_ne_se_separe_que_si_les_deux_blocs_ne_se_chevauchent_pas():
    assert rep.separation([14.4, 14.5, 14.6], [14.1, 14.2, 14.3]) == rep.PLUS_BAS
    assert rep.separation([14.1, 14.2, 14.3], [14.4, 14.5, 14.6]) == rep.PLUS_HAUT
    # une seule valeur de l'autre côté, ou une égalité, et les blocs se chevauchent
    assert rep.separation([14.4, 14.5, 14.6], [14.1, 14.2, 14.5]) == rep.PAS_DE_DIFFERENCE
    assert rep.separation([14.4, 14.5], [14.2, 14.4]) == rep.PAS_DE_DIFFERENCE
    assert rep.separation([], [14.2]) is None and rep.separation([14.2], []) is None


def test_la_lecture_de_l_etape_demande_la_mediane_et_le_95e_centile():
    lire = rep.lecture_de_l_etape
    assert lire({"mediane": rep.PLUS_BAS, "p95": rep.PLUS_BAS}) == rep.PLUS_RAPIDE
    assert lire({"mediane": rep.PLUS_HAUT, "p95": rep.PLUS_HAUT}) == rep.PLUS_LENTE
    assert lire({"mediane": rep.PAS_DE_DIFFERENCE, "p95": rep.PAS_DE_DIFFERENCE}) == rep.PAS_DE_DIFFERENCE_MESURABLE
    # un seul des deux chiffres qui se sépare, ou deux sens contraires : partagé
    assert lire({"mediane": rep.PLUS_BAS, "p95": rep.PAS_DE_DIFFERENCE}) == rep.PARTAGE
    assert lire({"mediane": rep.PLUS_BAS, "p95": rep.PLUS_HAUT}) == rep.PARTAGE
    # un bloc incomplet ou un chiffre non mesuré : aucune des autres lectures n'est donnée
    assert lire({"mediane": rep.PLUS_BAS, "p95": rep.PLUS_BAS}, complet=False) == rep.INCOMPLETE
    assert lire({"mediane": rep.PLUS_BAS, "p95": None}) == rep.INCOMPLETE


# ------------------------------------------------------------------ des moteurs d'imitation

def faux_moteur(medianes, echecs=(), scores=None):
    """Un remplaçant de mesurer_un_moteur : des durées dont la médiane de la chaîne est celle demandée pour chaque
    répétition ({moteur: [médiane de la répétition 1, 2...]}), et 25 passages aux verdicts fixes."""
    appels = {}

    def mesurer(etape5, nom, precision, modeles, racine_brut, limite=None):
        rang = appels[nom] = appels.get(nom, 0) + 1
        if (nom, rang) in echecs:
            raise RuntimeError("l'inférence des passages a échoué (code 1)")
        mediane = medianes[nom][rang - 1]
        # une image sur dix a un recadrage plus long : le 95e centile de la chaîne est 2 ms au-dessus de sa médiane
        ms = {"etape1": [round(mediane - 6.03 + (i % 7) * 0.01, 2) for i in range(120)],
              "recadrage": [3.0 + (2.0 if i % 10 == 0 else 0.0) for i in range(120)],
              "etape2": [3.0] * 120}
        passages = [{"cle": f"connector/x/nominal/-/exp_{i}", "verdict": "NOK" if i < 20 else "OK",
                     "score": (scores or {}).get((nom, rang), 0.5) if i == 0 else round(0.9 - i * 0.03, 4)}
                    for i in range(25)]
        latence = rep.latence_des_durees(ms)
        latence.update(budget_ms_par_image=round(BUDGET_MS, 1),
                       tient_le_budget_p95=latence["chaine_sans_lecture"]["p95"] <= BUDGET_MS)
        return ({"latence": latence, "verdicts": {"nok": 20, "ok": 5}, "passages_sha256": rep.empreinte_des_passages(passages)},
                {"ms": ms, "passages": passages})
    return mesurer


def releve(occupe):
    return lambda fenetre: {"fenetre_s": fenetre, "processeur_occupe_pct": occupe, "memoire_disponible_pct": 87.0,
                            "charge_1_min": 1.5, "processus": 600}


def sans_verifier(fiche, etape5, dossier_poids=None):
    return {nom: {} for nom in fiche["modeles"]}


def preparer(protocole, etape5, racine):
    dossier = rep.dossier_des_mesures(protocole, etape5, racine)
    dossier.mkdir(parents=True)
    (dossier / protocole["mesure"]["modeles"]).write_text(json.dumps(
        {"modeles": {nom: {etape: {"fichier": f"{etape}_{nom}", "sha256": nom} for etape in ("etape1", "etape2")}
                     for nom in MOTEURS}}))
    return dossier


def medianes(base, decalages):
    return {nom: [round(depart + d, 2) for d in decalages]
            for nom, depart in zip(MOTEURS, (base + 5, base + 20, base, base))}


def bloc(protocole, etape5, racine, etat, valeurs, occupe=11.0, **options):
    return rep.mesurer_un_bloc(protocole, etape5, etat, racine, travail=racine / "travail",
                               mesurer=options.pop("mesurer", None) or faux_moteur(valeurs),
                               relever=releve(occupe), verifier=sans_verifier, **options)


ORDINAIRES, DEDIEES = (0.0, 0.1, 0.2, 0.1, 0.0), (-0.9, -0.8, -0.7, -0.8, -0.9)


@pytest.fixture()
def mesure_faite(protocole, etape5, tmp_path):
    """Deux blocs d'imitation complets : la machine dédiée va 0,7 à 0,9 ms plus vite, sans chevauchement."""
    dossier = preparer(protocole, etape5, tmp_path)
    bloc(protocole, etape5, tmp_path, rep.ORDINAIRE, medianes(14.4, ORDINAIRES))
    bloc(protocole, etape5, tmp_path, rep.DEDIE, medianes(14.4, DEDIEES), occupe=2.0)
    return tmp_path, dossier


def test_l_ordre_des_blocs_est_celui_du_protocole_et_un_bloc_complet_n_est_jamais_refait(protocole, etape5, tmp_path):
    dossier = preparer(protocole, etape5, tmp_path)
    with pytest.raises(rep.Arret, match="« ordinaire » se mesure avant « dedie »"):
        bloc(protocole, etape5, tmp_path, rep.DEDIE, medianes(14.4, DEDIEES))
    with pytest.raises(rep.Arret, match="état inconnu"):
        bloc(protocole, etape5, tmp_path, "tranquille", medianes(14.4, DEDIEES))
    rapport = bloc(protocole, etape5, tmp_path, rep.ORDINAIRE, medianes(14.4, ORDINAIRES))
    assert rapport["complet"] and [r["numero"] for r in rapport["repetitions"]] == [1, 2, 3, 4, 5]
    assert rapport["repetitions_prevues"] == protocole["repetitions"]["par_etat"] and "limite_vues" not in rapport
    # chaque répétition : l'état de la machine d'abord, puis la référence et les variantes dans l'ordre du protocole
    premiere = rapport["repetitions"][0]
    assert list(premiere["variantes"]) == MOTEURS and premiere["etat_de_la_machine"]["processeur_occupe_pct"] == 11.0
    assert "accord_avec_la_reference" not in premiere["variantes"][REFERENCE]
    assert premiere["variantes"]["coreml_int8"]["accord_avec_la_reference"]["verdicts_identiques"] == 25
    assert rapport["etat_final_de_la_machine"]["processus"] == 600 and rapport["meta"]["commande"].endswith(" ordinaire")
    # les empreintes des modèles sont celles de la fiche écrite à l'export
    assert rapport["modeles"]["coreml_int8"] == {"etape1": "coreml_int8", "etape2": "coreml_int8"}
    avant = (dossier / "ordinaire.json").read_bytes()
    with pytest.raises(rep.Arret, match="déjà mesuré"):
        bloc(protocole, etape5, tmp_path, rep.ORDINAIRE, medianes(10.0, ORDINAIRES))
    assert (dossier / "ordinaire.json").read_bytes() == avant
    # sans la fiche des modèles, aucun bloc ne part
    (dossier / protocole["mesure"]["modeles"]).rename(dossier / "ailleurs.json")
    with pytest.raises(rep.Arret, match="exporter"):
        bloc(protocole, etape5, tmp_path, rep.DEDIE, medianes(14.4, DEDIEES))


def test_un_bloc_interrompu_est_mis_de_cote_et_refait_en_entier(protocole, etape5, tmp_path):
    dossier = preparer(protocole, etape5, tmp_path)
    appels = {"n": 0}
    complet = faux_moteur(medianes(14.4, ORDINAIRES))

    def panne(*arguments, **options):
        appels["n"] += 1
        if appels["n"] > 2 * len(MOTEURS):              # la machine est reprise pendant la troisième répétition
            raise KeyboardInterrupt
        return complet(*arguments, **options)
    with pytest.raises(KeyboardInterrupt):
        bloc(protocole, etape5, tmp_path, rep.ORDINAIRE, None, mesurer=panne)
    interrompu = json.loads((dossier / "ordinaire.json").read_text())
    assert not interrompu["complet"] and len(interrompu["repetitions"]) == 2
    # le bloc suivant ne part pas d'un bloc interrompu
    with pytest.raises(rep.Arret, match="se mesure avant"):
        bloc(protocole, etape5, tmp_path, rep.DEDIE, medianes(14.4, DEDIEES))
    rapport = bloc(protocole, etape5, tmp_path, rep.ORDINAIRE, medianes(14.4, ORDINAIRES))
    assert rapport["complet"] and len(rapport["repetitions"]) == 5
    # rien n'est effacé : le rapport et le détail du bloc abandonné restent à côté
    assert json.loads((dossier / "ordinaire_abandonne_1.json").read_text()) == interrompu
    assert len(rep.lire_le_detail(dossier / "detail_ordinaire_abandonne_1.json.gz")["repetitions"]) == 2


def test_un_moteur_qui_echoue_est_publie_avec_son_echec_et_la_lecture_est_incomplete(protocole, etape5, tmp_path):
    dossier = preparer(protocole, etape5, tmp_path)
    valeurs = medianes(14.4, ORDINAIRES)
    rapport = bloc(protocole, etape5, tmp_path, rep.ORDINAIRE, None,
                   mesurer=faux_moteur(valeurs, echecs={("coreml_int8", 3)}))
    troisieme = rapport["repetitions"][2]["variantes"]
    assert troisieme["coreml_int8"] == {"echec": "RuntimeError: l'inférence des passages a échoué (code 1)"}
    assert troisieme["coreml_fp16"]["latence"] and rapport["complet"]                  # les autres sont mesurés
    bloc(protocole, etape5, tmp_path, rep.DEDIE, medianes(14.4, DEDIEES))
    synthese, _ = rep.relire(protocole, etape5, tmp_path)
    lue = synthese["variantes"]["coreml_int8"]
    assert len(lue["mediane"][rep.ORDINAIRE]) == 4 and lue["mediane"]["separation"] == rep.PLUS_BAS
    assert synthese["lecture"]["etape"] == rep.INCOMPLETE and not lue["verdicts_et_scores_identiques"]
    assert lue["tient_le_budget"] == {rep.ORDINAIRE: 4, rep.DEDIE: 5}
    assert (dossier / "synthese.json").exists()


def test_un_essai_s_ecrit_hors_des_mesures_publiees(protocole, etape5, tmp_path):
    dossier = preparer(protocole, etape5, tmp_path)
    rapport = bloc(protocole, etape5, tmp_path, rep.DEDIE, medianes(14.4, DEDIEES), limite=6)     # sans le bloc ordinaire
    assert rapport["limite_vues"] == 6 and len(rapport["repetitions"]) == rapport["repetitions_prevues"] == 1
    assert sorted(f.name for f in dossier.iterdir()) == [protocole["mesure"]["modeles"]]
    assert (tmp_path / "travail" / "essai" / "dedie.json").exists()


def test_la_synthese_lit_la_grille_a_la_precision_des_pages(protocole, etape5, mesure_faite):
    racine, dossier = mesure_faite
    shutil.copy(RESULTATS / etape5["mesure"]["decoupage"] / protocole["etape_5"]["rapport"],
                dossier.parent / protocole["etape_5"]["rapport"])
    synthese, verifies = rep.relire(protocole, etape5, racine)
    # 10 répétitions, 4 moteurs, 13 chiffres chacun (le nombre d'images, puis 3 chiffres pour chaque étape et la chaîne)
    assert verifies == 10 * len(MOTEURS) * 13
    lecture, lue = synthese["lecture"], synthese["variantes"]["coreml_int8"]
    assert lecture == {"variante": "coreml_int8", "precision_ms": 0.1, "mediane": rep.PLUS_BAS, "p95": rep.PLUS_BAS,
                       "etape": rep.PLUS_RAPIDE}
    assert lue["mediane"] == {rep.ORDINAIRE: [14.4, 14.5, 14.6, 14.5, 14.4], rep.DEDIE: [13.5, 13.6, 13.7, 13.6, 13.5],
                              "separation": rep.PLUS_BAS}
    assert lue["tient_le_budget"] == {rep.ORDINAIRE: 5, rep.DEDIE: 5} and lue["verdicts_et_scores_identiques"]
    assert synthese["variantes"]["coreml_fp32"]["tient_le_budget"] == {rep.ORDINAIRE: 0, rep.DEDIE: 0}
    assert "tient_le_budget" not in synthese["variantes"][REFERENCE]
    assert synthese["memes_modeles"] and synthese["repetitions_mesurees"] == {rep.ORDINAIRE: 5, rep.DEDIE: 5}
    assert synthese["budget_ms_par_image"] == round(BUDGET_MS, 1)
    etats = synthese["etat_de_la_machine"]
    assert etats[rep.ORDINAIRE]["processeur_occupe_pct"] == {"min": 11.0, "max": 11.0}
    assert etats[rep.DEDIE]["processeur_occupe_pct"] == {"min": 2.0, "max": 2.0} and "fenetre_s" not in etats[rep.DEDIE]
    # la mesure de l'étape 5 est située par rapport au bloc ordinaire, sans lecture
    publie = json.loads((RESULTATS / etape5["mesure"]["decoupage"] / protocole["etape_5"]["rapport"]).read_text())
    chaine = publie["variantes"]["coreml_int8"]["latence"]["chaine_sans_lecture"]
    assert synthese["etape_5"]["mediane"] == round(chaine["mediane"], 1) and synthese["etape_5"]["p95"] == round(chaine["p95"], 1)
    assert set(synthese["etape_5"]["par_rapport_au_bloc_ordinaire"]) == set(rep.CHIFFRES)
    assert "aucune lecture" in synthese["etape_5"]["note"]
    # relue, la synthèse redonne le même fichier : rien n'y dépend du moment où elle est faite
    avant = (dossier / "synthese.json").read_bytes()
    assert rep.relire(protocole, etape5, racine)[0] == synthese and (dossier / "synthese.json").read_bytes() == avant
    assert json.loads(avant)["meta"]["commande"].endswith(" relire")


def test_deux_valeurs_egales_a_la_precision_des_pages_se_chevauchent(protocole, etape5, tmp_path):
    preparer(protocole, etape5, tmp_path)
    # 14,44 ms d'un côté, 14,36 ms de l'autre : 14,4 ms des deux côtés à la précision des pages
    bloc(protocole, etape5, tmp_path, rep.ORDINAIRE, medianes(14.44, (0.0,) * 5))
    bloc(protocole, etape5, tmp_path, rep.DEDIE, medianes(14.36, (0.0,) * 5))
    synthese, _ = rep.relire(protocole, etape5, tmp_path)
    assert synthese["variantes"]["coreml_int8"]["mediane"]["separation"] == rep.PAS_DE_DIFFERENCE
    assert synthese["lecture"]["etape"] == rep.PAS_DE_DIFFERENCE_MESURABLE


def test_des_scores_qui_bougent_d_une_repetition_a_l_autre_sont_dits(protocole, etape5, tmp_path):
    preparer(protocole, etape5, tmp_path)
    bloc(protocole, etape5, tmp_path, rep.ORDINAIRE, medianes(14.4, ORDINAIRES))
    bloc(protocole, etape5, tmp_path, rep.DEDIE, None,
         mesurer=faux_moteur(medianes(14.4, DEDIEES), scores={("coreml_fp16", 4): 0.5001}))
    synthese, _ = rep.relire(protocole, etape5, tmp_path)
    identiques = {nom: v["verdicts_et_scores_identiques"] for nom, v in synthese["variantes"].items()}
    assert identiques == {REFERENCE: True, "coreml_fp32": True, "coreml_fp16": False, "coreml_int8": True}


def test_chaque_chiffre_du_rapport_se_recalcule_a_partir_du_detail_publie(protocole, etape5, mesure_faite):
    racine, dossier = mesure_faite
    publie = (dossier / "ordinaire.json").read_text()
    rapport, detail = json.loads(publie), rep.lire_le_detail(dossier / "detail_ordinaire.json.gz")
    assert rep.ecarts_avec_le_detail(rapport, detail) == ([], 5 * len(MOTEURS) * 13)
    # le détail garde, pour chaque image, la durée de chaque étape de la chaîne, et pour chaque passage son verdict
    une = detail["repetitions"][0]["variantes"]["coreml_int8"]
    assert set(une["ms"]) == set(rep.ETAPES_DE_LA_CHAINE) and len(une["passages"]) == 25
    # un chiffre retouché dans le rapport, ou une durée retouchée dans le détail, ne passe pas
    rapport["repetitions"][1]["variantes"]["coreml_int8"]["latence"]["chaine_sans_lecture"]["p95"] -= 0.5
    ecarts, _ = rep.ecarts_avec_le_detail(rapport, detail)
    assert len(ecarts) == 1 and "répétition 2, coreml_int8, chaine_sans_lecture" in ecarts[0]
    (dossier / "ordinaire.json").write_text(json.dumps(rapport))
    with pytest.raises(rep.Arret, match="ne redonne pas le rapport"):
        rep.relire(protocole, etape5, racine)
    # et sans les deux blocs, pas de synthèse
    (dossier / "ordinaire.json").write_text(publie)
    (dossier / "dedie.json").rename(dossier / "ailleurs.json")
    with pytest.raises(rep.Arret, match="pas de synthèse sans les deux blocs"):
        rep.relire(protocole, etape5, racine)


def test_la_latence_recalculee_est_celle_du_depot(tmp_path):
    from inspection.chaine import resumer_latences
    # sur les détections publiées de l'étape 5, les durées extraites redonnent la latence que le dépôt calcule
    from inspection.evaluation import charger_brut
    test = charger_brut("supervised_all", "test", "_coreml_int8")
    durees = rep.durees_par_image(test["vues"])
    assert len(durees["etape1"]) == sum(len(vue["images"]) for vue in test["vues"])
    attendu = resumer_latences(test["vues"])
    recalcule = rep.latence_des_durees(durees)
    assert recalcule == {cle: attendu[cle] for cle in recalcule} and recalcule["images"] == attendu["images"]
    publie = json.loads((RESULTATS / "supervised_all" / "coreml.json").read_text())["variantes"]["coreml_int8"]["latence"]
    assert all(publie[cle] == valeur for cle, valeur in recalcule.items())


# ------------------------------------------------------------------ les modèles, l'état de la machine, la commande

def test_l_empreinte_d_un_modele_couvre_le_nom_et_le_contenu_de_ses_fichiers(tmp_path):
    poids = tmp_path / "etape1.pt"
    poids.write_bytes(b"poids")
    assert rep.empreinte(poids) == hashlib.sha256(b"poids").hexdigest()            # un fichier : son SHA-256
    paquet = tmp_path / "etape1_int8.mlpackage"
    (paquet / "Data").mkdir(parents=True)
    (paquet / "Manifest.json").write_bytes(b"{}")
    (paquet / "Data" / "poids.bin").write_bytes(b"x" * 100)
    depart = rep.empreinte(paquet)
    (paquet / ".DS_Store").write_bytes(b"systeme")                                 # un fichier caché du système ne compte pas
    assert rep.empreinte(paquet) == depart
    (paquet / "Data" / "poids.bin").rename(paquet / "Data" / "autre.bin")
    assert rep.empreinte(paquet) != depart                                         # un nom qui change
    (paquet / "Data" / "autre.bin").rename(paquet / "Data" / "poids.bin")
    (paquet / "Data" / "poids.bin").write_bytes(b"x" * 99 + b"y")
    assert rep.empreinte(paquet) != depart                                         # un octet qui change


def test_les_modeles_sont_exportes_une_fois_et_verifies_avant_chaque_bloc(protocole, etape5, tmp_path, monkeypatch):
    poids = tmp_path / "poids"
    poids.mkdir()
    for nom in (etape5["poids"]["etape1"], etape5["poids"]["etape2"]):
        (poids / nom).write_bytes(nom.encode())
    # des poids qui ne sont pas ceux de la version publiée arrêtent tout, avant le moindre export
    with pytest.raises(rep.Arret, match="ne sont pas ceux de la version poids-v1 publiée"):
        rep.exporter_les_modeles(protocole, etape5, tmp_path / "resultats", poids)
    (poids / etape5["poids"]["etape1"]).unlink()
    with pytest.raises(rep.Arret, match="manquent"):
        rep.verifier_les_poids(etape5, poids)
    (poids / etape5["poids"]["etape1"]).write_bytes(b"x")

    exports = []

    def faux_export(source, moteur, precision, taille, calibration, fraction, cible, appareil):
        exports.append((Path(source).name, moteur, precision, taille, calibration, appareil))
        (Path(cible) / "Data").mkdir(parents=True)
        (Path(cible) / "Data" / "poids.bin").write_bytes(f"{Path(source).name} {precision}".encode())
        return 1.5
    monkeypatch.setattr(rep, "verifier_les_poids", lambda e5, dossier=None: {
        etape: Path(dossier) / e5["poids"][etape] for etape in ("etape1", "etape2")})
    monkeypatch.setattr(rep, "formes_fixes", lambda e5: ({"etape1": (480, 640), "etape2": (640, 640)},
                                                         {"etape1": [480, 640], "etape2": [640, 640]}))
    monkeypatch.setattr(rep, "exporter", faux_export)
    monkeypatch.setattr(rep, "unites_de_calcul", lambda modele: {"chargement": "CPU_AND_NE", "operations": None})
    fiche = rep.exporter_les_modeles(protocole, etape5, tmp_path / "resultats", poids)
    # les réglages de l'export sont ceux du banc de l'étape 5 : Core ML, formes fixes, aucune donnée de calibration
    assert exports == [(nom, "coreml", precision, forme, None, "cpu") for precision in etape5["moteur"]["variantes"]
                       for nom, forme in ((etape5["poids"]["etape1"], (480, 640)), (etape5["poids"]["etape2"], (640, 640)))]
    assert list(fiche["modeles"]) == MOTEURS and fiche["meta"]["commande"].endswith(" exporter")
    dossier = poids / rep.DOSSIER_DES_MODELES
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        f"{Path(etape5['poids'][etape]).stem}_{precision}.mlpackage" for etape in ("etape1", "etape2")
        for precision in etape5["moteur"]["variantes"])
    assert not list(poids.glob("*.mlpackage"))                         # rien n'est écrit à côté des modèles de l'étape 5
    assert fiche["modeles"]["coreml_int8"]["etape1"]["sha256"] == rep.empreinte(dossier / "etape1_int8.mlpackage")
    assert "/" not in fiche["modeles"]["coreml_int8"]["etape1"]["fichier"] and str(tmp_path) not in json.dumps(fiche)
    # une seconde fois : rien n'est refait
    with pytest.raises(rep.Arret, match="déjà exportés"):
        rep.exporter_les_modeles(protocole, etape5, tmp_path / "resultats", poids)
    assert len(exports) == 6
    # avant un bloc, chaque fichier doit être celui de la fiche
    chemins = rep.verifier_les_modeles(fiche, etape5, poids)
    assert chemins["coreml_fp16"]["etape2"] == dossier / "etape2_type_fp16.mlpackage"
    assert chemins[REFERENCE]["etape1"] == poids / etape5["poids"]["etape1"]
    (dossier / "etape2_type_fp16.mlpackage" / "Data" / "poids.bin").write_bytes(b"autre")
    with pytest.raises(rep.Arret, match="n'est plus le fichier de la fiche"):
        rep.verifier_les_modeles(fiche, etape5, poids)
    shutil.rmtree(dossier / "etape2_type_fp16.mlpackage")
    with pytest.raises(rep.Arret, match="manque"):
        rep.verifier_les_modeles(fiche, etape5, poids)


def test_l_etat_de_la_machine_ne_releve_que_des_nombres(protocole):
    etat = rep.etat_de_la_machine(0.05)
    assert list(etat) == ["fenetre_s", *protocole["etat_de_la_machine"]["releves"]]
    assert all(isinstance(valeur, (int, float)) and not isinstance(valeur, bool) for valeur in etat.values())
    assert 0 <= etat["processeur_occupe_pct"] <= 100 and 0 < etat["memoire_disponible_pct"] <= 100
    assert etat["processus"] >= 1 and etat["charge_1_min"] >= 0
    # aucun nom de processus n'est lu : le module ne demande ni la liste des processus ni leurs noms
    source = Path(rep.__file__).read_text()
    assert "process_iter" not in source and ".name()" not in source and "cmdline" not in source


def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, etape5, capsys, monkeypatch, tmp_path):
    assert commande.SOUS_COMMANDES == ("exporter", rep.ORDINAIRE, rep.DEDIE, "relire")
    source = Path(commande.__file__).read_text()
    assert source.count("add_argument(") == 2 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    # hors de l'environnement du protocole, elle le dit au lieu de mesurer
    complet = {"coremltools": "9.0", "numpy": etape5["environnement"]["numpy_au_plus"], "scikit-learn": "1.9.1",
               "psutil": "7.0.0"}
    assert commande.ce_qui_manque(etape5, ("Darwin", "arm64"), complet) == []
    assert "macOS" in commande.ce_qui_manque(etape5, ("Linux", "x86_64"), complet)[0]
    assert commande.ce_qui_manque(etape5, ("Darwin", "arm64"), dict(complet, psutil=None)) == [
        "le paquet psutil n'est pas installé"]
    monkeypatch.setattr(commande.banc_coreml, "ce_qui_manque", lambda *a, **k: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("exporter", rep.ORDINAIRE, rep.DEDIE):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    with pytest.raises(SystemExit, match="l'export se fait une fois"):
        commande.main(["exporter", "--limite", "6"])
    # la sous-commande inconnue est refusée par l'analyseur
    with pytest.raises(SystemExit):
        commande.main(["dedie_bis"])


def test_relire_se_lance_partout_et_dit_la_lecture(protocole, etape5, mesure_faite, monkeypatch, capsys):
    racine, dossier = mesure_faite
    relire = rep.relire
    monkeypatch.setattr(rep, "relire", lambda p, e: relire(p, e, racine))
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert "520 chiffres de latence des deux rapports se recalculent à partir du détail publié" in sortie
    assert "coreml_int8, médiane de la chaîne en ms : ordinaire [14.4, 14.5, 14.6, 14.5, 14.4], dédié [13.5, 13.6, 13.7, 13.6, 13.5] -> plus bas" in sortie
    assert sortie.strip().endswith("Lecture, selon la grille fixée avant la mesure : plus rapide")
    (dossier / "dedie.json").rename(dossier / "ailleurs.json")
    with pytest.raises(SystemExit, match="Arrêt : le bloc « dedie » n'est pas mesuré"):
        commande.main(["relire"])
    # chaque lecture et chaque séparation de la grille a son libellé
    assert set(commande.LECTURES) == {rep.PLUS_RAPIDE, rep.PLUS_LENTE, rep.PAS_DE_DIFFERENCE_MESURABLE, rep.PARTAGE, rep.INCOMPLETE}
    assert set(commande.SEPARATIONS) == {rep.PLUS_BAS, rep.PLUS_HAUT, rep.PAS_DE_DIFFERENCE, None}


def test_le_banc_et_les_repetitions_lancent_la_meme_commande_d_inference(etape5):
    from inspection import quantification
    modeles = {"etape1": Path("a") / "etape1_int8.mlpackage", "etape2": Path("a") / "etape2_type_int8.mlpackage"}
    ligne = quantification.commande_de_la_chaine("supervised_all", modeles, 640, 640, "_coreml_int8", "cpu")
    assert ligne[1].endswith("inferer_passages.py") and ligne[ligne.index("--partitions") + 1:][:2] == ["val", "test"]
    assert ligne[ligne.index("--suffixe") + 1] == quantification.suffixe_brut("coreml", "int8") == "_coreml_int8"
    assert quantification.suffixe_brut("coreml", None) == "_coreml_reference" and "--limite" not in ligne
    assert quantification.commande_de_la_chaine("supervised_all", modeles, 640, 640, "_x", "cpu", 6)[-2:] == ["--limite", "6"]
    # les deux la construisent par la même fonction, et les répétitions écrivent leurs détections hors du dépôt publié
    assert "commande_de_la_chaine(" in Path(quantification.__file__).read_text().split("def lancer(")[1]
    source = Path(rep.__file__).read_text()
    assert "commande_de_la_chaine(" in source and '"VIGIELIGNE_RESULTATS": str(racine_brut)' in source
    assert rep.dossier_de_travail().parent.name == "executions"
    assert "executions/" in (RACINE / ".gitignore").read_text().splitlines()


# ------------------------------------------------------------------ ce que les pages en écriront

def mesures_des_pages(racine):
    """Les mesures publiées (sans les détections brutes), copiées dans `racine` : les pages s'y remplissent comme
    dans le dépôt, avec en plus ce que le test y dépose."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "coreml_repetitions", "flux_cameras",
                                                                         "moins_de_pixels"))
    return Mesures(resultats=cible)


def deposer(protocole, etape5, racine, ordinaires=ORDINAIRES, dediees=DEDIEES, base=14.4):
    cible = racine / "resultats"
    mesures_des_pages(racine)
    preparer(protocole, etape5, cible)
    bloc(protocole, etape5, cible, rep.ORDINAIRE, medianes(base, ordinaires))
    bloc(protocole, etape5, cible, rep.DEDIE, medianes(base, dediees), occupe=2.0)
    return rep.relire(protocole, etape5, cible)[0]


def cadence(mesures):
    return next(ligne for ligne in pages.bloc_journal(mesures).split("\n") if ligne.startswith("| Cadence"))


def test_avant_la_mesure_les_pages_ne_disent_rien_des_repetitions(protocole, tmp_path):
    mesures = mesures_des_pages(tmp_path)
    texte = pages.bloc_journal(mesures, "repetitions")
    assert texte.startswith("*À mesurer : la latence de la chaîne avec Core ML, répétée")
    assert texte.endswith(f"`{protocole['mesure']['commande']} dedie`")
    assert "Répétée" not in cadence(mesures) and cadence(mesures).endswith(f"| {pages._jo_etape(5)} |")
    assert "repetitions" in SECTIONS_JOURNAL
    # un bloc seul ne suffit pas : sans la synthèse, la page ne change pas
    preparer(protocole, etape5 := rep.charger_protocoles()[1], tmp_path / "resultats")
    bloc(protocole, etape5, tmp_path / "resultats", rep.ORDINAIRE, medianes(14.4, ORDINAIRES))
    assert pages.bloc_journal(mesures, "repetitions") == texte


def test_une_machine_dediee_plus_rapide_est_ecrite_avec_ses_deux_blocs(protocole, etape5, tmp_path):
    synthese = deposer(protocole, etape5, tmp_path)
    mesures = mesures_des_pages(tmp_path)
    texte = pages.bloc_journal(mesures, "repetitions")
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']}, 5 répétitions par état de la machine, toutes "
                            "avec les mêmes fichiers de modèles. Latence de la chaîne, budget de 22,2 ms par image :")
    # une ligne par moteur, la variante lue en gras, les valeurs à 0,1 ms
    assert ("| **Core ML INT8** | de 14,4 à 14,6 ms | de 13,5 à 13,7 ms | de 16,4 à 16,6 ms | de 15,5 à 15,7 ms | "
            "10 sur 10 |") in texte
    assert "| PyTorch (référence) | de 19,4 à 19,6 ms | de 18,5 à 18,7 ms |" in texte and "| 0 sur 10 |" in texte
    assert texte.count("\n| ") == 1 + 1 + len(MOTEURS)
    assert ("Médiane : valeurs plus basses sur la machine dédiée, sans chevauchement. 95e centile : valeurs plus "
            "basses sur la machine dédiée, sans chevauchement.") in texte
    assert ("Processeur occupé : 11,0 % à chaque répétition sur la machine ordinaire, 2,0 % à chaque répétition sur la "
            "machine dédiée.") in texte
    assert "chaque moteur a rendu les mêmes verdicts et les mêmes scores" in texte
    # hors de la grille : les chiffres des autres moteurs qui se séparent sont nommés un à un, sans lecture
    assert ("Hors de la grille, 6 chiffres des autres moteurs se séparent d'un bloc à l'autre, sans chevauchement : la "
            "médiane de PyTorch (référence), plus basse sur la machine dédiée; le 95e centile de PyTorch (référence), "
            "plus bas sur la machine dédiée; la médiane de Core ML FP32, plus basse sur la machine dédiée; ") in texte
    assert "le 95e centile de Core ML FP16, plus bas sur la machine dédiée. Aucune lecture n'en est tirée." in texte
    assert "Charge moyenne sur 1 minute : 1,50 à chaque répétition, puis 1,50 à chaque répétition." in texte
    # la mesure de l'étape 5 est située, sans lecture
    assert "La mesure de l'étape 5 pour cette variante, 14,4 ms à la médiane et 19,2 ms au 95e centile, tombe parmi les valeurs du bloc ordinaire pour la médiane et au-dessus des valeurs du bloc ordinaire pour le 95e centile." in texte
    assert "aucune lecture n'en est tirée" in texte
    assert texte.endswith("Lecture, selon la grille fixée avant la mesure : **plus rapide sur la machine dédiée**. La "
                          "médiane et le 95e centile de Core ML INT8 y sont plus bas, sans chevauchement avec le bloc "
                          "ordinaire.")
    # le tableau garde la mesure de l'étape 5 et met à côté l'étendue des 10 répétitions
    ligne = cadence(mesures)
    assert "Core ML INT8 : 14,4 ms à la médiane et 19,2 ms au 95e centile" in ligne
    assert (f"Répétée 10 fois sur {synthese['materiel'].split(' (')[0]} à l'étape 10, la médiane de Core ML INT8 va de "
            "13,5 à 14,6 ms et son 95e centile de 15,5 à 16,6 ms |") in ligne
    # le lien vers l'étape 10 n'apparaît que lorsque le journal a sa section
    assert ligne.endswith(f"| {pages._jo_etape(5)}" + (f", {pages._jo_etape(10)} |" if 10 in ETAPES_JOURNAL else " |"))


@pytest.mark.parametrize("ordinaires, dediees, attendu", [
    ((0.0, 0.1, 0.2, 0.1, 0.0), (0.0, 0.1, -0.2, 0.1, 0.3),
     "**pas de différence mesurable**. Pour la médiane comme pour le 95e centile de Core ML INT8, les valeurs des deux "
     "blocs se chevauchent."),
    ((0.0, 0.1, 0.2, 0.1, 0.0), (0.9, 0.8, 0.7, 0.8, 0.9),
     "**plus lente sur la machine dédiée**. La médiane et le 95e centile de Core ML INT8 y sont plus hauts, sans "
     "chevauchement avec le bloc ordinaire."),
])
def test_les_autres_lectures_s_ecrivent_sans_etre_adoucies(protocole, etape5, tmp_path, ordinaires, dediees, attendu):
    deposer(protocole, etape5, tmp_path, ordinaires, dediees)
    texte = pages.bloc_journal(mesures_des_pages(tmp_path), "repetitions")
    assert texte.endswith("Lecture, selon la grille fixée avant la mesure : " + attendu)
    assert "plus rapide" not in texte


def test_un_chevauchement_dit_ce_qu_il_recouvre_et_les_autres_moteurs_sont_dits(protocole, etape5, tmp_path):
    # 4 valeurs dédiées sous toutes les ordinaires, 1 au-dessus de toutes : la grille dit « se chevauchent », la page
    # écrit le compte à côté, pour que le mot ne cache pas ce qu'il recouvre
    synthese = deposer(protocole, etape5, tmp_path, (0.0, 0.1, 0.2, 0.1, 0.0), (-0.2, -0.3, -0.2, -0.2, 0.6))
    assert synthese["lecture"]["etape"] == rep.PAS_DE_DIFFERENCE_MESURABLE
    compte = "(sur les 5 valeurs du bloc dédié, 4 sont sous toutes celles du bloc ordinaire et 1 est au-dessus de toutes)"
    texte = pages.bloc_journal(mesures_des_pages(tmp_path), "repetitions")
    assert (f"Médiane : les valeurs des deux blocs se chevauchent {compte}. 95e centile : les valeurs des deux blocs se "
            f"chevauchent {compte}. Hors de la grille, aucun chiffre des autres moteurs ne se sépare d'un bloc à "
            "l'autre. Avant chaque répétition") in texte
    assert texte.endswith("**pas de différence mesurable**. Pour la médiane comme pour le 95e centile de Core ML INT8, "
                          "les valeurs des deux blocs se chevauchent.")
    # un seul chiffre séparé hors de la grille : au singulier, avec son sens, et la lecture ne change pas
    cible = rep.dossier_des_mesures(protocole, etape5, tmp_path / "resultats") / protocole["mesure"]["synthese"]
    synthese["variantes"][REFERENCE]["mediane"]["separation"] = rep.PLUS_HAUT
    cible.write_text(json.dumps(synthese))
    texte = pages.bloc_journal(mesures_des_pages(tmp_path), "repetitions")
    assert ("Hors de la grille, 1 chiffre des autres moteurs se sépare d'un bloc à l'autre, sans chevauchement : la "
            "médiane de PyTorch (référence), plus haute sur la machine dédiée. Aucune lecture n'en est tirée.") in texte
    assert texte.endswith("les valeurs des deux blocs se chevauchent.")
    # des valeurs dédiées toutes parmi les ordinaires : rien à compter, la phrase reste nue
    lue = synthese["variantes"]["coreml_int8"]
    for chiffre in rep.CHIFFRES:
        lue[chiffre][rep.DEDIE] = list(lue[chiffre][rep.ORDINAIRE])
    cible.write_text(json.dumps(synthese))
    texte = pages.bloc_journal(mesures_des_pages(tmp_path), "repetitions")
    assert "Médiane : les valeurs des deux blocs se chevauchent. 95e centile : les valeurs des deux blocs se chevauchent. Hors" in texte
    assert set(pages.REP_CHIFFRES) == set(rep.CHIFFRES)
    assert all(set(sens) == {rep.PLUS_BAS, rep.PLUS_HAUT} for _, sens in pages.REP_CHIFFRES.values())


def test_un_resultat_partage_dit_lequel_des_deux_chiffres_se_separe(protocole, etape5, tmp_path):
    synthese = deposer(protocole, etape5, tmp_path)
    cible = rep.dossier_des_mesures(protocole, etape5, tmp_path / "resultats") / protocole["mesure"]["synthese"]
    lue = synthese["variantes"]["coreml_int8"]
    lue["p95"][rep.DEDIE][0] = lue["p95"][rep.ORDINAIRE][0]            # un 95e centile dédié parmi les ordinaires
    lue["p95"]["separation"] = synthese["lecture"]["p95"] = rep.separation(lue["p95"][rep.ORDINAIRE], lue["p95"][rep.DEDIE])
    synthese["lecture"]["etape"] = rep.lecture_de_l_etape({c: synthese["lecture"][c] for c in rep.CHIFFRES})
    cible.write_text(json.dumps(synthese))
    texte = pages.bloc_journal(mesures_des_pages(tmp_path), "repetitions")
    assert texte.endswith("Lecture, selon la grille fixée avant la mesure : **résultat partagé**. Pour Core ML INT8, "
                          "médiane : valeurs plus basses sur la machine dédiée, sans chevauchement; 95e centile : les "
                          "valeurs des deux blocs se chevauchent.")
    # incomplète : la grille ne se lit pas, et la page le dit au lieu de donner une autre lecture
    synthese["lecture"]["etape"], synthese["repetitions_mesurees"][rep.DEDIE] = rep.INCOMPLETE, 4
    cible.write_text(json.dumps(synthese))
    texte = pages.bloc_journal(mesures_des_pages(tmp_path), "repetitions")
    assert "5 répétitions par état de la machine prévues, 5 et 4 mesurées" in texte
    assert texte.endswith("**lecture incomplète**. Un bloc n'a pas ses 5 répétitions mesurées pour Core ML INT8 : la "
                          "grille ne se lit pas.")
    # chaque lecture et chaque séparation de la grille a sa phrase
    assert set(pages.REP_SEPARATIONS) == {rep.PLUS_BAS, rep.PLUS_HAUT, rep.PAS_DE_DIFFERENCE, None}
    assert set(pages.REP_POSITIONS) == {"sous", "dans", "au_dessus"}


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape5):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count("<!-- debut:journal repetitions -->") == 1 and f"(../configs/{rep.PROTOCOLE.name})" in journal
    dossier = rep.dossier_des_mesures(protocole, etape5)
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal repetitions -->" in suite) == (not mesuree) == (10 not in ETAPES_JOURNAL)
    if not mesuree:
        assert "L'étape 10 est déclarée" in suite and "*À mesurer : la latence de la chaîne avec Core ML, répétée" in suite
        assert f"`{mesure['commande']} dedie`" in suite
        # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    for sous_commande in ("exporter", rep.ORDINAIRE, rep.DEDIE):
        assert f"`{mesure['commande']} {sous_commande}`" in provenance
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()


def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape5):
    dossier = rep.dossier_des_mesures(protocole, etape5)
    if not (dossier / protocole["mesure"]["synthese"]).exists():
        pytest.skip("étape 10 pas encore mesurée")
    blocs = {etat: json.loads((dossier / protocole["mesure"]["rapport"].format(etat=etat)).read_text())
             for etat in protocole["etats"]["ordre"]}
    for etat, rapport in blocs.items():
        detail = rep.lire_le_detail(dossier / protocole["mesure"]["detail"].format(etat=etat))
        assert rep.ecarts_avec_le_detail(rapport, detail)[0] == [], etat
        assert rapport["complet"] and "limite_vues" not in rapport and not rapport["meta"]["code"]["modifie"]
        # aucun nom de processus, aucun chemin de la machine
        assert all(set(r["etat_de_la_machine"]) == {"fenetre_s", *protocole["etat_de_la_machine"]["releves"]}
                   for r in rapport["repetitions"])
        assert "/Users/" not in json.dumps(rapport)
    publie = json.loads((RESULTATS / etape5["mesure"]["decoupage"] / protocole["etape_5"]["rapport"]).read_text())
    attendue = rep.synthese(protocole, etape5, blocs, publie)
    assert json.loads((dossier / protocole["mesure"]["synthese"]).read_text()) == attendue
    fiche = json.loads((dossier / protocole["mesure"]["modeles"]).read_text())
    assert all(blocs[etat]["modeles"] == {nom: {etape: modele["sha256"] for etape, modele in etapes.items()}
                                          for nom, etapes in fiche["modeles"].items()} for etat in blocs)
    # le protocole a reçu une note datée entre les deux blocs : ce qui est écrit avant elle cite l'empreinte qu'elle
    # donne, le bloc dédié cite le fichier tel qu'il est; le journal cite le code de chaque moment
    texte = rep.PROTOCOLE.read_text()
    avant = re.search(r"l'empreinte SHA-256 de ce fichier était\n# ([0-9a-f]{64}) :", texte).group(1)
    assert "NOTE DU 8 DÉCEMBRE 2026" in texte
    assert fiche["meta"]["protocole_sha256"] == blocs[rep.ORDINAIRE]["meta"]["protocole_sha256"] == avant
    assert blocs[rep.DEDIE]["meta"]["protocole_sha256"] == hashlib.sha256(rep.PROTOCOLE.read_bytes()).hexdigest() != avant
    assert blocs[rep.DEDIE]["definition"] == protocole["etats"][rep.DEDIE] and "affichage" in blocs[rep.DEDIE]["definition"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    etape = journal.split("### Étape 10 : ")[1].split("\n## ")[0]
    cite = re.search(r"^Commits : protocole \[`([0-9a-f]{7})`\].*code \[`([0-9a-f]{7})`\].*note du protocole \[`([0-9a-f]{7})`\]",
                     etape, flags=re.M)
    assert all(r["meta"]["code"]["commit"].startswith(cite.group(2)) for r in (fiche, blocs[rep.ORDINAIRE]))
    assert blocs[rep.DEDIE]["meta"]["code"]["commit"].startswith(cite.group(3))
    # le premier bloc dédié, interrompu, reste publié à côté : incomplet, cité par le journal, lu par aucune synthèse
    abandonne = json.loads((dossier / protocole["mesure"]["rapport"].format(etat="dedie_abandonne_1")).read_text())
    assert abandonne["etat"] == rep.DEDIE and abandonne["complet"] is False
    assert 0 < len(abandonne["repetitions"]) < protocole["repetitions"]["par_etat"]
    assert abandonne["meta"]["protocole_sha256"] == avant and "/Users/" not in json.dumps(abandonne)
    detail = rep.lire_le_detail(dossier / protocole["mesure"]["detail"].format(etat="dedie_abandonne_1"))
    assert rep.ecarts_avec_le_detail(abandonne, detail)[0] == []
    realiser = etape.split("**Réaliser.**")[1].split("<!--")[0]
    assert "dedie_abandonne_1.json" in etape and "aucune lecture" in realiser
    # ce que le journal écrit à la main de cette mesure se retrouve dans les fichiers publiés
    agir = etape.split("**Agir.**")[1].split("\nCommits : ")[0]
    lue, v, derniere = attendue["lecture"]["variante"], attendue["variantes"], protocole["repetitions"]["par_etat"] - 1
    assert attendue["lecture"]["etape"] == rep.PAS_DE_DIFFERENCE_MESURABLE
    assert agir.strip().startswith("Pas de différence mesurable.") and "reste ouverte" in agir
    # « toutes les valeurs du bloc dédié sauf une sont sous celles du bloc ordinaire », « la dernière du bloc »
    for chiffre in rep.CHIFFRES:
        ordinaires, dediees = v[lue][chiffre][rep.ORDINAIRE], v[lue][chiffre][rep.DEDIE]
        assert [i for i, x in enumerate(dediees) if x >= min(ordinaires)] == [derniere] and dediees[derniere] > max(ordinaires)
    assert "sauf une" in agir and "la dernière du bloc" in agir
    # « les trois autres moteurs, mesurés dans la même répétition, restent parmi les valeurs des autres répétitions »
    autres = [nom for nom in v if nom != lue]
    assert len(autres) == 3 and "les trois autres moteurs" in agir
    for nom in autres:
        for chiffre in rep.CHIFFRES:
            dediees = v[nom][chiffre][rep.DEDIE]
            assert min(dediees[:derniere]) <= dediees[derniere] <= max(dediees[:derniere]), (nom, chiffre)
    # « son écart tient à la première étape de la chaîne seulement » : les médianes par étape, dans le rapport du bloc
    par_etape = {e: [r["variantes"][lue]["latence"][e]["mediane"] for r in blocs[rep.DEDIE]["repetitions"]]
                 for e in rep.ETAPES_DE_LA_CHAINE}
    assert par_etape["etape1"][derniere] > max(par_etape["etape1"][:derniere])
    assert all(min(par_etape[e][:derniere]) <= par_etape[e][derniere] <= max(par_etape[e][:derniere])
               for e in ("recadrage", "etape2"))
    assert "première étape de la chaîne seulement" in agir and "la cause n'est pas connue" in agir
    # « des chiffres se séparent dans les deux sens » : la médiane de la référence plus haute, un 95e centile plus bas
    assert v[REFERENCE]["mediane"]["separation"] == rep.PLUS_HAUT
    assert any(v[nom]["p95"]["separation"] == rep.PLUS_BAS for nom in autres if nom != REFERENCE)
    assert "des chiffres se séparent dans les deux sens" in agir
    # le budget, tenu à chaque répétition des deux blocs par les deux variantes qui le tenaient à l'étape 5
    tenaient, total = lecture_du_budget(publie)["tiennent_le_budget"], sum(attendue["repetitions_mesurees"].values())
    assert sorted(nom for nom, x in v.items() if sum(x.get("tient_le_budget", {}).values()) == total) == sorted(tenaient)
    assert len(tenaient) == 2 and "les deux variantes qui le tenaient à l'étape 5" in agir
    # « la charge moyenne relevée avant sa première répétition est la plus haute du bloc »
    charges = [r["etat_de_la_machine"]["charge_1_min"] for r in blocs[rep.DEDIE]["repetitions"]]
    assert charges[0] == max(charges) and "est la plus haute du bloc" in realiser
    # le journal dit ce qui a été ajouté au bloc après la mesure, et ne nomme aucune application
    assert "Trois éléments du bloc qui suit ont été ajoutés après la mesure" in realiser
