"""L'étape 22 du journal (l'adoption du traitement).

D'abord son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 11 et 20; le rejeu
est fixé pour les trois exécutions; les deux références reprennent des traitements de l'étape 11; l'option de la
commande et ce qu'elle refuse sont écrits; les répétitions et leur ordre sont fixés; la grille n'a que trois
lectures; ce qui suit chaque lecture est fixé; et ce qu'il dit connu d'avance se retrouve dans les mesures publiées
des étapes 0, 11, 20 et 21.
"""
import json
import random
import re
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RACINE = Path(__file__).resolve().parents[1]
RESULTATS = RACINE / "resultats"
PROTOCOLE = RACINE / "configs" / "traitement_adopte.toml"
LECTURES = {"adopte", "non_adopte", "incomplete"}
DEPART, PUBLIEE = "pytorch_lots_decodage_decale", "coreml_int8_decodage_decale"
ADOPTE = "coreml_int8_processus_320_recadrage_fils"
COLONNES = ["chaine", "etape1", "etape1_preparation", "etape1_moteur", "etape1_suite", "recadrage", "etape2",
            "etape2_preparation", "etape2_moteur", "etape2_suite", "appels_etape2"]


def a_plat(texte):
    """Les commentaires du protocole sur une seule ligne : une phrase s'y retrouve où qu'elle soit coupée."""
    return re.sub(r"\s+", " ", " ".join(ligne.lstrip("#") for ligne in texte.splitlines() if ligne.startswith("#")))


def plage(valeurs):
    """La plus petite et la plus grande valeur, comme les pages les écrivent : à 0,1 ms, avec une virgule."""
    bas, haut = (f"{valeur:.1f}".replace(".", ",") for valeur in (min(valeurs), max(valeurs)))
    return bas if bas == haut else f"{bas} à {haut}"


def lire(nom):
    return tomllib.loads((RACINE / "configs" / nom).read_text())


def publie(*morceaux):
    return json.loads(RESULTATS.joinpath(*morceaux).read_text())


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    return lire(protocole["etape_11"]["protocole"])


@pytest.fixture(scope="module")
def etape20(protocole):
    return lire(protocole["etape_20"]["protocole"])


@pytest.fixture(scope="module")
def texte():
    return a_plat(PROTOCOLE.read_text())


# ------------------------------------------------------------------ le protocole, écrit avant la mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_11_et_20(protocole, etape11, etape20):
    assert protocole["mesure"]["etape_du_journal"] == 22
    assert protocole["mesure"]["commande"] == "python scripts/banc_traitement_adopte.py"
    # le flux, la chaîne en ligne, l'arrivée, l'état de la machine et le traitement à adopter se lisent ailleurs
    for section in ("flux", "arrivees", "etat_de_la_machine", "etape_5", "etape_10", "chaines", "recadrage"):
        assert section not in protocole
    e11, e20, e21 = protocole["etape_11"], protocole["etape_20"], protocole["etape_21"]
    assert e11["protocole"] == "latence_flux.toml" and e11["arrivee"] in etape11["arrivees"]["noms"]
    assert (e11["protocole"], e11["arrivee"]) == (etape20["etape_11"]["protocole"], etape20["etape_11"]["arrivee"])
    assert (e11["dossier"], e11["synthese"]) == (etape11["mesure"]["dossier"], etape11["mesure"]["synthese"])
    assert (e20["dossier"], e20["synthese"]) == (etape20["mesure"]["dossier"], etape20["mesure"]["synthese"])
    etape21 = lire("traitement_dans_les_plis.toml")["mesure"]
    assert (e21["dossier"], e21["synthese"]) == (etape21["dossier"], etape21["synthese"])
    # la mesure s'écrit dans un dossier à elle
    dossiers = {lire(chemin.name)["mesure"]["dossier"] for chemin in (RACINE / "configs").glob("*.toml")
                if chemin != PROTOCOLE and "dossier" in lire(chemin.name).get("mesure", {})}
    assert protocole["mesure"]["dossier"] == "traitement_adopte" not in dossiers


def test_le_traitement_est_celui_de_l_etape_20_et_les_references_celles_de_l_etape_11(protocole, etape11, etape20,
                                                                                       texte):
    t, e11 = protocole["traitements"], protocole["etape_11"]
    assert (t["depart"], t["publiee"], t["adopte"]) == (DEPART, PUBLIEE, ADOPTE)
    # le traitement à adopter est celui que l'étape 20 a lu, pris dans son protocole : ce fichier ne le redéfinit pas
    assert ADOPTE not in t and etape20["traitements"]["lus"] == [ADOPTE] == [protocole["etape_20"]["traitement"]]
    adopte = etape20["traitements"][ADOPTE]
    assert (adopte["moteur"], adopte["chaine"], adopte["copies"], adopte["recadrage"]) \
        == ("coreml_int8_320", "320_640", "processus", "fils")
    # chaque référence reprend un traitement de l'étape 11, avec ses deux tailles et le rejeu fixé, sans copie
    for nom, de_l_etape_11 in ((DEPART, e11["depart"]), (PUBLIEE, e11["publiee"])):
        publiee, reference = etape11["traitements"][de_l_etape_11], t[nom]
        assert {cle: reference[cle] for cle in publiee} == publiee and "copies" not in reference
        assert set(reference) == set(publiee) | {"chaine", "decodage_apres_periodes"}
        assert reference["chaine"] == "640_640"
    assert (e11["depart"], e11["publiee"]) == ("pytorch_lots", "coreml_int8")
    assert e11["publiee"] == etape11["lecture"]["traitement"]        # celle que le tableau du journal lit aujourd'hui
    assert t[DEPART]["lot_max"] == 3 and t[DEPART]["moteur"] == "pytorch_fp32" and t[PUBLIEE]["lot_max"] == 1
    assert "Rien n'est exporté ni réentraîné" in texte
    assert "Le traitement lui-même ne change pas" in texte
    assert "Leurs mesures restent publiées" in texte


def test_le_rejeu_est_fixe_pour_les_trois_executions(protocole, etape20, texte):
    rejeu, t = protocole["rejeu"], protocole["traitements"]
    assert rejeu["decodage_apres_periodes"] == 0.5 == etape20["traitements"][ADOPTE]["decodage_apres_periodes"]
    assert all(t[nom]["decodage_apres_periodes"] == rejeu["decodage_apres_periodes"] for nom in (DEPART, PUBLIEE))
    for phrase in ("décode l'image suivante une demi-période après la livraison",
                   "il retire du calcul un travail que le banc ajoutait",
                   "il n'y met pas ce qu'une ligne a, la réception d'une image",
                   "le décodage de l'image suivante tombe encore pendant la fin du calcul",
                   "la grille ne lit les références que pour la condition (e)",
                   "garde le rejeu de l'étape 0, pour que son fichier publié se refasse tel qu'il a été mesuré"):
        assert phrase in texte
    assert "étape 0" in rejeu["sans_option"]


def test_l_option_de_la_commande_et_ce_qu_elle_refuse_sont_ecrits(protocole, etape20, texte):
    commande = protocole["commande"]
    assert (commande["script"], commande["option"]) == ("scripts/inspecter_en_direct.py", "--copie-par-camera")
    assert (RACINE / commande["script"]).exists()
    assert commande["chaine"] == etape20["traitements"][ADOPTE]["chaine"] and commande["executions"] == 1
    assert commande["rapport"] == "en_ligne.json" and commande["detail"].endswith(".json.gz")
    assert {"--chaine 2", "--decoupage", "--etape1", "--etape2", "--rejouer", "--afficher", "--enregistrer"} \
        <= set(commande["refuse"])
    for phrase in ("« --copie-par-camera »", "aucun fichier de l'étape 0 n'est réécrit",
                   "Sans l'option, la commande ne change pas",
                   "elle reste dans la commande quelle que soit la lecture",
                   "une seule exécution de l'inspection en direct avec l'option et rien d'autre, sur les 25 passages de test",
                   "Le contrôle n'est pas refait s'il est allé au bout, quel que soit son résultat; interrompu, il est "
                   "refait, et ce qu'il avait écrit reste à côté"):
        assert phrase in texte
    assert protocole["adoption"]["decision"] == "2026-12-25"
    assert "La décision de l'adopter a été prise le 25 décembre 2026, après la lecture de l'étape 21" in texte


def test_les_repetitions_et_leur_ordre_sont_fixes(protocole, etape11, texte):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    noms, arrivee = [DEPART, PUBLIEE, ADOPTE], protocole["etape_11"]["arrivee"]
    assert nombre == 5 == etape11["repetitions"]["nombre"]
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    assert len(ordre["repetitions"]) == nombre
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # la première répétition suit le tirage annoncé; à chaque suivante, le premier passe en dernier
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 22 and "random.Random(22).sample(traitements, 3)" in ordre["tirage"]
    assert ordre["repetitions"] == [[f"{premiere[(rang + cran) % 3]}/{arrivee}" for rang in range(3)]
                                    for cran in range(nombre)]
    # aucun traitement n'est toujours rejoué à la même place
    for nom in noms:
        assert len({repetition.index(f"{nom}/{arrivee}") for repetition in ordre["repetitions"]}) == 3
    assert "Les répétitions, fixées d'avance : 5, soit 15 exécutions" in texte
    assert "le traitement qui passait en premier passe en dernier" in texte
    assert "Une répétition complète n'est jamais refaite" in texte and "rien n'est écarté, rien n'est choisi" in texte


def test_la_grille_n_a_que_trois_lectures(protocole, etape11, texte):
    lecture = protocole["lecture"]
    assert LECTURES <= set(lecture)
    assert (lecture["traitement"], lecture["references"]) == (ADOPTE, [DEPART, PUBLIEE])
    assert (lecture["arrivee"], lecture["duree"], lecture["centile"]) == ("simultanee", "total", 95)
    # les quatre conditions de l'étape 11, telles quelles, puis « plus court » et le contrôle de la commande
    assert lecture["conditions"] == [*etape11["lecture"]["conditions"], "plus_court", "commande"]
    for condition in ("avant_l_image_suivante", "budget_par_image"):
        assert lecture[condition] == etape11["lecture"][condition]
    assert "(étape 12)" in lecture["memes_verdicts"] and "chaque référence" in lecture["plus_court"]
    assert "une pièce par passage" in lecture["commande"] and "budget de cadence" in lecture["commande"]
    assert "à chacune des 5 répétitions" in lecture["adopte"] and "le contrôle de la commande" in lecture["adopte"]
    from math import comb
    assert comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "« Incomplète » : moins de 5 répétitions mesurées pour l'un des trois traitements" in texte
    assert "Il n'y a pas de lecture intermédiaire" in texte
    assert "un budget dépassé une seule fois la défait" in texte


def test_ce_qui_suit_chaque_lecture_est_fixe_d_avance(texte):
    for phrase in ("le point de départ ne bouge pas", "les mesures des étapes 5 et 10 à 21 ne sont pas réécrites",
                   "ils restent ceux de la chaîne à 640 px avec les poids publiés",
                   "« Adopté » : le traitement est celui de l'inspection en direct avec Core ML",
                   "la ligne des trois caméras ensemble donne ses chiffres de cette étape dans la colonne « Aujourd'hui »",
                   "ce que le point de départ donne avec le rejeu fixé",
                   "Le résumé du README cite le traitement à la ligne de l'inspection en direct",
                   "Le rejeu fixé est celui des mesures du flux à partir de cette étape",
                   "« Non adopté » : le traitement reste proposé, le tableau et le résumé du README ne changent pas",
                   "l'option reste dans la commande, pour un traitement proposé",
                   "« Incomplète » : rien ne change"):
        assert phrase in texte


def test_ce_qui_est_releve_a_cote_est_fixe_d_avance(protocole, etape20):
    assert protocole["parts"]["colonnes"] == COLONNES == etape20["parts"]["colonnes"]
    assert protocole["parts"]["familles"] == etape20["parts"]["familles"]
    assert protocole["parts"]["releve"] == etape20["parts"]["releve"] == "inspection.parts_du_calcul:ChaineChronometree"
    assert protocole["parts"]["pour"] == [PUBLIEE, ADOPTE]           # le point de départ traite par lots
    assert protocole["parts"]["a_cote"] == ["calcul", "recadrage"] and protocole["parts"]["regle"].startswith("aucune")
    assert protocole["livraisons"]["colonnes"] == etape20["livraisons"]["colonnes"]
    assert protocole["livraisons"]["regle"].startswith("aucune")
    assert protocole["instants_complets"] == {cle: etape20["instants_complets"][cle]
                                              for cle in ("images", "duree", "centile", "pourquoi")}
    assert set(protocole["a_cote"]) == {"references", "rejeu"} and "aucune règle" in protocole["a_cote"]["rejeu"]


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, texte):
    e11, e20, e21 = protocole["etape_11"], protocole["etape_20"], protocole["etape_21"]
    arrivee = e11["arrivee"]
    # le point de départ : l'inspection en direct publiée à l'étape 0
    depart = publie("supervised_all", "en_ligne.json")
    l = depart["latence_ms"]
    assert f"une latence de {str(l['mediane']).replace('.', ',')} ms à la médiane et de " \
           f"{str(l['p95']).replace('.', ',')} ms au 95e centile, sans image perdue" in texte
    assert depart["images"]["ecartees_tampon_plein"] == 0 and depart["reglages"]["lot_max"] == 3
    assert depart["moteur"] == "PyTorch" and "MPS" in depart["appareil"]
    # l'étape 11 : le point de départ remesuré dans son flux, et la chaîne publiée avec Core ML
    synthese_11 = publie("supervised_all", e11["dossier"], e11["synthese"])
    c = synthese_11["combinaisons"][f"{e11['depart']}/{arrivee}"]
    assert f"un total de {plage(c['total']['mediane'])} ms à la médiane et de {plage(c['total']['p95'])} ms au 95e " \
           "centile" in texte
    c = synthese_11["combinaisons"][f"{e11['publiee']}/{arrivee}"]
    assert f"{plage(c['total']['mediane'])} ms à la médiane et {plage(c['total']['p95'])} ms au 95e centile; le flux " \
           "est suivi, le budget par image de 22,2 ms est dépassé" in texte
    assert c["lecture"] == "suivi" and synthese_11["budget_ms_par_image"] == 22.2
    assert synthese_11["lecture"]["traitement"] == e11["publiee"]
    assert "ne dépasse pas la période d'une caméra, 66,7 ms" in texte and synthese_11["periode_ms"] == 66.7
    # l'étape 20 : le traitement, sur le découpage principal
    synthese_20 = publie("supervised_all", e20["dossier"], e20["synthese"])
    c = synthese_20["combinaisons"][f"{ADOPTE}/{arrivee}"]
    assert synthese_20["passages"] == 25 and "sur les 25 passages de test du découpage principal" in texte
    assert f"un total de {plage(c['total']['mediane'])} ms à la médiane et de {plage(c['total']['p95'])} ms au 95e " \
           "centile, aucune image perdue, les mêmes verdicts" in texte
    assert c["lecture"] == "tenu" and sum(c["images"]["ecartees_tampon_plein"]) == 0
    # l'étape 21 : dans les 4 plis, le traitement et la chaîne publiée avec une seule copie, le même rejeu
    synthese_21 = publie(e21["dossier"], e21["synthese"])
    assert synthese_21["lecture"]["etape"] == "confirme_budget_tenu" and len(synthese_21["plis"]) == 4
    p95 = {nom: [valeur for pli in synthese_21["plis"].values()
                 for valeur in pli["combinaisons"][f"{nom}/{arrivee}"]["total"]["p95"]] for nom in (ADOPTE, PUBLIEE)}
    assert f"un 95e centile de {plage(p95[ADOPTE])} ms, quand la chaîne publiée avec une seule copie y a un 95e " \
           f"centile de {plage(p95[PUBLIEE])} ms avec le même rejeu" in texte
    # ce qui n'a pas été regardé
    assert "la commande d'inspection en direct n'a jamais été lancée avec le traitement : l'option n'existait pas" in texte
    assert "cette étape n'est pas une découverte, elle fait tenir une décision" in texte


def test_le_protocole_dit_ce_que_la_mesure_ne_dira_pas(texte):
    for phrase in ("Elle vaut pour cette machine, ce jour-là", "il ne tourne ni sur le GPU NVIDIA ni dans l'intégration continue",
                   "dépend des cœurs libres", "aucune caméra n'est branchée",
                   "pas dans la même exécution", "Le contrôle est une seule exécution",
                   "ne sont pas branchés sur le traitement",
                   "Aucun nom de processus n'est relevé ni publié",
                   "Aucune évaluation hors ligne n'est refaite"):
        assert phrase in texte
    # la seule phrase qui parle de temps réel est celle qui dit que la chaîne ne l'est pas
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte


# ====================================================================== le code, sans Core ML ni jeu de données

import copy  # noqa: E402
import functools  # noqa: E402
import os  # noqa: E402

from inspection import copies_a_320, copies_du_moteur, flux, parts_du_calcul, recadrage_fils, traitement_plis  # noqa: E402
from inspection import traitement_adopte as etape  # noqa: E402
from scripts import banc_flux, inspecter_en_direct  # noqa: E402
from scripts import banc_traitement_adopte as commande  # noqa: E402
from tests.imitation import PASSAGES, fabriquer  # noqa: E402
from tests.test_latence_flux import ChaineDImitation, releve, sans_verifier  # noqa: E402
from tests.test_parts_du_calcul import IMITATION  # noqa: E402

MOTEUR = {DEPART: "pytorch_fp32", PUBLIEE: "coreml_int8", ADOPTE: "coreml_int8_320"}
INSTANTS, FILE, BOUCLE, REMISE = 12, 0.2, 0.3, 0.4      # ce que le rejeu d'imitation donne à chaque image
# le calcul en ms : d'un lot pour le point de départ, d'une image pour les deux exécutions Core ML
CALCUL = {DEPART: 38.0, PUBLIEE: 14.0, ADOPTE: 11.0}
RECADRAGE = {PUBLIEE: 3.4, ADOPTE: 0.9}
CALCUL_DU_CONTROLE = 11.2
PREMIER_PASSAGE_DEFECTUEUX = "connector/NOK/closed_shutter/2/exp_20250812_154632"
Fini = functools.partial(type("Fini", (), {"returncode": 0}))


def fini(code=0):
    return type("Fini", (), {"returncode": code})()


@pytest.fixture(scope="module")
def protocoles():
    """(protocole de l'étape 22, puis ceux des étapes 11, 5 et 10), tels que la commande les charge."""
    return etape.charger_protocoles()


@pytest.fixture(scope="module")
def lus(protocoles):
    """Ce que l'étape relit des étapes 10 et 12 dans les mesures publiées : fiche, seuils et verdicts hors ligne."""
    protocole_, etape11_, etape5, _ = protocoles
    return etape.lire_les_modeles_et_les_verdicts(protocole_, etape11_, etape5)


def preparer(racine, decoupage="supervised_all"):
    """Ce que l'étape relit des étapes 0, 10, 11, 12, 20 et 21, mis dans `racine` sans le copier : chaque dossier
    publié y est un lien. Le dossier du découpage principal, lui, est un vrai dossier, où la mesure s'écrira : seul
    le dossier de cette étape n'y est pas repris."""
    (racine / decoupage).mkdir(parents=True, exist_ok=True)
    for source in [*RESULTATS.iterdir(), *(RESULTATS / decoupage).iterdir()]:
        lien = racine / source.relative_to(RESULTATS)
        if source.name not in (decoupage, "traitement_adopte") and not lien.exists():
            lien.symlink_to(source)
    return racine


def faux_verifier(protocole, etape11, etape5, fiche, dossier_poids=None, racine=None, configs=None):
    return {moteur: {etape_: f"{etape_}_{moteur}" for etape_ in ("etape1", "etape2")} for moteur in MOTEUR.values()}


def parts_d_imitation(une, recadrage_ms):
    """Les parts d'une image d'imitation dont le calcul prend `une` ms et le recadrage `recadrage_ms`, dans l'ordre
    des colonnes."""
    chaine = une - REMISE
    etape1 = 1.0 + 3.0 + 0.5 + 0.2
    etape2 = chaine - etape1 - recadrage_ms - 0.1
    return [round(valeur, 3) for valeur in (chaine, etape1, 1.0, 3.0, 0.5, recadrage_ms, etape2, 0.8,
                                            etape2 - 0.8 - 0.6 - 0.2, 0.6)] + [1]


def instants_d_imitation(cles):
    """(instant, rang de la caméra) de chaque image traitée : par passage, dix instants à trois images, un à deux,
    un à une."""
    tic = 0
    for _ in cles:
        for instant in range(INSTANTS):
            tic += 1
            yield tic, list(range(min(3, INSTANTS - instant)))
        tic += 15


def faux_rejeu(lus, calcul=None, echecs=(), ecartees=None, verdicts=None, recus=None):
    """Un remplaçant de traitement_adopte.executer_dans_un_processus : ce qu'un rejeu relèverait si le calcul prenait
    `calcul[traitement]` ms (plus 0,01 ms par répétition). Avec une copie par caméra, aucune image n'attend; avec une
    seule copie, chaque image attend celles de son instant servies avant elle; par lots, les images d'un instant
    sortent ensemble, après le calcul du lot. echecs, ecartees, verdicts : par (traitement, rang de la répétition).
    `recus` : la liste où noter les fichiers de modèles, le seuil et la limite donnés à chaque rejeu."""
    calcul, appels = {**CALCUL, **(calcul or {})}, {}

    def executer(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
        rang = appels[traitement] = appels.get(traitement, 0) + 1
        if recus is not None:
            recus.append((traitement, modeles, seuil, limite))
        if (traitement, rang) in echecs:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        reglage = protocole["traitements"][traitement]
        attendus = lus["verdicts"][reglage["moteur"]]
        cles, une = sorted(attendus)[:limite], calcul[traitement] + 0.01 * rang
        par_image, parts, livraisons, lots = [], [], [], []
        for tic, cameras in instants_d_imitation(cles):
            if reglage["lot_max"] > 1:
                lots.append(len(cameras))
            for camera in cameras:
                seule = not reglage.get("copies") and reglage["lot_max"] == 1
                file = FILE + (camera * une if seule else 0)
                par_image.append([tic, camera, file, une, file + une + BOUCLE])
                if reglage.get("parts"):
                    parts.append(parts_d_imitation(une, RECADRAGE[traitement]))
                    livraisons.append([tic, camera, 13.0 + 0.1 * camera, 0.05 + 0.02 * camera])
        change = (verdicts or {}).get((traitement, rang), {})
        pieces = [{"numero": numero, "sources": [cle], "verdict": change.get(cle, attendus[cle]), "score": 0.5,
                   "scores": {}, "camera_decisive": None, "alerte_apres_ms": 310.0 if attendus[cle] == "NOK" else None,
                   "delai_verdict_ms": 512.0 + rang} for numero, cle in enumerate(cles, 1)]
        perdues = (ecartees or {}).get((traitement, rang), 0)
        pytorch = reglage["moteur"] == MOTEUR[DEPART]
        brut = {"traitement": traitement, "arrivee": arrivee, "moteur": reglage["moteur"],
                "materiel": "Imitation (mps)" if pytorch else "Imitation (processeur et moteur neuronal)", "seuil": seuil,
                "debut": "2026-12-26 09:00:00", "flux_s": 86.4, "passages": cles,
                "images": {"livrees": len(par_image) + perdues, "ecartees_tampon_plein": perdues, "livrees_en_retard": 0,
                           "recues": len(par_image), "traitees": len(par_image), "immobiles": 0, "hors_ordre": 0,
                           "convoyeur_vide": 9},
                "par_image": par_image, "pieces": pieces, "decodage_apres_periodes": reglage["decodage_apres_periodes"]}
        if reglage.get("parts"):
            brut.update(parts={"colonnes": list(COLONNES), "images": parts}, livraisons=livraisons)
        if lots:
            brut["lots"] = lots
        if reglage.get("copies"):
            brut["copies"] = {"nombre": 3, "dans": reglage["copies"]}
        return brut
    return executer


def p95_attendu(traitement, rang, calcul=None):
    """Le 95e centile du total que le rejeu d'imitation donne : avec une copie par caméra ou par lots, toutes les
    images ont le même total; avec une seule copie, c'est celui de la troisième image servie d'un instant."""
    une = {**CALCUL, **(calcul or {})}[traitement] + 0.01 * rang
    return round(FILE + (3 if traitement == PUBLIEE else 1) * une + BOUCLE, 2)


def rapport_de_la_commande(protocoles, lus, calcul=CALCUL_DU_CONTROLE, limite=None, verdicts=None, ecartees=0, **reglages):
    """(rapport, détail) tels que l'inspection en direct les écrirait avec le traitement, si le calcul d'une image
    prenait `calcul` ms. verdicts : {passage: verdict rendu à la place de l'attendu}; reglages : ceux qui changent."""
    protocole_, etape11_, etape5, _ = protocoles
    fusion = etape.protocole_du_flux(protocole_, etape11_)
    reglage = fusion["traitements"][ADOPTE]
    attendus = lus["verdicts"][reglage["moteur"]]
    cles = sorted(attendus)[:limite]
    releves = [(tic, camera, FILE, calcul) for tic, cameras in instants_d_imitation(cles) for camera in cameras]
    detail = etape.detail_de_la_commande(releves, [FILE + calcul + BOUCLE] * len(releves))
    pieces = [{"numero": numero, "sources": [cle], "verdict": (verdicts or {}).get(cle, attendus[cle]), "score": 0.5,
               "alerte_apres_ms": None, "duree_ms": 700.0, "delai_verdict_ms": 512.0} for numero, cle in enumerate(cles, 1)]
    rapport = {
        "decoupage": etape5["mesure"]["decoupage"], "partition": fusion["flux"]["partition"], "mode": "direct",
        "traitement": {"nom": ADOPTE, "reglage": reglage, "etape_du_journal": 22},
        "materiel": "Imitation (processeur et moteur neuronal)", "moteur": "Core ML",
        "modeles": lus["fiche"]["modeles"][reglage["moteur"]], "seuil": round(lus["seuils"][reglage["moteur"]], 4),
        "reglages": {**etape.reglages_du_controle(fusion), "copies": 3, "tailles": {"etape1": 320, "etape2": 640},
                     "decodage_apres_periodes": reglage["decodage_apres_periodes"], **reglages},
        "duree_s": 80.0,
        "images": {"livrees": len(releves) + ecartees, "ecartees_tampon_plein": ecartees, "livrees_en_retard": 0,
                   "recues": len(releves), "traitees": len(releves), "immobiles": 0, "hors_ordre": 0, "convoyeur_vide": 9},
        **etape.durees_de_la_commande(detail), "budget_ms_par_image": 22.2,
        **inspecter_en_direct.comparer(pieces, cles, attendus), "pieces": pieces, "date": "2026-12-26 10:00"}
    if limite:
        rapport["limite_passages"] = limite
    return rapport, detail


def faux_lancement(protocoles, lus, racine, lancees=None, code=0, **imitation):
    """Un remplaçant de subprocess.run pour le contrôle : la commande d'inspection en direct d'imitation écrit son
    détail puis son rapport là où la vraie les écrirait, dans les mesures de `racine`, ou à l'endroit de --sortie."""
    protocole_, _, etape5, _ = protocoles

    def lancer(arguments, timeout=None):
        if lancees is not None:
            lancees.append((list(arguments), timeout))
        if code:
            return fini(code)
        limite = int(arguments[arguments.index("--limite") + 1]) if "--limite" in arguments else None
        sortie = Path(arguments[arguments.index("--sortie") + 1]) if "--sortie" in arguments \
            else etape.dossier_des_mesures(protocole_, etape5, racine) / protocole_["commande"]["rapport"]
        rapport, detail = rapport_de_la_commande(protocoles, lus, limite=limite, **imitation)
        etape.ecrire_le_detail_de_la_commande(sortie.with_name(protocole_["commande"]["detail"]), detail)
        sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
        return fini()
    return lancer


def mesurer(protocoles, lus, racine, executer=None, **options):
    protocole_, etape11_, etape5, _ = protocoles
    return etape.mesurer(protocole_, etape5, etape11_, preparer(racine), travail=racine / "travail",
                         executer=executer or faux_rejeu(lus), relever=releve(), verifier=faux_verifier, **options)


def controler(protocoles, lus, racine, lancer=None, **options):
    protocole_, _, etape5, _ = protocoles
    return etape.controler(protocole_, etape5, racine, travail=racine / "travail",
                           lancer=lancer or faux_lancement(protocoles, lus, racine), **options)


def relire(protocoles, racine):
    protocole_, etape11_, etape5, etape10 = protocoles
    return etape.relire(protocole_, etape5, etape10, etape11_, racine)


@pytest.fixture()
def mesure_faite(protocoles, lus, tmp_path):
    """Les 5 répétitions d'imitation, le contrôle de la commande, et leur synthèse."""
    mesurer(protocoles, lus, tmp_path)
    controler(protocoles, lus, tmp_path)
    synthese, verifies = relire(protocoles, tmp_path)
    return tmp_path, synthese, verifies


# ------------------------------------------------------------------ le protocole que lisent les fonctions de l'étape 11

def test_les_fonctions_de_l_etape_11_lisent_son_protocole_et_trois_executions(protocoles, etape20):
    protocole_, etape11_, etape5, _ = protocoles
    fusion = etape.protocole_du_flux(protocole_, etape11_)
    de_l_etape_20 = recadrage_fils.protocole_du_flux(etape20, etape11_)
    # le flux, la chaîne en ligne, l'état de la machine : ceux de l'étape 11, tels que l'étape 20 les lisait
    for section in ("flux", "etat_de_la_machine"):
        assert fusion[section] == de_l_etape_20[section] == etape11_[section]
    # une seule arrivée : celle de caméras qui regardent la même pièce
    assert fusion["arrivees"] == de_l_etape_20["arrivees"] and fusion["arrivees"]["noms"] == ["simultanee"]
    assert fusion["mesure"] == protocole_["mesure"] and fusion["repetitions"]["nombre"] == 5
    assert fusion["ordre"]["repetitions"] == protocole_["ordre"]["repetitions"]
    # trois traitements : les deux références, écrites ici, et le traitement de l'étape 20, pris tel quel
    traitements = fusion["traitements"]
    assert traitements["noms"] == [DEPART, PUBLIEE, ADOPTE] == list(etape.traitements(protocole_))
    assert traitements[ADOPTE] == de_l_etape_20["traitements"][ADOPTE] and ADOPTE not in protocole_["traitements"]
    assert (traitements[ADOPTE]["copies"], traitements[ADOPTE]["chaine"]) == ("processus", "320_640")
    for nom, source in ((DEPART, "pytorch_lots"), (PUBLIEE, "coreml_int8")):
        # une référence : le traitement de l'étape 11, plus le rejeu fixé et les deux tailles de la chaîne publiée
        assert {cle: traitements[nom][cle] for cle in etape11_["traitements"][source]} == etape11_["traitements"][source]
        assert traitements[nom]["decodage_apres_periodes"] == traitements[ADOPTE]["decodage_apres_periodes"] == 0.5
        assert traitements[nom]["chaine"] == "640_640" and "copies" not in traitements[nom]
    # le calcul part par part n'est relevé que pour les deux exécutions Core ML : le point de départ traite par lots
    assert "parts" not in traitements[DEPART] and "parts" not in protocole_["traitements"][PUBLIEE]
    assert traitements[PUBLIEE]["parts"] == "inspection.parts_du_calcul:ChaineChronometree"
    assert traitements[ADOPTE]["parts"] == "inspection.recadrage_fils:ChaineAuRecadrageEnFils"
    assert fusion["lecture"] == {"traitement": ADOPTE, "arrivee": "simultanee", "precision_ms": 0.1}
    assert [etape.tailles_du_rejeu(protocole_, etape11_, nom) for nom in (DEPART, PUBLIEE, ADOPTE)] == [
        (640, 640), (640, 640), (320, 640)]
    assert etape.dossier_des_mesures(protocole_, etape5) == RESULTATS / "supervised_all" / "traitement_adopte"
    assert etape.CONDITIONS == (*flux.CONDITIONS, "plus_court", "commande") and set(etape.LECTURES) == LECTURES
    # les réglages que le contrôle doit porter sont ceux de la commande lancée avec sa seule option
    assert etape.reglages_du_controle(fusion) == {
        "cameras": 3, "cadence": 15.0, "tampon_par_camera": 2, "fin_piece_s": 0.5, "pause_s": 1.0, "arret_s": 0.0,
        "detecteur_arret": True, "ordre": "cle"}


def retoucher(protocole, chemin, valeur):
    """Une copie du protocole où la clé `chemin` (« section.clé ») vaut `valeur`; None la retire."""
    copie = copy.deepcopy(protocole)
    *sections, cle = chemin.split("/")
    cible = functools.reduce(lambda table, section: table[section], sections, copie)
    if valeur is None:
        del cible[cle]
    else:
        cible[cle] = valeur
    return copie


@pytest.mark.parametrize("chemin, valeur, raison", [
    ("traitements/adopte", "coreml_int8_processus_320_decodage_decale", "n'est pas celui que l'étape 20 a lu"),
    ("etape_20/traitement", "coreml_int8_processus_320_decodage_decale", "n'est pas celui que l'étape 20 a lu"),
    ("rejeu/decodage_apres_periodes", 0.25, "le rejeu fixé n'est pas celui du traitement que l'étape 20 a lu"),
    ("etape_11/arrivee", "decalee", "le flux et l'arrivée ne sont pas ceux que l'étape 20 lit"),
    (f"traitements/{DEPART}/lot_max", 1, "n'est pas le traitement « pytorch_lots » de l'étape 11"),
    (f"traitements/{DEPART}/regroupement_ms", 0.0, "n'est pas le traitement « pytorch_lots » de l'étape 11"),
    (f"traitements/{PUBLIEE}/copies", "processus", "n'est pas le traitement « coreml_int8 » de l'étape 11"),
    (f"traitements/{PUBLIEE}/moteur", "coreml_int8_320", "n'est pas le traitement « coreml_int8 » de l'étape 11"),
    (f"traitements/{PUBLIEE}/decodage_apres_periodes", None, "n'est pas rejouée avec le rejeu fixé"),
    (f"traitements/{DEPART}/decodage_apres_periodes", 1.0, "n'est pas rejouée avec le rejeu fixé"),
    (f"traitements/{DEPART}/chaine", "320_640", "les tailles de la chaîne publiée"),
    ("etape_11/depart", "coreml_int8", "n'est pas le traitement « coreml_int8 » de l'étape 11"),
    ("parts/pour", [ADOPTE], "les parts ne sont pas relevées pour les deux exécutions Core ML"),
    ("parts/releve", "inspection.recadrage_fils:ChaineAuRecadrageEnFils", "avec la chaîne de l'étape 19"),
    ("parts/colonnes", COLONNES[:-1], "ne sont pas celles que la commande relève"),
    ("lecture/conditions", ["aucune_image_perdue", "memes_verdicts", "avant_l_image_suivante", "budget_par_image",
                            "plus_court"], "la grille du protocole n'est pas celle que la commande lit"),
    ("lecture/references", [PUBLIEE, DEPART], "la grille du protocole n'est pas celle que la commande lit"),
    ("lecture/traitement", PUBLIEE, "la grille du protocole n'est pas celle que la commande lit"),
])
def test_un_protocole_retouche_arrete_la_commande(protocoles, chemin, valeur, raison):
    protocole_, etape11_, _, _ = protocoles
    with pytest.raises(etape.Arret, match=raison):
        etape.protocole_du_flux(retoucher(protocole_, chemin, valeur), etape11_)


# ------------------------------------------------------------------ ce que les étapes 10 et 12 ont publié

def test_le_seuil_les_verdicts_et_les_fichiers_sont_ceux_des_etapes_10_et_12(protocoles, lus, etape20, monkeypatch):
    protocole_, etape11_, etape5, etape10 = protocoles
    de_l_etape_10 = flux.lire_l_etape_10(etape11_, etape5)
    de_l_etape_20 = recadrage_fils.lire_les_modeles_et_les_verdicts(etape20, etape11_, etape5)
    assert sorted(lus["seuils"]) == sorted(MOTEUR.values()) == sorted(lus["verdicts"]) == sorted(lus["fiche"]["modeles"])
    for nom in (DEPART, PUBLIEE):
        moteur = MOTEUR[nom]
        # les deux références : le seuil, les verdicts et les fichiers de l'étape 10, comme à l'étape 11
        assert lus["seuils"][moteur] == de_l_etape_10["seuils"][moteur]
        assert lus["verdicts"][moteur] == de_l_etape_10["verdicts"][moteur]
        assert lus["fiche"]["modeles"][moteur] == de_l_etape_10["fiche"]["modeles"][moteur]
    # le traitement : ceux que l'étape 20 gardait pour la chaîne dont l'étape 1 passe à 320 px (étape 12)
    moteur = MOTEUR[ADOPTE]
    assert lus["seuils"][moteur] == de_l_etape_20["seuils"][moteur] != lus["seuils"][MOTEUR[PUBLIEE]]
    assert lus["fiche"]["modeles"][moteur] == de_l_etape_20["fiche"]["modeles"][moteur]
    # les trois moteurs rendent hors ligne les mêmes 25 verdicts : chacun est comparé aux siens, qui sont les mêmes
    assert lus["verdicts"][moteur] == lus["verdicts"][MOTEUR[PUBLIEE]] == lus["verdicts"][MOTEUR[DEPART]]
    assert len(lus["verdicts"][moteur]) == 25 and PREMIER_PASSAGE_DEFECTUEUX in lus["verdicts"][moteur]
    # l'étape 2 du traitement est le fichier de la chaîne publiée avec Core ML; seule l'étape 1 change
    fiche = lus["fiche"]["modeles"]
    assert fiche[moteur]["etape2"]["sha256"] == fiche[MOTEUR[PUBLIEE]]["etape2"]["sha256"]
    assert fiche[moteur]["etape1"]["sha256"] != fiche[MOTEUR[PUBLIEE]]["etape1"]["sha256"]
    # avant chaque répétition, les fichiers sont vérifiés : ceux de l'étape 10, puis ceux de la chaîne (étape 12)
    verifies = []

    def verifier(fiche, etape5, dossier_poids=None):
        verifies.append(sorted(fiche["modeles"]))
        return sans_verifier(fiche, etape5, dossier_poids)
    chemins = etape.verifier_les_modeles(protocole_, etape11_, etape5, lus["fiche"], "poids", verifier=verifier,
                                         verifier_la_chaine=verifier)
    assert sorted(chemins) == sorted(MOTEUR.values()) and verifies[0] == sorted([MOTEUR[DEPART], MOTEUR[PUBLIEE]])
    assert sorted(chemins[moteur]) == ["etape1", "etape2"] and chemins[moteur]["etape1"] != chemins[moteur]["etape2"]
    # une chaîne du traitement qui ne rendrait plus les verdicts de la chaîne publiée arrête, sans rien mesurer
    change = copy.deepcopy(de_l_etape_20)
    change["verdicts"][moteur][PREMIER_PASSAGE_DEFECTUEUX] = "OK"
    monkeypatch.setattr(recadrage_fils, "lire_les_modeles_et_les_verdicts", lambda *a, **k: change)
    with pytest.raises(etape.Arret, match="ne sont pas ceux de la chaîne publiée avec Core ML"):
        etape.lire_les_modeles_et_les_verdicts(protocole_, etape11_, etape5)
    change = copy.deepcopy(de_l_etape_20)
    change["fiche"]["modeles"][moteur]["etape2"]["sha256"] = "0" * 64
    with pytest.raises(etape.Arret, match="n'est pas le fichier de la chaîne publiée avec Core ML"):
        etape.lire_les_modeles_et_les_verdicts(protocole_, etape11_, etape5)


# ------------------------------------------------------------------ la mesure

def test_les_repetitions_suivent_l_ordre_ecrit_et_gardent_ce_que_chaque_execution_releve(protocoles, lus, tmp_path):
    protocole_, etape11_, etape5, _ = protocoles
    recus = []
    faits = mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, recus=recus))
    assert len(faits) == 5 and len(recus) == 15
    assert [traitement for traitement, *_ in recus] == [
        combinaison.split("/")[0] for repetition in protocole_["ordre"]["repetitions"] for combinaison in repetition]
    # chaque rejeu reçoit les fichiers et le seuil de son moteur, sans arrondi
    for traitement, modeles, seuil, limite in recus:
        moteur = MOTEUR[traitement]
        assert modeles == {etape_: f"{etape_}_{moteur}" for etape_ in ("etape1", "etape2")}
        assert seuil == lus["seuils"][moteur] and limite is None
    dossier = etape.dossier_des_mesures(protocole_, etape5, tmp_path)
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        f"{nom}_{numero}.{suffixe}" for numero in range(1, 6) for nom, suffixe in (("repetition", "json"), ("detail", "json.gz")))
    for numero in range(1, 6):
        rapport = json.loads((dossier / f"repetition_{numero}.json").read_text())
        assert rapport["complete"] and rapport["decoupage"] == "supervised_all" and rapport["numero"] == numero
        assert rapport["ordre"] == protocole_["ordre"]["repetitions"][numero - 1]
        assert rapport["meta"]["protocole"] == PROTOCOLE.name
        # le point de départ tourne avec les poids PyTorch : son matériel est écrit, et ses fichiers sont dans la fiche
        assert rapport["materiel_de_la_reference"] and sorted(rapport["modeles"]) == sorted(MOTEUR.values())
        for execution in rapport["executions"]:
            traitement = execution["traitement"]
            assert execution["pieces"]["passages"] == 25 == execution["pieces"]["memes_verdicts"]
            assert execution["pieces"]["une_piece_par_passage"] and all(execution["conditions"][c] for c in (
                "aucune_image_perdue", "memes_verdicts", "avant_l_image_suivante"))
            # les deux références suivent le flux sans tenir le budget; le traitement le tient
            assert execution["conditions"]["budget_par_image"] == (traitement == ADOPTE)
            assert execution["total_ms"]["p95"] == p95_attendu(traitement, numero)
            # le rejeu fixé est écrit pour les trois exécutions, y compris celle qui ne relève pas ses parts
            assert execution["decodage_apres_periodes"] == 0.5
            assert ("lots" in execution) == (traitement == DEPART)
            assert execution.get("copies") == ({"nombre": 3, "dans": "processus"} if traitement == ADOPTE else None)
        detail = flux.repetitions.lire_le_detail(dossier / f"detail_{numero}.json.gz")
        for execution in detail["executions"]:
            if execution["traitement"] == DEPART:
                assert "parts" not in execution and "livraisons" not in execution
            else:
                assert execution["parts"]["colonnes"] == COLONNES and execution["livraisons"]["images"]
    # rien n'est écrit ailleurs que dans le dossier de l'étape et dans le dossier de travail
    assert [p.name for p in (tmp_path / "supervised_all").iterdir() if not p.is_symlink()] == ["traitement_adopte"]
    assert [p.name for p in tmp_path.iterdir() if not p.is_symlink()] == ["supervised_all"]
    # relancée, la commande ne refait rien
    assert mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, recus=recus)) == [] and len(recus) == 15
    assert etape.repetitions_publiees(protocole_, etape5, etape11_, tmp_path) == 5


def test_une_repetition_interrompue_est_refaite_et_un_essai_s_ecrit_hors_des_mesures(protocoles, lus, tmp_path):
    protocole_, etape11_, etape5, _ = protocoles
    dossier = etape.dossier_des_mesures(protocole_, etape5, tmp_path)
    # un essai : une répétition, sur 2 passages, puis le contrôle sur 2 passages, dans le dossier de travail
    recus, lancees = [], []
    faits = mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, recus=recus), limite=2)
    assert [(traitement, limite) for traitement, _, _, limite in recus] == [
        (combinaison.split("/")[0], 2) for combinaison in protocole_["ordre"]["repetitions"][0]]
    assert len(faits) == 1 and faits[0]["limite_passages"] == 2 and not dossier.exists()
    essai = controler(protocoles, lus, tmp_path, faux_lancement(protocoles, lus, tmp_path, lancees), limite=2)
    assert essai["limite_passages"] == 2 and essai["passages_rejoues"] == 2 and not dossier.exists()
    travail = tmp_path / "travail" / "essai"
    assert sorted(f.name for f in travail.iterdir()) == ["detail_1.json.gz", "en_ligne.json", "en_ligne_detail.json.gz",
                                                        "repetition_1.json"]
    assert lancees[0][0][2:] == ["--copie-par-camera", "--limite", "2", "--sortie", str(travail / "en_ligne.json")]
    with pytest.raises(etape.Arret, match="aucune répétition complète n'est mesurée"):
        relire(protocoles, tmp_path)
    # une répétition interrompue : mise de côté, refaite en entier; les autres ne sont pas refaites
    mesurer(protocoles, lus, tmp_path)
    rapport = json.loads((dossier / "repetition_2.json").read_text())
    rapport["complete"], rapport["executions"] = False, rapport["executions"][:1]
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    assert etape.repetitions_publiees(protocole_, etape5, etape11_, tmp_path) == 4
    recus = []
    faits = mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, recus=recus))
    assert len(faits) == 1 and [traitement for traitement, *_ in recus] == [
        combinaison.split("/")[0] for combinaison in protocole_["ordre"]["repetitions"][1]]
    assert len(list(dossier.glob("repetition_*abandon*"))) == 1 and json.loads((dossier / "repetition_2.json").read_text())["complete"]


# ------------------------------------------------------------------ le contrôle de la commande

def test_le_controle_lance_l_inspection_en_direct_avec_la_seule_option_du_protocole(protocoles, lus, tmp_path, capsys):
    protocole_, _, etape5, _ = protocoles
    preparer(tmp_path)
    dossier = etape.dossier_des_mesures(protocole_, etape5, tmp_path)
    # une commande qui échoue, ou qui n'écrit pas son rapport : pas de contrôle, et rien n'est inventé
    lancees = []
    assert controler(protocoles, lus, tmp_path, faux_lancement(protocoles, lus, tmp_path, lancees, code=1)) is None
    assert controler(protocoles, lus, tmp_path, lambda arguments, timeout=None: fini()) is None
    assert "la commande n'est pas allée au bout (code 1)" in capsys.readouterr().out and not list(dossier.glob("en_ligne*"))
    # la commande est celle qu'un lecteur lancerait : le script, l'option du protocole et rien d'autre
    rapport = controler(protocoles, lus, tmp_path, faux_lancement(protocoles, lus, tmp_path, lancees))
    arguments, delai = lancees[-1]
    assert arguments == [sys.executable, str(RACINE / "scripts" / "inspecter_en_direct.py"), "--copie-par-camera"]
    assert delai == etape.DELAI_DU_CONTROLE_S == flux.DELAI_D_UNE_EXECUTION_S
    assert "contrôle : python scripts/inspecter_en_direct.py --copie-par-camera" in capsys.readouterr().out
    assert sorted(f.name for f in dossier.iterdir()) == ["en_ligne.json", "en_ligne_detail.json.gz"]
    assert rapport == json.loads((dossier / "en_ligne.json").read_text()) and rapport["passages_rejoues"] == 25
    # allé au bout, il n'est pas refait, quel que soit son résultat
    lancees.clear()
    assert controler(protocoles, lus, tmp_path, faux_lancement(protocoles, lus, tmp_path, lancees, calcul=30.0)) == rapport
    assert lancees == [] and "déjà fait (en_ligne.json), il n'est pas refait" in capsys.readouterr().out
    # son rapport se relit avec son détail : ses durées, l'accord de ses verdicts et ce qu'il dit avoir lancé
    lu, detail = etape.lire_le_controle(protocole_, etape5, tmp_path)
    assert lu == rapport and len(detail["images"]) == rapport["images"]["traitees"] == 25 * 33
    assert etape.durees_de_la_commande(detail) == {cle: rapport[cle] for cle in ("latence_ms", "attente_ms", "calcul_ms")}
    assert rapport["latence_ms"] == {"mediane": 11.7, "p95": 11.7, "max": 11.7, "mesures": 825}
    (dossier / "en_ligne_detail.json.gz").unlink()
    with pytest.raises(etape.Arret, match="en_ligne_detail.json.gz manque"):
        etape.lire_le_controle(protocole_, etape5, tmp_path)
    # interrompu, il est refait, et ce qu'il avait écrit n'est pas effacé : son rapport, resté seul, est mis de côté
    ancien = (dossier / "en_ligne.json").read_text()
    refait = controler(protocoles, lus, tmp_path, faux_lancement(protocoles, lus, tmp_path, lancees, calcul=12.0))
    assert "contrôle interrompu : mis de côté sous le numéro 1, il est refait" in capsys.readouterr().out
    assert sorted(f.name for f in dossier.iterdir()) == ["en_ligne.json", "en_ligne_abandonne_1.json",
                                                         "en_ligne_detail.json.gz"]
    assert (dossier / "en_ligne_abandonne_1.json").read_text() == ancien and len(lancees) == 1
    assert refait["calcul_ms"]["mediane"] == 12.0 and etape.lire_le_controle(protocole_, etape5, tmp_path)[0] == refait
    # un détail resté seul l'est aussi, sous le numéro suivant
    (dossier / "en_ligne.json").rename(tmp_path / "ailleurs.json")
    assert controler(protocoles, lus, tmp_path, faux_lancement(protocoles, lus, tmp_path, lancees)) == rapport
    assert sorted(f.name for f in dossier.iterdir()) == [
        "en_ligne.json", "en_ligne_abandonne_1.json", "en_ligne_detail.json.gz", "en_ligne_detail_abandonne_2.json.gz"]
    for fichier in dossier.iterdir():
        fichier.rename(tmp_path / f"range_{fichier.name}")
    assert etape.lire_le_controle(protocole_, etape5, tmp_path) == (None, None)


@pytest.mark.parametrize("imitation, ecart", [
    ({}, None),
    ({"limite": 4}, "la commande n'a pas été lancée avec la seule option du protocole"),
    ({"arret_s": 2.0}, "la commande n'a pas été lancée avec la seule option du protocole"),
    ({"ordre": "alterne"}, "la commande n'a pas été lancée avec la seule option du protocole"),
    ({"tampon_par_camera": 4}, "la commande n'a pas été lancée avec la seule option du protocole"),
    ({"retouche": ("latence_ms", {"mediane": 9.0, "p95": 9.0, "max": 9.0, "mesures": 825})}, "contrôle, latence_ms"),
    ({"retouche": ("seuil", 0.5)}, "le seuil ou les fichiers de modèles ne sont pas ceux de la chaîne du traitement"),
    ({"retouche": ("modeles", {"etape1": {"sha256": "0"}, "etape2": {"sha256": "1"}})}, "le seuil ou les fichiers"),
    ({"retouche": ("traitement", {"nom": PUBLIEE, "reglage": {}})}, "le traitement lancé n'est pas celui du protocole"),
    ({"retouche": ("partition", "val")}, "ne sont pas ceux du test du découpage principal"),
    ({"retouche": ("accord_hors_ligne", {"pieces_comparees": 25, "memes_verdicts": 24, "differences": []})},
     "l'accord des verdicts ne se recalcule pas à partir des pièces"),
])
def test_ce_que_le_controle_ecrit_se_verifie_face_au_detail_et_au_protocole(protocoles, lus, imitation, ecart):
    protocole_, etape11_, etape5, _ = protocoles
    retouche = imitation.pop("retouche", None) if "retouche" in imitation else None
    imitation = {cle: valeur for cle, valeur in imitation.items() if cle != "retouche"}
    rapport, detail = rapport_de_la_commande(protocoles, lus, **imitation)
    if retouche:
        rapport[retouche[0]] = retouche[1]
    reglage = etape.protocole_du_flux(protocole_, etape11_)["traitements"][ADOPTE]
    moteur = MOTEUR[ADOPTE]
    ecarts, verifies = etape.ecarts_du_controle(protocole_, etape5, etape11_, rapport, detail, lus["verdicts"][moteur],
                                                reglage, lus["fiche"]["modeles"][moteur], lus["seuils"][moteur])
    assert verifies == 15                               # trois durées de quatre chiffres, et l'accord des verdicts
    if ecart is None:
        assert ecarts == []
    else:
        assert len(ecarts) == 1 and ecart in ecarts[0]


# ------------------------------------------------------------------ la synthèse et la grille

def test_la_synthese_met_les_trois_executions_cote_a_cote_avec_le_controle_et_lit_la_grille(protocoles, lus, mesure_faite):
    protocole_, etape11_, etape5, _ = protocoles
    racine, synthese, verifies = mesure_faite
    assert verifies > 500 and list(synthese["combinaisons"]) == [f"{nom}/simultanee" for nom in (DEPART, PUBLIEE, ADOPTE)]
    assert synthese["repetitions_mesurees"] == synthese["repetitions_prevues"] == 5 and synthese["passages"] == 25
    c_depart, c_publiee, c_adopte = synthese["combinaisons"].values()
    for nom, c in ((DEPART, c_depart), (PUBLIEE, c_publiee), (ADOPTE, c_adopte)):
        assert c["mesurees"] == 5 and c["total"]["p95"] == [p95_attendu(nom, rang) for rang in range(1, 6)]
        assert c["tailles"] == ({"etape1": 320, "etape2": 640} if nom == ADOPTE else {"etape1": 640, "etape2": 640})
        assert c["copies"] == ("processus" if nom == ADOPTE else "une seule") and c["lot_max"] == (3 if nom == DEPART else 1)
        # à côté : les instants complets pour les trois; le calcul et le recadrage pour les deux exécutions Core ML
        assert c["instants"]["complets"]["total"]["p95"] == c["total"]["p95"]
        assert ("parts" in c) == ("livraisons" in c) == (nom != DEPART)
    assert c_adopte["parts"]["recadrage"] == [0.9] * 5 and c_publiee["parts"]["recadrage"] == [3.4] * 5
    assert c_adopte["parts"]["calcul"] == [round(11.0 + 0.01 * rang, 2) for rang in range(1, 6)]
    # la lecture : le traitement tient le budget à chaque répétition, sous les deux références, et le contrôle tient
    assert synthese["lecture"] == {
        "traitement": ADOPTE, "references": [DEPART, PUBLIEE], "arrivee": "simultanee", "precision_ms": 0.1,
        "selon_la_grille_de_l_etape_11": {DEPART: flux.SUIVI, PUBLIEE: flux.SUIVI, ADOPTE: flux.TENU},
        "plus_court": {DEPART: True, PUBLIEE: True}, "commande": True, "manque": [], "etape": etape.ADOPTE}
    assert synthese["instants_complets"] == {nom: {"total": {"p95": c["total"]["p95"]}} for nom, c in (
        (DEPART, c_depart), (PUBLIEE, c_publiee), (ADOPTE, c_adopte))}
    # le contrôle : ce que la commande a rendu, et chacune des conditions que la grille lui demande
    controle = synthese["controle"]
    assert controle["commande"] == "python scripts/inspecter_en_direct.py --copie-par-camera"
    assert (controle["fichier"], controle["passages"], controle["pieces"], controle["memes_verdicts"]) == ("en_ligne.json", 25, 25, 25)
    assert controle["images"] == {"livrees": 825, "ecartees_tampon_plein": 0, "livrees_en_retard": 0, "traitees": 825}
    assert controle["latence_ms"]["p95"] == round(FILE + CALCUL_DU_CONTROLE + BOUCLE, 1) and controle["calcul_ms"]["mediane"] == 11.2
    assert controle["conditions"] == {condition: True for condition in etape.CONTROLE} and controle["tenu"] is True
    # les mesures publiées que l'étape rappelle, sans les réécrire : celles des étapes 0, 11, 20 et 21
    etape_0, etape_11_, etape_20_, etape_21_ = (publie(*morceaux) for morceaux in (
        ("supervised_all", "en_ligne.json"), ("supervised_all", "flux_cameras", "synthese.json"),
        ("supervised_all", "recadrage_fils", "synthese.json"), ("traitement_dans_les_plis", "synthese.json")))
    assert synthese["etape_0"]["fichier"] == "en_ligne.json" and synthese["etape_0"]["lot_max"] == 3
    assert (synthese["etape_0"]["mediane"], synthese["etape_0"]["p95"]) == (etape_0["latence_ms"]["mediane"], etape_0["latence_ms"]["p95"])
    for nom, source in ((DEPART, "pytorch_lots"), (PUBLIEE, "coreml_int8")):
        p95 = etape_11_["combinaisons"][f"{source}/simultanee"]["total"]["p95"]
        assert synthese["etape_11"][nom]["traitement"] == source and synthese["etape_11"][nom]["lecture"] == flux.SUIVI
        assert synthese["etape_11"][nom]["total"]["p95"] == {"min": min(p95), "max": max(p95)}
    p95 = etape_20_["combinaisons"][f"{ADOPTE}/simultanee"]["total"]["p95"]
    assert synthese["etape_20"]["total"]["p95"] == {"min": min(p95), "max": max(p95)} and synthese["etape_20"]["lecture"] == flux.TENU
    assert synthese["etape_21"]["plis"] == 4 and synthese["etape_21"]["lecture"] == etape_21_["lecture"]["etape"]
    assert sorted(synthese["etape_21"]["total"]) == sorted([PUBLIEE, ADOPTE])
    # relue, la synthèse redonne le même fichier, octet pour octet
    fichier = etape.dossier_des_mesures(protocole_, etape5, racine) / "synthese.json"
    avant = fichier.read_bytes()
    assert relire(protocoles, racine) == (synthese, verifies) and fichier.read_bytes() == avant
    assert json.loads(avant) == synthese


@pytest.mark.parametrize("imitation, du_controle, lecture, manque", [
    ({}, {}, etape.ADOPTE, []),
    # une référence qui perd un verdict ou des images ne change pas la lecture du traitement : elle est dite à côté
    ({"verdicts": {(PUBLIEE, 2): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, {}, etape.ADOPTE, []),
    # le budget dépassé à une seule répétition, un verdict changé, une image perdue : non adopté, et ce qui manque
    ({"calcul": {ADOPTE: 21.74}}, {}, etape.NON_ADOPTE, ["budget_par_image"]),
    ({"verdicts": {(ADOPTE, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, {}, etape.NON_ADOPTE, ["memes_verdicts"]),
    ({"ecartees": {(ADOPTE, 2): 3}}, {}, etape.NON_ADOPTE, ["aucune_image_perdue"]),
    ({"calcul": {ADOPTE: 70.0}}, {}, etape.NON_ADOPTE, ["avant_l_image_suivante", "budget_par_image", "plus_court"]),
    # dans le budget, mais pas sous l'une des deux références : non adopté
    ({"calcul": {DEPART: 11.0}}, {}, etape.NON_ADOPTE, ["plus_court"]),
    ({"calcul": {PUBLIEE: 3.67}}, {}, etape.NON_ADOPTE, ["plus_court"]),
    # les répétitions tiennent, la commande lancée avec le traitement non : non adopté
    ({}, {"verdicts": {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}, etape.NON_ADOPTE, ["commande"]),
    ({}, {"ecartees": 2}, etape.NON_ADOPTE, ["commande"]),
    ({}, {"calcul": 22.0}, etape.NON_ADOPTE, ["commande"]),
    ({"calcul": {ADOPTE: 23.0}}, {"calcul": 23.0}, etape.NON_ADOPTE, ["budget_par_image", "commande"]),
    # un traitement sans ses 5 répétitions, ou un contrôle qui n'est pas allé au bout : aucune lecture n'est donnée
    ({"echecs": {(ADOPTE, 3)}}, {}, etape.INCOMPLETE, []),
    ({"echecs": {(DEPART, 5)}}, {}, etape.INCOMPLETE, []),
    ({}, {"code": 1}, etape.INCOMPLETE, []),
    ({"calcul": {ADOPTE: 70.0}}, {"code": 1}, etape.INCOMPLETE, []),
])
def test_chaque_lecture_de_la_grille(protocoles, lus, tmp_path, imitation, du_controle, lecture, manque):
    mesurer(protocoles, lus, tmp_path, faux_rejeu(lus, **imitation))
    controle = controler(protocoles, lus, tmp_path, faux_lancement(protocoles, lus, tmp_path, **du_controle))
    synthese, _ = relire(protocoles, tmp_path)
    lue = synthese["lecture"]
    assert (lue["etape"], lue["manque"]) == (lecture, manque)
    assert ("controle" in synthese) == (controle is not None) and lue["commande"] == (
        None if controle is None else "commande" not in manque)
    if controle is not None:
        assert synthese["controle"]["tenu"] == lue["commande"]
    if (PUBLIEE, 2) in imitation.get("verdicts", {}):
        assert lue["selon_la_grille_de_l_etape_11"][PUBLIEE] == flux.NON_SUIVI
    if lecture == etape.NON_ADOPTE and manque == ["plus_court"]:
        # le budget est tenu à chaque répétition, et le traitement n'est pas adopté pour autant
        assert lue["selon_la_grille_de_l_etape_11"][ADOPTE] == flux.TENU and not all(lue["plus_court"].values())


def test_la_grille_se_lit_sur_les_95e_centiles_arrondis_et_sur_le_controle(protocoles, lus):
    def traitement(lecture=flux.TENU, mesurees=5, **conditions):
        return {"mesurees": mesurees, "lecture": lecture, "conditions": {**dict.fromkeys(flux.CONDITIONS, 5), **conditions}}
    references, tous, tenu = (traitement(flux.SUIVI), traitement(flux.SUIVI)), {DEPART: True, PUBLIEE: True}, {"tenu": True}
    lire_, manque = etape.lecture_de_l_etape, etape.ce_qui_manque
    assert lire_(traitement(), references, tous, tenu, 5) == etape.ADOPTE
    assert manque(traitement(), references, tous, tenu, 5) == []
    assert lire_(traitement(flux.SUIVI, budget_par_image=4), references, tous, tenu, 5) == etape.NON_ADOPTE
    assert manque(traitement(flux.SUIVI, budget_par_image=4), references, tous, tenu, 5) == ["budget_par_image"]
    assert lire_(traitement(), references, {DEPART: True, PUBLIEE: False}, tenu, 5) == etape.NON_ADOPTE
    assert lire_(traitement(), references, tous, {"tenu": False}, 5) == etape.NON_ADOPTE
    assert manque(traitement(flux.NON_SUIVI, memes_verdicts=4), references, {DEPART: False, PUBLIEE: True},
                  {"tenu": False}, 5) == ["memes_verdicts", "plus_court", "commande"]
    # incomplète : une répétition manque à l'un des trois, ou le contrôle n'existe pas; rien d'autre n'est alors lu
    assert lire_(traitement(mesurees=4), references, tous, tenu, 5) == etape.INCOMPLETE
    assert lire_(traitement(), (traitement(flux.SUIVI), traitement(flux.SUIVI, mesurees=4)), tous, tenu, 5) == etape.INCOMPLETE
    assert lire_(traitement(), references, tous, None, 5) == etape.INCOMPLETE
    assert etape.LECTURES == (etape.ADOPTE, etape.NON_ADOPTE, etape.INCOMPLETE)
    # le contrôle : chacune de ses quatre conditions se lit dans le rapport de la commande, le budget à 0,1 ms
    conditions = functools.partial(etape.conditions_du_controle, passages=25, budget=22.2222)
    assert etape.conditions_du_controle(None, 25, 22.2) is None
    rapport, _ = rapport_de_la_commande(protocoles, lus)
    assert conditions(rapport) == {**dict.fromkeys(etape.CONTROLE, True), "tenu": True}
    for calcul, tenu in ((21.7, True), (21.74, True), (21.76, False)):
        rapport, _ = rapport_de_la_commande(protocoles, lus, calcul=calcul)
        assert conditions(rapport)["budget_par_image"] is tenu and conditions(rapport)["tenu"] is tenu
    rapport, _ = rapport_de_la_commande(protocoles, lus, limite=24)
    assert conditions(rapport) == {**dict.fromkeys(etape.CONTROLE, True), "une_piece_par_passage": False,
                                   "memes_verdicts": False, "tenu": False}
    rapport, _ = rapport_de_la_commande(protocoles, lus, ecartees=1)
    assert [condition for condition, tenue in conditions(rapport).items() if not tenue] == ["aucune_image_perdue", "tenu"]
    rapport, _ = rapport_de_la_commande(protocoles, lus, verdicts={PREMIER_PASSAGE_DEFECTUEUX: "NON_CONCLUANT"})
    assert [condition for condition, tenue in conditions(rapport).items() if not tenue] == ["memes_verdicts", "tenu"]


def test_un_detail_ou_un_controle_qui_ne_se_retrouve_pas_arrete_la_relecture(protocoles, lus, mesure_faite):
    protocole_, _, etape5, _ = protocoles
    racine, _, _ = mesure_faite
    dossier = etape.dossier_des_mesures(protocole_, etape5, racine)
    # le rapport du contrôle retouché : la relecture s'arrête, et dit ce qui ne se retrouve pas
    fichier = dossier / "en_ligne.json"
    publie_ = fichier.read_text()
    controle = json.loads(publie_)
    controle["latence_ms"]["p95"] = 9.9
    fichier.write_text(json.dumps(controle))
    with pytest.raises(etape.Arret, match="le contrôle publié ne se retrouve pas : contrôle, latence_ms"):
        relire(protocoles, racine)
    # un essai mis à la place du contrôle n'est pas un contrôle
    essai, detail = rapport_de_la_commande(protocoles, lus, limite=2)
    fichier.write_text(json.dumps(essai))
    etape.ecrire_le_detail_de_la_commande(dossier / "en_ligne_detail.json.gz", detail)
    with pytest.raises(etape.Arret, match="n'a pas été lancée avec la seule option du protocole"):
        relire(protocoles, racine)
    fichier.write_text(publie_)
    (dossier / "en_ligne_detail.json.gz").unlink()
    with pytest.raises(etape.Arret, match="en_ligne_detail.json.gz manque"):
        relire(protocoles, racine)
    # un rapport de répétition retouché : comme aux étapes 11 à 21
    fichier.unlink()
    rapport = json.loads((dossier / "repetition_3.json").read_text())
    rapport["executions"][0]["total_ms"]["p95"] = 9.9
    (dossier / "repetition_3.json").write_text(json.dumps(rapport))
    with pytest.raises(etape.Arret, match="le détail publié ne redonne pas le rapport"):
        relire(protocoles, racine)


# ------------------------------------------------------------------ la commande qui mesure

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, monkeypatch):
    assert commande.SOUS_COMMANDES == ("mesurer", "relire", "executer")
    assert set(commande.LECTURES) == set(etape.LECTURES) == LECTURES
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court; les arguments du rejeu sont ceux que « mesurer » passe à « executer »
    assert source.count('ap.add_argument("--') == 2 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    assert source.count("argparse.SUPPRESS") == 2 and "n'exporte rien" in commande.__doc__
    assert commande.__doc__.count("temps réel") == 1 and "n'est pas présentée comme temps réel" in commande.__doc__
    assert "temps réel" not in etape.__doc__ and "Aucun fichier des étapes 0 à 21 n'est réécrit" in " ".join(etape.__doc__.split())
    assert etape.COMMANDE == Path(commande.__file__) and etape.PROTOCOLE == PROTOCOLE
    assert etape.COMMANDE not in (flux.COMMANDE, copies_du_moteur.COMMANDE, copies_a_320.COMMANDE, parts_du_calcul.COMMANDE,
                                  recadrage_fils.COMMANDE, traitement_plis.COMMANDE)
    assert protocole["mesure"]["commande"] == "python scripts/banc_traitement_adopte.py"
    # hors de l'environnement du protocole, elle le dit au lieu de mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("mesurer", "executer"):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    with pytest.raises(SystemExit, match="ne se lance pas à la main"):
        commande.main(["executer", "--traitement", ADOPTE])
    # sans le GPU Apple, le point de départ ne peut pas être mesuré : elle le dit
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)
    with pytest.raises(SystemExit, match=r"Le GPU Apple \(MPS\) n'est pas disponible"):
        commande.main(["mesurer"])
    monkeypatch.undo()
    vus = []
    monkeypatch.setattr(banc_flux, "ce_qui_manque", lambda e5: vus.append(e5) or ["psutil n'est pas installé"])
    assert commande.ce_qui_manque({"e": 5}) == ["psutil n'est pas installé"] and vus == [{"e": 5}]


def test_mesurer_controler_et_relire_s_enchainent(protocoles, lus, tmp_path, monkeypatch, capsys):
    protocole_, etape11_, etape5, _ = protocoles
    la_mesure, le_controle, la_relecture, les_publiees = etape.mesurer, etape.controler, etape.relire, etape.repetitions_publiees
    lancees, rejeu = [], {"executer": faux_rejeu(lus)}
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setattr(etape, "mesurer", lambda p, e5, e11, limite=None: la_mesure(
        p, e5, e11, preparer(tmp_path), limite, tmp_path / "travail", executer=rejeu["executer"], relever=releve(),
        verifier=faux_verifier))
    monkeypatch.setattr(etape, "controler", lambda p, e5, limite=None: le_controle(
        p, e5, tmp_path, limite, tmp_path / "travail", lancer=faux_lancement(protocoles, lus, tmp_path, lancees)))
    monkeypatch.setattr(etape, "relire", lambda p, e5, e10, e11: la_relecture(p, e5, e10, e11, tmp_path))
    monkeypatch.setattr(etape, "repetitions_publiees", lambda p, e5, e11: les_publiees(p, e5, e11, tmp_path))
    dossier = etape.dossier_des_mesures(protocole_, etape5, tmp_path)
    # un essai : une répétition et le contrôle sur 2 passages, hors des mesures publiées
    commande.main(["mesurer", "--limite", "2"])
    assert capsys.readouterr().out.strip().endswith("Essai : rien n'a été écrit dans les mesures publiées.")
    assert not dossier.exists() and len(lancees) == 1 and "--limite" in lancees[0][0]
    # une mesure interrompue avant la dernière répétition : la synthèse se fait, le contrôle attend
    rejeu["executer"] = faux_rejeu(lus, echecs={(ADOPTE, 1)})
    interrompre = {"apres": 2}

    def mesure_interrompue(p, e5, e11, limite=None):
        la_mesure(p, e5, e11, preparer(tmp_path), limite, tmp_path / "travail", executer=faux_rejeu(lus), relever=releve(),
                  verifier=faux_verifier)
        for numero in range(interrompre["apres"] + 1, 6):
            for fichier in dossier.glob(f"*_{numero}.json*"):
                fichier.unlink()
    monkeypatch.setattr(etape, "mesurer", mesure_interrompue)
    commande.main(["mesurer"])
    sortie = capsys.readouterr().out
    assert "2 répétition(s) sur 5" in sortie and "Contrôle de la commande : pas encore fait" in sortie
    assert sortie.strip().endswith(f"Selon la grille fixée avant la mesure, {ADOPTE} : incomplète") and len(lancees) == 1
    # la mesure entière : les 5 répétitions, puis le contrôle, puis la synthèse et sa lecture
    interrompre["apres"] = 5
    commande.main(["mesurer"])
    sortie = capsys.readouterr().out
    assert len(lancees) == 2 and lancees[1][0][2:] == ["--copie-par-camera"]
    assert "chiffres des rapports se recalculent à partir du détail publié" in sortie
    lignes = {ligne.split()[0]: ligne for ligne in sortie.splitlines() if ligne.startswith("  ") and "médiane" in ligne}
    assert lignes[f"{ADOPTE}/simultanee"].endswith(
        "médiane 11.5, 95e centile 11.5, calcul 11.0, verdicts attendus 125 sur 125, images écartées 0")
    assert "95e centile 38.5" in lignes[f"{DEPART}/simultanee"] and "95e centile 42.5 à 42.6" in lignes[f"{PUBLIEE}/simultanee"]
    assert sortie.count("aux instants complets : calcul") == 2 and "recadrage 0.9" in sortie and "recadrage 3.4" in sortie
    assert ("Contrôle, python scripts/inspecter_en_direct.py --copie-par-camera : 25 pièce(s) pour 25 passage(s), 25 "
            "verdict(s) attendu(s), 0 image(s) écartée(s), latence 11.7 à la médiane et 11.7 au 95e centile : tenu") in sortie
    assert sortie.strip().endswith(f"Selon la grille fixée avant la mesure, {ADOPTE} : adopté")
    # relancée, elle ne refait ni répétition ni contrôle; « relire » se lance partout, et dit la même lecture
    commande.main(["mesurer"])
    assert len(lancees) == 2 and capsys.readouterr().out.strip().endswith(f"{ADOPTE} : adopté")
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    commande.main(["relire"])
    assert capsys.readouterr().out.strip().endswith(f"Selon la grille fixée avant la mesure, {ADOPTE} : adopté")
    # ce qui manque à un traitement non adopté est dit avec la lecture
    synthese = json.loads((dossier / "synthese.json").read_text())
    synthese["lecture"].update(etape="non_adopte", manque=["budget_par_image", "commande"])
    assert commande.dire_la_synthese(synthese).endswith(f"{ADOPTE} : non adopté (il manque : budget_par_image, commande)")
    for fichier in dossier.glob("repetition_*.json"):
        fichier.rename(fichier.with_suffix(".ailleurs"))
    with pytest.raises(SystemExit, match="Arrêt : aucune répétition complète n'est mesurée"):
        commande.main(["relire"])


def test_un_essai_dont_le_controle_echoue_le_dit(protocoles, lus, tmp_path, monkeypatch, capsys):
    la_mesure, le_controle = etape.mesurer, etape.controler
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setattr(etape, "mesurer", lambda p, e5, e11, limite=None: la_mesure(
        p, e5, e11, preparer(tmp_path), limite, tmp_path / "travail", executer=faux_rejeu(lus), relever=releve(),
        verifier=faux_verifier))
    monkeypatch.setattr(etape, "controler", lambda p, e5, limite=None: le_controle(
        p, e5, tmp_path, limite, tmp_path / "travail", lancer=faux_lancement(protocoles, lus, tmp_path, code=2)))
    with pytest.raises(SystemExit) as arret:
        commande.main(["mesurer", "--limite", "2"])
    assert arret.value.code == 1
    assert capsys.readouterr().out.strip().endswith("Le contrôle de la commande n'est pas allé au bout.")


def test_le_rejeu_lance_la_commande_de_l_etape_dans_un_processus_a_lui(protocoles, tmp_path, monkeypatch):
    protocole_, etape11_, etape5, _ = protocoles
    lancees = []

    def faux_processus(arguments, timeout=None):
        lancees.append((arguments, timeout))
        sortie = Path(arguments[arguments.index("--sortie") + 1])
        sortie.write_text(json.dumps({"traitement": arguments[arguments.index("--traitement") + 1]}))
        return fini()
    monkeypatch.setattr(etape.subprocess, "run", faux_processus)
    fusion = etape.protocole_du_flux(protocole_, etape11_)
    modeles = {"etape1": tmp_path / "etape1_int8_320.mlpackage", "etape2": tmp_path / "etape2_type_int8.mlpackage"}
    seuil = 0.44348333333333334
    brut = etape.executer_dans_un_processus(fusion, etape5, ADOPTE, "simultanee", modeles, seuil, tmp_path / "t", 2)
    arguments, delai = lancees[0]
    assert brut == {"traitement": ADOPTE} and delai == flux.DELAI_D_UNE_EXECUTION_S
    # c'est la commande de cette étape qui se relance : elle seule connaît ses trois exécutions
    assert arguments[:3] == [sys.executable, str(etape.COMMANDE), "executer"]
    # le seuil passe sans arrondi, tel que l'étape 12 l'a publié
    assert arguments[3:] == ["--traitement", ADOPTE, "--arrivee", "simultanee", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--seuil", "0.44348333333333334", "--sortie",
                             str(tmp_path / "t" / "execution.json"), "--limite", "2"]
    # un rejeu qui échoue arrête l'exécution, sans rien inventer
    monkeypatch.setattr(etape.subprocess, "run", lambda arguments, timeout=None: fini(3))
    with pytest.raises(RuntimeError, match=r"le rejeu du flux a échoué \(code 3\)"):
        etape.executer_dans_un_processus(fusion, etape5, ADOPTE, "simultanee", modeles, seuil, tmp_path / "t")
    # « executer » rejoue le flux avec le protocole de l'étape et les deux tailles de la chaîne de chaque exécution
    recus = []
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setattr(banc_flux, "rejouer_le_flux", lambda *arguments: recus.append(arguments) or {"traitement": arguments[2]})
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    sortie = tmp_path / "execution.json"
    for traitement in (DEPART, PUBLIEE, ADOPTE):
        commande.main(["executer", "--traitement", traitement, "--arrivee", "simultanee", "--etape1", "a", "--etape2", "b",
                       "--seuil", "0.44348333333333334", "--sortie", str(sortie), "--limite", "2"])
        assert json.loads(sortie.read_text()) == {"traitement": traitement}
    assert recus == [(fusion, etape5, traitement, "simultanee", "a", "b", seuil, tmp_path, 2, tailles)
                     for traitement, tailles in ((DEPART, (640, 640)), (PUBLIEE, (640, 640)), (ADOPTE, (320, 640)))]
    assert os.environ["YOLO_AUTOINSTALL"] == "false"            # la bibliothèque n'installe ni ne remplace rien ici


# ------------------------------------------------------------------ un rejeu avec de vrais fils et processus, sur un jeu d'imitation

@pytest.fixture()
def jeu_d_imitation(tmp_path, monkeypatch):
    """Le jeu d'imitation à la place du jeu de données, pour le rejeu des mesures et pour la commande en direct."""
    from inspection import chemins
    decoupage = fabriquer(tmp_path / "jeu")
    for module in (chemins, inspecter_en_direct):
        monkeypatch.setattr(module, "DONNEES_BRUTES", tmp_path / "jeu")
        monkeypatch.setattr(module, "fichier_decoupage", lambda nom: decoupage)
        monkeypatch.setattr(module, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    return {cle: "NOK" if "/NOK/" in cle else "OK" for cle in PASSAGES["test"]}


@pytest.mark.parametrize("traitement", [DEPART, PUBLIEE, ADOPTE])
def test_le_rejeu_sert_les_trois_executions_avec_le_rejeu_fixe(protocoles, tmp_path, monkeypatch, jeu_d_imitation, traitement):
    from inspection import chaine
    protocole_, etape11_, etape5, _ = protocoles
    fusion = etape.protocole_du_flux(protocole_, etape11_)
    if traitement == DEPART:            # les poids PyTorch : la chaîne des mesures de l'étape 11, par lots
        monkeypatch.setattr(chaine, "ChaineInspection", ChaineDImitation)
    else:                               # un processus neuf charge l'imitation par son nom, là où le protocole nomme la chaîne
        reglage = {**fusion["traitements"][traitement], "parts": IMITATION}
        fusion = {**fusion, "traitements": {**fusion["traitements"], traitement: reglage}}
    brut = banc_flux.rejouer_le_flux(fusion, etape5, traitement, "simultanee", "etape1", "etape2", 0.5, tmp_path / "travail",
                                     None, etape.tailles_du_rejeu(protocole_, etape11_, traitement))
    compte = brut["images"]
    assert compte["traitees"] == len(brut["par_image"]) == compte["recues"] - compte["immobiles"] and compte["traitees"] > 30
    assert sorted(brut["passages"]) == sorted(PASSAGES["test"]) and {ligne[1] for ligne in brut["par_image"]} == {0, 1, 2}
    # le rejeu fixé est écrit pour les trois, y compris pour le point de départ, qui ne relève pas ses parts
    assert brut["decodage_apres_periodes"] == 0.5
    assert brut.get("copies") == ({"nombre": 3, "dans": "processus"} if traitement == ADOPTE else None)
    assert ("lots" in brut) == (traitement == DEPART) == ("parts" not in brut) == ("livraisons" not in brut)
    if traitement == DEPART:
        assert sum(brut["lots"]) == compte["traitees"] and max(brut["lots"]) <= 3 and brut["materiel"] == "Imitation (mps)"
    else:
        assert brut["parts"]["colonnes"] == COLONNES and len(brut["parts"]["images"]) == len(brut["par_image"])
        assert len(brut["livraisons"]) == compte["livrees"]
    execution, detail = flux.execution_du_rapport(brut, jeu_d_imitation, flux.budget_ms(etape5), flux.periode_ms(fusion))
    assert execution["decodage_apres_periodes"] == 0.5 and execution["pieces"]["passages"] == 2
    assert (traitement_plis.parts_d_une_execution(detail, 3) is None) == (traitement == DEPART)


# ------------------------------------------------------------------ la commande d'inspection en direct

def lancer_en_direct(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["inspecter_en_direct.py", *arguments])
    inspecter_en_direct.main()


def test_l_option_de_la_commande_en_direct_refuse_ce_que_le_protocole_ecrit(protocole, monkeypatch, tmp_path):
    refus = inspecter_en_direct.REFUS_AVEC_UNE_COPIE_PAR_CAMERA
    assert list(refus) == protocole["commande"]["refuse"] and protocole["commande"]["option"] == "--copie-par-camera"
    lus_ = []
    monkeypatch.setattr(inspecter_en_direct, "lire_le_traitement", lambda: lus_.append(1))
    monkeypatch.setattr(inspecter_en_direct, "EXECUTIONS", tmp_path)
    valeurs = {"--chaine 2": ["--chaine", "2"], "--decoupage": ["--decoupage", "supervised_all_fold0"],
               "--partition": ["--partition", "val"], "--etape1": ["--etape1", "a.pt"], "--etape2": ["--etape2", "b.pt"],
               "--appareil": ["--appareil", "cpu"], "--lot": ["--lot", "1"], "--regroupement": ["--regroupement", "0"],
               "--rejouer": ["--rejouer"], "--afficher": ["--afficher"], "--enregistrer": ["--enregistrer", "e.mp4"],
               "--hors-index": ["--hors-index", "docs/medias/index.json"]}
    assert sorted(valeurs) == sorted(refus)
    for option, arguments in valeurs.items():
        with pytest.raises(SystemExit, match=f"--copie-par-camera ne se combine pas avec {option} : rien n'en a été jugé"):
            lancer_en_direct(monkeypatch, "--copie-par-camera", *arguments)
    with pytest.raises(SystemExit, match="ne se combine pas avec --chaine 2, --rejouer : "):
        lancer_en_direct(monkeypatch, "--rejouer", "--copie-par-camera", "--chaine", "2")
    # rien n'a été lu ni lancé; et l'argument des essais ne se donne qu'avec l'option
    assert lus_ == [] and not list(tmp_path.iterdir())
    with pytest.raises(SystemExit, match="--sortie ne se donne qu'avec --copie-par-camera"):
        lancer_en_direct(monkeypatch, "--sortie", str(tmp_path / "en_ligne.json"))
    # la commande dit ce que l'option lance, ce qu'elle refuse et où elle écrit, sans se dire temps réel
    doc = " ".join(inspecter_en_direct.__doc__.split())
    assert "python scripts/inspecter_en_direct.py --copie-par-camera" in inspecter_en_direct.__doc__
    assert "une copie des deux modèles par caméra dans trois processus, l'étape 1 à 320 px" in doc
    assert "resultats/<découpage>/traitement_adopte/en_ligne.json" in doc and "aucun fichier de l'étape 0 n'est réécrit" in doc
    assert "temps réel" not in inspecter_en_direct.__doc__


def test_sans_core_ml_l_option_le_dit_sans_rien_ecrire(monkeypatch, tmp_path):
    from scripts import banc_coreml_repete
    monkeypatch.setattr(banc_coreml_repete, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    monkeypatch.setattr(inspecter_en_direct, "EXECUTIONS", tmp_path)
    with pytest.raises(SystemExit, match="Le traitement ne peut pas être lancé ici : Core ML ne s'exécute que sous macOS. "
                                         "Installer l'environnement à part décrit dans .*Rien n'a été écrit"):
        lancer_en_direct(monkeypatch, "--copie-par-camera")
    # un fichier de modèle qui n'est pas celui de la fiche publiée arrête de la même façon
    monkeypatch.setattr(banc_coreml_repete, "ce_qui_manque", lambda e5: [])

    def arret():
        raise etape.Arret("etape1_int8_320.mlpackage n'est pas le fichier de la fiche publiée")
    monkeypatch.setattr(etape, "pour_la_commande", arret)
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    with pytest.raises(SystemExit, match="Arrêt : etape1_int8_320.mlpackage n'est pas le fichier de la fiche publiée. Rien"):
        lancer_en_direct(monkeypatch, "--copie-par-camera")
    assert os.environ["YOLO_AUTOINSTALL"] == "false" and not list(tmp_path.iterdir())


def test_ce_que_la_commande_en_direct_lit_pour_lancer_le_traitement(protocoles, lus):
    protocole_, etape11_, etape5, _ = protocoles
    traitement = etape.pour_la_commande(verifier_la_chaine=sans_verifier)
    moteur = MOTEUR[ADOPTE]
    assert traitement["nom"] == ADOPTE and traitement["reglage"] == etape.protocole_du_flux(protocole_, etape11_)["traitements"][ADOPTE]
    assert traitement["tailles"] == (320, 640) and sorted(traitement["chemins"]) == ["etape1", "etape2"]
    assert traitement["fiche"] == lus["fiche"]["modeles"][moteur] and traitement["seuil"] == lus["seuils"][moteur]
    assert traitement["verdicts"] == lus["verdicts"][moteur] and len(traitement["verdicts"]) == 25
    assert (traitement["decoupage"], traitement["partition"], traitement["chaine_en_ligne"]) == ("supervised_all", "test", 1)
    assert traitement["budget_ms"] == flux.budget_ms(etape5) and traitement["dossier"] == etape.dossier_des_mesures(protocole_, etape5)
    # ce que la commande écrit à côté de son rapport redonne ses durées
    detail = etape.detail_de_la_commande([(7, 0, 0.214, 11.046), (7, 1, 0.3, 12.0), (8, 2, 0.1, 10.0)], [11.5, 12.6, 10.4])
    assert detail["images"] == [[7, 0, 0.21, 11.05, 11.5], [7, 1, 0.3, 12.0, 12.6], [8, 2, 0.1, 10.0, 10.4]]
    assert etape.durees_de_la_commande(detail)["latence_ms"] == {"mediane": 11.5, "p95": 12.6, "max": 12.6, "mesures": 3}
    with pytest.raises(RuntimeError, match="ne comptent pas le même nombre d'images traitées"):
        etape.detail_de_la_commande([(7, 0, 0.2, 11.0)], [])


def test_la_commande_en_direct_lance_le_traitement_avec_une_copie_par_camera(protocoles, lus, tmp_path, monkeypatch, capsys,
                                                                             jeu_d_imitation):
    protocole_, etape11_, etape5, _ = protocoles
    # le traitement du protocole, où un processus neuf charge l'imitation par son nom à la place de la chaîne Core ML
    traitement = etape.pour_la_commande(verifier_la_chaine=sans_verifier)
    traitement = {**traitement, "reglage": {**traitement["reglage"], "parts": IMITATION}, "verdicts": jeu_d_imitation,
                  "dossier": tmp_path / "mesures"}
    monkeypatch.setattr(inspecter_en_direct, "lire_le_traitement", lambda: traitement)
    monkeypatch.setattr(inspecter_en_direct, "EXECUTIONS", tmp_path / "executions")
    lancer_en_direct(monkeypatch, "--copie-par-camera")
    sortie = capsys.readouterr().out
    assert sortie.count("pièce ") >= 2 and sortie.strip().endswith(f"-> {tmp_path / 'mesures' / 'en_ligne.json'}")
    assert sorted(f.name for f in (tmp_path / "mesures").iterdir()) == ["en_ligne.json", "en_ligne_detail.json.gz"]
    rapport = json.loads((tmp_path / "mesures" / "en_ligne.json").read_text())
    detail = flux.repetitions.lire_le_detail(tmp_path / "mesures" / "en_ligne_detail.json.gz")
    # ce que le rapport dit avoir lancé : le traitement, ses fichiers, son seuil, et les réglages du protocole
    assert rapport["traitement"] == {"nom": ADOPTE, "reglage": traitement["reglage"], "etape_du_journal": 22}
    assert (rapport["mode"], rapport["moteur"], rapport["materiel"]) == ("direct", "Core ML", "Imitation (processeur et moteur neuronal)")
    assert rapport["modeles"] == lus["fiche"]["modeles"][MOTEUR[ADOPTE]] and rapport["seuil"] == round(lus["seuils"][MOTEUR[ADOPTE]], 4)
    fusion = etape.protocole_du_flux(protocole_, etape11_)
    assert {cle: rapport["reglages"][cle] for cle in etape.reglages_du_controle(fusion)} == etape.reglages_du_controle(fusion)
    assert rapport["reglages"]["copies"] == 3 and rapport["reglages"]["tailles"] == {"etape1": 320, "etape2": 640}
    assert rapport["reglages"]["decodage_apres_periodes"] == 0.5 and "limite_passages" not in rapport
    assert "lot_max" not in rapport["reglages"] and "appareil" not in rapport and "poids" not in rapport
    # une pièce par passage, avec le verdict attendu; chaque image livrée est comptée; les trois caméras servies
    assert rapport["une_piece_par_passage"] and rapport["passages_rejoues"] == rapport["pieces_rendues"] == 2
    assert rapport["accord_hors_ligne"] == {"pieces_comparees": 2, "memes_verdicts": 2, "differences": []}
    compte = rapport["images"]
    assert compte["livrees"] == 3 * 8 * 2 == compte["recues"] + compte["ecartees_tampon_plein"]
    assert compte["traitees"] == len(detail["images"]) > 30 and {ligne[1] for ligne in detail["images"]} == {0, 1, 2}
    # ses durées se recalculent à partir du détail, et le total d'une image est son attente plus son calcul, à la boucle près
    assert etape.durees_de_la_commande(detail) == {cle: rapport[cle] for cle in ("latence_ms", "attente_ms", "calcul_ms")}
    assert all(total >= attente + calcul - 0.02 for _, _, attente, calcul, total in detail["images"])
    assert rapport["calcul_ms"]["mediane"] >= 0.9 * ChaineDImitation.DUREE_S * 1000
    assert rapport["budget_ms_par_image"] == 22.2
    # la relecture du contrôle n'y trouve rien à redire, et la grille y lit ses conditions
    ecarts, _ = etape.ecarts_du_controle(protocole_, etape5, etape11_, rapport, detail, jeu_d_imitation, traitement["reglage"],
                                         lus["fiche"]["modeles"][MOTEUR[ADOPTE]], lus["seuils"][MOTEUR[ADOPTE]])
    assert ecarts == []
    conditions = etape.conditions_du_controle(rapport, 2, flux.budget_ms(etape5))
    assert conditions["une_piece_par_passage"] and conditions["memes_verdicts"]
    assert conditions["aucune_image_perdue"] == (compte["ecartees_tampon_plein"] == 0)
    # le journal des pièces et la file de révision vont dans le dossier de travail de l'étape, hors du dépôt
    assert (tmp_path / "executions" / "supervised_all" / "mesures" / "en_ligne" / "journal.sqlite").exists()
    # un essai : sur un passage, écrit là où la commande qui mesure le demande, et marqué comme un essai
    essai = tmp_path / "essai" / "en_ligne.json"
    lancer_en_direct(monkeypatch, "--copie-par-camera", "--limite", "1", "--sortie", str(essai))
    assert sorted(f.name for f in essai.parent.iterdir()) == ["en_ligne.json", "en_ligne_detail.json.gz"]
    rapport = json.loads(essai.read_text())
    assert rapport["limite_passages"] == 1 and rapport["pieces_rendues"] == 1
    assert len(list((tmp_path / "mesures").iterdir())) == 2
    ecarts, _ = etape.ecarts_du_controle(protocole_, etape5, etape11_, rapport, flux.repetitions.lire_le_detail(
        essai.with_name("en_ligne_detail.json.gz")), jeu_d_imitation, traitement["reglage"],
        lus["fiche"]["modeles"][MOTEUR[ADOPTE]], lus["seuils"][MOTEUR[ADOPTE]])
    assert len(ecarts) == 1 and "n'a pas été lancée avec la seule option du protocole" in ecarts[0]


def test_une_copie_qui_echoue_arrete_la_commande_en_direct_et_ferme_les_copies(protocoles, tmp_path, monkeypatch, jeu_d_imitation):
    traitement = etape.pour_la_commande(verifier_la_chaine=sans_verifier)
    traitement = {**traitement, "reglage": {**traitement["reglage"], "copies": "fils",
                                           "parts": "tests.test_copies_du_moteur:ChaineQuiEchoue"},
                  "verdicts": jeu_d_imitation, "dossier": tmp_path / "mesures"}
    fermees = []
    fermer = copies_du_moteur.Copies.fermer
    monkeypatch.setattr(copies_du_moteur.Copies, "fermer", lambda copies: fermees.append(1) or fermer(copies))
    monkeypatch.setattr(inspecter_en_direct, "lire_le_traitement", lambda: traitement)
    monkeypatch.setattr(inspecter_en_direct, "EXECUTIONS", tmp_path / "executions")
    with pytest.raises(Exception):
        lancer_en_direct(monkeypatch, "--copie-par-camera")
    # les copies sont fermées, et aucun rapport n'est écrit : un rapport présent dit que l'exécution est allée au bout
    assert fermees == [1] and not (tmp_path / "mesures").exists()


# ====================================================================== les pages

from scripts import remplir_readme as pages  # noqa: E402
from scripts.remplir_readme import BLOC, ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures  # noqa: E402
from tests.test_readme import decouper_les_avancees  # noqa: E402

TITRE = "### Étape 22 : l'adoption du traitement\n"
A_MESURER = ("*À mesurer : la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, avec le "
             "rejeu fixé, pour le point de départ, pour la chaîne publiée avec Core ML et pour le traitement, puis "
             "l'inspection en direct lancée avec le traitement.*")
FICHE_A_MESURER = ("*À mesurer : la latence de la livraison au résultat avec le rejeu fixé, pour le traitement et ses deux "
                   "références, puis l'inspection en direct lancée avec le traitement.*")
TITRES = {DEPART: "Le point de départ, PyTorch par lots", PUBLIEE: "La chaîne publiée avec Core ML, une seule copie",
          ADOPTE: "Le traitement, une copie par caméra"}
GRILLE = " Lecture, selon la grille fixée avant la mesure : "
TROIS_CAMERAS = "| De la livraison de l'image au résultat, les trois caméras ensemble"
RESTE_PROPOSE = " Le traitement reste proposé, et le tableau ne change pas."
EN_DIRECT = "l'inspection en direct lancée avec le traitement "


def deposer(protocoles, lus, racine, du_controle=None, **imitation):
    """Une mesure d'imitation, le contrôle de la commande et leur synthèse, déposés parmi les mesures publiées :
    (synthèse, mesures des pages)."""
    mesurer(protocoles, lus, racine, faux_rejeu(lus, **imitation))
    controler(protocoles, lus, racine, faux_lancement(protocoles, lus, racine, **(du_controle or {})))
    return relire(protocoles, racine)[0], Mesures(resultats=racine)


def ligne_des_trois_cameras(mesures):
    (ligne,) = [ligne for ligne in pages._jo_tableau(mesures).splitlines() if ligne.startswith(TROIS_CAMERAS)]
    return ligne


def ce_que_les_pages_publiees_disent(racine):
    """(la ligne des trois caméras du tableau du journal, le résumé du README), avec les mesures du dépôt, celles de
    cette étape mises à part, dans un dossier de `racine` : ce que les pages disent tant que la grille ne lit pas
    « adopté »."""
    publiees = Mesures(resultats=preparer(racine / "sans_cette_etape"))
    return ligne_des_trois_cameras(publiees), pages.bloc_resume(publiees)


def test_avant_la_mesure_les_pages_disent_a_mesurer(protocoles, lus, tmp_path):
    protocole = protocoles[0]
    mesures, commande_ecrite = Mesures(resultats=preparer(tmp_path)), f"`{protocole['mesure']['commande']} mesurer`"
    texte, fiche = pages.bloc_journal(mesures, "traitement_adopte"), pages.bloc_avancees(mesures, "etape22")
    assert texte == f"{A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert fiche == f"{FICHE_A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert "traitement_adopte" in SECTIONS_JOURNAL and pages._av_traitement_adopte(mesures) is None
    assert pages.COMMANDES_AVANCEES[22] == f"{protocole['mesure']['commande']} mesurer"
    assert pages._jo_traitement_adopte_ligne(mesures) is None and pages._resume_traitement_adopte(mesures) is None
    # la provenance : un rapport et un détail par répétition, la synthèse avec la dernière; puis le contrôle, que la
    # commande d'inspection en direct écrit elle-même
    provenance, dossier = pages.bloc_provenance(mesures), "resultats/supervised_all/traitement_adopte"
    for numero in range(1, 6):
        fichiers = (f"`{dossier}/repetition_{numero}.json, {dossier}/detail_{numero}.json.gz"
                    + (f", {dossier}/synthese.json`" if numero == 5 else "`"))
        assert f"| {fichiers} | {commande_ecrite} | à mesurer |" in provenance
    controle = protocole["commande"]
    assert (controle["script"], controle["option"]) == ("scripts/inspecter_en_direct.py", "--copie-par-camera")
    assert (f"| `{dossier}/en_ligne.json, {dossier}/en_ligne_detail.json.gz` | `python scripts/inspecter_en_direct.py "
            "--copie-par-camera` | à mesurer |") in provenance
    assert provenance.count("traitement_adopte/repetition_") == 5 and provenance.count("traitement_adopte/") == 13
    # des répétitions sans leur synthèse ne suffisent pas : les pages ne changent pas
    mesurer(protocoles, lus, tmp_path)
    mesures = Mesures(resultats=tmp_path)
    assert pages.bloc_journal(mesures, "traitement_adopte") == texte and pages.bloc_avancees(mesures, "etape22") == fiche
    # la provenance, elle, date chaque répétition dès qu'elle est écrite; le contrôle reste à faire
    provenance = pages.bloc_provenance(mesures)
    assert provenance.count(f"{commande_ecrite} | à mesurer |") == 0
    assert provenance.count("`python scripts/inspecter_en_direct.py --copie-par-camera` | à mesurer |") == 1
    # relues sans le contrôle, elles donnent une lecture incomplète : le journal l'écrit, et rien d'autre ne change
    synthese, _ = relire(protocoles, tmp_path)
    assert synthese["lecture"]["etape"] == "incomplete" and "controle" not in synthese
    mesures = Mesures(resultats=tmp_path)
    texte = pages.bloc_journal(mesures, "traitement_adopte")
    assert texte.endswith(
        f"{GRILLE}**lecture incomplète**. Le point de départ est mesuré à 5 sur 5 répétitions, la chaîne publiée avec "
        "Core ML à 5 sur 5, le traitement à 5 sur 5, et le contrôle de la commande n'est pas allé au bout : la grille "
        "ne se lit pas.")
    assert (" Le contrôle de la commande n'est pas allé au bout : l'inspection en direct lancée avec le traitement n'a "
            "pas écrit de rapport.") in texte
    assert pages.bloc_avancees(mesures, "etape22") == fiche and pages._av_traitement_adopte(mesures) is None
    assert (ligne_des_trois_cameras(mesures), pages.bloc_resume(mesures)) == ce_que_les_pages_publiees_disent(tmp_path)


def test_une_mesure_adoptee_s_ecrit_dans_le_journal_le_tableau_et_le_resume(protocoles, lus, tmp_path):
    synthese, mesures = deposer(protocoles, lus, tmp_path)
    assert synthese["lecture"] | {"selon_la_grille_de_l_etape_11": None, "plus_court": None} == {
        "traitement": ADOPTE, "references": [DEPART, PUBLIEE], "arrivee": "simultanee", "precision_ms": 0.1,
        "selon_la_grille_de_l_etape_11": None, "plus_court": None, "commande": True, "manque": [], "etape": "adopte"}
    texte = pages.bloc_journal(mesures, "traitement_adopte")
    # ---- la section du journal : les trois exécutions côte à côte, telles que le rejeu d'imitation les donne
    # le matériel est celui que la synthèse relève sur la machine qui mesure
    materiel, de_la_reference = synthese["materiel"], synthese["materiel_de_la_reference"]
    assert materiel.endswith("(processeur et moteur neuronal)") and de_la_reference.endswith("(GPU Apple, MPS)")
    assert texte.startswith(
        f"**Vérifier.** Sur {materiel} pour Core ML et sur {de_la_reference} pour "
        "les poids PyTorch, 5 répétitions, toutes avec les mêmes fichiers de modèles. Chacune rejoue les 25 passages de "
        "test comme le flux de trois caméras qui livrent au même instant, de trois façons, toutes avec le rejeu fixé : "
        "le fil de chaque caméra décode l'image suivante une demi-période après la livraison. De la livraison de l'image "
        "au résultat, budget de 22,2 ms par image, une image par caméra toutes les 66,7 ms; chaque case donne la plus "
        "petite et la plus grande valeur des répétitions :\n\n"
        "| Traitement | Attente, médiane | Calcul, médiane | Total, médiane | Total, 95e centile | Images écartées par le "
        "tampon | Passages au verdict attendu | Selon la grille de l'étape 11 |\n"), texte[:900]
    assert [p95_attendu(DEPART, rang) for rang in (1, 5)] == [38.51, 38.55]
    assert [p95_attendu(PUBLIEE, rang) for rang in (1, 5)] == [42.53, 42.65]
    assert [p95_attendu(ADOPTE, rang) for rang in (1, 5)] == [11.51, 11.55]
    assert f"\n| {TITRES[DEPART]} | 0,2 ms | 38,0 ms | 38,5 ms | 38,5 ms | aucune | 125 sur 125 | suivi |\n" in texte
    assert (f"\n| {TITRES[PUBLIEE]} | 14,2 ms | 14,0 à 14,1 ms | 28,5 à 28,6 ms | 42,5 à 42,6 ms | aucune | 125 sur 125 "
            "| suivi |\n") in texte
    assert (f"\n| **{TITRES[ADOPTE]}** | 0,2 ms | 11,0 à 11,1 ms | 11,5 à 11,6 ms | **11,5 à 11,6 ms** | aucune | "
            "125 sur 125 | tenu |\n") in texte
    assert tuple(pages.TITRES_TRAITEMENT_ADOPTE) == tuple(TITRES.values())
    # ---- le contrôle : ce que l'inspection en direct d'imitation a écrit
    assert CALCUL_DU_CONTROLE == 11.2
    assert (" Le contrôle de la commande, `python scripts/inspecter_en_direct.py --copie-par-camera`, lancée une fois, le "
            "2026-12-26 10:00 : 25 pièces rendues pour 25 passages, 25 sur 25 au verdict attendu; 825 images traitées sur "
            "825 livrées, aucune écartée par un tampon; latence de 11,7 ms à la médiane et de 11,7 ms au 95e centile, "
            "pour un calcul de 11,2 ms à la médiane. Selon la grille : **tenu**.") in texte
    # ---- à côté, hors de la grille : les instants complets, le calcul, le recadrage et les livraisons
    assert (RECADRAGE[PUBLIEE], RECADRAGE[ADOPTE]) == (3.4, 0.9)
    assert (" À côté, hors de la grille, sur les images des instants complets, ceux dont les 3 caméras ont une image "
            "traitée : le total au 95e centile est de 38,5 ms pour le point de départ, de 42,5 à 42,6 ms pour la chaîne "
            "publiée avec Core ML et de 11,5 à 11,6 ms pour le traitement; le calcul d'une image, à la médiane, de 14,0 à "
            "14,1 ms avec la chaîne publiée puis de 11,0 à 11,1 ms avec le traitement; le recadrage, de 3,4 ms puis de "
            "0,9 ms. La lecture de l'étape ne se fait pas sur ces chiffres.") in texte
    assert " Le rejeu décode une image en 13,1 ms à la médiane avec la chaîne publiée, en 13,1 ms avec le traitement." in texte
    # ---- ce que les mesures publiées donnaient, relu dans leurs fichiers : rien n'en est réécrit
    depart = publie("supervised_all", "en_ligne.json")
    assert (depart["latence_ms"]["mediane"], depart["latence_ms"]["p95"]) == (45.3, 53.3)
    assert (" Ce que les mesures publiées donnaient, rappelé sans être réécrit. L'inspection en direct de l'étape 0 "
            "(PyTorch, par lots de 3 images au plus) : 45,3 ms à la médiane et 53,3 ms au 95e centile.") in texte
    e11 = publie("supervised_all", "flux_cameras", "synthese.json")["combinaisons"]
    assert [plage(e11[f"{nom}/simultanee"]["total"][chiffre]) for nom in ("pytorch_lots", "coreml_int8")
            for chiffre in ("mediane", "p95")] == ["43,8 à 44,3", "51,6 à 52,9", "31,4 à 31,5", "52,5 à 52,8"]
    assert (" À l'étape 11, avec le rejeu qui décodait l'image suivante pendant le calcul, mesurés un autre jour : 43,8 à "
            "44,3 ms à la médiane et 51,6 à 52,9 ms au 95e centile pour le point de départ, 31,4 à 31,5 ms et 52,5 à 52,8 "
            "ms pour la chaîne publiée avec Core ML.") in texte
    e20 = publie("supervised_all", "recadrage_fils", "synthese.json")["combinaisons"][f"{ADOPTE}/simultanee"]
    assert (plage(e20["total"]["mediane"]), plage(e20["total"]["p95"])) == ("12,4 à 12,7", "14,8 à 15,3")
    e21 = publie("traitement_dans_les_plis", "synthese.json")
    assert (len(e21["plis"]), plage(e21["ensemble"][ADOPTE]["total"]["p95"].values())) == (4, "14,9 à 15,3")
    assert " À l'étape 20, le traitement donnait 12,4 à 12,7 ms à la médiane et 14,8 à 15,3 ms au 95e centile." in texte
    assert " À l'étape 21, dans les 4 plis officiels, son 95e centile allait de 14,9 à 15,3 ms." in texte
    assert " Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près." in texte
    assert "Exécutions qui ont échoué" not in texte and "temps réel" not in texte
    # ---- la lecture, telle que la grille l'écrit
    assert texte.endswith(
        f"{GRILLE}**traitement adopté**. À chacune des 5 répétitions, le traitement ne perd aucune image, rend le verdict "
        "attendu pour chacun des 25 passages et garde le 95e centile du total (11,5 à 11,6 ms) dans le budget de 22,2 ms; "
        "ses 5 valeurs sont toutes sous celles du point de départ (38,5 ms) et sous celles de la chaîne publiée avec une "
        "seule copie (42,5 à 42,6 ms); et l'inspection en direct lancée avec lui rend une pièce par passage avec le "
        "verdict attendu, sans perdre d'image, pour une latence de 11,7 ms au 95e centile."), texte[-900:]
    # ---- le tableau du journal : la ligne des trois caméras donne le traitement; le point de départ reste celui de
    # l'étape 0, avec à côté ce qu'il donne avec le rejeu fixé
    publiee, resume_publie = ce_que_les_pages_publiees_disent(tmp_path)
    quoi, au_depart, aujourd_hui, etapes = [case.strip() for case in ligne_des_trois_cameras(mesures).strip("|").split(" | ")]
    quoi_publie, depart_publie, aujourd_hui_publie, etapes_publiees = [
        case.strip() for case in publiee.strip("|").split(" | ")]
    assert quoi == quoi_publie
    assert depart_publie.startswith("45,3 ms à la médiane et 53,3 ms au 95e centile sur Apple M4 Pro")
    assert au_depart == (f"{depart_publie}; avec le rejeu fixé à l'étape 22, 38,5 ms à la médiane et 38,5 ms au 95e "
                         "centile")
    assert aujourd_hui == (
        f"**budget tenu, attente comprise**, avec le traitement adopté à l'étape 22, sur {materiel} "
        ": Core ML INT8, une copie des deux modèles par caméra, l'étape 1 à 320 px, le recadrage sur plusieurs "
        "fils, 5 répétitions : 11,5 à 11,6 ms à la médiane et 11,5 à 11,6 ms au 95e centile; aucune image perdue. La "
        "chaîne publiée avec une seule copie, dans les mêmes répétitions : 28,5 à 28,6 ms à la médiane et 42,5 à 42,6 ms "
        "au 95e centile. L'inspection en direct lancée avec le traitement : 11,7 ms à la médiane et 11,7 ms au 95e "
        "centile")
    assert aujourd_hui_publie.startswith("**flux suivi, budget par image dépassé une fois l'attente comptée**")
    # la ligne ne cite plus l'étape 12, dont le traitement reprend la chaîne; l'étape 22 n'a sa section, et donc son
    # lien, qu'avec ses résultats
    assert "Avec l'étape 1 de la chaîne à 320 px à l'étape 12" in aujourd_hui_publie and "étape 12" not in aujourd_hui
    assert etapes_publiees == f"{pages._jo_etape(11)}, {pages._jo_etape(12)}"
    assert etapes == pages._jo_etape(11) + (f", {pages._jo_etape(22)}" if 22 in ETAPES_JOURNAL else "")
    # le reste du tableau ne change pas
    autres = [ligne for ligne in pages._jo_tableau(mesures).splitlines() if not ligne.startswith(TROIS_CAMERAS)]
    assert autres == [ligne for ligne in pages._jo_tableau(Mesures()).splitlines() if not ligne.startswith(TROIS_CAMERAS)]
    # ---- le résumé du README : une ligne de plus, après celle de l'inspection en direct, qui ne change pas
    resume, avant = pages.bloc_resume(mesures).splitlines(), resume_publie.splitlines()
    (rang,) = [rang for rang, ligne in enumerate(avant) if ligne.startswith("| Inspection en direct, 3 caméras")]
    assert resume[:rang + 1] == avant[:rang + 1] and resume[rang + 2:] == avant[rang + 1:]
    etape22 = f"[étape 22]({pages._traitement_adopte_lien(mesures)})" if 22 in ETAPES_JOURNAL else "étape 22"
    assert resume[rang + 1] == (
        f"| Inspection en direct avec le traitement adopté à l'{etape22} : Core ML INT8, une copie par caméra, sur "
        f"{materiel} | 825 images inspectées sur 825 livrées, latence médiane de bout en bout 12 ms, 12 ms au 95e "
        "centile; 25 sur 25 verdicts identiques au calcul hors ligne |")
    # ---- cette ligne est la seule chose que la lecture « adopté » ajoute au README hors de la section des étapes, et
    # elle reste courte : fixé ici, avant la mesure, pour que la longueur du README ne se décide pas après
    sans_cette_etape = Mesures(resultats=preparer(tmp_path / "sans_cette_etape"))
    hors_section = [avant + apres for avant, _, apres in (
        decouper_les_avancees(pages.remplir((RACINE / "README.md").read_text(), m)) for m in (sans_cette_etape, mesures))]
    publie_, adopte_ = (texte_.split("\n") for texte_ in hors_section)
    assert [ligne for ligne in adopte_ if ligne not in publie_] == [resume[rang + 1]] and len(adopte_) == len(publie_) + 1
    assert len(resume[rang + 1].split()) <= 60 and len(adopte_) <= 280


@pytest.mark.parametrize("imitation, du_controle, lecture, phrase", [
    # le budget dépassé à une partie des répétitions suffit
    ({"calcul": {ADOPTE: 21.74}}, {}, "non_adopte",
     "le 95e centile du total (22,2 à 22,3 ms) dépasse le budget de 22,2 ms à 4 sur 5 répétitions"),
    ({"verdicts": {(ADOPTE, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, {}, "non_adopte",
     "les passages ne reçoivent pas tous le verdict attendu à 1 sur 5 répétitions"),
    ({"ecartees": {(ADOPTE, 2): 3}}, {}, "non_adopte", "des images sont perdues à 1 sur 5 répétitions"),
    ({"calcul": {ADOPTE: 70.0}}, {}, "non_adopte",
     "le 95e centile du total (70,5 ms) dépasse la période d'une caméra (66,7 ms) à 5 sur 5 répétitions; le 95e centile "
     "du total (70,5 ms) dépasse le budget de 22,2 ms à 5 sur 5 répétitions; les 5 95e centiles du total (70,5 ms) ne "
     "sont pas tous sous les 5 du point de départ (38,5 ms) et de la chaîne publiée avec une seule copie (42,5 à 42,6 "
     "ms), lus à 0,1 ms"),
    # dans le budget, sans être sous l'une des références : la page donne les deux durées
    ({"calcul": {DEPART: 11.0}}, {}, "non_adopte",
     "les 5 95e centiles du total (11,5 à 11,6 ms) ne sont pas tous sous les 5 du point de départ (11,5 à 11,6 ms), lus "
     "à 0,1 ms"),
    ({"calcul": {PUBLIEE: 3.67}}, {}, "non_adopte",
     "les 5 95e centiles du total (11,5 à 11,6 ms) ne sont pas tous sous les 5 de la chaîne publiée avec une seule copie "
     "(11,5 à 11,7 ms), lus à 0,1 ms"),
    # les répétitions tiennent, la commande lancée avec le traitement non
    ({}, {"verdicts": {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}, "non_adopte",
     EN_DIRECT + "ne rend pas le verdict attendu pour chaque passage (24 sur 25)"),
    ({}, {"ecartees": 2}, "non_adopte", EN_DIRECT + "perd 2 images"),
    ({}, {"calcul": 22.0}, "non_adopte", EN_DIRECT + "dépasse le budget de 22,2 ms au 95e centile de sa latence (22,5 ms)"),
    ({"calcul": {ADOPTE: 23.0}}, {"calcul": 23.0}, "non_adopte",
     "le 95e centile du total (23,5 à 23,6 ms) dépasse le budget de 22,2 ms à 5 sur 5 répétitions; " + EN_DIRECT
     + "dépasse le budget de 22,2 ms au 95e centile de sa latence (23,5 ms)"),
    # une exécution qui manque, ou le contrôle qui n'est pas allé au bout : aucune autre lecture n'est donnée
    ({"echecs": {(ADOPTE, 3)}}, {}, "incomplete",
     "Le point de départ est mesuré à 5 sur 5 répétitions, la chaîne publiée avec Core ML à 5 sur 5, le traitement à 4 "
     "sur 5, et le contrôle de la commande est fait : la grille ne se lit pas"),
    ({"calcul": {ADOPTE: 70.0}}, {"code": 1}, "incomplete",
     "Le point de départ est mesuré à 5 sur 5 répétitions, la chaîne publiée avec Core ML à 5 sur 5, le traitement à 5 "
     "sur 5, et le contrôle de la commande n'est pas allé au bout : la grille ne se lit pas"),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocoles, lus, tmp_path, imitation, du_controle, lecture, phrase):
    assert lus["verdicts"]["coreml_int8_320"][PREMIER_PASSAGE_DEFECTUEUX] == "NOK"
    synthese, mesures = deposer(protocoles, lus, tmp_path, du_controle, **imitation)
    assert synthese["lecture"]["etape"] == lecture
    texte, fiche = pages.bloc_journal(mesures, "traitement_adopte"), pages.bloc_avancees(mesures, "etape22")
    libelle = pages.LIBELLES_TRAITEMENT_ADOPTE[lecture]
    assert set(pages.LIBELLES_TRAITEMENT_ADOPTE) == set(pages.AV_TRAITEMENT_ADOPTE) == LECTURES
    # « adopté » ne s'écrit que pour la lecture « adopté »
    assert [nom for nom, ecrit in pages.LIBELLES_TRAITEMENT_ADOPTE.items() if ecrit == "traitement adopté"] == ["adopte"]
    assert "**traitement adopté**" not in texte and "budget tenu, attente comprise" not in texte
    # ni le tableau du journal ni le résumé du README ne changent : la ligne des trois caméras reste celle de l'étape 11
    assert (ligne_des_trois_cameras(mesures), pages.bloc_resume(mesures)) == ce_que_les_pages_publiees_disent(tmp_path)
    assert pages._jo_traitement_adopte_ligne(mesures) is None and pages._resume_traitement_adopte(mesures) is None
    faits = pages._av_traitement_adopte(mesures)
    if lecture == "incomplete":
        assert texte.endswith(f"{GRILLE}**{libelle}**. {phrase}."), texte[-700:]
        # une lecture incomplète ne donne ni fiche ni figure : l'étape reste « à mesurer » dans le README
        assert faits is None and fiche.startswith(FICHE_A_MESURER)
        if "echecs" in imitation:
            assert (" Exécutions qui ont échoué, publiées avec leur échec : le traitement, une copie par caméra (1 "
                    "échec).") in texte
            # la répétition est publiée avec son échec : l'exécution qui manque ne compte pas dans les passages
            assert (f"\n| **{TITRES[ADOPTE]}** | 0,2 ms | 11,0 à 11,1 ms | 11,5 à 11,6 ms | **11,5 à 11,6 ms** | aucune "
                    "| 100 sur 100 | incomplète |\n") in texte
        else:
            # le traitement dépasse le budget, et la lecture ne le dit pas « non adopté » : elle ne se lit pas
            assert "**traitement non adopté**" not in texte and "| 70,5 ms | **70,5 ms** |" in texte
            assert (" Le contrôle de la commande n'est pas allé au bout : l'inspection en direct lancée avec le "
                    "traitement n'a pas écrit de rapport.") in texte
        return
    assert texte.endswith(f"{GRILLE}**{libelle}**. Il manque à la grille : {phrase}.{RESTE_PROPOSE}"), texte[-900:]
    assert (faits["etat"], faits["lecture"]) == (pages.CRITIQUE, "traitement non adopté")
    assert fiche.endswith(f"{GRILLE}**traitement non adopté**.")
    tenu = not du_controle
    assert faits["controle"]["etat"] == (pages.BON if tenu else pages.CRITIQUE)
    assert f"Selon la grille : **{'tenu' if tenu else 'non tenu'}**." in texte
    if (ADOPTE, 4) in imitation.get("verdicts", {}):
        # le passage dont le verdict change est compté, dans le tableau comme dans la fiche
        assert "| aucune | 124 sur 125 | non suivi |\n" in texte + "\n"
        assert "toutes répétitions comptées : 124 sur 125." in fiche
    if "ecartees" in imitation:
        assert "| 0 à 3 | 125 sur 125 | non suivi |" in texte and fiche.endswith(
            f" 3 images perdues dans les répétitions.{GRILLE}**traitement non adopté**.")
    if "verdicts" in du_controle:
        assert "25 pièces rendues pour 25 passages, 24 sur 25 au verdict attendu;" in texte
        assert "et 24 sur 25 verdicts attendus." in fiche
    if "ecartees" in du_controle:
        assert "825 images traitées sur 827 livrées, 2 écartées par un tampon;" in texte
        assert "et 25 sur 25 verdicts attendus, 2 images perdues." in fiche


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(protocoles, lus, tmp_path):
    from scripts import tracer_journal
    _, mesures = deposer(protocoles, lus, tmp_path)
    faits = json.loads(json.dumps(pages._av_traitement_adopte(mesures)))
    assert {cle: faits[cle] for cle in ("etat", "lecture", "repetitions", "budget", "passages", "memes_verdicts",
                                        "attendus", "perdues")} == {
        "etat": pages.BON, "lecture": "traitement adopté", "repetitions": 5, "budget": 22.2, "passages": 25,
        "memes_verdicts": 125, "attendus": 125, "perdues": 0}
    assert [(t["titre"], t["lu"], t["p95"]) for t in faits["traitements"]] == [
        (TITRES[nom], nom == ADOPTE, [p95_attendu(nom, rang) for rang in range(1, 6)]) for nom in (DEPART, PUBLIEE, ADOPTE)]
    assert faits["controle"] == {"mediane": 11.7, "p95": 11.7, "passages": 25, "memes_verdicts": 25, "perdues": 0,
                                 "etat": pages.BON}
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape22"](faits, theme).enregistrer(tmp_path, "etape22", theme)
        assert fichier.stat().st_size > 10_000
    assert pages.TITRES_AVANCEES[22] == "L'adoption du traitement" and 22 in pages.GRILLE_AVANT_LA_MESURE
    assert pages.FAITS_AVANCEES[22] is pages._av_traitement_adopte and pages.TEXTES_AVANCEES[22] is pages._av_texte_22
    assert set(tracer_journal.FIGURES) == {"bilan", *(f"etape{numero}" for numero in pages.FAITS_AVANCEES)}
    # la fiche : la phrase qui accompagne la figure, avec les mêmes faits
    assert pages._av_texte_22(faits) == (
        "**Mesuré**, 5 répétitions sur les 25 passages de test, les trois caméras livrant au même instant, avec le rejeu "
        "fixé, pour un budget de 22,2 ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. "
        "Le point de départ, PyTorch par lots : 38,5 ms, puis 38,5 ms. La chaîne publiée avec Core ML, une seule copie : "
        "42,5 à 42,6 ms, puis 28,5 à 28,6 ms. Le traitement, une copie par caméra : 11,5 à 11,6 ms, puis 11,5 à 11,6 ms. "
        "L'inspection en direct lancée avec le traitement : 11,7 ms, puis 11,7 ms, et 25 sur 25 verdicts attendus. "
        "Passages qui reçoivent le verdict attendu avec le traitement, toutes répétitions comptées : 125 sur 125. Aucune "
        "image perdue dans les répétitions.")
    # la figure d'une lecture « non adopté » se trace aussi, avec les faits de cette mesure
    autre = tmp_path / "autre"
    autre.mkdir()
    _, mesures = deposer(protocoles, lus, autre, {"calcul": 22.0}, ecartees={(ADOPTE, 2): 1})
    faits = json.loads(json.dumps(pages._av_traitement_adopte(mesures)))
    assert (faits["etat"], faits["controle"]["etat"], faits["perdues"]) == (pages.CRITIQUE, pages.CRITIQUE, 1)
    assert tracer_journal.FIGURES["etape22"](faits, "clair").enregistrer(autre, "etape22", "clair") == "etape22.png"


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, protocoles):
    mesure, etape5 = protocole["mesure"], protocoles[2]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    lisezmoi = (RACINE / "README.md").read_text()
    reproduire = (RACINE / "docs" / "reproduire.md").read_text()
    dossier = etape.dossier_des_mesures(protocole, etape5)
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    fiche = lisezmoi.split(TITRE)[1].split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    assert f"(../configs/{PROTOCOLE.name})" in journal and "<!-- debut:avancees etape22 -->" in fiche
    assert f"| `{mesure['commande']} relire` | Relit la mesure de l'adoption du traitement" in reproduire
    assert f"protocole de `configs/{PROTOCOLE.name}`" in reproduire
    assert f"`python {protocole['commande']['script']} {protocole['commande']['option']}`" in reproduire
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal traitement_adopte -->" in suite) == (not mesuree) == (22 not in ETAPES_JOURNAL)
    assert journal.count("<!-- debut:journal traitement_adopte -->") == 1
    assert "temps réel" not in suite and "temps réel" not in fiche
    # la fiche reste courte, comme les autres : ce qui est écrit à la main, titre compris
    assert len(BLOC.sub("", TITRE.removeprefix("### ") + fiche).split()) <= 110
    if mesuree:
        return
    assert "L'étape 22 est déclarée : l'adoption du traitement." in suite and A_MESURER in suite
    assert f"`{mesure['commande']} mesurer`" in suite
    assert FICHE_A_MESURER in fiche and "(docs/amelioration_continue.md#la-suite)" in fiche
    assert re.search(r"^\*Déclarée le (2\d|3[01]) décembre 2026\.\* \*\*La question\.\*\*", fiche.strip())
    # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
    assert not dossier.exists()
    # de ce qui manquait pour adopter le traitement, l'étape 21 a fait le premier point; le second est dans celle-ci
    assert ("Il reste proposé, sans être adopté : ce qui manquait du côté des plis est fait. La seconde est l'objet de "
            "l'étape 22, avec l'adoption elle-même; rien ne dit qu'elles suffisent sur une ligne.") in suite
    # ce qu'adopter veut dire, comme le protocole le fixe
    assert protocole["adoption"]["decision"] == "2026-12-25"
    assert ("L'étape 22 cherche si la décision d'adopter le traitement tient devant une mesure. Elle a été prise le 25 "
            "décembre 2026, après la lecture de l'étape 21.") in suite
    assert protocole["rejeu"]["decodage_apres_periodes"] == 0.5 and protocole["commande"]["option"] == "--copie-par-camera"
    assert ("D'abord, le rejeu des mesures est fixé : le fil de chaque caméra décode l'image suivante une demi-période "
            "après la livraison, comme aux étapes 19 à 21, et les deux références sont remesurées avec lui, dans les "
            "mêmes répétitions que le traitement. Ensuite, la commande d'inspection en direct reçoit une option, "
            "`--copie-par-camera`, qui lance le traitement; sans l'option, elle ne change pas. Enfin, si la grille le "
            "dit, le tableau et le résumé du README citent le traitement pour les trois caméras ensemble.") in suite
    depart, publiee, adopte = etape.traitements(protocole)
    assert (depart, publiee, adopte) == (DEPART, PUBLIEE, ADOPTE) and adopte == protocole["etape_20"]["traitement"]
    assert ("Le traitement lui-même est celui que les étapes 20 et 21 ont lu, pris tel quel : une copie des deux modèles "
            "par caméra dans trois processus, l'étape 1 à 320 px, le recadrage calculé sur plusieurs fils. Rien n'est "
            "exporté ni réentraîné.") in suite
    prevues = protocole["repetitions"]["nombre"]
    assert prevues == 5 and len(protocole["ordre"]["repetitions"]) == 5
    assert ("Cinq répétitions rejouent les 25 passages de test du découpage principal de trois façons, toutes avec le "
            "rejeu fixé : le point de départ, soit l'inspection en direct telle que l'étape 0 l'a publiée, avec PyTorch, "
            "par lots; la chaîne publiée avec Core ML, une seule copie des deux modèles à 640 px, une image à la fois; et "
            "le traitement.") in suite
    assert protocole["traitements"][DEPART]["lot_max"] == 3 and protocole["traitements"][PUBLIEE]["lot_max"] == 1
    assert [ordre[-1] for ordre in protocole["ordre"]["repetitions"][1:]] == [
        ordre[0] for ordre in protocole["ordre"]["repetitions"][:-1]]
    assert ("L'ordre de la première répétition a été tiré au sort une seule fois, et à chaque répétition suivante le "
            "traitement qui passait en premier passe en dernier. Puis vient le contrôle de la commande : une seule "
            "exécution de l'inspection en direct avec l'option et rien d'autre, sur les mêmes passages.") in suite
    # la grille : trois lectures, sans lecture intermédiaire
    assert LECTURES < set(protocole["lecture"]) and set(etape.LECTURES) == LECTURES
    assert ("La grille n'a que trois lectures. Adopté : à chacune des 5 répétitions, le traitement ne perd aucune image, "
            "rend le verdict attendu pour chaque passage et garde le 95e centile du total dans le budget; ses 5 valeurs "
            "sont toutes sous les 5 de chaque référence; et l'inspection en direct lancée avec lui rend une pièce par "
            "passage avec le verdict attendu, sans perdre d'image, dans le budget. Non adopté : tout le reste, et le "
            "journal écrit la condition qui manque. Incomplète : s'il manque une répétition, ou si le contrôle n'est pas "
            "allé au bout. Il n'y a pas de lecture intermédiaire : la décision a été prise sur un budget tenu, et un "
            "budget dépassé une seule fois la défait.") in suite
    assert ("Ce qui a été vérifié avant, sans rien chronométrer et sans rejouer aucun flux : les fichiers de modèles des "
            "étapes 10 et 12 sont encore sur la machine, avec l'empreinte que leurs fiches publient, et les images des 25 "
            "passages de test s'y lisent.") in suite
    assert ("ce qui n'a jamais été regardé, c'est le point de départ avec le rejeu fixé, et la commande d'inspection en "
            "direct lancée avec le traitement.") in suite
    # ce que la mesure ne dira pas, et ce que l'option refuse
    assert ("elle vaudra pour une machine, un jour, sans caméra branchée, et ne dira pas ce que la réception d'une image "
            "coûte sur une ligne") in suite
    refuse = protocole["commande"]["refuse"]
    assert {"--chaine 2", "--afficher", "--decoupage", "--etape1", "--etape2"} <= set(refuse)
    assert ("L'option refuse ce qui n'a pas été jugé avec le traitement : la version 2 de la chaîne, le poste "
            "d'inspection dans le navigateur, un autre découpage, d'autres modèles.") in suite
    # ce qui suivra chaque lecture
    assert ("Ce qui suivra : adopté, le traitement devient celui de l'inspection en direct avec Core ML, la ligne des "
            "trois caméras du tableau donne ses chiffres, et le rejeu fixé devient celui des mesures du flux; non "
            "adopté, il reste proposé, le tableau ne change pas, et l'option reste dans la commande, pour un traitement "
            "proposé. Dans tous les cas, le point de départ ne bouge pas, les mesures des étapes 5 et 10 à 21 ne sont "
            "pas réécrites, et la commande lancée sans option, les séquences publiées et l'évaluation hors ligne "
            "restent celles de la chaîne à 640 px.") in suite
    # la fiche du README : la question du protocole, et ce qui n'a jamais été mesuré
    assert ("**La question.** Avec le rejeu des mesures fixé et les références remesurées avec lui, le traitement tient-il "
            "le budget sans changer un verdict ni perdre une image, plus tôt que les deux références? Et l'inspection en "
            "direct, lancée avec lui?") in fiche
    assert ("**La décision.** À venir : protocole et commande précèdent la mesure. Les étapes 20 et 21 annoncent la "
            "lecture du traitement; le point de départ avec ce rejeu et l'inspection en direct lancée avec le traitement "
            "n'ont jamais été mesurés.") in fiche


# ====================================================================== la mesure publiée

import hashlib  # noqa: E402


def mesure_publiee(protocoles):
    """(dossier des mesures publiées de l'étape, sa synthèse), ou un saut tant que l'étape n'est pas mesurée."""
    protocole_, _, etape5, _ = protocoles
    dossier = etape.dossier_des_mesures(protocole_, etape5)
    publiee = dossier / protocole_["mesure"]["synthese"]
    if not publiee.exists():
        pytest.skip("étape 22 pas encore mesurée")
    return dossier, json.loads(publiee.read_text())


def test_les_mesures_publiees_de_l_etape_se_relisent(protocoles, lus):
    protocole_, etape11_, etape5, _ = protocoles
    dossier, publiee = mesure_publiee(protocoles)
    mesure, du_controle, prevues = protocole_["mesure"], protocole_["commande"], protocole_["repetitions"]["nombre"]
    numeros = range(1, prevues + 1)
    # rien n'a été mis de côté : ni répétition interrompue, ni contrôle refait
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        [f"repetition_{n}.json" for n in numeros] + [f"detail_{n}.json.gz" for n in numeros]
        + [mesure["synthese"], du_controle["rapport"], du_controle["detail"]])
    fusion = etape.protocole_du_flux(protocole_, etape11_)
    budget, periode, decimales = flux.budget_ms(etape5), flux.periode_ms(fusion), flux.decimales_de_la_grille(fusion)
    publies = flux.rapports_publies(fusion, etape5)
    assert [rapport["numero"] for rapport, _ in publies] == list(numeros)
    codes = set()
    for rapport, detail in publies:
        ecarts, _ = flux.ecarts_avec_le_detail(rapport, detail, lus["verdicts"], budget, periode, decimales)
        assert ecarts == [], rapport["numero"]
        assert rapport["complete"] and "limite_passages" not in rapport and not rapport["meta"]["code"]["modifie"]
        assert rapport["ordre"] == protocole_["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        assert rapport["meta"]["commande"] == f"{mesure['commande']} mesurer"
        codes.add(rapport["meta"]["code"]["commit"])
        # chaque exécution charge les fichiers que les fiches des étapes 10 et 12 publient
        assert rapport["modeles"] == {moteur: {e: modele["sha256"] for e, modele in lus["fiche"]["modeles"][moteur].items()}
                                      for moteur in MOTEUR.values()}
        assert [f"{execution['traitement']}/{execution['arrivee']}" for execution in rapport["executions"]] \
            == rapport["ordre"]
        for execution, publie_ in zip(rapport["executions"], detail["executions"], strict=True):
            reglage = fusion["traitements"][execution["traitement"]]
            assert "echec" not in execution and publie_["traitement"] == execution["traitement"]
            assert execution["moteur"] == reglage["moteur"] == MOTEUR[execution["traitement"]]
            assert execution["seuil"] == lus["seuils"][reglage["moteur"]]
            assert execution.get("copies") == ({"nombre": etape11_["flux"]["cameras"], "dans": reglage["copies"]}
                                               if "copies" in reglage else None)
            assert execution["decodage_apres_periodes"] == protocole_["rejeu"]["decodage_apres_periodes"]
            assert execution["pieces"]["passages"] == fusion["flux"]["passages"]
            assert len(publie_["images"]) == execution["images"]["traitees"]
            # les parts et les livraisons sont relevées pour les deux exécutions Core ML, pas pour le point de départ
            assert ("parts" in publie_) == ("livraisons" in publie_) == (execution["traitement"] != DEPART)
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *fusion["etat_de_la_machine"]["releves"]}
        assert "/Users/" not in json.dumps(rapport)
    assert len(codes) == 1                               # toute la mesure avec le même code publié
    # le contrôle : la commande lancée avec la seule option, et ses chiffres se recalculent à partir de son détail
    controle, detail = etape.lire_le_controle(protocole_, etape5)
    reglage = fusion["traitements"][ADOPTE]
    moteur = reglage["moteur"]
    ecarts, verifies = etape.ecarts_du_controle(protocole_, etape5, etape11_, controle, detail, lus["verdicts"][moteur],
                                                reglage, lus["fiche"]["modeles"][moteur], lus["seuils"][moteur])
    assert ecarts == [] and verifies and "/Users/" not in json.dumps(controle)
    assert "limite_passages" not in controle and controle["passages_rejoues"] == fusion["flux"]["passages"]
    # la synthèse publiée est celle que la relecture refait, sans rien mesurer
    attendue = etape.synthese(protocole_, etape5, etape11_, [rapport for rapport, _ in publies],
                              [detail_ for _, detail_ in publies], controle,
                              etape.lire_les_mesures_publiees(protocole_, etape5))
    assert publiee == attendue


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocoles, lus):
    """« Planifier », « Réaliser », « Agir », « La suite » et la fiche du README sont écrits à la main, sans durée
    mesurée : chaque constat qu'ils donnent se relit ici dans la synthèse, les rapports et le détail publiés."""
    import statistics
    from collections import Counter

    protocole_, etape11_, etape5, _ = protocoles
    dossier, s = mesure_publiee(protocoles)
    mesure = protocole_["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count('<a id="{0}" name="{0}"></a>'.format(ETAPES_JOURNAL[22])) == 1
    section = journal.split(TITRE)[1].split("\n## ")[0].split('\n<a id="')[0]
    planifier = section.split("**Planifier.**")[1].split("**Réaliser.**")[0]
    realiser = section.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = section.split("<!-- debut:journal traitement_adopte -->")[1].split("<!-- fin:journal -->")[0]
    agir = section.split("**Agir.**")[1].split("\nCommits : ")[0]
    commits = section.split("\nCommits : ")[1].split(". Détail")[0]
    suite = journal[journal.index("## La suite"):]
    recit = suite.split("\n\n")[1]
    lisezmoi = (RACINE / "README.md").read_text()
    fiche = lisezmoi.split(TITRE)[1].split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    question, decision = fiche.split("**La question.**")[1].split("<!--")[0], fiche.split("**La décision.**")[1]
    regles = a_plat(PROTOCOLE.read_text())
    prevues, budget, periode = s["repetitions_prevues"], s["budget_ms_par_image"], s["periode_ms"]
    assert (prevues, s["repetitions_mesurees"], s["passages"]) == (5, 5, 25)
    arrivee = s["lecture"]["arrivee"]
    depart, publiee, adopte = (s["combinaisons"][f"{traitement}/{arrivee}"] for traitement in (DEPART, PUBLIEE, ADOPTE))
    fusion = etape.protocole_du_flux(protocole_, etape11_)
    publies = flux.rapports_publies(fusion, etape5)
    controle, detail_du_controle = etape.lire_le_controle(protocole_, etape5)

    def chacune(condition, *series):
        return all(condition(*valeurs) for valeurs in zip(*series, strict=True))

    def executions(traitement):
        """(numéro, exécution du rapport, exécution du détail) pour chaque exécution publiée d'un traitement."""
        for rapport, detail in publies:
            for execution, publie_ in zip(rapport["executions"], detail["executions"], strict=True):
                if execution["traitement"] == traitement:
                    yield rapport["numero"], execution, publie_

    def premiers_instants(publie_):                 # le compteur des instants saute pendant la pause entre deux passages
        instants = sorted({image[0] for image in publie_["images"]})
        return {instants[0], *(b for a, b in zip(instants, instants[1:]) if b - a > 1)}

    def par_rang(publie_):
        """{rang de service: [images]} aux instants complets, de la première image servie à la troisième."""
        instants, rangs = {}, {1: [], 2: [], 3: []}
        for image in publie_["images"]:
            instants.setdefault(image[0], []).append(image)
        for images in instants.values():
            if len(images) == 3:
                for rang, image in enumerate(sorted(images, key=lambda image: image[4]), 1):
                    rangs[rang].append(image)
        return rangs

    def mediane(images, colonne):
        return statistics.median(image[colonne] for image in images)

    # ---- aucune durée mesurée n'est écrite à la main
    assert not re.search(r"\d\s*ms\b", planifier + realiser + agir + question + decision + recit)
    # ---- la lecture, telle quelle : adopté, sans condition qui manque
    assert s["lecture"]["etape"] == "adopte" and s["lecture"]["manque"] == [] and s["lecture"]["commande"] is True
    assert s["lecture"]["plus_court"] == {DEPART: True, PUBLIEE: True}
    assert agir.strip().startswith("Adopté.")
    libelle = "**traitement adopté**"
    assert libelle in verifier and libelle in fiche
    assert adopte["conditions"] == dict.fromkeys(flux.CONDITIONS, prevues)
    for copie in (depart, publiee, adopte):
        assert copie["memes_verdicts"] == [s["passages"]] * prevues and (copie["echecs"], copie["mesurees"]) == (0, prevues)
        assert copie["images"]["ecartees_tampon_plein"] == copie["images"]["livrees_en_retard"] == [0] * prevues
        assert copie["images"]["traitees"] == copie["images"]["livrees"]
    assert all(6.5 < budget - p95 < 7.5 for p95 in adopte["total"]["p95"])
    assert max(adopte["total"]["p95"]) < min(min(depart["total"]["p95"]), min(publiee["total"]["p95"]))
    assert ("À chacune des 5 répétitions, le traitement ne perd aucune image, rend le verdict attendu pour chacun des 25 "
            "passages et garde le 95e centile du total dans le budget, sept millisecondes environ dessous; ses 5 valeurs "
            "sont toutes sous les 5 du point de départ et sous les 5 de la chaîne publiée avec une seule copie") in agir
    du_controle = s["controle"]
    assert du_controle["tenu"] and set(du_controle["conditions"].values()) == {True}
    assert (du_controle["pieces"], du_controle["memes_verdicts"]) == (s["passages"], s["passages"])
    assert du_controle["images"]["ecartees_tampon_plein"] == 0 and du_controle["latence_ms"]["p95"] < budget
    assert du_controle["commande"] == f"python {protocole_['commande']['script']} {protocole_['commande']['option']}"
    assert ("l'inspection en direct, lancée avec lui comme un lecteur la lancerait, rend une pièce par passage avec le "
            "verdict attendu, sans perdre d'image, dans le budget") in agir
    assert protocole_["adoption"]["decision"] == "2026-12-25"
    assert "la décision prise après l'étape 21 tient devant la mesure" in agir
    # ---- le traitement donne ici ce que l'étape 20 a publié sur les mêmes passages
    e20 = protocole_["etape_20"]
    s20 = publie(etape5["mesure"]["decoupage"], *s["etape_20"]["fichier"].split("/"))["combinaisons"][f"{ADOPTE}/{arrivee}"]
    assert s["etape_20"]["traitement"] == e20["traitement"] == ADOPTE
    for chiffre in ("mediane", "p95"):
        assert s["etape_20"]["total"][chiffre] == {"min": min(s20["total"][chiffre]), "max": max(s20["total"][chiffre])}
        assert all(abs(ici - alors) < 1.0 for ici in adopte["total"][chiffre] for alors in s20["total"][chiffre])
    assert ("Le traitement donne ici ce que l'étape 20 lisait sur les mêmes passages : à chaque répétition, la médiane et "
            "le 95e centile du total sont à moins d'une milliseconde de ceux qu'elle a publiés") in agir
    # ---- les deux références suivent le flux sans tenir le budget, avec le même rejeu
    assert s["lecture"]["selon_la_grille_de_l_etape_11"] == {DEPART: "suivi", PUBLIEE: "suivi", ADOPTE: "tenu"}
    for reference in (depart, publiee):
        assert reference["conditions"] == {**dict.fromkeys(flux.CONDITIONS, prevues), "budget_par_image": 0}
        assert min(reference["total"]["p95"]) > 2 * budget and max(reference["total"]["p95"]) < periode
    assert "Ce n'est pas le rejeu qui fait tenir le budget." in agir
    assert ("Mesurées avec le même rejeu, dans les mêmes répétitions, les deux références suivent le flux sans tenir le "
            "budget : le 95e centile de chacune dépasse le double du budget à chaque répétition") in agir
    # ---- ce que le rejeu fixé change aux références, à côté de l'étape 11, sans règle
    e11 = etape11_["mesure"]
    s11 = publie(etape5["mesure"]["decoupage"], e11["dossier"], e11["synthese"])["combinaisons"]
    for traitement, reference in ((DEPART, depart), (PUBLIEE, publiee)):
        alors = s11[f"{s['etape_11'][traitement]['traitement']}/{arrivee}"]
        assert s["etape_11"][traitement]["repetitions"] == alors["mesurees"] == 5
        for chiffre in ("mediane", "p95"):
            assert max(reference["total"][chiffre]) < min(alors["total"][chiffre])
    assert "leurs chiffres de cette étape à côté de ceux de l'étape 11, mesurés un autre jour, sans règle" in regles
    assert ("Ce que le rejeu fixé leur change se lit à côté, sans règle : à la médiane comme au 95e centile, les 5 valeurs "
            "de chacune sont sous les 5 que l'étape 11 a publiées, un autre jour, avec le rejeu qui décodait pendant le "
            "calcul") in agir
    assert ("avec les deux références, le décodage de l'image suivante tombe encore pendant la fin du calcul, ce qui les "
            "allonge un peu") in regles
    decalage = protocole_["rejeu"]["decodage_apres_periodes"] * periode
    for numero, execution, publie_ in executions(DEPART):
        assert mediane(publie_["images"], 4) > decalage, numero
    for numero, execution, publie_ in executions(PUBLIEE):
        rangs = par_rang(publie_)
        assert mediane(rangs[2], 4) < decalage < mediane(rangs[3], 4), numero
    assert ("Avec elles, comme le protocole l'écrivait, le décodage de l'image suivante tombe encore pendant la fin du "
            "calcul : les lots du point de départ et la troisième image servie de la chaîne publiée sortent après la "
            "demi-période") in agir
    assert "Les mesures de l'étape 11 ne sont pas réécrites." in agir
    # ---- où l'écart se loge : les lots du point de départ, l'attente avec une seule copie, puis le calcul
    assert fusion["traitements"][DEPART]["lot_max"] == 3 and all(39 < calcul < 41 for calcul in depart["calcul"]["mediane"])
    assert max(depart["images_sous_le_budget"]) <= 3
    assert ("Le point de départ traite par lots de trois images au plus : le calcul d'un lot prend quarante millisecondes "
            "environ à la médiane, et presque aucune image ne sort dans le budget, trois au plus par exécution") in agir
    assert fusion["traitements"][PUBLIEE]["lot_max"] == 1 and "copies" not in fusion["traitements"][PUBLIEE]
    assert max(publiee["total_par_rang_de_service"]["1"]) < budget
    assert chacune(lambda premiere, troisieme: 2.85 < troisieme / premiere < 3.05,
                   publiee["total_par_rang_de_service"]["1"], publiee["total_par_rang_de_service"]["3"])
    assert chacune(lambda sous, traitees: 1 - sous / traitees > 0.6, publiee["images_sous_le_budget"],
                   publiee["images"]["traitees"])
    for numero, execution, publie_ in executions(PUBLIEE):
        rangs, calcul = par_rang(publie_), mediane(publie_["images"], 3)
        assert mediane(rangs[1], 2) < 0.25 and abs(mediane(rangs[3], 2) - 2 * calcul) < 1.5, numero
    assert ("La chaîne publiée avec Core ML traite une image à la fois, et la première servie d'un instant sort dans le "
            "budget; mais avec une seule copie les trois images d'un instant passent l'une après l'autre : la troisième "
            "servie attend deux calculs, son total est trois fois environ celui de la première, et plus de six images "
            "sur dix sortent hors du budget") in agir
    assert max(adopte["file"]["p95"]) < 0.25
    assert chacune(lambda premiere, troisieme: troisieme - premiere < 2.0,
                   adopte["total_par_rang_de_service"]["1"], adopte["total_par_rang_de_service"]["3"])
    assert ("Avec une copie par caméra, l'attente disparaît presque : au 95e centile, elle reste sous un quart de "
            "milliseconde, et les trois images d'un instant sortent à moins de deux millisecondes l'une de "
            "l'autre") in agir
    assert chacune(lambda avant, apres: 2.5 < avant - apres < 3.5, publiee["calcul"]["mediane"], adopte["calcul"]["mediane"])
    assert chacune(lambda avant, apres: 2.3 < avant - apres < 2.5, publiee["parts"]["recadrage"],
                   adopte["parts"]["recadrage"])
    assert ("Le calcul d'une image, lui, perd trois millisecondes environ à la médiane face à la chaîne publiée avec Core "
            "ML; aux instants complets, le recadrage en rend près de deux et demie") in agir
    a, b = fusion["traitements"][PUBLIEE], fusion["traitements"][ADOPTE]
    assert {cle for cle in a.keys() | b.keys() if a.get(cle) != b.get(cle)} == {"moteur", "chaine", "copies", "recadrage",
                                                                               "parts"}
    assert (b["chaine"], b["copies"], b["recadrage"]) == (protocole_["commande"]["chaine"], "processus", "fils")
    assert ("La mesure dit ce que donne la somme des trois changements, les copies, la taille de l'étape 1 et les fils du "
            "recadrage, pas ce qui revient à chacun : les étapes 17, 18 et 20 les ont ajoutés un à un") in agir
    # ---- ce qui ne passe pas sous le budget : le total le plus long, les premières images d'un passage
    assert min(adopte["total"]["max"]) > budget
    assert "Le total le plus long d'une exécution du traitement dépasse le budget à chaque répétition" in agir
    for numero, execution, publie_ in executions(ADOPTE):
        premiers, tailles = premiers_instants(publie_), Counter(image[0] for image in publie_["images"])
        assert len(premiers) == s["passages"]
        hors = [image for image in publie_["images"] if image[4] > budget]
        assert len(hors) == execution["images"]["traitees"] - execution["images_sous_le_budget"] <= 30
        assert sum(image[0] in premiers for image in hors) > 0.8 * len(hors), numero
        premieres = [image for image in publie_["images"] if image[0] in premiers]
        assert sum(tailles[image[0]] < 3 for image in premieres) > 0.85 * len(premieres), numero
    assert ("Les images qui sortent hors du budget sont peu nombreuses, trente au plus par exécution, et plus de huit sur "
            "dix sont au premier instant d'un passage, après la pause pendant laquelle le rejeu ne livre rien, comme aux "
            "étapes 19 à 21") in agir
    assert min(adopte["instants"]["incomplets"]["total"]["p95"]) > budget
    assert ("Les instants incomplets, qui comptent presque toutes ces premières images, gardent un 95e centile "
            "au-dessus du budget; il tient à peu d'images, et la grille ne le lit pas") in agir
    assert "La mesure ne dit pas pourquoi la première image d'un passage est plus lente" in agir
    # ---- le contrôle : ce que le banc donne, une seule fois, avec les verdicts que les chaînes rendent hors ligne
    for chiffre in ("mediane", "p95"):
        assert all(abs(du_controle["latence_ms"][chiffre] - valeur) < 0.5 for valeur in adopte["total"][chiffre])
    assert protocole_["commande"]["executions"] == 1 and "Le contrôle est une seule exécution." in regles
    assert ("L'inspection en direct lancée avec l'option donne ce que le banc donne : sa latence, à la médiane comme au "
            "95e centile, est à moins d'une demi-milliseconde de celle des 5 répétitions du traitement. C'est une seule "
            "exécution : elle dit que la commande lance bien le traitement mesuré, pas davantage") in agir
    hors_ligne = [lus["verdicts"][MOTEUR[traitement]] for traitement in (DEPART, PUBLIEE, ADOPTE)]
    assert hors_ligne[0] == hors_ligne[1] == hors_ligne[2] and len(hors_ligne[2]) == s["passages"]
    assert controle["accord_hors_ligne"] == {"pieces_comparees": s["passages"], "memes_verdicts": s["passages"],
                                             "differences": []}
    en_direct = publie(etape5["mesure"]["decoupage"], s["etape_0"]["fichier"])
    assert controle["matrice_confusion"] == en_direct["matrice_confusion"]
    a_tort, rejetees = controle["matrice_confusion"]["NOK"]["OK"], controle["matrice_confusion"]["OK"]["NOK"]
    assert a_tort > 1 and rejetees == 1
    assert ("Ses verdicts sont ceux que la chaîne rend hors ligne, passage par passage, et ce sont ceux des deux "
            "références. Adopter ce traitement ne change donc rien à ce que la chaîne voit : les pièces défectueuses "
            "qu'elle accepte à tort et le passage conforme qu'elle rejette restent les mêmes; seul le moment où le "
            "résultat sort change") in agir
    # ---- ce que le rejeu relève en livrant : les caméras livrent ensemble, pas tout à fait de la même façon
    assert protocole_["livraisons"]["regle"].startswith("aucune : si les caméras ne livrent pas ensemble")
    assert ("Les caméras livrent ensemble avec les trois exécutions : aucune image n'est livrée avec plus d'une "
            "demi-période de retard") in agir
    livre = lambda duree, chiffre: (publiee["livraisons"][duree][chiffre], adopte["livraisons"][duree][chiffre])  # noqa: E731
    assert all(avec_une_copie - avec_le_traitement > 2.0 for avec_une_copie in livre("retard", "p95")[0]
               for avec_le_traitement in livre("retard", "p95")[1])
    assert chacune(lambda avec_une_copie, avec_le_traitement: avec_une_copie > avec_le_traitement, *livre("ecart", "p95"))
    assert chacune(lambda avec_une_copie, avec_le_traitement: avec_une_copie > avec_le_traitement,
                   *livre("ecart", "mediane"))
    assert chacune(lambda avec_une_copie, avec_le_traitement: avec_le_traitement - avec_une_copie > 2.0,
                   *livre("decodage", "mediane"))
    assert "livraisons" not in depart
    assert ("Les livraisons ne sont pourtant pas les mêmes d'une exécution Core ML à l'autre, comme à l'étape 21. Avec la "
            "chaîne publiée, le retard d'une livraison sur l'instant prévu est plus long de plus de deux millisecondes au "
            "95e centile, et les trois livraisons d'un instant s'étalent davantage; avec le traitement, c'est le "
            "décodage d'une image qui prend plus de deux millisecondes de plus à la médiane. Le total part de la "
            "livraison, et aucun de ces écarts n'y entre. La mesure ne dit pas d'où ils viennent.") in agir
    # ---- ce qui suit la mesure, comme le protocole le fixait
    assert ("« Adopté » : le traitement est celui de l'inspection en direct avec Core ML. Dans le tableau du journal, la "
            "ligne des trois caméras ensemble donne ses chiffres de cette étape dans la colonne « Aujourd'hui », et à "
            "côté du point de départ, qui reste celui de l'étape 0, ce que le point de départ donne avec le rejeu fixé. "
            "Le résumé du README cite le traitement à la ligne de l'inspection en direct. Le rejeu fixé est celui des "
            "mesures du flux à partir de cette étape.") in regles
    assert "Ce qui suit, comme le protocole le fixait." in agir
    assert ("Le traitement, une copie des deux modèles par caméra dans trois processus, l'étape 1 à 320 px et le recadrage "
            "calculé sur plusieurs fils, est celui de l'inspection en direct avec Core ML : la commande le lance avec "
            f"`{protocole_['commande']['option']}`") in agir
    assert ("Dans le tableau du journal, la ligne des trois caméras ensemble donne ses chiffres de cette étape dans la "
            "colonne « Aujourd'hui » et, à côté du point de départ, qui reste celui de l'étape 0, ce que le point de "
            "départ donne avec le rejeu fixé.") in agir
    assert ("Le résumé du README le cite à la ligne de l'inspection en direct. Le rejeu qui décode une demi-période "
            "après la livraison est celui des mesures du flux à partir de cette étape.") in agir
    ligne = next(ligne for ligne in journal.splitlines() if ligne.startswith(TROIS_CAMERAS))
    cases = [case.strip() for case in ligne.strip("|").split("|")]
    assert cases[2].startswith("**budget tenu, attente comprise**, avec le traitement adopté à l'étape 22")
    assert f"avec le rejeu fixé à l'étape 22, {plage(depart['total']['mediane'])} ms à la médiane" in cases[1]
    assert f"{plage(adopte['total']['p95'])} ms au 95e centile" in cases[2] and f"(#{ETAPES_JOURNAL[22]})" in cases[3]
    # la phrase que l'étape 12 ajoutait à cette ligne n'y est plus : elle reste à la ligne de la cadence
    cadence = next(ligne for ligne in journal.splitlines() if ligne.startswith("| Cadence"))
    assert "à 320 px à l'étape 12" not in ligne and "à 320 px à l'étape 12" in cadence
    assert ("La phrase que l'étape 12 avait ajoutée à cette ligne, pour l'étape 1 à 320 px avec une seule copie, la "
            "quitte : sa mesure reste dans sa section et à la ligne de la cadence.") in agir
    resume, _, _ = decouper_les_avancees(lisezmoi)
    assert resume.count("| Inspection en direct avec le traitement adopté à l'[étape 22]") == 1
    assert ("la commande lancée sans option, ses fichiers, les séquences publiées, l'évaluation hors ligne, les plis, les "
            "ablations et le cycle MLOps ne changent pas : ils restent ceux de la chaîne à 640 px avec les poids "
            "publiés") in regles
    assert ("Ce qui ne change pas : la commande lancée sans option, ses fichiers, les séquences publiées, l'évaluation "
            "hors ligne, les plis, les ablations et le cycle MLOps restent ceux de la chaîne à 640 px avec les poids "
            "publiés, et les mesures des étapes 5 et 10 à 21 ne sont pas réécrites") in agir
    assert "les traitements des étapes 15 à 19. Leurs mesures restent publiées." in regles
    assert ("L'export de l'étape 16, où chaque image traverse le réseau à son tour, n'a pas été rejoué ici : il n'est pas "
            "adopté.") in agir
    # ---- la fiche du README : la question du protocole, la décision, et ce qui ne change pas
    assert ("Avec le rejeu des mesures fixé et les références remesurées avec lui, le traitement tient-il le budget sans "
            "changer un verdict ni perdre une image, plus tôt que les deux références? Et l'inspection en direct, lancée "
            "avec lui?") in question
    assert fiche.strip().startswith("*26 décembre 2026.* **La question.**") and "Déclarée" not in fiche
    assert ("Oui : adopté. Verdicts attendus, aucune image perdue, budget tenu à chaque répétition, là où les deux "
            "références, mesurées avec le même rejeu, dépassent le double du budget; l'inspection en direct lancée avec "
            "lui aussi. Ce que la chaîne accepte ou rejette ne change pas, et aucune caméra n'est branchée.") in decision
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[22]})" in decision and "#la-suite" not in fiche
    # ---- ce que l'étape ne dit pas est dit, et la chaîne n'est dite temps réel nulle part
    assert ("ce que la réception d'une image coûte au poste sur une ligne, puisqu'aucune caméra n'est branchée et que le "
            "total part de la livraison par un fil qui relit un enregistrement, sans l'exposition du capteur, le "
            "transfert ni le décodage") in agir
    assert "Ce que plusieurs fils et trois processus donnent dépend des cœurs libres" in regles
    assert ("si le budget tient sur un poste dont les cœurs sont pris par autre chose, ce que plusieurs fils et trois "
            "processus donnent dépendant des cœurs libres") in agir
    assert ("Le traitement demande un Mac à puce Apple et l'environnement à part de l'étape 5 : il ne tourne ni sur le GPU "
            "NVIDIA ni dans l'intégration continue.") in regles
    assert ("si le traitement tient ailleurs, puisqu'il demande un Mac à puce Apple et l'environnement à part de l'étape "
            "5, et ne tourne ni sur le GPU NVIDIA ni dans l'intégration continue") in agir
    assert {"--chaine 2", "--afficher"} <= set(protocole_["commande"]["refuse"])
    assert ("Le poste d'inspection dans le navigateur et la version 2 de la chaîne ne sont pas branchés sur le "
            "traitement, et l'option les refuse.") in agir
    assert ("Les 25 passages de test sont ceux qui ont servi à remarquer chaque pièce du traitement; ce que d'autres "
            "modèles en font est à l'étape 21.") in regles
    assert ("Les 25 passages de test sont ceux qui ont servi à remarquer chaque pièce du traitement; ce que d'autres "
            "modèles en font est à l'étape 21.") in agir
    assert ("Avec 5 répétitions, un écart plus petit que la dispersion d'une répétition à l'autre ne se verrait pas, et "
            "les trois traitements sont comparés dans les mêmes répétitions, pas dans la même exécution.") in agir
    assert "Elle vaut pour cette machine, ce jour-là, dans son état ordinaire." in regles
    assert ("« Adopté » veut dire que la grille fixée d'avance est remplie ici, sur cette machine, ce jour-là, dans son "
            "état ordinaire : pas que le budget tiendra sur une ligne.") in agir
    assert agir.count("temps réel") == 1 and agir.strip().endswith("La chaîne n'est pas présentée comme temps réel.")
    assert "temps réel" not in planifier + realiser + verifier + suite + fiche
    # ---- « Planifier » : ce que le protocole fixait, au passé
    assert ("L'étape 21 laissait écrit ce qui manquait pour adopter le traitement proposé : une étape à elle") in planifier
    assert "La décision de l'adopter a été prise le 25 décembre 2026" in planifier
    assert f"(../configs/{PROTOCOLE.name})" in planifier and "Aucune règle ne se lit sur ces chiffres" in planifier
    # ---- « Réaliser » : l'ordre écrit, aucune exécution interrompue ni en échec, le commit noté par les rapports
    rapports = [rapport for rapport, _ in publies]
    assert [rapport["ordre"] for rapport in rapports] == protocole_["ordre"]["repetitions"]
    assert sum(len(rapport["executions"]) for rapport in rapports) == 3 * prevues
    assert all(rapport["complete"] and not rapport["meta"]["code"]["modifie"] for rapport in rapports)
    dates = [rapport["meta"]["date"] for rapport in rapports]
    assert dates == sorted(dates) and all(rapport["meta"]["fin"] <= controle["date"] for rapport in rapports)
    code = {rapport["meta"]["code"]["commit"] for rapport in rapports}
    assert len(code) == 1 and f"code [`{code.pop()[:7]}`]" in commits and "protocole [`" in commits
    assert "chaque rapport note le commit du code, celui de la commande publiée, sans modification" in realiser
    assert ("Chaque exécution a tourné dans un processus à elle, dans l'ordre écrit dans le protocole; après la cinquième "
            "répétition, la commande a lancé l'inspection en direct avec l'option et rien d'autre, une seule "
            "fois.") in realiser
    assert ("Aucune répétition n'a été interrompue ni refaite, aucune exécution n'a échoué, et le contrôle est allé au "
            "bout à son seul lancement.") in realiser
    assert f"`{mesure['commande']} relire`" in realiser
    assert ("Un essai court (`--limite`) est permis avant, pour vérifier que la commande tourne : il s'écrit hors des "
            "mesures publiées.") in regles
    assert ("Un essai court de la commande, permis par le protocole, a tourné une fois, avant la publication des "
            "commits, sur deux passages : les trois exécutions, puis l'inspection en direct avec l'option. Écrit hors "
            "des mesures publiées, aucune lecture n'en est tirée.") in realiser
    assert not list(dossier.glob("*essai*")) and not list(dossier.glob("*interrompu*"))
    assert ("L'inspection en direct reçoit l'option `--copie-par-camera`, qui lance le traitement et écrit ses mesures "
            "dans le dossier de cette étape; sans l'option, elle reste celle de l'étape 0.") in realiser
    assert all("decodage_apres_periodes" in execution for _, execution, _ in executions(DEPART))
    assert ("Le banc de l'étape 11 écrit le décalage du décodage dans le rapport d'une exécution aussi quand elle ne "
            "relève pas ses parts, ce qui est le cas du point de départ, par lots.") in realiser
    assert "Rien n'a été exporté ni réentraîné" in realiser
    assert "Aucun modèle n'a été chargé et aucune durée n'a été relevée" in realiser
    assert s["etat_de_la_machine"]["processeur_occupe_pct"]["max"] < 15
    assert ("La machine était dans son état ordinaire, ses applications ouvertes, sans calcul lourd étranger à ce "
            "dépôt.") in realiser
    # ---- « La suite » ne déclare plus cette étape : le traitement est adopté, et le récit des étapes reste ce qu'il était
    assert "L'étape 22 est déclarée" not in suite and "<!-- debut:journal traitement_adopte -->" not in suite
    assert recit.startswith(
        "Aucune étape n'est déclarée pour l'instant. Depuis l'étape 22, le traitement de l'inspection en direct avec "
        "Core ML est adopté : une copie des deux modèles par caméra dans trois processus, l'étape 1 à 320 px, le "
        "recadrage calculé sur plusieurs fils; et le rejeu des mesures du flux décode l'image suivante une demi-période "
        "après la livraison. Ce qui suit raconte dans l'ordre comment les étapes 16 à 22 y sont arrivées : chaque "
        "phrase dit ce qui était proposé au moment de son étape. Les étapes 16, 17 et 18 ont mesuré trois traitements")
    assert ("Il reste proposé, sans être adopté : ce qui manquait du côté des plis est fait. L'étape 22 a mesuré la "
            "seconde, avec l'adoption elle-même : le rejeu qui décode après la livraison est fixé, les deux références "
            "sont remesurées avec lui, et le traitement tient le budget à chaque répétition, plus tôt que l'une et "
            "l'autre, sans changer un verdict ni perdre une image; l'inspection en direct lancée avec lui aussi. Il est "
            "adopté, et la ligne des trois caméras du tableau donne ses chiffres; l'export où chaque image traverse le "
            "réseau à son tour n'est pas adopté. Les deux conditions sont remplies, et rien ne dit qu'elles suffisent "
            "sur une ligne. Aucune caméra n'est branchée : mesurer ce que la réception d'une image coûte au poste reste "
            "la piste écrite de ce côté. Le poste d'inspection dans le navigateur et la version 2 de la chaîne ne sont "
            "pas branchés sur le traitement : les y brancher serait une étape, déclarée à son tour.") in recit
