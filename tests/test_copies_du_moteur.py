"""L'étape 17 du journal (une copie du moteur par caméra).

D'abord son protocole, tel qu'il est écrit avant toute mesure : il ne redéfinit rien des étapes 5, 10 et 11, deux
façons de tenir une copie par caméra s'ajoutent avec les mêmes fichiers de modèles, les répétitions et leur ordre
sont fixés, la grille de l'étape 15 se lit pour chacune, et ce qu'il dit connu d'avance se retrouve dans les mesures
publiées de l'étape 15.

Puis la commande, sans Core ML ni jeu de données : une copie dans un fil et une copie dans un processus, avec une
chaîne d'imitation; la boucle qui sert chaque caméra avec sa copie; les répétitions avec des rejeux d'imitation
(l'ordre, la reprise, l'échec, l'essai), la synthèse, chaque lecture de la grille pour chaque façon de tenir les
copies et la lecture de l'étape; un rejeu avec de vrais fils et de vrais processus sur un jeu d'imitation; et ce que
les pages en écriront, avant la mesure comme après, sans adoucir aucune lecture."""
import hashlib
import json
import math
import os
import random
import shutil
import sys
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection import copies_du_moteur as copies
from inspection import flux
from inspection import lot_exporte
from inspection.chemins import RACINE, RESULTATS
from inspection.en_ligne import ImageCamera, TamponBorne
from scripts import banc_copies_du_moteur as commande
from scripts import banc_flux
from scripts import remplir_readme as pages
from scripts.remplir_readme import ETAPES_JOURNAL, SECTIONS_JOURNAL, Mesures
from tests.imitation import PASSAGES, fabriquer
from tests.test_latence_flux import ChaineDImitation, releve, sans_verifier
from tests.test_un_seul_appel import a_plat

PROTOCOLE = RACINE / "configs" / "copies_du_moteur.toml"
LECTURES = {"tenu", "plus_court_budget_depasse", "pas_plus_court", "non_suivi", "incomplete"}
REFERENCE, FILS, PROCESSUS = "coreml_int8", "coreml_int8_fils", "coreml_int8_processus"
LUS = (FILS, PROCESSUS)
TITRE = "### Étape 17 : une copie du moteur par caméra\n"


@pytest.fixture(scope="module")
def protocole():
    return tomllib.loads(PROTOCOLE.read_text())


@pytest.fixture(scope="module")
def etape11(protocole):
    """Le protocole de l'étape 11, que celui-ci lit sans rien en redéfinir."""
    return tomllib.loads((PROTOCOLE.parent / protocole["etape_11"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape15():
    return tomllib.loads((PROTOCOLE.parent / "un_seul_appel.toml").read_text())


@pytest.fixture(scope="module")
def etape5(etape11):
    return tomllib.loads((PROTOCOLE.parent / etape11["etape_5"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def etape10(etape11):
    return tomllib.loads((PROTOCOLE.parent / etape11["etape_10"]["protocole"]).read_text())


@pytest.fixture(scope="module")
def publie(etape5):
    """Le dossier des mesures publiées du découpage de l'étape 5."""
    return RESULTATS / etape5["mesure"]["decoupage"]


# ------------------------------------------------------------------ le protocole, avant toute mesure

def test_le_protocole_ne_redefinit_rien_des_etapes_5_10_et_11(protocole, etape11, etape15, publie):
    assert set(protocole) == {"mesure", "etape_11", "etape_15", "traitements", "copies", "repetitions", "ordre", "lecture",
                              "instants_complets"}
    e11, mesure11 = protocole["etape_11"], etape11["mesure"]
    assert e11["protocole"] == flux.PROTOCOLE.name == "latence_flux.toml"
    assert (e11["dossier"], e11["synthese"]) == (mesure11["dossier"], mesure11["synthese"])
    assert (e11["traitement"], e11["arrivee"]) == (etape11["lecture"]["traitement"], etape11["lecture"]["arrivee"])
    assert (publie / e11["dossier"] / e11["synthese"]).exists()
    # l'étape 15 est rappelée à côté : son dossier, sa synthèse et son traitement par lots sont ceux qu'elle a publiés
    e15, mesure15 = protocole["etape_15"], etape15["mesure"]
    assert (e15["dossier"], e15["synthese"]) == (mesure15["dossier"], mesure15["synthese"])
    assert e15["traitement"] == etape15["traitements"]["lu"] and (publie / e15["dossier"] / e15["synthese"]).exists()
    # tout s'écrit dans un dossier à part : aucun fichier des étapes 0, 5, 10, 11, 15 et 16 n'est une sortie de cette étape
    mesure = protocole["mesure"]
    assert mesure["dossier"] == "copies_du_moteur" and mesure["etape_du_journal"] == 17
    assert mesure["dossier"] not in (mesure11["dossier"], mesure15["dossier"], etape11["etape_10"]["dossier"], "lot_exporte")
    sorties = {mesure[cle].format(numero=n) for cle in ("rapport", "detail") for n in (1, 5)} | {mesure["synthese"]}
    assert sorties == {"repetition_1.json", "repetition_5.json", "detail_1.json.gz", "detail_5.json.gz", "synthese.json"}
    assert mesure["commande"] == "python scripts/banc_copies_du_moteur.py"
    texte = a_plat(PROTOCOLE.read_text())
    assert "ce fichier les lit dans configs/latence_flux.toml et n'en redéfinit aucun" in texte
    assert "PROTOCOLE ÉCRIT ET VERSIONNÉ AVANT TOUTE MESURE" in texte
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert texte.count("temps réel") == 1 and "la chaîne n'est pas présentée comme temps réel" in texte
    assert "tableau du journal ne change pas dans cette étape" in texte
    assert "Le résumé du README n'est pas modifié dans cette étape." in texte


def test_deux_facons_de_tenir_une_copie_par_camera_avec_les_memes_fichiers_de_modeles(protocole, etape11, publie):
    t, flux11 = protocole["traitements"], etape11["flux"]
    assert set(t) == {"reference", "lus", *LUS} and (t["reference"], t["lus"]) == (REFERENCE, list(LUS))
    assert t["lus"] == protocole["lecture"]["traitements"]
    # la référence n'est pas réécrite ici : une seule copie, une image à la fois, telle que l'étape 11 la fixe
    reference = etape11["traitements"][REFERENCE]
    assert t["reference"] == protocole["etape_11"]["traitement"] and reference["lot_max"] == 1
    # les deux traitements gardent les fichiers de modèles de la référence : rien n'est exporté
    for nom, genre in zip(LUS, ("fils", "processus")):
        assert t[nom] == {"moteur": reference["moteur"], "copies": genre, "lot_max": 1, "regroupement_ms": 0.0}
    texte = a_plat(PROTOCOLE.read_text())
    assert "rien n'est exporté ici" in texte and "Aucun lot n'est formé et la boucle n'attend rien pour regrouper." in texte
    # une copie par caméra, et le tampon de l'étape 11 partagé entre les caméras
    assert protocole["copies"] == {"nombre": flux11["cameras"], "tampon_par_camera": flux11["tampon"] // flux11["cameras"]}
    assert (flux11["cameras"], flux11["tampon"], protocole["copies"]["tampon_par_camera"]) == (3, 6, 2)
    assert ("le tampon de 6 images de l'étape 11 est partagé entre les trois caméras : chacune a un tampon de 2 images "
            "qui, plein, écarte la plus vieille") in texte
    assert "Le nombre de copies est celui des caméras; aucun autre n'est essayé." in texte
    assert "ni la priorité des fils ou des processus, ni le nombre de fils de calcul de la bibliothèque" in texte
    # la chaîne en ligne reste seule : elle tient l'état de la pièce et reçoit les résultats des trois copies
    assert "La chaîne en ligne, elle, reste seule et ne change pas" in texte
    # pourquoi deux façons, et ce que les processus paient en échange
    assert "dans un processus Python, un seul fil exécute du code Python à la fois" in texte
    assert "Les processus paient en échange la remise de l'image, qui est comptée dans le calcul." in texte
    # une seule arrivée : celle de caméras qui regardent la même pièce
    assert protocole["etape_11"]["arrivee"] == protocole["lecture"]["arrivee"] == "simultanee"
    # ce qui a été vu avant la mesure est dit, sans durée
    assert ("trois copies des deux modèles se chargent et calculent en même temps, dans trois fils d'un même processus "
            "puis dans trois processus, et que chacune rend pour son image les détections de l'image traitée seule") in texte
    assert "Aucune durée n'a été relevée à cette occasion." in texte
    # les modèles sont ceux de la fiche de l'étape 10, publiée
    e10 = etape11["etape_10"]
    assert REFERENCE in json.loads((publie / e10["dossier"] / e10["modeles"]).read_text())["modeles"]


def test_les_repetitions_et_leur_ordre_sont_fixes_d_avance(protocole, etape11):
    ordre, nombre = protocole["ordre"], protocole["repetitions"]["nombre"]
    t, arrivee = protocole["traitements"], protocole["etape_11"]["arrivee"]
    noms = [t["reference"], *t["lus"]]
    assert noms == [REFERENCE, FILS, PROCESSUS]
    assert nombre == 5 == etape11["repetitions"]["nombre"] == len(ordre["repetitions"])
    assert protocole["repetitions"]["processus"] == etape11["repetitions"]["processus"]
    # chaque répétition rejoue les trois traitements, une fois chacun
    for repetition in ordre["repetitions"]:
        assert sorted(repetition) == sorted(f"{nom}/{arrivee}" for nom in noms)
    # l'ordre de la première répétition est celui du tirage annoncé; chaque suivante commence un cran plus loin
    premiere = random.Random(ordre["graine"]).sample(noms, len(noms))
    assert ordre["graine"] == 17 and "random.Random(17).sample(traitements, 3)" in ordre["tirage"]
    assert ordre["repetitions"] == [[f"{premiere[(rang + cran) % 3]}/{arrivee}" for rang in range(3)]
                                    for cran in range(nombre)]
    # aucun traitement n'est toujours rejoué à la même place
    for place in range(3):
        assert {repetition[place] for repetition in ordre["repetitions"]} == {f"{nom}/{arrivee}" for nom in noms}


def test_la_grille_est_celle_de_l_etape_15_lue_pour_chaque_facon_de_tenir_les_copies(protocole, etape15):
    lecture, lecture15 = protocole["lecture"], etape15["lecture"]
    assert (lecture["traitements"], lecture["reference"]) == (list(LUS), REFERENCE)
    assert (lecture["duree"], lecture["centile"]) == (lecture15["duree"], lecture15["centile"]) == ("total", 95)
    assert lecture["conditions"] == lecture15["conditions"] == [*flux.CONDITIONS, "plus_court"]
    assert set(lecture) == {"traitements", "reference", "arrivee", "duree", "centile", "conditions", "etape",
                            *lecture["conditions"], *LECTURES}
    # les mots de l'étape 15, sans « par lots »; chaque caméra a son tampon
    for cle in ("memes_verdicts", "avant_l_image_suivante", "budget_par_image", "tenu", "plus_court_budget_depasse",
                "pas_plus_court"):
        assert lecture[cle] == lecture15[cle]
    assert lecture["aucune_image_perdue"] == "aucun tampon n'a écarté d'image"
    assert lecture["plus_court"] == lecture15["plus_court"].replace("du traitement par lots", "du traitement")
    assert lecture["non_suivi"] == lecture15["non_suivi"].replace("du traitement par lots", "du traitement")
    assert "incomplète si la lecture d'un des deux traitements l'est; sinon la meilleure des deux" in lecture["etape"]
    a_cote = protocole["instants_complets"]
    assert a_cote["images"] == 3 and a_cote["plus_court"] == "sur les seules images des instants complets, " + lecture["plus_court"]
    texte = a_plat(PROTOCOLE.read_text())
    assert math.comb(10, 5) == 252 and "5 valeurs se rangent toutes sous 5 autres 1 fois sur 252" in texte
    assert "deux valeurs égales à cette précision se chevauchent" in texte
    assert "il suffit qu'une façon de tenir les copies le fasse, et le journal dira laquelle" in texte
    assert "cette fois, l'arithmétique n'écarte pas la lecture « tenu ». Rien ne la garantit non plus." in texte
    assert "La machine n'a qu'un moteur neuronal, que les trois copies se partagent" in texte
    assert "La part de chacun dans les 15,2 ms n'est pas connue : aucune étape ne l'a mesurée." in texte


def test_ce_que_le_protocole_dit_connu_d_avance_se_retrouve_dans_les_mesures_publiees(protocole, publie):
    e15, texte, plage = protocole["etape_15"], a_plat(PROTOCOLE.read_text()), pages._flux_plage
    s = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())
    arrivee, budget = protocole["etape_11"]["arrivee"], pages.nombre(s["budget_ms_par_image"], 1)
    seule, lots = (s["combinaisons"][f"{nom}/{arrivee}"] for nom in (REFERENCE, e15["traitement"]))
    rangs = seule["total_par_rang_de_service"]
    # la question : ce qu'une seule copie donne aujourd'hui, une image à la fois puis en un seul appel
    assert (f"la première image servie sort {plage(rangs['1'])} après sa livraison, la deuxième {plage(rangs['2'])} et la "
            f"troisième {plage(rangs['3'])}, à la médiane; le 95e centile du total est de {plage(seule['total']['p95'])}, "
            f"pour un budget de {budget} ms.") in texte
    assert (f"les trois images coûtent presque trois calculs, {plage(lots['calcul']['mediane'])}, et le 95e centile reste de "
            f"{plage(lots['total']['p95'])}.") in texte
    assert all(2.8 < a / b < 3.0 for a, b in zip(lots["calcul"]["mediane"], seule["calcul"]["mediane"]))
    # l'arithmétique : la première image servie tient dans le budget, et c'est ce que trois copies sans gêne donneraient
    assert (f"Avec une seule copie, le calcul d'une image prend {plage(seule['calcul']['mediane'])} à la médiane (étape "
            "15).") in texte
    assert ("chaque image sortirait comme la première servie aujourd'hui, environ 17 ms après sa livraison") in texte
    assert all(round(valeur) == 17 for valeur in rangs["1"]) and max(rangs["1"]) < s["budget_ms_par_image"]
    # les instants du test sans une image de chaque caméra, d'après le détail publié de l'étape 15
    incomplets, complets = (lots["instants"][groupe]["instants"] for groupe in ("incomplets", "complets"))
    assert set(incomplets) == {213} and {a + b for a, b in zip(incomplets, complets)} == {926}
    assert "213 instants sur 926 n'ont pas une image de chaque caméra (détail publié de l'étape 15)" in texte
    assert "Rien de tout cela n'est une mesure de cette étape." in texte


# ------------------------------------------------------------------ une copie du moteur, dans un fil ou dans un processus
IMITATION = "tests.test_latence_flux:ChaineDImitation"


class ChaineQuiEchoue:
    """À la place des deux modèles : une copie qui ne se charge pas."""

    def __init__(self, *arguments):
        raise RuntimeError("le modèle ne se charge pas")


class ChaineQuiCale(ChaineDImitation):
    """Une copie qui se charge, puis échoue à la première image."""

    def traiter(self, pixels):
        raise RuntimeError("le calcul a échoué")


def image_d_imitation(defaut=False):
    """Une image comme celles du jeu d'imitation : une pièce claire sur un fond gris, avec ou sans défaut sombre."""
    pixels = np.full((120, 160, 3), 90, dtype=np.uint8)
    pixels[30:90, 40:120] = 200
    if defaut:
        pixels[50:60, 70:80] = 10
    return pixels


@pytest.mark.parametrize("genre", copies.GENRES)
def test_une_copie_par_camera_rend_pour_son_image_le_resultat_de_la_chaine(genre):
    arguments = ("etape1.mlpackage", "etape2.mlpackage", "cpu", 640, 640)
    les_copies = copies.Copies(genre, 3, arguments, IMITATION)
    try:
        assert len(les_copies) == 3 and les_copies.genre == genre
        assert les_copies.noms_defaut == ChaineDImitation.noms_defaut
        les_copies.echauffer(image_d_imitation())
        # chaque copie rend, pour l'image qu'on lui remet, ce que la chaîne rend pour cette image traitée seule
        for rang, defaut in enumerate((False, True, False)):
            pixels = image_d_imitation(defaut)
            attendu = ChaineDImitation._detecter(pixels)
            assert les_copies[rang].traiter(pixels) == attendu and len(attendu["detections"][0]["defauts"]) == int(defaut)
        # une image d'une autre taille : la mémoire partagée suit
        grande = np.zeros((300, 400, 3), dtype=np.uint8)
        assert les_copies[0].traiter(grande) == {"detections": []}
        assert les_copies[0].traiter(image_d_imitation(True)) == ChaineDImitation._detecter(image_d_imitation(True))
        # les trois copies calculent en même temps : trois appels lancés ensemble rendent chacun son résultat
        rendus = {}
        fils = [threading.Thread(target=lambda r=rang: rendus.update({r: les_copies[r].traiter(image_d_imitation(r == 1))}))
                for rang in range(3)]
        for fil in fils:
            fil.start()
        for fil in fils:
            fil.join(30)
        assert [len(rendus[rang]["detections"][0]["defauts"]) for rang in range(3)] == [0, 1, 0]
        if genre == copies.PROCESSUS:
            assert all(copie.processus.is_alive() for copie in les_copies) and len({c.processus.pid for c in les_copies}) == 3
            assert os.getpid() not in {copie.processus.pid for copie in les_copies}
        else:
            # dans des fils, chaque caméra a bien sa copie : trois chaînes distinctes, construites avec les mêmes fichiers
            assert len({id(copie.chaine) for copie in les_copies}) == 3
            assert {copie.chaine.construite_avec for copie in les_copies} == {tuple(arguments)}
    finally:
        les_copies.fermer()
    if genre == copies.PROCESSUS:
        assert not any(copie.processus.is_alive() for copie in les_copies) and all(c.bloc is None for c in les_copies)


def test_une_copie_qui_echoue_arrete_le_rejeu_et_ne_laisse_aucun_processus():
    arguments = ("etape1.mlpackage", "etape2.mlpackage", "cpu", 640, 640)
    with pytest.raises(copies.Arret, match="façon de tenir les copies inconnue"):
        copies.Copies("grappe", 3, arguments, IMITATION)
    # une copie qui ne se charge pas : dans un fil, l'échec remonte tel quel; dans un processus, il est dit au rejeu
    with pytest.raises(RuntimeError, match="le modèle ne se charge pas"):
        copies.Copies(copies.FILS, 3, arguments, "tests.test_copies_du_moteur:ChaineQuiEchoue")
    avant = {p.pid for p in __import__("multiprocessing").active_children()}
    with pytest.raises(RuntimeError, match="une copie du moteur a échoué(?s:.*)le modèle ne se charge pas"):
        copies.Copies(copies.PROCESSUS, 2, arguments, "tests.test_copies_du_moteur:ChaineQuiEchoue")
    assert {p.pid for p in __import__("multiprocessing").active_children()} <= avant
    # une copie qui échoue pendant le calcul : le processus le dit, et l'appel échoue
    les_copies = copies.Copies(copies.PROCESSUS, 1, arguments, "tests.test_copies_du_moteur:ChaineQuiCale")
    try:
        with pytest.raises(RuntimeError, match="une copie du moteur a échoué(?s:.*)le calcul a échoué"):
            les_copies[0].traiter(image_d_imitation())
    finally:
        les_copies.fermer()
    assert not les_copies[0].processus.is_alive()


class ChaineEnLigneDImitation:
    """À la place de la chaîne en ligne : note ce qu'elle admet, ce qu'on lui rend et quand elle regarde si une pièce
    est sortie."""

    def __init__(self, refusees=()):
        self.refusees, self.admises, self.rendues, self.fins, self.verrou = set(refusees), [], [], 0, threading.Lock()

    def admettre(self, images):
        gardees = [image for image in images if (image.camera, image.numero) not in self.refusees]
        with self.verrou:
            self.admises += [(image.camera, image.numero) for image in gardees]
        return gardees

    def rendre(self, images, resultats):
        self.rendues += [(image.camera, image.numero, resultat) for image, resultat in zip(images, resultats)]

    def verifier_fin(self):
        self.fins += 1


class CopieDImitation:
    def __init__(self, nom, duree=0.004, echec_a=None):
        self.nom, self.duree, self.echec_a, self.en_cours, self.traitees = nom, duree, echec_a, 0, 0

    def traiter(self, pixels):
        self.traitees += 1
        if self.traitees == self.echec_a:
            raise RuntimeError("le calcul a échoué")
        time.sleep(self.duree)
        return {"copie": self.nom, "image": pixels}


def livrer(tampons, images_par_camera, periode=0.01):
    """Trois fils de caméra d'imitation : chacun dépose ses images dans son tampon, une par période."""
    def livrer_une_camera(rang):
        for numero in range(images_par_camera):
            tampons[rang].deposer(ImageCamera(f"cam{rang}", numero, time.perf_counter(), pixels=(rang, numero)))
            time.sleep(periode)
    cameras = [threading.Thread(target=livrer_une_camera, args=(rang,), daemon=True) for rang in range(len(tampons))]
    for camera in cameras:
        camera.start()
    return cameras


def test_chaque_camera_est_servie_par_sa_copie_et_la_chaine_en_ligne_recoit_tous_les_resultats():
    tampons = [TamponBorne(2) for _ in range(3)]
    les_copies = [CopieDImitation(f"copie{rang}") for rang in range(3)]
    chaine, releves = ChaineEnLigneDImitation(refusees={("cam1", 2)}), []
    copies.servir(chaine, les_copies, tampons, livrer(tampons, 8, periode=0.03), releves, attente=0.005)
    # chaque image admise passe dans la copie de sa caméra, et aucune autre; l'image refusée ne passe dans aucune
    assert sorted(chaine.admises) == sorted((f"cam{rang}", numero) for rang in range(3) for numero in range(8)
                                            if (rang, numero) != (1, 2))
    assert len(chaine.rendues) == len(chaine.admises) == 23 == len(releves)
    for camera, numero, resultat in chaine.rendues:
        assert resultat == {"copie": f"copie{camera[-1]}", "image": (int(camera[-1]), numero)}
    assert [copie.traitees for copie in les_copies] == [8, 7, 8]
    # les relevés : (instant, rang de la caméra, attente dans le tampon, calcul), dans l'ordre des résultats
    assert [(numero, rang) for numero, rang, _, _ in releves] == [(numero, int(camera[-1])) for camera, numero, _ in chaine.rendues]
    assert all(attente >= 0 and calcul >= 3.5 for _, _, attente, calcul in releves)
    # les copies ont calculé en même temps : les images d'un même instant ne sortent pas une copie après l'autre
    assert {rang for _, rang, _, _ in releves[:3]} == {0, 1, 2}
    # la chaîne en ligne a pu rendre le verdict d'une pièce sortie, et les tampons sont fermés à la fin
    assert chaine.fins >= 1 and all(tampon.fermee and len(tampon) == 0 for tampon in tampons)
    assert sum(tampon.deposees - tampon.ecartees for tampon in tampons) == 24
    # une copie qui échoue arrête le rejeu, et l'échec est dit
    tampons = [TamponBorne(2) for _ in range(3)]
    les_copies = [CopieDImitation("copie0"), CopieDImitation("copie1", echec_a=3), CopieDImitation("copie2")]
    with pytest.raises(RuntimeError, match="le fil d'une caméra s'est arrêté(?s:.*)le calcul a échoué"):
        copies.servir(ChaineEnLigneDImitation(), les_copies, tampons, livrer(tampons, 8), [], attente=0.005)
    assert all(tampon.fermee for tampon in tampons)


# ------------------------------------------------------------------ la commande, avec des rejeux d'imitation
INSTANTS = 12                       # instants par passage dans le rejeu d'imitation : dix à trois images, un à deux, un à une
IMAGES = 10 * 3 + 2 + 1             # images par passage
CALCUL = {REFERENCE: 14.0, FILS: 30.0, PROCESSUS: 44.0}      # le calcul d'une image, avec une seule copie puis avec trois
BOUCLE = 0.3                        # ce que la boucle ajoute au calcul, en ms
FILE = 0.26                         # ce qu'une image attend dans le tampon de sa caméra, avec une copie par caméra
PREMIER_PASSAGE_DEFECTUEUX = "connector/NOK/closed_shutter/2/exp_20250812_154632"


def faux_rejeu(calcul=None, echecs=(), ecartees=None, verdicts=None, retards=None):
    """Un remplaçant de copies_du_moteur.executer_dans_un_processus : ce qu'un rejeu relèverait si le calcul d'une
    image prenait `calcul[traitement]` ms (plus 0,01 ms par répétition). Avec une seule copie, la deuxième image d'un
    instant attend la première, la troisième les deux autres; avec une copie par caméra, aucune n'attend les autres.
    echecs, ecartees, verdicts, retards : par (traitement, rang de la répétition)."""
    calcul, appels = {**CALCUL, **(calcul or {})}, {}

    def executer(protocole, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
        rang = appels[traitement] = appels.get(traitement, 0) + 1
        if (traitement, rang) in echecs:
            raise RuntimeError("le rejeu du flux a échoué (code 1)")
        reglage = protocole["traitements"][traitement]
        attendus = flux.lire_l_etape_10(protocole, etape5)["verdicts"][reglage["moteur"]]
        cles, une, par_image, tic = sorted(attendus)[:limite], calcul[traitement] + 0.01 * rang, [], 0
        for _ in cles:
            for instant in range(INSTANTS):
                tic += 1
                taille = min(3, INSTANTS - instant)            # les deux derniers instants : deux images, puis une
                if reglage.get("copies"):                      # chaque caméra a sa copie : aucune image n'attend les autres
                    par_image += [[tic, camera, FILE, une, FILE + une + BOUCLE] for camera in range(taille)]
                else:                                          # la deuxième attend la première, la troisième les deux autres
                    par_image += [[tic, camera, camera * (une + BOUCLE), une, (camera + 1) * (une + BOUCLE)]
                                  for camera in range(taille)]
            tic += 15
        change = (verdicts or {}).get((traitement, rang), {})
        pieces = [{"numero": numero, "sources": [cle], "verdict": change.get(cle, attendus[cle]), "score": 0.5,
                   "scores": {}, "camera_decisive": None, "alerte_apres_ms": 310.0 if attendus[cle] == "NOK" else None,
                   "delai_verdict_ms": 512.0 + rang} for numero, cle in enumerate(cles, 1)]
        perdues = (ecartees or {}).get((traitement, rang), 0)
        brut = {"traitement": traitement, "arrivee": arrivee, "moteur": reglage["moteur"],
                "materiel": "Imitation (processeur et moteur neuronal)", "seuil": seuil, "debut": "2026-12-19 21:00:00",
                "flux_s": 86.4, "passages": cles,
                "images": {"livrees": len(par_image) + perdues, "ecartees_tampon_plein": perdues,
                           "livrees_en_retard": (retards or {}).get((traitement, rang), 0),
                           "recues": len(par_image), "traitees": len(par_image), "immobiles": 0, "hors_ordre": 0,
                           "convoyeur_vide": 9},
                "par_image": par_image, "pieces": pieces}
        if reglage.get("copies"):
            brut["copies"] = {"nombre": 3, "dans": reglage["copies"]}
        return brut
    return executer


def attendu(traitement, rang, calcul=None):
    """Ce que le rejeu d'imitation donne à la répétition `rang` : le 95e centile du total de toutes les images, qui
    est aussi celui des seules images des instants complets."""
    une = {**CALCUL, **(calcul or {})}[traitement] + 0.01 * rang
    return round(3 * (une + BOUCLE), 2) if traitement == REFERENCE else round(FILE + une + BOUCLE, 2)


def preparer(protocole, etape11, etape5, racine):
    """Ce que l'étape relit des étapes 10, 11 et 15, copié dans `racine` : rend le dossier où la mesure s'écrira."""
    decoupage, e10, e11, e15 = etape5["mesure"]["decoupage"], etape11["etape_10"], protocole["etape_11"], protocole["etape_15"]
    for dossier, fichiers in ((e10["dossier"], (e10["modeles"], e10["seuils_et_verdicts"], e10["detail"], "synthese.json")),
                              (e11["dossier"], (e11["synthese"],)), (e15["dossier"], (e15["synthese"],))):
        (racine / decoupage / dossier).mkdir(parents=True, exist_ok=True)
        for fichier in fichiers:
            shutil.copy(RESULTATS / decoupage / dossier / fichier, racine / decoupage / dossier / fichier)
    return copies.dossier_des_mesures(protocole, etape5, racine)


def mesurer(protocole, etape11, etape5, racine, executer=None, **options):
    return copies.mesurer(protocole, etape5, etape11, racine, travail=racine / "travail",
                          executer=executer or faux_rejeu(), relever=releve(), verifier=sans_verifier, **options)


@pytest.fixture()
def mesure_faite(protocole, etape11, etape5, etape10, tmp_path):
    """Les 5 répétitions d'imitation, et leur synthèse."""
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path)
    synthese, verifies = copies.relire(protocole, etape5, etape10, etape11, tmp_path)
    return tmp_path, dossier, synthese, verifies


def test_les_fonctions_de_l_etape_11_lisent_son_protocole_et_un_traitement_par_facon_de_tenir_les_copies(
        protocole, etape11, etape5, etape10):
    assert copies.charger_protocoles() == (protocole, etape11, etape5, etape10) and copies.PROTOCOLE == PROTOCOLE
    assert copies.traitements(protocole) == [REFERENCE, FILS, PROCESSUS]
    assert [protocole["traitements"][nom]["copies"] for nom in LUS] == [copies.FILS, copies.PROCESSUS] == list(copies.GENRES)
    fusion = copies.protocole_du_flux(protocole, etape11)
    # de l'étape 11, tels quels : le flux, la chaîne, les étapes 5 et 10, l'état de la machine et la précision
    for cle in ("flux", "etape_5", "etape_10", "etat_de_la_machine"):
        assert fusion[cle] is etape11[cle]
    assert fusion["lecture"]["precision_ms"] == etape11["lecture"]["precision_ms"] == 0.1
    assert fusion["traitements"][REFERENCE] is etape11["traitements"][REFERENCE]
    # de cette étape : le dossier des mesures, un traitement par façon de tenir les copies, les répétitions et leur ordre
    assert fusion["mesure"] is protocole["mesure"] and fusion["ordre"] is protocole["ordre"]
    assert fusion["traitements"]["noms"] == [REFERENCE, FILS, PROCESSUS]
    assert all(fusion["traitements"][nom] is protocole["traitements"][nom] for nom in LUS)
    assert flux.combinaisons(fusion) == [copies.combinaison(protocole, nom) for nom in copies.traitements(protocole)] == [
        f"{nom}/simultanee" for nom in (REFERENCE, FILS, PROCESSUS)]
    assert fusion["arrivees"]["decalage_en_periodes"] == {"simultanee": [0.0, 0.0, 0.0]}
    # les trois traitements chargent les fichiers de modèles de la référence, avec son seuil et ses verdicts hors ligne
    assert {fusion["traitements"][nom]["moteur"] for nom in fusion["traitements"]["noms"]} == {REFERENCE}

    def change(section, **valeurs):
        return {**protocole, section: {**protocole[section], **valeurs}}

    def traitement(nom, **valeurs):
        return change("traitements", **{nom: {**protocole["traitements"][nom], **valeurs}})
    with pytest.raises(copies.Arret, match="n'est pas le traitement que la grille de l'étape 11 lisait"):
        copies.protocole_du_flux(change("traitements", reference="coreml_fp16"), etape11)
    with pytest.raises(copies.Arret, match="n'est pas une arrivée de l'étape 11"):
        copies.protocole_du_flux(change("etape_11", arrivee="en_rafale"), etape11)
    with pytest.raises(copies.Arret, match="ne dit pas comment tenir ses copies"):
        copies.protocole_du_flux(traitement(FILS, copies="grappe"), etape11)
    with pytest.raises(copies.Arret, match="ne garde pas les modèles de la référence"):
        copies.protocole_du_flux(traitement(PROCESSUS, moteur="coreml_fp16"), etape11)
    with pytest.raises(copies.Arret, match="forme des lots : chaque copie traite une image à la fois"):
        copies.protocole_du_flux(traitement(FILS, lot_max=3), etape11)
    with pytest.raises(copies.Arret, match="2 copies pour 3 caméras : il en faut une par caméra"):
        copies.protocole_du_flux(change("copies", nombre=2), etape11)
    with pytest.raises(copies.Arret, match="n'est pas celui de l'étape 11 .6 images. partagé entre 3 caméras"):
        copies.protocole_du_flux(change("copies", tampon_par_camera=6), etape11)
    # tout s'écrit dans un dossier à part, et le travail hors du dépôt publié
    assert copies.dossier_des_mesures(protocole, etape5) == RESULTATS / etape5["mesure"]["decoupage"] / "copies_du_moteur"
    assert copies.dossier_de_travail().name == "copies_du_moteur" != lot_exporte.dossier_de_travail().name
    # la grille et la lecture de plusieurs traitements face à la même référence sont celles des étapes 15 et 16
    assert copies.lecture_de_l_etape is lot_exporte.lecture_de_l_etape and copies.LECTURES is lot_exporte.LECTURES
    assert set(copies.LECTURES) == LECTURES
    assert copies.ORDRE_DES_LECTURES == (copies.TENU, copies.PLUS_COURT, copies.PAS_PLUS_COURT, copies.NON_SUIVI)


def test_les_repetitions_suivent_l_ordre_ecrit_avec_les_fichiers_de_modeles_de_l_etape_10(protocole, etape11, etape5,
                                                                                         tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    publie = {f: f.read_bytes() for f in (tmp_path / etape5["mesure"]["decoupage"]).rglob("*") if f.is_file()}
    faits = mesurer(protocole, etape11, etape5, tmp_path)
    assert [r["numero"] for r in faits] == [1, 2, 3, 4, 5] and all(r["complete"] for r in faits)
    fusion = copies.protocole_du_flux(protocole, etape11)
    etape10_lue = flux.lire_l_etape_10(fusion, etape5, tmp_path)
    for rapport in faits:
        ordre = protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["ordre"] == ordre == [f"{e['traitement']}/{e['arrivee']}" for e in rapport["executions"]]
        assert [e["rang"] for e in rapport["executions"]] == [1, 2, 3] and "limite_passages" not in rapport
        # les trois traitements chargent les mêmes fichiers, ceux de l'étape 10, et gardent le même seuil
        assert {e["moteur"] for e in rapport["executions"]} == set(rapport["modeles"]) == {REFERENCE}
        assert rapport["modeles"][REFERENCE] == {etape: modele["sha256"]
                                                 for etape, modele in etape10_lue["fiche"]["modeles"][REFERENCE].items()}
        assert {e["seuil"] for e in rapport["executions"]} == {etape10_lue["seuils"][REFERENCE]}
        assert rapport["meta"]["commande"] == "python scripts/banc_copies_du_moteur.py mesurer"
        assert rapport["meta"]["protocole"] == PROTOCOLE.name and "materiel_de_la_reference" not in rapport
        assert rapport["budget_ms_par_image"] == 22.2 and rapport["periode_ms"] == 66.7
    par_traitement = {e["traitement"]: e for e in faits[0]["executions"]}
    for nom, execution in par_traitement.items():
        assert execution["images"]["traitees"] == 25 * IMAGES == execution["total_ms"]["mesures"]
        assert execution["total_ms"]["p95"] == attendu(nom, 1) and "lots" not in execution
        assert execution["conditions"] == {"aucune_image_perdue": True, "memes_verdicts": True,
                                           "avant_l_image_suivante": True, "budget_par_image": False}
    # le rapport dit combien de copies ont servi le flux, et comment elles étaient tenues
    assert "copies" not in par_traitement[REFERENCE]
    assert par_traitement[FILS]["copies"] == {"nombre": 3, "dans": "fils"}
    assert par_traitement[PROCESSUS]["copies"] == {"nombre": 3, "dans": "processus"}
    # avec une copie par caméra, aucune image n'attend les autres : les trois rangs de service sortent ensemble
    assert len(set(par_traitement[FILS]["total_par_rang_de_service"][rang]["mediane"] for rang in ("1", "2", "3"))) == 1
    assert sorted(f.name for f in dossier.iterdir()) == sorted(
        [f"repetition_{n}.json" for n in range(1, 6)] + [f"detail_{n}.json.gz" for n in range(1, 6)])
    # relancée, la commande ne refait aucune répétition complète, quoi que le rejeu donnerait cette fois
    avant = {f.name: f.read_bytes() for f in dossier.iterdir()}
    assert mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(calcul={FILS: 5.0})) == []
    assert {f.name: f.read_bytes() for f in dossier.iterdir()} == avant
    # aucun fichier des étapes 10, 11 et 15 n'est réécrit
    assert all(f.read_bytes() == contenu for f, contenu in publie.items())


def test_une_repetition_interrompue_est_refaite_et_un_essai_s_ecrit_hors_des_mesures(protocole, etape11, etape5, etape10,
                                                                                   tmp_path):
    dossier = preparer(protocole, etape11, etape5, tmp_path)
    # un essai ne compte pas comme une répétition : il s'écrit dans le dossier de travail
    faits = mesurer(protocole, etape11, etape5, tmp_path, limite=2)
    assert len(faits) == 1 and faits[0]["limite_passages"] == 2 and len(faits[0]["executions"]) == 3
    assert not dossier.exists() and (tmp_path / "travail" / "essai" / "repetition_1.json").exists()
    appels, complet = {"n": 0}, faux_rejeu()

    def panne(*arguments, **options):
        appels["n"] += 1
        if appels["n"] > 2 * 3 + 1:                     # la machine est reprise pendant la troisième répétition
            raise KeyboardInterrupt
        return complet(*arguments, **options)
    with pytest.raises(KeyboardInterrupt):
        mesurer(protocole, etape11, etape5, tmp_path, executer=panne)
    interrompue = json.loads((dossier / "repetition_3.json").read_text())
    assert not interrompue["complete"] and len(interrompue["executions"]) == 1
    synthese, _ = copies.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["repetitions_mesurees"] == 2 and synthese["lecture"]["etape"] == copies.INCOMPLETE
    assert [r["numero"] for r in mesurer(protocole, etape11, etape5, tmp_path)] == [3, 4, 5]
    # rien n'est effacé : le rapport de la répétition abandonnée reste à côté
    assert json.loads((dossier / "repetition_3_abandonnee_1.json").read_text()) == interrompue
    synthese, _ = copies.relire(protocole, etape5, etape10, etape11, tmp_path)
    assert synthese["repetitions_mesurees"] == 5 and synthese["lecture"]["etape"] == copies.PLUS_COURT


def test_la_synthese_met_les_trois_traitements_cote_a_cote_et_lit_chaque_facon_de_tenir_les_copies(
        protocole, etape11, etape5, etape10, mesure_faite, publie):
    racine, dossier, synthese, verifies = mesure_faite
    assert synthese["lecture"] == {
        "reference": REFERENCE, "arrivee": "simultanee", "precision_ms": 0.1,
        "selon_la_grille_de_l_etape_11": {REFERENCE: flux.SUIVI, FILS: flux.SUIVI, PROCESSUS: flux.SUIVI},
        "traitements": {FILS: {"plus_court": True, "lecture": copies.PLUS_COURT},
                        PROCESSUS: {"plus_court": False, "lecture": copies.PAS_PLUS_COURT}},
        "etape": copies.PLUS_COURT, "retenus": [FILS]}
    assert list(synthese["combinaisons"]) == [f"{nom}/simultanee" for nom in (REFERENCE, FILS, PROCESSUS)]
    for nom, c in zip((REFERENCE, FILS, PROCESSUS), synthese["combinaisons"].values()):
        assert c["total"]["p95"] == [attendu(nom, rang) for rang in range(1, 6)]
        assert (c["mesurees"], c["echecs"]) == (5, 0) and "lots" not in c
        complets, incomplets = c["instants"]["complets"], c["instants"]["incomplets"]
        assert (complets["instants"], complets["images"]) == ([250] * 5, [750] * 5)
        assert (incomplets["instants"], incomplets["images"]) == ([50] * 5, [75] * 5)
        assert complets["total"]["p95"] == [attendu(nom, rang) for rang in range(1, 6)]
    # le nombre de copies de chaque traitement, et la façon de les tenir
    assert [c["copies"] for c in synthese["combinaisons"].values()] == [
        {"nombre": 1}, {"nombre": 3, "dans": "fils"}, {"nombre": 3, "dans": "processus"}]
    # à côté, hors de la grille : la règle « plus court » sur les seuls instants complets, pour chaque traitement
    assert synthese["instants_complets"]["plus_court"] == {FILS: True, PROCESSUS: False}
    assert "hors de la grille" in synthese["instants_complets"]["note"]
    assert (synthese["repetitions_prevues"], synthese["repetitions_mesurees"], synthese["memes_modeles"]) == (5, 5, True)
    assert synthese["meta"]["commande"] == "python scripts/banc_copies_du_moteur.py relire"
    assert "materiel_de_la_reference" not in synthese and "etape_0" not in synthese and "modeles" not in synthese
    # à côté, sans les réécrire : ce que les étapes 11 et 15 ont publié
    e15 = protocole["etape_15"]
    s15 = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())["combinaisons"][f"{e15['traitement']}/simultanee"]
    assert synthese["etape_15"]["total"] == {chiffre: {"min": min(s15["total"][chiffre]), "max": max(s15["total"][chiffre])}
                                             for chiffre in ("mediane", "p95")}
    assert (synthese["etape_15"]["fichier"], synthese["etape_11"]["fichier"]) == ("un_seul_appel/synthese.json",
                                                                                   "flux_cameras/synthese.json")
    assert set(synthese["etape_10"]["moteurs"]) == {REFERENCE}
    # relue, la synthèse redonne le même fichier; chaque chiffre des rapports se recalcule à partir du détail publié
    avant = (dossier / "synthese.json").read_bytes()
    assert copies.relire(protocole, etape5, etape10, etape11, racine) == (synthese, verifies) and verifies > 5 * 3 * 30
    assert (dossier / "synthese.json").read_bytes() == avant
    rapport = json.loads((dossier / "repetition_2.json").read_text())
    rapport["executions"][0]["total_ms"]["p95"] -= 0.5
    (dossier / "repetition_2.json").write_text(json.dumps(rapport))
    with pytest.raises(copies.Arret, match="le détail publié ne redonne pas le rapport : répétition 2"):
        copies.relire(protocole, etape5, etape10, etape11, racine)


@pytest.mark.parametrize("imitation, lectures, etape, retenus", [
    ({}, (copies.PLUS_COURT, copies.PAS_PLUS_COURT), copies.PLUS_COURT, [FILS]),
    # le budget tient à chaque répétition avec une façon de tenir les copies : la lecture de l'étape est la meilleure
    ({"calcul": {PROCESSUS: 17.0}}, (copies.PLUS_COURT, copies.TENU), copies.TENU, [PROCESSUS]),
    ({"calcul": {FILS: 16.0, PROCESSUS: 17.0}}, (copies.TENU, copies.TENU), copies.TENU, [FILS, PROCESSUS]),
    # trois copies qui se gênent au point de coûter autant que trois calculs à la suite : pas plus court
    ({"calcul": {FILS: 43.0}}, (copies.PAS_PLUS_COURT, copies.PAS_PLUS_COURT), copies.PAS_PLUS_COURT, [FILS, PROCESSUS]),
    # un verdict changé avec les copies dans des fils : ce traitement n'est pas suivi, et l'étape se lit sur l'autre
    ({"calcul": {FILS: 16.0}, "verdicts": {(FILS, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}},
     (copies.NON_SUIVI, copies.PAS_PLUS_COURT), copies.PAS_PLUS_COURT, [PROCESSUS]),
    # les deux perdent le flux : non suivi
    ({"ecartees": {(FILS, 2): 3}, "calcul": {PROCESSUS: 70.0}}, (copies.NON_SUIVI, copies.NON_SUIVI), copies.NON_SUIVI,
     [FILS, PROCESSUS]),
    # un traitement sans ses 5 répétitions : aucune lecture n'est donnée pour l'étape, même si l'autre se lit
    ({"echecs": {(PROCESSUS, 3)}}, (copies.PLUS_COURT, copies.INCOMPLETE), copies.INCOMPLETE, [PROCESSUS]),
    ({"echecs": {(REFERENCE, 5)}}, (copies.INCOMPLETE, copies.INCOMPLETE), copies.INCOMPLETE, [FILS, PROCESSUS]),
])
def test_chaque_lecture_de_la_grille(protocole, etape11, etape5, etape10, tmp_path, imitation, lectures, etape, retenus):
    preparer(protocole, etape11, etape5, tmp_path)
    mesurer(protocole, etape11, etape5, tmp_path, executer=faux_rejeu(**imitation))
    synthese, _ = copies.relire(protocole, etape5, etape10, etape11, tmp_path)
    lecture = synthese["lecture"]
    assert tuple(lecture["traitements"][nom]["lecture"] for nom in LUS) == lectures
    assert (lecture["etape"], lecture["retenus"]) == (etape, retenus)


# ------------------------------------------------------------------ la commande

def test_la_commande_n_offre_que_ce_que_le_protocole_fixe(protocole, monkeypatch):
    assert commande.SOUS_COMMANDES == ("mesurer", "relire", "executer")
    assert set(commande.LECTURES) == set(copies.LECTURES) == LECTURES
    source = Path(commande.__file__).read_text()
    # un seul réglage offert, l'essai court; les arguments du rejeu sont ceux que « mesurer » passe à « executer »
    assert source.count('ap.add_argument("--') == 2 and '"--limite"' in source and "YOLO_AUTOINSTALL" in source
    assert source.count("argparse.SUPPRESS") == 2 and "n'exporte rien" in commande.__doc__
    assert commande.__doc__.count("temps réel") == 1 and "n'est pas présentée comme temps réel" in commande.__doc__
    assert copies.COMMANDE == Path(commande.__file__)
    assert protocole["mesure"]["commande"] == "python scripts/banc_copies_du_moteur.py"
    # hors de l'environnement du protocole, elle le dit au lieu de mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    for quoi in ("mesurer", "executer"):
        with pytest.raises(SystemExit, match="Rien n'a été écrit"):
            commande.main([quoi])
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    with pytest.raises(SystemExit, match="ne se lance pas à la main"):
        commande.main(["executer", "--traitement", FILS])
    monkeypatch.undo()
    vus = []
    monkeypatch.setattr(banc_flux, "ce_qui_manque", lambda e5: vus.append(e5) or ["psutil n'est pas installé"])
    assert commande.ce_qui_manque({"e": 5}) == ["psutil n'est pas installé"] and vus == [{"e": 5}]


def test_mesurer_et_relire_s_enchainent(protocole, etape11, etape5, tmp_path, monkeypatch, capsys):
    preparer(protocole, etape11, etape5, tmp_path)
    relire, la_mesure = copies.relire, copies.mesurer
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(copies, "mesurer", lambda p, e5, e11, limite=None: la_mesure(
        p, e5, e11, tmp_path, limite, tmp_path / "travail", executer=faux_rejeu(), relever=releve(), verifier=sans_verifier))
    monkeypatch.setattr(copies, "relire", lambda p, e5, e10, e11: relire(p, e5, e10, e11, tmp_path))
    commande.main(["mesurer", "--limite", "2"])
    assert capsys.readouterr().out.strip().endswith("Essai : rien n'a été écrit dans les mesures publiées.")
    commande.main(["mesurer"])
    sortie = capsys.readouterr().out
    assert "chiffres des rapports se recalculent à partir du détail publié" in sortie
    assert sortie.strip().endswith(
        "Selon la grille fixée avant la mesure, coreml_int8_fils face à coreml_int8 : plus court, budget dépassé\n"
        "Selon la grille fixée avant la mesure, coreml_int8_processus face à coreml_int8 : pas plus court\n"
        "Lecture de l'étape : plus court, budget dépassé")
    assert len(list(copies.dossier_des_mesures(protocole, etape5, tmp_path).glob("repetition_*.json"))) == 5
    # « relire » se lance partout, et dit la même lecture
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: ["Core ML ne s'exécute que sous macOS"])
    commande.main(["relire"])
    sortie = capsys.readouterr().out
    assert ("  coreml_int8_fils/simultanee        médiane 30.6, 95e centile 30.6, calcul 30.0 à 30.1, images écartées "
            "0") in sortie
    assert sortie.strip().endswith("Lecture de l'étape : plus court, budget dépassé")
    for fichier in copies.dossier_des_mesures(protocole, etape5, tmp_path).glob("repetition_*.json"):
        fichier.rename(fichier.with_suffix(".ailleurs"))
    with pytest.raises(SystemExit, match="Arrêt : aucune répétition complète n'est mesurée"):
        commande.main(["relire"])


def test_le_rejeu_lance_la_commande_de_l_etape_dans_un_processus_a_lui(protocole, etape11, etape5, tmp_path, monkeypatch):
    lancees = []

    def faux_processus(arguments, timeout=None):
        lancees.append((arguments, timeout))
        sortie = Path(arguments[arguments.index("--sortie") + 1])
        sortie.write_text(json.dumps({"traitement": arguments[arguments.index("--traitement") + 1]}))
        return type("Fini", (), {"returncode": 0})()
    monkeypatch.setattr(copies.subprocess, "run", faux_processus)
    fusion = copies.protocole_du_flux(protocole, etape11)
    modeles = {"etape1": tmp_path / "etape1_int8.mlpackage", "etape2": tmp_path / "etape2_type_int8.mlpackage"}
    brut = copies.executer_dans_un_processus(fusion, etape5, PROCESSUS, "simultanee", modeles, 0.4331, tmp_path / "t", 2)
    arguments, delai = lancees[0]
    assert brut == {"traitement": PROCESSUS} and delai == flux.DELAI_D_UNE_EXECUTION_S
    # c'est la commande de cette étape qui se relance : elle seule connaît les traitements ajoutés
    assert arguments[:3] == [sys.executable, str(copies.COMMANDE), "executer"] and copies.COMMANDE != flux.COMMANDE
    assert arguments[3:] == ["--traitement", PROCESSUS, "--arrivee", "simultanee", "--etape1", str(modeles["etape1"]),
                             "--etape2", str(modeles["etape2"]), "--seuil", "0.4331", "--sortie",
                             str(tmp_path / "t" / "execution.json"), "--limite", "2"]
    # « executer » rejoue le flux de l'étape 11 avec le traitement ajouté
    recus = []
    monkeypatch.setattr(commande, "ce_qui_manque", lambda e5: [])
    monkeypatch.setattr(banc_flux, "rejouer_le_flux", lambda *arguments: recus.append(arguments) or {"traitement": arguments[2]})
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    sortie = tmp_path / "execution.json"
    commande.main(["executer", "--traitement", FILS, "--arrivee", "simultanee", "--etape1", "a.mlpackage",
                   "--etape2", "b.mlpackage", "--seuil", "0.4331", "--sortie", str(sortie), "--limite", "2"])
    assert recus == [(fusion, etape5, FILS, "simultanee", "a.mlpackage", "b.mlpackage", 0.4331, tmp_path, 2)]
    assert json.loads(sortie.read_text()) == {"traitement": FILS}
    assert fusion["traitements"][FILS] == {"moteur": REFERENCE, "copies": "fils", "lot_max": 1, "regroupement_ms": 0.0}
    assert os.environ["YOLO_AUTOINSTALL"] == "false"            # la bibliothèque n'installe ni ne remplace rien ici


# ------------------------------------------------------------------ un rejeu avec de vrais fils, sur un jeu d'imitation

@pytest.mark.parametrize("traitement", [FILS, PROCESSUS, REFERENCE])
def test_le_rejeu_donne_a_chaque_camera_son_tampon_son_fil_et_sa_copie(protocole, etape11, etape5, tmp_path, monkeypatch,
                                                                      traitement):
    from inspection import chaine, chemins
    decoupage = fabriquer(tmp_path / "jeu")
    monkeypatch.setattr(chemins, "DONNEES_BRUTES", tmp_path / "jeu")
    monkeypatch.setattr(chemins, "fichier_decoupage", lambda nom: decoupage)
    monkeypatch.setattr(chemins, "nom_appareil", lambda appareil, unites=None: f"Imitation ({unites or appareil})")
    construites = []

    def construire(*arguments, **options):
        construites.append((ChaineDImitation(*arguments), options))
        return construites[-1][0]
    monkeypatch.setattr(chaine, "ChaineInspection", construire)
    if traitement == PROCESSUS:                     # un processus neuf ne voit pas le remplacement : il charge l'imitation
        monkeypatch.setattr(copies, "CHAINE", IMITATION)
    from inspection import en_ligne
    tampons = []
    monkeypatch.setattr(en_ligne, "TamponBorne", lambda capacite: tampons.append(TamponBorne(capacite)) or tampons[-1])
    fusion = copies.protocole_du_flux(protocole, etape11)
    brut = banc_flux.rejouer_le_flux(fusion, etape5, traitement, "simultanee", "etape1", "etape2", 0.5, tmp_path / "travail")
    compte = brut["images"]
    assert compte["traitees"] == len(brut["par_image"]) == compte["recues"] - compte["immobiles"] and compte["traitees"] > 30
    assert compte["ecartees_tampon_plein"] == 0 and compte["livrees"] == compte["recues"] and "lots" not in brut
    attendus = {cle: "NOK" if "/NOK/" in cle else "OK" for cle in PASSAGES["test"]}
    execution, _ = flux.execution_du_rapport(brut, attendus, flux.budget_ms(etape5), flux.periode_ms(fusion))
    assert execution["conditions"]["memes_verdicts"] and execution["conditions"]["aucune_image_perdue"]
    arguments = ("etape1", "etape2", "cpu", etape5["moteur"]["taille_etape1"], etape5["moteur"]["taille_etape2"])
    if traitement == REFERENCE:
        # la référence est construite comme aux étapes 11 et 15 : une seule copie, un seul tampon pour les trois caméras
        assert [(c.construite_avec, options) for c, options in construites] == [(arguments, {})]
        assert sum(construites[0][0].appels) == compte["traitees"] and "copies" not in brut and "copies" not in execution
        assert [tampon.capacite for tampon in tampons] == [fusion["flux"]["tampon"]] == [6]
        return
    # une copie par caméra : chaque caméra a son tampon, le tampon de l'étape 11 partagé entre elles
    assert brut["copies"] == execution["copies"] == {"nombre": 3, "dans": fusion["traitements"][traitement]["copies"]}
    assert [tampon.capacite for tampon in tampons] == [protocole["copies"]["tampon_par_camera"]] * 3 == [2, 2, 2]
    assert sum(tampon.deposees for tampon in tampons) == compte["livrees"] and all(tampon.deposees for tampon in tampons)
    # les trois rangs de caméra sont servis, chacun par sa copie
    assert {ligne[1] for ligne in brut["par_image"]} == {0, 1, 2}
    if traitement == FILS:
        # trois chaînes construites dans ce processus, avec les mêmes fichiers; chacune a traité les images d'une caméra
        assert [(c.construite_avec, options) for c, options in construites] == [(arguments, {})] * 3
        assert sorted(sum(c.appels) for c, _ in construites) == sorted(
            sum(1 for ligne in brut["par_image"] if ligne[1] == camera) for camera in range(3))
        assert all(set(c.appels) == {1} and c.echauffements == [1] for c, _ in construites)
    else:
        assert construites == []                    # les copies sont dans leurs processus : aucune n'est construite ici
    # le calcul d'une image va de la remise à la copie au retour du résultat : au moins la durée de la copie d'imitation
    assert min(ligne[3] for ligne in brut["par_image"]) >= 0.9 * ChaineDImitation.DUREE_S * 1000


# ------------------------------------------------------------------ ce que les pages en écriront

A_MESURER = ("*À mesurer : la latence de la livraison de l'image au résultat, les trois caméras livrant ensemble, avec "
             "une copie du moteur par caméra.*")
FICHE_A_MESURER = "*À mesurer : la latence de la livraison au résultat quand chaque caméra a sa copie des deux modèles.*"
NOMS = {REFERENCE: "Une seule copie du moteur", FILS: "Une copie par caméra, dans trois fils",
        PROCESSUS: "Une copie par caméra, dans trois processus"}
GRILLE = "Lecture, selon la grille fixée avant la mesure : "
SUIVI = ("aucune image n'est perdue, les verdicts sont ceux que la référence rend hors ligne et ce 95e centile reste sous "
         "la période d'une caméra (66,7 ms) à chacune des 5 répétitions; il dépasse le budget de 22,2 ms par image à ")


def mesures_des_pages(racine):
    """Les mesures publiées (sans les détections brutes, les détails ni celles de cette étape), copiées dans `racine` :
    les pages s'y remplissent comme dans le dépôt, avec en plus ce que le test y dépose."""
    cible = racine / "resultats"
    if not cible.exists():
        shutil.copytree(RESULTATS, cible, ignore=shutil.ignore_patterns("brut", "*.gz", "copies_du_moteur"))
    return Mesures(resultats=cible)


def deposer(protocole, etape11, etape5, etape10, racine, **imitation):
    """Une mesure d'imitation et sa synthèse, déposées parmi les mesures publiées : (synthèse, mesures des pages)."""
    cible = racine / "resultats"
    mesures_des_pages(racine)
    preparer(protocole, etape11, etape5, cible)
    mesurer(protocole, etape11, etape5, cible, executer=faux_rejeu(**imitation))
    return copies.relire(protocole, etape5, etape10, etape11, cible)[0], mesures_des_pages(racine)


def test_avant_la_mesure_les_pages_disent_a_mesurer(protocole, etape11, etape5, tmp_path):
    mesures, commande_ecrite = mesures_des_pages(tmp_path), f"`{protocole['mesure']['commande']} mesurer`"
    texte, fiche = pages.bloc_journal(mesures, "copies_du_moteur"), pages.bloc_avancees(mesures, "etape17")
    assert texte == f"{A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert fiche == f"{FICHE_A_MESURER} Commande qui produit le fichier manquant : {commande_ecrite}"
    assert "copies_du_moteur" in SECTIONS_JOURNAL and pages._av_copies_du_moteur(mesures) is None
    assert pages.COMMANDES_AVANCEES[17] == f"{protocole['mesure']['commande']} mesurer"
    provenance = pages.bloc_provenance(mesures)
    assert "copies_du_moteur/modeles.json" not in provenance         # rien n'est exporté : aucune fiche de modèles
    for numero in range(1, 6):
        fichiers = (f"`resultats/supervised_all/copies_du_moteur/repetition_{numero}.json, "
                    f"resultats/supervised_all/copies_du_moteur/detail_{numero}.json.gz"
                    + (", resultats/supervised_all/copies_du_moteur/synthese.json`" if numero == 5 else "`"))
        assert f"| {fichiers} | {commande_ecrite} | à mesurer |" in provenance
    # des répétitions sans leur synthèse ne suffisent pas : les pages ne changent pas
    preparer(protocole, etape11, etape5, tmp_path / "resultats")
    mesurer(protocole, etape11, etape5, tmp_path / "resultats")
    mesures = mesures_des_pages(tmp_path)
    assert pages.bloc_journal(mesures, "copies_du_moteur") == texte and pages.bloc_avancees(mesures, "etape17") == fiche


def test_une_mesure_s_ecrit_avec_les_trois_traitements_cote_a_cote(protocole, etape11, etape5, etape10, publie, tmp_path):
    tableau_du_journal = pages.bloc_journal(mesures_des_pages(tmp_path))
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path)
    texte = pages.bloc_journal(mesures, "copies_du_moteur")
    assert texte.startswith(f"**Vérifier.** Sur {synthese['materiel']}, 5 répétitions, toutes avec les mêmes fichiers de "
                            "modèles. Chacune rejoue les 25 passages de test comme le flux de trois caméras qui livrent "
                            "au même instant, une fois avec chaque traitement. De la livraison de l'image au résultat, "
                            "budget de 22,2 ms par image, une image par caméra toutes les 66,7 ms;")
    # la référence rejouée dans les mêmes répétitions d'abord, puis chaque façon de tenir les copies, avec sa lecture
    assert (f"| {NOMS[REFERENCE]} | 14,3 ms | 14,0 à 14,1 ms | 28,6 à 28,7 ms | 42,9 à 43,0 ms | aucune | 5 sur 5 | suivi | "
            f"référence |\n| **{NOMS[FILS]}** | 0,3 ms | 30,0 à 30,1 ms | 30,6 ms | **30,6 ms** | aucune | 5 sur 5 | suivi | "
            f"plus court, budget dépassé |\n| **{NOMS[PROCESSUS]}** | 0,3 ms | 44,0 ms | 44,6 ms | **44,6 ms** | "
            "aucune | 5 sur 5 | suivi | pas plus court |") in texte
    assert ("Avec une copie par caméra, chaque caméra a son tampon, son fil et sa copie des deux modèles : dans le premier "
            "traitement, les copies sont dans le processus du rejeu; dans le second, chacune est dans un processus à "
            "elle, et l'image lui est remise par une mémoire partagée. Aucun lot n'est formé.") in texte
    assert "Lots de chaque répétition" not in texte and "modèles exportés reçoivent" not in texte
    assert ("Une seule copie du moteur : première servie, 14,3 ms; deuxième, 28,6 à 28,7 ms; troisième, 42,9 à 43,0 ms. Une "
            "copie par caméra, dans trois fils : première servie, 30,6 ms; deuxième, 30,6 ms; troisième, 30,6 ms.") in texte
    assert ("Images dont le total reste dans le budget, sur 825 traitées : une seule copie du moteur, 300; une copie par "
            "caméra, dans trois fils, 0; une copie par caméra, dans trois processus, 0.") in texte
    # les rappels des étapes 11 et 15 viennent de leurs synthèses publiées, pas de cette mesure
    e15 = protocole["etape_15"]
    lue = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())["combinaisons"][f"{e15['traitement']}/simultanee"]
    assert ("À l'étape 15, les images d'un instant données en un seul appel aux modèles exportés pour une image donnaient "
            f"{pages._flux_plage(lue['total']['mediane'])} à la médiane et {pages._flux_plage(lue['total']['p95'])} au 95e "
            f"centile, pour un calcul de {pages._flux_plage(lue['calcul']['mediane'])} à la médiane.") in texte
    assert "À l'étape 11, le traitement une image à la fois donnait " in texte
    # à côté, hors de la grille, puis la lecture : celle de l'étape, et celle de chaque traitement
    assert ("Aux instants complets, ceux dont les 3 caméras ont une image traitée (250 instants sur 300), le total est de "
            "28,6 à 28,7 ms à la médiane et de 42,9 à 43,0 ms au 95e centile pour la référence. Une copie par caméra, dans "
            "trois fils : 30,6 ms et 30,6 ms; sur ces seules images, ses 5 95e centiles sont tous sous les 5 de la "
            "référence. Une copie par caméra, dans trois processus : 44,6 ms et 44,6 ms; sur ces seules images, ses 5 95e "
            "centiles ne sont pas tous sous les 5 de la référence.") in texte
    assert texte.index("À côté, hors de la grille") < texte.index(GRILLE)
    assert texte.endswith(
        f"{GRILLE}**plus court avec une copie du moteur par caméra, budget dépassé**. {NOMS[FILS]} : **plus court, budget "
        "dépassé**, les 5 95e centiles du total (30,6 ms) sont tous sous les 5 de la référence (42,9 à 43,0 ms), mesurés "
        f"dans les mêmes répétitions; {SUIVI}chacune des 5 répétitions. {NOMS[PROCESSUS]} : **pas plus court**, les 5 95e "
        "centiles du total (44,6 ms) ne sont pas tous sous les 5 de la référence (42,9 à 43,0 ms), mesurés dans les mêmes "
        f"répétitions et lus à 0,1 ms; {SUIVI}chacune des 5 répétitions.")
    # la fiche du README : la référence, chaque traitement avec sa lecture, puis la lecture de l'étape
    fiche = pages.bloc_avancees(mesures, "etape17")
    assert fiche.endswith(
        "**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 "
        "ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. Une seule copie du moteur : "
        "42,9 à 43,0 ms, puis 28,6 à 28,7 ms. Une copie par caméra, dans trois fils : 30,6 ms, puis 30,6 ms (**plus court, "
        "budget dépassé**). Une copie par caméra, dans trois processus : 44,6 ms, puis 44,6 ms (**pas plus court**). Aucune "
        "image perdue. Aux instants où les 3 caméras ont livré une image, hors de la grille, 95e centile : 42,9 à 43,0 ms "
        f"pour la référence, puis 30,6 ms et 44,6 ms. {GRILLE}**plus court avec une copie du moteur par caméra, budget "
        "dépassé**.")
    assert "temps réel" not in texte + fiche
    # le tableau du journal ne change pas dans cette étape
    assert pages.bloc_journal(mesures) == tableau_du_journal


@pytest.mark.parametrize("imitation, etape, phrases, etat", [
    ({"calcul": {PROCESSUS: 17.0}}, copies.TENU,
     {PROCESSUS: "**tenu**, le 95e centile du total (17,6 ms) reste dans le budget de 22,2 ms à chacune des 5 répétitions, "
                 "aucune image n'est perdue et les verdicts sont ceux que la référence rend hors ligne; la référence, dans "
                 "les mêmes répétitions : 42,9 à 43,0 ms."}, pages.BON),
    ({"calcul": {FILS: 43.0}}, copies.PAS_PLUS_COURT,
     {FILS: "**pas plus court**, les 5 95e centiles du total (43,6 ms) ne sont pas tous sous les 5 de la référence (42,9 à "
            f"43,0 ms), mesurés dans les mêmes répétitions et lus à 0,1 ms; {SUIVI}chacune des 5 répétitions."},
     pages.CRITIQUE),
    # un verdict changé : le traitement n'est pas suivi, et la page dit sa durée sans la donner pour un gain
    ({"calcul": {FILS: 16.0}, "verdicts": {(FILS, 4): {PREMIER_PASSAGE_DEFECTUEUX: "OK"}}}, copies.PAS_PLUS_COURT,
     {FILS: "**non suivi**, les verdicts ne sont pas ceux que la référence rend hors ligne à 1 sur 5 répétitions; son 95e "
            "centile du total est de 16,6 ms, contre 42,9 à 43,0 ms."}, pages.CRITIQUE),
    ({"ecartees": {(FILS, 2): 3}, "calcul": {PROCESSUS: 70.0}}, copies.NON_SUIVI,
     {FILS: "**non suivi**, des images sont perdues à 1 sur 5 répétitions; son 95e centile du total est de 30,6 ms, contre "
            "42,9 à 43,0 ms.",
      PROCESSUS: "**non suivi**, le 95e centile du total (70,6 ms) dépasse la période d'une caméra (66,7 ms) à 5 sur 5 "
                 "répétitions; son 95e centile du total est de 70,6 ms, contre 42,9 à 43,0 ms."}, pages.CRITIQUE),
    ({"echecs": {(PROCESSUS, 3)}}, copies.INCOMPLETE,
     {PROCESSUS: "**incomplète**, 4 sur 5 répétitions sont mesurées pour ce traitement et 5 sur 5 pour la référence : la "
                 "grille ne se lit pas."}, None),
])
def test_chaque_lecture_s_ecrit_sans_etre_adoucie(protocole, etape11, etape5, etape10, tmp_path, imitation, etape, phrases,
                                                  etat):
    synthese, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, **imitation)
    assert synthese["lecture"]["etape"] == etape
    texte, fiche = pages.bloc_journal(mesures, "copies_du_moteur"), pages.bloc_avancees(mesures, "etape17")
    libelle = pages.ETAPE_17["libelles"][etape]
    assert f"{GRILLE}**{libelle}**. {NOMS[FILS]} : " in texte
    for nom, phrase in phrases.items():
        assert f"{NOMS[nom]} : {phrase}" in texte, texte[-900:]
    faits = pages._av_copies_du_moteur(mesures)
    assert set(pages.ETAPE_17["libelles"]) == set(pages.ETAPE_16["libelles"]) == set(copies.LECTURES)
    assert set(pages.ETAPE_17["noms"]) == {REFERENCE, FILS, PROCESSUS} and pages.PLUSIEURS[17] is pages.ETAPE_17
    if etape == copies.INCOMPLETE:
        # une lecture incomplète ne donne ni fiche ni figure : l'étape reste « à mesurer » dans le README
        assert faits is None and fiche.startswith(FICHE_A_MESURER)
        assert ("Exécutions qui ont échoué, publiées avec leur échec : une copie par caméra, dans trois processus (1 "
                "échec).") in texte
        return
    assert (faits["etat"], faits["lecture"]) == (etat, libelle) and fiche.endswith(f"{GRILLE}**{libelle}**.")
    perdues = sum((imitation.get("ecartees") or {}).values())
    assert (f" {perdues} images perdues." if perdues else " Aucune image perdue.") in fiche
    if "verdicts" in imitation:
        # le passage dont le verdict change est compté, et la fiche le dit à côté de la durée
        assert ("Passages où le verdict du flux est celui que la référence rend hors ligne, selon la répétition : une copie "
                "par caméra, dans trois fils, 24 à 25 sur 25.") in texte
        assert "ms (**non suivi**, verdicts changés)." in fiche
        assert [t["memes_verdicts"] for t in faits["traitements"]] == [4, 5]


def test_la_figure_de_l_etape_se_trace_avec_les_faits_de_la_mesure(protocole, etape11, etape5, etape10, tmp_path):
    from scripts import tracer_journal
    _, mesures = deposer(protocole, etape11, etape5, etape10, tmp_path, calcul={PROCESSUS: 17.0})
    faits = json.loads(json.dumps(pages._av_copies_du_moteur(mesures)))
    assert {cle: faits[cle] for cle in ("etat", "lecture", "nom", "repetitions", "budget", "cameras")} == {
        "etat": pages.BON, "lecture": "budget tenu avec une copie du moteur par caméra", "nom": "Core ML INT8",
        "repetitions": 5, "budget": 22.2, "cameras": 3}
    assert faits["reference"]["titre"] == NOMS[REFERENCE] and [t["titre"] for t in faits["traitements"]] == [
        NOMS[FILS], NOMS[PROCESSUS]]
    assert [(t["lecture"], t["etat"], t["plus_court"]) for t in faits["traitements"]] == [
        ("plus court, budget dépassé", pages.ATTENTION, True), ("tenu", pages.BON, True)]
    for nom, chiffres in ((REFERENCE, faits["reference"]), (FILS, faits["traitements"][0]), (PROCESSUS, faits["traitements"][1])):
        valeurs = [attendu(nom, rang, {PROCESSUS: 17.0}) for rang in range(1, 6)]
        assert chiffres["p95"] == chiffres["complets_p95"] == valeurs
    for theme in tracer_journal.THEMES:
        fichier = tmp_path / tracer_journal.FIGURES["etape17"](faits, theme).enregistrer(tmp_path, "etape17", theme)
        assert fichier.stat().st_size > 10_000
    assert pages.TITRES_AVANCEES[17] == "Une copie du moteur par caméra" and 17 in pages.GRILLE_AVANT_LA_MESURE
    assert set(tracer_journal.FIGURES) == {"bilan", *(f"etape{numero}" for numero in pages.FAITS_AVANCEES)}


def test_le_journal_declare_l_etape_avant_sa_mesure(protocole, etape11, etape5, publie):
    mesure = protocole["mesure"]
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    lisezmoi = (RACINE / "README.md").read_text()
    dossier = copies.dossier_des_mesures(protocole, etape5)
    mesuree = (dossier / mesure["synthese"]).exists()
    suite = journal[journal.index("## La suite"):]
    fiche = lisezmoi.split(TITRE)[1].split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    assert f"(../configs/{PROTOCOLE.name})" in journal and "<!-- debut:avancees etape17 -->" in fiche
    # avant la mesure, l'étape est déclarée dans « La suite » et son bloc dit « à mesurer »; ensuite, elle a sa section
    assert ("<!-- debut:journal copies_du_moteur -->" in suite) == (not mesuree) == (17 not in ETAPES_JOURNAL)
    assert journal.count("<!-- debut:journal copies_du_moteur -->") == 1
    if not mesuree:
        assert "L'étape 17 est déclarée" in suite and A_MESURER in suite and f"`{mesure['commande']} mesurer`" in suite
        assert FICHE_A_MESURER in fiche and "(docs/amelioration_continue.md#la-suite)" in fiche
        # rien n'est mesuré d'avance : aucun fichier de l'étape n'est dans le dépôt
        assert not dossier.exists()
        # ce que la déclaration écrit à la main des étapes déjà mesurées se retrouve dans leurs fichiers publiés
        e15 = protocole["etape_15"]
        s = json.loads((publie / e15["dossier"] / e15["synthese"]).read_text())
        seule = s["combinaisons"][f"{REFERENCE}/simultanee"]
        rangs = seule["total_par_rang_de_service"]
        assert "une image attend le calcul des deux autres" in suite and "une image attend le calcul des autres" in fiche
        assert all(a < b < c for a, b, c in zip(rangs["1"], rangs["2"], rangs["3"]))
        assert ("chaque image sortirait comme la première servie aujourd'hui, et l'arithmétique n'écarte pas le "
                "budget; rien ne le garantit non plus") in suite
        assert max(rangs["1"]) < s["budget_ms_par_image"] < min(rangs["2"])
        assert "la machine n'a qu'un moteur neuronal, que les trois copies se partagent" in suite
        assert "la machine n'a qu'un moteur neuronal, que les trois copies se partagent" in fiche
        # les réglages cités sont ceux du protocole
        assert [protocole["traitements"][nom]["copies"] for nom in LUS] == ["fils", "processus"]
        assert "trois copies dans trois fils du même processus; trois copies dans trois processus" in suite
        assert protocole["copies"]["tampon_par_camera"] * protocole["copies"]["nombre"] == etape11["flux"]["tampon"]
        assert "Le tampon de l'étape 11 est partagé entre les trois caméras, aucun lot n'est formé" in suite
        assert "Rien n'est exporté ni réentraîné" in suite and "Rien n'est exporté ni réentraîné" in fiche
        assert "La grille est celle des étapes 15 et 16" in suite and "la lecture de l'étape est la meilleure des deux" in suite
    assert "temps réel" not in suite and "temps réel" not in fiche
    provenance = (RACINE / "docs" / "resultats.md").read_text()
    assert provenance.count(f"`{mesure['commande']} mesurer`") == protocole["repetitions"]["nombre"]
    assert f"`{mesure['commande']} relire`" in (RACINE / "docs" / "reproduire.md").read_text()


def test_les_mesures_publiees_de_l_etape_se_relisent(protocole, etape11, etape5, etape10, publie):
    mesure, dossier = protocole["mesure"], copies.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 17 pas encore mesurée")
    fusion = copies.protocole_du_flux(protocole, etape11)
    publies = flux.rapports_publies(fusion, etape5)
    assert [rapport["numero"] for rapport, _ in publies] == list(range(1, protocole["repetitions"]["nombre"] + 1))
    etape10_lue = flux.lire_l_etape_10(fusion, etape5)
    budget, periode, decimales = flux.budget_ms(etape5), flux.periode_ms(fusion), flux.decimales_de_la_grille(fusion)
    for rapport, detail in publies:
        ecarts, _ = flux.ecarts_avec_le_detail(rapport, detail, etape10_lue["verdicts"], budget, periode, decimales)
        assert ecarts == [], rapport["numero"]
        assert rapport["complete"] and "limite_passages" not in rapport and not rapport["meta"]["code"]["modifie"]
        assert rapport["ordre"] == protocole["ordre"]["repetitions"][rapport["numero"] - 1]
        assert rapport["meta"]["protocole_sha256"] == hashlib.sha256(PROTOCOLE.read_bytes()).hexdigest()
        # les trois traitements chargent les fichiers de l'étape 10
        assert rapport["modeles"] == {REFERENCE: {etape: modele["sha256"]
                                                  for etape, modele in etape10_lue["fiche"]["modeles"][REFERENCE].items()}}
        for execution in rapport["executions"]:
            genre = fusion["traitements"][execution["traitement"]].get("copies")
            if "seuil" in execution:
                assert execution["seuil"] == etape10_lue["seuils"][REFERENCE]
            if genre and execution.get("conditions"):
                assert execution["copies"] == {"nombre": protocole["copies"]["nombre"], "dans": genre}
        assert set(rapport["etat_de_la_machine"]) == {"fenetre_s", *fusion["etat_de_la_machine"]["releves"]}
        assert "/Users/" not in json.dumps(rapport)

    def lue(dossier_lu, fichier):
        return json.loads((publie / dossier_lu / fichier).read_text())
    attendue = copies.synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                               lue(etape11["etape_10"]["dossier"], etape10["mesure"]["synthese"]),
                               lue(protocole["etape_11"]["dossier"], protocole["etape_11"]["synthese"]),
                               lue(protocole["etape_15"]["dossier"], protocole["etape_15"]["synthese"]),
                               [detail for _, detail in publies])
    assert json.loads((dossier / mesure["synthese"]).read_text()) == attendue


def test_ce_que_le_journal_ecrit_a_la_main_de_l_etape_se_retrouve_dans_les_fichiers_publies(protocole, etape11, etape5,
                                                                                           publie):
    """« Réaliser », « Agir », « La suite » et la fiche du README sont écrits à la main, sans durée mesurée : chaque
    constat qu'ils donnent se relit ici dans la synthèse, les rapports et le détail publiés."""
    from inspection.un_seul_appel import COMPLETS, INCOMPLETS
    mesure, dossier = protocole["mesure"], copies.dossier_des_mesures(protocole, etape5)
    if not (dossier / mesure["synthese"]).exists():
        pytest.skip("étape 17 pas encore mesurée")
    s = json.loads((dossier / mesure["synthese"]).read_text())
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    assert journal.count('<a id="{0}" name="{0}"></a>'.format(ETAPES_JOURNAL[17])) == 1
    etape = journal.split(TITRE)[1].split("\n## ")[0].split('\n<a id="')[0]
    planifier = etape.split("**Planifier.**")[1].split("**Réaliser.**")[0]
    realiser = etape.split("**Réaliser.**")[1].split("<!--")[0]
    verifier = etape.split("<!-- debut:journal copies_du_moteur -->")[1].split("<!-- fin:journal -->")[0]
    agir = etape.split("**Agir.**")[1].split("\nCommits : ")[0]
    commits = etape.split("\nCommits : ")[1].split(". Détail")[0]
    suite = journal[journal.index("## La suite"):]
    fiche = (RACINE / "README.md").read_text().split(TITRE)[1]
    fiche = fiche.split("Les étapes à venir s'ajouteront ici")[0].split("\n### ")[0]
    decision = fiche.split("**La décision.**")[1]
    regles = a_plat(PROTOCOLE.read_text())
    prevues, budget = s["repetitions_prevues"], s["budget_ms_par_image"]
    ref, fils, processus = (s["combinaisons"][f"{nom}/{s['lecture']['arrivee']}"] for nom in (REFERENCE, FILS, PROCESSUS))
    publies = flux.rapports_publies(copies.protocole_du_flux(protocole, etape11), etape5)
    details = [detail for _, detail in publies]

    def pieces(detail, traitement):
        execution = next(e for e in detail["executions"] if e["traitement"] == traitement)
        return {tuple(p["sources"]): (p["verdict"], round(p["score"], 2)) for p in execution["pieces"]}

    def seules(detail, traitement):
        """Les images seules à leur instant : [instant, caméra, file, calcul, total]."""
        execution = next(e for e in detail["executions"] if e["traitement"] == traitement)
        par_instant = {}
        for image in execution["images"]:
            par_instant.setdefault(image[0], []).append(image)
        return [images[0] for images in par_instant.values() if len(images) == 1]

    def lu(valeurs):                                                            # les durées se lisent à 0,1 ms
        return [round(x, 1) for x in valeurs]

    def chacune(condition, *series):
        return all(condition(*valeurs) for valeurs in zip(*series, strict=True))
    # la lecture, telle quelle : la grille retient les deux façons de tenir les copies
    libelle = "plus court avec une copie du moteur par caméra, budget dépassé"
    assert s["lecture"]["etape"] == lot_exporte.PLUS_COURT and s["lecture"]["retenus"] == [FILS, PROCESSUS]
    for nom in LUS:
        assert s["lecture"]["traitements"][nom] == {"plus_court": True, "lecture": lot_exporte.PLUS_COURT}
    assert agir.strip().startswith("Plus court avec une copie du moteur par caméra, budget dépassé.")
    assert f"**{libelle}**" in verifier and f"**{libelle}**" in fiche
    for copie in (fils, processus):
        assert max(lu(copie["total"]["p95"])) < min(lu(ref["total"]["p95"]))
    assert "pour chacune, ses cinq valeurs sont toutes sous les cinq de la référence" in agir
    # « réduit de près de moitié » dans trois processus, « d'un peu moins d'un cinquième » dans trois fils
    assert chacune(lambda a, b: 0.5 < a / b < 0.55, processus["total"]["p95"], ref["total"]["p95"])
    assert chacune(lambda a, b: 0.8 < a / b < 0.84, fils["total"]["p95"], ref["total"]["p95"])
    assert "Dans trois processus, ce 95e centile est réduit de près de moitié" in agir
    assert "dans trois fils d'un même processus, d'un peu moins d'un cinquième" in agir
    assert "le 95e centile du total réduit de près de moitié" in decision
    # « le flux est suivi des deux façons », le même verdict et le même score pour chaque pièce
    for copie in (ref, fils, processus):
        conditions = copie["conditions"]
        assert copie["lecture"] == flux.SUIVI and copie["mesurees"] == prevues and copie["echecs"] == 0
        assert conditions["aucune_image_perdue"] == conditions["memes_verdicts"] == prevues
        assert conditions["avant_l_image_suivante"] == prevues and conditions["budget_par_image"] == 0
    for detail in details:
        assert pieces(detail, FILS) == pieces(detail, PROCESSUS) == pieces(detail, REFERENCE)
        assert len(pieces(detail, REFERENCE)) == s["passages"]
    assert "Le flux est suivi des deux façons" in agir
    assert "les trois traitements rendent le même verdict, celui que ce moteur rend hors ligne, avec le même score" in agir
    assert "mêmes verdicts, mêmes scores" in decision
    # le budget ne tient à aucune répétition, d'aucune façon; dans trois processus, il manque cinq millisecondes environ
    assert "Le budget par image ne tient à aucune répétition, d'aucune façon" in agir
    assert all(4.5 < p95 - budget < 6.0 for p95 in processus["total"]["p95"])
    assert "dans trois processus, le 95e centile le dépasse encore de cinq millisecondes environ" in agir
    assert "Le budget n'est pas tenu" in decision
    # l'ordre de sortie : avec une seule copie, trente millisecondes de la première à la troisième; dans trois
    # processus, moins de six, la première à peine plus tard, la deuxième et la troisième bien plus tôt
    rangs, ensemble = ref["total_par_rang_de_service"], processus["total_par_rang_de_service"]
    assert max(lu(rangs["1"])) <= budget < min(lu(rangs["2"])) < max(lu(rangs["2"])) < min(lu(rangs["3"]))
    assert chacune(lambda premiere, troisieme: 29.0 < troisieme - premiere < 32.0, rangs["1"], rangs["3"])
    assert "trente millisecondes environ séparent la première de la troisième" in agir
    assert chacune(lambda premiere, deuxieme, troisieme: premiere < deuxieme < troisieme < premiere + 6.0,
                   ensemble["1"], ensemble["2"], ensemble["3"])
    assert "les trois sortent à moins de six millisecondes les unes des autres" in agir
    assert chacune(lambda a, b: 0 < a - b < 3.0, ensemble["1"], rangs["1"])
    assert chacune(lambda a, b: b - a > 10.0, ensemble["2"], rangs["2"])
    assert chacune(lambda a, b: b - a > 20.0, ensemble["3"], rangs["3"])
    assert ("la première sort moins de trois millisecondes plus tard qu'avec une seule copie, la deuxième gagne plus de "
            "dix millisecondes et la troisième plus de vingt") in agir
    # à la médiane, le total passe sous le budget; près de deux images sur trois y restent, contre un peu plus d'une
    assert max(lu(processus["total"]["mediane"])) < budget < min(lu(ref["total"]["mediane"]))
    assert chacune(lambda dedans, traitees: 0.6 < dedans / traitees < 0.7,
                   processus["images_sous_le_budget"], processus["images"]["traitees"])
    assert chacune(lambda dedans, traitees: 1 / 3 < dedans / traitees < 0.4,
                   ref["images_sous_le_budget"], ref["images"]["traitees"])
    assert ("À la médiane, le total passe sous le budget à chaque répétition, et près de deux images sur trois y "
            "restent, alors qu'un peu plus d'une sur trois y restait") in agir
    # le calcul d'une image s'allonge d'un tiers environ dans trois processus, et double à peu près dans trois fils
    assert "On s'attend donc à ce que le calcul d'une image, pris seul, s'allonge quand trois copies travaillent" in regles
    assert chacune(lambda a, b: 1.25 < a / b < 1.4, processus["calcul"]["mediane"], ref["calcul"]["mediane"])
    assert chacune(lambda a, b: 1.9 < a / b < 2.1, fils["calcul"]["mediane"], ref["calcul"]["mediane"])
    assert "s'allonge d'un tiers environ quand les trois copies travaillent ensemble dans trois processus" in agir
    assert "Dans trois fils d'un même processus, le calcul d'une image double à peu près" in agir
    assert "le calcul d'une image s'allonge quand les trois copies travaillent ensemble" in decision
    assert "La machine n'a qu'un moteur neuronal, que les trois copies se partagent" in regles
    assert "La mesure ne dit pas ce qui allonge le calcul" in agir and "la part de chacun n'est pas mesurée" in agir
    assert "dans un processus Python, un seul fil exécute du code Python à la fois" in regles
    assert "la mesure ne la démontre pas, elle montre l'écart entre les deux façons" in agir
    # dans trois fils : le dernier résultat dix millisecondes plus tôt, le premier dix plus tard, la médiane monte
    en_fils = fils["total_par_rang_de_service"]
    assert chacune(lambda a, b: a < b, en_fils["3"], rangs["3"])
    assert chacune(lambda a, b: 9.5 < b - a < 11.5, en_fils["3"], rangs["3"])
    assert chacune(lambda a, b: 9.0 < a - b < 10.5, en_fils["1"], rangs["1"])
    assert chacune(lambda a, b: 0.5 < a - b < 1.6, fils["total"]["mediane"], ref["total"]["mediane"])
    assert "dix millisecondes plus tôt environ pour le dernier" in agir
    assert "la première image servie y perd dix millisecondes environ" in agir
    assert "la médiane du total monte d'une milliseconde environ" in agir
    # le constat à côté dit la même chose; ici rien n'attend un lot
    assert s["instants_complets"]["plus_court"] == {FILS: True, PROCESSUS: True}
    assert "les cinq 95e centiles de chaque façon de tenir les copies sont aussi tous sous ceux de la référence" in agir
    for copie in (fils, processus):
        assert max(copie["instants"][INCOMPLETS]["file"]["mediane"]) < 1.0
        assert max(copie["file"]["mediane"]) < 1.0
    assert "ici rien n'attend un lot, et leurs images ne sont pas retardées pour cela" in regles
    assert "les images des instants incomplets ne sont pas retardées dans la file" in agir
    # une image seule à son instant se calcule à peu près dans le même temps avec les trois traitements; dans trois
    # processus, le 95e centile des instants incomplets dépasse celui des instants complets, et cette queue est déjà
    # là avec une seule copie
    for detail in details:
        calculs = {nom: [image[3] for image in seules(detail, nom)] for nom in (REFERENCE, FILS, PROCESSUS)}
        totaux = {nom: [image[4] for image in seules(detail, nom)] for nom in (REFERENCE, PROCESSUS)}
        assert len({len(valeurs) for valeurs in calculs.values()}) == 1
        medianes = [float(np.median(valeurs)) for valeurs in calculs.values()]
        centiles = [float(np.percentile(valeurs, 95)) for valeurs in calculs.values()]
        assert max(medianes) - min(medianes) < 1.5 and max(centiles) - min(centiles) < 2.0
        assert abs(float(np.percentile(totaux[PROCESSUS], 95)) - float(np.percentile(totaux[REFERENCE], 95))) < 1.5
    assert ("son calcul prend à peu près le même temps avec les trois traitements, à la médiane comme au 95e "
            "centile") in agir
    assert chacune(lambda a, b: a - b > 2.0, processus["instants"][INCOMPLETS]["total"]["p95"],
                   processus["instants"][COMPLETS]["total"]["p95"])
    assert ("le 95e centile des instants incomplets est pourtant plus long que celui des instants complets, à chaque "
            "répétition") in agir
    assert "cette queue est déjà là avec une seule copie, elle ne vient pas des copies" in agir
    # « la référence […] retrouve à moins d'une milliseconde la médiane et le 95e centile que l'étape 11 a publiés »
    rappel = s["etape_11"]["total"]
    for duree in ("mediane", "p95"):
        assert max(ref["total"][duree]) - rappel[duree]["min"] < 1.0 and rappel[duree]["max"] - min(ref["total"][duree]) < 1.0
    assert "retrouve à moins d'une milliseconde la médiane et le 95e centile que l'étape 11 a publiés" in agir
    # des deux pistes, celle-ci raccourcit le plus : plus de dix millisecondes sous l'export retenu à l'étape 16
    etape16 = tomllib.loads((PROTOCOLE.parent / "lot_exporte.toml").read_text())["mesure"]
    s16 = json.loads((publie / etape16["dossier"] / etape16["synthese"]).read_text())
    assert s16["lecture"]["retenus"] == ["coreml_int8_tours3"] and s16["lecture"]["etape"] == lot_exporte.PLUS_COURT
    tours3 = s16["combinaisons"][f"coreml_int8_tours3/{s16['lecture']['arrivee']}"]
    assert max(processus["total"]["p95"]) < min(tours3["total"]["p95"]) - 10
    assert ("le 95e centile est sous celui du modèle exporté pour trois images de l'étape 16, de plus de dix "
            "millisecondes") in agir
    dates16 = [json.loads((publie / etape16["dossier"] / etape16["rapport"].format(numero=n)).read_text())["meta"]
               for n in range(1, prevues + 1)]
    dates17 = [rapport["meta"] for rapport, _ in publies]
    assert max(meta["fin"] for meta in dates16) <= min(meta["date"] for meta in dates17)
    assert {meta["date"][:10] for meta in dates16 + dates17} == {dates17[0]["date"][:10]}
    assert "l'une à la suite de l'autre, le même soir, sans partager leurs répétitions" in agir
    assert "le rapprochement reste une indication" in agir
    # ce qui suit la mesure, comme le protocole le fixait : proposée dans trois processus, rien n'est adopté
    assert ("une copie du moteur par caméra, tenue de la façon que la grille retient, est proposée pour l'inspection en "
            "direct avec Core ML") in regles
    assert chacune(lambda a, b: a < b, processus["total"]["p95"], fils["total"]["p95"])
    assert ("une copie du moteur par caméra est proposée pour l'inspection en direct avec Core ML, tenue dans trois "
            "processus : la grille retient les deux façons, et celle-ci a le 95e centile le plus court à chaque "
            "répétition") in agir
    assert "En faire le traitement des mesures publiées serait une étape à elle, décidée à part" in agir
    assert "le tableau du journal ne changent pas dans cette étape" in agir
    assert "dans trois processus, est proposée pour l'inspection en direct avec Core ML" in decision
    assert "L'adopter serait une autre étape." in decision
    assert f"(docs/amelioration_continue.md#{ETAPES_JOURNAL[17]})" in decision
    # les réglages cités sont ceux du protocole; ce que l'étape ne dit pas est dit
    assert [protocole["traitements"][nom]["copies"] for nom in LUS] == ["fils", "processus"]
    assert "trois copies dans trois fils du même processus; trois copies dans trois processus" in planifier
    assert protocole["copies"]["tampon_par_camera"] * protocole["copies"]["nombre"] == etape11["flux"]["tampon"]
    assert "Le tampon de l'étape 11 est partagé entre les trois caméras, aucun lot n'est formé" in planifier
    assert "Rien n'est exporté ni réentraîné" in planifier and "Rien n'a été exporté" in realiser
    assert "ce que trois copies coûtent au reste du poste" in agir and "Aucune caméra n'est branchée" in agir
    assert "ici, l'image passe du processus du rejeu à celui de la copie, et ce passage est compté" in agir
    # la chaîne n'est dite temps réel nulle part : la seule mention est la négation
    assert agir.count("temps réel") == 1 and "La chaîne n'est pas présentée comme temps réel." in agir
    assert "temps réel" not in planifier + realiser + verifier + suite + fiche
    # « Réaliser » : l'ordre écrit, quinze exécutions, aucune interrompue ni en échec, le commit noté par les rapports
    assert [rapport["ordre"] for rapport, _ in publies] == protocole["ordre"]["repetitions"]
    assert sum(len(rapport["executions"]) for rapport, _ in publies) == 15
    assert all(rapport["complete"] and not rapport["meta"]["code"]["modifie"] for rapport, _ in publies)
    code = {rapport["meta"]["code"]["commit"] for rapport, _ in publies}
    assert len(code) == 1 and f"code [`{code.pop()[:7]}`]" in commits and "protocole [`" in commits
    assert "chaque rapport note le commit du code, celui de la commande publiée, sans modification" in realiser
    assert "les quinze exécutions ont suivi l'ordre écrit dans le protocole" in realiser
    assert s["repetitions_mesurees"] == prevues and s["memes_modeles"] is True and not list(dossier.glob("*abandonnee*"))
    assert "Aucune répétition n'a été interrompue et aucune exécution n'a échoué." in realiser
    assert f"`{mesure['commande']} relire`" in realiser
    assert "à la suite de celle de l'étape 16, sans rien d'autre entre les deux" in realiser
    # « La suite » ne déclare plus d'étape : deux traitements sont proposés, aucun n'est adopté, le budget ne tient pas
    assert "Aucune étape n'est déclarée pour l'instant." in suite and "est déclarée :" not in suite
    assert "L'étape 17 est déclarée" not in suite and "<!-- debut:journal" not in suite
    assert min(tours3["total"]["p95"]) > budget and tours3["conditions"]["memes_verdicts"] == prevues
    assert ("Chacune a un traitement qui raccourcit le 95e centile du total sans changer les verdicts, et aucun ne tient "
            "le budget par image") in suite
    assert ("l'export où chaque image traverse le réseau à son tour, et une copie du moteur par caméra dans trois "
            "processus, celle des deux qui raccourcit le plus") in suite
    assert "sans qu'aucun soit adopté" in suite and "la chaîne publiée, ses mesures et le tableau ne changent pas" in suite
    etape12 = tomllib.loads((PROTOCOLE.parent / "moins_de_pixels.toml").read_text())["mesure"]
    lecture12 = json.loads((publie / etape12["dossier"] / etape12["synthese"]).read_text())["lecture"]
    assert (lecture12["chaine"], lecture12["memes_verdicts"], lecture12["etape"]) == ("320_640", True,
                                                                                    "plus_rapide_budget_depasse")
    assert ("la chaîne dont l'étape 1 passe à 320 px, que l'étape 12 a mesurée plus rapide avec les mêmes "
            "verdicts") in suite
    assert "Ni l'une ni l'autre n'a été mesurée, et rien ne dit qu'elles suffisent." in suite
