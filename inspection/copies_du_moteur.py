"""Une copie du moteur par caméra : l'étape 17 du journal (configs/copies_du_moteur.toml).

Aux étapes 11 et 15, une seule copie des deux modèles sert les trois caméras : les trois images livrées au même
instant passent l'une après l'autre, ou ensemble dans un appel qui coûte presque trois calculs. Ici, chaque caméra a
sa copie des deux modèles, les mêmes fichiers Core ML, et son fil : l'image d'une caméra n'attend plus le calcul des
images des deux autres. Le même flux est rejoué de trois façons : une image à la fois avec une seule copie, la
référence; trois copies dans trois fils du même processus; trois copies dans trois processus. Rien n'est exporté.

  - Copies : les copies du moteur d'un rejeu, une par caméra. Dans un fil, la copie est appelée directement. Dans un
    processus, l'image lui est remise par une mémoire partagée et le résultat revient par un tuyau : cette remise
    fait partie du calcul relevé.
  - servir : la boucle du rejeu quand chaque caméra a sa copie. Un fil par caméra retire les images de sa caméra,
    les fait admettre par la chaîne en ligne, les donne à sa copie et rend le résultat à la chaîne en ligne, qui
    reste la seule à tenir l'état de la pièce.
  - mesurer : les répétitions du protocole, avec la fonction de l'étape 11 (inspection.flux.mesurer). Une
    répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et refaite.
  - synthese : les répétitions côte à côte, les quatre conditions de l'étape 11 pour chaque traitement, la grille de
    l'étape 15 pour chaque façon de tenir les copies face à la référence, et la lecture de l'étape; à côté, hors de
    la grille, les durées des instants complets. Une fonction pure : elle ne lit que les rapports et leur détail.
  - relire : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse.

Le flux, la chaîne, les modèles, les seuils et les verdicts hors ligne sont ceux des étapes 10 et 11 : aucun de leurs
fichiers n'est réécrit, tout s'écrit dans resultats/<découpage>/copies_du_moteur/.
"""
import importlib
import json
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from . import flux, repetitions
from .chemins import EXECUTIONS, RACINE, RESULTATS
# la grille, ses lectures et la lecture de plusieurs traitements face à la même référence : celles des étapes 15 et 16
from .lot_exporte import (LECTURES, ORDRE_DES_LECTURES, combinaison, lecture_de_l_etape, lire_plusieurs_traitements,
                          rappel_de_l_etape_15, traitements)
from .un_seul_appel import INCOMPLETE, NON_SUIVI, PAS_PLUS_COURT, PLUS_COURT, TENU, rappel_de_l_etape_11

PROTOCOLE = RACINE / "configs" / "copies_du_moteur.toml"
COMMANDE = RACINE / "scripts" / "banc_copies_du_moteur.py"
FILS, PROCESSUS = "fils", "processus"
GENRES = (FILS, PROCESSUS)                         # les deux façons de tenir une copie par caméra
CHAINE = "inspection.chaine:ChaineInspection"      # ce que chaque copie construit, écrit « module:nom »
DELAI_D_UNE_COPIE_S = 120                          # le chargement des deux modèles, ou une réponse : au-delà, échec
Arret = flux.Arret


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 17, puis ceux des étapes 11, 5 et 10) : le premier ne redéfinit rien de ce que fixent
    les trois autres."""
    import tomllib
    protocole = tomllib.loads(Path(chemin).read_text())
    return (protocole, *flux.charger_protocoles(Path(chemin).parent / protocole["etape_11"]["protocole"]))


def protocole_du_flux(protocole, etape11):
    """Le protocole que lisent les fonctions de l'étape 11 (inspection.flux), pour cette étape : son flux, sa chaîne,
    ses étapes 5 et 10, son état de la machine, sa précision et son traitement une image à la fois, tels quels; de
    cette étape, le dossier des mesures, les traitements à une copie par caméra, les répétitions et leur ordre. Une
    seule arrivée."""
    e11, t = protocole["etape_11"], protocole["traitements"]
    reference, arrivee = t["reference"], e11["arrivee"]
    if reference != e11["traitement"] or reference not in etape11["traitements"]["noms"]:
        raise Arret(f"la référence « {reference} » n'est pas le traitement que la grille de l'étape 11 lisait")
    if arrivee not in etape11["arrivees"]["noms"]:
        raise Arret(f"l'arrivée « {arrivee} » n'est pas une arrivée de l'étape 11")
    for nom in t["lus"]:
        if t[nom].get("copies") not in GENRES:
            raise Arret(f"le traitement « {nom} » ne dit pas comment tenir ses copies ({' ou '.join(GENRES)})")
        if t[nom]["moteur"] != etape11["traitements"][reference]["moteur"]:
            raise Arret(f"le traitement « {nom} » ne garde pas les modèles de la référence")
        if t[nom]["lot_max"] != 1:
            raise Arret(f"le traitement « {nom} » forme des lots : chaque copie traite une image à la fois")
    cameras, tampon = etape11["flux"]["cameras"], etape11["flux"]["tampon"]
    if protocole["copies"]["nombre"] != cameras:
        raise Arret(f"{protocole['copies']['nombre']} copies pour {cameras} caméras : il en faut une par caméra")
    if protocole["copies"]["tampon_par_camera"] != tampon // cameras:
        raise Arret(f"le tampon de chaque caméra n'est pas celui de l'étape 11 ({tampon} images) partagé entre "
                    f"{cameras} caméras")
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


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : le journal et la file de révision de chaque rejeu, les essais."""
    return EXECUTIONS / "copies_du_moteur"


# ------------------------------------------------------------------ une copie du moteur

def _fabrique(reference):
    module, nom = reference.split(":")
    return getattr(importlib.import_module(module), nom)


class CopieDansUnFil:
    """Une copie des deux modèles dans le processus du rejeu : le fil de sa caméra l'appelle directement."""

    def __init__(self, arguments, fabrique=None):
        self.chaine = _fabrique(fabrique or CHAINE)(*arguments)

    def attendre(self):
        """Les modèles sont chargés : rend les noms des défauts."""
        return list(self.chaine.noms_defaut)

    def echauffer(self, image):
        self.chaine.echauffer(image, 1)

    def traiter(self, pixels):
        return self.chaine.traiter(pixels)

    def fermer(self):
        pass


def _servir_une_copie(tuyau, arguments, fabrique):
    """Le processus d'une copie : charge ses deux modèles, puis répond à chaque demande du rejeu. L'image est lue
    dans la mémoire partagée que la demande nomme, sans être recopiée; le résultat repart par le tuyau."""
    from multiprocessing import shared_memory

    import numpy as np
    blocs = {}
    try:
        chaine = _fabrique(fabrique)(*arguments)
        tuyau.send(("pret", list(chaine.noms_defaut)))
        while True:
            demande, nom, forme = tuyau.recv()
            if demande == "fin":
                break
            if nom not in blocs:
                for ancien in list(blocs):
                    blocs.pop(ancien).close()
                blocs[nom] = shared_memory.SharedMemory(name=nom)
            pixels = np.ndarray(forme, dtype=np.uint8, buffer=blocs[nom].buf)
            if demande == "echauffer":
                chaine.echauffer(pixels, 1)
                reponse = ("fait", None)
            else:
                reponse = ("resultat", chaine.traiter(pixels))
            del pixels                              # la mémoire partagée ne se ferme pas tant qu'une vue la tient
            tuyau.send(reponse)
    except EOFError:                                # le rejeu est parti sans dire « fin »
        pass
    except BaseException:  # noqa: BLE001  (tout échec est dit au rejeu, qui s'arrête)
        try:
            tuyau.send(("echec", traceback.format_exc(limit=8)))
        except OSError:
            pass
    finally:
        for bloc in blocs.values():
            try:
                bloc.close()
            except BufferError:
                pass


class CopieDansUnProcessus:
    """Une copie des deux modèles dans un processus à elle. Le fil de sa caméra y dépose l'image dans une mémoire
    partagée, puis attend le résultat : pendant ce temps, il laisse la main aux fils des autres caméras."""

    def __init__(self, arguments, fabrique=None, delai=DELAI_D_UNE_COPIE_S):
        import multiprocessing
        contexte = multiprocessing.get_context("spawn")         # un processus neuf, qui charge ses propres modèles
        self.tuyau, autre_bout = contexte.Pipe()
        self.processus = contexte.Process(target=_servir_une_copie, daemon=True,
                                          args=(autre_bout, tuple(str(a) if isinstance(a, Path) else a for a in arguments),
                                                fabrique or CHAINE))
        self.processus.start()
        autre_bout.close()
        self.delai, self.bloc = delai, None

    def _reponse(self, attendue):
        try:
            if not self.tuyau.poll(self.delai):
                raise RuntimeError(f"une copie du moteur ne répond pas après {self.delai} s")
            genre, valeur = self.tuyau.recv()
        except (EOFError, OSError):
            self.processus.join(5)
            raise RuntimeError(f"le processus d'une copie du moteur s'est arrêté (code {self.processus.exitcode})") from None
        if genre == "echec":
            raise RuntimeError(f"une copie du moteur a échoué :\n{valeur}")
        if genre != attendue:
            raise RuntimeError(f"une copie du moteur a répondu « {genre} » au lieu de « {attendue} »")
        return valeur

    def attendre(self):
        """Attend que le processus ait chargé ses deux modèles : rend les noms des défauts."""
        return self._reponse("pret")

    def _demander(self, demande, pixels, attendue):
        from multiprocessing import shared_memory

        import numpy as np
        pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
        if self.bloc is None or self.bloc.size < pixels.nbytes:
            self._rendre_la_memoire()
            self.bloc = shared_memory.SharedMemory(create=True, size=pixels.nbytes)
        np.ndarray(pixels.shape, dtype=np.uint8, buffer=self.bloc.buf)[...] = pixels
        self.tuyau.send((demande, self.bloc.name, pixels.shape))
        return self._reponse(attendue)

    def echauffer(self, image):
        self._demander("echauffer", image, "fait")

    def traiter(self, pixels):
        return self._demander("traiter", pixels, "resultat")

    def _rendre_la_memoire(self):
        if self.bloc is not None:
            self.bloc.close()
            self.bloc.unlink()
            self.bloc = None

    def fermer(self):
        try:
            self.tuyau.send(("fin", None, None))
        except OSError:
            pass
        self.processus.join(10)
        if self.processus.is_alive():
            self.processus.terminate()
            self.processus.join(5)
        self.tuyau.close()
        self._rendre_la_memoire()


class Copies:
    """Les copies du moteur d'un rejeu, une par caméra, dans l'ordre des caméras. `arguments` : ceux de la chaîne
    (les deux fichiers de modèles, l'appareil, les deux tailles), les mêmes pour chaque copie."""

    def __init__(self, genre, nombre, arguments, fabrique=None):
        if genre not in GENRES:
            raise Arret(f"façon de tenir les copies inconnue : « {genre} » ({' ou '.join(GENRES)})")
        classe = CopieDansUnFil if genre == FILS else CopieDansUnProcessus
        self.genre, self.copies = genre, []
        try:
            for _ in range(nombre):                 # les processus démarrent tous avant d'attendre le premier
                self.copies.append(classe(arguments, fabrique))
            self.noms_defaut = [copie.attendre() for copie in self.copies][0]
        except BaseException:
            self.fermer()
            raise

    def __len__(self):
        return len(self.copies)

    def __getitem__(self, rang):
        return self.copies[rang]

    def echauffer(self, image, lot_max=1):
        """Premiers appels de chaque copie, avant le départ du flux et hors mesure : toutes en même temps, comme
        elles calculeront dans le flux."""
        echecs = []

        def echauffer(copie):
            try:
                copie.echauffer(image)
            except BaseException:  # noqa: BLE001
                echecs.append(traceback.format_exc(limit=8))
        fils = [threading.Thread(target=echauffer, args=(copie,)) for copie in self.copies]
        for fil in fils:
            fil.start()
        for fil in fils:
            fil.join()
        if echecs:
            raise RuntimeError(f"l'échauffement d'une copie du moteur a échoué :\n{echecs[0]}")

    def fermer(self):
        for copie in self.copies:
            copie.fermer()


def servir(chaine, copies, tampons, cameras, releves, horloge=time.perf_counter, attente=0.02, notes=None):
    """La boucle du rejeu quand chaque caméra a sa copie du moteur; rend la main quand les caméras n'ont plus rien à
    livrer et que tout est traité. `chaine` : la chaîne en ligne (inspection.en_ligne.InspectionEnLigne); `copies`,
    `tampons`, `cameras` : la copie, le tampon et le fil de livraison de chaque caméra, dans le même ordre.

    Un fil par caméra retire les images de son tampon une à une, les fait admettre par la chaîne en ligne (ordre,
    ligne arrêtée), donne chaque image admise à sa copie et rend le résultat à la chaîne en ligne. Le fil qui appelle
    surveille : quand aucune image n'attend ni n'est en calcul, il laisse la chaîne en ligne rendre le verdict d'une
    pièce sortie, comme la boucle à une seule copie le fait quand son tampon est vide.

    `releves` reçoit, pour chaque image traitée et dans l'ordre où la chaîne en ligne reçoit les résultats : (instant,
    rang de la caméra, attente dans le tampon en ms, calcul en ms). Le calcul va de la remise de l'image à la copie
    au retour de son résultat. `notes` (étape 19 du journal) : une liste qui reçoit, dans le même ordre, les durées
    que la copie a relevées elle-même pour chaque image."""
    verrou, finies, echecs = threading.Lock(), [0] * len(copies), []

    def servir_une_camera(rang):
        tampon, copie = tampons[rang], copies[rang]
        try:
            while True:
                lot = tampon.retirer(1, attente=attente)
                if not lot:
                    if tampon.fermee:
                        return
                    continue
                retrait = horloge()
                for image in chaine.admettre(lot):
                    debut = horloge()
                    resultat = copie.traiter(image.pixels)
                    calcul = (horloge() - debut) * 1000
                    with verrou:
                        chaine.rendre([image], [resultat])
                        releves.append((image.numero, rang, (retrait - image.instant) * 1000, calcul))
                        if notes is not None:
                            notes.append(resultat.get("ms"))
                finies[rang] += len(lot)
        except BaseException:  # noqa: BLE001  (dit au fil qui surveille, qui arrête le rejeu)
            echecs.append(traceback.format_exc(limit=8))

    fils = [threading.Thread(target=servir_une_camera, args=(rang,), daemon=True, name=f"copie {rang + 1}")
            for rang in range(len(copies))]
    for fil in fils:
        fil.start()
    try:
        while True:
            time.sleep(attente)
            if echecs:
                raise RuntimeError(f"le fil d'une caméra s'est arrêté :\n{echecs[0]}")
            if not all(fil.is_alive() for fil in fils):
                raise RuntimeError("le fil d'une caméra s'est arrêté avant la fin du flux")
            livraison_finie = not any(camera.is_alive() for camera in cameras)
            # rien n'attend et rien n'est en calcul : chaque image déposée est traitée, ou écartée par le tampon plein
            if all(tampon.deposees - tampon.ecartees == finie for tampon, finie in zip(tampons, finies)):
                with verrou:
                    chaine.verifier_fin()
                if livraison_finie:
                    return
    finally:
        for tampon in tampons:
            tampon.fermer()
        for fil in fils:
            fil.join(DELAI_D_UNE_COPIE_S)


# ------------------------------------------------------------------ la mesure

def executer_dans_un_processus(protocole_flux, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
    """Un rejeu du flux, dans un processus à lui (scripts/banc_copies_du_moteur.py executer) : rend ce qu'il a relevé.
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


def mesurer(protocole, etape5, etape11, racine=RESULTATS, limite=None, travail=None, dossier_poids=None,
            executer=executer_dans_un_processus, relever=repetitions.etat_de_la_machine,
            verifier=repetitions.verifier_les_modeles, chemin=PROTOCOLE):
    """Les répétitions du protocole, avec la fonction de mesure de l'étape 11 : elle relève l'état de la machine,
    vérifie l'empreinte des modèles avant chaque répétition, suit l'ordre écrit, ne refait jamais une répétition
    complète et met de côté une répétition interrompue. Avec `limite`, c'est un essai, écrit hors des mesures
    publiées. Rend les rapports des répétitions mesurées dans cet appel."""
    return flux.mesurer(protocole_du_flux(protocole, etape11), etape5, racine, limite, travail or dossier_de_travail(),
                        dossier_poids, executer, relever, verifier, chemin)


# ------------------------------------------------------------------ la synthèse

def synthese(protocole, etape5, etape11, rapports, etape_10=None, etape_11=None, etape_15=None, details=None,
             chemin=PROTOCOLE):
    """Les répétitions côte à côte et la grille de lecture. La synthèse de l'étape 11 fait le tableau des traitements,
    avec ses quatre conditions; la lecture de plusieurs traitements face à la même référence est celle de l'étape 16
    (inspection.lot_exporte) : la grille de l'étape 15 pour chacun, la lecture de l'étape, la meilleure, et, à côté,
    les durées par instant. Cette étape y ajoute, pour chaque traitement, le nombre de copies et la façon de les
    tenir. `etape_10`, `etape_11`, `etape_15` : les synthèses publiées de ces étapes, rappelées à côté; `details` :
    le détail publié de chaque rapport, dans le même ordre, d'où viennent les durées par instant. Rien ne dépend du
    moment où la synthèse est faite : relue, elle redonne le même fichier."""
    fusion = protocole_du_flux(protocole, etape11)
    resultat = flux.synthese(fusion, etape5, rapports, None, etape_10, chemin)
    if resultat.get("materiel_de_la_reference") is None:
        resultat.pop("materiel_de_la_reference", None)      # aucun traitement de cette étape n'utilise les poids PyTorch
    lire_plusieurs_traitements(resultat, protocole, fusion, rapports, details)
    for c in resultat["combinaisons"].values():
        copies = fusion["traitements"][c["traitement"]].get("copies")
        c["copies"] = {"nombre": protocole["copies"]["nombre"], "dans": copies} if copies else {"nombre": 1}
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
    attendus, verifies = flux.lire_l_etape_10(fusion, etape5, racine)["verdicts"], 0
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
                        [detail for _, detail in publies], chemin)
    (dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["synthese"]).write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
