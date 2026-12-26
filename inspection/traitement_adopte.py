"""L'adoption du traitement : l'étape 22 du journal (configs/traitement_adopte.toml).

Les étapes 17 à 20 ont construit un traitement pour une ligne dont les trois caméras livrent ensemble : une copie des
deux modèles par caméra dans trois processus, l'étape 1 à 320 px, le recadrage calculé sur plusieurs fils. L'étape 21
l'a confirmé dans les 4 plis officiels. Ici, le rejeu des mesures est fixé, celui qui décode l'image suivante une
demi-période après la livraison, et le flux des trois caméras est rejoué de trois façons sur le découpage principal :
le point de départ, l'inspection en direct de l'étape 0 avec PyTorch par lots; la chaîne publiée avec Core ML, une
seule copie; et le traitement, que la grille lit. Puis la commande d'inspection en direct est lancée une fois avec le
traitement : c'est le contrôle.

  - protocole_du_flux : le protocole que lisent les fonctions de l'étape 11, tiré de celui de l'étape 20.
  - lire_les_modeles_et_les_verdicts : pour chaque moteur, la fiche de ses deux fichiers, son seuil et ses verdicts
    hors ligne : ceux de l'étape 10 pour les deux références, ceux de l'étape 12 pour la chaîne du traitement.
  - mesurer : les répétitions du protocole, avec la fonction de l'étape 11 (inspection.flux.mesurer).
  - pour_la_commande : ce que l'inspection en direct lit pour lancer le traitement (scripts/inspecter_en_direct.py,
    option --copie-par-camera); rapport_de_la_commande, detail_de_la_commande : ce qu'elle écrit.
  - controler : le contrôle, une exécution de cette commande dans un processus à elle.
  - conditions_du_controle, lecture_de_l_etape : la grille de cette étape.
  - synthese : les répétitions côte à côte, le contrôle et la grille; à côté, hors de la grille, les durées des
    instants complets, le calcul et le recadrage, les livraisons, et les mesures publiées que cette étape rappelle.
    Une fonction pure : elle ne lit que les rapports, leur détail et ces mesures.
  - relire : vérifie que chaque chiffre des rapports et du contrôle se recalcule à partir du détail publié, puis
    refait la synthèse.

Le traitement, sa chaîne, ses copies et son rejeu sont ceux de l'étape 20 (inspection.recadrage_fils). Aucun fichier
des étapes 0 à 21 n'est réécrit : tout s'écrit dans resultats/<découpage>/traitement_adopte/.
"""
import gzip
import json
import subprocess
import sys
from pathlib import Path

from . import copies_a_320, flux, parts_du_calcul, pixels, recadrage_fils, repetitions
from .chemins import EXECUTIONS, RACINE, RESULTATS
from .parts_du_calcul import COLONNES, FAMILLES, LIVRAISONS
from .traitement_plis import _a_cote
from .un_seul_appel import COMPLETS, INCOMPLETE, _plage, tous_dessous

PROTOCOLE = RACINE / "configs" / "traitement_adopte.toml"
COMMANDE = RACINE / "scripts" / "banc_traitement_adopte.py"
ETAPES = pixels.ETAPES
Arret = flux.Arret
ADOPTE, NON_ADOPTE = "adopte", "non_adopte"
LECTURES = (ADOPTE, NON_ADOPTE, INCOMPLETE)
PLUS_COURT, LA_COMMANDE = "plus_court", "commande"
CONDITIONS = (*flux.CONDITIONS, PLUS_COURT, LA_COMMANDE)
# ce que la grille demande au contrôle de la commande
CONTROLE = ("une_piece_par_passage", "memes_verdicts", "aucune_image_perdue", "budget_par_image")
DELAI_DU_CONTROLE_S = flux.DELAI_D_UNE_EXECUTION_S


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 22, puis ceux des étapes 11, 5 et 10) : le premier ne redéfinit rien de ce que fixent
    les trois autres."""
    import tomllib
    protocole = tomllib.loads(Path(chemin).read_text())
    return (protocole, *flux.charger_protocoles(Path(chemin).parent / protocole["etape_11"]["protocole"]))


def protocole_lu(protocole, configs=None):
    """Le protocole de l'étape 20, que cette étape lit pour le traitement, sa chaîne et son rejeu, dans le même
    dossier que le sien."""
    import tomllib
    configs = Path(configs) if configs else PROTOCOLE.parent
    return tomllib.loads((configs / protocole["etape_20"]["protocole"]).read_text())


def protocole_de_l_etape_18(protocole, configs=None):
    """Le protocole de l'étape 18, d'où vient la chaîne du traitement : l'étape 20 lit l'étape 19, qui lit l'étape 18."""
    etape19 = recadrage_fils.protocole_lu(protocole_lu(protocole, configs), configs)
    return parts_du_calcul.protocole_lu(etape19, configs)


def traitements(protocole):
    """(le point de départ, la chaîne publiée avec Core ML, le traitement que la grille lit)."""
    t = protocole["traitements"]
    return t["depart"], t["publiee"], t["adopte"]


def protocole_du_flux(protocole, etape11, configs=None):
    """Le protocole que lisent les fonctions de l'étape 11 (inspection.flux), pour cette étape. De l'étape 20, tels
    quels : le flux, la chaîne en ligne, les étapes 5 et 10, l'état de la machine, la précision, et le traitement
    qu'elle a lu. De cette étape : le dossier des mesures, les deux références, chacune reprise d'un traitement de
    l'étape 11 avec le rejeu fixé, les répétitions et leur ordre. Une seule arrivée."""
    etape20 = protocole_lu(protocole, configs)
    e11, e20, t = protocole["etape_11"], protocole["etape_20"], protocole["traitements"]
    if (e11["protocole"], e11["arrivee"]) != (etape20["etape_11"]["protocole"], etape20["etape_11"]["arrivee"]):
        raise Arret("le flux et l'arrivée ne sont pas ceux que l'étape 20 lit dans le protocole de l'étape 11")
    base = recadrage_fils.protocole_du_flux(etape20, etape11, configs)
    depart, publiee, adopte = traitements(protocole)
    if adopte != e20["traitement"] or adopte != recadrage_fils.traitements(etape20)[1] or adopte in t:
        raise Arret(f"le traitement « {adopte} » n'est pas celui que l'étape 20 a lu, pris tel quel dans son protocole")
    de_l_adopte, rejeu = base["traitements"][adopte], protocole["rejeu"]["decodage_apres_periodes"]
    if not 0 < rejeu < 1 or de_l_adopte["decodage_apres_periodes"] != rejeu:
        raise Arret("le rejeu fixé n'est pas celui du traitement que l'étape 20 a lu")
    chaine_publiee = protocole_de_l_etape_18(protocole, configs)["etape_12"]["reference"]
    references = {}
    for nom, source in ((depart, e11["depart"]), (publiee, e11["publiee"])):
        reglage, de_l_etape_11 = t.get(nom) or {}, etape11["traitements"][source]
        if reglage.get("copies") or any(reglage.get(cle) != de_l_etape_11[cle] for cle in de_l_etape_11):
            raise Arret(f"la référence « {nom} » n'est pas le traitement « {source} » de l'étape 11")
        if reglage.get("decodage_apres_periodes") != rejeu or reglage.get("chaine") != chaine_publiee:
            raise Arret(f"la référence « {nom} » n'est pas rejouée avec le rejeu fixé et les tailles de la chaîne publiée")
        references[nom] = dict(reglage)
    if e11["publiee"] != etape11["lecture"]["traitement"] or references[depart]["lot_max"] <= 1:
        raise Arret("les références ne sont pas l'inspection en direct de l'étape 0, par lots, et le traitement que "
                    "l'étape 11 lit")
    parts = protocole["parts"]
    if tuple(parts["colonnes"]) != COLONNES or tuple(parts["familles"]) != FAMILLES \
            or tuple(protocole["livraisons"]["colonnes"]) != LIVRAISONS:
        raise Arret("les parts ou les livraisons du protocole ne sont pas celles que la commande relève")
    if parts["releve"] != etape20["parts"]["releve"] or list(parts["pour"]) != [publiee, adopte]:
        raise Arret("les parts ne sont pas relevées pour les deux exécutions Core ML, avec la chaîne de l'étape 19")
    references[publiee]["parts"] = parts["releve"]
    lecture = protocole["lecture"]
    if lecture["traitement"] != adopte or list(lecture["references"]) != [depart, publiee] \
            or tuple(lecture["conditions"]) != CONDITIONS:
        raise Arret("la grille du protocole n'est pas celle que la commande lit")
    return {**base, "mesure": protocole["mesure"],
            "traitements": {"noms": [depart, publiee, adopte], **references, adopte: de_l_adopte},
            "repetitions": protocole["repetitions"], "ordre": protocole["ordre"],
            "lecture": {"traitement": adopte, "arrivee": e11["arrivee"], "precision_ms": base["lecture"]["precision_ms"]}}


def tailles_du_rejeu(protocole, etape11, traitement, configs=None):
    """(taille de l'étape 1, taille de l'étape 2) à donner au rejeu : celles de la chaîne du traitement."""
    return pixels.tailles(protocole_du_flux(protocole, etape11, configs)["traitements"][traitement]["chaine"])


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : le journal et la file de révision de chaque rejeu, les essais."""
    return EXECUTIONS / "traitement_adopte"


# ------------------------------------------------------------------ ce que les étapes 10 et 12 ont publié

def lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine=RESULTATS, configs=None):
    """Ce que la mesure de l'étape 11 relit pour chaque moteur : la fiche de ses deux fichiers, son seuil et ses
    verdicts hors ligne. Pour les deux références, ceux de l'étape 10, comme à l'étape 11. Pour le traitement, ceux
    que l'étape 20 gardait pour la chaîne dont l'étape 1 passe à 320 px, lus dans les fichiers publiés de l'étape 12;
    toutes ses vérifications sont refaites. L'étape 2 du traitement doit être le fichier de la chaîne publiée avec
    Core ML, et ses verdicts hors ligne ceux de cette chaîne, passage par passage. Le premier point qui manque arrête :
    rien n'est exporté ni réévalué ici."""
    fusion = protocole_du_flux(protocole, etape11, configs)
    depart, publiee, adopte = traitements(protocole)
    references = {**fusion, "traitements": {"noms": [depart, publiee],
                                            **{nom: fusion["traitements"][nom] for nom in (depart, publiee)}}}
    etape10 = flux.lire_l_etape_10(references, etape5, racine)
    du_traitement = recadrage_fils.lire_les_modeles_et_les_verdicts(protocole_lu(protocole, configs), etape11, etape5,
                                                                    racine, configs)
    moteur, moteur_publie = (fusion["traitements"][nom]["moteur"] for nom in (adopte, publiee))
    if moteur in etape10["seuils"] or list(du_traitement["seuils"]) != [moteur]:
        raise Arret("le moteur du traitement n'est pas lu dans les fichiers de l'étape 12")
    if du_traitement["fiche"]["modeles"][moteur]["etape2"]["sha256"] \
            != etape10["fiche"]["modeles"][moteur_publie]["etape2"]["sha256"]:
        raise Arret("l'étape 2 du traitement n'est pas le fichier de la chaîne publiée avec Core ML")
    if du_traitement["verdicts"][moteur] != etape10["verdicts"][moteur_publie]:
        raise Arret("les verdicts hors ligne de la chaîne du traitement (étape 12) ne sont pas ceux de la chaîne "
                    "publiée avec Core ML (étape 10), passage par passage")
    if len(du_traitement["verdicts"][moteur]) != fusion["flux"]["passages"]:
        raise Arret(f"la chaîne du traitement ne rend pas {fusion['flux']['passages']} verdicts hors ligne")
    return {"fiche": {**etape10["fiche"], "modeles": {**etape10["fiche"]["modeles"], **du_traitement["fiche"]["modeles"]}},
            "seuils": {**etape10["seuils"], **du_traitement["seuils"]},
            "verdicts": {**etape10["verdicts"], **du_traitement["verdicts"]}}


def verifier_les_modeles(protocole, etape11, etape5, fiche, dossier_poids=None, racine=RESULTATS, configs=None,
                         verifier=repetitions.verifier_les_modeles, verifier_la_chaine=pixels.verifier_les_modeles):
    """{moteur: {étape: chemin}} : les fichiers sur le disque sont ceux des fiches publiées, avec la vérification
    de l'étape 10 pour les deux références et celle de l'étape 12 pour la chaîne du traitement. Un fichier manquant
    ou changé arrête la mesure."""
    fusion = protocole_du_flux(protocole, etape11, configs)
    depart, publiee, adopte = traitements(protocole)
    moteurs = sorted({fusion["traitements"][nom]["moteur"] for nom in (depart, publiee)})
    publies = verifier({**fiche, "modeles": {moteur: fiche["modeles"][moteur] for moteur in moteurs}}, etape5, dossier_poids)
    etape18 = protocole_de_l_etape_18(protocole, configs)
    de_la_chaine = verifier_la_chaine(copies_a_320.lire_l_etape_12(etape18, etape5, racine, configs)["fiche"], etape5,
                                      dossier_poids)
    du_traitement = fusion["traitements"][adopte]
    return {**publies, du_traitement["moteur"]: pixels.modeles_de_la_chaine(de_la_chaine, du_traitement["chaine"])}


# ------------------------------------------------------------------ la mesure

def executer_dans_un_processus(protocole_flux, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
    """Un rejeu du flux, dans un processus à lui (scripts/banc_traitement_adopte.py executer) : rend ce qu'il a
    relevé. Le processus relit le protocole de cette étape : `protocole_flux` ne lui est pas transmis."""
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
            verifier=verifier_les_modeles, chemin=PROTOCOLE):
    """Les répétitions du protocole, avec la fonction de mesure de l'étape 11 : elle relève l'état de la machine,
    vérifie avant chaque répétition l'empreinte des fichiers de modèles, suit l'ordre écrit, ne refait jamais une
    répétition complète et met de côté une répétition interrompue. Avec `limite`, c'est un essai, écrit hors des
    mesures publiées. Rend les rapports des répétitions mesurées dans cet appel."""
    fusion = protocole_du_flux(protocole, etape11)

    def lire(fusion, etape5, racine):
        return lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine)

    def verifier_tout(fiche, etape5, dossier_poids):
        return verifier(protocole, etape11, etape5, fiche, dossier_poids, racine)
    return flux.mesurer(fusion, etape5, racine, limite, travail or dossier_de_travail(), dossier_poids, executer,
                        relever, verifier_tout, chemin, lire)


# ------------------------------------------------------------------ la commande d'inspection en direct

def pour_la_commande(racine=RESULTATS, dossier_poids=None, chemin=PROTOCOLE,
                     verifier_la_chaine=pixels.verifier_les_modeles):
    """Ce que l'inspection en direct lit pour lancer le traitement : son nom et son réglage (les copies, la chaîne
    que chaque copie charge, le rejeu), ses deux tailles, ses deux fichiers, reconnus à l'empreinte de la fiche de
    l'étape 12, son seuil et ses verdicts hors ligne. Les vérifications sont celles de la mesure; la première qui
    manque arrête."""
    protocole, etape11, etape5, _ = charger_protocoles(chemin)
    configs = Path(chemin).parent
    fusion = protocole_du_flux(protocole, etape11, configs)
    adopte = traitements(protocole)[2]
    reglage = fusion["traitements"][adopte]
    lus = lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine, configs)
    etape18 = protocole_de_l_etape_18(protocole, configs)
    de_la_chaine = verifier_la_chaine(copies_a_320.lire_l_etape_12(etape18, etape5, racine, configs)["fiche"], etape5,
                                      dossier_poids)
    return {"nom": adopte, "reglage": reglage, "tailles": pixels.tailles(reglage["chaine"]),
            "chemins": pixels.modeles_de_la_chaine(de_la_chaine, reglage["chaine"]),
            "fiche": lus["fiche"]["modeles"][reglage["moteur"]], "seuil": lus["seuils"][reglage["moteur"]],
            "verdicts": lus["verdicts"][reglage["moteur"]], "decoupage": etape5["mesure"]["decoupage"],
            "partition": fusion["flux"]["partition"], "chaine_en_ligne": fusion["flux"]["chaine"],
            "budget_ms": flux.budget_ms(etape5), "etape5": etape5, "protocole": protocole,
            "dossier": dossier_des_mesures(protocole, etape5, racine)}


def detail_de_la_commande(releves, latences_ms):
    """Ce que la commande écrit à côté de son rapport, pour que ses durées se recalculent : une ligne par image
    traitée, dans l'ordre où la chaîne en ligne a reçu les résultats."""
    if len(releves) != len(latences_ms):
        raise RuntimeError("la chaîne en ligne et la commande ne comptent pas le même nombre d'images traitées")
    return {"note": "une ligne par image traitée, dans l'ordre du traitement : [instant (le compteur commun aux "
                    "caméras), rang de la caméra, attente dans le tampon, calcul, total], les durées en ms",
            "images": [[instant, rang, *(round(float(duree), 2) for duree in (attente, calcul, total))]
                       for (instant, rang, attente, calcul), total in zip(releves, latences_ms)]}


def durees_de_la_commande(detail):
    """{latence_ms, attente_ms, calcul_ms} : les durées du rapport de la commande, calculées à partir de son détail."""
    from .en_ligne import resumer_latences_ms
    images = detail["images"]
    return {"latence_ms": resumer_latences_ms([image[4] for image in images]),
            "attente_ms": resumer_latences_ms([image[2] for image in images]),
            "calcul_ms": resumer_latences_ms([image[3] for image in images])}


def ecrire_le_detail_de_la_commande(chemin, detail):
    with gzip.open(chemin, "wt", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, separators=(",", ":"))


def _mettre_le_controle_de_cote(rapport, detail):
    """Un contrôle interrompu n'est pas effacé : ce qu'il a écrit est renommé, et il est refait."""
    def de_cote(fichier, rang):
        nom, _, suite = fichier.name.partition(".")
        return fichier.with_name(f"{nom}_abandonne_{rang}.{suite}")
    rang = 1
    while de_cote(rapport, rang).exists() or de_cote(detail, rang).exists():
        rang += 1
    for fichier in (rapport, detail):
        if fichier.exists():
            fichier.rename(de_cote(fichier, rang))
    return rang


def controler(protocole, etape5, racine=RESULTATS, limite=None, travail=None, lancer=subprocess.run):
    """Le contrôle de la commande : une exécution de l'inspection en direct avec l'option du protocole, dans un
    processus à elle, comme un lecteur la lancerait. Il n'est pas refait s'il est allé au bout : son rapport et son
    détail sont publiés. Interrompu, il est refait, et ce qu'il avait écrit reste à côté. Avec `limite`, c'est un
    essai, écrit hors des mesures publiées. Rend le rapport, ou None si la commande n'est pas allée au bout."""
    commande = protocole["commande"]
    dossier = (Path(travail) if travail else dossier_de_travail()) / "essai" if limite \
        else dossier_des_mesures(protocole, etape5, racine)
    rapport, detail = dossier / commande["rapport"], dossier / commande["detail"]
    if rapport.exists() and detail.exists() and not limite:
        print(f"contrôle : déjà fait ({rapport.name}), il n'est pas refait", flush=True)
        return json.loads(rapport.read_text())
    dossier.mkdir(parents=True, exist_ok=True)
    if limite:                                              # un essai en remplace un autre, hors des mesures publiées
        for fichier in (rapport, detail):
            fichier.unlink(missing_ok=True)
    elif rapport.exists() or detail.exists():
        rang = _mettre_le_controle_de_cote(rapport, detail)
        print(f"contrôle interrompu : mis de côté sous le numéro {rang}, il est refait", flush=True)
    arguments = [sys.executable, str(RACINE / commande["script"]), commande["option"]]
    if limite:
        arguments += ["--limite", str(limite), "--sortie", str(rapport)]
    print("contrôle : " + " ".join(["python", commande["script"], *arguments[2:]]), flush=True)
    code = lancer(arguments, timeout=DELAI_DU_CONTROLE_S).returncode
    if code != 0 or not rapport.exists() or not detail.exists():
        print(f"contrôle : la commande n'est pas allée au bout (code {code})", flush=True)
        return None
    return json.loads(rapport.read_text())


# ------------------------------------------------------------------ la lecture, fixée avant la mesure

def conditions_du_controle(rapport, passages, budget, decimales=1):
    """Ce que la grille demande au contrôle (condition f) : une pièce par passage, sur tous les passages du test;
    chacune avec le verdict attendu; aucune image perdue; et le 95e centile de la latence dans le budget, lu à la
    précision des pages. None sans rapport."""
    if not rapport:
        return None
    accord, latence = rapport.get("accord_hors_ligne") or {}, rapport.get("latence_ms") or {}
    conditions = {
        "une_piece_par_passage": bool(rapport.get("une_piece_par_passage")) and rapport.get("passages_rejoues") == passages,
        "memes_verdicts": accord.get("pieces_comparees") == passages == accord.get("memes_verdicts"),
        "aucune_image_perdue": rapport["images"]["ecartees_tampon_plein"] == 0,
        "budget_par_image": latence.get("p95") is not None and round(latence["p95"], decimales) <= round(budget, decimales)}
    return {**conditions, "tenu": all(conditions.values())}


def ce_qui_manque(adopte, references, plus_court, controle, prevues):
    """Les conditions de la grille qui manquent au traitement, dans l'ordre du protocole. `adopte`, `references` :
    les traitements tels que la synthèse de l'étape 11 les met côte à côte; `plus_court` : {référence: la condition
    (e) face à elle}; `controle` : les conditions du contrôle."""
    manque = [condition for condition in flux.CONDITIONS if adopte["conditions"][condition] < prevues]
    if not all(plus_court.values()):
        manque.append(PLUS_COURT)
    if not (controle or {}).get("tenu"):
        manque.append(LA_COMMANDE)
    return manque


def lecture_de_l_etape(adopte, references, plus_court, controle, prevues):
    """La grille du protocole. « incomplète » : moins de répétitions mesurées que prévu pour l'un des trois
    traitements, ou le contrôle n'est pas allé au bout; aucune autre lecture n'est alors donnée. « adopté » : aucune
    image perdue, les mêmes verdicts et le budget par image à chaque répétition du traitement; ses 95e centiles du
    total tous sous ceux de chaque référence; et le contrôle de la commande. « non adopté » : tout le reste."""
    if adopte["mesurees"] < prevues or any(reference["mesurees"] < prevues for reference in references) or not controle:
        return INCOMPLETE
    if adopte["lecture"] == flux.TENU and all(plus_court.values()) and controle["tenu"]:
        return ADOPTE
    return NON_ADOPTE


# ------------------------------------------------------------------ la synthèse

def _rappel_d_un_traitement(synthese, combinaison, fichier, note):
    c = (synthese or {}).get("combinaisons", {}).get(combinaison)
    if not c or not c.get("mesurees"):
        return None
    return {"fichier": fichier, "traitement": c["traitement"], "repetitions": c["mesurees"], "lecture": c["lecture"],
            "total": {chiffre: _plage(c["total"][chiffre]) for chiffre in ("mediane", "p95")}, "note": note}


def rappels(protocole, etape_0=None, etape_11=None, etape_20=None, etape_21=None):
    """Les mesures publiées que cette étape rappelle à côté, sans les réécrire : le point de départ (étape 0), les
    deux références telles que l'étape 11 les a mesurées avec le rejeu qui décodait pendant le calcul, le traitement
    à l'étape 20, et la confirmation dans les plis (étape 21)."""
    e11, e20, e21 = protocole["etape_11"], protocole["etape_20"], protocole["etape_21"]
    depart, publiee, adopte = traitements(protocole)
    arrivee, lus = e11["arrivee"], {}
    if etape_0 and etape_0.get("latence_ms"):
        lus["etape_0"] = {"fichier": flux.PUBLICATION_ETAPE_0, "appareil": etape_0.get("appareil"),
                          "moteur": etape_0.get("moteur"), "lot_max": etape_0["reglages"]["lot_max"],
                          "mediane": etape_0["latence_ms"]["mediane"], "p95": etape_0["latence_ms"]["p95"],
                          "images_ecartees": etape_0["images"]["ecartees_tampon_plein"],
                          "note": "le point de départ : l'inspection en direct publiée à l'étape 0, qui n'est pas réécrite"}
    de_l_etape_11 = {nom: _rappel_d_un_traitement(
        etape_11, f"{source}/{arrivee}", f"{e11['dossier']}/{e11['synthese']}",
        "la mesure publiée de l'étape 11, avec le rejeu qui décodait pendant le calcul : elle n'est pas réécrite")
        for nom, source in ((depart, e11["depart"]), (publiee, e11["publiee"]))}
    if all(de_l_etape_11.values()):
        lus["etape_11"] = de_l_etape_11
    de_l_etape_20 = _rappel_d_un_traitement(etape_20, f"{adopte}/{arrivee}", f"{e20['dossier']}/{e20['synthese']}",
                                            "la mesure publiée de l'étape 20 : elle n'est pas réécrite")
    if de_l_etape_20:
        lus["etape_20"] = de_l_etape_20
    if etape_21 and etape_21.get("plis") and etape_21.get("lecture"):
        p95 = {nom: [valeur for pli in etape_21["plis"].values()
                     for valeur in pli["combinaisons"].get(f"{nom}/{arrivee}", {}).get("total", {}).get("p95", [])]
               for nom in (publiee, adopte)}
        if all(p95.values()):
            lus["etape_21"] = {"fichier": f"{e21['dossier']}/{e21['synthese']}", "plis": len(etape_21["plis"]),
                               "lecture": etape_21["lecture"]["etape"],
                               "total": {nom: {"p95": _plage(valeurs)} for nom, valeurs in p95.items()},
                               "note": "la confirmation dans les plis, publiée à l'étape 21 : elle n'est pas réécrite"}
    return lus


def synthese(protocole, etape5, etape11, rapports, details=None, controle=None, publies=None, chemin=PROTOCOLE):
    """Les répétitions côte à côte, le contrôle de la commande et la grille de lecture. `rapports`, `details` : ceux
    des répétitions complètes, dans le même ordre. `controle` : le rapport de la commande, ou None. `publies` : les
    mesures publiées à rappeler (voir `rappels`). Rien ne dépend du moment où la synthèse est faite : relue, elle
    redonne le même fichier."""
    fusion = protocole_du_flux(protocole, etape11)
    resultat = flux.synthese(fusion, etape5, rapports, None, None, chemin)
    depart, publiee, adopte = traitements(protocole)
    prevues, decimales = protocole["repetitions"]["nombre"], flux.decimales_de_la_grille(fusion)
    arrivee, cameras = protocole["etape_11"]["arrivee"], protocole["instants_complets"]["images"]
    c_depart, c_publiee, c_adopte = (resultat["combinaisons"][f"{nom}/{arrivee}"] for nom in (depart, publiee, adopte))
    for c in resultat["combinaisons"].values():
        reglage = fusion["traitements"][c["traitement"]]
        c["tailles"] = dict(zip(ETAPES, pixels.tailles(reglage["chaine"])))
        c["copies"] = reglage.get("copies") or "une seule"
        c["lot_max"] = reglage["lot_max"]
        if details:
            _a_cote(c, rapports, details, cameras)
    plus_court = {nom: tous_dessous(c_adopte["total"]["p95"], c["total"]["p95"], prevues, decimales)
                  for nom, c in ((depart, c_depart), (publiee, c_publiee))}
    du_controle = conditions_du_controle(controle, fusion["flux"]["passages"], flux.budget_ms(etape5), decimales)
    if controle:
        resultat["controle"] = {
            "fichier": protocole["commande"]["rapport"],
            "commande": f"python {protocole['commande']['script']} {protocole['commande']['option']}",
            "date": controle.get("date"), "passages": controle.get("passages_rejoues"),
            "pieces": controle.get("pieces_rendues"),
            "memes_verdicts": (controle.get("accord_hors_ligne") or {}).get("memes_verdicts"),
            "images": {cle: controle["images"][cle] for cle in ("livrees", "ecartees_tampon_plein", "livrees_en_retard",
                                                                "traitees")},
            **{cle: controle.get(cle) for cle in ("latence_ms", "attente_ms", "calcul_ms")},
            "conditions": {condition: du_controle[condition] for condition in CONTROLE}, "tenu": du_controle["tenu"]}
    etape = lecture_de_l_etape(c_adopte, (c_depart, c_publiee), plus_court, du_controle, prevues)
    resultat["lecture"] = {
        "traitement": adopte, "references": [depart, publiee], "arrivee": arrivee,
        "precision_ms": fusion["lecture"]["precision_ms"],
        "selon_la_grille_de_l_etape_11": {nom: c["lecture"] for nom, c in ((depart, c_depart), (publiee, c_publiee),
                                                                           (adopte, c_adopte))},
        PLUS_COURT: plus_court, LA_COMMANDE: du_controle["tenu"] if du_controle else None,
        "manque": [] if etape == INCOMPLETE else ce_qui_manque(c_adopte, (c_depart, c_publiee), plus_court, du_controle,
                                                               prevues),
        "etape": etape}
    resultat["instants_complets"] = {
        nom: {"total": {"p95": c["instants"][COMPLETS]["total"]["p95"]}}
        for nom, c in ((depart, c_depart), (publiee, c_publiee), (adopte, c_adopte)) if c.get("instants")}
    resultat.update(rappels(protocole, **(publies or {})))
    return resultat


# ------------------------------------------------------------------ relire ce qui est publié

def lire_les_mesures_publiees(protocole, etape5, racine=RESULTATS):
    """{etape_0, etape_11, etape_20, etape_21} : les mesures publiées que la synthèse rappelle, quand elles y sont."""
    e11, e20, e21 = protocole["etape_11"], protocole["etape_20"], protocole["etape_21"]
    decoupage = Path(racine) / etape5["mesure"]["decoupage"]
    chemins = {"etape_0": decoupage / flux.PUBLICATION_ETAPE_0,
               "etape_11": decoupage / e11["dossier"] / e11["synthese"],
               "etape_20": decoupage / e20["dossier"] / e20["synthese"],
               "etape_21": Path(racine) / e21["dossier"] / e21["synthese"]}
    return {cle: json.loads(chemin.read_text()) if chemin.exists() else None for cle, chemin in chemins.items()}


def reglages_du_controle(protocole_flux):
    """Les réglages que le rapport de la commande doit porter pour être le contrôle : ceux du flux du protocole, qui
    sont ceux de la commande lancée avec sa seule option."""
    f = protocole_flux["flux"]
    return {"cameras": f["cameras"], "cadence": float(f["images_par_seconde"]),
            "tampon_par_camera": f["tampon"] // f["cameras"], "fin_piece_s": f["fin_piece_s"], "pause_s": f["pause_s"],
            "arret_s": f["arret_s"], "detecteur_arret": f["detecteur_arret"], "ordre": f["ordre_des_passages"]}


def repetitions_publiees(protocole, etape5, etape11, racine=RESULTATS):
    """Le nombre de répétitions complètes publiées : le contrôle de la commande vient après la dernière."""
    return len(flux.rapports_publies(protocole_du_flux(protocole, etape11), etape5, racine))


def ecarts_du_controle(protocole, etape5, etape11, rapport, detail, attendus, reglage, fiche, seuil):
    """Ce qui, dans le rapport de la commande, ne se retrouve pas : ses durées recalculées à partir de son détail;
    l'accord de ses verdicts, recalculé à partir de ses pièces et des verdicts hors ligne; et ce qu'elle dit avoir
    lancé, face au protocole. Rend (ce qui ne se retrouve pas, nombre de chiffres vérifiés)."""
    ecarts, verifies = [], 0
    fusion = protocole_du_flux(protocole, etape11)
    reglages = rapport.get("reglages") or {}
    if rapport.get("limite_passages") or any(reglages.get(cle) != valeur
                                             for cle, valeur in reglages_du_controle(fusion).items()):
        ecarts.append("contrôle : la commande n'a pas été lancée avec la seule option du protocole (un essai, ou un "
                      "réglage du flux changé)")
    for cle, attendu in durees_de_la_commande(detail).items():
        verifies += flux._compter(attendu)
        if rapport.get(cle) != attendu:
            ecarts.append(f"contrôle, {cle} : {rapport.get(cle)} dans le rapport, {attendu} recalculé")
    if rapport["images"]["traitees"] != len(detail["images"]):
        ecarts.append(f"contrôle : {rapport['images']['traitees']} images traitées dans le rapport, "
                      f"{len(detail['images'])} dans le détail")
    propres = [piece for piece in rapport["pieces"] if len(piece["sources"]) == 1]
    memes = sum(attendus.get(piece["sources"][0]) == piece["verdict"] for piece in propres)
    compares = sum(piece["sources"][0] in attendus for piece in propres)
    accord = rapport.get("accord_hors_ligne") or {}
    verifies += 3
    if (accord.get("pieces_comparees"), accord.get("memes_verdicts"), rapport.get("pieces_rendues")) \
            != (compares, memes, len(rapport["pieces"])):
        ecarts.append("contrôle : l'accord des verdicts ne se recalcule pas à partir des pièces")
    lance = rapport.get("traitement") or {}
    if lance.get("nom") != traitements(protocole)[2] or lance.get("reglage") != reglage:
        ecarts.append("contrôle : le traitement lancé n'est pas celui du protocole")
    if rapport.get("seuil") != round(seuil, 4) \
            or {etape: modele.get("sha256") for etape, modele in (rapport.get("modeles") or {}).items()} \
            != {etape: modele["sha256"] for etape, modele in fiche.items()}:
        ecarts.append("contrôle : le seuil ou les fichiers de modèles ne sont pas ceux de la chaîne du traitement")
    if (rapport.get("decoupage"), rapport.get("partition")) != (etape5["mesure"]["decoupage"], fusion["flux"]["partition"]):
        ecarts.append("contrôle : les passages rejoués ne sont pas ceux du test du découpage principal")
    return ecarts, verifies


def lire_le_controle(protocole, etape5, racine=RESULTATS):
    """(rapport de la commande, son détail), ou (None, None) tant que le contrôle n'est pas publié."""
    commande, dossier = protocole["commande"], dossier_des_mesures(protocole, etape5, racine)
    rapport, detail = dossier / commande["rapport"], dossier / commande["detail"]
    if not rapport.exists():
        return None, None
    if not detail.exists():
        raise Arret(f"{detail.name} manque : le rapport du contrôle ne peut pas être vérifié")
    return json.loads(rapport.read_text()), repetitions.lire_le_detail(detail)


def relire(protocole, etape5, etape10, etape11, racine=RESULTATS, chemin=PROTOCOLE):
    """Refait la synthèse à partir des rapports publiés, sans rien mesurer, après avoir vérifié que chaque chiffre
    des répétitions et du contrôle se recalcule à partir du détail publié. Rend (synthèse, nombre de chiffres
    vérifiés)."""
    fusion = protocole_du_flux(protocole, etape11)
    publies = flux.rapports_publies(fusion, etape5, racine)
    if not publies:
        raise Arret("aucune répétition complète n'est mesurée : pas de synthèse")
    budget, periode, decimales = flux.budget_ms(etape5), flux.periode_ms(fusion), flux.decimales_de_la_grille(fusion)
    lus, verifies = lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine), 0
    for rapport, detail in publies:
        ecarts, nombre = flux.ecarts_avec_le_detail(rapport, detail, lus["verdicts"], budget, periode, decimales)
        if ecarts:
            raise Arret("le détail publié ne redonne pas le rapport : " + "; ".join(ecarts[:5]))
        verifies += nombre
    controle, detail_du_controle = lire_le_controle(protocole, etape5, racine)
    if controle:
        reglage = fusion["traitements"][traitements(protocole)[2]]
        moteur = reglage["moteur"]
        ecarts, nombre = ecarts_du_controle(protocole, etape5, etape11, controle, detail_du_controle,
                                            lus["verdicts"][moteur], reglage, lus["fiche"]["modeles"][moteur],
                                            lus["seuils"][moteur])
        if ecarts:
            raise Arret("le contrôle publié ne se retrouve pas : " + "; ".join(ecarts[:5]))
        verifies += nombre
    resultat = synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                        [detail for _, detail in publies], controle,
                        lire_les_mesures_publiees(protocole, etape5, racine), chemin)
    (dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["synthese"]).write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
