"""Une copie du moteur par caméra, avec l'étape 1 à 320 px : l'étape 18 du journal (configs/copies_a_320.toml).

À l'étape 17, chaque caméra a sa copie des deux modèles, dans un processus à elle, et les résultats sortent plus tôt
qu'avec une seule copie; le calcul d'une image, lui, s'allonge quand les trois copies travaillent ensemble. À
l'étape 12, avec une seule copie, la chaîne dont l'étape 1 reçoit 320 px rend les mêmes verdicts et calcule plus
vite. Ici, le même flux est rejoué de deux façons, chaque fois avec une copie par caméra dans trois processus : la
chaîne publiée à 640 px, la référence; puis la chaîne dont l'étape 1 de chaque copie reçoit 320 px. Rien n'est
exporté : le fichier de l'étape 1 à 320 px est celui de l'étape 12, l'étape 2 celui des étapes 10 à 17.

  - protocole_du_flux : le protocole que lisent les fonctions de l'étape 11, tiré de celui de l'étape 17 (la copie par
    caméra, la boucle) et de celui de l'étape 12 (la chaîne et ses deux tailles).
  - lire_l_etape_12 : ce que l'étape 12 a publié pour la chaîne, et que cette étape garde : l'empreinte de ses deux
    fichiers, le seuil qu'elle a choisi sur la validation et ses verdicts hors ligne, les mêmes à ses répétitions.
  - mesurer : les répétitions du protocole, avec la fonction de l'étape 11 (inspection.flux.mesurer). Une
    répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et refaite.
  - synthese : les répétitions côte à côte, les quatre conditions de l'étape 11 pour chaque traitement, la grille des
    étapes 15 à 17 pour l'étape 1 à 320 px face à la référence; à côté, hors de la grille, les durées des instants
    complets. Une fonction pure : elle ne lit que les rapports et leur détail.
  - relire : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse.

La copie par caméra et la boucle qui sert le flux sont celles de l'étape 17 (inspection.copies_du_moteur) : ce module
ne charge aucun modèle. Aucun fichier des étapes 10, 11, 12 et 17 n'est réécrit : tout s'écrit dans
resultats/<découpage>/copies_a_320/.
"""
import json
import subprocess
import sys
from pathlib import Path

from . import copies_du_moteur, flux, pixels, repetitions
from .chemins import EXECUTIONS, RACINE, RESULTATS
# la grille, ses lectures et la lecture d'un traitement face à la référence : celles des étapes 15, 16 et 17
from .lot_exporte import LECTURES, combinaison, lire_plusieurs_traitements, traitements
from .un_seul_appel import INCOMPLETE, NON_SUIVI, PAS_PLUS_COURT, PLUS_COURT, TENU, _plage

PROTOCOLE = RACINE / "configs" / "copies_a_320.toml"
COMMANDE = RACINE / "scripts" / "banc_copies_a_320.py"
ETAPES = pixels.ETAPES
Arret = flux.Arret


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 18, puis ceux des étapes 11, 5 et 10) : le premier ne redéfinit rien de ce que fixent
    les trois autres."""
    import tomllib
    protocole = tomllib.loads(Path(chemin).read_text())
    return (protocole, *flux.charger_protocoles(Path(chemin).parent / protocole["etape_11"]["protocole"]))


def protocoles_lus(protocole, configs=None):
    """(protocole de l'étape 17, protocole de l'étape 12) : ceux que cette étape lit pour la copie par caméra et pour
    la chaîne dont l'étape 1 passe à 320 px, dans le même dossier que le sien."""
    import tomllib
    configs = Path(configs) if configs else PROTOCOLE.parent
    return tuple(tomllib.loads((configs / protocole[etape]["protocole"]).read_text()) for etape in ("etape_17", "etape_12"))


def traitement_lu(protocole):
    """Le traitement que la grille lit : une copie par caméra, l'étape 1 de chaque copie à 320 px."""
    return protocole["traitements"]["lus"][0]


def protocole_du_flux(protocole, etape11, configs=None):
    """Le protocole que lisent les fonctions de l'étape 11 (inspection.flux), pour cette étape. De l'étape 17, tels
    quels : le flux, la chaîne en ligne, les étapes 5 et 10, l'état de la machine, la précision, et son traitement à
    une copie par caméra dans trois processus, la référence. De cette étape : le dossier des mesures, le traitement
    dont l'étape 1 passe à 320 px, les répétitions et leur ordre. Une seule arrivée."""
    etape17, etape12 = protocoles_lus(protocole, configs)
    e11, e12, e17, t = protocole["etape_11"], protocole["etape_12"], protocole["etape_17"], protocole["traitements"]
    if (e11["protocole"], e11["arrivee"]) != (etape17["etape_11"]["protocole"], etape17["etape_11"]["arrivee"]):
        raise Arret("le flux et l'arrivée ne sont pas ceux que l'étape 17 lit dans le protocole de l'étape 11")
    fusion, reference = copies_du_moteur.protocole_du_flux(etape17, etape11), t["reference"]
    de_reference = fusion["traitements"].get(reference) or {}
    if reference != e17["traitement"] or reference not in etape17["traitements"]["lus"] \
            or de_reference.get("copies") != copies_du_moteur.PROCESSUS:
        raise Arret(f"la référence « {reference} » n'est pas le traitement à une copie par caméra dans trois processus "
                    "que l'étape 17 a mesuré")
    if len(t["lus"]) != 1:
        raise Arret("cette étape lit un seul traitement face à la référence")
    lu = traitement_lu(protocole)
    if any(t[lu].get(cle) != de_reference.get(cle) for cle in ("copies", "lot_max", "regroupement_ms")):
        raise Arret(f"le traitement « {lu} » ne tient pas ses copies comme la référence")
    if t[lu]["moteur"] == de_reference["moteur"]:
        raise Arret(f"le traitement « {lu} » ne nomme pas ses propres fichiers de modèles")
    chaine = e12["chaine"]
    if t[lu].get("chaine") != chaine or chaine not in etape12["chaines"]["flux"] or chaine != etape12["lecture"]["chaine"]:
        raise Arret(f"la chaîne « {t[lu].get('chaine')} » n'est pas celle que la grille de l'étape 12 lisait dans le flux")
    if e12["reference"] != etape12["chaines"]["reference"] or pixels.tailles(chaine)[1] != pixels.tailles(e12["reference"])[1]:
        raise Arret(f"la chaîne « {chaine} » ne garde pas l'étape 2 de la chaîne publiée")
    return {**fusion, "mesure": protocole["mesure"],
            "traitements": {"noms": [reference, lu], reference: de_reference, lu: t[lu]},
            "repetitions": protocole["repetitions"], "ordre": protocole["ordre"],
            "lecture": {"traitement": lu, "arrivee": e11["arrivee"], "precision_ms": fusion["lecture"]["precision_ms"]}}


def tailles_du_rejeu(protocole, traitement):
    """(taille de l'étape 1, taille de l'étape 2) à donner au rejeu pour le traitement dont l'étape 1 passe à
    320 px, ou None pour la référence, qui garde les tailles de l'étape 5."""
    chaine = protocole["traitements"].get(traitement, {}).get("chaine")
    return pixels.tailles(chaine) if chaine else None


def dossier_des_mesures(protocole, etape5, racine=RESULTATS):
    return Path(racine) / etape5["mesure"]["decoupage"] / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : le journal et la file de révision de chaque rejeu, les essais."""
    return EXECUTIONS / "copies_a_320"


# ------------------------------------------------------------------ ce que l'étape 12 a publié pour la chaîne

def lire_l_etape_12(protocole, etape5, racine=RESULTATS, configs=None):
    """Ce que cette étape relit de l'étape 12 pour la chaîne dont l'étape 1 passe à 320 px. Dans la fiche des
    modèles : ses deux fichiers et leur empreinte. Dans le détail de chaque répétition : le seuil que la chaîne a
    choisi sur la validation, sans arrondi, et le verdict qu'elle a rendu hors ligne pour chaque passage de test.
    L'étape 12 a refait ce choix à chacune de ses répétitions : si elles ne donnent pas toutes le même seuil et les
    mêmes verdicts, cette étape ne saurait lesquels garder, et s'arrête. Un fichier manquant l'arrête aussi : rien
    n'est exporté ni réévalué ici."""
    e12, etape12 = protocole["etape_12"], protocoles_lus(protocole, configs)[1]
    dossier, chaine = Path(racine) / etape5["mesure"]["decoupage"] / e12["dossier"], e12["chaine"]
    if not (dossier / e12["modeles"]).exists():
        raise Arret(f"{e12['modeles']} manque dans les mesures publiées de l'étape 12 : cette étape en relit les modèles")
    fiche = json.loads((dossier / e12["modeles"]).read_text())
    modeles = {etape: (fiche["modeles"].get(str(taille)) or {}).get(etape)
               for etape, taille in zip(ETAPES, pixels.tailles(chaine))}
    if not all(modeles.values()):
        raise Arret(f"la fiche des modèles de l'étape 12 ne porte pas les deux fichiers de la chaîne « {chaine} »")
    seuils, verdicts = [], []
    for numero in range(1, etape12["repetitions"]["nombre"] + 1):
        fichier = dossier / e12["detail"].format(numero=numero)
        if not fichier.exists():
            raise Arret(f"{fichier.name} manque dans les mesures publiées de l'étape 12 : cette étape en relit le seuil "
                        "et les verdicts")
        publie = repetitions.lire_le_detail(fichier)["chaines"].get(chaine) or {}
        if publie.get("seuil") is None or not publie.get("passages"):
            raise Arret(f"l'étape 12 n'a pas publié le seuil et les verdicts de la chaîne « {chaine} » à sa répétition "
                        f"{numero}")
        seuils.append(publie["seuil"])
        verdicts.append({p["cle"]: p["verdict"] for p in publie["passages"]})
    if len(set(seuils)) != 1 or any(v != verdicts[0] for v in verdicts):
        raise Arret(f"les {len(seuils)} répétitions de l'étape 12 ne donnent pas le même seuil et les mêmes verdicts à la "
                    f"chaîne « {chaine} » : cette étape ne saurait lesquels garder")
    tailles = dict(zip(ETAPES, map(str, pixels.tailles(chaine))))
    return {"fiche": {**fiche, "modeles": {tailles[etape]: {etape: modele} for etape, modele in modeles.items()}},
            "modeles": modeles, "seuil": seuils[0], "verdicts": verdicts[0]}


def lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine=RESULTATS, configs=None):
    """Ce que la mesure de l'étape 11 relit pour chaque moteur, étendu à cette étape : la fiche des modèles, le seuil
    et les verdicts hors ligne. Pour la référence, ceux de l'étape 10, comme à l'étape 17. Pour le traitement dont
    l'étape 1 passe à 320 px, ceux de l'étape 12 : l'étape 2 doit y être le fichier de la référence, et les verdicts
    hors ligne ceux de la référence, passage par passage, ce que l'étape 12 lisait « mêmes verdicts »; sinon, arrêt."""
    fusion = protocole_du_flux(protocole, etape11, configs)
    reference, lu = traitements(protocole)
    seule = {**fusion, "traitements": {"noms": [reference], reference: fusion["traitements"][reference]}}
    etape10, etape12 = flux.lire_l_etape_10(seule, etape5, racine), lire_l_etape_12(protocole, etape5, racine, configs)
    moteur, moteur_lu = fusion["traitements"][reference]["moteur"], fusion["traitements"][lu]["moteur"]
    chaine, de_reference = protocole["etape_12"]["chaine"], etape10["fiche"]["modeles"][moteur]
    if etape12["modeles"]["etape2"]["sha256"] != de_reference["etape2"]["sha256"]:
        raise Arret(f"l'étape 2 de la chaîne « {chaine} » n'est pas le fichier de la référence")
    if etape12["verdicts"] != etape10["verdicts"][moteur]:
        raise Arret(f"les verdicts hors ligne de la chaîne « {chaine} » (étape 12) ne sont pas ceux de la référence "
                    "(étape 10), passage par passage")
    modeles = {moteur: de_reference,
               moteur_lu: {etape: {cle: modele[cle] for cle in ("fichier", "sha256")}
                           for etape, modele in etape12["modeles"].items()}}
    return {"fiche": {**etape10["fiche"], "modeles": modeles},
            "seuils": {moteur: etape10["seuils"][moteur], moteur_lu: etape12["seuil"]},
            "verdicts": {moteur: etape10["verdicts"][moteur], moteur_lu: etape12["verdicts"]}}


# ------------------------------------------------------------------ la mesure

def executer_dans_un_processus(protocole_flux, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
    """Un rejeu du flux, dans un processus à lui (scripts/banc_copies_a_320.py executer) : rend ce qu'il a relevé.
    Le processus relit le protocole de cette étape, d'où il tire les deux tailles du traitement : `protocole_flux`
    ne lui est pas transmis."""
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
            verifier=repetitions.verifier_les_modeles, verifier_la_chaine=pixels.verifier_les_modeles,
            chemin=PROTOCOLE):
    """Les répétitions du protocole, avec la fonction de mesure de l'étape 11 : elle relève l'état de la machine,
    vérifie l'empreinte des modèles avant chaque répétition (ceux de l'étape 10 pour la référence, les deux fichiers
    de la chaîne de l'étape 12 pour l'autre traitement), suit l'ordre écrit, ne refait jamais une répétition complète
    et met de côté une répétition interrompue. Avec `limite`, c'est un essai, écrit hors des mesures publiées. Rend
    les rapports des répétitions mesurées dans cet appel."""
    fusion = protocole_du_flux(protocole, etape11)
    reference, lu = traitements(protocole)
    moteur, moteur_lu = fusion["traitements"][reference]["moteur"], fusion["traitements"][lu]["moteur"]
    chaine = protocole["etape_12"]["chaine"]

    def lire(fusion, etape5, racine):
        return lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine)

    def verifier_tout(fiche, etape5, dossier_poids):
        publies = verifier({**fiche, "modeles": {moteur: fiche["modeles"][moteur]}}, etape5, dossier_poids)
        de_la_chaine = verifier_la_chaine(lire_l_etape_12(protocole, etape5, racine)["fiche"], etape5, dossier_poids)
        return {**publies, moteur_lu: pixels.modeles_de_la_chaine(de_la_chaine, chaine)}
    return flux.mesurer(fusion, etape5, racine, limite, travail or dossier_de_travail(), dossier_poids, executer,
                        relever, verifier_tout, chemin, lire)


# ------------------------------------------------------------------ la synthèse

def rappel_de_l_etape_17(protocole, synthese_17):
    """Ce que l'étape 17 a publié pour une seule copie, pour trois copies dans trois fils et pour trois copies dans
    trois processus, à rappeler à côté sans le réécrire."""
    e17, combinaisons = protocole["etape_17"], (synthese_17 or {}).get("combinaisons", {})
    rappel = {}
    for cle in ("une_copie", "fils", "traitement"):
        c = combinaisons.get(combinaison(protocole, e17[cle]))
        if not c or not c.get("mesurees"):
            return None
        rappel[e17[cle]] = {"repetitions": c["mesurees"],
                            "total": {chiffre: _plage(c["total"][chiffre]) for chiffre in ("mediane", "p95")},
                            "calcul": {"mediane": _plage(c["calcul"]["mediane"])},
                            "images_sous_le_budget": _plage(c["images_sous_le_budget"])}
    return {"fichier": f"{e17['dossier']}/{e17['synthese']}", "arrivee": protocole["etape_11"]["arrivee"],
            "une_copie": e17["une_copie"], "fils": e17["fils"], "processus": e17["traitement"], "traitements": rappel,
            "note": "la mesure publiée de l'étape 17, avec la chaîne à 640 px : elle n'est pas réécrite"}


def rappel_de_l_etape_12(protocole, synthese_12):
    """Ce que l'étape 12 a publié dans le flux, avec une seule copie, pour la chaîne publiée et pour celle dont
    l'étape 1 passe à 320 px, à rappeler à côté sans le réécrire."""
    e12, rejeux = protocole["etape_12"], (synthese_12 or {}).get("flux", {})
    rappel = {}
    for chaine in (e12["reference"], e12["chaine"]):
        c = rejeux.get(chaine)
        if not c or not c.get("mesurees"):
            return None
        rappel[chaine] = {"repetitions": c["mesurees"],
                          "total": {chiffre: _plage(c["total"][chiffre]) for chiffre in ("mediane", "p95")},
                          "calcul": {"mediane": _plage(c["calcul"]["mediane"])}}
    return {"fichier": f"{e12['dossier']}/{e12['synthese']}", "reference": e12["reference"], "chaine": e12["chaine"],
            "chaines": rappel,
            "note": "la mesure publiée de l'étape 12 dans le flux, avec une seule copie du moteur : elle n'est pas "
                    "réécrite"}


def synthese(protocole, etape5, etape11, rapports, etape_10=None, etape_12=None, etape_17=None, details=None,
             chemin=PROTOCOLE):
    """Les répétitions côte à côte et la grille de lecture. La synthèse de l'étape 11 fait le tableau des deux
    traitements, avec ses quatre conditions; la lecture d'un traitement face à la référence est celle des étapes 16
    et 17 (inspection.lot_exporte) : la grille de l'étape 15, la lecture de l'étape et, à côté, les durées par
    instant. Cette étape y ajoute, pour chaque traitement, le nombre de copies, la façon de les tenir et les deux
    tailles de la chaîne. `etape_10`, `etape_12`, `etape_17` : les synthèses publiées de ces étapes, rappelées à
    côté; `details` : le détail publié de chaque rapport, dans le même ordre, d'où viennent les durées par instant.
    Rien ne dépend du moment où la synthèse est faite : relue, elle redonne le même fichier."""
    fusion, etape17 = protocole_du_flux(protocole, etape11), protocoles_lus(protocole)[0]
    resultat = flux.synthese(fusion, etape5, rapports, None, etape_10, chemin)
    if resultat.get("materiel_de_la_reference") is None:
        resultat.pop("materiel_de_la_reference", None)      # aucun traitement de cette étape n'utilise les poids PyTorch
    lire_plusieurs_traitements(resultat, protocole, fusion, rapports, details)
    de_l_etape_5 = (etape5["moteur"]["taille_etape1"], etape5["moteur"]["taille_etape2"])
    for c in resultat["combinaisons"].values():
        c["copies"] = {"nombre": etape17["copies"]["nombre"], "dans": fusion["traitements"][c["traitement"]]["copies"]}
        c["tailles"] = dict(zip(ETAPES, tailles_du_rejeu(protocole, c["traitement"]) or de_l_etape_5))
    for cle, rappel in (("etape_12", rappel_de_l_etape_12(protocole, etape_12)),
                        ("etape_17", rappel_de_l_etape_17(protocole, etape_17))):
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
    attendus, verifies = lire_les_modeles_et_les_verdicts(protocole, etape11, etape5, racine)["verdicts"], 0
    for rapport, detail in publies:
        ecarts, nombre = flux.ecarts_avec_le_detail(rapport, detail, attendus, budget, periode, decimales)
        if ecarts:
            raise Arret("le détail publié ne redonne pas le rapport : " + "; ".join(ecarts[:5]))
        verifies += nombre
    decoupage, e12, e17 = Path(racine) / etape5["mesure"]["decoupage"], protocole["etape_12"], protocole["etape_17"]

    def lue(fichier):
        return json.loads(fichier.read_text()) if fichier.exists() else None
    resultat = synthese(protocole, etape5, etape11, [rapport for rapport, _ in publies],
                        lue(decoupage / fusion["etape_10"]["dossier"] / etape10["mesure"]["synthese"]),
                        lue(decoupage / e12["dossier"] / e12["synthese"]),
                        lue(decoupage / e17["dossier"] / e17["synthese"]),
                        [detail for _, detail in publies], chemin)
    (dossier_des_mesures(protocole, etape5, racine) / protocole["mesure"]["synthese"]).write_text(
        json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
