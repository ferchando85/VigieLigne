"""Le traitement proposé dans les plis : l'étape 21 du journal (configs/traitement_dans_les_plis.toml).

Les étapes 17 à 20 proposent un traitement pour une ligne dont les trois caméras livrent ensemble : une copie des deux
modèles par caméra dans trois processus, l'étape 1 à 320 px, le recadrage calculé sur plusieurs fils. Il n'a été
mesuré que sur les passages de test du découpage principal, avec une seule paire de modèles. Ici, le flux des trois
caméras est rejoué dans chacun des 4 plis officiels, avec les modèles du pli et ses passages de test, de deux façons :
la chaîne publiée, une seule copie à 640 px, la référence; et le traitement que l'étape 20 a lu, que la grille lit.

  - protocole_du_flux : le protocole que lisent les fonctions de l'étape 11, pour un pli, tiré de celui de l'étape 20.
  - lire_l_etape_13 : pour chaque pli, les fichiers de modèles, le seuil et les verdicts hors ligne des deux chaînes,
    recalculés à partir des détections brutes que l'étape 13 a publiées, et comparés à son rapport.
  - verifier_les_modeles : les fichiers de chaque pli sur le disque sont ceux de la fiche de l'étape 13.
  - mesurer : les répétitions du protocole, pli après pli, avec la fonction de l'étape 11 (inspection.flux.mesurer).
    Une répétition complète n'est jamais refaite; une répétition interrompue est mise de côté et refaite.
  - lecture_d_un_pli, lecture_de_l_etape : la grille de cette étape, sur chaque pli puis sur les 4 réunis.
  - synthese : les plis côte à côte et la grille; à côté, hors de la grille, les durées des instants complets, le
    calcul et le recadrage, et les livraisons. Une fonction pure : elle ne lit que les rapports et leur détail.
  - relire : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse.

Le traitement lu, sa chaîne, ses copies et son rejeu sont ceux de l'étape 20 (inspection.recadrage_fils); les plis,
leurs modèles et leurs verdicts hors ligne, ceux de l'étape 13 (inspection.pixels_plis). Aucun fichier des étapes 0 à
20 n'est réécrit : tout s'écrit dans resultats/<pli>/traitement_dans_les_plis/ et, pour la synthèse, dans
resultats/traitement_dans_les_plis/.
"""
import json
import subprocess
import sys
from pathlib import Path

from . import flux, pixels, pixels_plis, recadrage_fils, repetitions
from .chemins import EXECUTIONS, RACINE, RESULTATS
from .parts_du_calcul import (CALCUL, COLONNES, FAMILLES, LIVRAISONS, livraisons_d_une_execution,
                              parts_d_une_execution)
from .recadrage_fils import RECADRAGE
from .un_seul_appel import COMPLETS, INCOMPLETE, _instants, _plage, tous_dessous

PROTOCOLE = RACINE / "configs" / "traitement_dans_les_plis.toml"
COMMANDE = RACINE / "scripts" / "banc_traitement_plis.py"
ETAPES = pixels.ETAPES
Arret = flux.Arret
# la grille de cette étape, sur les 4 plis réunis
CONFIRME_TENU, CONFIRME_DEPASSE, NON_CONFIRME = "confirme_budget_tenu", "confirme_budget_depasse", "non_confirme"
LECTURES = (CONFIRME_TENU, CONFIRME_DEPASSE, NON_CONFIRME, INCOMPLETE)
A_COTE = (CALCUL, RECADRAGE)            # ce que la synthèse garde des parts : la médiane du calcul, celle du recadrage


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 21, puis ceux des étapes 11, 5 et 10) : le premier ne redéfinit rien de ce que fixent
    les trois autres."""
    import tomllib
    protocole = tomllib.loads(Path(chemin).read_text())
    return (protocole, *flux.charger_protocoles(Path(chemin).parent / protocole["etape_11"]["protocole"]))


def protocoles_lus(protocole, configs=None):
    """(protocole de l'étape 20, protocole de l'étape 13), que cette étape lit dans le même dossier que le sien : le
    traitement lu, sa chaîne et son rejeu pour le premier; les plis, leurs passages et leurs modèles pour le second."""
    import tomllib
    configs = Path(configs) if configs else PROTOCOLE.parent
    return tuple(tomllib.loads((configs / protocole[etape]["protocole"]).read_text()) for etape in ("etape_20", "etape_13"))


def traitements(protocole):
    """(la référence, le traitement que la grille lit)."""
    t = protocole["traitements"]
    if len(t["lus"]) != 1:
        raise Arret("cette étape lit un seul traitement face à la référence")
    return t["reference"], t["lus"][0]


def plis(protocole, configs=None):
    """{pli: nombre de passages de test}, dans l'ordre du protocole de l'étape 13."""
    de_l_etape_13 = protocoles_lus(protocole, configs)[1]["plis"]
    return dict(zip(de_l_etape_13["noms"], de_l_etape_13["passages_de_test"]))


def protocole_du_flux(protocole, etape11, pli=None, configs=None):
    """Le protocole que lisent les fonctions de l'étape 11 (inspection.flux), pour cette étape. De l'étape 20, tels
    quels : le flux, la chaîne en ligne, les étapes 5 et 10, l'état de la machine, la précision, et le traitement
    qu'elle a lu. De cette étape : le dossier des mesures, la référence (la chaîne publiée, une seule copie, avec le
    rejeu du traitement lu), les répétitions. Avec `pli` : le nombre de ses passages de test et l'ordre de ses
    répétitions. Une seule arrivée."""
    etape20, etape13 = protocoles_lus(protocole, configs)
    e11, e13, e20, t = protocole["etape_11"], protocole["etape_13"], protocole["etape_20"], protocole["traitements"]
    if (e11["protocole"], e11["arrivee"]) != (etape20["etape_11"]["protocole"], etape20["etape_11"]["arrivee"]):
        raise Arret("le flux et l'arrivée ne sont pas ceux que l'étape 20 lit dans le protocole de l'étape 11")
    base = recadrage_fils.protocole_du_flux(etape20, etape11, configs)
    reference, lu = traitements(protocole)
    if lu != e20["traitement"] or lu != recadrage_fils.traitements(etape20)[1] or lu in t:
        raise Arret(f"le traitement « {lu} » n'est pas celui que l'étape 20 a lu, pris tel quel dans son protocole")
    du_lu, de_reference, publiee = base["traitements"][lu], t.get(reference) or {}, etape11["traitements"][e11["traitement"]]
    if de_reference.get("copies") or any(de_reference.get(cle) != publiee[cle] for cle in publiee):
        raise Arret(f"la référence « {reference} » n'est pas la chaîne publiée de l'étape 11 : une seule copie, une "
                    "image à la fois")
    if de_reference.get("decodage_apres_periodes") != du_lu["decodage_apres_periodes"]:
        raise Arret(f"la référence « {reference} » n'est pas rejouée comme le traitement lu")
    if (de_reference.get("chaine"), du_lu["chaine"]) != (e13["reference"], e13["chaine"]) \
            or not {e13["reference"], e13["chaine"]} <= set(etape13["chaines"]["ordre"]) \
            or e13["reference"] != etape13["chaines"]["reference"]:
        raise Arret("les chaînes des deux exécutions ne sont pas celles que l'étape 13 a passées dans les plis")
    if tuple(protocole["parts"]["colonnes"]) != COLONNES or tuple(protocole["parts"]["familles"]) != FAMILLES \
            or tuple(protocole["livraisons"]["colonnes"]) != LIVRAISONS:
        raise Arret("les parts ou les livraisons du protocole ne sont pas celles que la commande relève")
    if protocole["parts"]["releve"] != etape20["parts"]["releve"]:
        raise Arret("la référence ne charge pas la chaîne qui relève ses parts à l'étape 19")
    noms = plis(protocole, configs)
    if list(protocole["ordre"]["plis"]) != list(noms):
        raise Arret("l'ordre des répétitions n'est pas écrit pour chacun des plis de l'étape 13, dans leur ordre")
    fusion = {**base, "mesure": protocole["mesure"],
              "traitements": {"noms": [reference, lu], reference: {**de_reference, "parts": protocole["parts"]["releve"]},
                              lu: du_lu},
              "repetitions": protocole["repetitions"], "ordre": {cle: protocole["ordre"][cle] for cle in ("tirage", "graine")},
              "lecture": {"traitement": lu, "arrivee": e11["arrivee"], "precision_ms": base["lecture"]["precision_ms"]}}
    if pli is not None:
        if pli not in noms:
            raise Arret(f"« {pli} » n'est pas un pli de l'étape 13")
        fusion["flux"] = {**base["flux"], "passages": noms[pli]}
        fusion["ordre"]["repetitions"] = protocole["ordre"]["plis"][pli]
    return fusion


def tailles_du_rejeu(protocole, etape11, traitement, configs=None):
    """(taille de l'étape 1, taille de l'étape 2) à donner au rejeu : celles de la chaîne du traitement."""
    return pixels.tailles(protocole_du_flux(protocole, etape11, None, configs)["traitements"][traitement]["chaine"])


def etape5_du_pli(etape5, pli):
    """Le protocole de l'étape 5, pour un pli : seul change le découpage dont les passages de test sont rejoués."""
    return {**etape5, "mesure": {**etape5["mesure"], "decoupage": pli}}


def dossier_des_mesures(protocole, pli, racine=RESULTATS):
    return Path(racine) / pli / protocole["mesure"]["dossier"]


def dossier_de_la_synthese(protocole, racine=RESULTATS):
    return Path(racine) / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : le journal et la file de révision de chaque rejeu, les essais."""
    return EXECUTIONS / "traitement_dans_les_plis"


# ------------------------------------------------------------------ ce que l'étape 13 a publié pour chaque pli

def lire_l_etape_13(protocole, etape11, racine=RESULTATS, configs=None):
    """{pli: ce que la mesure de l'étape 11 relit pour chaque moteur} : la fiche de ses deux fichiers, son seuil et
    ses verdicts hors ligne. Le seuil, sans arrondi, et les verdicts sont recalculés à partir des détections brutes
    que l'étape 13 a publiées, comme elle le fait elle-même, puis comparés à son rapport. Dans chaque pli, les
    verdicts hors ligne de la chaîne du traitement lu doivent être ceux de la chaîne publiée, passage par passage, et
    leur étape 2 le même fichier. Le premier point qui manque arrête : rien n'est exporté ni réévalué ici."""
    from .evaluation import evaluer
    fusion = protocole_du_flux(protocole, etape11, None, configs)
    etape13, e13 = protocoles_lus(protocole, configs)[1], protocole["etape_13"]
    dossier = Path(racine) / e13["dossier"]
    for nom in (e13["modeles"], e13["rapport"]):
        if not (dossier / nom).exists():
            raise Arret(f"{nom} manque dans les mesures publiées de l'étape 13 : cette étape en relit les plis")
    fiche, rapport = (json.loads((dossier / e13[cle]).read_text()) for cle in ("modeles", "rapport"))
    reference, lu = traitements(protocole)
    chaines = {fusion["traitements"][nom]["moteur"]: fusion["traitements"][nom]["chaine"] for nom in (reference, lu)}
    moteur_reference, moteur_lu = (fusion["traitements"][nom]["moteur"] for nom in (reference, lu))
    lus = {}
    for pli, passages in plis(protocole, configs).items():
        modeles, seuils, verdicts = {}, {}, {}
        for moteur, chaine in chaines.items():
            brut = pixels_plis.lire_le_brut(etape13, dossier, pli, chaine)
            publiee = ((rapport.get("plis") or {}).get(pli) or {}).get("chaines", {}).get(chaine) or {}
            if brut is None or not publiee.get("passages"):
                raise Arret(f"l'étape 13 n'a pas publié les détections et les verdicts de la chaîne « {chaine} » dans le "
                            f"pli {pli}")
            bilan = evaluer(brut[0]["vues"], brut[1]["vues"])
            seuils[moteur] = bilan["seuil"]["seuil"]
            verdicts[moteur] = {cle: rendu["verdict"] for cle, rendu in sorted(bilan["verdicts_test"].items())}
            if round(seuils[moteur], 4) != publiee["verdicts"]["seuil"] \
                    or verdicts[moteur] != {p["cle"]: p["verdict"] for p in publiee["passages"]}:
                raise Arret(f"les détections brutes de la chaîne « {chaine} » dans le pli {pli} ne redonnent pas le seuil "
                            "et les verdicts du rapport de l'étape 13")
            if len(verdicts[moteur]) != passages:
                raise Arret(f"la chaîne « {chaine} » ne rend pas {passages} verdicts dans le pli {pli}")
            de_la_fiche = ((fiche.get("plis") or {}).get(pli) or {}).get("modeles") or {}
            modeles[moteur] = {etape: {cle: (de_la_fiche.get(str(taille)) or {}).get(etape, {}).get(cle)
                                       for cle in ("fichier", "sha256")}
                               for etape, taille in zip(ETAPES, pixels.tailles(chaine))}
            if not all(modele["sha256"] for modele in modeles[moteur].values()):
                raise Arret(f"la fiche des modèles de l'étape 13 ne porte pas les deux fichiers de la chaîne « {chaine} » "
                            f"dans le pli {pli}")
        if verdicts[moteur_lu] != verdicts[moteur_reference]:
            raise Arret(f"dans le pli {pli}, les verdicts hors ligne de la chaîne « {chaines[moteur_lu]} » ne sont pas "
                        f"ceux de la chaîne « {chaines[moteur_reference]} », passage par passage")
        if modeles[moteur_lu]["etape2"]["sha256"] != modeles[moteur_reference]["etape2"]["sha256"]:
            raise Arret(f"dans le pli {pli}, l'étape 2 des deux chaînes n'est pas le même fichier")
        lus[pli] = {"fiche": {"modeles": modeles}, "seuils": seuils, "verdicts": verdicts}
    return lus


def verifier_les_modeles(protocole, etape11, etape5, dossier_poids=None, racine=RESULTATS, configs=None,
                         verifier=pixels_plis.verifier_les_modeles):
    """{pli: {moteur: {étape: chemin}}} : les fichiers de chaque pli sur le disque sont ceux de la fiche de
    l'étape 13, avec sa propre vérification. Un fichier manquant ou changé arrête la mesure."""
    fusion = protocole_du_flux(protocole, etape11, None, configs)
    etape13, e13 = protocoles_lus(protocole, configs)[1], protocole["etape_13"]
    fiche = json.loads((Path(racine) / e13["dossier"] / e13["modeles"]).read_text())
    chemins = verifier(fiche, etape13, etape5, dossier_poids)
    return {pli: {reglage["moteur"]: pixels.modeles_de_la_chaine(chemins[pli], reglage["chaine"])
                  for reglage in (fusion["traitements"][nom] for nom in traitements(protocole))}
            for pli in plis(protocole, configs)}


# ------------------------------------------------------------------ la mesure

def executer_dans_un_processus(protocole_flux, etape5, traitement, arrivee, modeles, seuil, travail, limite=None):
    """Un rejeu du flux, dans un processus à lui (scripts/banc_traitement_plis.py executer) : rend ce qu'il a relevé.
    Le processus relit le protocole de cette étape, pour le pli nommé : `protocole_flux` ne lui est pas transmis."""
    sortie = Path(travail) / "execution.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.unlink(missing_ok=True)
    commande = [sys.executable, str(COMMANDE), "executer", "--pli", etape5["mesure"]["decoupage"],
                "--traitement", traitement, "--arrivee", arrivee, "--etape1", str(modeles["etape1"]),
                "--etape2", str(modeles["etape2"]), "--seuil", repr(float(seuil)), "--sortie", str(sortie)] \
        + (["--limite", str(limite)] if limite else [])
    code = subprocess.run(commande, timeout=flux.DELAI_D_UNE_EXECUTION_S).returncode
    if code != 0 or not sortie.exists():
        raise RuntimeError(f"le rejeu du flux a échoué (code {code})")
    return json.loads(sortie.read_text())


def mesurer(protocole, etape5, etape11, racine=RESULTATS, limite=None, travail=None, dossier_poids=None,
            executer=executer_dans_un_processus, relever=repetitions.etat_de_la_machine,
            verifier=verifier_les_modeles, chemin=PROTOCOLE):
    """Les répétitions du protocole, pli après pli, avec la fonction de mesure de l'étape 11 : dans chaque pli, elle
    relève l'état de la machine, vérifie avant chaque répétition l'empreinte des fichiers de modèles, suit l'ordre
    écrit, ne refait jamais une répétition complète et met de côté une répétition interrompue. Avec `limite`, c'est
    un essai : une répétition par pli, sur ce nombre de passages, écrite hors des mesures publiées. Rend {pli: les
    rapports des répétitions mesurées dans cet appel}."""
    lus = lire_l_etape_13(protocole, etape11, racine)
    travail, faits = Path(travail) if travail else dossier_de_travail(), {}
    for pli in plis(protocole):
        def lire(fusion, etape5, racine, pli=pli):
            return lus[pli]

        def verifier_le_pli(fiche, etape5, dossier_poids, pli=pli):
            return verifier(protocole, etape11, etape5, dossier_poids, racine)[pli]
        print(f"pli {pli}", flush=True)
        faits[pli] = flux.mesurer(protocole_du_flux(protocole, etape11, pli), etape5_du_pli(etape5, pli), racine, limite,
                                  travail / pli, dossier_poids, executer, relever, verifier_le_pli, chemin, lire)
    return faits


# ------------------------------------------------------------------ la lecture, fixée avant la mesure

def lecture_d_un_pli(lue, reference, prevues, decimales=1):
    """La grille du protocole, dans un pli. `lue`, `reference` : les deux traitements tels que la synthèse de
    l'étape 11 les met côte à côte, avec sa propre lecture (« tenu », « suivi », « non suivi »). « incomplète » :
    moins de répétitions mesurées que prévu pour l'un des deux; aucune autre lecture n'est alors donnée. « non
    confirmé » : une image perdue, un verdict changé ou un résultat après l'image suivante, à une répétition au moins
    du traitement lu; ou ses 95e centiles du total ne sont pas tous sous ceux de la référence. Sinon « confirmé,
    budget tenu » quand le budget par image tient à chaque répétition, « confirmé, budget dépassé » autrement."""
    if lue["mesurees"] < prevues or reference["mesurees"] < prevues:
        return INCOMPLETE
    if lue["lecture"] == flux.NON_SUIVI or not tous_dessous(lue["total"]["p95"], reference["total"]["p95"], prevues,
                                                            decimales):
        return NON_CONFIRME
    return CONFIRME_TENU if lue["lecture"] == flux.TENU else CONFIRME_DEPASSE


def lecture_de_l_etape(lectures, prevus):
    """La grille sur les plis réunis. `lectures` : {pli: lecture du pli}; `prevus` : les plis du protocole.
    « incomplète » dès qu'un pli manque ou l'est; « non confirmé » dès qu'un pli l'est; « confirmé, budget tenu »
    si chaque pli l'est; « confirmé, budget dépassé » autrement."""
    rendues = [lectures.get(pli, INCOMPLETE) for pli in prevus]
    for lecture in (INCOMPLETE, NON_CONFIRME):
        if lecture in rendues:
            return lecture
    return CONFIRME_TENU if all(lecture == CONFIRME_TENU for lecture in rendues) else CONFIRME_DEPASSE


# ------------------------------------------------------------------ la synthèse

def _a_cote(c, rapports, details, cameras):
    """Ajoute à un traitement d'un pli ce que cette étape publie à côté de la grille, à partir du détail : les durées
    par instant, la médiane du calcul et du recadrage aux instants complets, et ce que le rejeu a relevé en livrant,
    une valeur par répétition."""
    mesurees = {}
    for rapport, detail in zip(rapports, details):
        for execution in rapport["executions"]:
            if (execution["traitement"], execution["arrivee"]) == (c["traitement"], c["arrivee"]) and execution.get("conditions"):
                mesurees[rapport["numero"]] = next(d for d in detail["executions"] if d["rang"] == execution["rang"])
    numeros = sorted(mesurees)
    if not numeros:
        return
    c["instants"] = _instants([mesurees[n]["images"] for n in numeros], cameras)
    parts = {n: parts_d_une_execution(mesurees[n], cameras) for n in numeros}
    livraisons = {n: livraisons_d_une_execution(mesurees[n], cameras) for n in numeros}
    if all(parts.values()):
        c["parts"] = {"repetitions": numeros, "images": [parts[n]["images"] for n in numeros],
                      **{part: [parts[n][part] for n in numeros] for part in A_COTE}}
    if all(livraisons.values()):
        c["livraisons"] = {
            "repetitions": numeros, **{cle: [livraisons[n][cle] for n in numeros] for cle in ("livrees", "decodees")},
            **{duree: {chiffre: [livraisons[n][f"{duree}_ms"][chiffre] for n in numeros if livraisons[n][f"{duree}_ms"]]
                       for chiffre in flux.CHIFFRES} for duree in ("decodage", "retard", "ecart")}}


def synthese_d_un_pli(protocole, etape5, etape11, pli, rapports, details=None, chemin=PROTOCOLE):
    """Un pli : ses répétitions côte à côte, avec la synthèse de l'étape 11 et ses quatre conditions pour chaque
    traitement; la lecture du pli selon la grille de cette étape; et, à côté, ce que le détail permet d'ajouter."""
    fusion = protocole_du_flux(protocole, etape11, pli)
    resultat = flux.synthese(fusion, etape5_du_pli(etape5, pli), rapports, None, None, chemin)
    resultat.pop("meta")
    resultat.pop("materiel_de_la_reference", None)       # aucun traitement de cette étape n'utilise les poids PyTorch
    reference, lu = traitements(protocole)
    prevues, decimales = protocole["repetitions"]["nombre"], flux.decimales_de_la_grille(fusion)
    arrivee, cameras = protocole["etape_11"]["arrivee"], protocole["instants_complets"]["images"]
    c_reference, c_lu = (resultat["combinaisons"][f"{nom}/{arrivee}"] for nom in (reference, lu))
    for c in resultat["combinaisons"].values():
        reglage = fusion["traitements"][c["traitement"]]
        c["tailles"] = dict(zip(ETAPES, pixels.tailles(reglage["chaine"])))
        c["copies"] = reglage.get("copies") or "une seule"
        if details:
            _a_cote(c, rapports, details, cameras)
    resultat["lecture"] = {
        "selon_la_grille_de_l_etape_11": {nom: c["lecture"] for nom, c in ((reference, c_reference), (lu, c_lu))},
        "plus_court": tous_dessous(c_lu["total"]["p95"], c_reference["total"]["p95"], prevues, decimales),
        "lecture": lecture_d_un_pli(c_lu, c_reference, prevues, decimales)}
    return resultat


def _ensemble(plis_lus, combinaison):
    """Un traitement sur tous les plis mesurés : chaque chiffre, toutes répétitions confondues."""
    tous = [pli["combinaisons"][combinaison] for pli in plis_lus.values()]
    ensemble = {"mesurees": sum(c["mesurees"] for c in tous), "echecs": sum(c["echecs"] for c in tous),
                "total": {chiffre: _plage([v for c in tous for v in c["total"][chiffre]]) for chiffre in ("mediane", "p95")},
                "calcul": {"mediane": _plage([v for c in tous for v in c["calcul"]["mediane"]])},
                "images_ecartees": sum(sum(c["images"]["ecartees_tampon_plein"]) for c in tous),
                "images_livrees_en_retard": sum(sum(c["images"]["livrees_en_retard"]) for c in tous),
                "passages": sum(pli["passages"] * c["mesurees"] for pli, c in zip(plis_lus.values(), tous)),
                "memes_verdicts": sum(sum(c["memes_verdicts"]) for c in tous),
                "conditions": {condition: sum(c["conditions"][condition] for c in tous) for condition in flux.CONDITIONS}}
    if all(c.get("instants") for c in tous):
        ensemble["instants_complets"] = {"total": {"p95": _plage(
            [v for c in tous for v in c["instants"][COMPLETS]["total"]["p95"]])}}
    if all(c.get("parts") for c in tous):
        ensemble["parts"] = {part: _plage([v for c in tous for v in c["parts"][part]]) for part in A_COTE}
    return ensemble


def rappel_de_l_etape_13(protocole, rapport_13):
    """Ce que l'étape 13 a publié hors ligne pour la chaîne du traitement lu, à rappeler à côté sans le réécrire."""
    e13 = protocole["etape_13"]
    bilan = ((rapport_13 or {}).get("bilan") or {}).get(e13["chaine"])
    if not bilan:
        return None
    return {"fichier": f"{e13['dossier']}/{e13['rapport']}", "chaine": e13["chaine"], "reference": e13["reference"],
            **{cle: bilan[cle] for cle in ("plis", "passages", "verdicts_identiques", *pixels_plis.PERDUES)},
            "note": "la mesure publiée de l'étape 13, hors ligne : elle n'est pas réécrite"}


def rappel_de_l_etape_20(protocole, synthese_20):
    """Ce que l'étape 20 a publié pour le traitement lu, sur le découpage principal, à rappeler à côté."""
    e20 = protocole["etape_20"]
    c = (synthese_20 or {}).get("combinaisons", {}).get(f"{e20['traitement']}/{protocole['etape_11']['arrivee']}")
    if not c or not c.get("mesurees"):
        return None
    return {"fichier": f"{e20['dossier']}/{e20['synthese']}", "traitement": e20["traitement"],
            "decoupage": synthese_20.get("decoupage"), "repetitions": c["mesurees"],
            "total": {chiffre: _plage(c["total"][chiffre]) for chiffre in ("mediane", "p95")},
            "note": "la mesure publiée de l'étape 20, sur le découpage principal : elle n'est pas réécrite"}


def synthese(protocole, etape5, etape11, par_pli, etape_13=None, etape_20=None, chemin=PROTOCOLE):
    """Les plis côte à côte et la grille de lecture. `par_pli` : {pli: (rapports des répétitions complètes, leur
    détail dans le même ordre)}, pour les plis mesurés. `etape_13`, `etape_20` : le rapport et la synthèse publiés
    de ces étapes, rappelés à côté. Rien ne dépend du moment où la synthèse est faite : relue, elle redonne le même
    fichier."""
    fusion = protocole_du_flux(protocole, etape11)
    reference, lu = traitements(protocole)
    prevus, arrivee = list(plis(protocole)), protocole["etape_11"]["arrivee"]
    plis_lus = {pli: synthese_d_un_pli(protocole, etape5, etape11, pli, *par_pli[pli], chemin)
                for pli in prevus if par_pli.get(pli) and par_pli[pli][0]}
    lectures = {pli: lu_ici["lecture"]["lecture"] for pli, lu_ici in plis_lus.items()}
    premier = next(iter(plis_lus.values()), {})
    resultat = {
        "meta": {"protocole": Path(chemin).name, "commande": f"{protocole['mesure']['commande']} relire",
                 "repetitions": {pli: {str(r["numero"]): {cle: r["meta"].get(cle) for cle in ("protocole_sha256", "date", "fin", "code")}
                                       for r in par_pli[pli][0]} for pli in plis_lus}},
        "materiel": premier.get("materiel"),
        "budget_ms_par_image": round(flux.budget_ms(etape5), 1), "periode_ms": round(flux.periode_ms(fusion), 1),
        "plis_prevus": prevus, "repetitions_prevues": protocole["repetitions"]["nombre"],
        "plis": plis_lus,
        "ensemble": {nom: _ensemble(plis_lus, f"{nom}/{arrivee}") for nom in (reference, lu)} if plis_lus else {},
        "lecture": {"reference": reference, "traitement": lu, "arrivee": arrivee,
                    "precision_ms": fusion["lecture"]["precision_ms"], "plis": lectures,
                    "etape": lecture_de_l_etape(lectures, prevus)}}
    for cle, rappel in (("etape_13", rappel_de_l_etape_13(protocole, etape_13)),
                        ("etape_20", rappel_de_l_etape_20(protocole, etape_20))):
        if rappel:
            resultat[cle] = rappel
    return resultat


# ------------------------------------------------------------------ relire ce qui est publié

def rapports_publies(protocole, etape5, etape11, racine=RESULTATS):
    """{pli: ([rapports], [détails])} des répétitions complètes publiées, pour les plis qui en ont."""
    publies = {}
    for pli in plis(protocole):
        du_pli = flux.rapports_publies(protocole_du_flux(protocole, etape11, pli), etape5_du_pli(etape5, pli), racine)
        if du_pli:
            publies[pli] = ([rapport for rapport, _ in du_pli], [detail for _, detail in du_pli])
    return publies


def relire(protocole, etape5, etape10, etape11, racine=RESULTATS, chemin=PROTOCOLE):
    """Refait la synthèse à partir des rapports publiés, sans rien mesurer, après avoir vérifié que chaque chiffre se
    recalcule à partir du détail publié. Rend (synthèse, nombre de chiffres vérifiés)."""
    publies = rapports_publies(protocole, etape5, etape11, racine)
    if not publies:
        raise Arret("aucune répétition complète n'est mesurée : pas de synthèse")
    fusion = protocole_du_flux(protocole, etape11)
    budget, periode, decimales = flux.budget_ms(etape5), flux.periode_ms(fusion), flux.decimales_de_la_grille(fusion)
    lus, verifies = lire_l_etape_13(protocole, etape11, racine), 0
    for pli, (rapports, details) in publies.items():
        for rapport, detail in zip(rapports, details):
            ecarts, nombre = flux.ecarts_avec_le_detail(rapport, detail, lus[pli]["verdicts"], budget, periode, decimales)
            if ecarts:
                raise Arret(f"dans le pli {pli}, le détail publié ne redonne pas le rapport : " + "; ".join(ecarts[:5]))
            verifies += nombre
    e13, e20 = protocole["etape_13"], protocole["etape_20"]
    publie_13 = Path(racine) / e13["dossier"] / e13["rapport"]
    publie_20 = Path(racine) / etape5["mesure"]["decoupage"] / e20["dossier"] / e20["synthese"]
    resultat = synthese(protocole, etape5, etape11, publies,
                        json.loads(publie_13.read_text()) if publie_13.exists() else None,
                        json.loads(publie_20.read_text()) if publie_20.exists() else None, chemin)
    dossier = dossier_de_la_synthese(protocole, racine)
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / protocole["mesure"]["synthese"]).write_text(json.dumps(resultat, indent=1, ensure_ascii=False))
    return resultat, verifies
