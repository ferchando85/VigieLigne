"""Le détecteur de défauts réentraîné à 320 px : l'étape 14 du journal (configs/moins_de_pixels_reentraine.toml).

À l'étape 13, la chaîne dont les deux étapes passent à 320 px n'est pas confirmée dans les plis : elle y perd une
pièce défectueuse et un passage conforme. Ses modèles étaient entraînés à 640 px. Ici, l'étape 2 est réentraînée à
320 px, avec la recette que chaque découpage a publiée à 640 px, et la chaîne est jugée à nouveau face à la chaîne à
640 px : dans les 4 plis officiels et dans le découpage principal. Seule la taille à l'entraînement change.

  - entrainer : un entraînement par découpage, avec la commande du dépôt (scripts/entrainer.py), la recette relue
    dans le fichier d'entraînement publié à 640 px, et 320 px. Un entraînement fait n'est pas refait.
  - exporter_les_modeles : une fois, les deux étapes de chaque découpage aux deux tailles et l'étape 2 réentraînée,
    avec la fonction d'export de l'étape 5; la fiche porte l'empreinte de chaque fichier de poids et de chaque modèle.
  - mesurer : dans chaque découpage, chaque chaîne passe une fois sur la validation puis sur le test, dans un
    processus à elle, avec la commande d'inférence du banc; ses détections brutes sont copiées dans les mesures
    publiées.
  - juger : les verdicts, les comptes et la grille de lecture, qui sont ceux de l'étape 13 (inspection/pixels_plis.py),
    puis ce qui est rapporté à côté. Une fonction pure : elle ne lit que les détections brutes publiées et des
    fichiers déjà publiés, et redonne le même résultat chaque fois.
  - relire : refait ce jugement à partir des détections brutes publiées et le compare au rapport publié.

Ce module ne charge aucun modèle : l'entraînement est celui du dépôt, l'inférence celle du banc
(scripts/inferer_passages.py). Aucun fichier des étapes 0, 12 et 13 n'est réécrit : la mesure s'écrit dans
resultats/moins_de_pixels_reentraine/, et les entraînements sous un nom nouveau, à côté de ceux de chaque découpage.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import pixels, pixels_plis, repetitions
from .chemins import EXECUTIONS, POIDS, RACINE, RESULTATS, nom_appareil, versions
from .quantification import (MOTEURS, exporter, forme_fixe, octets, tailles_des_passages, unites_de_calcul,
                             versions_moteur)

PROTOCOLE = RACINE / "configs" / "moins_de_pixels_reentraine.toml"
ETAPES = pixels.ETAPES
REENTRAINEE = "etape2_reentrainee"                # dans la fiche des modèles : les poids de l'étape 2 réentraînée
INCOMPLETE, NON_CONFIRMEE, CONFIRMEE = pixels_plis.INCOMPLETE, pixels_plis.NON_CONFIRMEE, pixels_plis.CONFIRMEE
PERDUES, A_COTE = pixels_plis.PERDUES, pixels_plis.A_COTE
FAIT, A_FAIRE, DEJA_FAIT = "fait", "a_faire", "deja_fait"
# ce que la recette publiée fixe, et l'option de scripts/entrainer.py qui le reçoit
OPTIONS_DE_LA_RECETTE = {"modele_de_depart": "--modele", "epoques_demandees": "--epoques", "patience": "--patience",
                         "lot": "--lot", "graine": "--graine"}
RESUME_D_UN_ENTRAINEMENT = ("taille", "modele_de_depart", "epoques_demandees", "epoques_faites", "patience", "lot", "graine",
                            "appareil", "duree_min", "date", "versions", "validation", "test")
Arret = repetitions.Arret


# ------------------------------------------------------------------ le protocole et ses emplacements

def charger_protocoles(chemin=PROTOCOLE):
    """(protocole de l'étape 14, puis ceux des étapes 12 et 5) : le premier ne redéfinit rien de ce que fixent les
    deux autres."""
    import tomllib
    protocole, dossier = tomllib.loads(Path(chemin).read_text()), Path(chemin).parent
    etape12 = tomllib.loads((dossier / protocole["etape_12"]["protocole"]).read_text())
    return protocole, etape12, tomllib.loads((dossier / etape12["etape_5"]["protocole"]).read_text())


def comme_a_l_etape_13(protocole):
    """Le protocole tel que les fonctions de l'étape 13 le lisent : elles appellent « plis » les découpages où la
    chaîne est jugée. Ce qui est compté et la grille de lecture sont les leurs; rien n'en est récrit ici."""
    return {**protocole, "plis": protocole["decoupages"],
            "mesure": {**protocole["mesure"], "brut": protocole["mesure"]["brut"].replace("{decoupage}", "{pli}")}}


def cle_reentrainee(protocole):
    """« 320r » : dans le nom d'une chaîne et dans la fiche des modèles, l'étape 2 réentraînée, servie à sa taille."""
    return f"{protocole['entrainement']['taille']}{protocole['chaines']['marque_du_reentrainement']}"


def dossier_des_mesures(protocole, racine=RESULTATS):
    return Path(racine) / protocole["mesure"]["dossier"]


def dossier_de_travail():
    """Hors du dépôt publié (dossier ignoré par git) : ce que la commande d'inférence écrit, et les essais."""
    return EXECUTIONS / "moins_de_pixels_reentraine"


def fichier_brut(protocole, dossier, decoupage, partition, chaine):
    return pixels_plis.fichier_brut(comme_a_l_etape_13(protocole), dossier, decoupage, partition, chaine)


# ------------------------------------------------------------------ l'entraînement : la recette publiée, à 320 px

def nom_reentraine(protocole):
    """« etape2_type_320 » : le nom des poids réentraînés et de leur fichier d'entraînement."""
    return protocole["entrainement"]["jeu"] + protocole["entrainement"]["suffixe"]


def fichier_d_entrainement(protocole, decoupage, racine=RESULTATS):
    return Path(racine) / decoupage / f"entrainement_{nom_reentraine(protocole)}.json"


def poids_reentraines(protocole, decoupage, dossier_poids=None):
    return (Path(dossier_poids) if dossier_poids else POIDS) / decoupage / f"{nom_reentraine(protocole)}.pt"


def recette(protocole, decoupage, racine=RESULTATS):
    """Ce que l'entraînement publié de l'étape 2 du découpage, à 640 px, fixe pour celui-ci : les réglages que le
    protocole nomme, et les versions avec lesquelles il a tourné. Un fichier absent ou incomplet arrête tout."""
    e = protocole["entrainement"]
    fichier = Path(racine) / decoupage / e["recette"]
    if not fichier.exists():
        raise Arret(f"{e['recette']} manque pour le découpage {decoupage} : la recette de son étape 2 se lit là")
    publiee = json.loads(fichier.read_text())
    manquants = [cle for cle in e["repris_de_la_recette"] if cle not in publiee]
    if manquants or publiee.get("jeu") != e["jeu"]:
        raise Arret(f"{e['recette']} du découpage {decoupage} ne donne pas la recette de l'étape 2 "
                    f"({', '.join(manquants) or 'un autre jeu'})")
    return {**{cle: publiee[cle] for cle in e["repris_de_la_recette"]},
            "versions": {paquet: (publiee.get("versions") or {}).get(paquet) for paquet in e["memes_versions"]}}


def commande_d_entrainement(protocole, decoupage, reglages):
    """La commande d'entraînement du dépôt, pour un découpage : la recette publiée, et la taille de cette étape."""
    e = protocole["entrainement"]
    commande = [sys.executable, str(RACINE / e["commande"].removeprefix("python ")), "--jeu", e["jeu"],
                "--decoupage", decoupage, "--taille", str(e["taille"]), "--suffixe", e["suffixe"]]
    for cle in e["repris_de_la_recette"]:
        commande += [OPTIONS_DE_LA_RECETTE[cle], str(reglages[cle])]
    return commande


def etat_de_l_entrainement(protocole, decoupage, racine=RESULTATS, dossier_poids=None):
    """« fait » si les poids réentraînés et leur fichier d'entraînement sont là, « à faire » si aucun des deux n'y
    est. L'un sans l'autre arrête tout : rien n'est remplacé ni deviné."""
    fiche, poids = fichier_d_entrainement(protocole, decoupage, racine), poids_reentraines(protocole, decoupage, dossier_poids)
    if fiche.exists() and poids.exists():
        return FAIT
    if fiche.exists() or poids.exists():
        present, absent = (fiche, poids) if fiche.exists() else (poids, fiche)
        raise Arret(f"pour le découpage {decoupage}, {present.name} est là sans {absent.name} : le déplacer avant "
                    "d'entraîner, rien n'est remplacé ici")
    return A_FAIRE


def verifier_l_entrainement(protocole, decoupage, racine=RESULTATS):
    """Le fichier d'entraînement à 320 px d'un découpage dit bien ce que le protocole fixe : le jeu, la taille, la
    recette publiée à 640 px et ses versions. Rend ce fichier, lu. Un écart arrête tout : la taille ne serait plus
    seule à changer."""
    e, attendu = protocole["entrainement"], recette(protocole, decoupage, racine)
    fichier = fichier_d_entrainement(protocole, decoupage, racine)
    if not fichier.exists():
        raise Arret(f"{fichier.name} manque pour le découpage {decoupage} : l'étape 2 n'y est pas réentraînée")
    fait = json.loads(fichier.read_text())
    ecarts = [f"{cle} : {fait.get(cle)} au lieu de {valeur}"
              for cle, valeur in {"jeu": e["jeu"], "taille": e["taille"],
                                  **{cle: attendu[cle] for cle in e["repris_de_la_recette"]}}.items()
              if fait.get(cle) != valeur]
    ecarts += [f"{paquet} {(fait.get('versions') or {}).get(paquet)} au lieu de {version}"
               for paquet, version in attendu["versions"].items() if (fait.get("versions") or {}).get(paquet) != version]
    if ecarts:
        raise Arret(f"{fichier.name} du découpage {decoupage} ne suit pas la recette publiée à 640 px : " + "; ".join(ecarts))
    return fait


def entrainer(protocole, racine=RESULTATS, dossier_poids=None, lancer=subprocess.run, versions_ici=versions):
    """Les entraînements du protocole : l'étape 2 de chaque découpage à 320 px, un à la fois, chacun dans un
    processus à lui, dans l'ordre écrit. Toutes les recettes sont lues et l'environnement est vérifié avant le
    premier entraînement. Un entraînement déjà fait n'est pas refait; un entraînement qui échoue arrête la suite.
    Rend [{découpage, état, durée}]."""
    noms = protocole["decoupages"]["noms"]
    recettes = {decoupage: recette(protocole, decoupage, racine) for decoupage in noms}
    etats = {decoupage: etat_de_l_entrainement(protocole, decoupage, racine, dossier_poids) for decoupage in noms}
    if A_FAIRE in etats.values():
        ici = versions_ici()
        for decoupage in (d for d in noms if etats[d] == A_FAIRE):
            ecarts = [f"{paquet} {ici.get(paquet)} ici, {version} pour la recette"
                      for paquet, version in recettes[decoupage]["versions"].items() if ici.get(paquet) != version]
            if ecarts:
                raise Arret(f"l'environnement n'est pas celui de l'entraînement à 640 px du découpage {decoupage} ("
                            + "; ".join(ecarts) + ") : rien n'est entraîné")
    faits = []
    for decoupage in noms:
        if etats[decoupage] == FAIT:
            verifier_l_entrainement(protocole, decoupage, racine)
            print(f"{decoupage} : déjà entraîné à {protocole['entrainement']['taille']} px, rien n'est refait", flush=True)
            faits.append({"decoupage": decoupage, "etat": DEJA_FAIT})
            continue
        commande = commande_d_entrainement(protocole, decoupage, recettes[decoupage])
        print(f"{decoupage} : " + " ".join(commande[1:]), flush=True)
        debut = time.time()
        code = lancer(commande, env={**os.environ, "VIGIELIGNE_RESULTATS": str(racine)}).returncode
        if code != 0:
            raise Arret(f"l'entraînement du découpage {decoupage} a échoué (code {code}) : les suivants ne sont pas lancés")
        if etat_de_l_entrainement(protocole, decoupage, racine, dossier_poids) != FAIT:
            raise Arret(f"l'entraînement du découpage {decoupage} n'a écrit ni ses poids ni son fichier d'entraînement")
        fait = verifier_l_entrainement(protocole, decoupage, racine)
        faits.append({"decoupage": decoupage, "etat": FAIT, "duree_min": round((time.time() - debut) / 60, 1)})
        print(f"{decoupage} : {fait.get('epoques_faites')} époques faites, {faits[-1]['duree_min']} min", flush=True)
    return faits


# ------------------------------------------------------------------ les modèles : cinq exports par découpage

def poids_des_decoupages(protocole, etape5, dossier_poids=None):
    """{découpage: {étape 1, étape 2, étape 2 réentraînée: fichier des poids PyTorch}}. Un fichier absent arrête tout."""
    racine, chemins = Path(dossier_poids) if dossier_poids else POIDS, {}
    for decoupage in protocole["decoupages"]["noms"]:
        chemins[decoupage] = {**{etape: racine / decoupage / etape5["poids"][etape] for etape in ETAPES},
                              REENTRAINEE: poids_reentraines(protocole, decoupage, dossier_poids)}
        for chemin in chemins[decoupage].values():
            if not chemin.exists():
                raise Arret(f"les poids {chemin.name} du découpage {decoupage} manquent dans le dossier des poids")
    return chemins


def _note_des_poids(protocole, etape5, decoupage, etape, empreinte):
    """Ce que la fiche dit d'un fichier de poids à 640 px : publié ou non, sans rien affirmer qu'elle ne vérifie."""
    if decoupage != protocole["decoupages"]["principal"]:
        return {"note": "poids non publiés, restés sur la machine de mesure depuis l'entraînement du pli"}
    version = etape5["poids"]["version"]
    if empreinte == repetitions._poids_publies(etape5)[etape][1]:
        return {"version_publiee": version, "note": f"le fichier de la version {version} publiée"}
    return {"version_publiee": None, "note": f"empreinte différente de celle du fichier de la version {version} publiée"}


def exporter_les_modeles(protocole, etape12, etape5, racine=RESULTATS, dossier_poids=None, racine_publiee=RESULTATS):
    """Exporte une fois, pour chaque découpage, ses deux étapes aux deux tailles et son étape 2 réentraînée, avec la
    fonction et les réglages de l'étape 5 et les formes de l'étape 12, dans un dossier à eux, à côté des poids du
    découpage; écrit la fiche des modèles (l'empreinte des poids et celle de chaque modèle) et la rend. Tous les
    poids et tous les fichiers d'entraînement sont vérifiés avant le premier export. Si la fiche existe, rien n'est
    refait : une mesure déjà faite ne porterait plus sur les mêmes fichiers. `racine` reçoit la fiche; `racine_publiee`
    est l'endroit où chaque découpage a ses fichiers d'entraînement."""
    sortie = dossier_des_mesures(protocole, racine) / protocole["mesure"]["modeles"]
    if sortie.exists():
        raise Arret(f"les modèles de cette étape sont déjà exportés ({sortie.name} existe) : rien n'est refait")
    moteur, precision = etape5["moteur"], etape12["etape_5"]["variante"]
    regles, prevues = MOTEURS[moteur["nom"]], pixels.formes(etape12)
    poids = poids_des_decoupages(protocole, etape5, dossier_poids)           # les 15 fichiers, avant le premier export
    entrainements = {d: fichier_d_entrainement(protocole, d, racine_publiee) for d in poids}
    for decoupage in poids:
        verifier_l_entrainement(protocole, decoupage, racine_publiee)
    taille_reentrainee, cle = protocole["entrainement"]["taille"], cle_reentrainee(protocole)
    fiche = {"meta": {**pixels.meta(protocole, "exporter", PROTOCOLE), "date": time.strftime("%Y-%m-%d %H:%M")},
             "materiel": nom_appareil("cpu", regles.get("unites")),
             "versions": dict(versions(), **versions_moteur(moteur["nom"])),
             "variante": pixels.variante(etape12, etape5), "quantification": regles.get(precision), "decoupages": {}}
    dossier_des_modeles = protocole["decoupages"]["dossier_des_modeles"]

    def exporter_un(decoupage, source, taille, etape):
        modele = source.parent / dossier_des_modeles / f"{source.stem}_{precision}_{taille}{regles['extension']}"
        if modele.exists():
            raise Arret(f"{modele.name} existe déjà dans le dossier des modèles du découpage {decoupage}, sans sa "
                        "fiche : le déplacer avant d'exporter, rien n'est remplacé ici")
        modele.parent.mkdir(parents=True, exist_ok=True)
        duree = exporter(source, moteur["nom"], precision, prevues[taille][etape], None, 0.5, modele, "cpu")
        print(f"{decoupage}, {source.stem} à {taille} px : {modele.name}, {list(prevues[taille][etape])}, {duree} s", flush=True)
        return {"fichier": modele.name, "sha256": repetitions.empreinte(modele), "taille_mo": round(octets(modele) / 1e6, 1),
                "export_s": duree, "unites_de_calcul": unites_de_calcul(modele),
                "dossier": f"poids/{decoupage}/{dossier_des_modeles}", "forme": list(prevues[taille][etape])}

    for decoupage, chemins in poids.items():
        cameras = tailles_des_passages(decoupage)
        for taille in pixels_plis.tailles_des_modeles(protocole):
            try:
                calculee = forme_fixe(cameras, taille)
            except ValueError as erreur:
                raise Arret(str(erreur)) from erreur
            if calculee != prevues[taille]["etape1"]:
                raise Arret(f"à {taille} px, les images des caméras du découpage {decoupage} mènent à la forme "
                            f"{list(calculee)}, et le protocole de l'étape 12 écrit {list(prevues[taille]['etape1'])}")
        modeles = {str(taille): {etape: exporter_un(decoupage, chemins[etape], taille, etape) for etape in ETAPES}
                   for taille in pixels_plis.tailles_des_modeles(protocole)}
        modeles[cle] = {"etape2": exporter_un(decoupage, chemins[REENTRAINEE], taille_reentrainee, "etape2")}
        empreintes = {etape: repetitions.empreinte(chemins[etape]) for etape in (*ETAPES, REENTRAINEE)}
        fiche["decoupages"][decoupage] = {
            "images_des_cameras": sorted(list(t) for t in cameras),
            "poids": {**{etape: {"fichier": chemins[etape].name, "sha256": empreintes[etape],
                                 **_note_des_poids(protocole, etape5, decoupage, etape, empreintes[etape])}
                         for etape in ETAPES},
                      REENTRAINEE: {"fichier": chemins[REENTRAINEE].name, "sha256": empreintes[REENTRAINEE],
                                    "entrainement": entrainements[decoupage].name,
                                    "entrainement_sha256": repetitions.empreinte(entrainements[decoupage]),
                                    "note": "poids non publiés, restés sur la machine de mesure depuis leur entraînement"}},
            "modeles": modeles}
    fiche["versions"].update(versions_moteur(moteur["nom"]))
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(fiche, indent=1, ensure_ascii=False))
    print(f"-> {sortie}")
    return fiche


def verifier_les_modeles(fiche, protocole, etape5, dossier_poids=None, racine_publiee=RESULTATS):
    """Les poids, les fichiers d'entraînement et les modèles sur le disque sont ceux de la fiche; rend
    {découpage: {taille, ou taille suivie de la marque: {étape: chemin}}}. Un fichier manquant ou changé arrête la
    mesure : elle ne porterait plus sur les mêmes modèles."""
    poids, chemins = poids_des_decoupages(protocole, etape5, dossier_poids), {}
    for decoupage in protocole["decoupages"]["noms"]:
        if decoupage not in fiche["decoupages"]:
            raise Arret(f"la fiche des modèles ne dit rien du découpage {decoupage}")
        du_decoupage = fiche["decoupages"][decoupage]
        for etape, publie in du_decoupage["poids"].items():
            if repetitions.empreinte(poids[decoupage][etape]) != publie["sha256"]:
                raise Arret(f"les poids {publie['fichier']} du découpage {decoupage} ne sont plus ceux de la fiche "
                            "(empreinte différente)")
        entrainement = fichier_d_entrainement(protocole, decoupage, racine_publiee)
        attendue = du_decoupage["poids"][REENTRAINEE]["entrainement_sha256"]
        if not entrainement.exists() or repetitions.empreinte(entrainement) != attendue:
            raise Arret(f"{entrainement.name} du découpage {decoupage} n'est plus le fichier de la fiche")
        chemins[decoupage] = {}
        for cle, etapes in du_decoupage["modeles"].items():
            chemins[decoupage][cle] = {}
            for etape, modele in etapes.items():
                chemin = poids[decoupage][etape].parent / Path(modele["dossier"]).name / modele["fichier"]
                if not chemin.exists():
                    raise Arret(f"{modele['fichier']} manque pour le découpage {decoupage} : les modèles de la fiche ne "
                                "sont plus tous là")
                if repetitions.empreinte(chemin) != modele["sha256"]:
                    raise Arret(f"{modele['fichier']} du découpage {decoupage} n'est plus le fichier de la fiche "
                                "(empreinte différente)")
                chemins[decoupage][cle][etape] = chemin
    return chemins


# ------------------------------------------------------------------ le jugement : celui de l'étape 13, et ce qui est à côté

def duree_par_image(vues):
    """La durée par image de la chaîne sur des passages, premières images exclues, comme dans tout le dépôt : le
    nombre d'images, la médiane et le 95e centile (ms). Une seule passe, sur une machine qui n'est pas tenue au
    calme : une indication, dont la grille ne lit rien. None si les détections ne portent aucune durée."""
    resume = repetitions.latence_des_durees(repetitions.durees_par_image(vues))
    return resume and {"images": resume["images"], **{chiffre: resume["chaine_sans_lecture"][chiffre]
                                                      for chiffre in ("mediane", "p95")}}


def entrainements(protocole, racine_publiee=RESULTATS):
    """Pour chaque découpage, ce que l'entraînement de l'étape 2 a publié à 640 px (la recette) et à 320 px : les
    réglages, la durée et ce qu'il mesure sur la validation et sur le test. None pour un fichier qui manque."""
    def resume(fichier):
        if not fichier.exists():
            return None
        lu = json.loads(fichier.read_text())
        return {cle: lu.get(cle) for cle in RESUME_D_UN_ENTRAINEMENT}
    return {decoupage: {"recette": resume(Path(racine_publiee) / decoupage / protocole["entrainement"]["recette"]),
                        "reentraine": resume(fichier_d_entrainement(protocole, decoupage, racine_publiee))}
            for decoupage in protocole["decoupages"]["noms"]}


def juger_un_decoupage(protocole, etape12, decoupage, dossier, racine_publiee=RESULTATS, echecs=None):
    """Un découpage, jugé comme un pli de l'étape 13 : le seuil, les verdicts et la localisation de chaque chaîne,
    puis chaque chaîne comparée à la référence, avec la version 1 de la chaîne (la grille) et relue avec la règle de
    la version nommée par le protocole (à côté). S'y ajoute, à côté, la durée par image de chaque chaîne sur le test."""
    vue = comme_a_l_etape_13(protocole)
    juge = pixels_plis.juger_un_pli(vue, etape12, decoupage, dossier, racine_publiee, echecs)
    juge["reference_et_evaluation_publiee"] = juge.pop("reference_et_pli_publie")
    for chaine, resultat in juge["chaines"].items():
        if "echec" not in resultat:
            resultat["duree_par_image"] = duree_par_image(pixels_plis.lire_le_brut(vue, dossier, decoupage, chaine)[1]["vues"])
    return juge


def juger(protocole, etape12, dossier, racine_publiee=RESULTATS, echecs=None):
    """Ce que le rapport dit : chaque découpage jugé, les bilans des découpages réunis, ce que les entraînements ont
    publié, et la lecture de l'étape, par la grille de l'étape 13 lue sur ces découpages."""
    vue, chaines = comme_a_l_etape_13(protocole), protocole["chaines"]
    cle_version = f"version_{protocole['a_cote']['version_de_la_chaine']}"
    juges = {decoupage: juger_un_decoupage(protocole, etape12, decoupage, dossier, racine_publiee, echecs)
             for decoupage in protocole["decoupages"]["noms"]}

    def bilan(chaine, *ou):
        reunis = pixels_plis.faire_le_bilan(vue, juges, chaine, *ou)
        return {"decoupages": reunis.pop("plis"), **reunis}
    compares = pixels_plis.chaines_comparees(protocole)
    return {"chaines": {"reference": chaines["reference"], "lue": chaines["lue"], "a_cote": list(chaines["a_cote"])},
            "decoupages": juges,
            "bilan": {chaine: bilan(chaine) for chaine in compares},
            f"bilan_{cle_version}": {chaine: bilan(chaine, f"comparaisons_{cle_version}", cle_version) for chaine in compares},
            "entrainements": entrainements(protocole, racine_publiee),
            "lecture": {"chaine": chaines["lue"], "reference": chaines["reference"],
                        "etape": pixels_plis.lecture_de_l_etape(vue, juges)}}


# ------------------------------------------------------------------ la mesure

def mesurer(protocole, etape12, etape5, racine=RESULTATS, limite=None, travail=None, dossier_poids=None,
            mesurer_chaine=pixels_plis.mesurer_une_chaine, verifier=verifier_les_modeles, chemin=PROTOCOLE,
            racine_publiee=RESULTATS):
    """La mesure du protocole : dans chaque découpage, chaque chaîne une fois, dans l'ordre écrit. Elle n'est faite
    qu'une fois : si le rapport existe, rien n'est refait. Une mesure interrompue avant son rapport est refaite en
    entier, et ce qui en était écrit est mis de côté. Une chaîne qui échoue est notée avec son échec, les autres
    passent quand même. Avec `limite`, c'est un essai : ce nombre de vues par partition, écrit hors des mesures
    publiées. Rend le rapport."""
    mesure, publie, vue = protocole["mesure"], dossier_des_mesures(protocole, racine), comme_a_l_etape_13(protocole)
    travail = Path(travail) if travail else dossier_de_travail()
    fiche_des_modeles = publie / mesure["modeles"]
    if not fiche_des_modeles.exists():
        raise Arret("les modèles de cette étape ne sont pas encore exportés : lancer d'abord la sous-commande « exporter »")
    fiche = json.loads(fiche_des_modeles.read_text())
    dossier = travail / "essai" if limite else publie
    sortie = dossier / mesure["rapport"]
    if sortie.exists() and not limite:
        raise Arret(f"la mesure est déjà faite ({sortie.name} existe) : rien n'est refait")
    racine_brut = dossier / "banc" if limite else travail / "banc"
    ancien_brut = dossier / Path(mesure["brut"]).parts[0]
    for reste, nom in ((racine_brut, "banc_abandonne"), (ancien_brut, "brut_abandonne")):
        if reste.exists():                       # les détections d'une mesure interrompue ne se mêlent pas à celle-ci
            rang = pixels_plis._mettre_de_cote(reste, travail / "mis_de_cote", nom)
            print(f"mesure interrompue ou essai précédent : {reste.name} mis de côté sous le numéro {rang}", flush=True)
    chemins = verifier(fiche, protocole, etape5, dossier_poids, racine_publiee)
    dossier.mkdir(parents=True, exist_ok=True)
    moteur, ordre, debut, echecs = etape5["moteur"]["nom"], protocole["chaines"]["ordre"], time.time(), {}
    rapport = {"meta": {**pixels.meta(protocole, "mesurer", chemin), "date": time.strftime("%Y-%m-%d %H:%M")},
               "materiel": nom_appareil("cpu", MOTEURS[moteur].get("unites")),
               "versions": dict(versions(), **versions_moteur(moteur)), "variante": pixels.variante(etape12, etape5),
               "modeles": {decoupage: {cle: {etape: modele["sha256"] for etape, modele in etapes.items()}
                                       for cle, etapes in fiche["decoupages"][decoupage]["modeles"].items()}
                           for decoupage in protocole["decoupages"]["noms"]}}
    if limite:
        rapport["limite_vues"] = limite          # essai : pas une mesure à publier
    for decoupage in protocole["decoupages"]["noms"]:
        for chaine in ordre:
            try:
                mesurer_chaine(decoupage, chaine, pixels.modeles_de_la_chaine(chemins[decoupage], chaine), racine_brut, limite)
                pixels_plis.publier_le_brut(vue, racine_brut, dossier, decoupage, chaine)
            except Exception as erreur:  # noqa: BLE001  (une chaîne qui échoue ne doit pas faire perdre les autres)
                echecs[(decoupage, chaine)] = pixels_plis._echec(erreur)
        juge = juger_un_decoupage(protocole, etape12, decoupage, dossier, racine_publiee, echecs)
        for rang, chaine in enumerate(ordre, 1):
            print(f"{decoupage}, chaîne {rang}/{len(ordre)}, {chaine} : {pixels_plis._ligne_d_un_pli(juge, chaine)}", flush=True)
    rapport.update(juger(protocole, etape12, dossier, racine_publiee, echecs))
    rapport["meta"]["fin"], rapport["meta"]["duree_s"] = time.strftime("%Y-%m-%d %H:%M"), round(time.time() - debut, 1)
    sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False))
    print(f"-> {sortie}", flush=True)
    return rapport


# ------------------------------------------------------------------ relire : les verdicts refaits sans rien mesurer

def rapport_publie(protocole, racine=RESULTATS):
    fichier = dossier_des_mesures(protocole, racine) / protocole["mesure"]["rapport"]
    return json.loads(fichier.read_text()) if fichier.exists() else None


def relire(protocole, etape12, racine=RESULTATS, racine_publiee=RESULTATS):
    """Refait le jugement à partir des détections brutes et des fichiers d'entraînement publiés, sans rien mesurer,
    et le compare au rapport publié : les verdicts, les comptes, ce qui est rapporté à côté et la lecture doivent
    s'y retrouver tels quels. Rend (rapport, nombre de verdicts refaits). Un écart arrête tout : le rapport ne serait
    plus celui des fichiers publiés."""
    rapport = rapport_publie(protocole, racine)
    if rapport is None:
        raise Arret("la mesure n'est pas faite : pas de rapport à relire")
    echecs = {(decoupage, chaine): resultat["echec"] for decoupage, juge in rapport["decoupages"].items()
              for chaine, resultat in juge["chaines"].items() if "echec" in resultat}
    refait = json.loads(json.dumps(juger(protocole, etape12, dossier_des_mesures(protocole, racine), racine_publiee, echecs)))
    ecarts = [cle for cle, valeur in refait.items() if rapport.get(cle) != valeur]
    if ecarts:
        raise Arret("les fichiers publiés ne redonnent pas le rapport : " + ", ".join(ecarts))
    return rapport, sum(len(resultat.get("passages", [])) for juge in refait["decoupages"].values()
                        for resultat in juge["chaines"].values())
