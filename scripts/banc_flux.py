"""De la livraison de l'image au résultat, les trois caméras ensemble : le flux de l'inspection en direct, rejoué
avec chaque moteur, et la latence mesurée image par image (étape 11 du journal).

  python scripts/banc_flux.py mesurer              # les répétitions du protocole, puis la synthèse
  python scripts/banc_flux.py relire               # refait la synthèse à partir des répétitions publiées, sans mesurer
  python scripts/banc_flux.py mesurer --limite 2   # essai : une répétition sur 2 passages, à ne pas publier

Le protocole est écrit dans configs/latence_flux.toml, avant toute mesure : les traitements, les deux façons de
livrer les images, le nombre de répétitions, l'ordre tiré au sort et la grille de lecture. Les poids, les formes, la
référence, le budget et l'environnement sont ceux de l'étape 5 (configs/latence_coreml.toml); les modèles Core ML,
les seuils et les verdicts hors ligne sont ceux que l'étape 10 a publiés. Ce script ne propose aucun autre réglage
et n'exporte rien.

Les étapes 5 et 10 donnent une image à la chaîne, attendent le résultat et donnent la suivante. Ici, trois fils de
caméra livrent leurs images à 15 images par seconde, comme scripts/inspecter_en_direct.py, et la chaîne les traite
comme elles arrivent : une image attend dans la file pendant que la chaîne traite celle d'une autre caméra. Pour
chaque image traitée, la commande relève l'attente dans la file, le calcul, et le total, de la livraison au résultat.

Chaque combinaison (un traitement, une arrivée) tourne dans un processus à elle : la commande se relance elle-même
avec la sous-commande « executer », qui ne se lance pas à la main. Une répétition complète n'est jamais refaite.
Une répétition interrompue est mise de côté sous un autre nom et refaite en entier. Tout s'écrit dans
resultats/<découpage>/flux_cameras/; le journal des pièces et la file de révision de chaque rejeu vont dans le
dossier de travail, hors du dépôt. « relire » se lance partout, sans Core ML ni jeu de données : il vérifie que
chaque chiffre des rapports se recalcule à partir du détail publié.

La chaîne n'est pas présentée comme temps réel : aucune caméra n'est branchée, et les images viennent du disque.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import flux  # noqa: E402

SOUS_COMMANDES = ("mesurer", "relire", "executer")
LECTURES = {flux.TENU: "tenu", flux.SUIVI: "suivi", flux.NON_SUIVI: "non suivi", flux.INCOMPLETE: "incomplète"}


def _plage(valeurs):
    if not valeurs:
        return "non mesuré"
    return f"{min(valeurs):.1f}" if min(valeurs) == max(valeurs) else f"{min(valeurs):.1f} à {max(valeurs):.1f}"


def dire_la_synthese(synthese):
    """Ce que la commande affiche de la synthèse : pour chaque combinaison, la plus petite et la plus grande valeur
    des répétitions, et la lecture de la grille; puis la lecture de l'étape."""
    lignes = [f"De la livraison au résultat, en ms (budget par image {synthese['budget_ms_par_image']}, une image par "
              f"caméra toutes les {synthese['periode_ms']}), sur {synthese['repetitions_mesurees']} répétition(s) :"]
    for nom, c in synthese["combinaisons"].items():
        lignes.append(f"  {nom:<26} médiane {_plage(c['total']['mediane'])}, 95e centile {_plage(c['total']['p95'])}, "
                      f"images écartées {sum(c['images']['ecartees_tampon_plein'])} -> {LECTURES[c['lecture']]}")
    lecture = synthese["lecture"]
    lignes.append(f"Lecture de l'étape, selon la grille fixée avant la mesure ({lecture['traitement']}, arrivée "
                  f"{lecture['arrivee']}) : {LECTURES[lecture['etape']]}")
    return "\n".join(lignes)


def ce_qui_manque(etape5):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici : celles des étapes 5 et 10 (Core ML, numpy,
    psutil). Liste vide si tout y est."""
    from scripts import banc_coreml_repete
    return banc_coreml_repete.ce_qui_manque(etape5)


def rejouer_le_flux(protocole, etape5, traitement, arrivee, etape1, etape2, seuil, travail, limite=None,
                    tailles=None):
    """Une combinaison, dans ce processus : charge les deux modèles, les échauffe, rejoue le flux des trois caméras
    à leur cadence et rend ce qui a été relevé. La boucle est celle de scripts/inspecter_en_direct.py. `tailles` :
    (taille de l'étape 1, taille de l'étape 2) quand l'étape 12 du journal rejoue le flux avec moins de pixels, quand
    l'étape 16 donne à l'étape 1 la forme de ses modèles exportés pour un lot, ou quand l'étape 18 donne 320 px à
    l'étape 1 de chaque copie; sans elles, les tailles sont celles de l'étape 5. Un traitement qui fixe `copies` (étape 17 du journal) donne à chaque caméra son tampon, son
    fil et sa copie des deux modèles : la boucle est alors celle de inspection.copies_du_moteur.servir. Un traitement
    qui fixe `parts` (étape 19 du journal) nomme la chaîne à charger, qui relève en plus son calcul part par part :
    le rejeu rend alors ces parts pour chaque image traitée et, pour chaque image livrée, la durée de son décodage et
    le retard de sa livraison. Un traitement qui fixe `decodage_apres_periodes` fait attendre le fil de chaque caméra
    après une livraison, avant de décoder l'image suivante."""
    import cv2

    from inspection import copies_du_moteur
    from inspection.chaine import ChaineInspection, reglages_de_la_version
    from inspection.chemins import DONNEES_BRUTES, fichier_decoupage, nom_appareil
    from inspection.conveyorad import charger_decoupage
    from inspection.en_ligne import CAMERAS, DetecteurArret, InspectionEnLigne, TamponBorne
    from inspection.journal import Journal, enregistrer_a_revoir
    from inspection.passage import OK
    from inspection.quantification import MOTEURS, REFERENCE
    from scripts.inspecter_en_direct import FilCamera, images_du_disque, ordonner, programme

    f, reglage = protocole["flux"], protocole["traitements"][traitement]
    decalages = protocole["arrivees"]["decalage_en_periodes"][arrivee]
    moteur, lot_max, cadence = reglage["moteur"], reglage["lot_max"], float(f["images_par_seconde"])
    copies = reglage.get("copies")      # une copie du moteur par caméra : dans des fils, ou dans des processus
    parts = reglage.get("parts")        # la chaîne qui relève son calcul part par part, écrite « module:nom »
    if f["cameras"] != len(CAMERAS) or len(decalages) != len(CAMERAS):
        raise flux.Arret(f"le protocole fixe {f['cameras']} caméras, la chaîne en ligne en nomme {len(CAMERAS)}")
    partitions, _ = charger_decoupage(fichier_decoupage(etape5["mesure"]["decoupage"]))
    cles = ordonner(partitions[f["partition"]], f["ordre_des_passages"])[:limite]
    evenements = programme(images_du_disque(DONNEES_BRUTES, cles), cles, cadence, f["pause_s"], f["arret_s"])

    # Core ML choisit lui-même ses unités de calcul : comme aux étapes 5 et 10, l'appareil demandé est le processeur
    appareil = etape5["reference"]["appareil"] if moteur == REFERENCE else "cpu"
    taille1, taille2 = tailles or (etape5["moteur"]["taille_etape1"], etape5["moteur"]["taille_etape2"])
    # des modèles exportés pour un lot de taille fixe (étape 16 du journal) : la chaîne complète les lots incomplets
    lot_fixe = {"lot_fixe": reglage["lot_fixe"]} if reglage.get("lot_fixe") else {}
    if copies:
        modeles = copies_du_moteur.Copies(copies, len(CAMERAS), (etape1, etape2, appareil, taille1, taille2),
                                          *([parts] if parts else []))
    else:
        classe = copies_du_moteur._fabrique(parts) if parts else ChaineInspection
        modeles = classe(etape1, etape2, appareil, taille1, taille2, **lot_fixe)
    releves, lots, retrait = [], [], [0.0]
    notes = [] if parts else None       # ce que la chaîne relève elle-même, image par image
    livraisons = [[] if parts else None for _ in CAMERAS]

    def inferer(lot):
        debut = time.perf_counter()
        if lot_max == 1:                # une image à la fois : le chemin du banc des étapes 5 et 10
            resultats = [modeles.traiter(image.pixels) for image in lot]
        else:                           # un seul appel de chaque modèle pour le lot
            resultats = modeles.traiter_lot([image.pixels for image in lot])
            lots.append(len(lot))
        calcul = (time.perf_counter() - debut) * 1000
        releves.extend((image.numero, CAMERAS.index(image.camera), (retrait[0] - image.instant) * 1000, calcul)
                       for image in lot)
        if notes is not None:
            notes.extend(resultat.get("ms") for resultat in resultats)
        return resultats

    dossier = Path(travail) / "rejeu"
    fichier_journal = dossier / "journal.sqlite"
    fichier_journal.unlink(missing_ok=True)             # une exécution = un journal
    journal = Journal(fichier_journal)

    def a_la_cloture(piece, vues, analyses):
        a_revoir = None
        if piece["verdict"] != OK:
            a_revoir = str(enregistrer_a_revoir(dossier / "a_revoir", piece, vues, analyses).relative_to(dossier))
        journal.noter(piece, a_revoir)

    chaine = InspectionEnLigne(inferer, seuil, CAMERAS, fin_piece_s=f["fin_piece_s"], noms_defaut=modeles.noms_defaut,
                               detecteur_arret=DetecteurArret() if f["detecteur_arret"] else None,
                               a_la_cloture=a_la_cloture, **reglages_de_la_version(f["chaine"]))
    modeles.echauffer(cv2.imread(str(evenements[0][2])), lot_max)       # avant le départ du flux, hors mesure

    # un tampon pour toutes les caméras; avec une copie du moteur par caméra, le même nombre d'images partagé entre
    # elles, chacune son tampon
    tampons = ([TamponBorne(f["tampon"] // len(CAMERAS)) for _ in CAMERAS] if copies
               else [TamponBorne(f["tampon"])] * len(CAMERAS))
    tampon = tampons[0]
    debut = time.strftime("%Y-%m-%d %H:%M:%S")
    depart = time.perf_counter() + 0.5
    apres = reglage.get("decodage_apres_periodes", 0.0) / cadence
    cameras = [FilCamera(camera, [e for e in evenements if e[1] == camera], le_sien, depart + decalage / cadence, cadence,
                         apres, livrees)
               for camera, decalage, le_sien, livrees in zip(CAMERAS, decalages, tampons, livraisons)]
    for fil in cameras:
        fil.start()
    while not copies:
        lot = tampon.retirer(lot_max, attente=0.02, regroupement=reglage["regroupement_ms"] / 1000)
        if lot:
            retrait[0] = time.perf_counter()
            chaine.traiter(lot)
        else:
            chaine.verifier_fin()
            if not any(fil.is_alive() for fil in cameras) and len(tampon) == 0:
                break
    if copies:
        try:
            copies_du_moteur.servir(chaine, modeles, tampons, cameras, releves, notes=notes)
        except BaseException:
            modeles.fermer()
            raise
    time.sleep(f["fin_piece_s"])
    chaine.verifier_fin(forcer=True)
    duree = time.perf_counter() - depart
    journal.fermer()
    if copies:
        modeles.fermer()
    if len(releves) != len(chaine.latences_ms):
        raise RuntimeError("la chaîne en ligne et la mesure ne comptent pas le même nombre d'images traitées")
    brut = {"traitement": traitement, "arrivee": arrivee, "moteur": moteur,
            "materiel": nom_appareil(appareil, None if moteur == REFERENCE else MOTEURS[etape5["moteur"]["nom"]].get("unites")),
            "seuil": seuil, "debut": debut, "flux_s": round(duree, 1), "passages": cles,
            "images": {"livrees": sum(t.deposees for t in set(tampons)),
                       "ecartees_tampon_plein": sum(t.ecartees for t in set(tampons)),
                       "livrees_en_retard": sum(fil.retards for fil in cameras), **chaine.compteurs},
            # le total est la latence de la chaîne en ligne elle-même, celle de l'inspection en direct publiée
            "par_image": [[numero, camera, file, calcul, total]
                          for (numero, camera, file, calcul), total in zip(releves, chaine.latences_ms)],
            "pieces": chaine.pieces}
    if lot_max > 1:
        brut["lots"] = lots
    if copies:
        brut["copies"] = {"nombre": len(modeles), "dans": copies}
    if parts:
        if len(notes) != len(releves) or not all(note and note.get("parts") for note in notes):
            raise RuntimeError("la chaîne n'a pas relevé ses parts pour chaque image traitée")
        colonnes = list(notes[0]["parts"]) if notes else []
        brut["parts"] = {"colonnes": colonnes, "images": [[note["parts"][colonne] for colonne in colonnes] for note in notes]}
        brut["livraisons"] = sorted([instant, rang, decodage, retard] for rang, livrees in enumerate(livraisons)
                                    for instant, decodage, retard in livrees)
    if reglage.get("decodage_apres_periodes"):          # écrit aussi pour un traitement qui ne relève pas ses parts
        brut["decodage_apres_periodes"] = reglage["decodage_apres_periodes"]
    return brut


def main(arguments=None):
    protocole, etape5, etape10 = flux.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES, help="mesurer les répétitions, ou relire celles qui sont publiées "
                                                         "(« executer » est lancée par « mesurer », pas à la main)")
    ap.add_argument("--limite", type=int, help="essai : une répétition sur ce nombre de passages, écrite hors des "
                                                "mesures publiées")
    for option in ("--traitement", "--arrivee", "--etape1", "--etape2", "--sortie"):
        ap.add_argument(option, help=argparse.SUPPRESS)
    ap.add_argument("--seuil", type=float, help=argparse.SUPPRESS)
    for option in ("--taille-etape1", "--taille-etape2"):          # données par l'étape 12 du journal seulement
        ap.add_argument(option, type=int, help=argparse.SUPPRESS)
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            synthese, verifies = flux.relire(protocole, etape5, etape10)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
            return
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("Le flux ne peut pas être mesuré ici : " + "; ".join(manques) + ". Installer l'environnement à "
                     f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
        import torch
        if etape5["reference"]["appareil"] == "mps" and not torch.backends.mps.is_available():
            sys.exit("Le GPU Apple (MPS) n'est pas disponible pour PyTorch : les traitements PyTorch du protocole ne "
                     "peuvent pas être mesurés. Rien n'a été écrit.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        if a.quoi == "executer":
            if None in (a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil, a.sortie):
                sys.exit("« executer » est lancée par « mesurer », avec ses arguments : elle ne se lance pas à la main.")
            sortie = Path(a.sortie)
            if (a.taille_etape1 is None) != (a.taille_etape2 is None):
                sys.exit("Les deux tailles se donnent ensemble, ou aucune.")
            brut = rejouer_le_flux(protocole, etape5, a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil,
                                   sortie.parent, a.limite, a.taille_etape1 and (a.taille_etape1, a.taille_etape2))
            sortie.write_text(json.dumps(brut, ensure_ascii=False))
            return
        faits = flux.mesurer(protocole, etape5, limite=a.limite)
        if a.limite:
            print("Essai : rien n'a été écrit dans les mesures publiées.")
        elif faits or flux.rapports_publies(protocole, etape5):
            synthese, verifies = flux.relire(protocole, etape5, etape10)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
    except flux.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
