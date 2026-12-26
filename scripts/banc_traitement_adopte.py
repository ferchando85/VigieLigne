"""L'adoption du traitement : le flux des trois caméras rejoué sur le découpage principal avec le rejeu fixé, pour le
point de départ, pour la chaîne publiée avec Core ML et pour le traitement, puis un contrôle de la commande
d'inspection en direct lancée avec le traitement (étape 22 du journal).

  python scripts/banc_traitement_adopte.py mesurer              # les répétitions du protocole, le contrôle, puis la synthèse
  python scripts/banc_traitement_adopte.py relire               # refait la synthèse à partir de ce qui est publié
  python scripts/banc_traitement_adopte.py mesurer --limite 2   # essai : une répétition et le contrôle sur 2 passages, à ne pas publier

Le protocole est écrit dans configs/traitement_adopte.toml, avant toute mesure : le rejeu fixé, les trois exécutions,
le nombre de répétitions, leur ordre, le contrôle de la commande, la grille de lecture et ce qui est publié à côté.
Le traitement, une copie des deux modèles par caméra dans trois processus, l'étape 1 à 320 px, le recadrage sur
plusieurs fils, est celui de l'étape 20 (configs/recadrage_fils.toml); les deux références reprennent des
traitements de l'étape 11 (configs/latence_flux.toml) : l'inspection en direct de l'étape 0, avec PyTorch par lots,
et la chaîne publiée avec Core ML, une seule copie. Ce script ne propose aucun autre réglage et n'exporte rien.

Dans chaque répétition, le même flux est rejoué de trois façons, chacune dans un processus à elle : la commande se
relance elle-même avec la sous-commande « executer », qui ne se lance pas à la main. Pour chaque image traitée, elle
relève l'attente, le calcul et le total, de la livraison au résultat; pour les deux exécutions Core ML, la chaîne
relève son calcul part par part et le rejeu relève, pour chaque image livrée, la durée de son décodage et le retard
de sa livraison. Après les répétitions, le contrôle : `python scripts/inspecter_en_direct.py --copie-par-camera`,
lancée une fois sur les 25 passages de test.

Une répétition complète n'est jamais refaite. Une répétition interrompue est mise de côté sous un autre nom et
refaite en entier. Le contrôle n'est pas refait s'il est allé au bout. Tout s'écrit dans
resultats/<découpage>/traitement_adopte/; le journal des pièces et la file de révision de chaque rejeu vont dans le
dossier de travail, hors du dépôt. « relire » se lance partout, sans Core ML ni jeu de données : il vérifie que
chaque chiffre des rapports et du contrôle se recalcule à partir du détail publié.

La chaîne n'est pas présentée comme temps réel : aucune caméra n'est branchée, et les images viennent du disque.
"""
import argparse
import json
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import traitement_adopte  # noqa: E402

SOUS_COMMANDES = ("mesurer", "relire", "executer")
LECTURES = {traitement_adopte.ADOPTE: "adopté", traitement_adopte.NON_ADOPTE: "non adopté",
            traitement_adopte.INCOMPLETE: "incomplète"}


def _plage(valeurs):
    if not valeurs:
        return "non mesuré"
    bas, haut = f"{min(valeurs):.1f}", f"{max(valeurs):.1f}"        # à la précision des pages
    return bas if bas == haut else f"{bas} à {haut}"


def dire_la_synthese(synthese):
    """Ce que la commande affiche de la synthèse : pour chaque traitement, la plus petite et la plus grande valeur
    des répétitions; le contrôle de la commande; puis la lecture de l'étape."""
    lignes = [f"De la livraison au résultat, en ms (budget par image {synthese['budget_ms_par_image']}, une image par "
              f"caméra toutes les {synthese['periode_ms']}), {synthese['repetitions_mesurees']} répétition(s) sur "
              f"{synthese['repetitions_prevues']} :"]
    for nom, c in synthese["combinaisons"].items():
        verdicts = f"{sum(c['memes_verdicts'])} sur {synthese['passages'] * c['mesurees']}"
        lignes.append(f"  {nom:<54} médiane {_plage(c['total']['mediane'])}, 95e centile {_plage(c['total']['p95'])}, "
                      f"calcul {_plage(c['calcul']['mediane'])}, verdicts attendus {verdicts}, "
                      f"images écartées {sum(c['images']['ecartees_tampon_plein'])}")
        if c.get("parts"):
            lignes.append(f"  {'':<54} aux instants complets : calcul {_plage(c['parts']['calcul'])}, "
                          f"recadrage {_plage(c['parts']['recadrage'])}")
    controle = synthese.get("controle")
    if controle:
        latence = controle["latence_ms"] or {}
        lignes.append(f"Contrôle, {controle['commande']} : {controle['pieces']} pièce(s) pour {controle['passages']} "
                      f"passage(s), {controle['memes_verdicts']} verdict(s) attendu(s), "
                      f"{controle['images']['ecartees_tampon_plein']} image(s) écartée(s), latence "
                      f"{latence.get('mediane')} à la médiane et {latence.get('p95')} au 95e centile : "
                      + ("tenu" if controle["tenu"] else "non tenu"))
    else:
        lignes.append("Contrôle de la commande : pas encore fait")
    lecture = synthese["lecture"]
    lignes.append(f"Selon la grille fixée avant la mesure, {lecture['traitement']} : {LECTURES[lecture['etape']]}"
                  + (f" (il manque : {', '.join(lecture['manque'])})" if lecture["manque"] else ""))
    return "\n".join(lignes)


def ce_qui_manque(etape5):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici : celles de l'étape 11 (Core ML, numpy, psutil).
    Liste vide si tout y est."""
    from scripts import banc_flux
    return banc_flux.ce_qui_manque(etape5)


def main(arguments=None):
    protocole, etape11, etape5, etape10 = traitement_adopte.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES, help="mesurer les répétitions et le contrôle, ou relire ce qui est "
                                                         "publié (« executer » est lancée par « mesurer », pas à la main)")
    ap.add_argument("--limite", type=int, help="essai : une répétition et le contrôle sur ce nombre de passages, écrits "
                                                "hors des mesures publiées")
    for option in ("--traitement", "--arrivee", "--etape1", "--etape2", "--sortie"):
        ap.add_argument(option, help=argparse.SUPPRESS)
    ap.add_argument("--seuil", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            synthese, verifies = traitement_adopte.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
            return
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("Le flux ne peut pas être mesuré ici : " + "; ".join(manques) + ". Installer l'environnement à "
                     f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
        import torch
        if etape5["reference"]["appareil"] == "mps" and not torch.backends.mps.is_available():
            sys.exit("Le GPU Apple (MPS) n'est pas disponible pour PyTorch : le point de départ ne peut pas être "
                     "mesuré. Rien n'a été écrit.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        if a.quoi == "executer":
            if None in (a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil, a.sortie):
                sys.exit("« executer » est lancée par « mesurer », avec ses arguments : elle ne se lance pas à la main.")
            from scripts import banc_flux
            sortie = Path(a.sortie)
            # les deux tailles viennent de la chaîne du traitement rejoué
            brut = banc_flux.rejouer_le_flux(traitement_adopte.protocole_du_flux(protocole, etape11), etape5,
                                             a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil, sortie.parent, a.limite,
                                             traitement_adopte.tailles_du_rejeu(protocole, etape11, a.traitement))
            sortie.write_text(json.dumps(brut, ensure_ascii=False))
            return
        traitement_adopte.mesurer(protocole, etape5, etape11, limite=a.limite)
        if a.limite:
            essai = traitement_adopte.controler(protocole, etape5, limite=a.limite)
            print("Essai : rien n'a été écrit dans les mesures publiées."
                  + ("" if essai else " Le contrôle de la commande n'est pas allé au bout."))
            if not essai:
                sys.exit(1)
            return
        publiees = traitement_adopte.repetitions_publiees(protocole, etape5, etape11)
        if publiees == protocole["repetitions"]["nombre"]:      # le contrôle vient après les répétitions
            traitement_adopte.controler(protocole, etape5)
        if publiees:
            synthese, verifies = traitement_adopte.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
    except traitement_adopte.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
