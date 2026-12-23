"""Le recadrage sur plusieurs fils : le flux des trois caméras rejoué avec Core ML, une copie des deux modèles par
caméra dans trois processus et l'étape 1 à 320 px, le recadrage entre les deux modèles calculé sur un fil puis sur
plusieurs, et le calcul de chaque image relevé part par part (étape 20 du journal).

  python scripts/banc_recadrage_fils.py mesurer              # les répétitions du protocole, puis la synthèse
  python scripts/banc_recadrage_fils.py relire               # refait la synthèse à partir des répétitions publiées
  python scripts/banc_recadrage_fils.py mesurer --limite 2   # essai : une répétition sur 2 passages, à ne pas publier

Le protocole est écrit dans configs/recadrage_fils.toml, avant toute mesure : les deux exécutions, le nombre de
répétitions, leur ordre, la grille de lecture et ce qui est publié à côté. La copie par caméra, la chaîne dont
l'étape 1 passe à 320 px, son seuil, ses verdicts hors ligne, le rejeu qui décode après le calcul et les parts
relevées sont ceux de l'étape 19 (configs/parts_du_calcul.toml); le flux, la chaîne en ligne et l'arrivée des images
sont ceux de l'étape 11 (configs/latence_flux.toml). Ce script ne propose aucun autre réglage et n'exporte rien.

À l'étape 19, le recadrage entre les deux modèles est la plus grosse part du calcul d'une image hors des appels au
moteur, et il est calculé sur un seul fil. Ici, le même flux est rejoué de deux façons, avec les mêmes fichiers : le
traitement que l'étape 19 a lu, qui sert de référence; et le même, le recadrage calculé sur plusieurs fils. Le carré
recadré est le même, octet pour octet : les deux modèles reçoivent les mêmes images. Pour chaque image traitée, la
commande relève l'attente dans le tampon, le calcul et le total, de la livraison au résultat; la copie relève son
calcul part par part; et, pour chaque image livrée, le rejeu relève la durée de son décodage et le retard de sa
livraison.

Chaque traitement tourne dans un processus à lui : la commande se relance elle-même avec la sous-commande
« executer », qui ne se lance pas à la main. Une répétition complète n'est jamais refaite. Une répétition
interrompue est mise de côté sous un autre nom et refaite en entier. Tout s'écrit dans
resultats/<découpage>/recadrage_fils/; le journal des pièces et la file de révision de chaque rejeu vont dans le
dossier de travail, hors du dépôt. « relire » se lance partout, sans Core ML ni jeu de données : il vérifie que
chaque chiffre des rapports se recalcule à partir du détail publié.

La chaîne n'est pas présentée comme temps réel : aucune caméra n'est branchée, et les images viennent du disque.
"""
import argparse
import json
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import recadrage_fils  # noqa: E402

SOUS_COMMANDES = ("mesurer", "relire", "executer")
LECTURES = {recadrage_fils.PLUS_COURT_TENU: "plus court, budget tenu",
            recadrage_fils.PLUS_COURT: "plus court, budget dépassé", recadrage_fils.PAS_PLUS_COURT: "pas plus court",
            recadrage_fils.NON_SUIVI: "non suivi", recadrage_fils.INCOMPLETE: "incomplète"}
PARTS = {recadrage_fils.CALCUL: "calcul d'une image", recadrage_fils.RECADRAGE: "recadrage",
         "moteur": "appels au moteur", "autour": "autour des appels", "remise": "remise"}


def _plage(valeurs):
    if not valeurs:
        return "non mesuré"
    bas, haut = f"{min(valeurs):.1f}", f"{max(valeurs):.1f}"        # à la précision des pages
    return bas if bas == haut else f"{bas} à {haut}"


def _ecart(valeurs):
    """Un écart entre deux exécutions, avec son signe; un écart qui s'écrit zéro n'en a pas."""
    def signe(x):
        ecrit = f"{abs(x):.1f}"
        return ecrit if ecrit == "0.0" else ("+" if x > 0 else "-") + ecrit
    if not valeurs:
        return "non mesuré"
    bas, haut = signe(min(valeurs)), signe(max(valeurs))
    return bas if bas == haut else f"{bas} à {haut}"


def dire_la_synthese(synthese):
    """Ce que la commande affiche de la synthèse : pour chaque traitement, la plus petite et la plus grande valeur
    des répétitions; la lecture du recadrage sur plusieurs fils, et celle de l'étape; puis, à côté, le calcul part
    par part et le recadrage par caméra."""
    lignes = [f"De la livraison au résultat, en ms (budget par image {synthese['budget_ms_par_image']}, une image par "
              f"caméra toutes les {synthese['periode_ms']}), sur {synthese['repetitions_mesurees']} répétition(s) :"]
    for nom, c in synthese["combinaisons"].items():
        lignes.append(f"  {nom:<54} médiane {_plage(c['total']['mediane'])}, 95e centile {_plage(c['total']['p95'])}, "
                      f"calcul {_plage(c['calcul']['mediane'])}, images écartées {sum(c['images']['ecartees_tampon_plein'])}")
    lecture = synthese["lecture"]
    for nom, lue in lecture["traitements"].items():
        lignes.append(f"Selon la grille fixée avant la mesure, {nom} face à {lecture['reference']} : "
                      f"{LECTURES[lue['lecture']]}")
    lignes.append(f"Lecture de l'étape : {LECTURES[lecture['etape']]}")
    parts = synthese.get("parts")
    if parts:
        lignes.append("À côté, hors de la grille, médianes aux instants complets, en ms (recadrage sur un fil, sur "
                      "plusieurs fils; puis ce que plusieurs fils changent) :")
        colonnes = [synthese["combinaisons"][f"{parts[cle]}/{lecture['arrivee']}"] for cle in ("reference", "fils")]
        for part, nom in PARTS.items():
            lignes.append(f"  {nom:<20} " + " | ".join(_plage(c["parts"][part]) for c in colonnes)
                          + f" | {_ecart([-valeur for valeur in parts['retire'][part]])}")
        for camera in colonnes[0]["recadrage_par_camera"]:
            lignes.append(f"  recadrage, caméra {camera:<3} "
                          + " | ".join(_plage(c["recadrage_par_camera"].get(camera)) for c in colonnes))
        for c in colonnes:
            livraisons = c["livraisons"]
            lignes.append(f"  {c['traitement']} : décodage d'une image {_plage(livraisons['decodage']['mediane'])} à la "
                          f"médiane, retard d'une livraison {_plage(livraisons['retard']['p95'])} au 95e centile, écart "
                          f"entre caméras {_plage(livraisons['ecart']['p95'])} au 95e centile")
    return "\n".join(lignes)


def ce_qui_manque(etape5):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici : celles de l'étape 11 (Core ML, numpy, psutil).
    Liste vide si tout y est."""
    from scripts import banc_flux
    return banc_flux.ce_qui_manque(etape5)


def main(arguments=None):
    protocole, etape11, etape5, etape10 = recadrage_fils.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES, help="mesurer les répétitions, ou relire celles qui sont publiées "
                                                         "(« executer » est lancée par « mesurer », pas à la main)")
    ap.add_argument("--limite", type=int, help="essai : une répétition sur ce nombre de passages, écrite hors des "
                                                "mesures publiées")
    for option in ("--traitement", "--arrivee", "--etape1", "--etape2", "--sortie"):
        ap.add_argument(option, help=argparse.SUPPRESS)
    ap.add_argument("--seuil", type=float, help=argparse.SUPPRESS)
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            synthese, verifies = recadrage_fils.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
            return
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("Le flux ne peut pas être mesuré ici : " + "; ".join(manques) + ". Installer l'environnement à "
                     f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        fusion = recadrage_fils.protocole_du_flux(protocole, etape11)
        if a.quoi == "executer":
            if None in (a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil, a.sortie):
                sys.exit("« executer » est lancée par « mesurer », avec ses arguments : elle ne se lance pas à la main.")
            from scripts import banc_flux
            sortie = Path(a.sortie)
            # les deux tailles de la chaîne viennent du protocole : 320 px pour l'étape 1, dans les deux traitements
            brut = banc_flux.rejouer_le_flux(fusion, etape5, a.traitement, a.arrivee, a.etape1, a.etape2, a.seuil,
                                             sortie.parent, a.limite,
                                             recadrage_fils.tailles_du_rejeu(protocole, etape11, a.traitement))
            sortie.write_text(json.dumps(brut, ensure_ascii=False))
            return
        faits = recadrage_fils.mesurer(protocole, etape5, etape11, limite=a.limite)
        if a.limite:
            print("Essai : rien n'a été écrit dans les mesures publiées.")
        elif faits or recadrage_fils.flux.rapports_publies(fusion, etape5):
            synthese, verifies = recadrage_fils.relire(protocole, etape5, etape10, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
    except recadrage_fils.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
