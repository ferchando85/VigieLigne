"""La chaîne avec moins de pixels : les mêmes modèles, à qui l'on donne des images plus petites, les verdicts qu'ils
rendent alors et le temps qu'ils prennent (étape 12 du journal).

  python scripts/banc_pixels.py exporter            # une fois : les deux étapes à 480 px et à 320 px
  python scripts/banc_pixels.py mesurer             # les répétitions du protocole, puis la synthèse
  python scripts/banc_pixels.py relire              # refait la synthèse à partir des répétitions publiées, sans mesurer
  python scripts/banc_pixels.py mesurer --limite 6  # essai : une répétition sur 6 vues par partition, à ne pas publier

Le protocole est écrit dans configs/moins_de_pixels.toml, avant toute mesure : les trois tailles de chaque étape, les
neuf chaînes, celle que la grille lit, le nombre de répétitions, l'ordre tiré au sort et la grille de lecture. Les
poids, le moteur, la fonction d'export, le budget et l'environnement sont ceux de l'étape 5
(configs/latence_coreml.toml); la chaîne de référence est faite des fichiers de modèles de l'étape 10; le flux, son
traitement et son arrivée sont ceux de l'étape 11 (configs/latence_flux.toml). Ce script ne propose aucun autre
réglage.

Chaque chaîne est nommée par ses deux tailles, celle de l'étape 1 d'abord : « 320_640 » situe la pièce sur l'image
réduite à 320 px et cherche le défaut dans un recadrage de 640 px. Dans une répétition, les neuf chaînes passent une
image à la fois sur la validation puis sur le test, chacune dans un processus à elle, avec la commande d'inférence du
banc (scripts/inferer_passages.py); puis trois d'entre elles passent dans le flux des trois caméras, avec le rejeu de
l'étape 11 (scripts/banc_flux.py). Aucun modèle n'est réentraîné.

Une répétition complète n'est jamais refaite. Une répétition interrompue est mise de côté sous un autre nom et
refaite en entier. Tout s'écrit dans resultats/<découpage>/moins_de_pixels/; les détections brutes des répétitions
vont dans le dossier de travail, hors du dépôt, et celles de la première sont copiées dans les mesures publiées.
« relire » se lance partout, sans Core ML ni jeu de données : il vérifie que chaque chiffre des rapports se recalcule
à partir du détail publié.

La chaîne n'est pas présentée comme temps réel : aucune caméra n'est branchée, et les images viennent du disque.
"""
import argparse
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from inspection import flux, pixels, repetitions  # noqa: E402

SOUS_COMMANDES = ("exporter", "mesurer", "relire")
LECTURES = {pixels.INCOMPLETE: "incomplète", pixels.VERDICTS_CHANGES: "verdicts changés",
            pixels.PAS_PLUS_RAPIDE: "pas plus rapide", pixels.PLUS_RAPIDE: "plus rapide, mêmes verdicts",
            pixels.PLUS_RAPIDE_BUDGET_TENU: "plus rapide, mêmes verdicts, budget tenu de la livraison au résultat",
            pixels.PLUS_RAPIDE_BUDGET_DEPASSE: "plus rapide, mêmes verdicts, budget dépassé de la livraison au résultat"}
LECTURES_DU_FLUX = {flux.TENU: "tenu", flux.SUIVI: "suivi", flux.NON_SUIVI: "non suivi", flux.INCOMPLETE: "incomplète"}


def _plage(valeurs, decimales=1):
    valeurs = [v for v in valeurs if v is not None]
    if not valeurs:
        return "non mesuré"
    petit, grand = (f"{v:.{decimales}f}" for v in (min(valeurs), max(valeurs)))
    return petit if petit == grand else f"{petit} à {grand}"


def dire_la_synthese(synthese):
    """Ce que la commande affiche de la synthèse : pour chaque chaîne, la plus petite et la plus grande valeur des
    répétitions, ses verdicts face à la référence et sa lecture; puis le flux, et la lecture de l'étape."""
    reference, attendus = synthese["lecture"]["reference"], synthese["passages_de_test"]
    lignes = [f"Une image à la fois, latence de la chaîne en ms, sur {synthese['repetitions_mesurees']} répétition(s) :"]
    for nom, c in synthese["chaines"].items():
        ligne = f"  {nom:<8} médiane {_plage(c['mediane'])}, 95e centile {_plage(c['p95'])}"
        if nom == reference:
            lignes.append(ligne + " (la référence)")
            continue
        memes = _plage(c["verdicts_identiques"], 0)
        lignes.append(f"{ligne}, verdicts de la référence {memes} sur {attendus} -> {LECTURES[c['lecture']]}")
    lignes.append(f"De la livraison au résultat, les trois caméras ensemble, en ms (budget par image "
                  f"{synthese['budget_ms_par_image']}, une image par caméra toutes les {synthese['periode_ms']}) :")
    for nom, c in synthese["flux"].items():
        lignes.append(f"  {nom:<8} médiane {_plage(c['total']['mediane'])}, 95e centile {_plage(c['total']['p95'])}, "
                      f"calcul {_plage(c['calcul']['mediane'])} à la médiane, images écartées "
                      f"{sum(c['images']['ecartees_tampon_plein'])} -> {LECTURES_DU_FLUX[c['lecture']]}")
    lecture = synthese["lecture"]
    lignes.append(f"Lecture de l'étape, selon la grille fixée avant la mesure (chaîne {lecture['chaine']}, face à "
                  f"{lecture['reference']}) : {LECTURES[lecture['etape']]}")
    return "\n".join(lignes)


def ce_qui_manque(etape5):
    """Raisons pour lesquelles la mesure ne peut pas se faire ici : celles des étapes 5 et 10 (Core ML, numpy,
    psutil). Liste vide si tout y est."""
    from scripts import banc_coreml_repete
    return banc_coreml_repete.ce_qui_manque(etape5)


def main(arguments=None):
    protocole, etape5, _, etape11 = pixels.charger_protocoles()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("quoi", choices=SOUS_COMMANDES, help="exporter les modèles aux tailles nouvelles, mesurer les "
                                                         "répétitions, ou relire celles qui sont publiées")
    ap.add_argument("--limite", type=int, help="essai : une répétition sur ce nombre de vues par partition, écrite "
                                                "hors des mesures publiées")
    a = ap.parse_args(arguments)
    try:
        if a.quoi == "relire":
            synthese, verifies = pixels.relire(protocole, etape5, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
            return
        if a.limite and a.quoi == "exporter":
            sys.exit("--limite n'essaie qu'une répétition : l'export se fait une fois, en entier.")
        manques = ce_qui_manque(etape5)
        if manques:
            sys.exit("La mesure ne peut pas se faire ici : " + "; ".join(manques) + ". Installer l'environnement à "
                     f"part décrit dans {etape5['environnement']['fichier']}, sur un Mac à puce Apple. Rien n'a été écrit.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")      # Ultralytics n'installe ni ne remplace aucun paquet ici
        if a.quoi == "exporter":
            pixels.exporter_les_modeles(protocole, etape5)
            return
        faits = pixels.mesurer(protocole, etape5, etape11, limite=a.limite)
        if a.limite:
            print("Essai : rien n'a été écrit dans les mesures publiées.")
        elif faits or pixels.rapports_publies(protocole, etape5):
            synthese, verifies = pixels.relire(protocole, etape5, etape11)
            print(f"{verifies} chiffres des rapports se recalculent à partir du détail publié")
            print(dire_la_synthese(synthese))
    except repetitions.Arret as arret:
        sys.exit(f"Arrêt : {arret}.")


if __name__ == "__main__":
    main()
