"""Branche d'anomalies : le protocole de l'expérience (configs/branche_anomalies.toml), écrit avant toute mesure.

Ce module dit seulement quels passages servent à quoi et comment les mesures seront lues. Le code qui décrit les
images, construit la banque et note les pièces vient après, sans toucher au fichier du protocole : ce qui est ici
existe pour que le protocole soit vérifiable (tests/test_branche_anomalies.py) avant qu'un résultat existe."""
import json
import tomllib
from pathlib import Path

from .chemins import RACINE, fichier_decoupage
from .conveyorad import decomposer_cle, groupe_physique
from .passage import NOK

PROTOCOLE = RACINE / "configs" / "branche_anomalies.toml"
N_INTERCEPTE_PAS, VOIT, PARTAGE = "n_intercepte_pas", "voit_la_marque", "partage"


def charger_protocole(fichier=PROTOCOLE):
    return tomllib.loads(Path(fichier).read_text())


def lire_decoupage(nom):
    return json.loads(fichier_decoupage(nom).read_text())


def passages_de_la_banque(protocole, decoupage):
    """Les passages que la branche apprend dans un découpage : la partition et l'étiquette du protocole, rien d'autre."""
    regle = protocole["banque"]
    return [cle for cle in decoupage["splits"][regle["partition"]] if decomposer_cle(cle)["etiquette"] == regle["etiquette"]]


def passages_de_la_piece(protocole, decoupage, partition="test"):
    """Les passages de la pièce que l'expérience vise (les numéros 7 et 8 sont le même connecteur)."""
    piece = protocole["controles"]["piece"]
    return [cle for cle in decoupage["splits"][partition]
            if decomposer_cle(cle)["etiquette"] == NOK and groupe_physique(cle) == piece]


def conformes_jamais_vus(pli):
    """Les passages conformes de test d'un pli : leur connecteur n'est ni dans l'entraînement ni dans la validation."""
    connecteur, ecartes = pli["cv"]["ok_connectors"], set(pli["cv"]["test_connectors"])
    return [cle for cle in pli["splits"]["test"] if connecteur.get(cle) in ecartes]


def conclure(protocole, interceptes, conformes_du_test_rejetees, conformes_jamais_vues_rejetees, part_sur_l_encre):
    """La grille de lecture du protocole, appliquée telle quelle aux quatre mesures de l'analyse principale.

    interceptes : passages de la pièce visée rejetés sur le test; conformes_du_test_rejetees : passages conformes du
    test rejetés par la branche; conformes_jamais_vues_rejetees : passages conformes jamais vus rejetés dans les
    plis; part_sur_l_encre : sur le test, part des images qui font le score de la pièce visée (les 3 plus suspectes
    de la caméra décisive de chaque passage) dont la zone la plus anormale touche l'encre; None si aucune image
    n'a pu être lue. Renvoie la conclusion et, si elle est partagée, les conditions qui manquent."""
    grille = protocole["lecture"]
    if interceptes <= grille["n_intercepte_pas_au_plus"]:
        return {"conclusion": N_INTERCEPTE_PAS, "manque": []}
    manque = []
    if interceptes < grille["voit_au_moins"]:
        manque.append("passages interceptés")
    if conformes_du_test_rejetees > grille["conformes_du_test_rejetees_au_plus"]:
        manque.append("pièces conformes du test rejetées")
    if conformes_jamais_vues_rejetees > grille["conformes_jamais_vues_rejetees_au_plus"]:
        manque.append("pièces conformes jamais vues rejetées")
    if part_sur_l_encre is None or part_sur_l_encre < grille["part_des_images_sur_l_encre_au_moins"]:
        manque.append("zone la plus anormale sur l'encre")
    return {"conclusion": PARTAGE if manque else VOIT, "manque": manque}
