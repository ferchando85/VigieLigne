"""Second scénario du cycle MLOps : des passages d'entraînement retenus, qui « arrivent » plus tard.

ConveyorAD est utilisé en entier : il n'y a pas de données nouvelles à collecter. Pour qu'un réentraînement ait
quelque chose à apprendre sans toucher au test, le découpage dérivé configs/decoupages_etapes/etapes_depart.json
retient une partie des passages d'entraînement et de validation dans une liste « arrivee ». Le modèle de départ
est entraîné sans eux; ils passent ensuite dans le flux comme des pièces de production, l'inspecteur les étiquette,
et eux seuls peuvent rejoindre un jeu de réentraînement.

Ce module ne contient que les règles sur les passages, sans modèle ni mesure : quels passages forment un réservoir
du flux, et quel découpage un réentraînement utilise. Le protocole est dans configs/cycle_reentrainement.toml.
"""
from .conveyorad import decomposer_cle, groupe_physique

SOURCE_TEST, SOURCE_ARRIVEE = "test", "arrivee"


def passages_arrives(decoupage):
    """Tous les passages retenus d'un découpage dérivé, dans l'ordre du fichier."""
    return list(decoupage["arrivee"]["train"]) + list(decoupage["arrivee"]["val"])


def passages_du_reservoir(reservoir, decoupage):
    """Passages d'un réservoir du flux. « source » dit d'où ils viennent : « test » (pièces jamais vues, qui ne font
    que mesurer) ou « arrivee » (passages retenus, les seuls qu'un réentraînement pourra utiliser). Les filtres
    « etiquette », « pieces » (pièce physique : 7 et 8 sont le même connecteur) et « conditions » sont facultatifs."""
    if reservoir["source"] == SOURCE_ARRIVEE:
        cles = passages_arrives(decoupage)
    elif reservoir["source"] == SOURCE_TEST:
        cles = decoupage["splits"]["test"]
    else:
        raise ValueError(f"source de réservoir inconnue : {reservoir['source']!r} (« test » ou « arrivee »)")

    def retenu(cle):
        c = decomposer_cle(cle)
        return ((not reservoir.get("etiquette") or c["etiquette"] == reservoir["etiquette"])
                and (not reservoir.get("pieces") or (c["etiquette"] == "NOK" and groupe_physique(cle) in reservoir["pieces"]))
                and (not reservoir.get("conditions") or c["condition"] in reservoir["conditions"]))

    return [cle for cle in cles if retenu(cle)]


def jeu_de_reentrainement(decoupage, etiquetes, nom):
    """Le découpage qu'un réentraînement utilise : l'entraînement et la validation du découpage de départ, plus les
    passages arrivés que l'inspecteur a étiquetés (« etiquetes »). Chaque passage arrivé rejoint la liste, « train »
    ou « val », d'où il avait été retenu. Le test ne change pas, et un passage qui n'est pas dans « arrivee » est
    refusé : c'est ce qui empêche une pièce de test d'entrer dans un entraînement."""
    arrivee = decoupage["arrivee"]
    etrangers = sorted(set(etiquetes) - set(passages_arrives(decoupage)))
    if etrangers:
        raise ValueError(f"passages qui ne font pas partie des passages retenus, refusés : {etrangers}")
    partitions = {p: sorted(list(decoupage["splits"][p]) + [c for c in arrivee[p] if c in etiquetes])
                  for p in ("train", "val")}
    partitions["test"] = list(decoupage["splits"]["test"])
    return {"name": nom,
            "description": "Jeu de réentraînement assemblé par le cycle MLOps : les passages du découpage de départ, "
                           "plus les passages arrivés que l'inspecteur a étiquetés. Le test est inchangé.",
            "derive_de": decoupage["name"],
            "grouping": decoupage.get("grouping"),
            "splits": partitions,
            "arrivee": {p: [c for c in arrivee[p] if c not in etiquetes] for p in ("train", "val")}}
