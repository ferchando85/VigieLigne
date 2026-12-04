"""Métriques de suivi par OBJET (et non par image), comme on évalue un système d'inspection en production :
pièces trouvées, pièces manquées, identifiants en trop, fausses pistes.

  - metriques_suivi_vue : une vue de ConveyorAD (une pièce, sa boîte réelle à chaque image), appariement par IoU;
  - agreger_suivi       : somme sur plusieurs vues;
  - intervalle_wilson   : intervalle de confiance d'une proportion mesurée sur peu d'objets;
  - centile_95          : 95e centile d'une liste de durées.
Les métriques de verdict par pièce (matrice de confusion OK / NOK / non concluant) sont dans inspection/passage.py.
"""
import math

from .suiveur import matrice_iou


def centile_95(triees):
    """95e centile d'une liste TRIÉE, par le rang le plus proche : la plus petite valeur telle qu'au moins 95 % des
    mesures lui sont inférieures ou égales. Avec peu de mesures, c'est donc la plus grande."""
    return triees[(95 * len(triees) + 99) // 100 - 1]


def touche_le_bord(boite, largeur, hauteur, marge=2):
    """La boîte xyxy touche le bord de l'image : la pièce entre dans le champ ou en sort, on n'en voit qu'une partie."""
    return boite[0] <= marge or boite[1] <= marge or boite[2] >= largeur - marge or boite[3] >= hauteur - marge


def metriques_suivi_vue(pistes, boites_reelles, seuil_iou=0.5, min_images=3, largeur=2456, hauteur=1842):
    """Qualité du suivi sur UNE vue de ConveyorAD, où une seule pièce réelle traverse l'image.

    pistes : liste de dictionnaires {"images": [...], "boites": [...]} (une entrée par piste du suiveur).
    boites_reelles : {numéro d'image: boîte xyxy réelle de la pièce}.
    Une boîte suivie « couvre » la pièce si son IoU avec la boîte réelle est >= seuil_iou. Une piste est
    « de la pièce » si plus de la moitié de ses boîtes la couvrent; sinon c'est une fausse piste (reflet,
    objet de passage). Les pistes de moins de `min_images` images sont comptées à part : le verdict les ignore.
    Un changement d'identité est compté « au bord » si la boîte réelle touche le bord de l'image juste avant ou
    juste après : la pièce entre dans le champ ou en sort.
    """
    couvertes = {}                                 # image -> rangs des pistes qui couvrent la pièce
    de_la_piece, fausses, courtes = [], [], 0
    for ip, p in enumerate(pistes):
        if len(p["images"]) < min_images:
            courtes += 1
            continue
        bonnes = 0
        for image, boite in zip(p["images"], p["boites"]):
            reelle = boites_reelles.get(image)
            if reelle is not None and matrice_iou([boite], [reelle])[0, 0] >= seuil_iou:
                bonnes += 1
                couvertes.setdefault(image, []).append(ip)
        (de_la_piece if bonnes * 2 > len(p["images"]) else fausses).append(ip)
    # changements d'identité : le rang de la piste qui couvre la pièce change d'une image couverte à la suivante
    ordre = sorted(couvertes)
    coupures = [(a, b) for a, b in zip(ordre, ordre[1:]) if couvertes[a][0] != couvertes[b][0]]
    au_bord = sum(1 for a, b in coupures if touche_le_bord(boites_reelles[a], largeur, hauteur)
                  or touche_le_bord(boites_reelles[b], largeur, hauteur))
    principale = max(range(len(pistes)), key=lambda i: len(pistes[i]["images"])) if pistes else None
    return {
        "images_avec_piece": len(boites_reelles),
        "images_couvertes": len(couvertes),
        "piece_trouvee": bool(de_la_piece),
        "pistes_de_la_piece": len(de_la_piece),
        "id_en_trop": max(0, len(de_la_piece) - 1),
        "fausses_pistes": len(fausses),
        "pistes_courtes": courtes,
        "changements_id": len(coupures),
        "changements_id_au_bord": au_bord,
        "principale_est_la_piece": principale in de_la_piece,
    }


def agreger_suivi(par_vue):
    """Somme les métriques de suivi de plusieurs vues : précision, rappel, pièces manquées, ID en trop."""
    n = len(par_vue)

    def somme(cle):
        return sum(int(m[cle]) for m in par_vue)

    trouvees, fausses = somme("piece_trouvee"), somme("fausses_pistes")
    images, couvertes = somme("images_avec_piece"), somme("images_couvertes")
    return {
        "vues": n,
        "pieces_trouvees": trouvees,
        "pieces_manquees": n - trouvees,
        "pistes_de_la_piece": somme("pistes_de_la_piece"),
        "fausses_pistes": fausses,
        "pistes_courtes": somme("pistes_courtes"),
        "id_en_trop": somme("id_en_trop"),
        "id_en_trop_par_piece": round(somme("id_en_trop") / n, 4) if n else None,
        "changements_id": somme("changements_id"),
        "changements_id_au_bord": somme("changements_id_au_bord"),
        "principale_est_la_piece": somme("principale_est_la_piece"),
        "precision_pistes": round(trouvees / (trouvees + fausses), 4) if trouvees + fausses else None,
        "rappel_pieces": round(trouvees / n, 4) if n else None,
        "couverture_images": round(couvertes / images, 4) if images else None,
    }


def intervalle_wilson(succes, total, z=1.96):
    """Intervalle de confiance de Wilson à 95 % d'une proportion. Avec 20 ou 5 objets, il est large : on le montre."""
    if total == 0:
        return None
    p = succes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    demi = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(max(0.0, centre - demi), 3), round(min(1.0, centre + demi), 3)]
