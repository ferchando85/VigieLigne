"""ConveyorAD -> jeux YOLO, avec les découpages OFFICIELS (groupés par pièce physique, jamais par image).

  etape1      (« où est la pièce »)  : image complète réduite, une classe : connecteur.
  etape2      (« où est le défaut ») : carré recadré autour de la pièce, une classe : defaut.
  etape2_type                        : mêmes carrés, le défaut porte son type (fente_brisee, vis_manquante,
                                       marque_encre).
  direct, direct_type (ablation)     : image complète réduite, étiquetée avec les défauts (sans recadrage).
Le défaut occupe environ 0,35 % de la boîte de la pièce : sur l'image complète réduite, il ferait quelques pixels.

  python scripts/conveyorad_vers_yolo.py --decoupages supervised_all supervised_all_fold0

Les images sont converties UNE fois dans <sortie>/<jeu>/images et <sortie>/<jeu>/labels. Chaque découpage n'est
qu'une liste de fichiers : <sortie>/decoupages/<nom>/<jeu>.yaml, les listes <jeu>_train.txt, _val.txt, _test.txt,
et passages.json (inventaire par vue : clé, OK/NOK, partition, images, types de défaut). Le résumé de chaque
découpage (comptes par partition, pièces physiques, types de défaut) est écrit dans resultats/<nom>/donnees.json.
Attention : dans les découpages supervisés, « ink_mark » (marque_encre) n'existe qu'en test : c'est un défaut
jamais vu à l'entraînement, et la classe typée correspondante n'a donc aucun exemple.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import (DECOUPAGE_PAR_DEFAUT, DONNEES_BRUTES, DONNEES_YOLO, RESULTATS,  # noqa: E402
                                fichier_decoupage)
from inspection.conveyorad import (NOMS_DEFAUT, charger_decoupage, connecteurs_ok, groupe_physique,  # noqa: E402
                                   iterer_vues)
from inspection.recadrage import boite_recadrage, ligne_yolo  # noqa: E402

NOMS_YOLO = {"broken_terminal_slot": "fente_brisee", "missing_screw": "vis_manquante", "ink_mark": "marque_encre"}


JEUX = {"etape1": ["connecteur"], "etape2": ["defaut"], "etape2_type": list(NOMS_YOLO.values()),
        "direct": ["defaut"], "direct_type": list(NOMS_YOLO.values())}
IMAGES_DE = {"etape2_type": "etape2", "direct": "etape1", "direct_type": "etape1"}   # jeux qui partagent des images


def resumer_donnees(passages):
    """Résumé publiable d'un découpage, sans aucun chemin de fichier : ce que le README dit des données.

    passages : contenu de passages.json. Compte par partition les passages, les vues, les images, les pièces
    physiques défectueuses (les numéros 7 et 8 sont le même connecteur), les types de défaut et les conditions,
    puis ce qui se recoupe d'une partition à l'autre."""
    par_passage = {}
    for v in passages["vues"]:
        p = par_passage.setdefault(v["cle"], {"partition": v["partition"], "ok": v["etiquette"] == "OK",
                                              "condition": v["condition"], "piece": groupe_physique(v["cle"]),
                                              "types": set(),
                                              "vues": 0, "images": 0, "images_avec_defaut": 0})
        p["types"].update(v["types_defaut"])
        p["vues"] += 1
        p["images"] += v["images"]
        p["images_avec_defaut"] += v["images_avec_defaut"]
    partitions = {}
    for nom in ("train", "val", "test"):
        r = {"passages": 0, "ok": 0, "nok": 0, "vues": 0, "images": 0, "images_avec_defaut": 0,
             "pieces_defectueuses": {}, "types_de_defaut": {}, "conditions": {}}
        for p in (p for p in par_passage.values() if p["partition"] == nom):
            etat = "ok" if p["ok"] else "nok"
            r["passages"] += 1
            r[etat] += 1
            for champ in ("vues", "images", "images_avec_defaut"):
                r[champ] += p[champ]
            if not p["ok"]:
                r["pieces_defectueuses"][p["piece"]] = r["pieces_defectueuses"].get(p["piece"], 0) + 1
            for t in sorted(p["types"]):
                r["types_de_defaut"][t] = r["types_de_defaut"].get(t, 0) + 1
            r["conditions"].setdefault(p["condition"], {"ok": 0, "nok": 0})[etat] += 1
        partitions[nom] = r

    def communs(a, b, champ):
        return sorted(set(partitions[a][champ]) & set(partitions[b][champ]))

    return {"decoupage": passages["decoupage"], "source": passages["source"], "tailles": passages["tailles"],
            "connecteurs_ok": passages.get("connecteurs_ok", {}), "partitions": partitions,
            "pieces_defectueuses_communes": {f"{a}_{b}": communs(a, b, "pieces_defectueuses")
                                             for a, b in (("train", "val"), ("train", "test"), ("val", "test"))},
            "types_de_defaut_absents_de_l_entrainement": sorted(
                (set(partitions["val"]["types_de_defaut"]) | set(partitions["test"]["types_de_defaut"]))
                - set(partitions["train"]["types_de_defaut"])),
            "note": "passages.json (dossier de travail) garde l'inventaire par vue; ce fichier n'en est que le résumé"}


def ecrire_resume_donnees(dossier):
    """passages.json d'un découpage -> resultats/<découpage>/donnees.json (petit fichier, versionné)."""
    passages = json.loads((Path(dossier) / "passages.json").read_text())
    sortie = RESULTATS / passages["decoupage"] / "donnees.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(resumer_donnees(passages), indent=1, ensure_ascii=False))
    return sortie


def ecrire_image(chemin, pixels, qualite, ecraser):
    if ecraser or not chemin.exists():
        cv2.imwrite(str(chemin), pixels, [cv2.IMWRITE_JPEG_QUALITY, qualite])


def convertir_image(tache):
    """Écrit les images et les étiquettes d'une image source. Renvoie (nom de base, compteurs).

    Les étiquettes existent en deux variantes : une classe « defaut » (jeux etape2 et direct) et le type du
    défaut (jeux etape2_type et direct_type, mêmes images). Un défaut sans type connu n'est pas écrit dans la
    variante typée."""
    chemin, boite_objet, defauts, base, sortie, taille1, taille2, echelle, ecraser = tache
    sortie = Path(sortie)
    image = cv2.imread(chemin)
    hauteur, largeur = image.shape[:2]
    compte = {"images": 1, "avec_piece": 0, "recadrages": 0, "recadrages_avec_defaut": 0, "defauts": 0}
    types = [(b, NOMS_DEFAUT.index(nom)) for b, nom in defauts if nom in NOMS_DEFAUT]

    def ecrire_etiquettes(jeu, lignes):
        lignes = [x for x in lignes if x]
        (sortie / jeu / "labels" / f"{base}.txt").write_text("\n".join(lignes))
        return lignes

    # étape 1 et direct : image complète réduite
    e = taille1 / max(largeur, hauteur)
    lr, hr = round(largeur * e), round(hauteur * e)
    if ecraser or not (sortie / "etape1/images" / f"{base}.jpg").exists():
        reduite = cv2.resize(image, (lr, hr), interpolation=cv2.INTER_AREA)
        ecrire_image(sortie / "etape1/images" / f"{base}.jpg", reduite, 92, True)
    ecrire_etiquettes("etape1", [ligne_yolo(0, boite_objet, 0, 0, lr, hr, e, e)] if boite_objet else [])
    ecrire_etiquettes("direct", [ligne_yolo(0, b, 0, 0, lr, hr, e, e) for b, _ in defauts])
    ecrire_etiquettes("direct_type", [ligne_yolo(c, b, 0, 0, lr, hr, e, e) for b, c in types])
    if not boite_objet:
        return base, compte                       # pièce pas encore entrée ou déjà sortie : pas de recadrage
    compte["avec_piece"] = 1
    # étape 2 : carré autour de la pièce (boîte de vérité à l'entraînement; en inférence, celle de l'étape 1)
    x0, y0, cote = boite_recadrage(boite_objet, echelle, largeur, hauteur)
    if ecraser or not (sortie / "etape2/images" / f"{base}.jpg").exists():
        carre = cv2.resize(image[y0:y0 + cote, x0:x0 + cote], (taille2, taille2), interpolation=cv2.INTER_AREA)
        ecrire_image(sortie / "etape2/images" / f"{base}.jpg", carre, 95, True)
    k = taille2 / cote
    lignes = ecrire_etiquettes("etape2", [ligne_yolo(0, b, x0, y0, taille2, taille2, k, k) for b, _ in defauts])
    ecrire_etiquettes("etape2_type", [ligne_yolo(c, b, x0, y0, taille2, taille2, k, k) for b, c in types])
    compte.update(recadrages=1, recadrages_avec_defaut=int(bool(lignes)), defauts=len(lignes))
    return base, compte


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--racine", default=str(DONNEES_BRUTES), help="dossier de ConveyorAD")
    ap.add_argument("--decoupages", nargs="+", default=[DECOUPAGE_PAR_DEFAUT],
                    help="noms de découpages officiels ou fichiers JSON")
    ap.add_argument("--sortie", default=str(DONNEES_YOLO))
    ap.add_argument("--taille-etape1", type=int, default=1280, help="côté long de l'image complète écrite")
    ap.add_argument("--taille-etape2", type=int, default=640, help="côté du carré recadré écrit")
    ap.add_argument("--echelle-recadrage", type=float, default=1.25)
    ap.add_argument("--chaque", type=int, default=1, help="garder une image sur N (entraînement seulement)")
    ap.add_argument("--ecraser", action="store_true", help="réécrire les images déjà converties")
    ap.add_argument("--processus", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    sortie, jeux = Path(a.sortie), JEUX
    for jeu in jeux:
        (sortie / jeu / "labels").mkdir(parents=True, exist_ok=True)
        if jeu in IMAGES_DE:                      # mêmes images qu'un autre jeu : lien de dossier, pas de copie
            if not (sortie / jeu / "images").exists():
                os.symlink(os.path.relpath(sortie / IMAGES_DE[jeu] / "images", sortie / jeu), sortie / jeu / "images")
        else:
            (sortie / jeu / "images").mkdir(parents=True, exist_ok=True)

    decoupages = [charger_decoupage(fichier_decoupage(d)) for d in a.decoupages]
    cles = sorted({cle for partitions, _ in decoupages for liste in partitions.values() for cle in liste})
    vues, taches = {}, []
    for v in iterer_vues(a.racine, cles):
        bases = []
        for img in v.images:
            base = f"{v.cle_passage.replace('/', '__')}__{v.camera}__{img.image.stem}"
            bases.append(base)
            taches.append((str(img.image), img.boite_objet, img.defauts, base, str(sortie), a.taille_etape1,
                           a.taille_etape2, a.echelle_recadrage, a.ecraser))
        vues.setdefault(v.cle_passage, []).append(
            {"cle": v.cle_passage, "etiquette": v.etiquette, "camera": v.camera, "condition": v.condition,
             "piece": v.piece, "images": len(v.images), "images_avec_defaut": sum(bool(i.defauts) for i in v.images),
             "types_defaut": v.types_defaut(), "bases": bases})
    if a.processus <= 1:
        comptes = dict(map(convertir_image, taches))
    else:
        with ProcessPoolExecutor(a.processus) as bassin:
            comptes = dict(bassin.map(convertir_image, taches, chunksize=16))
    print(f"{len(taches)} images converties dans {sortie}")

    for partitions, meta in decoupages:
        dossier = sortie / "decoupages" / meta["name"]
        dossier.mkdir(parents=True, exist_ok=True)
        resume, inventaire = {}, []
        listes = {jeu: {} for jeu in jeux}
        for partition in ("train", "val", "test"):
            r = {"passages": 0, "ok": 0, "nok": 0, "images": 0, "avec_piece": 0, "recadrages": 0,
                 "recadrages_avec_defaut": 0, "defauts": 0}
            for cle in partitions.get(partition, []):
                r["passages"] += 1
                r["ok" if vues[cle][0]["etiquette"] == "OK" else "nok"] += 1
                for v in vues[cle]:
                    inventaire.append({k: v[k] for k in v if k != "bases"} | {"partition": partition})
                    for rang, base in enumerate(v["bases"]):
                        if partition == "train" and rang % a.chaque:
                            continue
                        for k in ("images", "avec_piece", "recadrages", "recadrages_avec_defaut", "defauts"):
                            r[k] += comptes[base][k]
                        for jeu in jeux:
                            if not jeu.startswith("etape2") or comptes[base]["recadrages"]:
                                listes[jeu].setdefault(partition, []).append(str((sortie / jeu / "images" / f"{base}.jpg").absolute()))
            resume[partition] = r
        for jeu, noms in jeux.items():
            for partition, chemins in listes[jeu].items():
                (dossier / f"{jeu}_{partition}.txt").write_text("\n".join(chemins) + "\n")
            lignes = [f"path: {dossier.absolute()}"] + [f"{p}: {jeu}_{p}.txt" for p in ("train", "val", "test")]
            lignes += ["names:"] + [f"  {i}: {n}" for i, n in enumerate(noms)]
            (dossier / f"{jeu}.yaml").write_text("\n".join(lignes) + "\n")
        (dossier / "passages.json").write_text(json.dumps(
            {"decoupage": meta["name"], "source": "ConveyorAD (CC BY 4.0)", "chaque": a.chaque,
             "classes": jeux, "connecteurs_ok": connecteurs_ok(meta),
             "tailles": {"etape1": a.taille_etape1, "etape2": a.taille_etape2, "echelle_recadrage": a.echelle_recadrage},
             "resume": resume, "vues": inventaire}, indent=1, ensure_ascii=False))
        print(meta["name"], json.dumps(resume))
        print(f"-> {ecrire_resume_donnees(dossier)}")


if __name__ == "__main__":
    main()
