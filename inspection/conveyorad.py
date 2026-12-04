"""Lecture de ConveyorAD (https://huggingface.co/datasets/ALeclerc/ConveyorAD, CC BY 4.0).

Arborescence :
  connector/OK/{condition}/{passage}/{camera}/{image}.jpg + annotations.json
  connector/NOK/{condition}/{piece}/{passage}/{camera}/...
annotations.json est du COCO par vue de caméra : catégorie 1 = l'objet, 2 = un défaut, dont le type est un
attribut booléen "2".."8" (correspondance dans CLASSES_DEFAUT, reprise du dépôt ConveyorAD).
Les découpages officiels (configs/decoupages_conveyorad/*.json, Apache-2.0) listent des clés de passage
"connector/OK/nominal/-/exp_..." : le "-" remplace le numéro de pièce, absent des passages OK.
Le numéro d'image est un compteur commun aux trois caméras : le même numéro = le même instant.
Les noms de classes et de conditions sont ceux du jeu de données (en anglais); LIBELLES_* donne le français.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

CLASSES_DEFAUT = {2: "broken_terminal_slot", 3: "broken_terminal_slot", 4: "broken_terminal_slot",
                  5: "missing_screw", 6: "ink_mark", 7: "missing_screw", 8: "ink_mark"}
NOMS_DEFAUT = ["broken_terminal_slot", "missing_screw", "ink_mark"]
LIBELLES_DEFAUT = {"broken_terminal_slot": "fente de borne brisée", "missing_screw": "vis manquante",
                   "ink_mark": "marque d'encre"}
LIBELLES_CONDITION = {"nominal": "nominale", "half_closed_shutter": "volet à moitié fermé",
                      "closed_shutter": "volet fermé (peu de lumière)", "inc_speed": "convoyeur 1,55 fois plus rapide",
                      "with_background_objects": "objets parasites sur le convoyeur"}
CAT_OBJET, CAT_DEFAUT = 1, 2
LARGEUR_NATIVE, HAUTEUR_NATIVE = 2456, 1842
REVISION = "e2e676dbf5274df035050683fc39f9241fe220d2"   # révision du jeu de données utilisée pour toutes les mesures


@dataclass
class AnnotationImage:
    image: Path
    numero: int                                   # compteur commun aux trois caméras
    boite_objet: tuple | None                     # xyxy en pixels natifs
    defauts: list = field(default_factory=list)   # [(xyxy, nom de classe ou None si non typé)]


@dataclass
class Vue:
    cle_passage: str
    etiquette: str                                # "OK" ou "NOK" : vérité de la PIÈCE, pas de l'image
    camera: str
    images: list                                  # AnnotationImage triées par numéro d'image

    @property
    def condition(self):
        return decomposer_cle(self.cle_passage)["condition"]

    @property
    def piece(self):
        return decomposer_cle(self.cle_passage)["piece"]

    def types_defaut(self):
        """Classes de défaut annotées dans cette vue (vide si le défaut regarde une autre caméra)."""
        return sorted({nom for a in self.images for _, nom in a.defauts if nom})


def decomposer_cle(cle):
    objet, etiquette, condition, piece, passage = cle.split("/")
    return {"objet": objet, "etiquette": etiquette, "condition": condition, "piece": piece, "passage": passage}


def groupe_physique(cle):
    """Objet physique d'un passage NOK : les numéros de pièce 7 et 8 sont le même connecteur."""
    piece = decomposer_cle(cle)["piece"]
    return "7+8" if piece in ("7", "8") else piece


def dossier_passage(racine, cle):
    c = decomposer_cle(cle)
    parties = [c["objet"], c["etiquette"], c["condition"]] + ([] if c["piece"] == "-" else [c["piece"]]) + [c["passage"]]
    return Path(racine).joinpath(*parties)


def _boite_polygone(annotation):
    xs, ys = [], []
    for polygone in annotation.get("segmentation") or []:
        if isinstance(polygone, list):
            xs += polygone[0::2]
            ys += polygone[1::2]
    if xs:
        return (min(xs), min(ys), max(xs), max(ys))
    x, y, largeur, hauteur = annotation["bbox"]
    return (x, y, x + largeur, y + hauteur)


def _types(annotation):
    attributs = annotation.get("attributes") or {}
    return {int(cle) for cle, valeur in attributs.items() if valeur is True and cle.isdigit()}


def _fusionner(boites):
    return (min(b[0] for b in boites), min(b[1] for b in boites), max(b[2] for b in boites), max(b[3] for b in boites))


def charger_vue(cle, dossier_camera):
    annotations = json.loads((dossier_camera / "annotations.json").read_text())
    noms = {img["id"]: Path(img["file_name"]).name for img in annotations["images"]}
    objets, defauts = {}, {}
    for a in annotations["annotations"]:
        nom = noms.get(a["image_id"])
        if nom is None:
            continue
        boite = _boite_polygone(a)
        if a.get("category_id") == CAT_OBJET:
            objets.setdefault(nom, []).append(boite)
        elif a.get("category_id") == CAT_DEFAUT:
            types = _types(a)
            defauts.setdefault(nom, []).append((boite, CLASSES_DEFAUT.get(min(types)) if types else None))
    images = []
    for jpg in sorted((p for p in dossier_camera.glob("*.jpg") if p.stem.isdigit()), key=lambda p: int(p.stem)):
        boites = objets.get(jpg.name)
        images.append(AnnotationImage(jpg, int(jpg.stem), _fusionner(boites) if boites else None,
                                      defauts.get(jpg.name, [])))
    return Vue(cle, decomposer_cle(cle)["etiquette"], dossier_camera.name, images)


def charger_decoupage(fichier):
    d = json.loads(Path(fichier).read_text())
    return d["splits"], d


def iterer_vues(racine, cles):
    for cle in cles:
        dossier = dossier_passage(racine, cle)
        if not dossier.is_dir():
            raise FileNotFoundError(f"passage absent : {dossier}")
        for camera in sorted(p for p in dossier.iterdir() if p.is_dir() and (p / "annotations.json").exists()):
            yield charger_vue(cle, camera)


def connecteurs_ok(meta):
    """{clé de passage OK: connecteur physique} si le découpage est un pli de validation croisée, sinon {}."""
    return (meta.get("cv") or {}).get("ok_connectors", {})
