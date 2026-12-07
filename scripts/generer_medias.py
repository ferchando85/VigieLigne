"""Fabrique les vidéos, les animations et les images d'étape du README à partir des détections brutes du test.

  python scripts/generer_medias.py                          # tout
  python scripts/generer_medias.py --seulement demonstration
  python scripts/generer_medias.py --seulement animations   # les animations des vidéos courtes, qui jouent seules dans la page
  python scripts/generer_medias.py --seulement ecran        # l'animation de l'écran du poste, tirée de son enregistrement
  python scripts/generer_medias.py --seulement etapes       # les six images fixes, une par étape de la chaîne

Chaque vidéo vient d'une exécution réelle : les boîtes, les classes, les confiances, les scores et les verdicts
sont ceux de resultats/<découpage>/brut/test.json.gz et du seuil choisi sur la validation. Rien n'est retouché.
Les passages montrés sont choisis par une règle fixe (le premier passage, dans l'ordre des clés, qui remplit la
condition et qu'aucune vidéo précédente ne montre déjà), pas à la main; docs/medias/index.json note pour chaque
vidéo les passages, la vérité et le verdict.

Les vidéos courtes sont ralenties pour qu'on ait le temps de lire les étiquettes : toutes les images des caméras
y défilent à 5 images par seconde au lieu de 15, avec un arrêt sur image quand un défaut dépasse le seuil et un
autre sur le verdict. Chaque vidéo a son affiche (une image fixe du verdict), qui la remplace là où un lecteur
vidéo ne peut pas s'afficher.

Une page de GitHub ne lit pas une vidéo du dépôt : elle montre donc une animation WebP, qui joue seule et tourne
en boucle. Comme on ne peut pas la mettre en pause, elle est plus lente que la vidéo et ses arrêts sont plus
longs : une image de caméra sur 3, affichée 0,7 s, un arrêt de 4 s quand un défaut dépasse le seuil et de 8 s sur
le verdict. Chaque animation tient sous 2,5 Mo : trop lourde, l'application mobile de GitHub ne l'affiche pas.
Les passages, les boîtes et les verdicts sont ceux de la vidéo du même nom. Les images d'étape
(docs/medias/etapes/) montrent la pièce défectueuse de la démonstration à chaque maillon de la chaîne, avec les
mêmes détections que les vidéos. Il faut le jeu de données (scripts/telecharger_conveyorad.py) pour relire les
images d'origine. Aucun GPU.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, DONNEES_BRUTES, MEDIAS  # noqa: E402
from inspection.conveyorad import LIBELLES_CONDITION, LIBELLES_DEFAUT  # noqa: E402
from inspection.dessin import (affiche_video, compresser_video, ecrire_animation, ecrire_video,  # noqa: E402
                               images_de_video)
from inspection.etapes import (choisir_vue, image_defaut, image_detection, image_fusion, image_recadrage,  # noqa: E402
                               image_suivi, image_verdicts, instant_commun)
from inspection.evaluation import CADENCE, charger_brut, evaluer, lignes_passages  # noqa: E402
from inspection.montage import (PassageRendu, image_gros_plan, image_mosaique, sequence,  # noqa: E402
                                sequence_minutee)
from inspection.passage import NOK, NON_CONCLUANT, OK  # noqa: E402

IPS_RALENTI = 5            # images par seconde des vidéos courtes : les caméras en livrent 15, c'est donc 3 fois plus lent
ARRET_ALERTE_S = 2         # arrêt sur image quand un défaut dépasse le seuil pour la première fois
ARRET_VERDICT_S = 4        # arrêt sur l'image du verdict
QUALITES = (20, 23, 26, 29, 32)     # crf essayés dans l'ordre : le premier qui tient sous la taille limite est gardé

# Les animations WebP : plus lentes que les vidéos, parce qu'on ne peut pas les mettre en pause.
PAS_ANIMATION = 3              # une image de caméra sur 3 : elles suffisent à suivre la pièce, et le fichier reste léger
IMAGE_ANIMATION_MS = 700       # durée d'affichage de chaque image
ALERTE_ANIMATION_S = 4         # arrêt sur image quand un défaut dépasse le seuil pour la première fois
VERDICT_ANIMATION_S = 8        # arrêt sur l'image du verdict
LARGEUR_ANIMATION = 860        # largeur d'une page de GitHub : l'animation s'y affiche sans être agrandie ni réduite
QUALITES_ANIMATION = (80, 70, 60)      # qualités WebP essayées dans l'ordre : la première qui tient sous le poids limite
POIDS_MAX_ANIMATION_MO = 2.5   # constaté en décembre 2026 : l'application mobile de GitHub affiche une animation de
                               # 3,5 Mo, pas une de 3,9 Mo. La limite garde une marge sous ce constat.
PAS_ECRAN = 2                  # écran du poste : une image de l'enregistrement sur 2
IMAGE_ECRAN_MS = 750           # et chacune reste affichée 0,75 s


class Atelier:
    def __init__(self, decoupage, suffixe, racine, sortie):
        val, test = charger_brut(decoupage, "val", suffixe), charger_brut(decoupage, "test", suffixe)
        self.r = evaluer(val["vues"], test["vues"])
        self.noms = test["meta"].get("noms_defaut") or ["defaut"]
        self.seuil = self.r["seuil"]["seuil"]
        self.lignes = {l["cle"]: l for l in lignes_passages(test["vues"], self.r["verdicts_test"], self.r["scores_test"],
                                                           self.r["details_test"], self.noms)}
        self.vues = {}
        for v in test["vues"]:
            self.vues.setdefault(v["cle"], []).append(v)
        self.racine, self.sortie, self.index = racine, Path(sortie), []
        self.sortie.mkdir(parents=True, exist_ok=True)
        self.source = {"decoupage": decoupage, "suffixe": suffixe, "poids": test["meta"]["poids"],
                       "seuil": round(self.seuil, 4)}
        self.plan = choisir_passages(self.lignes)

    def passage(self, cle):
        return PassageRendu(cle, self.vues[cle], self.r["details_test"], self.lignes[cle], self.seuil, self.racine,
                            self.noms)

    def noter(self, fichier, titre, cles, **extra):
        self.index.append({"fichier": fichier, "titre": titre, **extra,
                           "passages": [{"cle": c, "verite": self.lignes[c]["verite"], "verdict": self.lignes[c]["verdict"],
                                         "score": self.lignes[c]["score"], "condition": self.lignes[c]["condition"],
                                         "types_defaut": self.lignes[c]["types_defaut"]} for c in cles]})
        print(f"  {fichier} : {titre}")

    def video(self, nom, images, titre, cles, affiche=None, ips=IPS_RALENTI, **extra):
        """Écrit <nom>.mp4 sous 10 Mo (la limite d'une vidéo jointe à une page GitHub avec un compte gratuit) et,
        si `affiche` est donnée, <nom>.jpg."""
        compte = [0]

        def comptees():
            for image in images:
                compte[0] += 1
                yield image

        maitresse = ecrire_video(comptees(), self.sortie / f"{nom}.tmp.mp4", ips=ips, crf=16)
        crf = compresser_video(maitresse, self.sortie / f"{nom}.mp4", crfs=QUALITES)
        maitresse.unlink()
        if affiche is not None:
            affiche_video(affiche, self.sortie / f"{nom}.jpg")
            extra["affiche"] = f"{nom}.jpg"
        self.noter(f"{nom}.mp4", titre, cles, images_par_seconde=ips, ralenti=round(CADENCE / ips, 2), images=compte[0],
                   duree_s=round(compte[0] / ips, 1), crf=crf, **extra)


    def animation(self, nom, images, titre, cles, **extra):
        """Écrit <nom>.webp à partir de couples (image, durée en millisecondes) et le note dans l'index."""
        mesures = ecrire_animation(images, self.sortie / f"{nom}.webp", largeur=LARGEUR_ANIMATION,
                                   qualites=QUALITES_ANIMATION, poids_max_mo=POIDS_MAX_ANIMATION_MO)
        self.noter(f"{nom}.webp", titre, cles, **mesures, **extra)


def choisir_passages(lignes):
    """Les passages de chaque vidéo courte, choisis une fois pour toutes dans un ordre fixe : aucun passage n'est
    montré deux fois, et le choix ne dépend pas des vidéos qu'on demande de refaire."""
    pris = []

    def premier(**criteres):
        """Premier passage libre (ordre des clés) qui remplit tous les critères. type= cherche dans types_defaut."""
        for cle in sorted(lignes):
            ligne = lignes[cle]
            if cle not in pris and all((v in ligne["types_defaut"]) if k == "type" else ligne[k] == v
                                       for k, v in criteres.items()):
                pris.append(cle)
                return cle
        return None

    def sans_trou(cles):
        return [c for c in cles if c]

    return {
        # une pièce défectueuse détectée (le défaut le plus facile à voir à l'œil), puis une pièce conforme
        "demonstration": sans_trou([premier(verite=NOK, verdict=NOK, condition="nominal", type="missing_screw")
                                    or premier(verite=NOK, verdict=NOK), premier(verite=OK, verdict=OK, condition="nominal")]),
        # les deux autres types de défaut du test
        "types_de_defaut": sans_trou([premier(verite=NOK, type=t, condition="nominal") or premier(verite=NOK, type=t)
                                      for t in ("broken_terminal_slot", "ink_mark")]),
        "conditions_difficiles": sans_trou([premier(verite=NOK, condition="closed_shutter"),
                                            premier(verite=NOK, condition="half_closed_shutter"),
                                            premier(verite=OK, condition="inc_speed"),
                                            premier(verite=NOK, condition="with_background_objects")]),
        # les vraies erreurs : une bonne pièce rejetée, une pièce défectueuse acceptée, une pièce non concluante
        "echecs": sans_trou([premier(verite=OK, verdict=NOK), premier(verite=NOK, verdict=OK),
                             premier(verdict=NON_CONCLUANT)]),
    }


def _ralenti(passage, camera=None, **options):
    return sequence(passage, camera, pas=1, tenue=ARRET_VERDICT_S * IPS_RALENTI, arret=ARRET_ALERTE_S * IPS_RALENTI,
                    **options)


def _a_la_suite(a, cles, options, images=_ralenti):
    """Les passages l'un après l'autre; `options(ligne)` donne la caméra (None : mosaïque) et les options de dessin."""
    for cle in cles:
        camera, dessin = options(a.lignes[cle])
        yield from images(a.passage(cle), camera, **dessin)


def _lent(passage, camera=None, **options):
    """Les images d'une animation, chacune avec sa durée d'affichage."""
    return sequence_minutee(passage, camera, pas=PAS_ANIMATION, image_ms=IMAGE_ANIMATION_MS,
                            alerte_ms=ALERTE_ANIMATION_S * 1000, verdict_ms=VERDICT_ANIMATION_S * 1000, **options)


def _affiche(a, cle, options):
    """L'image du verdict du premier passage."""
    passage = a.passage(cle)
    camera, dessin = options(a.lignes[cle])
    dernier = passage.instants(camera)[-1]
    return (image_gros_plan(passage, camera, dernier, final=True, **dessin) if camera
            else image_mosaique(passage, dernier, final=True, **dessin))


def _options_demonstration(a):
    """Trois caméras côte à côte, une pièce défectueuse puis une pièce conforme."""
    return lambda ligne: (None, {})


def _options_types(a):
    """Les autres types de défaut, en gros plan sur la caméra qui les voit, avec la vérité terrain en pointillé jaune."""
    def options(ligne):
        visibles = ligne["cameras_avec_defaut_annote"] or sorted(v["camera"] for v in a.vues[ligne["cle"]])
        camera = ligne["camera_decisive"] if ligne["camera_decisive"] in visibles else visibles[0]
        types = ", ".join(LIBELLES_DEFAUT.get(t, t) for t in ligne["types_defaut"])
        return camera, {"verite": True, "entete": f"VigieLigne · type de défaut : {types} (vérité en pointillé jaune)"}
    return options


def _options_difficiles(a):
    """Conditions difficiles : peu de lumière, convoyeur plus rapide, objets parasites."""
    def options(ligne):
        condition = LIBELLES_CONDITION.get(ligne["condition"], ligne["condition"])
        return None, {"entete": f"VigieLigne · condition difficile : {condition}"}
    return options


def _options_echecs(a):
    """Les vraies erreurs du système, montrées telles quelles avec la vérité en pointillé jaune."""
    def options(ligne):
        nature = ("pièce non concluante" if ligne["verdict"] == NON_CONCLUANT else
                  "bonne pièce rejetée" if ligne["verite"] == OK else "pièce défectueuse acceptée")
        return None, {"verite": True, "entete": f"VigieLigne · échec réel : {nature} (vérité en pointillé jaune)"}
    return options


COURTES = {      # vidéo courte -> (titre, options de dessin de chaque passage) : la vidéo et son animation les partagent
    "demonstration": ("Démonstration : trois caméras, un verdict par pièce", _options_demonstration),
    "types_de_defaut": ("Les autres types de défaut, en gros plan", _options_types),
    "conditions_difficiles": ("Conditions difficiles", _options_difficiles),
    "echecs": ("Échecs réels", _options_echecs),
}


def faire_courte(nom):
    """La fabrique d'une vidéo courte : les passages du plan l'un après l'autre, ralentis, et l'affiche du premier."""
    def faire(a):
        cles, (titre, fabrique) = a.plan[nom], COURTES[nom]
        if cles:
            options = fabrique(a)
            a.video(nom, _a_la_suite(a, cles, options), titre, cles, affiche=_affiche(a, cles[0], options))
    return faire


def faire_animations(a):
    """L'animation de chaque vidéo courte : mêmes passages et même dessin, moins d'images et des arrêts plus longs."""
    for nom, (titre, fabrique) in COURTES.items():
        cles = a.plan[nom]
        if cles:
            a.animation(nom, _a_la_suite(a, cles, fabrique(a), images=_lent), titre, cles, video=f"{nom}.mp4",
                        une_image_sur=PAS_ANIMATION, image_ms=IMAGE_ANIMATION_MS,
                        ralenti=round(IMAGE_ANIMATION_MS * CADENCE / (1000 * PAS_ANIMATION), 2),
                        arret_alerte_s=ALERTE_ANIMATION_S, arret_verdict_s=VERDICT_ANIMATION_S)


def faire_ecran(a, nom="en_direct"):
    """L'animation de l'écran du poste d'inspection, tirée de son enregistrement (scripts/inspecter_en_direct.py
    --enregistrer) : une image sur 2, chacune affichée plus longtemps. Sans enregistrement, rien n'est écrit."""
    video = a.sortie / f"{nom}.mp4"
    if video.exists():
        a.animation(nom, ((image, IMAGE_ECRAN_MS) for image in images_de_video(video, PAS_ECRAN)),
                    "Écran du poste d'inspection pendant une exécution en direct", [], video=video.name,
                    une_image_sur=PAS_ECRAN, image_ms=IMAGE_ECRAN_MS)


def images_test_complet(a, cles, cellule, tenue=18):
    """Tous les passages à la suite, avec un bilan cumulé sous le verdict."""
    bilan = {"interceptees": 0, "acceptees": 0, "ok": 0, "rejetees": 0, "floues": 0}

    def phrase(rang):
        return (f"passage {rang} de {len(cles)} · défauts interceptés : {bilan['interceptees']} · défauts manqués : "
                f"{bilan['acceptees']} · bonnes pièces acceptées : {bilan['ok']} · rejetées à tort : {bilan['rejetees']}"
                f" · non concluantes : {bilan['floues']}")

    for rang, cle in enumerate(cles, 1):
        p, ligne = a.passage(cle), a.lignes[cle]
        instants = p.instants()
        for n in instants:
            yield image_mosaique(p, n, cellule=cellule, bilan=phrase(rang))
        cle_bilan = ("floues" if ligne["verdict"] == NON_CONCLUANT else
                     ("interceptees" if ligne["verdict"] == NOK else "acceptees") if ligne["verite"] == NOK else
                     ("rejetees" if ligne["verdict"] == NOK else "ok"))
        bilan[cle_bilan] += 1
        fin = image_mosaique(p, instants[-1], cellule=cellule, final=True, bilan=phrase(rang))
        for _ in range(tenue):
            yield fin


def ordre_test_complet(a):
    """Alterne les conditions et les vérités pour que la vidéo montre vite tous les cas (ordre déterministe)."""
    par_groupe = {}
    for cle in sorted(a.lignes):
        par_groupe.setdefault((a.lignes[cle]["condition"], a.lignes[cle]["verite"]), []).append(cle)
    ordre, groupes = [], [par_groupe[k] for k in sorted(par_groupe)]
    while any(groupes):
        for g in groupes:
            if g:
                ordre.append(g.pop(0))
    return ordre


def faire_test_complet(a):
    """La vidéo longue, pour qui veut tout vérifier : tous les passages de test à la cadence réelle des caméras."""
    cles = ordre_test_complet(a)
    a.video("test_complet", images_test_complet(a, cles, cellule=360),
            "Tous les passages de test, trois caméras, verdict par pièce", cles, ips=CADENCE, complet=True)


def faire_etapes(a):
    """Une image fixe par étape de la chaîne : la pièce défectueuse de la démonstration, maillon après maillon, puis
    son verdict et celui de la pièce conforme. La caméra et l'instant viennent d'une règle fixe (inspection/etapes.py)."""
    cles = a.plan["demonstration"]
    if not cles:
        return
    passages = [a.passage(cle) for cle in cles]
    piece = passages[0]
    camera, instant = choisir_vue(piece)
    commun = instant_commun(piece, instant)
    images = [("1_detection", "Trouver la pièce", image_detection(piece, commun), cles[:1], {"instant": commun}),
              ("2_suivi", "Suivre la pièce", image_suivi(piece, camera), cles[:1], {"camera": camera}),
              ("3_gros_plan", "Découper un gros plan", image_recadrage(piece, camera, instant), cles[:1],
               {"camera": camera, "instant": instant}),
              ("4_defaut", "Chercher le défaut", image_defaut(piece, camera, instant, a.noms), cles[:1],
               {"camera": camera, "instant": instant}),
              ("5_fusion", "Réunir les trois caméras", image_fusion(piece, a.noms), cles[:1], {}),
              ("6_verdict", "Rendre un verdict", image_verdicts(passages), cles, {})]
    dossier = a.sortie / "etapes"
    dossier.mkdir(parents=True, exist_ok=True)
    for rang, (nom, titre, image, montres, extra) in enumerate(images, 1):
        image.save(dossier / f"{nom}.jpg", quality=88, optimize=True)
        a.noter(f"etapes/{nom}.jpg", titre, montres, etape=rang, largeur=image.width, hauteur=image.height, **extra)


ETAPES = {**{nom: faire_courte(nom) for nom in COURTES}, "test_complet": faire_test_complet,
          "animations": faire_animations, "ecran": faire_ecran, "etapes": faire_etapes}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoupage", default=DECOUPAGE_PAR_DEFAUT)
    ap.add_argument("--suffixe", default="")
    ap.add_argument("--racine", default=str(DONNEES_BRUTES))
    ap.add_argument("--sortie", default=str(MEDIAS))
    ap.add_argument("--seulement", nargs="+", choices=sorted(ETAPES))
    a = ap.parse_args()
    atelier = Atelier(a.decoupage, a.suffixe, a.racine, a.sortie)
    for nom in a.seulement or ETAPES:
        print(nom)
        ETAPES[nom](atelier)
    fichier = atelier.sortie / "index.json"
    ancien = json.loads(fichier.read_text())["medias"] if fichier.exists() and a.seulement else []
    faits = {m["fichier"] for m in atelier.index}
    # une entrée dont le fichier a disparu n'est pas gardée : l'index ne décrit que ce qui existe
    medias = [m for m in ancien if m["fichier"] not in faits and (atelier.sortie / m["fichier"]).exists()] + atelier.index
    fichier.write_text(json.dumps({"source": atelier.source, "medias": sorted(medias, key=lambda m: m["fichier"])},
                                  indent=1, ensure_ascii=False))
    print(f"-> {fichier}")


if __name__ == "__main__":
    main()
