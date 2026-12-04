"""Fabrique les vidéos du README à partir des détections brutes du test.

  python scripts/generer_medias.py                          # tout
  python scripts/generer_medias.py --seulement demonstration

Chaque vidéo vient d'une exécution réelle : les boîtes, les classes, les confiances, les scores et les verdicts
sont ceux de resultats/<découpage>/brut/test.json.gz et du seuil choisi sur la validation. Rien n'est retouché.
Les passages montrés sont choisis par une règle fixe (le premier passage, dans l'ordre des clés, qui remplit la
condition et qu'aucune vidéo précédente ne montre déjà), pas à la main; docs/medias/index.json note pour chaque
vidéo les passages, la vérité et le verdict.

Les vidéos courtes sont ralenties pour qu'on ait le temps de lire les étiquettes : toutes les images des caméras
y défilent à 5 images par seconde au lieu de 15, avec un arrêt sur image quand un défaut dépasse le seuil et un
autre sur le verdict. Chaque vidéo a son affiche (une image fixe du verdict), qui la remplace là où un lecteur
vidéo ne peut pas s'afficher. Il faut le jeu de données (scripts/telecharger_conveyorad.py) pour relire les
images d'origine. Aucun GPU.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chemins import DECOUPAGE_PAR_DEFAUT, DONNEES_BRUTES, MEDIAS  # noqa: E402
from inspection.conveyorad import LIBELLES_CONDITION, LIBELLES_DEFAUT  # noqa: E402
from inspection.dessin import affiche_video, compresser_video, ecrire_video  # noqa: E402
from inspection.evaluation import CADENCE, charger_brut, evaluer, lignes_passages  # noqa: E402
from inspection.montage import PassageRendu, image_gros_plan, image_mosaique, sequence  # noqa: E402
from inspection.passage import NOK, NON_CONCLUANT, OK  # noqa: E402

IPS_RALENTI = 5            # images par seconde des vidéos courtes : les caméras en livrent 15, c'est donc 3 fois plus lent
ARRET_ALERTE_S = 2         # arrêt sur image quand un défaut dépasse le seuil pour la première fois
ARRET_VERDICT_S = 4        # arrêt sur l'image du verdict
QUALITES = (20, 23, 26, 29, 32)     # crf essayés dans l'ordre : le premier qui tient sous la taille limite est gardé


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


def _a_la_suite(a, cles, options):
    """Les passages l'un après l'autre; `options(ligne)` donne la caméra (None : mosaïque) et les options de dessin."""
    for cle in cles:
        camera, dessin = options(a.lignes[cle])
        yield from _ralenti(a.passage(cle), camera, **dessin)


def _affiche(a, cle, options):
    """L'image du verdict du premier passage."""
    passage = a.passage(cle)
    camera, dessin = options(a.lignes[cle])
    dernier = passage.instants(camera)[-1]
    return (image_gros_plan(passage, camera, dernier, final=True, **dessin) if camera
            else image_mosaique(passage, dernier, final=True, **dessin))


def faire_demonstration(a):
    """Vidéo d'ouverture : trois caméras côte à côte, une pièce défectueuse puis une pièce conforme."""
    cles = a.plan["demonstration"]

    def options(ligne):
        return None, {}

    if cles:
        a.video("demonstration", _a_la_suite(a, cles, options), "Démonstration : trois caméras, un verdict par pièce",
                cles, affiche=_affiche(a, cles[0], options))


def faire_types(a):
    """Les autres types de défaut, en gros plan sur la caméra qui les voit, avec la vérité terrain en pointillé jaune."""
    cles = a.plan["types_de_defaut"]

    def options(ligne):
        visibles = ligne["cameras_avec_defaut_annote"] or sorted(v["camera"] for v in a.vues[ligne["cle"]])
        camera = ligne["camera_decisive"] if ligne["camera_decisive"] in visibles else visibles[0]
        types = ", ".join(LIBELLES_DEFAUT.get(t, t) for t in ligne["types_defaut"])
        return camera, {"verite": True, "entete": f"VigieLigne · type de défaut : {types} (vérité en pointillé jaune)"}

    if cles:
        a.video("types_de_defaut", _a_la_suite(a, cles, options), "Les autres types de défaut, en gros plan", cles,
                affiche=_affiche(a, cles[0], options))


def faire_difficiles(a):
    """Conditions difficiles : peu de lumière, convoyeur plus rapide, objets parasites."""
    cles = a.plan["conditions_difficiles"]

    def options(ligne):
        condition = LIBELLES_CONDITION.get(ligne["condition"], ligne["condition"])
        return None, {"entete": f"VigieLigne · condition difficile : {condition}"}

    if cles:
        a.video("conditions_difficiles", _a_la_suite(a, cles, options), "Conditions difficiles", cles,
                affiche=_affiche(a, cles[0], options))


def faire_echecs(a):
    """Les vraies erreurs du système, montrées telles quelles avec la vérité en pointillé jaune."""
    cles = a.plan["echecs"]

    def options(ligne):
        nature = ("pièce non concluante" if ligne["verdict"] == NON_CONCLUANT else
                  "bonne pièce rejetée" if ligne["verite"] == OK else "pièce défectueuse acceptée")
        return None, {"verite": True, "entete": f"VigieLigne · échec réel : {nature} (vérité en pointillé jaune)"}

    if cles:
        a.video("echecs", _a_la_suite(a, cles, options), "Échecs réels", cles, affiche=_affiche(a, cles[0], options))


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


ETAPES = {"demonstration": faire_demonstration, "types_de_defaut": faire_types,
          "conditions_difficiles": faire_difficiles, "echecs": faire_echecs, "test_complet": faire_test_complet}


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
