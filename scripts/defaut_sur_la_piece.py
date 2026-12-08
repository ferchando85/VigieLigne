"""Étape 7 du journal : un défaut ne compte que s'il est sur la pièce. Mesure ce que décrit, avant toute mesure,
configs/defaut_sur_la_piece.toml.

  python scripts/defaut_sur_la_piece.py

La chaîne publiée rejette un passage conforme enregistré avec des objets parasites sur le convoyeur. La règle
essayée ici existe depuis l'étape 0, comme variante d'ablation : une détection de défaut ne compte que si son centre
est dans la boîte de la pièce suivie. Cette commande la juge dans les 4 plis officiels, à partir des détections
brutes publiées de chaque pli : pour chaque passage, le verdict de la chaîne publiée et celui de la chaîne avec la
règle, le seuil étant rechoisi sur la validation dans les deux cas. Puis elle lit la grille fixée par le protocole.

Elle vérifie d'abord qu'elle retrouve, sans la règle, le seuil et les verdicts publiés de chaque découpage, et, pour
le découpage principal, le résultat déjà publié de la variante d'ablation. Sinon elle s'arrête.

Aucun GPU, aucune image : quelques secondes. Écrit resultats/<découpage principal>/defaut_sur_la_piece/confirmation.json.
"""
import hashlib
import json
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspection.chaine import _dans  # noqa: E402
from inspection.chemins import RACINE, RESULTATS  # noqa: E402
from inspection.evaluation import _touche, charger_brut, evaluer, resume_court, verite_passages  # noqa: E402
from inspection.passage import NOK, OK  # noqa: E402
from inspection.registre import commit_actuel  # noqa: E402

PROTOCOLE = RACINE / "configs" / "defaut_sur_la_piece.toml"
CONFIRMEE, SANS_EFFET, NON_CONFIRMEE = "confirmee", "sans_effet", "non_confirmee"


def charger_protocole(chemin=PROTOCOLE):
    return tomllib.loads(Path(chemin).read_text())


def empreinte_du_protocole(chemin=PROTOCOLE):
    return hashlib.sha256(Path(chemin).read_bytes()).hexdigest()


def _arrondi(x):
    return None if x is None else round(x, 4)


def detections_ecartees(vues, details, tolerance):
    """Les images suivies où la règle écarte la détection de défaut la plus confiante, par étiquette du passage, et
    parmi elles celles où cette détection touchait un défaut annoté. Les annotations ne servent qu'à ce compte."""
    compte = {etiquette: {"images": 0, "sur_un_defaut_annote": 0} for etiquette in (NOK, OK)}
    for vue in vues:
        d, par_numero = details[(vue["cle"], vue["camera"])], {img["n"]: img for img in vue["images"]}
        for n, boite, defaut in zip(d["images_suivies"], d["boites_suivies"], d["defauts_suivis"]):
            if defaut is not None and not _dans(defaut["boite"], boite, tolerance):
                compte[vue["etiquette"]]["images"] += 1
                compte[vue["etiquette"]]["sur_un_defaut_annote"] += _touche(defaut["boite"], par_numero[n]["defauts_reels"])
    return compte


def comparer(protocole, vues_val, vues_test):
    """Un découpage : la chaîne publiée et la chaîne avec la règle, passage par passage. Le seuil est rechoisi sur
    la validation dans les deux cas."""
    regle = protocole["regle"]
    sans, avec = evaluer(vues_val, vues_test), evaluer(vues_val, vues_test, **{regle["option"]: True})
    verite = verite_passages(vues_test)
    conditions = {v["cle"]: v["condition"] for v in vues_test}
    perdues = {NOK: [], OK: []}
    gagnees, retablies, encore_rejetees = [], [], []
    for cle in sorted(verite):
        avant, apres = sans["verdicts_test"][cle], avec["verdicts_test"][cle]
        if verite[cle] == NOK:
            if avant["verdict"] != OK and apres["verdict"] == OK:
                perdues[NOK].append(cle)                       # interceptée par la chaîne publiée, acceptée avec la règle
            elif avant["verdict"] == OK and apres["verdict"] != OK:
                gagnees.append(cle)
        elif avant["verdict"] == OK and apres["verdict"] != OK:
            perdues[OK].append(cle)                            # acceptée par la chaîne publiée, plus avec la règle
        elif avant["verdict"] != OK:
            ligne = {"cle": cle, "condition": conditions[cle], "verdict_sans": avant["verdict"],
                     "camera_decisive_sans": avant["camera_decisive"], "score_sans": _arrondi(avant["score"]),
                     "verdict_avec": apres["verdict"], "score_avec": _arrondi(apres["score"]),
                     "scores_cameras_avec": {c: _arrondi(s) for c, s in sorted(avec["scores_test"][cle].items())}}
            (retablies if apres["verdict"] == OK else encore_rejetees).append(ligne)
    change = {etiquette: 0 for etiquette in (NOK, OK)}
    for vue in vues_test:
        cle = (vue["cle"], vue["camera"])
        change[vue["etiquette"]] += sans["details_test"][cle]["score"] != avec["details_test"][cle]["score"]
    return {"seuil": {"sans": round(sans["seuil"]["seuil"], 4), "avec": round(avec["seuil"]["seuil"], 4)},
            "sans": resume_court(sans), "avec": resume_court(avec),
            "defectueuses_perdues": perdues[NOK], "defectueuses_gagnees": gagnees, "conformes_perdues": perdues[OK],
            "conformes_retablies": retablies, "conformes_encore_rejetees": encore_rejetees,
            "vues": {"test": len(vues_test), "score_change": change},
            "detections_ecartees": detections_ecartees(vues_test, sans["details_test"], regle["tolerance"]),
            "verdicts_sans": {cle: v["verdict"] for cle, v in sorted(sans["verdicts_test"].items())}}


def faire_le_bilan(plis):
    """Les 4 plis réunis : ce que la grille de lecture regarde, puis ce qui est rapporté à côté."""
    def somme(champ):
        return sum(len(p[champ]) for p in plis.values())

    def total(lire):
        return sum(lire(p) for p in plis.values())
    return {
        "plis": len(plis),
        "defectueuses_interceptees_sans": total(lambda p: p["sans"]["nok"] - p["sans"]["nok_acceptees"]),
        "defectueuses_jugees": total(lambda p: p["sans"]["nok"]),
        "defectueuses_perdues": somme("defectueuses_perdues"), "defectueuses_gagnees": somme("defectueuses_gagnees"),
        "conformes": total(lambda p: p["sans"]["ok"]),
        "conformes_acceptees_sans": total(lambda p: p["sans"]["ok_acceptees"]),
        "conformes_acceptees_avec": total(lambda p: p["avec"]["ok_acceptees"]),
        "conformes_rejetees_sans": total(lambda p: p["sans"]["ok_rejetees"]),
        "conformes_rejetees_avec": total(lambda p: p["avec"]["ok_rejetees"]),
        "conformes_non_concluantes_avec": total(lambda p: p["avec"]["ok_non_concluantes"]),
        "conformes_perdues": somme("conformes_perdues"), "conformes_retablies": somme("conformes_retablies"),
        "conformes_encore_rejetees": somme("conformes_encore_rejetees"),
        "vues": total(lambda p: p["vues"]["test"]),
        "vues_dont_le_score_change": {e: total(lambda p: p["vues"]["score_change"][e]) for e in (NOK, OK)},
        "detections_ecartees": {e: {c: total(lambda p: p["detections_ecartees"][e][c])
                                    for c in ("images", "sur_un_defaut_annote")} for e in (NOK, OK)},
    }


def lire_la_grille(protocole, bilan):
    """La lecture, dans l'ordre que fixe le protocole : une pièce perdue écarte la règle, quel que soit le reste."""
    lecture = protocole["lecture"]
    if (bilan["defectueuses_perdues"] > lecture["pieces_defectueuses_perdues_au_plus"]
            or bilan["conformes_perdues"] > lecture["pieces_conformes_perdues_au_plus"]):
        return NON_CONFIRMEE
    if bilan["conformes_encore_rejetees"] or not bilan["conformes_retablies"]:
        return SANS_EFFET
    return CONFIRMEE


def verifier_le_point_de_depart(nom, comparaison, racine=RESULTATS):
    """Sans la règle, la commande doit retrouver le seuil et les verdicts publiés du découpage."""
    publie = json.loads((Path(racine) / nom / "evaluation.json").read_text())
    if round(publie["seuil"]["seuil"], 4) != comparaison["seuil"]["sans"]:
        sys.exit(f"{nom} : seuil recalculé {comparaison['seuil']['sans']}, publié {publie['seuil']['seuil']}")
    ecarts = [p["cle"] for p in publie["passages_test"] if comparaison["verdicts_sans"].get(p["cle"]) != p["verdict"]]
    if ecarts or len(publie["passages_test"]) != len(comparaison["verdicts_sans"]):
        sys.exit(f"{nom} : les verdicts recalculés sans la règle ne sont pas ceux publiés ({ecarts})")


def verifier_le_rappel(protocole, comparaison, racine=RESULTATS):
    """Découpage principal : le résultat de la variante d'ablation est déjà publié; la commande doit le retrouver."""
    ablations = json.loads((Path(racine) / protocole["mesure"]["decoupage"] / "ablations.json").read_text())
    publiee = next(v for v in ablations["groupes"]["position"] if v["variante"] == protocole["connu"]["ablation"])
    recalculee = comparaison["avec"]
    ecarts = {c: (recalculee[c], publiee[c]) for c in recalculee if recalculee[c] != publiee[c]}
    if ecarts:
        sys.exit(f"le rappel s'écarte des ablations publiées : {ecarts}")


def mesurer(protocole, racine=RESULTATS):
    """Toutes les comparaisons du protocole : le rappel (découpage principal), puis les 4 plis et la lecture."""
    def comparer_le_decoupage(nom):
        comparaison = comparer(protocole, charger_brut(nom, "val", racine=racine)["vues"],
                               charger_brut(nom, "test", racine=racine)["vues"])
        verifier_le_point_de_depart(nom, comparaison, racine)
        del comparaison["verdicts_sans"]
        return comparaison
    mesure = protocole["mesure"]
    rappel = comparer_le_decoupage(mesure["decoupage"])
    verifier_le_rappel(protocole, rappel, racine)
    plis = {nom: comparer_le_decoupage(nom) for nom in mesure["plis"]}
    bilan = faire_le_bilan(plis)
    return {"rappel": dict(rappel, note="découpage principal : résultat connu avant la mesure, hors de la lecture"),
            "plis": plis, "bilan": bilan, "lecture": lire_la_grille(protocole, bilan)}


def main():
    protocole = charger_protocole()
    mesure = protocole["mesure"]
    rapport = {"meta": {"protocole": PROTOCOLE.name, "protocole_sha256": empreinte_du_protocole(),
                        "regle": protocole["regle"], "commande": mesure["commande"], "code": commit_actuel(),
                        "date": time.strftime("%Y-%m-%d %H:%M")},
               **mesurer(protocole)}
    sortie = RESULTATS / mesure["decoupage"] / mesure["dossier"] / mesure["rapport"]
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps(rapport, indent=1, ensure_ascii=False) + "\n")
    b = rapport["bilan"]
    print(f"lecture : {rapport['lecture']} (plis : {b['defectueuses_perdues']} pièce défectueuse perdue sur "
          f"{b['defectueuses_interceptees_sans']} interceptées; {b['conformes_perdues']} pièce conforme perdue; "
          f"conformes rejetées : {b['conformes_rejetees_avec']} sur {b['conformes']} avec la règle, "
          f"{b['conformes_rejetees_sans']} sans) -> {sortie}")


if __name__ == "__main__":
    main()
