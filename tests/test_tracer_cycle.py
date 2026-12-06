"""Les dessins du cycle MLOps : ils ne montrent que ce que disent les fichiers de mesures."""
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
import pytest

from inspection.chemins import DECOUPAGE_PAR_DEFAUT, MEDIAS, RESULTATS
from inspection.cycle import DOSSIER_CYCLE, FICHIERS
from inspection.porte import ecrire
from scripts import tracer_cycle
from scripts.tracer_graphiques import THEMES

SOURCE = RESULTATS / DECOUPAGE_PAR_DEFAUT / DOSSIER_CYCLE


@pytest.fixture(scope="module")
def mesures():
    scenario, fenetres = SOURCE / FICHIERS["scenario"], SOURCE / FICHIERS["fenetres"]
    if not scenario.exists() or not fenetres.exists():
        pytest.skip("le scénario n'a pas été rejoué : python scripts/cycle_mlops.py")
    return json.loads(scenario.read_text()), json.loads(fenetres.read_text())


def test_le_resume_place_les_evenements_sur_l_axe_des_fenetres(mesures):
    scenario, fenetres = mesures
    resume = tracer_cycle.resumer(scenario, fenetres)
    assert [f["numero"] for f in resume["fenetres"]] == list(range(1, len(fenetres) + 1))
    # une promotion a lieu avant la première pièce de sa fenêtre; un retour arrière, après la dernière
    for e in resume["evenements"]:
        avant = e["type"] in tracer_cycle.AVANT_LA_FENETRE
        assert e["x"] == e["fenetre"] + (-0.5 if avant else 0.5), e["type"]
    # les suites de fenêtres jugées par une même version se suivent sans trou ni recouvrement
    bornes = [s["fenetres"] for s in resume["services"]]
    assert bornes[0][0] == 1 and bornes[-1][1] == len(fenetres)
    assert all(suivant[0] == precedent[1] + 1 for precedent, suivant in zip(bornes, bornes[1:]))
    for s in resume["services"]:
        assert {f["version"] for f in resume["fenetres"][s["fenetres"][0] - 1:s["fenetres"][1]]} == {s["version"]}
    # la dérive la plus forte est bien le plus grand PSI des signaux de dérive de la fenêtre
    for f, r in zip(fenetres, resume["fenetres"]):
        assert r["psi_max"] == max(m["valeur"] for nom, m in f["signaux"].items()
                                   if m["methode"] == "psi" and nom in tracer_cycle.SIGNAUX_DE_DERIVE)


def test_les_phrases_disent_les_evenements_de_la_fenetre(mesures):
    resume = tracer_cycle.resumer(*mesures)
    titre, condition, phrases = tracer_cycle.phrases(resume, 0)
    assert "rodage" in titre and phrases
    for e in resume["evenements"]:
        _, _, phrases = tracer_cycle.phrases(resume, e["fenetre"])
        libelle = tracer_cycle.LIBELLES_EVENEMENT[e["type"]].capitalize()
        assert any(p.startswith(libelle) for p in phrases), (e["type"], phrases)
    # aucun nom de signal brut dans ce qui est montré
    for numero in range(len(resume["fenetres"]) + 1):
        texte = " ".join(tracer_cycle.phrases(resume, numero)[2])
        assert not re.search(r"\b(nettete|luminosite|aire_boite|centre_x|nok_acceptees|part_nok)\b", texte), texte


def test_le_graphique_se_trace_dans_les_deux_themes_et_pendant_l_animation(mesures):
    resume = tracer_cycle.resumer(*mesures)
    for theme in THEMES:
        image = tracer_cycle.en_image(tracer_cycle.graphique_scenario(resume, theme))
        assert image.shape[0] % 2 == 0 and image.shape[1] % 2 == 0 and image.shape[2] == 3
    milieu = len(resume["fenetres"]) // 2
    for numero in (0, milieu):
        image = tracer_cycle.en_image(tracer_cycle.graphique_scenario(resume, "clair", jusqua=numero,
                                                                     legende=tracer_cycle.phrases(resume, numero)))
        assert image.shape[0] % 2 == 0
    # l'animation s'arrête plus longtemps là où il se passe quelque chose
    retour = next(e["fenetre"] for e in resume["evenements"] if e["type"] == "retour_arriere")
    calme = next(f["numero"] for f in resume["fenetres"]
                 if not any(e["fenetre"] == f["numero"] for e in resume["evenements"]) and f["numero"] < len(resume["fenetres"]))
    assert tracer_cycle.pause_de(resume, retour) > tracer_cycle.pause_de(resume, calme)


def test_le_tableau_de_bord_tient_en_un_fichier_sans_appel_reseau(mesures):
    scenario, fenetres = mesures
    page = tracer_cycle.tableau_de_bord(scenario, fenetres)
    assert "/*DONNEES*/null" not in page and page.lstrip().startswith("<!doctype html>")
    donnees = json.loads(re.search(r"const D = (\{.*?\});\nconst N", page, re.S).group(1).replace("<\\/", "</"))
    assert len(donnees["fenetres"]) == len(fenetres) and len(donnees["evenements"]) == len(scenario["evenements"])
    assert donnees["meta"]["date"] == scenario["meta"]["date"]
    # la porte : chaque contrôle arrive déjà écrit, avec la précision des pages (inspection/porte.py)
    for jugement, publie in zip(donnees["porte"], scenario["porte"]):
        for controle, mesure in zip(jugement["controles"], publie["controles"]):
            assert controle["valeur_ecrite"] == ecrire(mesure["nom"], mesure["valeur"])
            assert controle["limite_ecrite"] == ecrire(mesure["nom"], mesure["limite"])
    assert "c.valeur_ecrite" in page and "c.limite_ecrite" in page
    # ni feuille de style, ni script, ni image, ni requête venus d'ailleurs
    assert not re.search(r"<link|<script[^>]+src=|<img|<iframe|fetch\(|XMLHttpRequest|import\(|@import|url\(", page)
    adresses = set(re.findall(r"https?://[^\s\"'<>)]+", page))
    assert adresses <= {"http://www.w3.org/2000/svg"}, adresses        # l'espace de noms SVG n'est pas une requête
    assert "pas une vigilance en production" in page


def test_les_medias_versionnes_correspondent_aux_mesures(mesures):
    scenario, fenetres = mesures
    dossier = MEDIAS / "cycle"
    if not (dossier / "index.json").exists():
        pytest.skip("les médias du cycle n'ont pas été tracés : python scripts/tracer_cycle.py")
    index = json.loads((dossier / "index.json").read_text())
    assert index["scenario_du"] == scenario["meta"]["date"], "médias à refaire : python scripts/tracer_cycle.py"
    fichiers = [m["fichier"] for m in index["medias"]] + [m["affiche"] for m in index["medias"] if m.get("affiche")]
    assert {"scenario.png", "scenario_sombre.png", "scenario.gif", "scenario_sombre.gif", "scenario.mp4", "scenario.jpg",
            "tableau_de_bord.html"} <= set(fichiers)
    for nom in fichiers:
        assert (dossier / nom).is_file(), nom
        assert (dossier / nom).stat().st_size < 10e6, nom              # sous la limite d'un fichier joint à une page GitHub
    assert (dossier / "tableau_de_bord.html").read_text() == tracer_cycle.tableau_de_bord(scenario, fenetres)
