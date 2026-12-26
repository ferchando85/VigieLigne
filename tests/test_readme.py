"""Le README et les pages de docs/ ne publient que des chiffres générés à partir des fichiers de mesures."""
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
import pytest

from scripts.evaluer_passages import construire_rapport
from scripts.generer_medias import POIDS_MAX_ANIMATION_MO
from inspection.quantification import REFERENCE
from scripts.remplir_readme import (BLOC, BLOCS, COMMANDE_AVANCEES, COMMANDE_FILMS, DECIMALES_SCORE, DOSSIER_AVANCEES,
                                    ETAPES_JOURNAL, FAITS_AVANCEES, FICHE_FILMS, IMAGES_ETAPES, PAGES, SECTIONS_ANOMALIES,
                                    SECTIONS_AVANCEES, SECTIONS_CYCLE, SECTIONS_DINOMALY, SECTIONS_JOURNAL,
                                    SECTIONS_MEDIAS, SECTIONS_REENTRAINEMENT, Mesures, cadence, faits_des_avancees, nombre,
                                    pluriel, pourcent, remplir, score, sur)
from tests.imitation import IMAGES, PASSAGES, vues_brutes

META = {"poids": {"etape1": "etape1.pt", "etape2": "etape2_type.pt"}, "appareil": "machine d'imitation",
        "tailles": {"etape1": 640, "etape2": 640, "echelle_recadrage": 1.25},
        "noms_defaut": ["fente_brisee", "vis_manquante", "marque_encre"],
        "versions": {"ultralytics": "0", "torch": "0", "numpy": "0"}, "date": "2000-01-01 00:00"}
SECTIONS = [*SECTIONS_MEDIAS, "complet", "direct", "presentation"]          # toutes les sections du bloc « medias »
SECTIONS_ETAPES = [*IMAGES_ETAPES, "piece"]                                 # toutes les sections du bloc « etapes »
SECTIONS_BRANCHE = [*SECTIONS_ANOMALIES, "protocole"]                       # toutes les sections du bloc « anomalies »


TITRE_AVANCEES = "Amélioration continue : le projet, étape par étape"       # la section du README qui grandit


def decouper_les_avancees(readme):
    """(ce qui précède la section des étapes, la section, ce qui la suit) : elle va de son ancre au titre suivant."""
    debut = readme.index(f'<a id="{ancre_sans_accent(TITRE_AVANCEES)}"')
    fin = readme.index("\n## ", readme.index(f"## {TITRE_AVANCEES}") + 1) + 1
    return readme[:debut], readme[debut:fin], readme[fin:]


def gabarit():
    """Un README minimal qui contient chaque bloc une fois (et chaque section de médias)."""
    blocs = [f"<!-- debut:{nom} -->\n<!-- fin:{nom} -->" for nom in BLOCS if nom not in ("medias", "etapes")]
    blocs += [f"<!-- debut:anomalies {section} -->\n<!-- fin:anomalies -->" for section in SECTIONS_BRANCHE]
    blocs += [f"<!-- debut:dinomaly {section} -->\n<!-- fin:dinomaly -->" for section in SECTIONS_DINOMALY]
    blocs += [f"<!-- debut:journal {section} -->\n<!-- fin:journal -->" for section in SECTIONS_JOURNAL]
    blocs += [f"<!-- debut:medias {section} -->\n<!-- fin:medias -->" for section in SECTIONS]
    blocs += [f"<!-- debut:etapes {section} -->\n<!-- fin:etapes -->" for section in SECTIONS_ETAPES]
    blocs += [f"<!-- debut:cycle {section} -->\n<!-- fin:cycle -->" for section in SECTIONS_CYCLE]
    blocs += [f"<!-- debut:reentrainement {section} -->\n<!-- fin:reentrainement -->" for section in SECTIONS_REENTRAINEMENT]
    blocs += [f"<!-- debut:avancees {section} -->\n<!-- fin:avancees -->" for section in SECTIONS_AVANCEES]
    return "# Titre écrit à la main\n\n" + "\n\ntexte entre deux blocs\n\n".join(blocs) + "\n\nfin écrite à la main\n"


def bloc(texte, nom, argument=None):
    for _, n, a, contenu, _ in BLOC.findall(texte):
        if n == nom and (argument is None or a == argument):
            return contenu
    raise KeyError(nom)


def mesures_imitation(dossier):
    """Écrit un fichier d'évaluation réel (calculé sur le jeu d'imitation) et renvoie l'accès aux mesures."""
    val, test = {"meta": META, "vues": vues_brutes("val")}, {"meta": META, "vues": vues_brutes("test")}
    rapport, _ = construire_rapport("imitation", val, test)
    (dossier / "resultats" / "imitation").mkdir(parents=True)
    (dossier / "resultats" / "imitation" / "evaluation.json").write_text(json.dumps(rapport))
    return Mesures("imitation", dossier / "resultats", dossier / "docs" / "medias", dossier), rapport


def test_nombres_a_la_francaise():
    assert score(0.4275) == score(0.42755) == "0,43" and score(0.0) == "0,00" and score(None) == "—"
    assert nombre(2422) == "2 422" and nombre(0.4159, 3) == "0,416" and nombre(None) == "—"
    assert pourcent(0.7) == "70 %" and pourcent(0.9697, 1) == "97,0 %"
    assert cadence(15.0) == "15" and cadence(3.75) == "3,75" and cadence(7.5) == "7,5"
    assert pluriel(0, "passage") == "0 passage" and pluriel(1, "passage") == "1 passage"
    assert pluriel(2, "passage") == "2 passages" and pluriel(3, "bonne pièce", "bonnes pièces") == "3 bonnes pièces"


def test_les_blocs_reprennent_les_chiffres_des_fichiers_et_rien_d_autre(tmp_path):
    mesures, rapport = mesures_imitation(tmp_path)
    texte = remplir(gabarit(), mesures)
    t = rapport["test"]
    assert t["passages"] == len(PASSAGES["test"])
    # la matrice de confusion du README est celle du fichier
    matrice = t["matrice_confusion"]
    assert f"| **pièce défectueuse** | {matrice['NOK']['OK']} | {matrice['NOK']['NOK']} |" in bloc(texte, "verdicts")
    assert f"**{matrice['NOK']['NOK']} sur {t['nok']}**" in bloc(texte, "en_bref")
    assert f"| Pièces défectueuses interceptées | **{matrice['NOK']['NOK']} sur {t['nok']}** |" in bloc(texte, "resume")
    assert f"| Pièces conformes acceptées | **{matrice['OK']['OK']} sur {t['ok']}** |" in bloc(texte, "resume")
    assert f"Seuil de décision : **{score(rapport['seuil']['seuil'])}**" in bloc(texte, "seuil")
    # ce qui n'a pas de fichier est écrit « à mesurer », jamais inventé
    for nom in ("donnees", "plis", "quantification", "latence", "suiveurs", "ablations", "en_ligne"):
        assert "à mesurer" in bloc(texte, nom).lower(), nom
    for section in SECTIONS:
        assert "à mesurer" in bloc(texte, "medias", section).lower(), section
    for section in SECTIONS_ETAPES:                              # les images d'étape : aucune dans ce dossier
        assert "à mesurer" in bloc(texte, "etapes", section).lower(), section
        assert "python scripts/generer_medias.py --seulement etapes" in bloc(texte, "etapes", section), section
    for section in ("", *SECTIONS_CYCLE):                        # le cycle MLOps : aucun scénario dans ce dossier
        assert "à mesurer" in bloc(texte, "cycle", section).lower(), section
        assert "python reproduire.py --depuis cycle" in bloc(texte, "cycle", section), section
    for section in ("", *SECTIONS_REENTRAINEMENT):               # le second scénario : aucune mesure dans ce dossier
        assert "à mesurer" in bloc(texte, "reentrainement", section).lower(), section
        assert "python scripts/cycle_mlops.py --scenario reentrainement --entrainer" in bloc(texte, "reentrainement", section)
    for section in ("", *SECTIONS_ANOMALIES):                    # la branche d'anomalies : aucune mesure dans ce dossier
        assert "à mesurer" in bloc(texte, "anomalies", section).lower(), section
        assert "python scripts/branche_anomalies.py" in bloc(texte, "anomalies", section), section
    assert "à mesurer" not in bloc(texte, "anomalies", "protocole").lower()      # le protocole se lit dans son fichier
    for section in ("", *SECTIONS_DINOMALY):                     # sa seconde expérience non plus
        assert "à mesurer" in bloc(texte, "dinomaly", section).lower(), section
        assert "python scripts/branche_anomalies_dinomaly.py" in bloc(texte, "dinomaly", section), section
    for section in ("", *SECTIONS_JOURNAL):                      # le journal : sans mesures, aucune ligne n'est inventée
        assert "à mesurer" in bloc(texte, "journal", section).lower(), section
    assert "essayée à part" not in bloc(texte, "limites")        # et les limites n'en disent rien avant la mesure
    assert "à mesurer" in bloc(texte, "en_bref")                 # latence et TensorRT du résumé
    assert "| Inspection en direct | à mesurer |" in bloc(texte, "resume")
    assert "| Latence avec TensorRT (GPU NVIDIA) | à mesurer |" in bloc(texte, "resume")
    # le texte écrit à la main n'est pas touché, et remplir deux fois ne change plus rien
    assert texte.startswith("# Titre écrit à la main") and texte.endswith("fin écrite à la main\n")
    assert texte.count("texte entre deux blocs") == gabarit().count("texte entre deux blocs")
    assert remplir(texte, mesures) == texte


def test_le_resume_dit_ou_en_est_le_budget_de_cadence_sur_chaque_materiel(tmp_path):
    """Une seule ligne du résumé pour la cadence : chaque banc y cite sa variante, sa référence, l'accord des verdicts et
    l'état du budget. Un budget tenu au 95e centile avec les verdicts de la référence passe devant, en gras."""
    mesures, _ = mesures_imitation(tmp_path)
    dossier, modele = tmp_path / "resultats" / "imitation", "<!-- debut:resume -->\n<!-- fin:resume -->\n"

    def variante(mediane, p95, identiques=None):
        v = {"latence": {"chaine_sans_lecture": {"mediane": mediane, "p95": p95}, "budget_ms_par_image": 22.2}}
        return v if identiques is None else dict(v, accord_avec_la_reference={"passages": 3, "verdicts_identiques": identiques})

    def ecrire(moteur, materiel, limite=None, **variantes):
        rapport = {"moteur": moteur, "materiel": materiel,
                   "variantes": {REFERENCE: variante(30.0, 36.0), **{f"{moteur}_{nom}": v for nom, v in variantes.items()}}}
        if moteur == "coreml":                     # ce banc note ce que « INT8 » y désigne, et le résumé le répète
            rapport["int8"] = "poids sur 8 bits par palettisation (k-moyennes), calculs en FP16, aucune image lue"
        (dossier / f"{moteur}.json").write_text(json.dumps(dict(rapport, limite_vues=limite) if limite else rapport))
        return [ligne for ligne in bloc(remplir(modele, mesures), "resume").split("\n") if ligne.startswith("| Latence")]

    budget = "budget de 22,2 ms (3 caméras, 15 images/s)"
    # un seul banc, qui dépasse le budget au 95e centile : la variante dont le 95e centile est le plus bas est citée
    gpu = ("GPU B : TensorRT INT8 18,0 ms (PyTorch 30,0 ms), mêmes verdicts; {} tenu à la médiane, dépassé au 95e "
           "centile.")
    assert ecrire("tensorrt", "GPU B", fp32=variante(25.0, 31.0, 3), fp16=variante(17.5, 26.0, 3), int8=variante(18.0, 25.0, 3)) == [
        f"| Latence médiane de la chaîne par image | {gpu.format(budget)} |"]
    # un essai rapide du banc Core ML n'est pas une mesure : la ligne ne change pas
    tenu = dict(fp32=variante(34.0, 39.0, 3), fp16=variante(14.4, 19.5, 3), int8=variante(14.5, 19.2, 3))
    assert ecrire("coreml", "Mac d'imitation (processeur et moteur neuronal)", limite=6, **tenu) == [
        f"| Latence médiane de la chaîne par image | {gpu.format(budget)} |"]
    # budget tenu avec les verdicts de la référence : en gras, devant, et le budget n'est défini qu'une fois
    assert ecrire("coreml", "Mac d'imitation (processeur et moteur neuronal)", **tenu) == [
        "| Latence médiane de la chaîne par image | Mac d'imitation : Core ML INT8 (poids 8 bits, calculs FP16) 14,5 ms (PyTorch 30,0 ms), mêmes "
        f"verdicts; {budget} **tenu, 95e centile compris** (19,2 ms). {gpu.format('budget')} |"]
    # sous le budget, mais avec d'autres verdicts : ni gras, ni première place, et la page le dit
    autres_verdicts = dict(fp16=variante(14.4, 19.5, 2), int8=variante(14.5, 19.2, 2))
    assert ecrire("coreml", "Mac d'imitation (processeur et moteur neuronal)", **autres_verdicts) == [
        f"| Latence médiane de la chaîne par image | {gpu.format(budget)} Mac d'imitation : Core ML INT8 (poids 8 bits, calculs FP16) 14,5 ms "
        "(PyTorch 30,0 ms), 2 sur 3 verdicts identiques; budget tenu au 95e centile (19,2 ms), mais pas avec les "
        "verdicts de PyTorch. |"]
    # une variante qui rend les verdicts de la référence passe avant une plus rapide qui ne les rend pas
    assert "Core ML FP16 14,4 ms (PyTorch 30,0 ms), mêmes verdicts" in ecrire(
        "coreml", "Mac d'imitation", fp16=variante(14.4, 19.5, 3), int8=variante(14.5, 19.2, 2))[0]
    # sans TensorRT, sa ligne « à mesurer » reste à côté de celle de Core ML; au-dessus du budget, même à la médiane
    (dossier / "tensorrt.json").unlink()
    assert ecrire("coreml", "Mac d'imitation", fp32=variante(34.0, 39.0)) == [
        f"| Latence médiane de la chaîne par image | Mac d'imitation : Core ML FP32 34,0 ms (PyTorch 30,0 ms), "
        f"verdicts non comparés; {budget} dépassé, même à la médiane. |",
        "| Latence avec TensorRT (GPU NVIDIA) | à mesurer |"]


def test_quantification_justesse_et_latence_de_chaque_precision_viennent_du_banc(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    modele = "<!-- debut:quantification onnxruntime -->\n<!-- fin:quantification -->\n" + gabarit()
    vide = remplir(modele, mesures)
    assert "à mesurer" in bloc(vide, "quantification", "onnxruntime").lower()
    assert "banc_onnxruntime.py`" in bloc(vide, "quantification", "onnxruntime")
    assert "| ONNX Runtime INT8 | processeur | — | — | — | à mesurer |" in bloc(vide, "latence")
    assert "| ONNX Runtime FP16 | processeur | — | — | — | à mesurer |" in bloc(vide, "latence")
    assert "| Export ONNX Runtime et quantification INT8, sur le processeur | à mesurer |" in bloc(vide, "en_bref")

    def variante(mediane, map2, taille, accord=None):
        etape = {"mediane": mediane / 2, "p95": mediane / 2 + 1}
        v = {"etape1": {"map50": 0.99, "map50_95": 0.98, "precision": 1, "rappel": 1, "taille_mo": taille},
             "etape2": {"map50": 0.6, "map50_95": map2, "precision": 1, "rappel": 1, "taille_mo": taille},
             "verdicts": {"seuil": 0.4, "nok": 2, "nok_detectees": 2, "ok": 1, "ok_acceptees": 1},
             "latence": {"etape1": etape, "recadrage": {"mediane": 3.0, "p95": 3.0}, "etape2": etape, "budget_ms_par_image": 22.2,
                         "chaine_sans_lecture": {"mediane": mediane, "p95": mediane + 4}}}
        return dict(v, accord_avec_la_reference=accord) if accord else v

    accord = {"passages": 3, "verdicts_identiques": 2, "ecart_de_score_max": 0.125, "ecart_de_score_moyen": 0.031}
    (tmp_path / "resultats" / "imitation" / "onnxruntime.json").write_text(json.dumps({
        "moteur": "onnxruntime", "materiel": "machine d'imitation", "date": "2000-01-01 00:00",
        "versions": {"ultralytics": "0", "onnx": "1", "onnxruntime": "2"},
        "calibration_int8": {"partition": "train", "fraction": 0.5},
        "variantes": {"pytorch_fp32": variante(48.0, 0.3, 5.0), "onnxruntime_fp32": variante(30.0, 0.3, 10.0, dict(accord, verdicts_identiques=3)),
                      "onnxruntime_int8": variante(25.0, 0.25, 4.0, accord)}}))
    plein = remplir(modele, mesures)
    tableau = bloc(plein, "quantification", "onnxruntime")
    assert "| PyTorch FP32 (référence) | 0,990 / 0,980 | 0,600 / 0,300 | 0,40 | 2 sur 2 | 1 sur 1 | — | 48,0 / 52,0 | 10,0 Mo |" in tableau
    assert "| **ONNX Runtime INT8** | 0,990 / 0,980 | 0,600 / 0,250 | 0,40 | 2 sur 2 | 1 sur 1 | 2 sur 3 | 25,0 / 29,0 | 8,0 Mo |" in tableau
    assert f"partition « train » seulement ({pourcent(0.5)} des images d'entraînement)" in tableau
    assert "ONNX Runtime 2, ONNX 1" in tableau
    assert "passe de 48,0 à 30,0 ms" in tableau and "2,5 fois plus petits" in tableau and "prend 25,0 ms" in tableau
    assert "le mAP50-95 ne change pas (0,980 à l'étape 1, 0,300 à l'étape 2)" in tableau
    assert "2 sur 3 verdicts restent ceux de la référence" in tableau and "0,125 au plus" in tableau
    assert "| ONNX Runtime INT8 | machine d'imitation | 12,5 | 3,0 | 12,5 | **25,0** | 29,0 | 40,0 | non |" in bloc(plein, "latence")
    assert "| PyTorch FP32 | machine d'imitation |" in bloc(plein, "latence")       # pas d'autre mesure PyTorch ici
    assert "remesure les poids PyTorch" not in bloc(plein, "latence")
    assert f"INT8 retire {pourcent(1 - 25 / 30)} de la latence médiane de FP32" in tableau
    assert ("chaîne à 30,0 ms par image en FP32 et 25,0 ms en INT8, contre 48,0 ms pour les poids PyTorch sur le même "
            "matériel (même exécution qu'ONNX Runtime); en INT8, modèles 2,5 fois plus petits et 2 sur 3 verdicts "
            "identiques") in bloc(plein, "en_bref")
    # une quantification qui ne va pas plus vite est dite telle quelle
    lent = json.loads((tmp_path / "resultats" / "imitation" / "onnxruntime.json").read_text())
    lent["variantes"]["onnxruntime_int8"]["latence"]["chaine_sans_lecture"]["mediane"] = 31.0
    (tmp_path / "resultats" / "imitation" / "onnxruntime.json").write_text(json.dumps(lent))
    assert "INT8 n'accélère pas la chaîne par rapport à FP32" in bloc(remplir(modele, mesures), "quantification", "onnxruntime")
    # la latence PyTorch de ce matériel est déjà mesurée ailleurs : la référence du banc n'ajoute pas de ligne, elle est citée
    (tmp_path / "resultats" / "imitation" / "latence_cpu.json").write_text(json.dumps({
        "appareil": "machine d'imitation", "budget_ms_par_image": 22.2, "latence_ms": variante(50.0, 0.3, 5.0)["latence"]}))
    latence = bloc(remplir(modele, mesures), "latence")
    assert latence.count("| PyTorch FP32 | machine d'imitation |") == 1 and "| **50,0** |" in latence
    assert ("Le banc de quantification remesure les poids PyTorch dans sa propre exécution : 48,0 ms de médiane sur "
            "machine d'imitation. Ce sont deux exécutions distinctes") in latence
    # TensorRT reste « à mesurer » tant que son fichier manque
    assert "à mesurer" in bloc(plein, "quantification", "").lower() and "| TensorRT INT8 | GPU NVIDIA |" in bloc(plein, "latence")


def test_validation_croisee_les_plis_sont_reunis_puis_ecrits_dans_le_readme(tmp_path, monkeypatch):
    from scripts import agreger_plis
    mesures, rapport = mesures_imitation(tmp_path)
    assert "| Validation croisée sur les 4 plis officiels | à mesurer |" in bloc(remplir(gabarit(), mesures), "en_bref")
    conformes = [p for p in rapport["passages_test"] if p["verite"] == "OK"]
    for i, pli in enumerate(agreger_plis.PLIS):      # mêmes pièces défectueuses partout, pièces conformes dans le pli 0 seulement
        copie = dict(rapport, passages_test=[p for p in rapport["passages_test"] if p["verite"] != "OK" or i == 0])
        (tmp_path / "resultats" / pli).mkdir()
        (tmp_path / "resultats" / pli / "evaluation.json").write_text(json.dumps(copie))
    monkeypatch.setattr(agreger_plis, "RESULTATS", tmp_path / "resultats")
    agreger_plis.main()
    bilan = json.loads((tmp_path / "resultats" / "plis.json").read_text())
    defectueuses = bilan["pieces_defectueuses"]
    assert bilan["pieces_conformes"]["passages"] == len(conformes)
    assert defectueuses["passages"] == rapport["test"]["nok"] and len(defectueuses["detectees_par_pli"]) == 4
    assert all(len(p["verdicts"]) == 4 for p in defectueuses["detail"].values())
    texte = remplir(gabarit(), mesures)
    assert "| pli 3 |" in bloc(texte, "plis") and "jugés par 4 modèles entraînés séparément" in bloc(texte, "plis")
    assert (f"de {defectueuses['detectees_min']} à {defectueuses['detectees_max']} pièces défectueuses détectées sur "
            f"{defectueuses['passages']} selon le pli") in bloc(texte, "en_bref")


def test_un_chiffre_modifie_dans_le_fichier_change_le_readme(tmp_path):
    mesures, rapport = mesures_imitation(tmp_path)
    avant = remplir(gabarit(), mesures)
    rapport["test"]["matrice_confusion"]["NOK"]["NOK"] = 17
    (tmp_path / "resultats" / "imitation" / "evaluation.json").write_text(json.dumps(rapport))
    apres = remplir(avant, mesures)
    assert apres != avant and "17 sur" in bloc(apres, "en_bref")


def test_un_bloc_inconnu_est_une_erreur(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    with pytest.raises(KeyError):
        remplir("<!-- debut:verdict -->\n<!-- fin:verdict -->", mesures)


def test_videos_legende_tiree_de_l_index_et_seulement_si_le_fichier_existe(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    medias = tmp_path / "docs" / "medias"
    medias.mkdir(parents=True)
    passage = {"cle": PASSAGES["test"][0], "verite": "NOK", "verdict": "OK", "score": 0.12, "condition": "nominal",
               "types_defaut": ["missing_screw"]}
    video = {"images_par_seconde": 5, "ralenti": 3.0, "duree_s": 12.4, "passages": [passage]}
    (medias / "index.json").write_text(json.dumps({"source": {"seuil": 0.45}, "medias": [
        {"fichier": "echecs.mp4", "titre": "Échecs réels", **video},
        {"fichier": "conditions_difficiles.mp4", "titre": "Conditions difficiles", **video}]}))
    (medias / "echecs.mp4").write_bytes(b"video")
    (medias / "echecs.jpg").write_bytes(b"affiche")
    texte = remplir(gabarit(), mesures)
    echecs = bloc(texte, "medias", "echecs").strip().split("\n")
    # sans téléversement : l'affiche de la vidéo, qui mène au fichier, puis les passages montrés et rien d'autre
    assert echecs[:3] == ["[![Échecs réels](docs/medias/echecs.jpg)](docs/medias/echecs.mp4)", "",
                          "1. Pièce défectueuse (vis manquante), condition « nominale » : verdict **OK**, score 0,12, "
                          "**erreur**."]
    assert echecs[3] == "" and echecs[4].startswith("Sur tout le test :") and len(echecs) == 5
    # fichier absent : pas de lien cassé, la vidéo est « à mesurer »
    assert "conditions_difficiles.jpg" not in texte and "à mesurer" in bloc(texte, "medias", "difficiles").lower()
    # dans une page de docs/, les liens partent du dossier de la page
    dans_docs = bloc(remplir(gabarit(), mesures, tmp_path / "docs"), "medias", "echecs")
    assert "[![Échecs réels](medias/echecs.jpg)](medias/echecs.mp4)" in dans_docs and "docs/medias" not in dans_docs
    # vidéo téléversée par l'éditeur web de GitHub : son adresse, seule sur sa ligne, que GitHub remplace par un lecteur
    adresse = "https://github.com/user-attachments/assets/00000000-0000-0000-0000-000000000000"
    (medias / "televersements.json").write_text(json.dumps({"echecs.mp4": adresse}))
    televersee = bloc(remplir(gabarit(), mesures), "medias", "echecs").strip().split("\n")
    assert televersee[0] == adresse and televersee[1] == "" and "echecs.jpg" not in "\n".join(televersee)
    assert televersee[2].startswith("1. Pièce défectueuse (vis manquante)")


def test_animation_elle_joue_dans_la_page_et_la_video_reste_en_lien(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    medias = tmp_path / "docs" / "medias"
    medias.mkdir(parents=True)
    passage = {"cle": PASSAGES["test"][0], "verite": "NOK", "verdict": "OK", "score": 0.12, "condition": "nominal",
               "types_defaut": ["missing_screw"]}
    autre = {**passage, "cle": PASSAGES["test"][1]}

    def index(passages_de_l_animation):
        (medias / "index.json").write_text(json.dumps({"source": {"seuil": 0.45}, "medias": [
            {"fichier": "echecs.mp4", "titre": "Échecs réels", "duree_s": 12.4, "passages": [passage]},
            {"fichier": "echecs.webp", "titre": "Échecs réels", "images": 9, "duree_s": 30.1,
             "passages": passages_de_l_animation}]}))

    index([passage])
    for nom in ("echecs.mp4", "echecs.jpg", "echecs.webp"):
        (medias / nom).write_bytes(b"x")
    echecs = bloc(remplir(gabarit(), mesures), "medias", "echecs").strip().split("\n")
    # l'animation, les passages montrés, le bilan du test, puis le lien vers la vidéo qu'on peut mettre en pause
    assert echecs[0] == "![Échecs réels](docs/medias/echecs.webp)" and echecs[2].startswith("1. Pièce défectueuse")
    assert echecs[4].startswith("Sur tout le test :")
    assert echecs[6] == "[▶ La même séquence en vidéo, qu'on peut mettre en pause](docs/medias/echecs.mp4)"
    assert len(echecs) == 7 and "echecs.jpg" not in "\n".join(echecs)
    # dans une page de docs/, les liens partent du dossier de la page
    dans_docs = bloc(remplir(gabarit(), mesures, tmp_path / "docs"), "medias", "echecs")
    assert "![Échecs réels](medias/echecs.webp)" in dans_docs and "](medias/echecs.mp4)" in dans_docs
    # une animation qui ne montre pas les passages de la vidéo n'est pas publiée sous sa légende : l'affiche la remplace
    index([autre])
    assert bloc(remplir(gabarit(), mesures), "medias", "echecs").strip().startswith("[![Échecs réels](docs/medias/echecs.jpg)]")
    # sans la vidéo : l'animation seule, sans lien cassé
    index([passage])
    (medias / "echecs.mp4").unlink()
    seul = bloc(remplir(gabarit(), mesures), "medias", "echecs")
    assert "echecs.webp" in seul and "echecs.mp4" not in seul
    # sans l'animation : l'affiche de la vidéo, comme avant
    (medias / "echecs.mp4").write_bytes(b"x")
    (medias / "echecs.webp").unlink()
    assert bloc(remplir(gabarit(), mesures), "medias", "echecs").strip().startswith("[![Échecs réels](docs/medias/echecs.jpg)]")
    # vidéo téléversée : GitHub y affiche un lecteur, qui passe avant l'animation
    (medias / "echecs.webp").write_bytes(b"x")
    adresse = "https://github.com/user-attachments/assets/00000000-0000-0000-0000-000000000000"
    (medias / "televersements.json").write_text(json.dumps({"echecs.mp4": adresse}))
    assert bloc(remplir(gabarit(), mesures), "medias", "echecs").strip().split("\n")[0] == adresse


def test_video_de_presentation_l_affiche_seule_sans_legende(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    medias = tmp_path / "docs" / "medias"
    medias.mkdir(parents=True)
    # ni vidéo ni fiche : pas de lien cassé, et le bloc dit qu'aucune commande du dépôt ne produit cette vidéo
    absente = bloc(remplir(gabarit(), mesures), "medias", "presentation")
    assert "à mesurer" in absente.lower() and "presentation.mp4" not in absente and "montage fait à part" in absente
    # la vidéo sans sa fiche : le titre ne s'invente pas
    (medias / "presentation.mp4").write_bytes(b"v" * 2_500_000)
    (medias / "presentation.jpg").write_bytes(b"affiche")
    assert "à mesurer" in bloc(remplir(gabarit(), mesures), "medias", "presentation").lower()
    fiche = {"titre": "Présentation d'essai", "duree_s": 354.65, "chapitres": [
        {"horodatage": "0:00", "titre": "Le problème"}, {"horodatage": "4:15", "titre": "Le cycle MLOps"}]}
    (medias / "presentation.json").write_text(json.dumps(fiche))
    lignes = bloc(remplir(gabarit(), mesures), "medias", "presentation").strip().split("\n")
    assert lignes == ["[![Présentation d'essai](docs/medias/presentation.jpg)](docs/medias/presentation.mp4)"]
    # la fiche donne l'adresse de la vidéo sur YouTube : l'affiche y mène, sans légende ni liste de chapitres
    (medias / "presentation.json").write_text(json.dumps({**fiche, "youtube": "https://youtu.be/essai"}))
    lignes = bloc(remplir(gabarit(), mesures), "medias", "presentation").strip().split("\n")
    assert lignes == ["[![Présentation d'essai](docs/medias/presentation.jpg)](https://youtu.be/essai)"]
    # la fiche sans la vidéo (copie du dépôt sans les vidéos) : pas de lien vers un fichier absent
    (medias / "presentation.mp4").unlink()
    assert "presentation.mp4" not in bloc(remplir(gabarit(), mesures), "medias", "presentation")


def test_images_d_etape_une_par_maillon_et_la_piece_suivie_vient_de_l_index(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    medias = tmp_path / "docs" / "medias"
    (medias / "etapes").mkdir(parents=True)
    suivie = {"cle": PASSAGES["test"][0], "verite": "NOK", "verdict": "NOK", "score": 0.8, "condition": "inc_speed",
              "types_defaut": ["missing_screw"]}
    conforme = {"cle": PASSAGES["test"][1], "verite": "OK", "verdict": "OK", "score": 0.1, "condition": "nominal",
                "types_defaut": []}
    fichiers = [fichier for fichier, _ in IMAGES_ETAPES.values()]
    index = [{"fichier": fichier, "titre": "Étape", "passages": [suivie]} for fichier in fichiers]
    index[-1]["passages"] = [suivie, conforme]
    (medias / "index.json").write_text(json.dumps({"source": {"seuil": 0.45}, "medias": index}))
    # une image notée dans l'index mais absente du dossier n'est pas citée, et la phrase d'ensemble attend les six
    for fichier in fichiers[:-1]:
        (medias / fichier).write_bytes(b"image")
    texte = remplir(gabarit(), mesures)
    assert bloc(texte, "etapes", "detection").strip().startswith("![Les trois caméras au même instant")
    assert bloc(texte, "etapes", "detection").strip().endswith("](docs/medias/etapes/1_detection.jpg)")
    assert "à mesurer" in bloc(texte, "etapes", "verdict").lower() and "6_verdict.jpg" not in texte
    assert "à mesurer" in bloc(texte, "etapes", "piece").lower()
    (medias / fichiers[-1]).write_bytes(b"image")
    texte = remplir(gabarit(), mesures)
    assert all(f"](docs/medias/{fichier})" in texte for fichier in fichiers)
    piece = bloc(texte, "etapes", "piece")
    assert ("Les 6 images suivent la même pièce du jeu de test d'un bout à l'autre de la chaîne : une pièce défectueuse "
            "(vis manquante), filmée en condition « convoyeur 1,55 fois plus rapide ».") in piece
    assert "La dernière image y ajoute une pièce conforme, filmée en condition « nominale »." in piece
    # dans une page de docs/, le lien part du dossier de la page
    assert "](medias/etapes/5_fusion.jpg)" in bloc(remplir(gabarit(), mesures, tmp_path / "docs"), "etapes", "fusion")


def test_ecran_du_poste_la_legende_vient_de_l_execution_enregistree(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    medias = tmp_path / "docs" / "medias"
    medias.mkdir(parents=True)
    (medias / "en_direct.mp4").write_bytes(b"video")
    (medias / "en_direct.jpg").write_bytes(b"affiche")
    (tmp_path / "resultats" / "imitation" / "en_ligne_ecran.json").write_text(json.dumps({
        "reglages": {"cameras": 3, "cadence": 15.0}, "passages_rejoues": 2, "latence_ms": {"mediane": 41.6},
        "images": {"livrees": 180, "ecartees_tampon_plein": 2}, "pieces": [{"verdict": "NOK"}, {"verdict": "OK"}],
        "accord_hors_ligne": {"pieces_comparees": 2, "memes_verdicts": 2},
        "enregistrement": {"fichier": "en_direct.mp4", "affiche": "en_direct.jpg", "ralenti": 2.0, "duree_s": 31.5}}))
    direct = bloc(remplir(gabarit(), mesures), "medias", "direct").strip().split("\n")
    # dans le README : l'affiche, puis une phrase
    assert direct[0].endswith("(docs/medias/en_direct.jpg)](docs/medias/en_direct.mp4)") and len(direct) == 3
    assert direct[2] == ("Le poste d'inspection pendant une exécution en direct : 2 pièces, 3 caméras à 15 images/s, "
                         "latence médiane de bout en bout 42 ms, 2 sur 2 verdicts identiques au calcul hors ligne. "
                         "L'enregistrement est lu 2 fois plus lentement qu'il n'a été capté.")
    # dans le bloc détaillé : la même vidéo, avec la légende complète
    detail = bloc(remplir(gabarit(), mesures), "en_ligne")
    assert direct[0] in detail
    assert "lu 2 fois plus lentement qu'il n'a été capté (32 s)" in detail
    assert "2 passages de test, livrés par 3 fils de caméra à 15 images/s (verdicts rendus, dans l'ordre : NOK, OK)" in detail
    assert "latence médiane de bout en bout 42 ms, 2 images écartées par le tampon sur 180" in detail
    assert "2 sur 2 verdicts identiques au calcul hors ligne" in detail
    # avec l'animation tirée de l'enregistrement : l'image, sa lenteur calculée, puis le lien vers la vidéo
    (medias / "en_direct.webp").write_bytes(b"webp")
    (medias / "index.json").write_text(json.dumps({"source": {}, "medias": [
        {"fichier": "en_direct.webp", "titre": "Écran", "images": 63, "duree_s": 47.2, "video": "en_direct.mp4",
         "une_image_sur": 2, "image_ms": 750, "passages": []}]}))
    ecran = json.loads((tmp_path / "resultats" / "imitation" / "en_ligne_ecran.json").read_text())
    ecran["enregistrement"]["images_captees_par_seconde"] = 8
    (tmp_path / "resultats" / "imitation" / "en_ligne_ecran.json").write_text(json.dumps(ecran))
    direct = bloc(remplir(gabarit(), mesures), "medias", "direct").strip().split("\n")
    assert direct[0] == "![Écran du poste d'inspection pendant une exécution en direct](docs/medias/en_direct.webp)"
    assert direct[2].endswith("L'animation défile 3 fois plus lentement que l'écran n'a été capté.")
    assert direct[4] == "[▶ La même séquence en vidéo, qu'on peut mettre en pause](docs/medias/en_direct.mp4)"
    assert len(direct) == 5
    detail = bloc(remplir(gabarit(), mesures), "en_ligne")
    assert direct[0] in detail and "(47 s, en boucle)" in detail
    assert "(docs/medias/en_direct.mp4) : l'enregistrement, lu 2 fois plus lentement qu'il n'a été capté (32 s)." in detail


def test_en_ligne_le_bloc_reprend_les_mesures_de_l_execution_en_direct(tmp_path):
    from inspection.en_ligne import DetecteurArret
    from scripts.inspecter_en_direct import comparer, mesures_direct
    from tests.test_en_ligne import rejouer
    mesures, rapport = mesures_imitation(tmp_path)
    cles, seuil = PASSAGES["test"], rapport["seuil"]["seuil"]
    hors_ligne = {l["cle"]: l["verdict"] for l in rapport["passages_test"]}
    dossier = tmp_path / "resultats" / "imitation"
    reglages = {"cameras": 3, "cadence": 15.0, "lot_max": 3, "tampon": 6, "fin_piece_s": 0.5, "pause_s": 1.0,
                "detecteur_arret": True, "affichage": False, "ordre": "cle"}
    for nom, arret in (("en_ligne.json", 0), ("en_ligne_arret.json", 10)):
        chaine = rejouer(vues_brutes("test"), seuil, avec_pixels=True, detecteur_arret=DetecteurArret(), arret=arret)
        livrees = chaine.compteurs["recues"] + 7                     # 7 images écartées par un tampon plein
        (dossier / nom).write_text(json.dumps({
            "appareil": "machine d'imitation", "moteur": "aucun", "reglages": {**reglages, "arret_s": arret / 15},
            **mesures_direct(chaine, livrees, 7, 0, [(3, 30.0)] * 4, 12.0), **comparer(chaine.pieces, cles, hors_ligne)}))
    texte = bloc(remplir(gabarit(), mesures), "en_ligne")
    assert "Ligne en marche continue" in texte and "Ligne qui s'arrête" in texte
    recues = 2 * 3 * IMAGES
    assert f"| Images livrées par les trois caméras | {recues + 7} | {recues + 2 * 3 * 10 + 7} |" in texte
    assert f"| … écartées parce que la ligne était arrêtée | 0 | {2 * 3 * 10} |" in texte
    assert "| Mêmes verdicts que l'évaluation hors ligne | **2 sur 2** | **2 sur 2** |" in texte
    assert "**10 / 10 / 10 ms**" in texte and "100 images/s pour 45 livrées" in texte
    # ce qui manque encore reste « à mesurer », avec sa commande
    assert "inspecter_en_direct.py --rejouer`" in texte and "mesurer_mouvement.py`" in texte
    assert "--enregistrer docs/medias/en_direct.mp4 --ralenti 2`" in texte


def pages_publiees():
    return [(RACINE / page, (RACINE / page).read_text()) for page in PAGES]


def sans_videos():
    """Copie du dépôt sans les vidéos (image Docker) : les blocs de médias ne peuvent pas y être comparés."""
    return not any((RACINE / "docs" / "medias").glob("*.mp4"))


def ancre(titre):
    """L'ancre que GitHub donne à un titre : minuscules, ponctuation retirée, espaces changées en traits d'union."""
    return re.sub(r"[^\w\- ]", "", titre.lower()).replace(" ", "-")


ANCRE_EXPLICITE = re.compile(r'^<a id="([^"]+)" name="([^"]+)"></a>\n\n#+ (.+)$', flags=re.M)


def ancre_sans_accent(titre):
    """Le nom de l'ancre explicite posée devant un titre : l'ancre de GitHub, sans accent ni trait d'union doublé."""
    brut = unicodedata.normalize("NFKD", ancre(titre)).encode("ascii", "ignore").decode()
    return re.sub(r"-{2,}", "-", brut)


def titres_par_ancre(texte):
    """Chaque adresse de section d'une page, et le titre où elle mène : l'ancre que GitHub tire du titre, ou l'ancre explicite."""
    titres = {ancre(titre): titre for titre in re.findall(r"^#+ (.+)$", texte, flags=re.M)}
    explicites = {nom: titre for nom, _, titre in ANCRE_EXPLICITE.findall(texte)}
    assert not set(titres) & set(explicites), set(titres) & set(explicites)
    return {**titres, **explicites}


def test_les_pages_publiees_utilisent_tous_les_blocs_et_correspondent_aux_fichiers():
    noms = set()
    for fichier, texte in pages_publiees():
        assert texte.count("<!-- debut:") == texte.count("<!-- fin:") == len(BLOC.findall(texte)), fichier.name
        noms |= {(nom, argument) for _, nom, argument, _, _ in BLOC.findall(texte)}
    assert {nom for nom, _ in noms} == set(BLOCS), set(BLOCS) ^ {nom for nom, _ in noms}
    assert {argument for nom, argument in noms if nom == "medias"} == set(SECTIONS)
    assert {argument for nom, argument in noms if nom == "etapes"} == set(SECTIONS_ETAPES)
    assert {argument for nom, argument in noms if nom == "cycle"} == set(SECTIONS_CYCLE)
    assert {argument for nom, argument in noms if nom == "reentrainement"} == set(SECTIONS_REENTRAINEMENT)
    assert {argument for nom, argument in noms if nom == "anomalies"} == set(SECTIONS_BRANCHE)
    assert {argument for nom, argument in noms if nom == "dinomaly"} == set(SECTIONS_DINOMALY)
    assert {argument for nom, argument in noms if nom == "journal"} == set(SECTIONS_JOURNAL)
    assert {argument for nom, argument in noms if nom == "journal"} == set(SECTIONS_JOURNAL)
    assert {argument for nom, argument in noms if nom == "avancees"} == set(SECTIONS_AVANCEES)
    if sans_videos():
        pytest.skip("copie du dépôt sans les vidéos (image Docker) : les blocs de médias ne peuvent pas être comparés")
    mesures = Mesures()
    for fichier, texte in pages_publiees():
        assert remplir(texte, mesures, fichier.parent) == texte, \
            f"{fichier.name} périmé : lancer « python scripts/remplir_readme.py »"


def test_journal_le_point_de_depart_se_lit_dans_les_mesures_et_rien_n_est_dit_sans_elles(tmp_path):
    mesures, rapport = mesures_imitation(tmp_path)
    dossier = tmp_path / "resultats" / "imitation"
    page = "\n\n".join(f"<!-- debut:journal {section} -->\n<!-- fin:journal -->" for section in SECTIONS_JOURNAL)
    types = rapport["test_par_type_de_defaut"]
    jamais_vu = sorted(types)[0]
    (dossier / "donnees.json").write_text(json.dumps({"types_de_defaut_absents_de_l_entrainement": [jamais_vu]}))
    lignes = bloc(remplir(page, mesures), "journal", "tableau").strip().split("\n")
    assert lignes[0] == "| Ce que l'on regarde | Au départ | Aujourd'hui | Étape |" and len(lignes) == 2 + 6
    # les verdicts du point de départ viennent du fichier d'évaluation; une ligne que rien n'a mesuré reste « inchangé »
    vus = [sum(c[cle] for nom, c in types.items() if nom != jamais_vu) for cle in ("nok_detectees", "nok")]
    assert lignes[2].endswith(f"| **{vus[0]} sur {vus[1]}** | inchangé | — |")
    assert lignes[3].endswith(f"| **{types[jamais_vu]['nok_detectees']} sur {types[jamais_vu]['nok']}** | inchangé | — |")
    matrice = rapport["test"]["matrice_confusion"]
    assert lignes[4] == f"| Pièces conformes acceptées | **{matrice['OK']['OK']} sur {rapport['test']['ok']}** | inchangé | — |"
    # ce qui n'a pas de fichier n'est pas inventé : ni latence, ni cycle, ni branche d'anomalies
    assert lignes[5] == "| Cadence | à mesurer | — | — |"
    assert lignes[6].endswith("| aucune vigilance | à mesurer | — |") and lignes[7].endswith("| aucun réentraînement | à mesurer | — |")
    assert "essayée à part" not in "".join(lignes)

    # un seul matériel mesuré, médiane sous le budget et 95e centile au-dessus
    def latence(mediane, p95, budget=22.2):
        return {"chaine_sans_lecture": {"mediane": mediane, "p95": p95}, "budget_ms_par_image": budget}
    (dossier / "latence_mps.json").write_text(json.dumps(
        {"appareil": "machine A", "moteur": "PyTorch", "budget_ms_par_image": 22.2, "latence_ms": latence(19.91, 26.63)}))
    texte = remplir(page, mesures)
    assert ("| Cadence : budget de 22,2 ms par image | **tenu à la médiane, dépassé au 95e centile** : 19,9 ms à la médiane "
            "et 26,6 ms au 95e centile sur machine A avec PyTorch | inchangé | — |") in bloc(texte, "journal", "tableau")
    assert bloc(texte, "journal", "depart").strip().endswith(
        "Budget de cadence de 22,2 ms par image tenu à la médiane, dépassé au 95e centile : 19,9 ms à la médiane et "
        "26,6 ms au 95e centile sur machine A avec PyTorch.")
    assert bloc(texte, "journal", "depart").startswith(
        f"\n**Vérifier.** {matrice['NOK']['NOK']} sur {rapport['test']['nok']} pièces défectueuses interceptées : "
        f"{vus[0]} sur {vus[1]} pour les types de défaut vus à l'entraînement")
    # un second matériel qui n'en est pas au même point : chacun porte son état, et la variante la plus rapide est citée
    (dossier / "tensorrt.json").write_text(json.dumps({"moteur": "tensorrt", "materiel": "GPU B", "variantes": {
        REFERENCE: {"latence": latence(5.0, 6.0)}, "tensorrt_fp16": {"latence": latence(12.0, 30.0)},
        "tensorrt_int8": {"latence": latence(10.04, 12.0)}, "tensorrt_fp32": {}}}))
    cadence_ = bloc(remplir(page, mesures), "journal", "tableau").strip().split("\n")[5]
    assert cadence_ == ("| Cadence : budget de 22,2 ms par image | 19,9 ms à la médiane et 26,6 ms au 95e centile sur "
                        "machine A avec PyTorch (budget tenu à la médiane, dépassé au 95e centile); 10,0 ms et 12,0 ms "
                        "sur GPU B avec TensorRT INT8 (budget tenu, 95e centile compris) | inchangé | — |")


def test_le_journal_garde_ses_etapes_dans_l_ordre_et_un_protocole_precede_ses_resultats():
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    # les étapes sont numérotées à la suite, de la plus ancienne à la plus récente, et le tableau mène à leur titre
    etapes = [int(n) for n in re.findall(r"^### Étape (\d+) : ", journal, flags=re.M)]
    assert etapes == list(range(len(etapes))) == sorted(ETAPES_JOURNAL)
    titres = titres_par_ancre(journal)
    assert all(titres[ancre_].startswith(f"Étape {numero} : ") for numero, ancre_ in ETAPES_JOURNAL.items())
    # chaque étape dit ses quatre temps et cite ses commits
    morceaux = re.split(r"^### Étape \d+ : .*$", journal[:journal.index("## La suite")], flags=re.M)[1:]
    commit = r"\[`([0-9a-f]{7})`\]\(https://github\.com/ferchando85/VigieLigne/commit/\1\)"
    cites = []
    for numero, morceau in enumerate(morceaux):
        for temps in ("Planifier", "Réaliser", "Vérifier", "Agir"):
            assert morceau.count(f"**{temps}.**") == 1, (numero, temps)
        assert [morceau.index(f"**{temps}.**") for temps in ("Planifier", "Réaliser", "Vérifier", "Agir")] == sorted(
            morceau.index(f"**{temps}.**") for temps in ("Planifier", "Réaliser", "Vérifier", "Agir")), numero
        lignes = [ligne for ligne in morceau.split("\n") if ligne.startswith("Commits : ")]
        assert len(lignes) == 1 and re.findall(commit, lignes[0]), numero
        cites.append(lignes[0])
    if not (RACINE / ".git").exists():
        pytest.skip("copie sans git (archive, image Docker)")

    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=RACINE, capture_output=True, text=True)
    tronque = git("rev-parse", "--is-shallow-repository").stdout.strip() == "true"
    for ligne in cites:
        for identifiant in re.findall(commit, ligne):
            if git("cat-file", "-e", identifiant + "^{commit}").returncode and tronque:
                pytest.skip("historique tronqué : les commits cités ne peuvent pas être relus")
            assert git("cat-file", "-e", identifiant + "^{commit}").returncode == 0, identifiant
        # « protocole », puis « code », puis « résultats » : chacun est un ancêtre du suivant
        ordre = [identifiant for _, identifiant in re.findall(r"(protocole|code|résultats) " + commit, ligne)]
        for avant, apres in zip(ordre, ordre[1:]):
            assert git("merge-base", "--is-ancestor", avant, apres).returncode == 0, (avant, apres)


def test_core_ml_les_pages_lisent_le_rapport_du_banc_et_la_grille_du_protocole(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    dossier = tmp_path / "resultats" / "imitation"
    (dossier / "donnees.json").write_text(json.dumps({"types_de_defaut_absents_de_l_entrainement": []}))
    modele = "\n\n".join(f"<!-- debut:{nom} -->\n<!-- fin:{nom.split()[0]} -->"
                         for nom in ("quantification coreml", "latence", "journal tableau", "journal coreml"))

    def cadence_du_journal(texte):
        return next(ligne for ligne in bloc(texte, "journal", "tableau").split("\n") if ligne.startswith("| Cadence"))

    def latence(mediane, p95):
        etape = {"mediane": (mediane - 3) / 2, "p95": (mediane - 3) / 2 + 1}
        return {"images": 40, "etape1": etape, "recadrage": {"mediane": 3.0, "p95": 3.0}, "etape2": etape,
                "chaine_sans_lecture": {"mediane": mediane, "p95": p95}, "budget_ms_par_image": 22.2,
                "tient_le_budget_p95": p95 <= 1000 / 45}

    def variante(mediane, p95, identiques=None, taille=5.0, operations=None):
        v = {"etape1": {"map50": 0.99, "map50_95": 0.98, "precision": 1, "rappel": 1, "taille_mo": taille},
             "etape2": {"map50": 0.6, "map50_95": 0.3, "precision": 1, "rappel": 1, "taille_mo": taille},
             "verdicts": {"seuil": 0.4, "nok": 2, "nok_detectees": 2, "ok": 1, "ok_acceptees": 1},
             "latence": latence(mediane, p95)}
        if identiques is not None:
            v["accord_avec_la_reference"] = {"passages": 3, "verdicts_identiques": identiques,
                                             "ecart_de_score_max": 0.02, "ecart_de_score_moyen": 0.01}
            v["unites_de_calcul"] = {etape: {"chargement": "CPU_AND_NE", "operations": operations}
                                     for etape in ("etape1", "etape2")}
        return v

    def ecrire(limite=None, **variantes):
        rapport = {"moteur": "coreml", "materiel": "Mac d'imitation (processeur et moteur neuronal)",
                   "materiel_de_la_reference": "Mac d'imitation (GPU Apple, MPS)", "date": "2000-01-01 00:00",
                   "versions": {"ultralytics": "0", "torch": "2", "numpy": "2.3.5", "coremltools": "9.0", "macos": "27.1"},
                   "formes_fixes": {"etape1": [480, 640], "etape2": [640, 640]}, "calibration_int8": None,
                   "int8": "poids sur 8 bits par palettisation (k-moyennes), calculs en FP16, aucune image lue",
                   "variantes": {REFERENCE: variante(21.0, 26.0), **{f"coreml_{nom}": v for nom, v in variantes.items()}}}
        if limite:
            rapport["limite_vues"] = limite
        (dossier / "coreml.json").write_text(json.dumps(rapport))
        return remplir(modele, mesures)

    # le point de départ de la machine : les poids PyTorch, budget tenu à la médiane seulement
    (dossier / "latence_mps.json").write_text(json.dumps(
        {"appareil": "Mac d'imitation (GPU Apple, MPS)", "moteur": "PyTorch", "budget_ms_par_image": 22.2,
         "latence_ms": latence(19.9, 26.6)}))
    # avant la mesure : rien n'est dit, et la commande est nommée avec son environnement
    vide = remplir(modele, mesures)
    assert "à mesurer" in bloc(vide, "quantification", "coreml").lower()
    assert "banc_coreml.py`" in bloc(vide, "quantification", "coreml") and "requirements-coreml.txt" in bloc(vide, "quantification", "coreml")
    assert "| Core ML FP16 | Mac à puce Apple | — | — | — | à mesurer |" in bloc(vide, "latence")
    assert "à mesurer" in bloc(vide, "journal", "coreml").lower() and "banc_coreml.py`" in bloc(vide, "journal", "coreml")
    assert cadence_du_journal(vide).endswith("| inchangé | — |")
    # un essai rapide du banc n'est pas une mesure : les pages ne changent pas
    mesure = dict(fp32=variante(22.0, 27.0, 3, 10.0), fp16=variante(12.0, 16.0, 3, 5.0, {"moteur_neuronal": 90, "processeur": 10}),
                  int8=variante(11.0, 15.0, 2, 2.5, {"moteur_neuronal": 80, "processeur": 20}))
    assert ecrire(limite=6, **mesure) == vide

    # tenu : FP16 passe au 95e centile avec tous les verdicts; INT8, plus rapide, en change un et n'est pas citée
    tenu = ecrire(**mesure)
    page = bloc(tenu, "quantification", "coreml")
    assert "| Core ML FP16 | 0,990 / 0,980 | 0,600 / 0,300 | 0,40 | 2 sur 2 | 1 sur 1 | 3 sur 3 | 12,0 / 16,0 | 10,0 Mo |" in page
    assert "| **Core ML INT8** |" in page and "| 2 sur 3 | 11,0 / 15,0 | 5,0 Mo |" in page
    assert "Matériel : Mac d'imitation (processeur et moteur neuronal); Core ML Tools 9.0, macOS 27.1, PyTorch 2, NumPy 2.3.5, Ultralytics 0." in page
    assert "« INT8 » désigne ici autre chose qu'avec les deux autres moteurs : poids sur 8 bits par palettisation" in page
    assert "Calibration INT8" not in page
    assert "Formes d'entrée fixes : 480 × 640 px à l'étape 1, 640 × 640 px à l'étape 2." in page
    assert "La référence PyTorch tourne sur Mac d'imitation (GPU Apple, MPS)." in page
    assert "Core ML a chargé chaque modèle avec le processeur et le moteur neuronal." in page
    assert ("Core ML FP16, 90 sur 100 à l'étape 1 et 90 sur 100 à l'étape 2; Core ML INT8, 80 sur 100 à l'étape 1 et "
            "80 sur 100 à l'étape 2. C'est une annonce de Core ML avant l'exécution, pas une mesure.") in page
    assert ("**Lecture selon le protocole** (`configs/latence_coreml.toml`, écrit avant la mesure) : budget tenu. "
            "Core ML FP16 reste sous le budget au 95e centile et rend le verdict de la référence pour chacun des 3 "
            "passages de test.") in page
    lignes = bloc(tenu, "latence")
    assert "| Core ML FP16 | Mac d'imitation (processeur et moteur neuronal) | 4,5 | 3,0 | 4,5 | **12,0** | 16,0 | 83,3 | oui |" in lignes
    assert "| Core ML FP32 | Mac d'imitation (processeur et moteur neuronal) |" in lignes and "| non |" in lignes
    # la référence du banc tourne sur le matériel déjà mesuré au départ : elle est citée, sans ligne de plus
    assert lignes.count("| PyTorch FP32 | Mac d'imitation (GPU Apple, MPS) |") == 1
    assert "21,0 ms de médiane sur Mac d'imitation (GPU Apple, MPS), sur 40 images" in lignes
    assert ("| **tenu, 95e centile compris**, sur Mac d'imitation (processeur et moteur neuronal) avec Core ML FP16 : "
            "12,0 ms à la médiane et 16,0 ms au 95e centile, et le verdict de la référence pour 3 sur 3 passages |") in cadence_du_journal(tenu)
    assert bloc(tenu, "journal", "coreml").strip() == (
        "**Vérifier.** Sur Mac d'imitation (processeur et moteur neuronal), pour un budget de 22,2 ms par image : "
        "Core ML FP32, 22,0 ms à la médiane et 27,0 ms au 95e centile, 3 sur 3 verdicts de la référence; Core ML FP16, "
        "12,0 ms et 16,0 ms, 3 sur 3; Core ML INT8, 11,0 ms et 15,0 ms, 2 sur 3. La référence PyTorch, remesurée dans la "
        "même exécution sur Mac d'imitation (GPU Apple, MPS) : 21,0 ms à la médiane et 26,0 ms au 95e centile. Lecture, "
        "selon la grille fixée avant la mesure : budget tenu. Core ML FP16 reste sous le budget au 95e centile et rend "
        "le verdict de la référence pour chacun des 3 passages de test.")
    # un autre matériel mesuré au départ n'a pas bougé : la case le dit
    (dossier / "tensorrt.json").write_text(json.dumps({"moteur": "tensorrt", "materiel": "GPU B", "variantes": {
        REFERENCE: {"latence": latence(30.0, 36.0)}, "tensorrt_int8": {"latence": latence(18.8, 25.1)}}}))
    assert "3 sur 3 passages; inchangé sur GPU B |" in cadence_du_journal(remplir(tenu, mesures))
    (dossier / "tensorrt.json").unlink()

    # partagé : la vitesse y est, pas les verdicts; la ligne du journal reste « inchangé » et dit pourquoi
    partage = ecrire(fp32=variante(22.0, 27.0, 3, 10.0), fp16=variante(12.0, 16.0, 2), int8=variante(11.0, 15.0, 1))
    assert ("résultat partagé. Core ML INT8 et Core ML FP16 restent sous le budget au 95e centile, sans rendre tous les "
            "verdicts de la référence.") in bloc(partage, "quantification", "coreml")
    assert ("| inchangé : Core ML INT8 passe sous le budget au 95e centile (11,0 ms à la médiane et 15,0 ms au "
            "95e centile) mais ne rend le verdict de la référence que pour 1 sur 3 passages; cette variante n'est pas "
            "retenue |") in cadence_du_journal(partage)
    assert bloc(partage, "journal", "coreml").strip().endswith("Lecture, selon la grille fixée avant la mesure : résultat "
                                                               "partagé. Core ML INT8 et Core ML FP16 restent sous le budget au "
                                                               "95e centile, sans rendre tous les verdicts de la référence.")
    # non tenu : aucune variante sous le budget au 95e centile, même si la médiane y est; un export qui échoue est dit
    non = ecrire(fp32=variante(22.0, 27.0, 3), fp16=variante(15.0, 23.0, 3), int8={"echec": "RuntimeError: export impossible"})
    assert "budget non tenu. Aucune variante n'est sous le budget au 95e centile." in bloc(non, "quantification", "coreml")
    assert "| Core ML INT8 | échec : RuntimeError: export impossible |" in bloc(non, "quantification", "coreml")
    assert ("| inchangé : avec Core ML, la variante la plus proche du budget au 95e centile (Core ML FP16) reste "
            "au-dessus, à 15,0 ms à la médiane et 23,0 ms au 95e centile sur Mac d'imitation (processeur et moteur "
            "neuronal) |") in cadence_du_journal(non)
    assert "Core ML INT8, échec" in bloc(non, "journal", "coreml")
    # si Core ML s'est rabattu sur le processeur seul, les pages le disent au lieu de nommer le moteur neuronal
    repli = variante(12.0, 16.0, 3)
    repli["unites_de_calcul"]["etape2"]["chargement"] = "CPU_ONLY"
    seul = ecrire(fp16=repli)
    assert "Core ML s'est rabattu sur le processeur seul pour : Core ML FP16 (étape 2)." in bloc(seul, "quantification", "coreml")
    assert "Core ML n'a pas donné la répartition des opérations entre les deux." in bloc(seul, "quantification", "coreml")
    assert "Core ML s'est rabattu sur le processeur seul pour Core ML FP16." in bloc(seul, "journal", "coreml")


def test_un_seuil_de_decision_s_ecrit_partout_avec_la_meme_precision():
    """Le même seuil paraît dans les pages, dans les graphiques et sur les images des vidéos : il ne doit jamais s'y
    lire de deux façons. Partout, il est écrit comme sur les images, à deux décimales."""
    en_phrase = re.compile(r"[Ss]euil(?: de décision)?(?: de | : \**| \(|, |[^|\n]{0,40} porté à )(\d+,\d+)")
    trouves = 0
    for fichier, texte in pages_publiees():
        ecrits = en_phrase.findall(texte)
        lignes = texte.split("\n")
        for rang, ligne in enumerate(lignes[:-1]):                  # les colonnes « Seuil » des tableaux
            if not (ligne.startswith("|") and re.match(r"\|[ :|-]+\|$", lignes[rang + 1])):
                continue
            colonnes = [n for n, entete in enumerate(ligne.strip("|").split("|")) if entete.strip().startswith("Seuil")]
            for suivante in lignes[rang + 2:]:
                if not suivante.startswith("|"):
                    break
                cellules = suivante.strip("|").split("|")
                ecrits += [re.match(r"\d+,\d+", cellules[n].strip()).group() for n in colonnes
                           if re.match(r"\d+,\d+", cellules[n].strip())]
        for ecrit in ecrits:
            assert len(ecrit.split(",")[1]) == DECIMALES_SCORE, f"{fichier.name} : seuil écrit {ecrit}"
        trouves += len(ecrits)
    assert trouves >= 40                                             # le test lit bien les seuils des pages
    publie = Mesures().lire("evaluation.json")["seuil"]["seuil"]
    assert f"Seuil de décision : **{score(publie)}**" in (RACINE / "docs" / "resultats.md").read_text()


def test_les_fichiers_et_les_ancres_cites_par_les_pages_existent():
    titres = {fichier: titres_par_ancre(texte) for fichier, texte in pages_publiees()}
    for fichier, texte in pages_publiees():
        # liens et images : chaque cible locale existe, et chaque ancre mène à un titre de la page visée
        cibles = re.findall(r"\]\(([^)\s]+)\)", texte) + re.findall(r"(?:src|srcset)=\"([^\"]+)\"", texte)
        for cible in cibles:
            if cible.startswith("http"):
                continue
            chemin, _, fragment = cible.partition("#")
            vise = (fichier.parent / chemin).resolve() if chemin else fichier
            if "medias" in vise.parts and sans_videos():
                continue
            assert vise.exists(), f"{fichier.name} : {cible}"
            if fragment:
                # sans accent : une adresse accentuée ne mène nulle part dans un lecteur qui ne la décode pas
                assert fragment.isascii() and fragment in titres[vise], f"{fichier.name} : {cible}"
        # une commande qui nomme son fichier de sortie ne cite pas un fichier présent : scripts et fichiers du dépôt seulement
        for chemin in re.findall(r"`((?:scripts|inspection|tests|notebooks|crochets)/[\w./-]+\.(?:py|ipynb)|crochets/pre-commit"
                                 r"|reproduire\.py|AVIS\.md|LICENSE|requirements(?:-gpu|-coreml)?\.txt)`", texte):
            assert (RACINE / chemin).exists(), f"{fichier.name} : {chemin}"


def test_les_liens_de_section_sont_sans_accent_et_menent_au_titre_annonce():
    for fichier, texte in pages_publiees():
        # une ancre explicite précède son titre, porte son nom sans accent, et n'est posée que là où le titre a un accent
        explicites = ANCRE_EXPLICITE.findall(texte)
        assert len(explicites) == texte.count("<a id=") == len({nom for nom, _, _ in explicites}), fichier.name
        for identifiant, nom, titre in explicites:
            assert identifiant == nom == ancre_sans_accent(titre) != ancre(titre), f"{fichier.name} : {nom}"
        # un lien de la page vers une de ses sections annonce le titre où il mène
        titres = titres_par_ancre(texte)
        for annonce, fragment in re.findall(r"\[([^\]]+)\]\(#([^)\s]+)\)", texte):
            assert annonce.lower() in titres[fragment].lower(), f"{fichier.name} : [{annonce}](#{fragment})"
    # le menu du README, sous l'affiche, mène aux sections du projet, dans l'ordre de la page
    readme = (RACINE / "README.md").read_text()
    menu = re.findall(r"\]\(#([^)\s]+)\)", readme[:readme.index("## Ce que fait VigieLigne")])
    # les sept premières sections, puis le chemin parcouru, étape par étape
    assert [titres_par_ancre(readme)[fragment] for fragment in menu] \
        == [*re.findall(r"^## (.+)$", readme, flags=re.M)[:7], TITRE_AVANCEES]


def test_le_readme_reste_court_et_dit_ce_que_le_projet_est():
    readme = (RACINE / "README.md").read_text()
    # la section des étapes grandit avec le projet, une fiche par étape : la limite vaut pour tout le reste de la page
    avant, etapes, apres = decouper_les_avancees(readme)
    reste = avant + apres
    assert len(reste.split("\n")) <= 280, "le README renvoie aux pages de docs/ pour le détail"
    # 3 100, le menu, et la ligne du traitement adopté à l'étape 22 : 60 mots au plus, fixés avant sa mesure
    assert len(reste.split()) <= 3165, "le README renvoie aux pages de docs/ pour le détail"
    # et chaque fiche reste courte : la question et la décision en quelques phrases, le détail dans le journal. La
    # phrase qui ferme la section n'est à aucune fiche : elle dit où s'ajoutent les étapes à venir
    fiches, fin, _ = etapes.partition("\nLes étapes à venir s'ajouteront ici, à la suite.")
    assert fin, "la section dit où s'ajoutent les étapes à venir"
    for fiche in re.split(r"^### ", fiches, flags=re.M)[1:]:
        a_la_main = BLOC.sub("", fiche)
        assert len(a_la_main.split()) <= 110, fiche.split("\n")[0]
    assert "projet personnel d'apprentissage" in readme.lower() and "lié à aucune entreprise" in readme
    assert "Ce n'est pas un produit" in readme
    for page in PAGES[1:]:
        assert f"]({page})" in readme, page


def test_le_readme_montre_d_abord_ce_que_fait_le_systeme_et_garde_les_mises_en_garde():
    readme = (RACINE / "README.md").read_text()
    titres = re.findall(r"^## (.+)$", readme, flags=re.M)
    # l'ordre de lecture : ce que fait le système, comment, le voir fonctionner, les mesures; les précisions à la fin
    assert titres == ["Ce que fait VigieLigne", "Comment ça marche", "Voir le système fonctionner", "Résultats",
                      "Après le déploiement : le cycle MLOps", "Essayer le projet", "Documentation", "Limites connues",
                      TITRE_AVANCEES, "À propos du projet", "Licences", "Auteur"]
    haut = readme[:readme.index("## Ce que fait VigieLigne")]
    assert "<!-- debut:medias presentation -->" in haut and "sans son" not in readme
    # une image par étape, dans l'ordre de la chaîne
    etapes = [argument for _, nom, argument, _, _ in BLOC.findall(readme) if nom == "etapes"]
    assert etapes == ["piece", *IMAGES_ETAPES]
    # les mises en garde restent écrites : le cycle est une démonstration de laboratoire, les erreurs sont montrées
    assert ("C'est un cycle MLOps démontré en laboratoire, avec une dérive simulée sur un jeu de données public. "
            "Ce n'est pas une vigilance en production.") in readme
    assert "<!-- debut:medias echecs -->" in readme and "<!-- debut:limites -->" in readme
    # les séquences jouent seules dans la page : une animation par section, et la vidéo reste en lien
    if not sans_videos():
        for section in (*SECTIONS_MEDIAS, "direct"):
            lignes = bloc(readme, "medias", section).strip().split("\n")
            assert lignes[0].startswith("![") and lignes[0].endswith(".webp)"), section
            # sous le poids limite : trop lourde, l'application mobile de GitHub ne l'affiche pas
            assert (RACINE / lignes[0][lignes[0].rindex("(") + 1:-1]).stat().st_size <= POIDS_MAX_ANIMATION_MO * 1e6, section
            assert lignes[-1].startswith("[▶ La même séquence en vidéo") and lignes[-1].endswith(".mp4)"), section


# ------------------------------------------------------------------ le journal en images (README)
def test_avancees_rien_n_est_montre_sans_mesures_ni_figure(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    texte = remplir(gabarit(), mesures)
    for section in SECTIONS_AVANCEES:
        contenu = bloc(texte, "avancees", section)
        assert "à mesurer" in contenu.lower() and "<picture>" not in contenu and ".webp" not in contenu, section
    # sans fichier de mesures, la fiche nomme la commande de la mesure, pas celle qui trace la figure
    assert "banc_flux.py mesurer`" in bloc(texte, "avancees", "etape11")
    assert COMMANDE_AVANCEES not in bloc(texte, "avancees", "etape11")
    # la liste des poids publiés est versionnée avec le dépôt : seule la figure de cette étape reste à tracer
    assert f"`{COMMANDE_AVANCEES}`" in bloc(texte, "avancees", "etape2") and "**Publié.**" in bloc(texte, "avancees", "etape2")


def test_avancees_la_section_suit_le_journal_etape_par_etape():
    readme = (RACINE / "README.md").read_text()
    journal = (RACINE / "docs" / "amelioration_continue.md").read_text()
    _, etapes, _ = decouper_les_avancees(readme)
    # le chemin d'abord, puis une fiche par étape, dans l'ordre, chacune avec son bloc
    assert [argument for _, nom, argument, _, _ in BLOC.findall(etapes) if nom == "avancees"] \
        == ["chemin", *(f"etape{numero}" for numero in FAITS_AVANCEES)]
    assert [argument for _, nom, argument, _, _ in BLOC.findall(readme) if nom == "avancees"] \
        == ["chemin", *(f"etape{numero}" for numero in FAITS_AVANCEES)]
    fiches = re.split(r"^### ", etapes, flags=re.M)[1:]
    assert [fiche.split(" :")[0] for fiche in fiches] == [f"Étape {numero}" for numero in FAITS_AVANCEES]
    for numero, fiche in zip(FAITS_AVANCEES, fiches):
        assert f"<!-- debut:avancees etape{numero} -->" in fiche, numero
        assert "**La question.**" in fiche and "**La décision.**" in fiche, numero
        if numero in ETAPES_JOURNAL:      # une étape mesurée porte le titre que le journal lui donne, et y mène
            assert f"### {fiche.splitlines()[0]}\n" in journal, numero
            assert f"](docs/amelioration_continue.md#{ETAPES_JOURNAL[numero]})" in fiche, numero
        else:                             # une étape déclarée mène à sa déclaration
            assert "](docs/amelioration_continue.md#la-suite)" in fiche, numero
    # toutes les étapes du journal après le point de départ ont leur fiche
    assert set(ETAPES_JOURNAL) - {0} <= set(FAITS_AVANCEES)


def test_avancees_une_figure_ne_parait_que_si_elle_montre_les_faits_du_jour(tmp_path):
    from scripts import tracer_journal
    mesures = Mesures(medias=tmp_path)
    faits = faits_des_avancees(mesures)
    assert "etape5" in faits and "bilan" in faits
    assert f"`{COMMANDE_AVANCEES}`" in BLOCS["avancees"](mesures, "etape5")
    index = tracer_journal.tracer(mesures, tmp_path / DOSSIER_AVANCEES)
    assert index["figures"] == faits and set(index["fichiers"]) == set(faits)
    for nom, fichiers in index["fichiers"].items():
        assert fichiers == [f"{nom}.png", f"{nom}_sombre.png"]
        assert all((tmp_path / DOSSIER_AVANCEES / f).stat().st_size > 10_000 for f in fichiers), nom
    figure = BLOCS["avancees"](mesures, "etape5")
    assert "<picture>" in figure and "docs/medias/journal/etape5.png" in figure and "etape5_sombre.png" in figure
    assert "à mesurer" not in figure.lower() and "**budget tenu**" in figure
    assert "<picture>" in BLOCS["avancees"](mesures) and "bilan.png" in BLOCS["avancees"](mesures)
    # la figure a été tracée avec d'autres faits que ceux d'aujourd'hui : elle n'est plus montrée, le texte reste
    index["figures"]["etape5"]["budget"] += 1
    (tmp_path / DOSSIER_AVANCEES / "index.json").write_text(json.dumps(index))
    perimee = BLOCS["avancees"](mesures, "etape5")
    assert "<picture>" not in perimee and f"`{COMMANDE_AVANCEES}`" in perimee and "**budget tenu**" in perimee
    assert "<picture>" in BLOCS["avancees"](mesures, "etape4")


def test_avancees_les_figures_publiees_sont_celles_des_mesures_publiees():
    """Une mesure qui change sans que les figures soient retracées fait échouer ce test : la page dirait « à mesurer »."""
    fichier = RACINE / "docs" / "medias" / DOSSIER_AVANCEES / "index.json"
    index = json.loads(fichier.read_text())
    assert index["figures"] == faits_des_avancees(Mesures()), f"figures périmées : lancer « {COMMANDE_AVANCEES} »"
    for nom, fichiers in index["fichiers"].items():
        assert all((fichier.parent / f).exists() for f in fichiers), nom
    # chaque étape du journal après le point de départ a sa figure
    assert {f"etape{numero}" for numero in ETAPES_JOURNAL if numero} <= set(index["figures"])


def test_avancees_un_film_parait_en_animation_avec_un_lien_vers_son_fichier(tmp_path):
    mesures = Mesures(medias=tmp_path)
    dossier = tmp_path / DOSSIER_AVANCEES
    dossier.mkdir()
    sans_film = BLOCS["avancees"](mesures, "etape5")
    (dossier / FICHE_FILMS).write_text(json.dumps({"films": [
        {"fichier": "etape5_a.mp4", "etape": 5, "titre": "Premier film", "duree_s": 40.0},
        {"fichier": "etape5_b.mp4", "etape": 5, "titre": "Second film", "duree_s": 21.4},
        {"fichier": "etape6_a.mp4", "etape": 6, "titre": "Film d'une autre étape", "duree_s": 40.0}]}))
    # noté dans la fiche mais sans fichier : rien n'est montré
    assert BLOCS["avancees"](mesures, "etape5") == sans_film
    (dossier / "etape5_a.mp4").write_bytes(b"film")
    assert f"`{COMMANDE_FILMS}`" in BLOCS["avancees"](mesures, "etape5")           # le film est là, pas son animation
    (dossier / "etape5_a.webp").write_bytes(b"animation")
    un = BLOCS["avancees"](mesures, "etape5")
    assert '<img src="docs/medias/journal/etape5_a.webp" alt="Premier film" width="360">' in un
    assert "[▶ Premier film, en vidéo (40 s)](docs/medias/journal/etape5_a.mp4)" in un and "montage fait à part" in un
    assert "Second film" not in un and "autre étape" not in un
    for nom in ("etape5_b.mp4", "etape5_b.webp"):
        (dossier / nom).write_bytes(b"film")
    deux = BLOCS["avancees"](mesures, "etape5")
    assert deux.count('width="48%"') == 2 and "[▶ Second film, en vidéo (21 s)]" in deux and "montages faits à part" in deux
    assert "Film d'une autre étape" not in deux


def test_avancees_les_films_publies_ont_leur_fiche_et_une_animation_legere():
    dossier = RACINE / "docs" / "medias" / DOSSIER_AVANCEES
    films = json.loads((dossier / FICHE_FILMS).read_text())["films"]
    assert len({f["fichier"] for f in films}) == len(films) and all(f["etape"] in FAITS_AVANCEES for f in films)
    readme = (RACINE / "README.md").read_text()
    if sans_videos():
        pytest.skip("copie du dépôt sans les vidéos (image Docker) : les films ne peuvent pas être comparés")
    # aucun fichier vidéo du dossier sans fiche : le README ne montrerait pas ce film
    assert {f.name for f in dossier.glob("*.mp4")} <= {f["fichier"] for f in films}
    import imageio.v2 as imageio
    for film in films:
        video = dossier / film["fichier"]
        if not video.exists():
            continue
        animation = video.with_suffix(".webp")
        assert animation.exists(), f"animation absente : lancer « {COMMANDE_FILMS} »"
        assert animation.stat().st_size <= POIDS_MAX_ANIMATION_MO * 1e6, animation.name
        with imageio.get_reader(str(video), format="ffmpeg") as lecteur:
            assert abs(lecteur.get_meta_data()["duration"] - film["duree_s"]) < 0.5, film["fichier"]
        assert f"docs/medias/journal/{animation.name}" in readme and f"docs/medias/journal/{video.name}" in readme
