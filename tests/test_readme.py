"""Le README et les pages de docs/ ne publient que des chiffres générés à partir des fichiers de mesures."""
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
import pytest

from scripts.evaluer_passages import construire_rapport
from scripts.remplir_readme import (BLOC, BLOCS, PAGES, SECTIONS_CYCLE, SECTIONS_MEDIAS, Mesures, cadence, nombre,
                                    pluriel, pourcent, remplir, sur)
from tests.imitation import IMAGES, PASSAGES, vues_brutes

META = {"poids": {"etape1": "etape1.pt", "etape2": "etape2_type.pt"}, "appareil": "machine d'imitation",
        "tailles": {"etape1": 640, "etape2": 640, "echelle_recadrage": 1.25},
        "noms_defaut": ["fente_brisee", "vis_manquante", "marque_encre"],
        "versions": {"ultralytics": "0", "torch": "0", "numpy": "0"}, "date": "2000-01-01 00:00"}
SECTIONS = [*SECTIONS_MEDIAS, "complet", "direct", "presentation"]          # toutes les sections du bloc « medias »


def gabarit():
    """Un README minimal qui contient chaque bloc une fois (et chaque section de médias)."""
    blocs = [f"<!-- debut:{nom} -->\n<!-- fin:{nom} -->" for nom in BLOCS if nom != "medias"]
    blocs += [f"<!-- debut:medias {section} -->\n<!-- fin:medias -->" for section in SECTIONS]
    blocs += [f"<!-- debut:cycle {section} -->\n<!-- fin:cycle -->" for section in SECTIONS_CYCLE]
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
    assert nombre(rapport["seuil"]["seuil"], 3) in bloc(texte, "seuil")
    # ce qui n'a pas de fichier est écrit « à mesurer », jamais inventé
    for nom in ("donnees", "plis", "quantification", "latence", "suiveurs", "ablations", "en_ligne"):
        assert "à mesurer" in bloc(texte, nom).lower(), nom
    for section in SECTIONS:
        assert "à mesurer" in bloc(texte, "medias", section).lower(), section
    for section in ("", *SECTIONS_CYCLE):                        # le cycle MLOps : aucun scénario dans ce dossier
        assert "à mesurer" in bloc(texte, "cycle", section).lower(), section
        assert "python reproduire.py --depuis cycle" in bloc(texte, "cycle", section), section
    assert "à mesurer" in bloc(texte, "en_bref")                 # latence et TensorRT du résumé
    assert "| Inspection en direct | à mesurer |" in bloc(texte, "resume")
    assert "| Latence avec TensorRT (GPU NVIDIA) | à mesurer |" in bloc(texte, "resume")
    # le texte écrit à la main n'est pas touché, et remplir deux fois ne change plus rien
    assert texte.startswith("# Titre écrit à la main") and texte.endswith("fin écrite à la main\n")
    assert texte.count("texte entre deux blocs") == gabarit().count("texte entre deux blocs")
    assert remplir(texte, mesures) == texte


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
    assert "| PyTorch FP32 (référence) | 0,990 / 0,980 | 0,600 / 0,300 | 0,400 | 2 sur 2 | 1 sur 1 | — | 48,0 / 52,0 | 10,0 Mo |" in tableau
    assert "| **ONNX Runtime INT8** | 0,990 / 0,980 | 0,600 / 0,250 | 0,400 | 2 sur 2 | 1 sur 1 | 2 sur 3 | 25,0 / 29,0 | 8,0 Mo |" in tableau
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
    assert "remesure les poids PyTorch dans sa propre exécution, sur machine d'imitation : 48,0 ms de médiane." in latence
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
    echecs = bloc(texte, "medias", "echecs")
    # sans téléversement : l'affiche de la vidéo, qui mène au fichier
    assert "[![Échecs réels](docs/medias/echecs.jpg)](docs/medias/echecs.mp4)" in echecs
    assert "Vidéo de 12 s, ralentie 3 fois (5 images/s)" in echecs and "Seuil de décision : 0,45." in echecs
    assert "1. Pièce défectueuse (vis manquante), condition « nominale » : verdict **OK**, score 0,12, **erreur**." in echecs
    assert "Sur tout le test :" in echecs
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
    assert "[Fichier MP4](docs/medias/echecs.mp4)" in "\n".join(televersee)


def test_video_de_presentation_duree_et_chapitres_viennent_de_sa_fiche(tmp_path):
    mesures, _ = mesures_imitation(tmp_path)
    medias = tmp_path / "docs" / "medias"
    medias.mkdir(parents=True)
    # ni vidéo ni fiche : pas de lien cassé, et la légende dit qu'aucune commande du dépôt ne produit cette vidéo
    absente = bloc(remplir(gabarit(), mesures), "medias", "presentation")
    assert "à mesurer" in absente.lower() and "presentation.mp4" not in absente and "montage fait à part" in absente
    # la vidéo sans sa fiche : la durée et les chapitres ne s'inventent pas
    (medias / "presentation.mp4").write_bytes(b"v" * 2_500_000)
    (medias / "presentation.jpg").write_bytes(b"affiche")
    assert "à mesurer" in bloc(remplir(gabarit(), mesures), "medias", "presentation").lower()
    fiche = {"titre": "Présentation d'essai", "duree_s": 354.65, "chapitres": [
        {"horodatage": "0:00", "titre": "Le problème"}, {"horodatage": "4:15", "titre": "Le cycle MLOps"}]}
    (medias / "presentation.json").write_text(json.dumps(fiche))
    texte = bloc(remplir(gabarit(), mesures), "medias", "presentation")
    assert "[![Présentation d'essai](docs/medias/presentation.jpg)](docs/medias/presentation.mp4)" in texte
    assert "*Présentation d'essai.* Vidéo de 5 min 55 s (2,5 Mo), sans son" in texte
    assert "montage fait à part, hors de `reproduire.py`" in texte               # le seul média qu'aucune commande ne refait
    assert "[Fichier MP4](docs/medias/presentation.mp4)" in texte
    assert texte.strip().split("\n")[-1] == "Chapitres : 0:00 Le problème · 4:15 Le cycle MLOps."
    # la fiche donne l'adresse de la vidéo sur YouTube : l'affiche et les chapitres y mènent, le fichier du dépôt reste proposé
    (medias / "presentation.json").write_text(json.dumps({**fiche, "youtube": "https://youtu.be/essai"}))
    texte = bloc(remplir(gabarit(), mesures), "medias", "presentation")
    assert "[![Présentation d'essai](docs/medias/presentation.jpg)](https://youtu.be/essai)" in texte
    assert "*Présentation d'essai.* Vidéo de 5 min 55 s, sans son" in texte
    assert "[sur YouTube](https://youtu.be/essai), où mènent l'affiche et les chapitres" in texte
    assert "([fichier MP4](docs/medias/presentation.mp4), 2,5 Mo)" in texte
    assert "montage fait à part, hors de `reproduire.py`" in texte
    assert texte.strip().split("\n")[-1] == ("Chapitres : [0:00](https://youtu.be/essai?t=0) Le problème · "
                                             "[4:15](https://youtu.be/essai?t=255) Le cycle MLOps.")
    # la fiche sans la vidéo (copie du dépôt sans les vidéos) : pas de lien vers un fichier absent
    (medias / "presentation.mp4").unlink()
    assert "presentation.mp4" not in bloc(remplir(gabarit(), mesures), "medias", "presentation")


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
    direct = bloc(remplir(gabarit(), mesures), "medias", "direct")
    assert "(docs/medias/en_direct.jpg)](docs/medias/en_direct.mp4)" in direct
    assert "lu 2 fois plus lentement qu'il n'a été capté (32 s)" in direct
    assert "2 passages de test, livrés par 3 fils de caméra à 15 images/s (verdicts rendus, dans l'ordre : NOK, OK)" in direct
    assert "latence médiane de bout en bout 42 ms, 2 images écartées par le tampon sur 180" in direct
    assert "2 sur 2 verdicts identiques au calcul hors ligne" in direct
    assert direct.strip().split("\n")[0] in bloc(remplir(gabarit(), mesures), "en_ligne")     # même vidéo dans le bloc détaillé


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


def test_les_pages_publiees_utilisent_tous_les_blocs_et_correspondent_aux_fichiers():
    noms = set()
    for fichier, texte in pages_publiees():
        assert texte.count("<!-- debut:") == texte.count("<!-- fin:") == len(BLOC.findall(texte)), fichier.name
        noms |= {(nom, argument) for _, nom, argument, _, _ in BLOC.findall(texte)}
    assert {nom for nom, _ in noms} == set(BLOCS), set(BLOCS) ^ {nom for nom, _ in noms}
    assert {argument for nom, argument in noms if nom == "medias"} == set(SECTIONS)
    assert {argument for nom, argument in noms if nom == "cycle"} == set(SECTIONS_CYCLE)
    if sans_videos():
        pytest.skip("copie du dépôt sans les vidéos (image Docker) : les blocs de médias ne peuvent pas être comparés")
    mesures = Mesures()
    for fichier, texte in pages_publiees():
        assert remplir(texte, mesures, fichier.parent) == texte, \
            f"{fichier.name} périmé : lancer « python scripts/remplir_readme.py »"


def test_les_fichiers_et_les_ancres_cites_par_les_pages_existent():
    titres = {fichier: {ancre(t) for t in re.findall(r"^#+ (.+)$", texte, flags=re.M)} for fichier, texte in pages_publiees()}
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
                assert fragment in titres[vise], f"{fichier.name} : {cible}"
        # une commande qui nomme son fichier de sortie ne cite pas un fichier présent : scripts et fichiers du dépôt seulement
        for chemin in re.findall(r"`((?:scripts|inspection|tests|notebooks|crochets)/[\w./-]+\.(?:py|ipynb)|crochets/pre-commit"
                                 r"|reproduire\.py|AVIS\.md|LICENSE|requirements(?:-gpu)?\.txt)`", texte):
            assert (RACINE / chemin).exists(), f"{fichier.name} : {chemin}"


def test_le_readme_reste_court_et_dit_ce_que_le_projet_est():
    readme = (RACINE / "README.md").read_text()
    assert len(readme.split("\n")) <= 230, "le README renvoie aux pages de docs/ pour le détail"
    assert "projet personnel d'apprentissage" in readme.lower() and "lié à aucune entreprise" in readme
    assert "Ce n'est pas un produit" in readme
    for page in PAGES[1:]:
        assert f"]({page})" in readme, page
