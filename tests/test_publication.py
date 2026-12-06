"""Ce qui est publié à côté du dépôt : les poids entraînés (une version GitHub) et les pages servies en ligne."""
import hashlib
import json
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
import pytest

from scripts import telecharger_poids
from scripts.remplir_readme import Mesures, _liens_cycle

PUBLIES = json.loads((RACINE / "configs" / "poids_publies.json").read_text())


def test_les_poids_publies_sont_les_cinq_modeles_du_depot_avec_taille_et_empreinte():
    assert set(PUBLIES["fichiers"]) == {"etape1.pt", "etape2_type.pt", "etape2_type_ecourte.pt", "etape2.pt", "direct.pt"}
    assert PUBLIES["adresse"].startswith("https://github.com/") and PUBLIES["adresse"].endswith("/" + PUBLIES["version"])
    for nom, attendu in PUBLIES["fichiers"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", attendu["sha256"]), nom
        assert isinstance(attendu["octets"], int) and attendu["octets"] > 1_000_000 and attendu["role"], nom
    # chaque modèle publié a ses mesures dans le dépôt : le fichier que scripts/entrainer.py écrit à côté des poids
    for nom in PUBLIES["fichiers"]:
        assert (RACINE / "resultats" / PUBLIES["decoupage"] / f"entrainement_{nom[:-3]}.json").exists(), nom


def test_un_fichier_de_poids_n_est_garde_que_s_il_a_l_empreinte_publiee(tmp_path):
    contenu = b"des poids"
    attendu = {"octets": len(contenu), "sha256": hashlib.sha256(contenu).hexdigest()}
    demandes = []

    def faux_telechargement(octets):
        def telecharger(adresse, cible):
            demandes.append(adresse)
            Path(cible).write_bytes(octets)
        return telecharger

    etat = telecharger_poids.recuperer("etape1.pt", attendu, tmp_path, "https://exemple.test/v1",
                                       telecharger=faux_telechargement(contenu))
    assert etat == "téléchargé" and (tmp_path / "etape1.pt").read_bytes() == contenu
    assert demandes == ["https://exemple.test/v1/etape1.pt"]
    # déjà là, avec la bonne empreinte : rien n'est téléchargé de nouveau
    assert telecharger_poids.recuperer("etape1.pt", attendu, tmp_path, "https://exemple.test/v1",
                                       telecharger=faux_telechargement(b"autre chose")) == "présent"
    assert len(demandes) == 1
    # un téléchargement qui n'a pas l'empreinte publiée est retiré, et rien ne reste à sa place
    with pytest.raises(ValueError, match="empreinte"):
        telecharger_poids.recuperer("etape2.pt", attendu, tmp_path, "https://exemple.test/v1",
                                    telecharger=faux_telechargement(b"fichier corrompu"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["etape1.pt"]
    # des poids entraînés sur place ne sont pas écrasés sans le demander
    (tmp_path / "direct.pt").write_bytes(b"poids entraines sur place")
    with pytest.raises(ValueError, match="--remplacer"):
        telecharger_poids.recuperer("direct.pt", attendu, tmp_path, "https://exemple.test/v1",
                                    telecharger=faux_telechargement(contenu))
    assert (tmp_path / "direct.pt").read_bytes() == b"poids entraines sur place"
    assert telecharger_poids.recuperer("direct.pt", attendu, tmp_path, "https://exemple.test/v1", remplacer=True,
                                       telecharger=faux_telechargement(contenu)) == "téléchargé"
    assert (tmp_path / "direct.pt").read_bytes() == contenu


def test_le_tableau_de_bord_mene_a_sa_page_en_ligne_quand_le_site_est_note(tmp_path):
    medias = tmp_path / "docs" / "medias"
    (medias / "cycle").mkdir(parents=True)
    (medias / "cycle" / "tableau_de_bord.html").write_text("<html></html>")
    m = Mesures(resultats=tmp_path / "resultats", medias=medias, racine=tmp_path)
    assert _liens_cycle(m, video=False) == [
        "[tableau de bord HTML](docs/medias/cycle/tableau_de_bord.html) (un seul fichier, sans appel réseau : à ouvrir "
        "dans un navigateur depuis une copie du dépôt, GitHub n'en montre que le code)"]
    (medias / "publication.json").write_text(json.dumps({"site": "https://exemple.test/depot/"}))
    assert _liens_cycle(m, video=False) == [
        "[tableau de bord en ligne](https://exemple.test/depot/medias/cycle/tableau_de_bord.html) (un seul "
        "[fichier HTML](docs/medias/cycle/tableau_de_bord.html), sans appel réseau)"]


def test_le_site_en_ligne_sert_le_dossier_docs_tel_quel():
    site = json.loads((RACINE / "docs" / "medias" / "publication.json").read_text())["site"]
    assert site.startswith("https://") and site.endswith("/")
    # sans ce fichier, GitHub Pages passerait docs/ par Jekyll au lieu de servir les fichiers tels quels
    assert (RACINE / "docs" / ".nojekyll").exists()
    accueil = (RACINE / "docs" / "index.html").read_text()
    assert 'href="medias/cycle/tableau_de_bord.html"' in accueil and "http-equiv" in accueil
    assert (RACINE / "docs" / "medias" / "cycle" / "tableau_de_bord.html").exists()
