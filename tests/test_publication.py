"""Ce qui est publié à côté du dépôt : les poids entraînés (des versions GitHub) et les pages servies en ligne."""
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
import pytest

from scripts import telecharger_poids
from scripts.remplir_readme import Mesures, _liens_cycle

PUBLIES = json.loads((RACINE / "configs" / "poids_publies.json").read_text())
VERSIONS = PUBLIES["versions"]
# Les empreintes de poids-v1, telles qu'elles sont jointes à la version : une version publiée ne change plus.
EMPREINTES_V1 = {"etape1.pt": "96e6e6d16a70c6205664f311ba3be9b1057faa5090c0e6304a0ea2e369f8e3c4",
                 "etape2_type.pt": "92a935904cf9b6b2b97989785a29bece68c884bc029821dad70153dfd0426889",
                 "etape2_type_ecourte.pt": "826088e75222aaf7ebb77160324ba5e1fc6eb9be0112282aefff4a26000fbc41",
                 "etape2.pt": "dcba9e5907f61029b4cb65b00535521839c4c6c941047882784b5cd9231b9f09",
                 "direct.pt": "0c7b56faec4b8b3ccc04297311e8f1e2af72064928cc5cc2ff5f70dab0abd4ce"}


def test_chaque_version_publiee_note_la_place_la_taille_et_l_empreinte_de_ses_fichiers():
    assert list(VERSIONS) == ["poids-v1", "poids-v2"]
    places = []
    for version, fiche in VERSIONS.items():
        assert fiche["adresse"].startswith("https://github.com/"), version
        assert fiche["adresse"].endswith("/releases/download/" + version) and fiche["contenu"], version
        for nom, attendu in fiche["fichiers"].items():
            assert re.fullmatch(r"[0-9a-f]{64}", attendu["sha256"]) and attendu["sha256"] != "0" * 64, nom
            assert isinstance(attendu["octets"], int) and attendu["octets"] > 1_000_000 and attendu["role"], nom
            # la place du fichier : poids/<découpage>/<modèle>.pt, là où scripts/entrainer.py l'aurait écrit
            decoupage, modele = attendu["vers"].split("/")
            assert nom.endswith(".pt") and modele.endswith(".pt") and ".." not in attendu["vers"], nom
            # chaque modèle publié a ses mesures dans le dépôt : le fichier que scripts/entrainer.py écrit à côté des poids
            assert (RACINE / "resultats" / decoupage / f"entrainement_{modele[:-3]}.json").exists(), nom
            places.append(attendu["vers"])
    assert len(places) == len(set(places)), "deux fichiers publiés iraient à la même place"


def test_poids_v1_reste_tel_qu_il_a_ete_publie():
    fichiers = VERSIONS["poids-v1"]["fichiers"]
    assert {nom: attendu["sha256"] for nom, attendu in fichiers.items()} == EMPREINTES_V1
    assert {nom: attendu["vers"] for nom, attendu in fichiers.items()} == {nom: f"supervised_all/{nom}" for nom in EMPREINTES_V1}


def test_poids_v2_contient_les_deux_versions_du_second_scenario():
    # le protocole du second scénario nomme, pour chaque version, son découpage et ses deux modèles
    decrites = tomllib.loads((RACINE / "configs" / "cycle_reentrainement.toml").read_text())["versions"]
    assert set(decrites) == {"depart", "reentrainee"}
    attendus = {f"{version}_{decrite[etape]}.pt": f"{decrite['decoupage']}/{decrite[etape]}.pt"
                for version, decrite in decrites.items() for etape in ("etape1", "etape2")}
    fichiers = VERSIONS["poids-v2"]["fichiers"]
    assert {nom: attendu["vers"] for nom, attendu in fichiers.items()} == attendus
    assert set(EMPREINTES_V1.values()).isdisjoint(attendu["sha256"] for attendu in fichiers.values())


def test_une_version_se_telecharge_seule_ou_avec_les_autres():
    tous = telecharger_poids.fichiers_publies(PUBLIES)
    assert [(version, nom) for version, nom, _, _ in tous] == [(version, nom) for version, fiche in VERSIONS.items()
                                                               for nom in fiche["fichiers"]]
    seuls = telecharger_poids.fichiers_publies(PUBLIES, "poids-v2")
    assert [nom for _, nom, _, _ in seuls] == list(VERSIONS["poids-v2"]["fichiers"])
    assert {adresse for *_, adresse in seuls} == {VERSIONS["poids-v2"]["adresse"]}
    with pytest.raises(ValueError, match="version inconnue"):
        telecharger_poids.fichiers_publies(PUBLIES, "poids-v0")


def test_les_pages_decrivent_chaque_fichier_publie():
    page = (RACINE / "docs" / "reproduire.md").read_text()
    for version, fiche in VERSIONS.items():
        assert f"releases/tag/{version})" in page, version
        for nom, attendu in fiche["fichiers"].items():
            assert f"| `{nom}` |" in page and f"`poids/{attendu['vers'].split('/')[0]}/`" in page, nom


def test_un_fichier_de_poids_n_est_garde_que_s_il_a_l_empreinte_publiee(tmp_path):
    contenu = b"des poids"
    attendu = {"octets": len(contenu), "sha256": hashlib.sha256(contenu).hexdigest()}
    demandes = []

    def faux_telechargement(octets):
        def telecharger(adresse, cible):
            demandes.append(adresse)
            Path(cible).write_bytes(octets)
        return telecharger

    # le nom du fichier joint à la version et sa place sur le disque sont deux choses : le dossier est créé au besoin
    place = tmp_path / "etapes_depart" / "etape1.pt"
    etat = telecharger_poids.recuperer("depart_etape1.pt", attendu, place, "https://exemple.test/v2",
                                       telecharger=faux_telechargement(contenu))
    assert etat == "téléchargé" and place.read_bytes() == contenu
    assert demandes == ["https://exemple.test/v2/depart_etape1.pt"]
    # déjà là, avec la bonne empreinte : rien n'est téléchargé de nouveau
    assert telecharger_poids.recuperer("depart_etape1.pt", attendu, place, "https://exemple.test/v2",
                                       telecharger=faux_telechargement(b"autre chose")) == "présent"
    assert len(demandes) == 1
    # un téléchargement qui n'a pas l'empreinte publiée est retiré, et rien ne reste à sa place
    with pytest.raises(ValueError, match="empreinte"):
        telecharger_poids.recuperer("etape2.pt", attendu, tmp_path / "etape2.pt", "https://exemple.test/v1",
                                    telecharger=faux_telechargement(b"fichier corrompu"))
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["etape1.pt"]
    # des poids entraînés sur place ne sont pas écrasés sans le demander
    (tmp_path / "direct.pt").write_bytes(b"poids entraines sur place")
    with pytest.raises(ValueError, match="--remplacer"):
        telecharger_poids.recuperer("direct.pt", attendu, tmp_path / "direct.pt", "https://exemple.test/v1",
                                    telecharger=faux_telechargement(contenu))
    assert (tmp_path / "direct.pt").read_bytes() == b"poids entraines sur place"
    assert telecharger_poids.recuperer("direct.pt", attendu, tmp_path / "direct.pt", "https://exemple.test/v1",
                                       remplacer=True, telecharger=faux_telechargement(contenu)) == "téléchargé"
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
