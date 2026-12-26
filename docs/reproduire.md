# VigieLigne : reproduire les mesures

[← README](../README.md) · [Fonctionnement](fonctionnement.md) · [Résultats](resultats.md) · [Cycle MLOps](cycle_mlops.md) · [Branche d'anomalies](branche_anomalies.md) · [Amélioration continue](amelioration_continue.md) · **Reproduire**

1. [Installation](#installation)
2. [Une seule commande](#une-seule-commande)
3. [Avec les poids publiés](#avec-les-poids-publies)
4. [Avec Docker](#avec-docker)
5. [TensorRT sur un GPU T4 gratuit](#tensorrt-sur-un-gpu-t4-gratuit)
6. [Variables d'environnement](#variables-denvironnement)
7. [Afficher les vidéos avec un lecteur dans GitHub](#afficher-les-videos-avec-un-lecteur-dans-github)
8. [Organisation du dépôt](#organisation-du-depot)

## Installation

Prérequis : Python 3.12, environ 6,5 Go de disque pour le jeu de données (environ 5 Go à télécharger) et ses conversions. Un GPU accélère l'entraînement (NVIDIA ou Apple); les mesures TensorRT exigent un GPU NVIDIA.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

## Une seule commande

`reproduire.py` refait la chaîne publiée, des données jusqu'aux tableaux du README et des pages de `docs/` :

```bash
python reproduire.py
```

Se font à part : TensorRT sans GPU NVIDIA (section [TensorRT sur un GPU T4 gratuit](#tensorrt-sur-un-gpu-t4-gratuit)), la validation croisée et les ablations avec entraînement (`--plis`, `--ablations`), le second scénario du cycle MLOps, qui entraîne deux fois la chaîne ([Reproduire et consulter](cycle_mlops.md#reproduire-et-consulter)), la branche d'anomalies, une expérience faite à part ([Exécution et reproduction](branche_anomalies.md#execution-et-reproduction)), sa seconde expérience (Dinomaly), dont l'apprentissage dure des heures, la mesure avec Core ML, qui demande un Mac à puce Apple et un environnement à part (`requirements-coreml.txt`), et la vidéo de présentation, un montage.

| Commande | Ce qu'elle fait |
| --- | --- |
| `python reproduire.py` | Télécharge, convertit, entraîne les deux étapes, infère, évalue, mesure la latence image par image puis en direct, mesure la quantification, fabrique les vidéos, rejoue le cycle MLOps, puis remplit le README et les pages de `docs/` |
| `python reproduire.py --plis` | Ajoute les 4 plis officiels (8 entraînements courts de plus) |
| `python reproduire.py --ablations` | Ajoute les 2 variantes qui demandent un entraînement (étape 2 à une classe, détecteur direct) |
| `python reproduire.py --depuis evaluer --jusqua evaluer` | Recalcule les mesures par pièce et rejoue le traitement en ligne à partir des détections brutes versionnées, sans GPU ni jeu de données |
| `python reproduire.py --depuis medias` | Refait les vidéos, leurs animations, les images d'étape, les graphiques, le README et les pages de `docs/` (il faut le jeu de données et les poids : l'écran du poste d'inspection est enregistré pendant une exécution en direct) |
| `python reproduire.py --depuis cycle` | Rejoue le [cycle MLOps](cycle_mlops.md) de laboratoire à partir des détections brutes versionnées, retrace son graphique, son animation et son tableau de bord, rejoue aussi le second scénario et retrace son graphique, puis remplit les pages, sans GPU ni jeu de données |
| `python reproduire.py --simuler` | Affiche les commandes sans rien lancer |
| `python scripts/inspecter_en_direct.py --afficher` | Lance l'inspection en direct sur les passages de test et ouvre le poste d'inspection sur `http://127.0.0.1:8765` (il faut le jeu de données et les poids) |
| `python scripts/inspecter_en_direct.py --rejouer` | Rejoue le traitement en ligne sans modèle, à partir des détections brutes versionnées |
| `python scripts/banc_onnxruntime.py` | Exporte les deux étapes en ONNX (FP32, FP16, INT8), puis mesure justesse et latence de chaque précision sur le processeur (machine au repos, jeu de données et poids requis) |
| `python scripts/banc_coreml.py` | Exporte les deux étapes en Core ML (FP32, FP16 et poids sur 8 bits), puis mesure justesse et latence de chaque variante selon le protocole de `configs/latence_coreml.toml` (Mac à puce Apple au repos, environnement de `requirements-coreml.txt`, jeu de données et poids requis) |
| `python scripts/banc_coreml_repete.py relire` | Relit les répétitions de la latence avec Core ML (étape 10 du [journal](amelioration_continue.md), protocole de `configs/latence_coreml_repetee.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. Les sous-commandes `exporter`, `ordinaire` et `dedie` font la mesure, sur un Mac à puce Apple |
| `python scripts/banc_flux.py relire` | Relit la latence de la livraison de l'image au résultat, les trois caméras ensemble (étape 11 du [journal](amelioration_continue.md), protocole de `configs/latence_flux.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. La sous-commande `mesurer` fait la mesure, sur un Mac à puce Apple, avec les modèles de l'étape 10 |
| `python scripts/banc_pixels.py relire` | Relit la chaîne avec moins de pixels (étape 12 du [journal](amelioration_continue.md), protocole de `configs/moins_de_pixels.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. Les sous-commandes `exporter` et `mesurer` font la mesure, sur un Mac à puce Apple, avec les modèles de l'étape 10 et les deux étapes exportées à 480 px et à 320 px |
| `python scripts/banc_pixels_plis.py relire` | Relit la chaîne à 320 px dans les plis (étape 13 du [journal](amelioration_continue.md), protocole de `configs/moins_de_pixels_plis.toml`) : refait chaque verdict à partir des détections brutes publiées et vérifie que le rapport s'y retrouve, sans Core ML ni jeu de données. Les sous-commandes `exporter` et `mesurer` font la mesure, sur un Mac à puce Apple, avec les poids des plis, qui ne sont pas publiés |
| `python scripts/banc_pixels_reentraine.py relire` | Relit le détecteur de défauts réentraîné à 320 px (étape 14 du [journal](amelioration_continue.md), protocole de `configs/moins_de_pixels_reentraine.toml`) : refait chaque verdict à partir des détections brutes publiées et vérifie que le rapport s'y retrouve, sans Core ML ni jeu de données. La sous-commande `entrainer` réentraîne l'étape 2 de chaque découpage à 320 px, avec le jeu de données; `exporter` et `mesurer` font la mesure, sur un Mac à puce Apple, avec les poids des plis et les poids réentraînés, qui ne sont pas publiés |
| `python scripts/banc_un_seul_appel.py relire` | Relit les trois images d'un instant en un seul appel (étape 15 du [journal](amelioration_continue.md), protocole de `configs/un_seul_appel.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. La sous-commande `mesurer` fait la mesure, sur un Mac à puce Apple, avec les modèles de l'étape 10 : rien n'est exporté |
| `python scripts/banc_lot_exporte.py relire` | Relit les modèles exportés pour un lot de trois images (étape 16 du [journal](amelioration_continue.md), protocole de `configs/lot_exporte.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. Sur un Mac à puce Apple, la sous-commande `exporter` refait une fois les deux modèles de la chaîne pour une entrée de trois images, à partir des poids publiés, et `mesurer` fait la mesure |
| `python scripts/banc_copies_du_moteur.py relire` | Relit la mesure avec une copie du moteur par caméra (étape 17 du [journal](amelioration_continue.md), protocole de `configs/copies_du_moteur.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. La sous-commande `mesurer` fait la mesure, sur un Mac à puce Apple, avec les modèles de l'étape 10 : rien n'est exporté |
| `python scripts/banc_copies_a_320.py relire` | Relit la mesure avec une copie du moteur par caméra et l'étape 1 à 320 px (étape 18 du [journal](amelioration_continue.md), protocole de `configs/copies_a_320.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. La sous-commande `mesurer` fait la mesure, sur un Mac à puce Apple, avec le modèle de l'étape 1 exporté à l'étape 12 et celui de l'étape 2 de l'étape 10 : rien n'est exporté |
| `python scripts/banc_parts_du_calcul.py relire` | Relit la mesure du calcul part par part avec une copie du moteur par caméra (étape 19 du [journal](amelioration_continue.md), protocole de `configs/parts_du_calcul.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. La sous-commande `mesurer` fait la mesure, sur un Mac à puce Apple, avec les modèles de l'étape 18 : rien n'est exporté |
| `python scripts/banc_recadrage_fils.py relire` | Relit la mesure du recadrage calculé sur plusieurs fils, avec une copie du moteur par caméra (étape 20 du [journal](amelioration_continue.md), protocole de `configs/recadrage_fils.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. La sous-commande `mesurer` fait la mesure, sur un Mac à puce Apple, avec les modèles de l'étape 18 : rien n'est exporté |
| `python scripts/banc_traitement_plis.py relire` | Relit la mesure du traitement proposé dans les 4 plis officiels, face à la chaîne publiée (étape 21 du [journal](amelioration_continue.md), protocole de `configs/traitement_dans_les_plis.toml`) : vérifie que chaque chiffre des rapports se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. La sous-commande `mesurer` fait la mesure, sur un Mac à puce Apple, avec les modèles des plis exportés à l'étape 13, qui ne sont pas publiés : rien n'est exporté |
| `python scripts/banc_traitement_adopte.py relire` | Relit la mesure de l'adoption du traitement, face au point de départ et à la chaîne publiée avec Core ML (étape 22 du [journal](amelioration_continue.md), protocole de `configs/traitement_adopte.toml`) : vérifie que chaque chiffre des rapports et du contrôle de la commande se recalcule à partir du détail publié, puis refait la synthèse, sans Core ML ni jeu de données. La sous-commande `mesurer` fait la mesure, sur un Mac à puce Apple, avec les modèles des étapes 10 et 12 : rien n'est exporté. Elle lance ensuite, une fois, `python scripts/inspecter_en_direct.py --copie-par-camera` : l'inspection en direct avec le traitement |
| `python scripts/cycle_mlops.py --sans-prefect --sans-mlflow` | Rejoue le scénario du cycle MLOps en simple boucle Python, sans orchestrateur ni base MLflow |
| `python scripts/cycle_mlops.py --scenario reentrainement --entrainer` | Joue le second scénario du cycle MLOps : un nouveau défaut arrive, et le cycle réentraîne s'il ouvre une demande (il faut le jeu de données, et le modèle de départ déjà entraîné) |
| `python scripts/branche_anomalies.py` | Mesure la [branche d'anomalies](branche_anomalies.md), une expérience à part : le découpage de base, les 4 plis, puis la conclusion (il faut le jeu de données et l'étape 1 de chaque découpage) |
| `python scripts/branche_anomalies.py --conclure` | Relit les mesures de la branche d'anomalies et réécrit sa conclusion, sans GPU ni jeu de données |
| `python scripts/branche_anomalies_dinomaly.py` | Mesure la seconde expérience de la branche d'anomalies (Dinomaly, étape 6 du [journal](amelioration_continue.md)) selon le protocole de `configs/branche_anomalies_dinomaly.toml` : le découpage principal, puis les plis s'ils peuvent encore changer la lecture. Un modèle par caméra, dont l'apprentissage dure des heures; `--essai 20` vérifie d'abord que tout tourne |
| `python scripts/remplir_readme.py --verifier` | Vérifie que le README et les pages de `docs/` correspondent aux fichiers de mesures |

<a id="avec-les-poids-publies" name="avec-les-poids-publies"></a>

## Avec les poids publiés

Pour ne pas entraîner : les fichiers de poids des mesures de ce dépôt sont joints à deux versions du dépôt sur GitHub. `scripts/telecharger_poids.py` les place dans `poids/<découpage>/` et vérifie la taille et l'empreinte SHA-256 de chacun, notées dans `configs/poids_publies.json`; un fichier qui n'a pas l'empreinte publiée est refusé. Une version publiée ne change plus : d'autres poids forment une nouvelle version, et les empreintes déjà publiées restent valables.

| Version | Ce qu'elle contient | Où vont ses fichiers |
| --- | --- | --- |
| [`poids-v1`](https://github.com/ferchando85/VigieLigne/releases/tag/poids-v1) | La chaîne publiée, le challenger du cycle MLOps et les ablations | `poids/supervised_all/` |
| [`poids-v2`](https://github.com/ferchando85/VigieLigne/releases/tag/poids-v2) | Le second scénario du [cycle MLOps](cycle_mlops.md) : le modèle de départ et la version réentraînée par le cycle | `poids/etapes_depart/` et `poids/etapes_reentrainement/` |

```bash
python reproduire.py --jusqua convertir     # le jeu de données et ses conversions
python scripts/telecharger_poids.py         # les poids publiés, empreintes vérifiées
python reproduire.py --depuis inferer       # la suite, sans entraînement
```

Sans option, le script récupère les deux versions; `--version poids-v1` ou `--version poids-v2` n'en récupère qu'une. Pour voir seulement l'inspection en direct, le jeu de données et les poids suffisent : `python scripts/telecharger_conveyorad.py`, `python scripts/telecharger_poids.py --version poids-v1`, puis `python scripts/inspecter_en_direct.py --afficher`.

**`poids-v1`**

| Fichier | Modèle |
| --- | --- |
| `etape1.pt` | Étape 1 de la chaîne publiée : la pièce |
| `etape2_type.pt` | Étape 2 de la chaîne publiée : le défaut et son type |
| `etape2_type_ecourte.pt` | Étape 2 écourtée : la version 2 du [cycle MLOps](cycle_mlops.md), refusée par la porte de qualité |
| `etape2.pt` | Ablation : étape 2 à une classe (`--ablations`) |
| `direct.pt` | Ablation : un seul détecteur sur l'image complète (`--ablations`) |

**`poids-v2`**

| Fichier | Modèle | Place |
| --- | --- | --- |
| `depart_etape1.pt` | Modèle de départ du second scénario, entraîné sans aucun passage des pièces à vis manquante : étape 1, la pièce | `poids/etapes_depart/etape1.pt` |
| `depart_etape2_type.pt` | Modèle de départ : étape 2, le défaut et son type | `poids/etapes_depart/etape2_type.pt` |
| `reentrainee_etape1.pt` | Version réentraînée à la demande du cycle, puis promue par la porte de qualité : étape 1, la pièce | `poids/etapes_reentrainement/etape1.pt` |
| `reentrainee_etape2_type.pt` | Version réentraînée à la demande du cycle : étape 2, le défaut et son type | `poids/etapes_reentrainement/etape2_type.pt` |

Avec `poids-v2`, les détections du second scénario se refont sans ses deux entraînements; il faut le jeu de données :

```bash
python scripts/telecharger_conveyorad.py                                       # le jeu de données
python scripts/telecharger_poids.py --version poids-v2                         # les deux versions du second scénario
python scripts/inferer_derive.py --scenario reentrainement --version depart    # le modèle de départ sur le flux
python scripts/inferer_derive.py --scenario reentrainement --version reentrainee --revalider depart   # la version réentraînée
python scripts/cycle_mlops.py --scenario reentrainement                        # le scénario, rejoué avec ces détections
```

Les deux commandes d'inférence réécrivent les détections versionnées du second scénario, avec les temps de la machine qui les refait : la porte de qualité, qui contrôle aussi la latence, juge alors avec ces temps-là. La version réentraînée n'est pas un modèle amélioré par rapport à `poids-v1` : c'est la même recette, relancée par le cycle une fois le nouveau défaut arrivé et étiqueté, et elle redonne les poids de la chaîne publiée. Comparés tenseur par tenseur, `reentrainee_etape1.pt` et `reentrainee_etape2_type.pt` n'ont aucun écart avec `etape1.pt` et `etape2_type.pt` de `poids-v1`. Les poids que `poids-v2` apporte en plus sont ceux du modèle de départ; ce qu'elle permet de vérifier, c'est l'écart entre ce modèle et la version réentraînée, mesuré dans la [page du cycle MLOps](cycle_mlops.md#le-second-scenario-la-demande-suivie-deffet).

Tous ces fichiers sont des copies écrites par `scripts/preparer_poids.py` : mêmes tenseurs que les poids des mesures, sans les chemins de la machine d'entraînement. Avant la publication de `poids-v1`, les mesures de validation et de test de chaque modèle, les détections brutes de la chaîne et les verdicts par pièce ont été refaits avec ces copies, sur la machine des mesures : aucun écart avec les fichiers de `resultats/`. Avant celle de `poids-v2`, chaque copie a été comparée à l'original tenseur par tenseur, puis les détections du second scénario ont été refaites avec les copies, sur la machine des mesures : aucun écart avec les détections versionnées.

## Avec Docker

Sans rien installer : l'image lance les tests pendant sa construction, puis recalcule les mesures par pièce à partir des détections brutes versionnées.

```bash
docker build -t vigieligne .
docker run --rm vigieligne
```

## TensorRT sur un GPU T4 gratuit

Le notebook `notebooks/vigieligne_kaggle_t4.ipynb` récupère le dépôt, réutilise les poids fournis ou entraîne, exporte en FP32, FP16 et INT8, mesure la latence et la justesse de chaque précision, puis écrit `resultats/supervised_all/tensorrt.json`. C'est ainsi que les mesures TensorRT de ce dépôt ont été produites. Pour lui fournir les poids déjà entraînés, `python scripts/preparer_poids.py --sortie poids_a_partager` en écrit une copie sans chemin personnel : Ultralytics note dans chaque fichier `.pt` le chemin absolu des données d'entraînement.

## Variables d'environnement

Deux variables facultatives : `VIGIELIGNE_TRAVAIL` déplace ce qui est lourd (jeu de données, conversions, entraînements, poids, poids ImageNet de la branche d'anomalies) vers un autre disque; `VIGIELIGNE_RESULTATS` écrit les mesures ailleurs que dans `resultats/`, pour un essai qu'on ne veut pas mêler aux mesures publiées.

<a id="afficher-les-videos-avec-un-lecteur-dans-github" name="afficher-les-videos-avec-un-lecteur-dans-github"></a>

## Afficher les vidéos avec un lecteur dans GitHub

GitHub n'affiche un lecteur (pause, barre de défilement) dans une page que pour une vidéo téléversée par son éditeur web. Une vidéo versionnée dans le dépôt, elle, s'ouvre sur sa propre page. Par défaut, chaque vidéo courte est donc montrée par son animation WebP, qui joue seule, suivie d'un lien vers le fichier MP4; sans animation, par son affiche, qui mène au fichier. Pour obtenir le lecteur dans la page, à la place de l'animation :

1. Sur GitHub, ouvrir l'éditeur d'un fichier Markdown et y glisser le fichier MP4 : GitHub le téléverse et insère son adresse (`https://github.com/user-attachments/assets/…`). Il n'est pas nécessaire d'enregistrer cette modification.
2. Noter l'adresse dans `docs/medias/televersements.json`, sous le nom du fichier : `{"demonstration.mp4": "https://github.com/user-attachments/assets/…"}`.
3. Relancer `python scripts/remplir_readme.py` : la page contient alors l'adresse seule sur sa ligne, et GitHub y affiche le lecteur.

Les vidéos courtes sont encodées sous la taille maximale que GitHub accepte pour un compte gratuit.

La vidéo de présentation, en tête du README, et les films des étapes du journal (`docs/medias/journal/*.mp4`) sont les seuls médias que `python reproduire.py --depuis medias` ne refait pas : ce sont des montages faits à part, à partir des vidéos de `docs/medias/`, des fichiers de `resultats/` et d'images du jeu de données. Les figures des étapes, elles, se retracent (`python scripts/tracer_journal.py`), et l'animation de chaque film se tire de son fichier (`python scripts/tracer_journal.py --films`). Son titre et son adresse sur YouTube sont notés dans `docs/medias/presentation.json`, que le README relit : l'affiche y mène à la vidéo sur YouTube, et le fichier reste dans le dépôt.

<a id="organisation-du-depot" name="organisation-du-depot"></a>

## Organisation du dépôt

```
reproduire.py                 la commande unique
inspection/                   la bibliothèque
  conveyorad.py                 lecture du jeu de données et des découpages
  recadrage.py                  gros plan carré autour de la pièce
  chaine.py                     étape 1 → recadrage → étape 2, puis analyse d'une vue
  suiveur.py                    suiveur IoU maison (et sa variante avec prédiction du mouvement)
  suiveurs_externes.py          ByteTrack, pour la comparaison
  passage.py                    score d'une vue, fusion des caméras, verdict, choix du seuil
  evaluation.py, metriques.py   mesures par pièce, par vue, par image, suivi
  en_ligne.py                   traitement en direct : tampon borné, arrêt de ligne, verdict à la sortie de la pièce
  quantification.py             banc de quantification (FP32, FP16, INT8) commun à ONNX Runtime, à TensorRT et à Core ML
  journal.py                    journal SQLite des pièces, file de révision, étiquettes tardives de l'inspecteur
  affichage.py                  poste d'inspection local (flux annoté, corrections)
  dessin.py, montage.py         rendu des vidéos et de l'écran du poste
  etapes.py                     une image fixe par étape de la chaîne, pour le README
  registre.py                   registre de modèles MLflow local : versions, alias, évènements
  porte.py                      porte de qualité : un challenger contre le champion, sur la même validation
  derive.py, vigilance.py       mesures de dérive (PSI, Kolmogorov-Smirnov, Fisher) et vigilance par fenêtre de pièces
  decision.py                   le Gardien : avis, alerte, retour arrière, demande de réentraînement, hystérésis
  perturbations.py              perturbations synthétiques déclarées et statistiques d'image
  cycle.py                      le cycle MLOps rejoué sur un flux de pièces
  arrivee.py                    second scénario : passages retenus, réservoirs du flux, jeu de réentraînement
  anomalie.py                   branche d'anomalies : PatchCore, écrit pour le projet
  branche_anomalies.py          branche d'anomalies : passages, règles de la chaîne, grille de lecture du protocole
  dinomaly.py                   branche d'anomalies, seconde expérience : Dinomaly, d'après le code de ses auteurs
scripts/                      une étape de la chaîne de mesure par script
scripts/gabarits/             gabarit du tableau de bord du cycle MLOps
configs/decoupages_conveyorad/  découpages officiels de ConveyorAD (Apache-2.0)
configs/decoupages_etapes/    découpages dérivés : des passages d'entraînement retenus, qui arrivent plus tard
configs/cycle_mlops.toml      réglages du cycle MLOps : porte de qualité, vigilance, décision, scénario
configs/cycle_reentrainement.toml  protocole du second scénario (un nouveau défaut arrive), écrit avant tout entraînement
configs/branche_anomalies.toml  protocole de la branche d'anomalies, écrit avant toute mesure
configs/branche_anomalies_dinomaly.toml  protocole de sa seconde expérience (Dinomaly, étape 6 du journal), écrit avant toute mesure
configs/latence_coreml.toml   protocole de la mesure avec Core ML (étape 5 du journal), écrit avant toute mesure
configs/poids_publies.json    poids entraînés publiés à part : versions, place, taille et empreinte de chaque fichier
resultats/                    fichiers de mesures (JSON) : la source de chaque chiffre publié
docs/                         pages détaillées : fonctionnement, résultats, cycle MLOps, branche d'anomalies, reproduire
docs/index.html, .nojekyll    le dossier docs/ est servi tel quel en ligne; l'accueil mène au tableau de bord
docs/medias/                  vidéos, animations, affiches et graphiques générés
docs/medias/presentation.*    vidéo de présentation, son affiche et sa fiche : un montage fait à part
docs/medias/etapes/           une image par étape de la chaîne : la même pièce, maillon après maillon
docs/medias/cycle/            graphique, animation et tableau de bord du cycle MLOps
docs/medias/cycle_reentrainement/  graphique du second scénario du cycle MLOps
docs/medias/journal/          une figure par étape du journal, et les films des étapes : des montages faits à part
notebooks/                    notebook Kaggle T4 pour TensorRT
tests/                        tests automatisés, sans données ni GPU
crochets/pre-commit           recherche de secrets avant chaque commit
crochets/commit-msg           même recherche dans le message du commit
.github/workflows/tests.yml    à chaque poussée : tests, pages fidèles aux mesures, recherche de secrets
```

Tout le code, les commentaires et les noms de variables sont en français. Pour activer les crochets de recherche de secrets après un clonage : `git config core.hooksPath crochets`.
