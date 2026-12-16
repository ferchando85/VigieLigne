# Avis : licences, données et sources

Ce fichier dit ce qui appartient à qui dans ce dépôt, sous quelle licence, et ce qui n'y est volontairement pas.

## Licence du dépôt

Le code de VigieLigne est publié sous **GNU Affero General Public License v3.0** (fichier [`LICENSE`](LICENSE)).
Ce choix est imposé par Ultralytics (YOLO26), elle-même sous AGPL-3.0 : un programme qui l'importe doit être
distribué sous une licence compatible. Auteur du code : Fernando Suárez Arce.

## Jeu de données : ConveyorAD

- Source : <https://huggingface.co/datasets/ALeclerc/ConveyorAD>
- Auteur : Alexandre Leclerc
- Licence des données : [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.fr)
- Révision utilisée pour toutes les mesures : `e2e676dbf5274df035050683fc39f9241fe220d2`

**Le jeu de données n'est pas redistribué dans ce dépôt.** `scripts/telecharger_conveyorad.py` le télécharge depuis sa
source, à la révision figée ci-dessus.

Les images qu'on voit dans les vidéos, leurs affiches et les figures de `docs/medias/` sont des **extraits de ConveyorAD
modifiés** : réduits, recadrés, assemblés en mosaïque, et annotés par VigieLigne (cadres, étiquettes, scores,
verdicts). Ils sont diffusés selon les conditions de la CC BY 4.0, avec la présente attribution. Les annotations
ajoutées sont le résultat de ce dépôt et n'engagent pas l'auteur du jeu de données.

Citation demandée par l'auteur :

```bibtex
@misc{conveyorad2026,
  title  = {ConveyorAD: Multi-View Video Anomaly Detection on a Moving Conveyor Belt},
  author = {Leclerc, Alexandre},
  year   = {2026},
  url    = {https://github.com/AlexLeclerc102/ConveyorAD}
}
```

## Découpages de ConveyorAD

Les fichiers de `configs/decoupages_conveyorad/` viennent du dépôt de code de ConveyorAD
(<https://github.com/AlexLeclerc102/ConveyorAD>), publié sous licence **Apache-2.0**. Ils sont copiés sans
modification de leur contenu; seul le dossier a été renommé. Ils restent sous Apache-2.0, licence compatible avec
l'AGPL-3.0 du dépôt. Comme cette licence le demande, son texte et l'avis de droit d'auteur de ConveyorAD
(« Copyright 2025-2026 Alexandre Leclerc ») accompagnent les fichiers : `configs/decoupages_conveyorad/LICENSE` et
`configs/decoupages_conveyorad/NOTICE`.

Les fichiers de `configs/decoupages_etapes/` sont, eux, des **œuvres modifiées** : ils sont dérivés de
`supervised_all.json` pour le second scénario du cycle MLOps. Des passages d'entraînement et de validation y sont
retenus dans une liste à part; le test n'est pas touché. Ils restent sous Apache-2.0, et
`configs/decoupages_etapes/NOTICE` dit ce qui a été modifié, comme la licence le demande. Ils ne font pas partie
du banc d'essai de ConveyorAD et n'engagent pas son auteur.

## Méthode Dinomaly

`inspection/dinomaly.py` est une **œuvre dérivée** du code que les auteurs de Dinomaly publient
(<https://github.com/guojiajeremy/Dinomaly>, « Copyright 2025 Jia Guo »), distribué sous licence **Apache-2.0**. La
méthode vient de l'article de Guo et al., « Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised
Anomaly Detection » (CVPR 2025). Le fichier ne copie aucun fichier de ce dépôt : il en récrit, pour le projet, le
goulot, le décodeur à attention linéaire, la perte, l'optimiseur, le plan du pas et la carte d'anomalie, avec les
réglages de leur script pour une classe apprise à part. Ce qui change est dit en tête du fichier et dans
`configs/branche_anomalies_dinomaly.toml` : l'encodeur est chargé par timm, ses sorties sont calculées une fois par
image, et la note d'une image ne compte que les points de la pièce. Ce fichier reste sous Apache-2.0, licence
compatible avec l'AGPL-3.0 du dépôt; le texte de cette licence est dans `configs/decoupages_conveyorad/LICENSE`.
Cette expérience n'engage pas les auteurs de la méthode.

## Poids de modèles

Aucun fichier de poids n'est versionné (`*.pt`, `*.onnx`, `*.engine`, `*.mlpackage` sont dans `.gitignore`). Le registre de
modèles du cycle MLOps ne contient pas de poids non plus : il note leur nom et leur empreinte, dans le dossier de
travail.

- Les poids de départ `yolo26n.pt` (préentraînés sur COCO) sont téléchargés par Ultralytics au premier
  entraînement. Ils sont distribués par Ultralytics sous AGPL-3.0.
- La branche d'anomalies, une expérience faite à part ([docs/branche_anomalies.md](docs/branche_anomalies.md)), utilise le réseau
  `wide_resnet50_2` de torchvision avec ses poids `IMAGENET1K_V1`, préentraînés sur ImageNet. torchvision les
  télécharge à la première mesure, dans le dossier de travail (`cache/torch/`, ou le dossier de `TORCH_HOME` si
  cette variable est définie); ils ne sont ni versionnés ni redistribués ici. torchvision précise que ses poids préentraînés peuvent être soumis aux conditions du jeu de
  données qui a servi à les entraîner, et qu'il revient à chacun de vérifier qu'il peut s'en servir pour son
  usage. ImageNet est mis à disposition pour la recherche et l'enseignement non commerciaux.
- La seconde expérience de la branche d'anomalies utilise l'encodeur DINOv2 ViT-B/14 à registres
  (`vit_base_patch14_reg4_dinov2.lvd142m`), publié par Meta sous licence Apache-2.0 et préentraîné sans
  étiquettes sur le jeu LVD-142M. timm le télécharge à la première mesure, dans le dossier de travail
  (`cache/huggingface/`, ou le dossier de `HF_HOME` si cette variable est définie); il n'est ni versionné ni
  redistribué ici. Les décodeurs appris par l'expérience restent dans le dossier de travail.
- Les poids entraînés par ce dépôt se régénèrent avec `python reproduire.py`. Ce sont des dérivés des poids
  ci-dessus et des données ConveyorAD : AGPL-3.0, avec attribution CC BY 4.0 pour les données.
- Ces poids entraînés sont publiés à part, comme fichiers joints à deux versions du dépôt sur GitHub, sous les
  mêmes conditions : `poids-v1` (<https://github.com/ferchando85/VigieLigne/releases/tag/poids-v1>), la chaîne
  publiée, le challenger du cycle MLOps et les ablations; `poids-v2`
  (<https://github.com/ferchando85/VigieLigne/releases/tag/poids-v2>), le modèle de départ et la version
  réentraînée du second scénario du cycle MLOps. `scripts/telecharger_poids.py` les récupère et vérifie leur
  taille et leur empreinte SHA-256, notées dans `configs/poids_publies.json`. Ce sont des copies écrites par
  `scripts/preparer_poids.py` : mêmes tenseurs que les poids des mesures, sans les chemins de la machine
  d'entraînement.

## Dépendances

Versions figées dans [`requirements.txt`](requirements.txt). Les licences ci-dessous sont celles que déclarent les
métadonnées de chaque paquet installé, à la version indiquée.

| Paquet et version | Licence déclarée | Rôle ici |
|---|---|---|
| `ultralytics==8.4.226` | AGPL-3.0 | YOLO26 : entraînement, inférence, export, suiveur ByteTrack |
| `torch==2.15.0` | BSD-3-Clause, avec des composants Apache-2.0, BSD-2-Clause, BSL-1.0, ISC, MIT et Zlib | calcul |
| `torchvision==0.29.2` | BSD (texte BSD-3-Clause) | opérations d'images; réseau gelé de la branche d'anomalies |
| `timm==1.0.31` | Apache-2.0 | encodeur DINOv2 de la seconde expérience de la branche d'anomalies |
| `safetensors==0.8.0` | Apache-2.0 | lecture des poids de cet encodeur |
| `numpy==2.5.5` | BSD-3-Clause (avec composants 0BSD, MIT, Zlib, CC0-1.0) | calcul |
| `opencv-python==5.1.0.95` | Apache-2.0 | lecture et redimensionnement d'images |
| `albumentations==2.0.8` | MIT | augmentations utilisées par Ultralytics |
| `albucore==0.0.24` | MIT | dépendance d'albumentations |
| `lap==0.5.14` | BSD-2-Clause | association des pistes de ByteTrack |
| `huggingface_hub==2.5.0` | Apache-2.0 | téléchargement de ConveyorAD et des poids de l'encodeur DINOv2 |
| `matplotlib==3.11.2` | licence matplotlib (de type PSF) | graphiques |
| `pillow==13.0.0` | MIT-CMU | dessin des annotations, affiches des vidéos |
| `imageio==2.38.2` | BSD-2-Clause | écriture des vidéos |
| `imageio-ffmpeg==0.8.2` | BSD-2-Clause | enveloppe de ffmpeg |
| `onnx==1.23.2` | Apache-2.0 | export des modèles pour le banc de quantification |
| `onnxruntime==1.32.0` | MIT | inférence et quantification INT8 sur le processeur |
| `onnxslim==0.1.99` | MIT | simplification du graphe ONNX à l'export |
| `nbformat==5.11.1` | BSD-3-Clause | fabrication du notebook Kaggle |
| `scipy==1.18.1` | BSD-3-Clause | tests de Kolmogorov-Smirnov et de Fisher de la vigilance |
| `mlflow==3.18.0` | Apache-2.0 | registre de modèles local du cycle MLOps |
| `prefect==3.9.6` | Apache-2.0 | orchestration du cycle MLOps |
| `pytest==9.2.0` | MIT | tests |

Points d'attention :

- **albumentations est figée à 2.0.8**, dernière version sous licence MIT. Le projet qui lui succède
  (AlbumentationsX) est sous double licence AGPL / commerciale : ne pas monter de version sans relire la licence.
- **ffmpeg.** `imageio-ffmpeg` télécharge un exécutable ffmpeg déjà compilé, distribué sous sa propre licence
  (GPL). VigieLigne l'appelle comme programme externe pour encoder les vidéos; il n'est ni copié ni
  modifié dans ce dépôt.
- **Police des annotations.** Les textes des vidéos sont rendus avec DejaVu Sans, livrée avec
  matplotlib sous sa licence libre (dérivée de Bitstream Vera). Aucun fichier de police n'est copié ici.
  Les cartons de la vidéo de présentation (`docs/medias/presentation.mp4`), montée à part, sont rendus avec
  Avenir Next, une police fournie avec macOS : seule son image apparaît dans la vidéo, la police n'est pas distribuée.
- **TensorRT** (GPU NVIDIA seulement, [`requirements-gpu.txt`](requirements-gpu.txt)) : `tensorrt-cu12` est sous
  licence propriétaire NVIDIA. Il est installé sur la machine qui fait la mesure, jamais redistribué ici.
  `onnxruntime-gpu` (MIT), que l'export d'Ultralytics demande sur une machine à GPU, vient du même fichier.
- **Core ML** (Mac à puce Apple seulement, [`requirements-coreml.txt`](requirements-coreml.txt)) : `coremltools`
  (BSD, texte BSD-3-Clause) exporte les modèles et lance leur inférence, et `scikit-learn` (BSD-3-Clause) range les
  poids sur 8 bits. Ils s'installent dans un environnement à part, avec une version plus ancienne de `numpy`
  (BSD-3-Clause) que celle des mesures publiées. Core ML lui-même fait partie de macOS : rien n'en est copié ici.
  Les répétitions de la latence (`scripts/banc_coreml_repete.py`, `scripts/banc_flux.py`, `scripts/banc_pixels.py`)
  relèvent l'état de la machine avec `psutil` (BSD-3-Clause), qu'Ultralytics installe avec elle : la version chargée
  est écrite dans chaque rapport.
- **ONNX Runtime** installe avec lui `protobuf` (BSD-3-Clause), `flatbuffers` (Apache-2.0) et, par `onnx`,
  `ml-dtypes` (Apache-2.0) : toutes des licences permissives.
- **MLflow et Prefect** tournent en local seulement : une base SQLite et un serveur temporaire sur `127.0.0.1`,
  sans compte ni service distant, et leur télémesure est désactivée par le code. Ils installent avec eux de
  nombreux paquets, presque tous sous licence permissive. Trois exceptions relevées dans les métadonnées :
  `orjson` (MPL-2.0, avec Apache-2.0 ou MIT), `pathspec` (MPL-2.0) et `text-unidecode` (Artistic License ou
  GPL). Ils sont installés comme dépendances, jamais copiés ni modifiés dans ce dépôt.

Ces licences sont toutes compatibles avec une distribution du dépôt sous AGPL-3.0. Ce relevé n'est pas un avis
juridique.

## Nature du projet

VigieLigne est un projet personnel d'apprentissage, réalisé pour mettre en pratique une formation en ligne sur le
MLOps et le déploiement de modèles d'apprentissage automatique. Il n'est lié à aucune entreprise, n'utilise que
des données publiques et des outils à code ouvert, et n'est pas un produit : rien ici ne décrit ni n'évalue un
système industriel en service.
