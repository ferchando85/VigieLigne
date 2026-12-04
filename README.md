# VigieLigne : inspection vidéo multi-caméra de pièces sur convoyeur

**Trois caméras regardent une pièce passer sur un convoyeur. VigieLigne la détecte, la suit d'une image à l'autre, cherche ses défauts sur un gros plan, puis rend un seul verdict par pièce : OK, NOK ou « non concluant ».**

<!-- debut:medias vedette -->
[![Démonstration : trois caméras, un verdict par pièce](docs/medias/demonstration.jpg)](docs/medias/demonstration.mp4)

*Démonstration : trois caméras, un verdict par pièce.* Vidéo de 25 s, ralentie 3 fois (5 images/s), avec un arrêt sur image quand un défaut dépasse le seuil, puis sur le verdict. Seuil de décision : 0,43. [Fichier MP4](docs/medias/demonstration.mp4)

1. Pièce défectueuse (vis manquante), condition « nominale » : verdict **NOK**, score 0,81, correct.
2. Pièce conforme, condition « nominale » : verdict **OK**, score 0,02, correct.
<!-- fin:medias -->

> **Projet personnel d'apprentissage.** VigieLigne a été réalisé pour mettre en pratique une formation en ligne sur le MLOps et le déploiement de modèles d'apprentissage automatique : mener un modèle de vision des données jusqu'à l'inférence en temps réel, avec des mesures honnêtes et une chaîne reproductible. Il repose sur le jeu de données ouvert [ConveyorAD](https://huggingface.co/datasets/ALeclerc/ConveyorAD) et sur des outils à code ouvert. Ce n'est pas un produit, et il n'est lié à aucune entreprise.

**Règle du dépôt : aucun chiffre mesuré n'est écrit à la main.** Les tableaux et les légendes des vidéos sont générés par `scripts/remplir_readme.py` à partir des fichiers de `resultats/`, eux-mêmes produits par une commande du dépôt. Ce qui n'a pas été mesuré est écrit « à mesurer ».

## Ce que le projet met en pratique

- **Données.** Découpage par pièce physique, test réservé à la mesure, révision figée du jeu de données.
- **Modèles.** Deux détecteurs YOLO26n en cascade (la pièce, puis le défaut sur un gros plan pris dans l'image native) et un suiveur IoU écrit pour le projet.
- **Décision.** Un verdict par pièce, la fusion de trois caméras, et un état « non concluant » quand le système n'a pas assez vu la pièce.
- **Évaluation.** Mesures par pièce avec intervalles de confiance, ablations, comparaison de suiveurs, validation croisée, échecs montrés tels quels.
- **Temps réel.** Trois flux traités en direct avec un tampon borné, un journal SQLite, une file de révision et un poste d'inspection dans le navigateur.
- **Déploiement.** Export ONNX et TensorRT, quantification FP16 et INT8 avec une calibration qui ne lit que l'entraînement, latence mesurée.
- **Reproductibilité.** Une commande refait tout; dépendances figées, tests automatisés, intégration continue, image Docker, recherche de secrets avant chaque commit.

## En bref

<!-- debut:resume -->
| Mesure | Résultat |
| --- | --- |
| Jeu de test | 25 passages (20 pièces défectueuses, 5 conformes), 75 vues, 2 422 images |
| Pièces défectueuses interceptées | **14 sur 20** : 14 sur 14 pour les types de défaut vus à l'entraînement, 0 sur 6 pour le type jamais vu (marque d'encre) |
| Pièces conformes acceptées | **4 sur 5** |
| Suivi | pièce retrouvée dans 75 sur 75 vues, 0 identifiant en trop |
| Inspection en direct, 3 caméras à 15 images/s, sur Apple M4 Pro (GPU Apple, MPS) | 2 422 images inspectées sur 2 422 livrées, latence médiane de bout en bout 45 ms; 25 sur 25 verdicts identiques au calcul hors ligne |
| Latence médiane de la chaîne par image, sur Tesla T4 | PyTorch 32,0 ms (même exécution que TensorRT); TensorRT FP32 25,4 ms, FP16 19,3 ms, INT8 18,8 ms (budget temps réel : 22,2 ms); mêmes verdicts que PyTorch dans les trois précisions |
<!-- fin:resume -->

Toutes les mesures, avec leurs intervalles de confiance : [docs/resultats.md](docs/resultats.md).

## Comment ça marche

```mermaid
flowchart LR
    C0["Caméra 0"] --> E1
    C1["Caméra 1"] --> E1
    C2["Caméra 2"] --> E1
    E1["Étape 1 : YOLO26n, 640 px<br/>où est la pièce ?"] --> S["Suiveur IoU maison<br/>une piste par pièce et par caméra"]
    S --> R["Recadrage carré × 1,25<br/>pris dans l'image native"]
    R --> E2["Étape 2 : YOLO26n, 640 px<br/>défaut typé + confiance"]
    E2 --> V["Score de la vue<br/>moyenne des 3 images les plus suspectes"]
    V --> F{"Fusion des 3 caméras<br/>maximum des scores"}
    F -- "score ≥ seuil" --> NOK["NOK"]
    F -- "score < seuil et 3 vues concluantes" --> OK["OK"]
    F -- "une caméra n'a pas assez vu la pièce" --> NC["NON CONCLUANT<br/>contrôle manuel"]
```

L'étape 2 travaille sur un gros plan découpé dans l'image native, parce que le défaut ne ferait que quelques pixels sur l'image réduite. Le seuil est choisi sur la validation seulement, puis appliqué tel quel au test. La même chaîne tourne hors ligne, pour mesurer chaque maillon, et en direct sur trois flux. Le détail, étape par étape : [docs/fonctionnement.md](docs/fonctionnement.md).

## Voir le système fonctionner

Les vidéos courtes sont ralenties et s'arrêtent sur image quand un défaut dépasse le seuil, puis sur le verdict. Un enregistrement n'apparaît que dans une seule d'entre elles. Le test ne compte que quelques pièces défectueuses : la même pièce peut donc revenir d'une vidéo à l'autre, filmée dans d'autres conditions. La légende des cadres et des couleurs est dans [docs/fonctionnement.md](docs/fonctionnement.md#comment-lire-les-vidéos).

### Les autres types de défaut, en gros plan

<!-- debut:medias types -->
[![Les autres types de défaut, en gros plan](docs/medias/types_de_defaut.jpg)](docs/medias/types_de_defaut.mp4)

*Les autres types de défaut, en gros plan.* Vidéo de 21 s, ralentie 3 fois (5 images/s), avec un arrêt sur image quand un défaut dépasse le seuil, puis sur le verdict. Seuil de décision : 0,43. [Fichier MP4](docs/medias/types_de_defaut.mp4)

1. Pièce défectueuse (fente de borne brisée), condition « nominale » : verdict **NOK**, score 0,74, correct.
2. Pièce défectueuse (marque d'encre), condition « nominale » : verdict **OK**, score 0,03, **erreur**.
<!-- fin:medias -->

### Conditions difficiles

<!-- debut:medias difficiles -->
[![Conditions difficiles](docs/medias/conditions_difficiles.jpg)](docs/medias/conditions_difficiles.mp4)

*Conditions difficiles.* Vidéo de 51 s, ralentie 3 fois (5 images/s), avec un arrêt sur image quand un défaut dépasse le seuil, puis sur le verdict. Seuil de décision : 0,43. [Fichier MP4](docs/medias/conditions_difficiles.mp4)

1. Pièce défectueuse (vis manquante), condition « volet fermé (peu de lumière) » : verdict **NOK**, score 0,82, correct.
2. Pièce défectueuse (fente de borne brisée), condition « volet à moitié fermé » : verdict **NOK**, score 0,77, correct.
3. Pièce conforme, condition « convoyeur 1,55 fois plus rapide » : verdict **OK**, score 0,01, correct.
4. Pièce défectueuse (fente de borne brisée), condition « objets parasites sur le convoyeur » : verdict **NOK**, score 0,76, correct.
<!-- fin:medias -->

### Échecs réels

<!-- debut:medias echecs -->
[![Échecs réels](docs/medias/echecs.jpg)](docs/medias/echecs.mp4)

*Échecs réels.* Vidéo de 24 s, ralentie 3 fois (5 images/s), avec un arrêt sur image quand un défaut dépasse le seuil, puis sur le verdict. Seuil de décision : 0,43. [Fichier MP4](docs/medias/echecs.mp4)

1. Pièce conforme, condition « objets parasites sur le convoyeur » : verdict **NOK**, score 0,59, **erreur**.
2. Pièce défectueuse (marque d'encre), condition « convoyeur 1,55 fois plus rapide » : verdict **OK**, score 0,07, **erreur**.

Sur tout le test : 6 pièces défectueuses acceptées à tort, 1 bonne pièce rejetée à tort, 0 passage non concluant.
<!-- fin:medias -->

### Inspection en direct

<!-- debut:medias direct -->
[![Écran du poste d'inspection pendant une exécution en direct](docs/medias/en_direct.jpg)](docs/medias/en_direct.mp4)

*Inspection en direct : l'écran du poste d'inspection, lu 2 fois plus lentement qu'il n'a été capté (32 s).* La chaîne traite 4 passages de test, livrés par 3 fils de caméra à 15 images/s (verdicts rendus, dans l'ordre : NOK, OK, NOK, OK). Pendant cet enregistrement : latence médiane de bout en bout 42 ms, 0 image écartée par le tampon sur 399, 4 sur 4 verdicts identiques au calcul hors ligne. [Fichier MP4](docs/medias/en_direct.mp4)
<!-- fin:medias -->

### Le test complet

<!-- debut:medias complet -->
**[▶ Vidéo du test complet](docs/medias/test_complet.mp4)** (1 min 31 s, 9,4 Mo, 15 images/s, la cadence réelle des caméras) : les 25 passages de test à la suite, trois caméras côte à côte, verdict de chaque pièce et bilan cumulé.
<!-- fin:medias -->

## Reproduire

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python reproduire.py
```

La dernière commande télécharge les données, entraîne, mesure, fabrique les vidéos et remplit cette page. Les détections brutes sont versionnées : `python reproduire.py --depuis evaluer --jusqua evaluer` recalcule les mesures par pièce sans GPU ni jeu de données, et `docker build -t vigieligne . && docker run --rm vigieligne` fait la même chose sans rien installer. Toutes les commandes : [docs/reproduire.md](docs/reproduire.md).

## Limites

<!-- debut:limites -->
- **Très peu de pièces défectueuses.** ConveyorAD ne contient que 6 pièces physiques défectueuses, dont 3 dans le test (20 passages). Les passages d'une même pièce ne sont pas indépendants : les intervalles de confiance, calculés par passage, sont donc optimistes, et aucun résultat d'ici ne se généralise à une ligne de production.
- **Un type de défaut n'est jamais montré à l'entraînement.** Dans les découpages officiels, « marque d'encre » n'existe que dans le test. Un détecteur supervisé ne peut pas apprendre ce qu'il n'a jamais vu : ici, aucun de ces 6 passages n'est détecté. C'est la limite la plus importante de l'approche, et c'est aussi une question réelle quand un système passe d'une usine à une autre.
- **Le seuil repose sur 4 passages de validation**, dont les pièces défectueuses (1, 4) sont aussi dans l'entraînement (ce sont d'autres passages des mêmes pièces). Le seuil est donc probablement optimiste; une usine le réglerait sur beaucoup plus de pièces.
<!-- fin:limites -->

La liste complète des limites et les prochaines étapes : [docs/resultats.md](docs/resultats.md#limites).

## Documentation

| Page | Contenu |
| --- | --- |
| [docs/fonctionnement.md](docs/fonctionnement.md) | La chaîne étape par étape, l'architecture, les données, l'inspection en direct |
| [docs/resultats.md](docs/resultats.md) | Toutes les mesures : verdicts, suivi, ablations, validation croisée, latence, quantification, limites, provenance des chiffres |
| [docs/reproduire.md](docs/reproduire.md) | Installation, commandes, Docker, notebook TensorRT, organisation du dépôt |
| [AVIS.md](AVIS.md) | Licences du code, des données et des dépendances |

## Licences

- **Code : AGPL-3.0** (voir `LICENSE`), parce qu'il utilise Ultralytics YOLO, distribué sous AGPL-3.0.
- **Jeu de données : ConveyorAD**, par son auteur, sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.fr). Il n'est pas redistribué ici. Les images des vidéos en sont des extraits, modifiés par l'ajout de boîtes, d'étiquettes et de bandeaux.
- Les poids entraînés et les moteurs TensorRT ne sont pas dans le dépôt : ils se régénèrent avec `python reproduire.py`.

Merci à l'auteur de ConveyorAD d'avoir publié un jeu de données industriel multi-caméra avec des découpages par pièce physique.

## Auteur

**Fernando Suárez Arce**
