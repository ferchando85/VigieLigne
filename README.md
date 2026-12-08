# VigieLigne : inspection vidéo multi-caméra de pièces sur convoyeur

**VigieLigne inspecte chaque pièce qui passe sur un convoyeur. Trois caméras la filment; le système la repère, la suit d'une image à l'autre, cherche ses défauts sur un gros plan, puis rend un seul verdict par pièce : OK, NOK ou « non concluant ».**

<!-- debut:medias presentation -->
[![Présentation du projet en vidéo](docs/medias/presentation.jpg)](https://youtu.be/K0pbDxGmwhU)
<!-- fin:medias -->

[Ce que fait VigieLigne](#ce-que-fait-vigieligne) · [Comment ça marche](#comment-ca-marche) · [Voir le système fonctionner](#voir-le-systeme-fonctionner) · [Résultats](#resultats) · [Cycle MLOps](#apres-le-deploiement-le-cycle-mlops) · [Essayer](#essayer-le-projet) · [Documentation](#documentation)

## Ce que fait VigieLigne

- **Un verdict par pièce.** Le système ne juge pas des images isolées : il suit la pièce pendant tout son passage et réunit ce que voient les trois caméras. Un verdict NOK dit quel type de défaut a été vu, par quelle caméra et avec quel score.
- **Des défauts petits, vus de près.** Un premier modèle trouve la pièce. Un second cherche le défaut sur un gros plan découpé dans l'image d'origine, là où les détails sont encore nets.
- **Il sait dire qu'il n'a pas assez vu.** Si une caméra n'a pas suivi la pièce assez longtemps, le verdict est « non concluant » et la pièce part au contrôle manuel, au lieu d'être acceptée par défaut.
- **Inspection en direct.** Les trois flux sont traités au fil des images, avec un journal, une file de révision et un poste d'inspection dans le navigateur.
- **Inférence accélérée.** Export ONNX, TensorRT et Core ML, quantification FP16 et INT8, latence mesurée image par image.
- **Suivi du modèle après le déploiement.** Registre de modèles MLflow, porte de qualité, détection de dérive et retour arrière automatique, enchaînés par un flux Prefect et démontrés en laboratoire.
- **Reproductible.** Une commande refait la chaîne publiée, des données à cette page ([Essayer le projet](#essayer-le-projet)).

<a id="comment-ca-marche" name="comment-ca-marche"></a>

## Comment ça marche

| 1. Trouver la pièce | 2. La suivre | 3. Découper un gros plan | 4. Chercher le défaut | 5. Réunir les 3 caméras | 6. Rendre un verdict |
| :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO26n | suiveur IoU | dans l'image d'origine | YOLO26n | le score le plus élevé | OK, NOK ou non concluant |

<!-- debut:etapes piece -->
Les 6 images suivent la même pièce du jeu de test d'un bout à l'autre de la chaîne : une pièce défectueuse (vis manquante), filmée en condition « nominale ». La dernière image y ajoute une pièce conforme. Rien n'y est dessiné à la main : les boîtes, les confiances, les scores et les verdicts sont ceux que le système a calculés.
<!-- fin:etapes -->

### 1. Trouver la pièce

Un premier modèle de détection, YOLO26n, regarde l'image de chaque caméra, réduite à 640 px. Il répond à une seule question : où est la pièce?

<!-- debut:etapes detection -->
![Les trois caméras au même instant : sur chacune, la pièce est encadrée, avec la confiance du premier modèle](docs/medias/etapes/1_detection.jpg)
<!-- fin:etapes -->

### 2. La suivre d'une image à l'autre

Un suiveur relie les détections d'une image à la suivante. La pièce reçoit un identifiant qu'elle garde pendant tout son passage : c'est ce qui permet de la juger.

<!-- debut:etapes suivi -->
![La même caméra au début, au milieu et à la fin du passage : la pièce garde son identifiant, et un trait montre sa trajectoire](docs/medias/etapes/2_suivi.jpg)
<!-- fin:etapes -->

### 3. Découper un gros plan

Autour de la pièce suivie, le système découpe un carré 1,25 fois plus grand qu'elle. Il le prend dans l'image d'origine, en pleine résolution.

<!-- debut:etapes gros_plan -->
![À gauche, l'image entière et le carré découpé autour de la pièce; à droite, ce gros plan, pris dans l'image d'origine](docs/medias/etapes/3_gros_plan.jpg)
<!-- fin:etapes -->

### 4. Chercher le défaut

Un second modèle YOLO26n examine ce gros plan. Il dit quel défaut il voit, où, et avec quelle confiance. Sur l'image réduite du premier modèle, le même défaut ne ferait que quelques pixels : d'où, au départ, les deux modèles en cascade.

<!-- debut:ablations cascade -->
Mesuré ensuite sur le test ([ablations](docs/resultats.md#ce-que-rapporte-chaque-choix-de-conception)) : la cascade, 14 sur 20 pièces défectueuses détectées et 1 sur 5 conforme rejetée à tort; un seul détecteur (« une étape : défaut sur l'image complète à 1280 px »), 14 sur 20 pièces défectueuses détectées et 0 sur 5 conforme rejetée à tort. Sur ce test, la cascade ne fait donc pas mieux par pièce. Elle reste la chaîne publiée : la changer après coup reviendrait à régler le système sur le test.
<!-- fin:ablations -->

<!-- debut:etapes defaut -->
![Le défaut trouvé sur le gros plan, avec son type et sa confiance; le même défaut en pixels d'origine; puis la même zone sur l'image réduite à 640 px](docs/medias/etapes/4_defaut.jpg)
<!-- fin:etapes -->

### 5. Réunir les trois caméras

Chaque caméra donne un score à la pièce : la moyenne de ses 3 images les plus suspectes, pour qu'une seule image douteuse ne suffise pas. Le score de la pièce est le plus élevé des trois : chaque caméra regarde une face différente, et un défaut vu par une seule suffit.

<!-- debut:etapes fusion -->
![Pour chaque caméra, son image la plus parlante et son score; en bas, le score de la pièce, le plus élevé des trois](docs/medias/etapes/5_fusion.jpg)
<!-- fin:etapes -->

### 6. Rendre un verdict

Le score de la pièce est comparé à un seuil, choisi une fois pour toutes sur des pièces de validation. **NOK** si le score atteint le seuil. **OK** s'il reste dessous et que les trois caméras ont assez vu la pièce. Sinon, **non concluant** : la pièce part au contrôle manuel.

<!-- debut:etapes verdict -->
![Une ligne par pièce : l'image la plus parlante de chaque caméra et le verdict rendu, NOK en rouge, OK en vert](docs/medias/etapes/6_verdict.jpg)
<!-- fin:etapes -->

La même chaîne tourne hors ligne, pour mesurer chaque maillon, et en direct sur trois flux. Le détail de chaque étape : [docs/fonctionnement.md](docs/fonctionnement.md).

<a id="voir-le-systeme-fonctionner" name="voir-le-systeme-fonctionner"></a>

## Voir le système fonctionner

Les animations défilent lentement, en boucle. Elles s'arrêtent sur image quand un défaut dépasse le seuil, puis sur le verdict. À l'écran, « étape 1 » désigne le premier modèle et « étape 2 » le second. Légende des cadres et des couleurs : [docs/fonctionnement.md](docs/fonctionnement.md#comment-lire-les-videos).

### Une pièce défectueuse, puis une pièce conforme

<!-- debut:medias vedette -->
![Démonstration : trois caméras, un verdict par pièce](docs/medias/demonstration.webp)

1. Pièce défectueuse (vis manquante), condition « nominale » : verdict **NOK**, score 0,81, correct.
2. Pièce conforme, condition « nominale » : verdict **OK**, score 0,02, correct.

[▶ La même séquence en vidéo, qu'on peut mettre en pause](docs/medias/demonstration.mp4)
<!-- fin:medias -->

### D'autres types de défaut

<!-- debut:medias types -->
![Les autres types de défaut, en gros plan](docs/medias/types_de_defaut.webp)

1. Pièce défectueuse (fente de borne brisée), condition « nominale » : verdict **NOK**, score 0,74, correct.
2. Pièce défectueuse (marque d'encre), condition « nominale » : verdict **OK**, score 0,03, **erreur**.

[▶ La même séquence en vidéo, qu'on peut mettre en pause](docs/medias/types_de_defaut.mp4)
<!-- fin:medias -->

### Conditions difficiles

<!-- debut:medias difficiles -->
![Conditions difficiles](docs/medias/conditions_difficiles.webp)

1. Pièce défectueuse (vis manquante), condition « volet fermé (peu de lumière) » : verdict **NOK**, score 0,82, correct.
2. Pièce défectueuse (fente de borne brisée), condition « volet à moitié fermé » : verdict **NOK**, score 0,77, correct.
3. Pièce conforme, condition « convoyeur 1,55 fois plus rapide » : verdict **OK**, score 0,01, correct.
4. Pièce défectueuse (fente de borne brisée), condition « objets parasites sur le convoyeur » : verdict **NOK**, score 0,76, correct.

[▶ La même séquence en vidéo, qu'on peut mettre en pause](docs/medias/conditions_difficiles.mp4)
<!-- fin:medias -->

### Les erreurs du système

<!-- debut:medias echecs -->
![Échecs réels](docs/medias/echecs.webp)

1. Pièce conforme, condition « objets parasites sur le convoyeur » : verdict **NOK**, score 0,59, **erreur**. La version 2 de la chaîne ([étape 9](docs/amelioration_continue.md#etape-9-la-chaine-version-2)) rend **OK**.
2. Pièce défectueuse (marque d'encre), condition « convoyeur 1,55 fois plus rapide » : verdict **OK**, score 0,07, **erreur**.

Sur tout le test : 6 pièces défectueuses acceptées à tort, 1 bonne pièce rejetée à tort, 0 passage non concluant.

[▶ La même séquence en vidéo, qu'on peut mettre en pause](docs/medias/echecs.mp4)
<!-- fin:medias -->

### Le poste d'inspection, en direct

<!-- debut:medias direct -->
![Écran du poste d'inspection pendant une exécution en direct](docs/medias/en_direct.webp)

Le poste d'inspection pendant une exécution en direct : 4 pièces, 3 caméras à 15 images/s, latence médiane de bout en bout 42 ms, 4 sur 4 verdicts identiques au calcul hors ligne. L'animation défile 3 fois plus lentement que l'écran n'a été capté.

[▶ La même séquence en vidéo, qu'on peut mettre en pause](docs/medias/en_direct.mp4)
<!-- fin:medias -->

### Le test complet

<!-- debut:medias complet -->
**[▶ Vidéo du test complet](docs/medias/test_complet.mp4)** (1 min 31 s, 9,4 Mo, 15 images/s, la cadence réelle des caméras) : les 25 passages de test à la suite, trois caméras côte à côte, verdict de chaque pièce et bilan cumulé.
<!-- fin:medias -->

<a id="resultats" name="resultats"></a>

## Résultats

Mesurés sur le jeu de test, réservé à la mesure : les modèles ne l'ont pas vu à l'entraînement, et le seuil a été choisi sans lui.

<!-- debut:resume -->
| Mesure | Résultat |
| --- | --- |
| Jeu de test | 25 passages (20 pièces défectueuses, 5 conformes), 75 vues, 2 422 images |
| Pièces défectueuses interceptées | **14 sur 20** : 14 sur 14 pour les types de défaut vus à l'entraînement, 0 sur 6 pour le type jamais vu (marque d'encre) |
| Pièces conformes acceptées | **4 sur 5**; **5 sur 5** avec la [version 2 de la chaîne](docs/amelioration_continue.md#etape-9-la-chaine-version-2) |
| Suivi | pièce retrouvée dans 75 sur 75 vues, 0 identifiant en trop |
| Inspection en direct, 3 caméras à 15 images/s, sur Apple M4 Pro (GPU Apple, MPS) | 2 422 images inspectées sur 2 422 livrées, latence médiane de bout en bout 45 ms; 25 sur 25 verdicts identiques au calcul hors ligne |
| Latence médiane de la chaîne par image | Apple M4 Pro : Core ML INT8 (poids 8 bits, calculs FP16) 14,4 ms (PyTorch 19,3 ms), mêmes verdicts; budget de 22,2 ms (3 caméras, 15 images/s) **tenu, 95e centile compris** (19,2 ms). Tesla T4 : TensorRT INT8 18,8 ms (PyTorch 32,0 ms), mêmes verdicts; budget tenu à la médiane, dépassé au 95e centile. |
<!-- fin:resume -->

Toutes les mesures, avec leurs intervalles de confiance : [docs/resultats.md](docs/resultats.md). Leur évolution, étape par étape : [docs/amelioration_continue.md](docs/amelioration_continue.md).

<a id="apres-le-deploiement-le-cycle-mlops" name="apres-le-deploiement-le-cycle-mlops"></a>

## Après le déploiement : le cycle MLOps

Un modèle en service peut se dégrader sans bruit : l'éclairage change, une caméra bouge, une nouvelle version fait moins bien que l'ancienne. VigieLigne le surveille, détecte la dégradation, ne promeut une version que si elle passe une porte de qualité, et revient seul à la version précédente.

C'est un cycle MLOps démontré en laboratoire, avec une dérive simulée sur un jeu de données public. Ce n'est pas une vigilance en production.

| Registre de modèles | Porte de qualité | Vigilance | Gardien |
| :---: | :---: | :---: | :---: |
| MLflow : champion, challenger et version précédente | un challenger est comparé au champion sur les mêmes passages de validation, puis accepté ou refusé, avec le motif | chaque fenêtre de pièces est mesurée, sans étiquette puis avec les étiquettes tardives, et comparée à une référence fixe | avis, alerte, retour arrière automatique ou demande de réentraînement |

Un flux Prefect enchaîne ces étapes. Les seuils sont dans `configs/cycle_mlops.toml`, écrits avant le scénario.

<!-- debut:cycle animation -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/cycle/scenario_sombre.gif">
  <img alt="Le scénario du cycle MLOps, fenêtre par fenêtre" src="docs/medias/cycle/scenario.gif" width="860">
</picture>

*Le scénario du cycle MLOps, fenêtre par fenêtre* (25 fenêtres de 15 pièces, 46 s, en boucle). De haut en bas : les évènements, la version en service, la dérive des images (PSI), la part de verdicts NOK, les pièces défectueuses acceptées et l'état du Gardien.

**[▶ la même animation en vidéo, qu'on peut mettre en pause](docs/medias/cycle/scenario.mp4)** · [tableau de bord en ligne](https://ferchando85.github.io/VigieLigne/medias/cycle/tableau_de_bord.html) (un seul [fichier HTML](docs/medias/cycle/tableau_de_bord.html), sans appel réseau) · [image fixe](docs/medias/cycle/scenario.png)
<!-- fin:cycle -->

Ce que le scénario montre :

<!-- debut:cycle bref -->
- **La dérive des images est repérée sans étiquette**, dès sa première fenêtre (fenêtre 5) : alerte à la fenêtre 6, demande de réentraînement à la fenêtre 7.
- **Une version qui ne passe pas la porte de qualité n'entre pas en service** : la version 2 « écourtée » est refusée avant la fenêtre 16.
- **Une version dégradée est retirée sans intervention** : la version 3 « déréglée », promue à dessein avant la fenêtre 18, est remplacée par la version 1 à la fin de la fenêtre 20.
<!-- fin:cycle -->
<!-- debut:reentrainement readme -->
- **Second scénario : un défaut jamais vu arrive (vis manquante).** Le modèle de départ accepte 27 des 29 pièces qui le portent; le cycle réentraîne, et la version promue en accepte 0 sur 55 ([détail](docs/cycle_mlops.md#le-second-scenario-la-demande-suivie-deffet)).
<!-- fin:reentrainement -->

Les deux scénarios fenêtre par fenêtre, les seuils et les limites : [docs/cycle_mlops.md](docs/cycle_mlops.md).

## Essayer le projet

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python reproduire.py
```

La dernière commande télécharge les données, entraîne, mesure, fabrique les vidéos et remplit cette page. Se font à part : TensorRT (GPU NVIDIA ou notebook T4), la validation croisée et les ablations avec entraînement (`--plis`, `--ablations`), les entraînements du second scénario, la branche d'anomalies et la vidéo de présentation. Les détections brutes sont versionnées : `python reproduire.py --depuis evaluer --jusqua evaluer` recalcule les mesures par pièce sans GPU ni jeu de données, `docker build -t vigieligne . && docker run --rm vigieligne` les refait sans rien installer, et `python reproduire.py --depuis cycle` rejoue le cycle MLOps. Pour ne pas entraîner, `python scripts/telecharger_poids.py` récupère les [poids publiés](https://github.com/ferchando85/VigieLigne/releases) et vérifie leur empreinte. Toutes les commandes : [docs/reproduire.md](docs/reproduire.md).

## Documentation

| Page | Contenu |
| --- | --- |
| [docs/fonctionnement.md](docs/fonctionnement.md) | La chaîne étape par étape, l'architecture, les données, l'inspection en direct |
| [docs/resultats.md](docs/resultats.md) | Les mesures : verdicts, suivi, ablations, validation croisée, latence, quantification, limites, provenance des chiffres |
| [docs/cycle_mlops.md](docs/cycle_mlops.md) | Après le déploiement : registre, porte de qualité, vigilance, retour arrière, scénarios rejoués, limites |
| [docs/branche_anomalies.md](docs/branche_anomalies.md) | Expériences déclarées : branches d'anomalies pour le défaut jamais vu |
| [docs/amelioration_continue.md](docs/amelioration_continue.md) | Le journal : point de départ, améliorations, hypothèses écartées |
| [docs/reproduire.md](docs/reproduire.md) | Installation, commandes, Docker, notebook TensorRT, organisation du dépôt |
| [AVIS.md](AVIS.md) | Licences du code, des données et des dépendances |

## Limites connues

<!-- debut:limites -->
- **Très peu de pièces défectueuses.** ConveyorAD ne contient que 6 pièces physiques défectueuses, dont 3 dans le test (20 passages). Les passages d'une même pièce ne sont pas indépendants : les intervalles de confiance, calculés par passage, sont donc optimistes, et aucun résultat d'ici ne se généralise à une ligne de production.
- **Un type de défaut n'est jamais montré à l'entraînement.** Dans les découpages officiels, « marque d'encre » n'existe que dans le test. Un détecteur supervisé ne peut pas apprendre ce qu'il n'a jamais vu : ici, aucun de ces 6 passages n'est détecté. Deux méthodes d'anomalies essayées à part en rejettent 6, la seconde en regardant l'encre, mais aussi des pièces conformes ([détail](docs/branche_anomalies.md)). C'est la limite la plus importante de l'approche, et une vraie question d'une usine à l'autre.
- **Le seuil repose sur 4 passages de validation**, dont les pièces défectueuses (1, 4) sont aussi dans l'entraînement (ce sont d'autres passages des mêmes pièces). Le seuil est donc probablement optimiste; une usine le réglerait sur beaucoup plus de pièces.
<!-- fin:limites -->

Toutes les limites et les prochaines étapes : [docs/resultats.md](docs/resultats.md#limites). Celles du cycle MLOps : [docs/cycle_mlops.md](docs/cycle_mlops.md#limites).

## À propos du projet

**Projet personnel d'apprentissage.** VigieLigne a été réalisé pour mettre en pratique une formation en ligne sur le MLOps et le déploiement de modèles d'apprentissage automatique : mener un modèle de vision des données jusqu'à l'inférence en direct, puis jusqu'à sa surveillance après le déploiement, avec des mesures honnêtes et une chaîne reproductible. Il repose sur le jeu de données ouvert [ConveyorAD](https://huggingface.co/datasets/ALeclerc/ConveyorAD) et sur des outils à code ouvert. Ce n'est pas un produit, et il n'est lié à aucune entreprise.

**Aucun chiffre mesuré n'est écrit à la main.** Les tableaux, les images d'étape et les légendes des vidéos sont générés par `scripts/remplir_readme.py` et `scripts/generer_medias.py` à partir des fichiers de `resultats/`, eux-mêmes produits par une commande du dépôt. Ce qui n'a pas été mesuré est écrit « à mesurer ».

Ce que le projet met en pratique :

- **Données.** Découpage par pièce physique, test réservé à la mesure, révision figée du jeu de données.
- **Modèles.** Deux détecteurs YOLO26n en cascade (la pièce, puis le défaut sur un gros plan) et un suiveur IoU écrit pour le projet.
- **Décision.** Un verdict par pièce, la fusion de trois caméras, et un état « non concluant » quand le système n'a pas assez vu la pièce.
- **Évaluation.** Mesures par pièce avec intervalles de confiance, ablations, comparaison de suiveurs, validation croisée, échecs montrés tels quels.
- **Traitement en direct.** Trois flux, un tampon borné, un journal SQLite, une file de révision et un poste d'inspection dans le navigateur. La latence est mesurée et comparée à la cadence des caméras; la chaîne n'est pas présentée comme temps réel ([mesures](docs/resultats.md#latence-quantification-et-tensorrt)).
- **Déploiement.** Export ONNX, TensorRT et Core ML, quantification FP16 et INT8 avec une calibration qui ne lit que l'entraînement, latence mesurée.
- **Après le déploiement.** Registre de modèles MLflow, porte de qualité avant toute promotion, vigilance du modèle en service avec et sans étiquettes, retour arrière automatique, demande de réentraînement, enchaînés par un flux Prefect et rejoués en laboratoire.
- **Reproductibilité.** Une commande refait la chaîne publiée; dépendances figées, tests automatisés, intégration continue, image Docker, recherche de secrets avant chaque commit.

## Licences

- **Code : AGPL-3.0** (voir `LICENSE`), parce qu'il utilise Ultralytics YOLO, distribué sous AGPL-3.0.
- **Jeu de données : ConveyorAD**, par son auteur, sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.fr). Il n'est pas redistribué ici. Les images des vidéos et les images d'étape en sont des extraits, modifiés par l'ajout de boîtes, d'étiquettes et de bandeaux.
- **Poids entraînés : AGPL-3.0**, publiés à part ([`poids-v1`](https://github.com/ferchando85/VigieLigne/releases/tag/poids-v1), [`poids-v2`](https://github.com/ferchando85/VigieLigne/releases/tag/poids-v2)); `python reproduire.py` régénère les premiers. Les moteurs TensorRT ne sont pas publiés : ils se refont sur un GPU NVIDIA.

Merci à l'auteur de ConveyorAD d'avoir publié un jeu de données industriel multi-caméra avec des découpages par pièce physique.

## Auteur

**Fernando Suárez Arce**
