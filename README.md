# VigieLigne : inspection vidéo multi-caméra de pièces sur convoyeur

**Trois caméras regardent une pièce passer sur un convoyeur. VigieLigne la détecte, la suit d'une image à l'autre, cherche ses défauts sur un gros plan, puis rend un seul verdict par pièce : OK, NOK ou « non concluant ».**

<!-- debut:medias presentation -->
[![Présentation du projet en vidéo](docs/medias/presentation.jpg)](https://youtu.be/K0pbDxGmwhU)

*Présentation du projet en vidéo.* Vidéo de 5 min 55 s, sans son : tout est écrit à l'écran. Elle est [sur YouTube](https://youtu.be/K0pbDxGmwhU), où mènent l'affiche et les chapitres; le dépôt en garde une copie ([fichier MP4](docs/medias/presentation.mp4), 9,3 Mo). C'est un montage fait à part, hors de `reproduire.py`, à partir des vidéos et des fichiers de mesures de ce dépôt.<br>
Chapitres : [0:00](https://youtu.be/K0pbDxGmwhU?t=0) Le problème · [0:23](https://youtu.be/K0pbDxGmwhU?t=23) Le projet et les données · [0:41](https://youtu.be/K0pbDxGmwhU?t=41) La chaîne d'inspection · [1:29](https://youtu.be/K0pbDxGmwhU?t=89) Démonstration · [1:53](https://youtu.be/K0pbDxGmwhU?t=113) Suivi : IoU maison ou ByteTrack? · [2:13](https://youtu.be/K0pbDxGmwhU?t=133) Les autres types de défaut · [2:36](https://youtu.be/K0pbDxGmwhU?t=156) Conditions difficiles · [2:50](https://youtu.be/K0pbDxGmwhU?t=170) Résultats sur le test · [3:14](https://youtu.be/K0pbDxGmwhU?t=194) Les échecs, montrés tels quels · [3:32](https://youtu.be/K0pbDxGmwhU?t=212) Inspection en direct · [3:52](https://youtu.be/K0pbDxGmwhU?t=232) Latence et TensorRT · [4:15](https://youtu.be/K0pbDxGmwhU?t=255) Après le déploiement : le cycle MLOps · [5:16](https://youtu.be/K0pbDxGmwhU?t=316) Les limites · [5:39](https://youtu.be/K0pbDxGmwhU?t=339) Reproduire le projet.
<!-- fin:medias -->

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
- **Après le déploiement.** Registre de modèles MLflow (champion, challenger, version précédente), porte de qualité avant toute promotion, vigilance du modèle en service avec et sans étiquettes, retour arrière automatique, demande de réentraînement, le tout enchaîné par un flux Prefect et rejoué en laboratoire.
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

## Après le déploiement : le cycle MLOps

Un modèle en service peut se dégrader sans bruit : l'éclairage change, une caméra bouge, une nouvelle version fait moins bien que l'ancienne. Cette partie du dépôt surveille le modèle en service, détecte la dégradation, ne promeut une version que si elle passe une porte de qualité, et revient seule à la version précédente.

> **C'est un cycle MLOps démontré en laboratoire, avec une dérive simulée sur un jeu de données public. Ce n'est pas une vigilance en production.**

```mermaid
flowchart LR
    E["Entraînement"] --> R[("Registre MLflow<br/>alias champion, challenger, precedent")]
    R --> P{"Porte de qualité<br/>mêmes passages de validation,<br/>budget de latence"}
    P -- "refusé, motif noté" --> R
    P -- "accepté" --> C["Champion en service"]
    C --> V["Vigilance par fenêtre de pièces<br/>sans étiquette : PSI, KS, Fisher<br/>avec étiquettes tardives de l'inspecteur"]
    V --> G{"Gardien<br/>N fenêtres de suite, hystérésis"}
    G -- "rien à signaler" --> C
    G -- "la version en service se dégrade" --> A["Retour arrière automatique<br/>vers la version précédente"]
    A --> C
    G -- "la dérive persiste" --> D["Demande de réentraînement<br/>avec les corrections de l'inspecteur"]
    D --> E
```

Un flux Prefect enchaîne ces étapes. `python reproduire.py --depuis cycle` rejoue le scénario ci-dessous sans GPU ni jeu de données, à partir de détections versionnées. Les seuils sont dans `configs/cycle_mlops.toml`, écrits avant de lancer le scénario. La dérive vient d'abord des conditions non nominales que ConveyorAD contient, puis de perturbations synthétiques déclarées (éclairage, flou, bruit, caméra décalée).

<!-- debut:cycle animation -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/cycle/scenario_sombre.gif">
  <img alt="Le scénario du cycle MLOps, fenêtre par fenêtre" src="docs/medias/cycle/scenario.gif" width="860">
</picture>

*Le scénario du cycle MLOps, fenêtre par fenêtre* (25 fenêtres de 15 pièces, 46 s, en boucle). De haut en bas : les évènements, la version en service, la dérive des images (PSI), la part de verdicts NOK, les pièces défectueuses acceptées et l'état du Gardien.

**[▶ la même animation en vidéo, qu'on peut mettre en pause](docs/medias/cycle/scenario.mp4)** · [tableau de bord HTML](docs/medias/cycle/tableau_de_bord.html) (un seul fichier, sans appel réseau : à ouvrir dans un navigateur depuis une copie du dépôt, GitHub n'en montre que le code) · [image fixe](docs/medias/cycle/scenario.png)
<!-- fin:cycle -->

<!-- debut:cycle scenario -->
| Étape de la démonstration | Fenêtres | Version en service | Fenêtres normales / en avertissement / en alarme | Pièces défectueuses acceptées | Bonnes pièces rejetées | Ce que le système a fait |
| --- | --- | --- | --- | --- | --- | --- |
| **a** · le champion travaille normalement | 1 à 4 | 1 « publiée » | 2 / 2 / 0 | 19 sur 54 | 0 sur 6 | avis (fenêtre 1), retour au calme (fenêtre 4) |
| **b** · dérive réelle : conditions non nominales de ConveyorAD | 5 à 7 | 1 « publiée » | 0 / 0 / 3 | 13 sur 30 | 9 sur 15 | **c** · avis (fenêtre 5), **alerte** (fenêtre 6), **demande de réentraînement** (fenêtre 7) |
| **b** · dérive synthétique déclarée : éclairage, flou, bruit du capteur, caméra décalée | 8 à 11 | 1 « publiée » | 0 / 0 / 4 | 16 sur 45 | 0 sur 15 | aucune nouvelle action : l'alarme reste en cours |
| retour aux conditions nominales | 12 à 15 | 1 « publiée » | 3 / 1 / 0 | 16 sur 54 | 0 sur 6 | retour au calme (fenêtre 15) |
| un challenger sous-entraîné se présente à la porte | 16 à 17 | 1 « publiée » | 0 / 2 / 0 | 10 sur 25 | 0 sur 5 | porte de qualité : version 2 « écourtée » refusée (avant la fenêtre 16), avis (fenêtre 16) |
| **d** · une version déréglée est promue à dessein | 18 à 20 | 3 « déréglée » | 0 / 0 / 3 | 37 sur 37 | 0 sur 8 | porte de qualité : version 3 « déréglée » refusée, puis promue de force (avant la fenêtre 18), **alerte** (fenêtre 20), **retour arrière automatique vers la version 1** (fenêtre 20) |
| **e** · après le retour arrière | 21 à 25 | 1 « publiée » | 4 / 1 / 0 | 20 sur 63 | 0 sur 12 | retour au calme (fenêtre 22), avis (fenêtre 24) |

Une fenêtre = 15 pièces; elle porte le niveau de son signal le plus grave. Les deux colonnes de pièces mal jugées sont la vérité du rejeu : le système, lui, ne la connaît qu'avec le retard des étiquettes.
<!-- fin:cycle -->

<!-- debut:cycle lecture -->
- **La dérive est vue dès sa première fenêtre, sans étiquette.** La fenêtre 5 sort en alarme : luminosité 0,85, contraste 0,75, netteté 0,26 (PSI; alarme à partir de 0,25). L'alerte est donnée à la fenêtre 6, après 2 fenêtres de suite, et une demande de réentraînement est ouverte à la fenêtre 7 : revenir à une version précédente ne corrigerait pas des images qui ont changé. Pendant ces fenêtres, 9 sur 15 bonnes pièces sont rejetées, contre 0 sur 6 avant la dérive.
- **La version dégradée est retirée sans intervention.** La version 3 « déréglée » juge 45 pièces (fenêtres 18 à 20) et accepte 37 sur 37 pièces défectueuses. À la fin de la fenêtre 20, l'alias « champion » revient à la version 1 : dégradation mesurée avec étiquettes pendant 2 fenêtres de suite. Le délai vient des étiquettes, livrées 15 pièces après le verdict, puis des 2 fenêtres d'alarme exigées.
- **Les mesures reviennent.** Après le retour arrière, la version 1 accepte 20 sur 63 pièces défectueuses (32 %), contre 19 sur 54 (35 %) avant toute dérive. La version retirée est écartée dans le registre : aucun aller-retour entre les deux versions n'est possible.
- **Ce que la vigilance ne dit pas.** En conditions nominales, le champion accepte déjà 19 sur 54 pièces défectueuses, du même ordre que dans l'évaluation publiée (6 sur 20 sur le test). La vigilance ne mesure pas si le modèle est bon : elle mesure s'il change.
<!-- fin:cycle -->

La version promue à dessein est une régression de configuration (les poids publiés, avec un seuil de décision déréglé), et non un modèle moins bien entraîné. La raison est une mesure, pas un choix de mise en scène :

<!-- debut:cycle challenger -->
**Le challenger 2 « écourtée », prévu comme « version moins bonne », ne l'est pas par pièce.** Sur le test, il accepte 5 sur 20 pièces défectueuses et rejette 1 sur 5 bonnes pièces; le champion, 6 sur 20 et 1 sur 5. Sa marge de séparation sur la validation est plus faible (0,507 contre 0,691) : c'est ce que la porte de qualité lui reproche. Promu quand même, il aurait changé les sorties du modèle assez pour compter comme une dérive forte (confiance du défaut (étape 2), score de la pièce) : de quoi donner l'alerte, pas de quoi revenir en arrière, puisque les étiquettes n'auraient montré aucune dégradation.
<!-- fin:cycle -->

Limites : un petit flux rejoué, des seuils choisis avec peu de données, une dérive synthétique qui ne couvre pas tous les cas réels. Chaque décision est expliquée dans [docs/cycle_mlops.md](docs/cycle_mlops.md) : pourquoi ces signaux, ces seuils et N fenêtres, ce que coûte le délai des étiquettes, et ce qui changerait dans une usine.

## Reproduire

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python reproduire.py
```

La dernière commande télécharge les données, entraîne, mesure, fabrique les vidéos et remplit cette page. Les détections brutes sont versionnées : `python reproduire.py --depuis evaluer --jusqua evaluer` recalcule les mesures par pièce sans GPU ni jeu de données, `python reproduire.py --depuis cycle` rejoue le cycle MLOps de la même façon, et `docker build -t vigieligne . && docker run --rm vigieligne` refait les mesures par pièce sans rien installer. Toutes les commandes : [docs/reproduire.md](docs/reproduire.md).

## Limites

<!-- debut:limites -->
- **Très peu de pièces défectueuses.** ConveyorAD ne contient que 6 pièces physiques défectueuses, dont 3 dans le test (20 passages). Les passages d'une même pièce ne sont pas indépendants : les intervalles de confiance, calculés par passage, sont donc optimistes, et aucun résultat d'ici ne se généralise à une ligne de production.
- **Un type de défaut n'est jamais montré à l'entraînement.** Dans les découpages officiels, « marque d'encre » n'existe que dans le test. Un détecteur supervisé ne peut pas apprendre ce qu'il n'a jamais vu : ici, aucun de ces 6 passages n'est détecté. C'est la limite la plus importante de l'approche, et c'est aussi une question réelle quand un système passe d'une usine à une autre.
- **Le seuil repose sur 4 passages de validation**, dont les pièces défectueuses (1, 4) sont aussi dans l'entraînement (ce sont d'autres passages des mêmes pièces). Le seuil est donc probablement optimiste; une usine le réglerait sur beaucoup plus de pièces.
<!-- fin:limites -->

La liste complète des limites et les prochaines étapes : [docs/resultats.md](docs/resultats.md#limites). Celles du cycle MLOps : [docs/cycle_mlops.md](docs/cycle_mlops.md#limites).

## Documentation

| Page | Contenu |
| --- | --- |
| [docs/fonctionnement.md](docs/fonctionnement.md) | La chaîne étape par étape, l'architecture, les données, l'inspection en direct |
| [docs/resultats.md](docs/resultats.md) | Toutes les mesures : verdicts, suivi, ablations, validation croisée, latence, quantification, limites, provenance des chiffres |
| [docs/cycle_mlops.md](docs/cycle_mlops.md) | Le cycle MLOps après le déploiement : registre, porte de qualité, vigilance, retour arrière, scénario rejoué, limites |
| [docs/reproduire.md](docs/reproduire.md) | Installation, commandes, Docker, notebook TensorRT, organisation du dépôt |
| [AVIS.md](AVIS.md) | Licences du code, des données et des dépendances |

## Licences

- **Code : AGPL-3.0** (voir `LICENSE`), parce qu'il utilise Ultralytics YOLO, distribué sous AGPL-3.0.
- **Jeu de données : ConveyorAD**, par son auteur, sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.fr). Il n'est pas redistribué ici. Les images des vidéos en sont des extraits, modifiés par l'ajout de boîtes, d'étiquettes et de bandeaux.
- Les poids entraînés et les moteurs TensorRT ne sont pas dans le dépôt : ils se régénèrent avec `python reproduire.py`.

Merci à l'auteur de ConveyorAD d'avoir publié un jeu de données industriel multi-caméra avec des découpages par pièce physique.

## Auteur

**Fernando Suárez Arce**
