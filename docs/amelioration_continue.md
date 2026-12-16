# VigieLigne : amélioration continue, le journal du projet

[← README](../README.md) · [Fonctionnement](fonctionnement.md) · [Résultats](resultats.md) · [Cycle MLOps](cycle_mlops.md) · [Branche d'anomalies](branche_anomalies.md) · **Amélioration continue** · [Reproduire](reproduire.md)

D'où part le projet, ce qui a progressé depuis, et ce qui a été essayé sans être retenu : tout est ici, dans l'ordre. Le projet avance comme on améliore une ligne de production, par petites étapes mesurées. Chaque étape suit le même cycle :

| Planifier | Réaliser | Vérifier | Agir |
| :---: | :---: | :---: | :---: |
| la question, la méthode et la règle de lecture, écrites dans le dépôt avant la mesure | le code, et la commande qui mesure | la mesure, publiée quel qu'en soit le sens | adopter, écarter ou reprendre, et dire pourquoi |

Trois règles tiennent ce journal honnête :

- **Le point de départ ne bouge pas.** Les mesures de la première chaîne et ses poids ([`poids-v1`](https://github.com/ferchando85/VigieLigne/releases/tag/poids-v1)) restent publiés tels quels. Une amélioration est une version de plus, mesurée à côté : elle ne réécrit rien.
- **Le test ne sert qu'à mesurer.** Aucun réglage n'est choisi en le regardant. Quand une variante fait mieux sur le test, elle n'est pas adoptée après coup : ce serait régler le système sur le test.
- **Une hypothèse écartée reste écrite**, avec sa mesure. Savoir ce qui ne fonctionne pas, et pourquoi, fait partie du résultat.

Aucun chiffre mesuré n'est écrit à la main dans cette page : le tableau et les lignes « Vérifier » sont générés par `scripts/remplir_readme.py` à partir des fichiers de `resultats/`. Ce qui n'a pas été mesuré est écrit « à mesurer ».

1. [Où en sont les chiffres](#ou-en-sont-les-chiffres)
2. [Les étapes, dans l'ordre](#les-etapes-dans-lordre)
3. [La suite](#la-suite)

<a id="ou-en-sont-les-chiffres" name="ou-en-sont-les-chiffres"></a>

## Où en sont les chiffres

<!-- debut:journal tableau -->
| Ce que l'on regarde | Au départ | Aujourd'hui | Étape |
| --- | --- | --- | --- |
| Pièces défectueuses interceptées, défaut d'un type vu à l'entraînement | **14 sur 14** | inchangé | — |
| Pièces défectueuses interceptées, défaut d'un type jamais vu (marque d'encre) | **0 sur 6** | inchangé : une branche d'anomalies essayée à part rejette 6 de ces 6 passages, et 3 des 5 passages conformes du test; une seconde méthode, Dinomaly, en rejette 6, et 1 des 5 passages conformes du test; aucune n'est ajoutée à la chaîne | [étape 4](#etape-4-une-branche-danomalies-pour-le-defaut-jamais-vu), [étape 6](#etape-6-le-defaut-jamais-vu-avec-dinomaly) |
| Pièces conformes acceptées | **4 sur 5** | **5 sur 5** avec la version 2 de la chaîne, qui ne compte un défaut que s'il est sur la pièce (14 sur 14 dans les plis); aucune pièce perdue sur 250 jugements de passages non perturbés. Écarts : un accord moins bon avec leur référence pour ONNX Runtime INT8, TensorRT FP16, TensorRT INT8, Core ML FP16. Ces parties restent présentées avec la version 1 | [étape 7](#etape-7-un-defaut-ne-compte-que-sil-est-sur-la-piece), [étape 9](#etape-9-la-chaine-version-2) |
| Cadence : budget de 22,2 ms par image | **tenu à la médiane, dépassé au 95e centile** : 19,9 ms à la médiane et 26,6 ms au 95e centile sur Apple M4 Pro (GPU Apple, MPS) avec PyTorch; 18,8 ms et 25,1 ms sur Tesla T4 avec TensorRT INT8 | **tenu, 95e centile compris**, sur Apple M4 Pro (processeur et moteur neuronal) avec Core ML INT8 : 14,4 ms à la médiane et 19,2 ms au 95e centile, et le verdict de la référence pour 25 sur 25 passages; inchangé sur Tesla T4. Répétée 10 fois sur Apple M4 Pro à l'étape 10, la médiane de Core ML INT8 va de 14,1 à 15,1 ms et son 95e centile de 19,0 à 20,1 ms. Ces mesures valent pour une image à la fois : les trois caméras ensemble, voir la ligne suivante | [étape 5](#etape-5-le-budget-de-cadence-avec-core-ml), [étape 10](#etape-10-la-latence-avec-core-ml-repetee) |
| De la livraison de l'image au résultat, les trois caméras ensemble : budget de 22,2 ms par image | 45,3 ms à la médiane et 53,3 ms au 95e centile sur Apple M4 Pro (GPU Apple, MPS) avec PyTorch, par lots de 3 images au plus; aucune image perdue | **flux suivi, budget par image dépassé une fois l'attente comptée**, sur Apple M4 Pro (processeur et moteur neuronal) avec Core ML INT8, une image à la fois, 5 répétitions : 31,4 à 31,5 ms à la médiane et 52,5 à 52,8 ms au 95e centile; aucune image perdue | [étape 11](#etape-11-de-la-livraison-au-resultat-les-trois-cameras-ensemble) |
| Un modèle qui se dégrade en service | aucune vigilance | dérive des images repérée sans étiquette, version insuffisante refusée par la porte de qualité, version dégradée retirée sans intervention (en laboratoire) | [étape 1](#etape-1-le-modele-est-surveille-apres-le-deploiement) |
| Un type de défaut nouveau qui arrive en service | aucun réentraînement | le modèle de départ accepte 27 des 29 pièces qui le portent; le cycle réentraîne, et la version promue en accepte 0 sur 55 (en laboratoire) | [étape 3](#etape-3-le-cycle-reentraine-pour-de-bon) |
<!-- fin:journal -->

« Au départ » : la chaîne publiée à l'étape 0, mesurée sur le jeu de test. « Inchangé » veut dire qu'aucune étape n'a encore amélioré la ligne : la case ne bougera que le jour où une mesure le justifie. Les deux dernières lignes viennent du cycle MLOps, démontré en laboratoire sur un flux rejoué ([ses limites](cycle_mlops.md#limites)).

<a id="les-etapes-dans-lordre" name="les-etapes-dans-lordre"></a>

## Les étapes, dans l'ordre

<a id="etape-0-le-point-de-depart" name="etape-0-le-point-de-depart"></a>

### Étape 0 : le point de départ

*4 décembre 2026*

**Planifier.** Inspecter chaque pièce avec trois caméras et rendre un seul verdict par pièce. Fixés avant de regarder le test : le découpage par pièce physique, la règle de vote, la fusion des caméras et la façon de choisir le seuil, sur la validation seulement.

**Réaliser.** Deux détecteurs YOLO26n en cascade, un suiveur, la fusion des trois caméras, l'inspection en direct, puis l'export ONNX et TensorRT avec quantification.

<!-- debut:journal depart -->
**Vérifier.** 14 sur 20 pièces défectueuses interceptées : 14 sur 14 pour les types de défaut vus à l'entraînement, 0 sur 6 pour le type jamais vu (marque d'encre). 4 sur 5 pièces conformes acceptées. Pièce retrouvée dans 75 sur 75 vues, 0 identifiant en trop. Budget de cadence de 22,2 ms par image tenu à la médiane, dépassé au 95e centile : 19,9 ms à la médiane et 26,6 ms au 95e centile sur Apple M4 Pro (GPU Apple, MPS) avec PyTorch; 18,8 ms et 25,1 ms sur Tesla T4 avec TensorRT INT8.
<!-- fin:journal -->

**Agir.** Ces mesures deviennent la référence de tout ce qui suit. Les [ablations](resultats.md#ce-que-rapporte-chaque-choix-de-conception) montrent des variantes qui font aussi bien ou mieux sur ce test : la chaîne n'est pas changée pour autant.

Commits : du premier, [`01d61a7`](https://github.com/ferchando85/VigieLigne/commit/01d61a7), aux pages, [`36e65c0`](https://github.com/ferchando85/VigieLigne/commit/36e65c0). Détail : [Résultats](resultats.md).

<a id="etape-1-le-modele-est-surveille-apres-le-deploiement" name="etape-1-le-modele-est-surveille-apres-le-deploiement"></a>

### Étape 1 : le modèle est surveillé après le déploiement

*4 décembre 2026*

**Planifier.** Un modèle en service peut se dégrader sans bruit. La question : le système le voit-il seul, et retire-t-il seul une version dégradée? Les seuils du registre, de la porte de qualité et de la vigilance sont écrits dans `configs/cycle_mlops.toml` avant de lancer le scénario.

**Réaliser.** Un registre de modèles MLflow, une porte de qualité, une vigilance avec et sans étiquettes et un retour arrière automatique, enchaînés par un flux Prefect; puis un scénario rejoué, avec une dérive simulée.

**Vérifier.**

<!-- debut:cycle bref -->
- **La dérive des images est repérée sans étiquette**, dès sa première fenêtre (fenêtre 5) : alerte à la fenêtre 6, demande de réentraînement à la fenêtre 7.
- **Une version qui ne passe pas la porte de qualité n'entre pas en service** : la version 2 « écourtée » est refusée avant la fenêtre 16.
- **Une version dégradée est retirée sans intervention** : la version 3 « déréglée », promue à dessein avant la fenêtre 18, est remplacée par la version 1 à la fin de la fenêtre 20.
<!-- fin:cycle -->

**Agir.** Adopté : le cycle fait partie du projet. Il reste une démonstration de laboratoire, pas une vigilance en production. Dans ce scénario, la demande de réentraînement reste sans suite : c'est l'objet de l'étape 3.

Commits : protocole [`296d7d1`](https://github.com/ferchando85/VigieLigne/commit/296d7d1), résultats [`9d50ef5`](https://github.com/ferchando85/VigieLigne/commit/9d50ef5). Détail : [Cycle MLOps](cycle_mlops.md).

<a id="etape-2-des-chiffres-que-chacun-peut-verifier" name="etape-2-des-chiffres-que-chacun-peut-verifier"></a>

### Étape 2 : des chiffres que chacun peut vérifier

*5 et 6 décembre 2026*

**Planifier.** Un lecteur doit pouvoir refaire les mesures sans entraîner, et lire partout le même nombre écrit de la même façon.

**Réaliser.** Une seule précision par grandeur, appliquée par le code qui remplit les pages. Les poids entraînés publiés à part, avec leur empreinte. Le tableau de bord du cycle mis en ligne.

**Vérifier.** Des tests échouent si un seuil paraît avec une autre précision, ou si une page s'écarte des fichiers de mesures. `python scripts/telecharger_poids.py` refuse un fichier dont l'empreinte ne correspond pas.

**Agir.** Adopté. Depuis, des poids publiés ne sont jamais remplacés : une nouvelle version s'ajoute à côté.

Commits : chiffres [`718c3f3`](https://github.com/ferchando85/VigieLigne/commit/718c3f3) et [`d50131b`](https://github.com/ferchando85/VigieLigne/commit/d50131b), poids et tableau de bord [`2b83e80`](https://github.com/ferchando85/VigieLigne/commit/2b83e80). Détail : [Reproduire](reproduire.md).

<a id="etape-3-le-cycle-reentraine-pour-de-bon" name="etape-3-le-cycle-reentraine-pour-de-bon"></a>

### Étape 3 : le cycle réentraîne pour de bon

*6 et 7 décembre 2026*

**Planifier.** À l'étape 1, la demande de réentraînement restait sans suite. La question : quand un type de défaut jamais vu arrive en service, le cycle le remarque-t-il, réentraîne-t-il, et la nouvelle version passe-t-elle la porte de qualité? Le protocole est entré dans le dépôt avant tout entraînement, avec une règle : publier ce qui sort, y compris si la porte refuse la version réentraînée.

**Réaliser.** Un modèle de départ qui ne connaît qu'un type de défaut, des passages d'entraînement retenus qui arrivent comme des pièces de production, des étiquettes tardives, puis un réentraînement lancé par le cycle lui-même.

**Vérifier.**

<!-- debut:reentrainement readme -->
- **Second scénario : un défaut jamais vu arrive (vis manquante).** Le modèle de départ accepte 27 des 29 pièces qui le portent; le cycle réentraîne, et la version promue en accepte 0 sur 55 ([détail](cycle_mlops.md#le-second-scenario-la-demande-suivie-deffet)).
<!-- fin:reentrainement -->

**Agir.** Adopté : la version réentraînée est promue par le cycle. Les pièces qui arrivent sont des passages retenus d'avance, pas des pièces réellement nouvelles : la page du cycle le dit dans ses limites. Les poids des deux versions sont publiés à part ([`poids-v2`](https://github.com/ferchando85/VigieLigne/releases/tag/poids-v2)). Comparés tenseur par tenseur, ceux de la version réentraînée n'ont aucun écart avec ceux de la chaîne publiée : le cycle a relancé la même recette sur les mêmes passages. Ce n'est pas un modèle amélioré; ce que cette étape apporte, c'est une boucle qui se ferme et qui redonne exactement le modèle attendu.

Commits : protocole [`0f36e1a`](https://github.com/ferchando85/VigieLigne/commit/0f36e1a), code [`b1fda61`](https://github.com/ferchando85/VigieLigne/commit/b1fda61), résultats [`bbc2d55`](https://github.com/ferchando85/VigieLigne/commit/bbc2d55). Détail : [Le second scénario](cycle_mlops.md#le-second-scenario-la-demande-suivie-deffet).

<a id="etape-4-une-branche-danomalies-pour-le-defaut-jamais-vu" name="etape-4-une-branche-danomalies-pour-le-defaut-jamais-vu"></a>

### Étape 4 : une branche d'anomalies pour le défaut jamais vu

*7 décembre 2026*

**Planifier.** La chaîne accepte toutes les pièces à marque d'encre, un défaut absent de l'entraînement. L'hypothèse : une branche qui n'apprend que des pièces conformes les intercepte. Écrits avant la mesure : la méthode, ses réglages, trois contrôles et la grille de lecture. Les contrôles comptent, parce que l'auteur du jeu de données prévient qu'un tel modèle peut reconnaître une pièce inconnue sans voir le défaut.

**Réaliser.** PatchCore, écrit pour le projet, sans aucun réglage par essais; la mesure sur le test, puis sur les plis officiels.

<!-- debut:journal anomalies -->
**Vérifier.** La branche rejette 6 des 6 passages de la pièce 7+8 (marque d'encre), et 3 des 5 passages conformes du test; dans les plis, 7 des 14 passages conformes dont elle n'a jamais vu le connecteur. Sur les 18 images qui font le score de la pièce, la zone la plus anormale touche l'encre dans 1 d'entre elles. Lecture, selon la grille fixée avant la mesure : résultat partagé. Conditions non remplies pour dire qu'elle voit la marque : des pièces conformes du test sont rejetées; trop de pièces conformes jamais vues sont rejetées; la zone la plus anormale est trop rarement sur l'encre.
<!-- fin:journal -->

**Agir.** Hypothèse écartée sous cette forme : la branche n'entre pas dans la chaîne, et les chiffres de l'étape 0 ne changent pas. Une autre méthode serait une autre expérience, déclarée à son tour.

Commits : protocole [`819b5c4`](https://github.com/ferchando85/VigieLigne/commit/819b5c4), code [`d10ac95`](https://github.com/ferchando85/VigieLigne/commit/d10ac95), résultats [`0759639`](https://github.com/ferchando85/VigieLigne/commit/0759639). Détail : [Branche d'anomalies](branche_anomalies.md).

<a id="etape-5-le-budget-de-cadence-avec-core-ml" name="etape-5-le-budget-de-cadence-avec-core-ml"></a>

### Étape 5 : le budget de cadence avec Core ML

*7 décembre 2026*

**Planifier.** Depuis l'étape 0, la chaîne tient le budget de cadence à la médiane et le dépasse au 95e centile, sur les deux matériels mesurés. L'hypothèse : sur la machine de développement, les mêmes poids, exécutés par Core ML, tiennent le budget au 95e centile sans changer un seul verdict. Écrits avant la mesure : les trois variantes et aucune autre, les conditions, et une grille à trois lectures, où une variante ne compte que si elle rend le verdict de la référence pour chaque passage de test.

**Réaliser.** Les poids publiés, exportés vers Core ML sans aucun entraînement, dans le banc qui a déjà mesuré ONNX Runtime et TensorRT. La référence PyTorch est remesurée dans la même exécution, et une seule exécution complète est publiée.

<!-- debut:journal coreml -->
**Vérifier.** Sur Apple M4 Pro (processeur et moteur neuronal), pour un budget de 22,2 ms par image : Core ML FP32, 34,3 ms à la médiane et 39,1 ms au 95e centile, 25 sur 25 verdicts de la référence; Core ML FP16, 14,4 ms et 19,5 ms, 25 sur 25; Core ML INT8, 14,4 ms et 19,2 ms, 25 sur 25. La référence PyTorch, remesurée dans la même exécution sur Apple M4 Pro (GPU Apple, MPS) : 19,3 ms à la médiane et 26,0 ms au 95e centile. Lecture, selon la grille fixée avant la mesure : budget tenu. Core ML INT8 reste sous le budget au 95e centile et rend le verdict de la référence pour chacun des 25 passages de test; Core ML FP16 aussi.
<!-- fin:journal -->

**Agir.** Hypothèse confirmée sur cette machine : exécutée par Core ML, la chaîne tient le budget de cadence, 95e centile compris, sans changer un verdict. Deux réserves, visibles dans le détail : en FP32, Core ML reste sur le processeur et va moins vite que la référence; et avec Core ML, le mAP50-95 de l'étape 1 baisse un peu, sans changer un verdict. La ligne « Cadence » du tableau change pour la machine de développement seulement : rien n'a été remesuré sur le GPU NVIDIA. Les poids publiés restent les fichiers PyTorch, et la commande du banc refait les modèles Core ML à partir d'eux. La mesure porte sur l'inférence et le recadrage, une image à la fois, avec des passages enregistrés : la chaîne n'est pas présentée comme temps réel.

Commits : protocole [`9273e7c`](https://github.com/ferchando85/VigieLigne/commit/9273e7c), code [`8cf2c2b`](https://github.com/ferchando85/VigieLigne/commit/8cf2c2b), résultats [`5876f57`](https://github.com/ferchando85/VigieLigne/commit/5876f57). Détail : [Latence, quantification et TensorRT](resultats.md#latence-quantification-et-tensorrt).

<a id="etape-6-le-defaut-jamais-vu-avec-dinomaly" name="etape-6-le-defaut-jamais-vu-avec-dinomaly"></a>

### Étape 6 : le défaut jamais vu avec Dinomaly

*8 décembre 2026*

**Planifier.** À l'étape 4, la branche rejette la pièce à marque d'encre, mais aussi des pièces conformes, et sa zone la plus anormale n'est presque jamais sur l'encre. L'hypothèse : une méthode plus récente, Dinomaly, qui redonne les descriptions d'un encodeur plus fin, sépare mieux la marque du reste de la pièce. Écrits avant la mesure : la méthode et ses réglages, ceux de ses auteurs, la grille de lecture et les contrôles de l'étape 4, et l'ordre des mesures, parce que l'apprentissage est long : le découpage principal d'abord, les plis seulement s'ils peuvent encore changer la lecture.

**Réaliser.** Dinomaly, écrit pour le projet d'après le code publié par ses auteurs et comparé à lui, sans aucun réglage par essais. Un modèle par caméra, appris sur des pièces conformes seulement, sur la machine de développement. Le test n'est mesuré qu'une fois, après que les modèles et le seuil sont fixés. Les plis n'ont pas été mesurés : le protocole le prévoyait, aucun de leurs résultats ne pouvait plus changer la lecture.

<!-- debut:journal dinomaly -->
**Vérifier.** Dinomaly rejette 6 des 6 passages de la pièce 7+8 (marque d'encre), et 1 des 5 passages conformes du test. Sur les 18 images qui font le score de la pièce, la zone la plus anormale touche l'encre dans 18 d'entre elles. Lecture, selon la grille fixée avant la mesure : résultat partagé. Conditions non remplies pour dire qu'elle voit la marque : des pièces conformes du test sont rejetées. Les plis ne sont pas mesurés : aucun de leurs résultats ne pouvait plus changer cette lecture.
<!-- fin:journal -->

**Agir.** Hypothèse confirmée sur le contrôle de l'encre, pas sur la lecture de la grille. Cette fois, c'est la marque d'encre qui fait le verdict, et moins de pièces conformes sont rejetées qu'à l'étape 4. Mais la grille fixée d'avance n'admet aucune pièce conforme rejetée sur le test : la lecture reste « résultat partagé », Dinomaly n'entre pas dans la chaîne, et les chiffres de l'étape 0 ne changent pas. Déplacer le seuil pour sauver cette pièce serait s'ajuster au test : ce n'est pas fait. Restent hors de cette mesure : les pièces conformes jamais vues (les plis), l'écart entre deux graines, et tout autre défaut jamais vu que cette marque, portée par un seul connecteur.

Commits : protocole [`3cdcd01`](https://github.com/ferchando85/VigieLigne/commit/3cdcd01), code [`ec8a8d1`](https://github.com/ferchando85/VigieLigne/commit/ec8a8d1), résultats [`b00b1cc`](https://github.com/ferchando85/VigieLigne/commit/b00b1cc). Détail : [Seconde expérience : Dinomaly](branche_anomalies.md#seconde-experience-dinomaly).

<a id="etape-7-un-defaut-ne-compte-que-sil-est-sur-la-piece" name="etape-7-un-defaut-ne-compte-que-sil-est-sur-la-piece"></a>

### Étape 7 : un défaut ne compte que s'il est sur la pièce

*8 décembre 2026*

**Planifier.** Depuis l'étape 0, la chaîne publiée rejette un passage conforme du test. Les fichiers publiés disent pourquoi, sans rouvrir une image : ce passage est enregistré avec des objets parasites sur le convoyeur, et sur la caméra qui décide, les détections de défaut qui font le rejet sont hors de la boîte de la pièce, à côté d'elle. L'hypothèse : ne compter un défaut que s'il est sur la pièce rétablit ce passage sans perdre une pièce défectueuse. La règle existe depuis l'étape 0 comme variante d'ablation, et son résultat sur le test était connu : l'adopter sur cette foi serait s'ajuster au test. Écrits avant la mesure : la règle telle qu'elle est dans le code, sans réglage; le lieu du jugement, les 4 plis officiels, dont les modèles sont autres; ce qui était déjà connu; et la grille, qui écarte la règle pour une seule pièce perdue, défectueuse ou conforme.

**Réaliser.** Aucun modèle n'est réentraîné et aucune image n'est relue. La commande rejoue l'évaluation de chaque pli à partir de ses détections brutes publiées, une fois sans la règle et une fois avec, et rechoisit le seuil sur la validation du pli dans les deux cas. Elle s'arrête si, sans la règle, elle ne retrouve pas le seuil et les verdicts publiés du pli, ou si, sur le découpage principal, elle ne retrouve pas la ligne des ablations. Chacun peut la relancer sur un ordinateur sans carte graphique : `python scripts/defaut_sur_la_piece.py`. Deux éléments du bloc qui suit ont été ajoutés après la mesure, pour montrer aussi ce qui ne va pas dans le sens de la règle : le tableau par découpage, et l'écart au seuil sur le test du découpage principal.

<!-- debut:journal position -->
**Vérifier.** Dans les 4 plis, les mêmes 20 passages défectueux sont jugés par 4 paires de modèles : la chaîne publiée en intercepte 57 sur 80, et avec la règle aucune n'est perdue. Passages conformes dont le modèle n'a jamais vu le connecteur : 0 sur 14 rejeté avec la règle, contre 1 sans elle. Le passage rétabli (pli 1, objets parasites sur le convoyeur) garde un score de 0,13 pour un seuil de 0,42, soit 0,283 d'écart. Le score change dans 31 sur 282 vues, dont 15 de pièces défectueuses. Sur les pièces défectueuses, la règle écarte la détection la plus confiante de 73 images, dont 0 où elle touchait un défaut annoté. Sur le test du découpage principal, connu avant la mesure : 14 sur 20 pièces défectueuses détectées et 0 sur 5 conforme rejetée avec la règle; le passage rétabli y garde un score de 0,42 pour un seuil de 0,43, soit 0,008 d'écart. Lecture, selon la grille fixée avant la mesure : règle confirmée.

Dans chaque case : sans la règle · avec la règle.

| Découpage | Seuil (validation) | Défectueuses interceptées | Conformes rejetées | AUROC | Vues dont le score change |
| --- | ---: | ---: | ---: | ---: | ---: |
| pli 0 | 0,50 · 0,41 | 14 sur 20 · 14 sur 20 | 0 sur 4 · 0 sur 4 | 0,91 · 0,89 | 22 sur 72 |
| pli 1 | 0,42 · 0,42 | 14 sur 20 · 14 sur 20 | 1 sur 4 · 0 sur 4 | 0,89 · 0,94 | 3 sur 72 |
| pli 2 | 0,41 · 0,41 | 15 sur 20 · 15 sur 20 | 0 sur 4 · 0 sur 4 | 0,90 · 0,90 | 6 sur 72 |
| pli 3 | 0,45 · 0,41 | 14 sur 20 · 14 sur 20 | 0 sur 2 · 0 sur 2 | 1,00 · 1,00 | 0 sur 66 |
| test du découpage principal (rappel) | 0,43 · 0,43 | 14 sur 20 · 14 sur 20 | 1 sur 5 · 0 sur 5 | 0,86 · 0,84 | 15 sur 75 |
<!-- fin:journal -->

**Agir.** Règle confirmée dans les plis, et pas encore adoptée. Le protocole le fixait avant la mesure : quelle que soit la lecture, la chaîne publiée et ses chiffres ne changent pas dans cette étape, et le point de départ ne bouge pas. La règle est proposée pour une version 2 de la chaîne, mesurée à côté de la première. Ce serait une autre étape, déclarée à son tour : le seuil, les plis, les ablations, le cycle et les séquences publiées dépendent tous des verdicts. Trois réserves vont avec ce résultat. Le rejet corrigé est un seul enregistrement, le même au pli et sur le test, et le jeu de données ne compte qu'un autre passage conforme filmé avec des objets parasites, que la chaîne publiée accepte : la mesure montre que la règle ne tient pas à un seul modèle, pas qu'elle vaut pour d'autres objets. Sur le test du découpage principal, ce passage ne repasse sous le seuil que de peu, par une caméra dont les détections sont dans la boîte. Et l'aire sous la courbe ROC ne dit pas la même chose partout : elle monte dans un pli, baisse dans un autre et sur ce test, parce que la règle retire aussi une part de leur score à des pièces défectueuses, sans changer un verdict. Reste ce qu'une boîte ne règle pas : un objet posé dans la boîte, contre la pièce, compte encore.

Commits : protocole [`25a50ce`](https://github.com/ferchando85/VigieLigne/commit/25a50ce), code [`766b35e`](https://github.com/ferchando85/VigieLigne/commit/766b35e), résultats [`7f07a32`](https://github.com/ferchando85/VigieLigne/commit/7f07a32). Détail : le rapport [`confirmation.json`](../resultats/supervised_all/defaut_sur_la_piece/confirmation.json) et son protocole, [`configs/defaut_sur_la_piece.toml`](../configs/defaut_sur_la_piece.toml).

<a id="etape-8-la-branche-danomalies-ne-note-que-la-piece" name="etape-8-la-branche-danomalies-ne-note-que-la-piece"></a>

### Étape 8 : la branche d'anomalies ne note que la pièce

*8 décembre 2026*

**Planifier.** À l'étape 6, Dinomaly rejette un passage conforme du test : celui que la chaîne publiée rejette aussi, enregistré avec des objets parasites sur le convoyeur. Ses notes publiées, image par image, situent la zone la plus anormale dans le même coin de la boîte pendant que la pièce traverse l'image, et la note retombe sous le seuil quand ce bord sort du champ. L'hypothèse : ce qui fait rejeter ce passage est dans le reste de la boîte, pas sur la pièce. Écrits avant la mesure : ce qui change, les seuls points notés, ceux qui sont à la fois dans la boîte et sur la pièce, selon le masque d'objet de l'auteur du jeu de données; ce qui ne change pas, les modèles, les boîtes et les règles de verdict de l'étape 6; ce qui était déjà connu, dont un passage défectueux enregistré lui aussi avec des objets parasites, au score tout proche, que le contour pouvait faire perdre; et la grille, qui compte comme un coût un seul passage perdu, défectueux ou conforme. Ce contour est une annotation, qu'une ligne de production n'a pas : la mesure est un diagnostic, elle ne peut changer ni la chaîne publiée ni la lecture de l'étape 6.

*Rectification, écrite après la mesure.* Le protocole dit que les images de ce passage n'avaient pas été regardées, et que l'objet parasite n'était qu'une déduction. C'est inexact. Le même jour, avant ce protocole, les cartes d'anomalie de ce passage avaient été recalculées pour une vidéo de présentation de l'étape 6 : sur ces images, le point le plus chaud tombe sur un écrou posé à côté de la pièce, au coin de sa boîte. Le protocole aurait dû le dire. Les masques, et toute note calculée avec un contour, n'avaient pas été regardés; la grille et la mesure n'en dépendent pas. Le fichier du protocole reste tel qu'il était au moment de la mesure : son empreinte est celle que le rapport cite.

**Réaliser.** Rien n'est réappris et aucun réglage n'est choisi. La commande relit les boîtes publiées de l'étape 6 et les trois modèles appris alors, puis renote chaque image de la validation et du test deux fois : avec la boîte, et avec les seuls points situés sur la pièce. Avec la boîte, elle doit retrouver chaque note et chaque verdict publiés de l'étape 6; sinon elle s'arrête sans rien écrire. Les règles de verdict de l'étape 6 jugent ensuite les deux, le seuil étant rechoisi sur la validation pour chacune. Seul le découpage principal est mesuré : le protocole le prévoyait. Les modèles de l'étape 6 ne sont pas publiés : refaire la mesure demande de les réapprendre d'abord, avec la commande de l'étape 6. Les notes image par image, elles, sont publiées, et `python scripts/branche_anomalies_contour.py --relire` refait le rapport à partir d'elles, sans modèle et sans image. Trois éléments du bloc qui suit ont été ajoutés après la mesure : l'écart au seuil d'un passage encore rejeté, le score de ce passage avec la boîte et, relu ensuite dans les notes publiées, le compte des images de la caméra qui décide.

<!-- debut:journal contour -->
**Vérifier.** Avec la boîte, la commande retrouve l'étape 6 (2 780 notes comparées, 0,000 d'écart au plus, les mêmes verdicts) : Dinomaly rejette 6 des 6 passages de la pièce 7+8 (marque d'encre), et 1 des 5 passages conformes du test. Avec le contour de la pièce : 6 des 6 passages, et 1 des 5 passages conformes. Le passage conforme rejeté à l'étape 6 (objets parasites sur le convoyeur) est encore rejeté avec le contour : score de 0,21 pour un seuil de 0,20, soit 0,010 au-dessus; avec la boîte, 0,30 pour un seuil de 0,20. Sur la caméra qui décide (caméra 2), 2 des 31 images suivies dépassent le seuil avec le contour, contre 23 avec la boîte; les 3 images qui font le score sont les 3 premières du suivi. Passages défectueux rejetés avec la boîte et qui ne le sont plus avec le contour : 0. Passages conformes acceptés avec la boîte et qui ne le sont plus avec le contour : 0. Images suivies : 2 780, dont 0 sans aucun point sur la pièce, non notées avec le contour. Sur les 18 images qui font le score de la pièce 7+8, la zone la plus anormale touche l'encre dans 18. Lecture, selon la grille fixée avant la mesure : cause non confirmée.

Seuil, rechoisi sur la validation : 0,20 avec la boîte, 0,20 avec le contour.

| Sur le test | Passages | Rejetés avec la boîte | Rejetés avec le contour | Non concluants avec le contour |
| --- | ---: | ---: | ---: | ---: |
| pièce 2 | 6 | 6 | 6 | 0 |
| pièce 3 | 8 | 7 | 7 | 0 |
| pièce 7+8 | 6 | 6 | 6 | 0 |
| pièces conformes | 5 | 1 | 1 | 0 |
<!-- fin:journal -->

**Agir.** Cause non confirmée : c'est une limite trouvée, et elle reste écrite avec sa mesure. En ne notant que la pièce, le score de ce passage baisse, mais il reste au-dessus du seuil, et aucun verdict du test ne change, ni pour une pièce conforme ni pour une pièce défectueuse. Ce qui entoure la pièce dans sa boîte pèse donc dans ce rejet, sans suffire à l'expliquer. Le protocole le fixait avant la mesure : la chaîne publiée et ses chiffres ne changent pas, la branche reste hors de la chaîne, et la lecture de l'étape 6 reste « résultat partagé ». Déplacer le seuil pour faire passer ce passage serait s'ajuster au test : ce n'est pas fait. La mesure ne dit pas pourquoi le score reste haut sur la pièce. Deux explications restent ouvertes, et aucune n'est mesurée : l'encodeur décrit chaque zone avec ce qui l'entoure et la carte est lissée, si bien qu'un objet voisin peut marquer le bord de la pièce; et le masque de l'auteur, semi-automatique, n'est pas exact. La piste d'un contour prédit s'arrête ici : appris sur ces mêmes masques, il n'a pas de raison de faire mieux sur ce passage. Restent hors de cette mesure : les plis, et tout autre passage conforme filmé avec des objets parasites, le test n'en comptant qu'un.

Commits : protocole [`32155a7`](https://github.com/ferchando85/VigieLigne/commit/32155a7), code [`52d13ab`](https://github.com/ferchando85/VigieLigne/commit/52d13ab), résultats [`dd0778b`](https://github.com/ferchando85/VigieLigne/commit/dd0778b). Détail : le rapport [`contour.json`](../resultats/supervised_all/branche_anomalies_contour/contour.json), ses notes image par image, et son protocole, [`configs/branche_anomalies_contour.toml`](../configs/branche_anomalies_contour.toml).

<a id="etape-9-la-chaine-version-2" name="etape-9-la-chaine-version-2"></a>

### Étape 9 : la chaîne, version 2

*8 décembre 2026*

**Planifier.** L'étape 7 a confirmé une règle dans les 4 plis officiels : un défaut ne compte que s'il est sur la pièce. Elle rétablit le passage conforme que la chaîne publiée rejette, sur un seul enregistrement et de peu, et elle n'était pas entrée dans la chaîne : l'adopter devait être une autre étape. La décision de l'adopter a été prise le 8 décembre 2026, après cette lecture. Or une chaîne ne rend pas son verdict qu'à l'évaluation : les ablations, la comparaison des suiveurs, les moteurs exportés, l'inspection en ligne et le cycle MLOps en rendent un aussi. La question : la version 2 tient-elle partout où le dépôt rend un verdict, sans perdre une pièce? Écrits avant la mesure : la version 2 et rien d'autre, soit les mêmes poids, les mêmes détections, le même suivi, le même vote, la même fusion, et un seuil rechoisi sur la validation avec la règle; ce qui était déjà connu, et ce qui n'avait jamais été calculé avec la règle; les pièces comptées passage par passage, perdues, rétablies ou gagnées; trois contrôles de cohérence, pour l'inspection en ligne, les moteurs et le cycle; la grille, qui n'admet aucune pièce perdue; et ce qui suivrait pour chaque lecture.

**Réaliser.** Aucun modèle n'est réentraîné, aucune image n'est relue et aucune carte graphique ne sert. Une seule commande relit les détections déjà publiées avec les deux versions de la chaîne : l'évaluation du découpage principal et des 4 plis, les ablations, les suiveurs avec leur épreuve de cadence, les moteurs exportés, l'inspection en ligne rejouée, et les deux scénarios du cycle, rejoués en mémoire. Elle refait d'abord chaque mesure avec la version 1 et la compare au fichier publié; si une seule ne s'y retrouve pas, elle s'arrête sans rien écrire. Chacun peut la relancer : `python scripts/chaine_v2.py`. La version 1 reste celle que les commandes lancent sans option, et aucun de ses fichiers n'est réécrit; la version 2 se demande par son numéro, par exemple `python scripts/inspecter_en_direct.py --chaine 2`. Un élément du bloc qui suit a été ajouté après la mesure : ce que les variantes exportées en dessous de leur référence font des pièces conformes.

<!-- debut:journal chaine_v2 -->
**Vérifier.** Avec la version 1, la commande retrouve d'abord les 15 fichiers publiés qu'elle refait. Sur le test du découpage principal, la version 2 intercepte 14 sur 20 pièces défectueuses (version 1 : 14) et accepte 5 sur 5 pièces conformes (version 1 : 4). Seuil choisi sur la validation : 0,43 puis 0,43; AUROC : 0,86 puis 0,84. Par vue, un défaut annoté est signalé dans 39 puis 39 sur 56 vues; par image, dans 874 puis 874 sur 1 378 images. Passages non perturbés (le test, les 4 plis, le flux de chaque modèle des deux scénarios du cycle) : 250 jugements comparés, 0 pièce défectueuse perdue, 0 pièce conforme perdue, 4 pièces conformes rétablies, 0 pièce défectueuse gagnée. Passages sous une perturbation synthétique du premier scénario, comptés à part : 120 jugements comparés, 0 pièce défectueuse perdue, 0 pièce conforme perdue, 0 pièce conforme rétablie, 0 pièce défectueuse gagnée. Les 4 jugements rétablis portent sur 1 enregistrement distinct (condition « objets parasites sur le convoyeur »); le plus petit écart au seuil est de 0,008 (test du découpage principal, score de 0,42 pour un seuil de 0,43). Contrôles de cohérence. En ligne (tenu) : l'inspection rejouée rend le verdict de l'évaluation de la version 2 pour 25 sur 25 passages du test, et celui de la version 1 pour 25. Moteurs (**non tenu**) : 5 sur 9 variantes exportées rendent le verdict de leur référence pour autant de passages avec la version 2 qu'avec la version 1; en dessous : ONNX Runtime INT8 (25 puis 24 sur 25), TensorRT FP16 (25 puis 24 sur 25), TensorRT INT8 (25 puis 24 sur 25), Core ML FP16 (25 puis 24 sur 25); ces variantes acceptent 4 puis 4 sur 5 pièces conformes, quand leur référence en accepte 4 puis 5. Cycle (tenu) : premier scénario du cycle, 16 évènements avec la version 1 et 16 avec la version 2, les mêmes aux mêmes fenêtres; second scénario du cycle, 10 évènements avec la version 1 et 10 avec la version 2, les mêmes aux mêmes fenêtres. Rapporté à côté, hors de la grille. Ablations, refaites avec la version 2 pour base : sur 29 lignes, 14 gardent les comptes de la version 1, 15 interceptent ou acceptent au moins une pièce de plus sans en perdre, 0 en perd. Suiveurs et cadences simulées : sur 24 lignes, 16 gardent les comptes de la version 1, 8 interceptent ou acceptent au moins une pièce de plus sans en perdre, 0 en perd. Moteurs exportés et références de leurs bancs : sur 12 lignes, 4 gardent les comptes de la version 1, 8 interceptent ou acceptent au moins une pièce de plus sans en perdre, 0 en perd. Second scénario, passages du test par pièce physique : modèle « réentraînée », pièces conformes : 4 puis 5 sur 5 passages acceptés. Lecture, selon la grille fixée avant la mesure : tenue pour la chaîne, pas partout.

Dans chaque case : version 1 · version 2.

| Passages jugés | Nombre | Seuil (validation) | Défectueuses interceptées | Conformes acceptées | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| test du découpage principal | 25 | 0,43 · 0,43 | 14 · 14 sur 20 | 4 · 5 sur 5 | 0,86 · 0,84 |
| test du pli 0 | 24 | 0,50 · 0,41 | 14 · 14 sur 20 | 4 · 4 sur 4 | 0,91 · 0,89 |
| test du pli 1 | 24 | 0,42 · 0,42 | 14 · 14 sur 20 | 3 · 4 sur 4 | 0,89 · 0,94 |
| test du pli 2 | 24 | 0,41 · 0,41 | 15 · 15 sur 20 | 4 · 4 sur 4 | 0,90 · 0,90 |
| test du pli 3 | 22 | 0,45 · 0,41 | 14 · 14 sur 20 | 2 · 2 sur 2 | 1,00 · 1,00 |
| flux du premier scénario du cycle, modèle « publiée » | 25 | 0,43 · 0,43 | 14 · 14 sur 20 | 4 · 5 sur 5 | — |
| flux du premier scénario du cycle, modèle « publiée », sous perturbation synthétique | 60 | 0,43 · 0,43 | 37 · 37 sur 52 | 8 · 8 sur 8 | — |
| flux du premier scénario du cycle, modèle « écourtée » | 25 | 0,60 · 0,60 | 15 · 15 sur 20 | 4 · 4 sur 5 | — |
| flux du premier scénario du cycle, modèle « déréglée » | 25 | 0,95 · 0,95 | 0 · 0 sur 20 | 5 · 5 sur 5 | — |
| flux du premier scénario du cycle, modèle « déréglée », sous perturbation synthétique | 60 | 0,95 · 0,95 | 3 · 3 sur 52 | 8 · 8 sur 8 | — |
| flux du second scénario du cycle, modèle « de départ » | 31 | 0,44 · 0,44 | 10 · 10 sur 26 | 4 · 4 sur 5 | — |
| flux du second scénario du cycle, modèle « réentraînée » | 25 | 0,43 · 0,43 | 14 · 14 sur 20 | 4 · 5 sur 5 | — |

| Cycle MLOps rejoué | Évènements | Les mêmes, aux mêmes fenêtres | Modèle en service à la fin | Pièces du flux |
| --- | ---: | --- | --- | ---: |
| premier scénario du cycle | 16 · 16 | oui | « publiée » · « publiée » | 435 · 435 |
| second scénario du cycle | 10 · 10 | oui | « réentraînée » · « réentraînée » | 330 · 330 |

Chaque ligne des ablations, des suiveurs et des moteurs, et les mesures de la porte de qualité, à côté de celles de la version 1 : [`comparaison.json`](../resultats/supervised_all/chaine_v2/comparaison.json).
<!-- fin:journal -->

**Agir.** Tenue pour la chaîne, pas partout. Aucune pièce n'est perdue, défectueuse ou conforme, nulle part où le dépôt rend un verdict, passages perturbés compris; l'inspection en ligne rejouée rend le verdict de l'évaluation, et les deux scénarios du cycle enchaînent les mêmes évènements. Le protocole fixait la suite pour cette lecture : dans le tableau, la ligne des pièces conformes acceptées passe à la version 2, et l'écart est écrit à côté d'elle. L'écart est du côté des moteurs exportés. Avec les variantes que le bloc nomme, le passage rétabli reste rejeté : elles ne perdent aucune pièce, elles restent où la version 1 les laissait. Des variantes Core ML qui tiennent le budget de cadence à l'étape 5, INT8 suit la version 2 et FP16 ne la suit pas. Les moteurs exportés restent donc présentés avec la version 1 tant qu'une étape n'a pas expliqué cet écart : le rapport compte les verdicts de chaque variante, il ne dit pas de combien son score dépasse le seuil. Les réserves de l'étape 7 valent toujours, et cette mesure en donne la portée. Les jugements rétablis sont tous le même enregistrement, retrouvé dans le test, dans un pli et dans le flux des deux scénarios. Sur la référence, il ne passe sous le seuil que de peu; avec une partie des variantes exportées en précision réduite, il reste rejeté. L'aire sous la courbe ROC par pièce baisse sur le test. Et la règle ne rétablit pas ce que d'autres modèles rejettent : dans le tableau, le modèle « écourtée » du premier scénario et le modèle de départ du second acceptent autant de pièces conformes avec la version 2 qu'avec la version 1. Ne sont pas refaits, et restent ceux de la version 1 : les latences, l'inspection en ligne mesurée avec les modèles et son écran enregistré, les vidéos et les animations, le tableau de sensibilité de la vigilance et la page du cycle. Aucun passage nouveau n'est jugé ici : ce sont les détections déjà publiées, relues avec une règle de plus.

Commits : protocole [`ccc4816`](https://github.com/ferchando85/VigieLigne/commit/ccc4816), code [`09d04df`](https://github.com/ferchando85/VigieLigne/commit/09d04df), résultats [`f4354ff`](https://github.com/ferchando85/VigieLigne/commit/f4354ff). Détail : le rapport [`comparaison.json`](../resultats/supervised_all/chaine_v2/comparaison.json), l'évaluation complète de la version 2, [`evaluation.json`](../resultats/supervised_all/chaine_v2/evaluation.json), et son protocole, [`configs/chaine_v2.toml`](../configs/chaine_v2.toml).

<a id="etape-10-la-latence-avec-core-ml-repetee" name="etape-10-la-latence-avec-core-ml-repetee"></a>

### Étape 10 : la latence avec Core ML, répétée

*8 décembre 2026*

**Planifier.** L'étape 5 a publié une seule exécution du banc, comme son protocole le prévoyait, sur une machine au repos dont les applications restaient ouvertes. Deux choses n'étaient donc pas connues : de combien la médiane et le 95e centile bougent d'une exécution à l'autre, et s'ils sont plus bas sur une machine qui ne fait que mesurer. Écrits avant la mesure : deux blocs de 5 répétitions, la machine dans son état ordinaire puis la machine dédiée; les mêmes fichiers de modèles pour les 10 répétitions, exportés une seule fois; les poids, les variantes, la référence et le budget de l'étape 5; les 10 répétitions publiées, sans en écarter ni en choisir; et une grille stricte, lue sur la variante que l'étape 5 cite. La machine dédiée n'y est dite plus rapide que si ses 5 valeurs passent toutes sous les 5 valeurs ordinaires, pour la médiane et pour le 95e centile : pour un chiffre, le hasard seul sépare complètement les deux blocs, dans un sens ou dans l'autre, 2 fois sur 252. Connu d'avance aussi : l'ordre des deux blocs n'est pas tiré au sort, la température n'est pas mesurée, et un écart plus petit que la dispersion d'une répétition à l'autre ne se verrait pas avec 5 répétitions.

**Réaliser.** Les modèles Core ML ont été exportés une seule fois, dans un dossier à eux, et chaque répétition a chargé ces mêmes fichiers : leur empreinte est dans [`modeles.json`](../resultats/supervised_all/coreml_repetitions/modeles.json). Les poids sont les fichiers publiés de la version poids-v1 : la commande les compare à leur empreinte publiée avant d'exporter. L'étape 5, d'après le dossier que son banc lit, avait lu les fichiers d'origine de l'entraînement : les mêmes tenseurs, comparés un à un le jour de cette mesure, avec d'autres métadonnées. Son rapport ne garde pas l'empreinte de ses poids et ces fichiers d'origine ne sont pas dans le dépôt : ce point ne s'y revérifie donc pas. Le bloc « ordinaire » a été mesuré d'abord, la machine comme elle était, ses applications ouvertes et personne au clavier; il n'a pas été noté si la recopie d'écran était active pendant ce bloc. Les applications ouvertes ont ensuite été fermées par une sortie normale, sans rien forcer : un navigateur et un gestionnaire de conteneurs. Les conteneurs de ce gestionnaire n'ont pas été relevés avant sa fermeture; ceux qui redémarrent seuls sont revenus à sa réouverture, après la mesure, et tournaient donc très probablement pendant le bloc « ordinaire ». Une autre application n'a pas accepté la demande de sortie et est restée ouverte, sans activité; des processus de fond du gestionnaire de conteneurs sont restés aussi, sans activité. Un premier bloc « dédié » a été lancé le pilote d'écran externe fermé lui aussi; l'agent de recopie d'écran, fermé de la même façon, avait été relancé aussitôt par le système. La personne à qui la machine appartient a demandé que l'affichage reste ouvert, et ce bloc a été interrompu avant sa fin. Comme le protocole le prévoit, ce qui en était mesuré reste publié à côté, [`dedie_abandonne_1.json`](../resultats/supervised_all/coreml_repetitions/dedie_abandonne_1.json), et aucune lecture n'en est tirée. Avant de refaire le bloc, une note datée a été ajoutée au protocole : l'état « dédié » garde l'affichage ouvert, et la comparaison porte donc sur les applications fermées, pas sur l'affichage. Le bloc « dédié » a alors été refait en entier, le pilote d'écran externe rouvert. Le bloc « ordinaire » avait été lancé quelques secondes après un essai court de la commande; le bloc « dédié » lu l'a été moins d'une minute après des tests et l'envoi de la note, et la charge moyenne relevée avant sa première répétition est la plus haute du bloc. Pendant les deux blocs lus, l'application qui pilote la mesure a regardé l'avancement de la même façon, à intervalles réguliers. La synthèse se refait à partir des deux blocs publiés, sans rien mesurer : `python scripts/banc_coreml_repete.py relire`. Trois éléments du bloc qui suit ont été ajoutés après la mesure : le compte des valeurs du bloc dédié de part et d'autre du bloc ordinaire, les chiffres des autres moteurs qui se séparent hors de la grille, et la charge moyenne, que la commande relevait déjà.

<!-- debut:journal repetitions -->
**Vérifier.** Sur Apple M4 Pro (processeur et moteur neuronal), 5 répétitions par état de la machine, toutes avec les mêmes fichiers de modèles. Latence de la chaîne, budget de 22,2 ms par image :

| Moteur | Médiane, machine ordinaire | Médiane, machine dédiée | 95e centile, machine ordinaire | 95e centile, machine dédiée | Répétitions où le budget est tenu |
| --- | --- | --- | --- | --- | --- |
| PyTorch (référence) | de 19,5 à 19,7 ms | de 19,9 à 20,0 ms | de 25,8 à 26,3 ms | de 26,3 à 26,4 ms | — |
| Core ML FP32 | de 34,2 à 35,8 ms | de 33,9 à 34,3 ms | de 39,0 à 40,6 ms | de 38,8 à 39,1 ms | 0 sur 10 |
| Core ML FP16 | de 14,3 à 14,9 ms | de 14,1 à 14,3 ms | de 19,4 à 19,9 ms | de 18,9 à 19,2 ms | 10 sur 10 |
| **Core ML INT8** | de 14,3 à 14,6 ms | de 14,1 à 15,1 ms | de 19,3 à 19,8 ms | de 19,0 à 20,1 ms | 10 sur 10 |

Le budget est tenu quand le 95e centile reste dessous et que les verdicts sont ceux de la référence de la même répétition, comme à l'étape 5. Core ML INT8 est la variante que l'étape 5 cite : la grille se lit sur elle. Médiane : les valeurs des deux blocs se chevauchent (sur les 5 valeurs du bloc dédié, 4 sont sous toutes celles du bloc ordinaire et 1 est au-dessus de toutes). 95e centile : les valeurs des deux blocs se chevauchent (sur les 5 valeurs du bloc dédié, 4 sont sous toutes celles du bloc ordinaire et 1 est au-dessus de toutes). Hors de la grille, 2 chiffres des autres moteurs se séparent d'un bloc à l'autre, sans chevauchement : la médiane de PyTorch (référence), plus haute sur la machine dédiée; le 95e centile de Core ML FP16, plus bas sur la machine dédiée. Aucune lecture n'en est tirée. Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : de 10,3 à 10,8 % sur la machine ordinaire, de 1,8 à 2,1 % sur la machine dédiée. Mémoire disponible : de 61,8 à 62,5 %, puis de 62,8 à 63,4 %. Processus : de 570 à 581, puis de 549 à 557. Charge moyenne sur 1 minute : de 2,28 à 4,84, puis de 1,73 à 3,85. D'une répétition à l'autre, chaque moteur a rendu les mêmes verdicts et les mêmes scores. La mesure de l'étape 5 pour cette variante, 14,4 ms à la médiane et 19,2 ms au 95e centile, tombe parmi les valeurs du bloc ordinaire pour la médiane et sous les valeurs du bloc ordinaire pour le 95e centile. Elle venait à la fin d'une exécution complète du banc, exports et mAP d'abord : aucune lecture n'en est tirée. Bloc ordinaire mesuré du 2026-12-08 18:06 au 2026-12-08 18:38, bloc dédié du 2026-12-08 19:07 au 2026-12-08 19:39. Lecture, selon la grille fixée avant la mesure : **pas de différence mesurable**. Pour la médiane comme pour le 95e centile de Core ML INT8, les valeurs des deux blocs se chevauchent.
<!-- fin:journal -->

**Agir.** Pas de différence mesurable. L'idée qu'une machine dédiée irait plus vite reste ouverte : la grille ne la confirme pas, et la mesure ne l'écarte pas. La grille est stricte, et le bloc écrit ce qu'elle recouvre : pour la médiane comme pour le 95e centile, toutes les valeurs du bloc dédié sauf une sont sous celles du bloc ordinaire. C'est la même répétition pour les deux chiffres, la dernière du bloc. Dans le rapport publié, son écart tient à la première étape de la chaîne seulement, et les trois autres moteurs, mesurés dans la même répétition, restent parmi les valeurs des autres répétitions; la cause n'est pas connue. Cette répétition compte comme les autres : le protocole n'en écarte aucune. S'il y a un gain à fermer les applications, il est de l'ordre de ce qui sépare deux répétitions, et 5 répétitions par bloc ne suffisent pas à le montrer : c'était une limite connue d'avance. Hors de la grille, des chiffres se séparent dans les deux sens : la médiane de la référence, mesurée sur le GPU, est plus haute sur la machine dédiée, et le 95e centile d'une autre variante y est plus bas. L'ordre des blocs n'est pas tiré au sort, et un écart de cette taille entre deux blocs peut venir d'autre chose que des applications fermées. La comparaison est aussi plus étroite que celle que le protocole annonçait d'abord : l'affichage est resté ouvert, une application et des processus de fond sont restés en place, et le système garde ses tâches de fond. Ce que la mesure établit se lit dans le tableau : de combien la médiane et le 95e centile bougent d'une répétition à l'autre, et un budget de cadence tenu à chaque répétition des deux blocs par les deux variantes qui le tenaient à l'étape 5. Comme le protocole le fixait, le tableau du journal garde la mesure de l'étape 5 et ajoute à côté la plus petite et la plus grande valeur des répétitions; le résumé du README n'est pas modifié. Cette mesure vaut pour cette machine, ce jour-là. Elle couvre l'inférence et le recadrage, une image à la fois : la chaîne n'est pas présentée comme temps réel.

Commits : protocole [`d8ed8ef`](https://github.com/ferchando85/VigieLigne/commit/d8ed8ef), code [`547fd20`](https://github.com/ferchando85/VigieLigne/commit/547fd20), note du protocole [`d5fd56d`](https://github.com/ferchando85/VigieLigne/commit/d5fd56d), résultats [`8e44baa`](https://github.com/ferchando85/VigieLigne/commit/8e44baa). Détail : la synthèse des deux blocs, [`synthese.json`](../resultats/supervised_all/coreml_repetitions/synthese.json), les 5 répétitions de chaque bloc, [`ordinaire.json`](../resultats/supervised_all/coreml_repetitions/ordinaire.json) et [`dedie.json`](../resultats/supervised_all/coreml_repetitions/dedie.json), les modèles mesurés, [`modeles.json`](../resultats/supervised_all/coreml_repetitions/modeles.json), le premier bloc « dédié », interrompu, [`dedie_abandonne_1.json`](../resultats/supervised_all/coreml_repetitions/dedie_abandonne_1.json), et le protocole, [`configs/latence_coreml_repetee.toml`](../configs/latence_coreml_repetee.toml).

<a id="etape-11-de-la-livraison-au-resultat-les-trois-cameras-ensemble" name="etape-11-de-la-livraison-au-resultat-les-trois-cameras-ensemble"></a>

### Étape 11 : de la livraison au résultat, les trois caméras ensemble

*10 décembre 2026*

**Planifier.** Les étapes 5 et 10 ont mesuré la chaîne une image à la fois : le banc donne une image, attend le résultat, donne la suivante. Sur la ligne, les trois caméras livrent au même instant, et une image attend dans la file pendant que la chaîne traite celle d'une autre caméra : ce temps d'attente, le banc image par image ne le voit pas. La remarque en a été faite après la publication de l'étape 5, et elle est juste. Écrits avant la mesure : le flux de l'inspection en direct rejoué, trois fils de caméra à 15 images par seconde; pour chaque image, l'attente dans la file, le calcul et le total, de la livraison au résultat, 95e centile compris, face au même budget de 22,2 ms; quatre traitements, Core ML INT8 et Core ML FP16 une image à la fois, les poids PyTorch une image à la fois, et les poids PyTorch par lots, soit l'inspection en direct de l'étape 0 remesurée; deux façons de livrer les images, au même instant, comme les caméras du jeu de données, et décalées d'un tiers de période, un contrôle simulé; 5 répétitions, dans un ordre tiré au sort avant toute mesure, toutes publiées; les modèles, les seuils et les verdicts de comparaison de l'étape 10; et une grille lue sur Core ML INT8 en arrivée simultanée, au 95e centile du total. Le budget y est dit tenu si ce 95e centile reste dans les 22,2 ms à chacune des 5 répétitions, sans image perdue et avec les verdicts que le moteur rend hors ligne; à défaut, le flux y est dit suivi si, aux mêmes conditions, ce 95e centile reste sous la période d'une caméra, 66,7 ms, à chacune. Connu d'avance aussi : trois images livrées ensemble et traitées l'une après l'autre à 14 ms environ, la troisième ne peut pas sortir avant 42 ms environ. Le budget par image n'était donc pas attendu une fois l'attente comptée : la mesure devait dire de combien il est dépassé, et si le flux est suivi sans perdre d'image. Connu d'avance encore : aucune caméra n'est branchée, des fils relisent les enregistrements du test, et le total part de leur livraison, sans l'exposition du capteur, le transfert ni le décodage. Le protocole : [`configs/latence_flux.toml`](../configs/latence_flux.toml), écrit avant le code.

**Réaliser.** La commande rejoue le flux de l'inspection en direct publiée, avec ses réglages, et note pour chaque image l'instant où le fil de sa caméra la livre, celui où la boucle la retire du tampon et celui où la chaîne rend son résultat. Chaque exécution, un traitement et une façon de livrer les images, a tourné dans un processus à elle, et les 40 exécutions ont suivi l'ordre écrit dans le protocole. Rien n'a été exporté : les modèles Core ML sont les fichiers de l'étape 10, les poids ceux de la version poids-v1, et avant chaque répétition la commande a comparé leur empreinte à celle que l'étape 10 a publiée. La machine était dans son état ordinaire : ses applications ouvertes, un gestionnaire de conteneurs et ses conteneurs en marche, aucun autre calcul lourd lancé. Personne n'a touché le clavier ni la souris pendant la mesure : le compteur d'inactivité que le système tient, lu avant et après, ne s'est pas remis à zéro. Un essai court de la commande, permis par le protocole, s'est terminé moins d'une minute avant la mesure : 2 passages, écrits hors des mesures publiées, dont aucune lecture n'est tirée. Pendant les deux premières exécutions de la première répétition, toutes deux avec les poids PyTorch par lots, l'application qui pilote la mesure a lancé quelques commandes légères pour vérifier que le processus tournait et lire son journal, puis elle a envoyé trois messages, le dernier pendant le début de la troisième exécution, avec les poids PyTorch une image à la fois. Cette troisième exécution, hors de la grille, donne le 95e centile le plus haut des cinq répétitions de sa combinaison : aucune lecture n'en est tirée. Ensuite, jusqu'à la fin, l'application a seulement vérifié toutes les 30 secondes que le processus existait encore. Aucune répétition n'a été interrompue et aucune exécution n'a échoué. Deux éléments du bloc qui suit ont été changés après la mesure. La phrase de la lecture « suivi » disait que chaque résultat sort avant l'image suivante de la même caméra, ce qu'un 95e centile n'établit pas : elle dit maintenant « 95 résultats sur 100 au moins ». Et le total le plus long de chaque répétition, que les rapports portaient déjà, y est ajouté. La synthèse se refait à partir des répétitions publiées, sans rien mesurer : `python scripts/banc_flux.py relire`. Chaque chiffre d'un rapport se recalcule à partir du détail publié à côté, image par image.

<!-- debut:journal flux -->
**Vérifier.** Sur Apple M4 Pro (processeur et moteur neuronal) pour Core ML et sur Apple M4 Pro (GPU Apple, MPS) pour les poids PyTorch, 5 répétitions, toutes avec les mêmes fichiers de modèles. Chacune rejoue les 25 passages de test comme le flux de trois caméras, pour chaque traitement et chaque façon de livrer les images. De la livraison de l'image au résultat, budget de 22,2 ms par image, une image par caméra toutes les 66,7 ms; chaque case donne la plus petite et la plus grande valeur des répétitions :

| Traitement | Arrivée des images | Attente dans la file, médiane | Calcul, médiane | Total, médiane | Total, 95e centile | Images écartées par le tampon | Répétitions avec les verdicts du moteur hors ligne | Lecture |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Core ML INT8, une image à la fois** | simultanée | 15,4 à 15,6 ms | 15,3 à 15,5 ms | 31,4 à 31,5 ms | 52,5 à 52,8 ms | aucune | 5 sur 5 | **suivi** |
| Core ML INT8, une image à la fois | décalée | 0,1 ms | 15,2 à 15,3 ms | 16,2 à 16,4 ms | 21,3 à 21,6 ms | aucune | 5 sur 5 | tenu |
| Core ML FP16, une image à la fois | simultanée | 15,4 à 15,8 ms | 15,3 à 15,5 ms | 31,4 à 31,8 ms | 52,4 à 53,1 ms | aucune | 5 sur 5 | suivi |
| Core ML FP16, une image à la fois | décalée | 0,1 ms | 15,2 à 15,3 ms | 16,3 à 16,4 ms | 21,3 à 21,6 ms | aucune | 5 sur 5 | tenu |
| PyTorch, une image à la fois | simultanée | 20,5 à 21,4 ms | 19,8 à 19,9 ms | 41,7 à 42,2 ms | 75,7 à 77,8 ms | aucune | 5 sur 5 | non suivi |
| PyTorch, une image à la fois | décalée | 3,8 à 7,5 ms | 20,1 à 20,2 ms | 26,1 à 29,7 ms | 67,6 à 73,1 ms | aucune | 5 sur 5 | non suivi |
| PyTorch, par lots de 3 images au plus | simultanée | 0,1 ms | 40,0 à 40,5 ms | 43,8 à 44,3 ms | 51,6 à 52,9 ms | aucune | 5 sur 5 | suivi |
| PyTorch, par lots de 3 images au plus | décalée | 19,7 à 19,9 ms | 28,8 à 29,2 ms | 49,0 à 49,9 ms | 83,0 à 84,8 ms | aucune | 5 sur 5 | non suivi |

Le total va de la livraison de l'image par le fil de la caméra au résultat de la chaîne pour cette image : l'attente dans la file, le calcul, et ce que la boucle fait entre les deux. Aucune image traitée n'est écartée des centiles. « Tenu » : aucune image perdue, les verdicts du moteur hors ligne et un 95e centile du total dans le budget, à chaque répétition. « Suivi » : aucune image perdue, les mêmes verdicts et un 95e centile du total sous 66,7 ms, à chaque répétition, sans que le budget tienne à chacune. La grille se lit sur Core ML INT8, une image à la fois, en arrivée simultanée : c'est le traitement que le budget suppose, et les caméras du jeu de données sont synchronisées. L'arrivée décalée est un contrôle simulé, hors de la grille. Pour cette combinaison, total à la médiane selon le rang de service de l'image parmi celles du même instant : première servie, 16,9 à 17,2 ms; deuxième, 32,2 à 32,6 ms; troisième, 48,1 à 48,8 ms. Images dont le total reste dans le budget : 878 à 890 sur 2 422 traitées. Total le plus long de chaque répétition : 60,5 à 62,4 ms. Le verdict d'une pièce sort, à la médiane, 510 à 517 ms après sa dernière image, par construction : ce délai n'entre pas dans le total par image. Une image à la fois, à l'étape 10, la médiane de ce moteur allait de 14,1 à 15,1 ms et son 95e centile de 19,0 à 20,1 ms. L'inspection en direct publiée à l'étape 0 (PyTorch, par lots de 3 images au plus) donnait 45,3 ms à la médiane et 53,3 ms au 95e centile, de la livraison au résultat. Les fils de caméra ont livré chaque image à l'instant prévu, à moins d'une demi-période près. Avant chaque répétition, la commande a relevé l'état de la machine. Processeur occupé : 7,1 à 25,0 %. Mémoire disponible : 50,0 à 52,3 %. Processus : 580 à 585. Répétitions mesurées du 2026-12-10 10:12 au 2026-12-10 11:15. Lecture, selon la grille fixée avant la mesure : **flux suivi, budget par image dépassé une fois l'attente comptée**. Pour Core ML INT8, une image à la fois, les trois caméras livrant au même instant, aucune image n'est perdue, les verdicts sont ceux que ce moteur rend hors ligne et le 95e centile du total (52,5 à 52,8 ms) reste sous la période d'une caméra (66,7 ms) à chacune des 5 répétitions : 95 résultats sur 100 au moins sortent avant l'image suivante de la même caméra. Ce 95e centile dépasse le budget de 22,2 ms par image à chacune des 5 répétitions.
<!-- fin:journal -->

**Agir.** Flux suivi, budget par image dépassé une fois l'attente comptée. Les trois caméras livrant au même instant, Core ML INT8 suit le flux : aucune image perdue, les verdicts qu'il rend hors ligne, et un total qui reste sous la période d'une caméra à chacune des 5 répétitions, au 95e centile comme pour l'image la plus lente. Le budget de 22,2 ms par image, tenu une image à la fois aux étapes 5 et 10, ne tient pas de la livraison au résultat : le 95e centile du total fait plus du double du budget à chaque répétition, et un peu plus d'une image sur trois seulement reste dedans. L'arithmétique l'annonçait, la mesure en donne la taille, rang par rang : la première image servie reste dans le budget à la médiane, la deuxième attend la première, la troisième attend les deux autres. Le calcul lui-même est un peu plus long dans le flux qu'une image à la fois : à chaque répétition, sa médiane dépasse la plus haute des médianes de l'étape 10. La mesure ne dit pas pourquoi; pendant que le moteur calcule, les fils des caméras décodent les images suivantes, et l'état relevé de la machine n'est pas celui de l'étape 10 : moins de mémoire disponible à chaque répétition. Le budget de cadence dit donc une chose et pas une autre. Il dit qu'un seul moteur traite les images des trois caméras aussi vite qu'elles arrivent, et la mesure le confirme : aucune image n'est écartée, et chaque résultat sort avant l'image suivante de la même caméra. Il ne dit pas que le résultat d'une image sort 22,2 ms après sa livraison : avec des caméras synchronisées et un traitement en série, ce n'est le cas, à la médiane, que de la première image servie. Le contrôle décalé montre d'où vient l'écart : les mêmes images, livrées un tiers de période l'une après l'autre, n'attendent presque plus, et le 95e centile du total repasse sous le budget à chacune des 5 répétitions, avec Core ML INT8 comme avec Core ML FP16. Ce contrôle est simulé : les caméras du jeu de données ne sont pas déclenchées ainsi, et rien n'en est conclu pour une ligne. Trois constats hors de la grille. Au 95e centile, Core ML INT8 une image à la fois ne fait pas mieux que l'inspection en direct de l'étape 0, par lots avec les poids PyTorch, remesurée ici : les valeurs des deux se chevauchent; l'écart est à la médiane, plus basse avec Core ML à chaque répétition. Les poids PyTorch une image à la fois ne suivent pas le flux selon la grille : leur 95e centile dépasse la période d'une caméra à chaque répétition, dans les deux façons de livrer, sans qu'une image soit écartée. Et par lots, livrer les images décalées n'aide pas : c'est le 95e centile le plus haut du tableau. Comme le protocole le fixait, le tableau du journal gagne une ligne, la ligne « Cadence » dit que ses chiffres valent pour une image à la fois, et le résumé du README n'est pas modifié. Cette mesure vaut pour cette machine, ce jour-là, dans son état ordinaire. Aucune caméra n'est branchée : le total part de la livraison par un fil qui relit un enregistrement, sans l'exposition du capteur, le transfert ni le décodage. La chaîne n'est pas présentée comme temps réel.

Commits : protocole [`9df533b`](https://github.com/ferchando85/VigieLigne/commit/9df533b), code [`542354f`](https://github.com/ferchando85/VigieLigne/commit/542354f), résultats [`8668bf5`](https://github.com/ferchando85/VigieLigne/commit/8668bf5). Détail : la synthèse des 5 répétitions, [`synthese.json`](../resultats/supervised_all/flux_cameras/synthese.json), les répétitions, de [`repetition_1.json`](../resultats/supervised_all/flux_cameras/repetition_1.json) à [`repetition_5.json`](../resultats/supervised_all/flux_cameras/repetition_5.json), avec pour chacune les trois durées de chaque image, de `detail_1.json.gz` à `detail_5.json.gz`, et le protocole, [`configs/latence_flux.toml`](../configs/latence_flux.toml).

## La suite

L'étape 12 est déclarée : la chaîne avec moins de pixels. L'étape 11 laisse une question ouverte : les trois caméras livrant ensemble, la troisième image servie attend le calcul des deux autres, et le budget par image ne tient pas de la livraison au résultat. Sans changer de machine ni de moteur, une façon de raccourcir chaque calcul n'a jamais été essayée : donner moins de pixels aux modèles. Depuis l'étape 0, l'étape 1 de la chaîne reçoit l'image entière réduite à 640 px et l'étape 2 un recadrage de 640 px, et toutes les mesures publiées gardent ces deux tailles. La mesure croise donc trois tailles pour chacune des deux étapes, 640, 480 et 320 px : neuf chaînes, avec les poids publiés, sans rien réentraîner, et avec Core ML INT8. Chacune passe une image à la fois sur la validation puis sur le test, comme aux étapes 5 et 10 : elle choisit son seuil sur la validation, et ses verdicts pour les passages de test se comparent à ceux de la chaîne à 640 px, mesurée dans la même répétition. Trois d'entre elles passent ensuite dans le flux des trois caméras, comme à l'étape 11. 5 répétitions, dans un ordre tiré au sort avant toute mesure, toutes publiées. La grille se lit sur une seule chaîne, nommée d'avance : l'étape 1 à 320 px, l'étape 2 inchangée. L'étape 1 ne fait que situer la pièce, et le recadrage est lu dans l'image d'origine : le défaut y garde les pixels qu'il a aujourd'hui, et c'est la chaîne où moins de pixels ne devrait rien coûter au verdict. Elle est dite plus rapide si elle rend tous les verdicts de la référence à chacune des 5 répétitions, et si sa médiane comme son 95e centile sont sous ceux de la référence à chaque répétition. Les huit autres chaînes sont jugées avec les mêmes conditions et montrées à côté; une chaîne plus légère qui garderait les verdicts du test ne serait pas adoptée ici : ce serait la choisir en regardant le test. Ce qui est connu d'avance : la chaîne lue ne raccourcit que la première des trois parties du calcul, et faire tenir trois calculs dans le budget demanderait que chacun tienne dans le tiers du budget; le budget par image n'est donc pas attendu de la livraison au résultat, et la mesure dira de combien on s'en rapproche. Avec un recadrage plus petit, un défaut a moins de pixels : des verdicts qui changent sont attendus pour les chaînes les plus légères. Un recadrage ajusté à la pièce plutôt que carré n'est pas essayé : avec des formes fixes, il demanderait un modèle par forme. La grille de lecture et tout ce qui précède sont fixés dans [`configs/moins_de_pixels.toml`](../configs/moins_de_pixels.toml), écrit avant le code.

<!-- debut:journal pixels -->
*À mesurer : les verdicts et la latence de la chaîne quand ses deux étapes reçoivent moins de pixels, une image à la fois puis les trois caméras ensemble (la sous-commande « exporter » d'abord).* Commande qui produit le fichier manquant : `python scripts/banc_pixels.py mesurer`
<!-- fin:journal -->

Deux autres pistes restent ouvertes après l'étape 11, sans être déclarées : un déclenchement décalé des caméras, que le contrôle simule sans le démontrer, et un traitement par lots avec Core ML, dont les modèles sont exportés ici pour une image à la fois. L'étape 9 laisse un écart ouvert : avec une partie des moteurs exportés, la version 2 ne rétablit pas le passage conforme, et l'expliquer serait une étape, déclarée à son tour. L'étape 8 ferme une piste pour la branche d'anomalies : ne noter que la pièce ne suffit pas à rétablir le passage conforme qu'elle rejette. Pour chaque étape à venir, le protocole entrera dans le dépôt avant le code, et le code avant la mesure.

Les pistes : [Prochaines étapes](resultats.md#prochaines-etapes).
