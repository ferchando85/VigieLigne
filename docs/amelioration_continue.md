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
| Pièces conformes acceptées | **4 sur 5** | inchangé | — |
| Cadence : budget de 22,2 ms par image | **tenu à la médiane, dépassé au 95e centile** : 19,9 ms à la médiane et 26,6 ms au 95e centile sur Apple M4 Pro (GPU Apple, MPS) avec PyTorch; 18,8 ms et 25,1 ms sur Tesla T4 avec TensorRT INT8 | **tenu, 95e centile compris**, sur Apple M4 Pro (processeur et moteur neuronal) avec Core ML INT8 : 14,4 ms à la médiane et 19,2 ms au 95e centile, et le verdict de la référence pour 25 sur 25 passages; inchangé sur Tesla T4 | [étape 5](#etape-5-le-budget-de-cadence-avec-core-ml) |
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

## La suite

L'étape 7 est déclarée : un défaut ne compte que s'il est sur la pièce. Depuis l'étape 0, la chaîne publiée rejette un passage conforme, enregistré avec des objets parasites sur le convoyeur, et les détections qui font ce rejet sont hors de la boîte de la pièce, à côté d'elle. Une règle qui les écarte existe depuis l'étape 0, comme variante d'ablation. Elle n'a pas été adoptée sur la foi du test : elle est jugée ici dans les 4 plis officiels, avec d'autres modèles, et une seule pièce défectueuse perdue l'écarte. Son protocole, [`configs/defaut_sur_la_piece.toml`](../configs/defaut_sur_la_piece.toml), est entré dans le dépôt avant sa commande, et sa commande avant la mesure.

<!-- debut:journal position -->
*À mesurer : la règle « un défaut ne compte que s'il est sur la pièce », dans les 4 plis officiels.* Commande qui produit le fichier manquant : `python scripts/defaut_sur_la_piece.py`
<!-- fin:journal -->

Les pistes : [Prochaines étapes](resultats.md#prochaines-etapes).
