# VigieLigne : inspection vidéo multi-caméra de pièces sur convoyeur

**VigieLigne inspecte chaque pièce qui passe sur un convoyeur. Trois caméras la filment; le système la repère, la suit d'une image à l'autre, cherche ses défauts sur un gros plan, puis rend un seul verdict par pièce : OK, NOK ou « non concluant ».**

<!-- debut:medias presentation -->
[![Présentation du projet en vidéo](docs/medias/presentation.jpg)](https://youtu.be/K0pbDxGmwhU)
<!-- fin:medias -->

[Ce que fait VigieLigne](#ce-que-fait-vigieligne) · [Comment ça marche](#comment-ca-marche) · [Voir le système fonctionner](#voir-le-systeme-fonctionner) · [Résultats](#resultats) · [Cycle MLOps](#apres-le-deploiement-le-cycle-mlops) · [Essayer](#essayer-le-projet) · [Documentation](#documentation) · [Amélioration continue](#amelioration-continue-le-projet-etape-par-etape)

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
| Inspection en direct avec le traitement adopté à l'[étape 22](docs/amelioration_continue.md#etape-22-ladoption-du-traitement) : Core ML INT8, une copie par caméra, sur Apple M4 Pro (processeur et moteur neuronal) | 2 422 images inspectées sur 2 422 livrées, latence médiane de bout en bout 13 ms, 15 ms au 95e centile; 25 sur 25 verdicts identiques au calcul hors ligne |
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

<a id="amelioration-continue-le-projet-etape-par-etape" name="amelioration-continue-le-projet-etape-par-etape"></a>

## Amélioration continue : le projet, étape par étape

Les sections plus haut décrivent le point de départ et où en sont les chiffres. Celle-ci montre le chemin, une étape à la fois, dans l'ordre où elles ont été faites. Chaque étape suit la même discipline : une question, un protocole entré dans le dépôt avant la mesure, puis le résultat publié tel qu'il sort, y compris quand il contredit l'hypothèse. Les figures et les chiffres sont tirés des fichiers de mesures par le code, jamais écrits à la main. Chaque nouvelle étape s'ajoute à la suite, sous les précédentes. Le journal complet, avec chaque protocole : [docs/amelioration_continue.md](docs/amelioration_continue.md).

<!-- debut:avancees chemin -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/bilan_sombre.png">
  <img alt="Le chemin parcouru : chaque étape du journal et la lecture de sa mesure" src="docs/medias/journal/bilan.png" width="720">
</picture>
<!-- fin:avancees -->

### Étape 1 : le modèle est surveillé après le déploiement

*4 décembre 2026.* **La question.** Un modèle en service peut se dégrader sans bruit. Le système le voit-il seul, et retire-t-il seul une version dégradée?

<!-- debut:avancees etape1 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape1_sombre.png">
  <img alt="Le scénario du cycle fenêtre par fenêtre : dérive repérée, alerte, version refusée, retour arrière" src="docs/medias/journal/etape1.png" width="720">
</picture>

**Mesuré**, sur un scénario rejoué en laboratoire (25 fenêtres de 15 pièces). La dérive des images est repérée sans étiquette dès la fenêtre 5 : alerte à la fenêtre 6, demande de réentraînement à la fenêtre 7. La porte de qualité refuse une version insuffisante avant la fenêtre 16. Une version dégradée, promue à dessein avant la fenêtre 18, est retirée sans intervention à la fin de la fenêtre 20.
<!-- fin:avancees -->

**La décision.** Adopté : le cycle fait partie du projet. Il reste une démonstration de laboratoire, pas une vigilance en production. [Le détail dans le journal](docs/amelioration_continue.md#etape-1-le-modele-est-surveille-apres-le-deploiement).

### Étape 2 : des chiffres que chacun peut vérifier

*5 et 6 décembre 2026.* **La question.** Un lecteur peut-il refaire les mesures sans entraîner, et lire partout le même nombre écrit de la même façon?

<!-- debut:avancees etape2 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape2_sombre.png">
  <img alt="Schéma : les poids publiés, leur empreinte vérifiée, puis les mesures refaites sans entraîner" src="docs/medias/journal/etape2.png" width="720">
</picture>

**Publié.** 2 versions de poids (`poids-v1` et `poids-v2`), 9 fichiers, 49 Mo en tout, chacun avec son empreinte SHA-256. `python scripts/telecharger_poids.py` refuse un fichier dont l'empreinte ne correspond pas, et les pages écrivent chaque grandeur avec une seule précision.
<!-- fin:avancees -->

**La décision.** Adopté. Depuis, des poids publiés ne sont jamais remplacés : une nouvelle version s'ajoute à côté. [Le détail dans le journal](docs/amelioration_continue.md#etape-2-des-chiffres-que-chacun-peut-verifier).

### Étape 3 : le cycle réentraîne pour de bon

*6 et 7 décembre 2026.* **La question.** À l'étape 1, la demande de réentraînement restait sans suite. Quand un type de défaut jamais vu arrive en service, le cycle le remarque-t-il, réentraîne-t-il, et la nouvelle version passe-t-elle la porte de qualité?

<!-- debut:avancees etape3 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape3_sombre.png">
  <img alt="Les pièces au défaut jamais vu : acceptées par le modèle de départ, rejetées par la version réentraînée" src="docs/medias/journal/etape3.png" width="720">
</picture>

**Mesuré**, sur un scénario rejoué en laboratoire (18 fenêtres). Un défaut jamais vu arrive (vis manquante) : le modèle de départ accepte 27 des 29 pièces qui le portent. Le cycle le remarque (alerte à la fenêtre 6), demande un réentraînement (fenêtre 7) et le lance lui-même. La version réentraînée passe la porte de qualité et entre en service avant la fenêtre 9 : elle accepte 0 sur 55 de ces pièces.

<p align="center">
  <a href="docs/medias/journal/etape3_reentrainement.mp4"><img src="docs/medias/journal/etape3_reentrainement.webp" alt="Le cycle réentraîne pour de bon" width="48%"></a>
  <a href="docs/medias/journal/etape3_poids_v2.mp4"><img src="docs/medias/journal/etape3_poids_v2.webp" alt="Les chiffres du cycle se vérifient sans entraîner" width="48%"></a>
</p>

[▶ Le cycle réentraîne pour de bon, en vidéo (40 s)](docs/medias/journal/etape3_reentrainement.mp4) · [▶ Les chiffres du cycle se vérifient sans entraîner, en vidéo (40 s)](docs/medias/journal/etape3_poids_v2.mp4) · montages faits à part
<!-- fin:avancees -->

**La décision.** Adopté : la version réentraînée est promue par le cycle. Les pièces qui arrivent sont des passages retenus d'avance, pas des pièces réellement nouvelles, et le cycle a relancé la même recette sur les mêmes passages : ce n'est pas un modèle amélioré. [Le détail dans le journal](docs/amelioration_continue.md#etape-3-le-cycle-reentraine-pour-de-bon).

### Étape 4 : une branche d'anomalies pour le défaut jamais vu

*7 décembre 2026.* **La question.** La chaîne accepte toutes les pièces à marque d'encre, un défaut absent de l'entraînement. Une branche qui n'apprend que des pièces conformes les intercepte-t-elle?

<!-- debut:avancees etape4 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape4_sombre.png">
  <img alt="Ce que la branche d'anomalies PatchCore rejette, et où tombe sa zone la plus anormale" src="docs/medias/journal/etape4.png" width="720">
</picture>

**Mesuré.** PatchCore rejette la pièce à marque d'encre à 6 de ses 6 passages, et 3 des 5 passages conformes du test. Sur les 18 images qui font le score de la pièce, la zone la plus anormale touche l'encre dans 1. Lecture, selon la grille fixée avant la mesure : **résultat partagé**.
<!-- fin:avancees -->

**La décision.** Hypothèse écartée sous cette forme : la branche rejette la pièce sans regarder l'encre, et rejette aussi des pièces conformes. Elle n'entre pas dans la chaîne, et les chiffres du point de départ ne changent pas. [Le détail dans le journal](docs/amelioration_continue.md#etape-4-une-branche-danomalies-pour-le-defaut-jamais-vu).

### Étape 5 : le budget de cadence avec Core ML

*7 décembre 2026.* **La question.** Depuis le point de départ, la chaîne tient le budget de cadence à la médiane et le dépasse au 95e centile. Sur la machine de développement, les mêmes poids, exécutés par Core ML, tiennent-ils le budget au 95e centile sans changer un seul verdict?

<!-- debut:avancees etape5 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape5_sombre.png">
  <img alt="Latence de la chaîne avec PyTorch et avec Core ML, face au budget de cadence" src="docs/medias/journal/etape5.png" width="720">
</picture>

**Mesuré**, sur Apple M4 Pro (processeur et moteur neuronal), pour un budget de 22,2 ms par image. Core ML INT8 : 14,4 ms à la médiane et 19,2 ms au 95e centile, contre 19,3 ms et 26,0 ms pour la référence PyTorch remesurée dans la même exécution; le verdict de la référence pour 25 sur 25 passages de test. Lecture, selon la grille fixée avant la mesure : **budget tenu**.

<p align="center">
  <a href="docs/medias/journal/etape5_core_ml.mp4"><img src="docs/medias/journal/etape5_core_ml.webp" alt="Le budget de cadence avec Core ML" width="360"></a>
</p>

[▶ Le budget de cadence avec Core ML, en vidéo (40 s)](docs/medias/journal/etape5_core_ml.mp4) · montage fait à part
<!-- fin:avancees -->

**La décision.** Hypothèse confirmée sur cette machine, une image à la fois. Rien n'a été remesuré sur le GPU NVIDIA, et les poids publiés restent les fichiers PyTorch. [Le détail dans le journal](docs/amelioration_continue.md#etape-5-le-budget-de-cadence-avec-core-ml).

### Étape 6 : le défaut jamais vu avec Dinomaly

*8 décembre 2026.* **La question.** À l'étape 4, la branche rejette la pièce à marque d'encre presque sans jamais regarder l'encre. Une méthode plus récente, Dinomaly, sépare-t-elle mieux la marque du reste de la pièce?

<!-- debut:avancees etape6 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape6_sombre.png">
  <img alt="PatchCore puis Dinomaly : pièces conformes rejetées et images où l'encre est touchée" src="docs/medias/journal/etape6.png" width="720">
</picture>

**Mesuré.** Dinomaly rejette la pièce à marque d'encre à 6 de ses 6 passages, et 1 des 5 passages conformes du test. Sur les 18 images qui font le score de la pièce, la zone la plus anormale touche l'encre dans 18. À l'étape 4 : 3 des 5 passages conformes rejetés, et l'encre touchée dans 1 image sur 18. Lecture, selon la grille fixée avant la mesure : **résultat partagé**.

<p align="center">
  <a href="docs/medias/journal/etape6_dinomaly.mp4"><img src="docs/medias/journal/etape6_dinomaly.webp" alt="Dinomaly face à la marque d'encre" width="360"></a>
</p>

[▶ Dinomaly face à la marque d'encre, en vidéo (40 s)](docs/medias/journal/etape6_dinomaly.mp4) · montage fait à part
<!-- fin:avancees -->

**La décision.** Confirmé sur le contrôle de l'encre, pas sur la grille : celle-ci n'admet aucune pièce conforme rejetée sur le test. Dinomaly n'entre pas dans la chaîne. Déplacer le seuil pour sauver cette pièce serait s'ajuster au test : ce n'est pas fait. [Le détail dans le journal](docs/amelioration_continue.md#etape-6-le-defaut-jamais-vu-avec-dinomaly).

### Étape 7 : un défaut ne compte que s'il est sur la pièce

*8 décembre 2026.* **La question.** Depuis le point de départ, la chaîne rejette un passage conforme du test, enregistré avec des objets parasites sur le convoyeur : les détections qui font le rejet sont à côté de la pièce. Ne compter un défaut que s'il est sur la pièce rétablit-il ce passage sans perdre une pièce défectueuse?

<!-- debut:avancees etape7 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape7_sombre.png">
  <img alt="Schéma de la règle : un défaut ne compte que s'il est sur la pièce, et ce qu'elle change dans les plis" src="docs/medias/journal/etape7.png" width="720">
</picture>

**Mesuré**, dans les 4 plis officiels, sans rien réentraîner. Pièces défectueuses interceptées : 57 sur 80 sans la règle, 57 sur 80 avec elle. Passages conformes rejetés : 1 sur 14 sans la règle, 0 sur 14 avec elle. Lecture, selon la grille fixée avant la mesure : **règle confirmée**.
<!-- fin:avancees -->

**La décision.** Règle confirmée dans les plis, et pas adoptée dans cette étape : le protocole le fixait d'avance. Elle est proposée pour une version 2 de la chaîne, mesurée à l'étape 9. [Le détail dans le journal](docs/amelioration_continue.md#etape-7-un-defaut-ne-compte-que-sil-est-sur-la-piece).

### Étape 8 : la branche d'anomalies ne note que la pièce

*8 décembre 2026.* **La question.** Dinomaly rejette le même passage conforme que la chaîne. Ce qui le fait rejeter est-il dans le reste de la boîte, autour de la pièce?

<!-- debut:avancees etape8 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape8_sombre.png">
  <img alt="Le score du passage conforme rejeté, avec la boîte puis avec le seul contour de la pièce, face au seuil" src="docs/medias/journal/etape8.png" width="720">
</picture>

**Mesuré**, sur le passage conforme que la branche rejette. En ne notant que la pièce, son score passe de 0,30 à 0,21, pour un seuil de 0,20 : il reste rejeté. Aucun verdict du test ne change. Lecture, selon la grille fixée avant la mesure : **cause non confirmée**.
<!-- fin:avancees -->

**La décision.** Cause non confirmée : c'est une limite trouvée, et elle reste écrite avec sa mesure. Ce qui entoure la pièce pèse dans ce rejet, sans suffire à l'expliquer. La branche reste hors de la chaîne. [Le détail dans le journal](docs/amelioration_continue.md#etape-8-la-branche-danomalies-ne-note-que-la-piece).

### Étape 9 : la chaîne, version 2

*8 décembre 2026.* **La question.** La règle de l'étape 7 peut-elle devenir la version 2 de la chaîne partout où le dépôt rend un verdict : l'évaluation, les plis, les ablations, les moteurs exportés, l'inspection en ligne et le cycle?

<!-- debut:avancees etape9 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape9_sombre.png">
  <img alt="Version 1 puis version 2 de la chaîne : pièces conformes acceptées, pièces défectueuses, moteurs exportés" src="docs/medias/journal/etape9.png" width="720">
</picture>

**Mesuré**, sans rien réentraîner. Sur le test, la version 2 accepte 5 sur 5 pièces conformes (version 1 : 4) et intercepte 14 sur 20 pièces défectueuses (version 1 : 14). Sur 370 jugements comparés partout où le dépôt rend un verdict, aucune pièce n'est perdue. Du côté des moteurs exportés, 5 sur 9 variantes rétablissent le passage conforme. Lecture, selon la grille fixée avant la mesure : **tenue pour la chaîne, pas partout**.
<!-- fin:avancees -->

**La décision.** Tenue pour la chaîne, pas partout : aucune pièce n'est perdue, mais une partie des moteurs exportés ne suit pas. L'écart est écrit à côté du résultat, et l'expliquer serait une étape, déclarée à son tour. [Le détail dans le journal](docs/amelioration_continue.md#etape-9-la-chaine-version-2).

### Étape 10 : la latence avec Core ML, répétée

*8 décembre 2026.* **La question.** L'étape 5 a publié une seule exécution. De combien ses chiffres bougent-ils d'une exécution à l'autre, et sont-ils plus bas sur une machine qui ne fait que mesurer?

<!-- debut:avancees etape10 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape10_sombre.png">
  <img alt="La médiane et le 95e centile de chaque répétition, machine ordinaire et machine dédiée, face au budget" src="docs/medias/journal/etape10.png" width="720">
</picture>

**Mesuré**, 5 répétitions par état de la machine, avec Core ML INT8. Médiane : 14,3 à 14,6 ms sur la machine ordinaire, 14,1 à 15,1 ms sur la machine dédiée. 95e centile : 19,3 à 19,8 ms, puis 19,0 à 20,1 ms. Le budget de 22,2 ms par image est tenu à 10 sur 10 répétitions. Lecture, selon la grille fixée avant la mesure : **pas de différence mesurable**.
<!-- fin:avancees -->

**La décision.** Pas de différence mesurable : l'idée qu'une machine dédiée irait plus vite reste ouverte, ni confirmée ni écartée. Le chiffre de l'étape 5 n'est pas réécrit : la plage des répétitions s'écrit à côté de lui. [Le détail dans le journal](docs/amelioration_continue.md#etape-10-la-latence-avec-core-ml-repetee).

### Étape 11 : de la livraison au résultat, les trois caméras ensemble

*10 décembre 2026.* **La question.** Les étapes 5 et 10 ont mesuré la chaîne une image à la fois. Sur la ligne, les trois caméras livrent au même instant, et une image attend pendant que la chaîne traite celle d'une autre caméra. Que devient le budget quand on compte cette attente?

<!-- debut:avancees etape11 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape11_sombre.png">
  <img alt="Trois images livrées au même instant : ce que chacune attend selon son rang de service, face au budget" src="docs/medias/journal/etape11.png" width="720">
</picture>

**Mesuré**, 5 répétitions, avec Core ML INT8, une image à la fois, les trois caméras livrant au même instant. Total à la médiane selon le rang de service de l'image : première servie, 16,9 à 17,2 ms; deuxième, 32,2 à 32,6 ms; troisième, 48,1 à 48,8 ms. 95e centile du total : 52,5 à 52,8 ms, pour un budget de 22,2 ms par image et une image par caméra toutes les 66,7 ms. Aucune image perdue. Contrôle simulé, caméras décalées : 21,3 à 21,6 ms au 95e centile, sans rien conclure pour une ligne réelle. Lecture, selon la grille fixée avant la mesure : **flux suivi, budget par image dépassé une fois l'attente comptée**.
<!-- fin:avancees -->

**La décision.** Le moteur suit le flux des trois caméras sans perdre d'image, mais le budget par image, tenu une image à la fois, ne tient pas de la livraison au résultat. La question reste ouverte : c'est l'objet de l'étape 12. [Le détail dans le journal](docs/amelioration_continue.md#etape-11-de-la-livraison-au-resultat-les-trois-cameras-ensemble).

### Étape 12 : la chaîne avec moins de pixels

*16 décembre 2026.* **La question.** Sans changer de machine ni de moteur, donner moins de pixels aux modèles raccourcit-il le calcul sans changer un seul verdict? La grille se lit sur une seule chaîne, nommée avant la mesure.

<!-- debut:avancees etape12 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape12_sombre.png">
  <img alt="La chaîne avec moins de pixels à côté de sa référence, face au budget" src="docs/medias/journal/etape12.png" width="720">
</picture>

**Mesuré**, 5 répétitions, avec Core ML INT8, sans rien réentraîner. Avec l'étape 1 de la chaîne à 320 px et l'étape 2 inchangée : médiane de 11,1 à 11,4 ms contre 14,2 à 14,6 ms pour la chaîne à 640 px, 95e centile de 16,0 à 16,2 ms contre 19,1 à 19,6 ms; les 25 verdicts de la référence à chaque répétition. Les trois caméras ensemble, le 95e centile du total va de 45,8 à 46,2 ms, pour un budget de 22,2 ms par image. Lecture, selon la grille fixée avant la mesure : **plus rapide, mêmes verdicts, budget dépassé de la livraison au résultat**.
<!-- fin:avancees -->

**La décision.** La chaîne nommée d'avance est plus rapide, avec les mêmes verdicts : le journal le note. Le budget par image reste dépassé de la livraison au résultat. La chaîne publiée garde sa taille d'image : en changer serait une étape à part. Aucune autre chaîne n'est adoptée : ce serait choisir en regardant le test. [Le détail dans le journal](docs/amelioration_continue.md#etape-12-la-chaine-avec-moins-de-pixels).

### Étape 13 : la chaîne à 320 px dans les plis

*16 décembre 2026.* **La question.** La chaîne la plus rapide de l'étape 12, les deux étapes à 320 px, changeait des verdicts sur le test. Jugée par les modèles des 4 plis officiels, perd-elle une pièce que la chaîne à 640 px intercepte ou accepte?

<!-- debut:avancees etape13 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape13_sombre.png">
  <img alt="Dans les plis : ce que la chaîne à 320 px intercepte et accepte, à côté de la chaîne à 640 px" src="docs/medias/journal/etape13.png" width="720">
</picture>

**Mesuré**, dans les 4 plis officiels, avec Core ML INT8, sans rien réentraîner : d'autres modèles jugent. Les 20 passages défectueux y sont jugés 80 fois en tout : la chaîne à 640 px les intercepte 57 fois, les deux étapes à 320 px 58 fois; 1 pièce défectueuse est perdue, 2 de plus sont interceptées. Passages conformes acceptés : 13 sur 14, puis 13 sur 14; 1 est perdu, 1 de plus est accepté. Lecture, selon la grille fixée avant la mesure : **chaîne à 320 px non confirmée**.
<!-- fin:avancees -->

**La décision.** La chaîne à 320 px n'est pas proposée : la chaîne publiée garde 640 px. Une seule pièce perdue suffisait. Les défauts appris restent tous interceptés; ce qui bouge, c'est la marque d'encre, jamais vue à l'entraînement, et un passage conforme, rejeté à 320 px. [Le détail dans le journal](docs/amelioration_continue.md#etape-13-la-chaine-a-320-px-dans-les-plis).

### Étape 14 : le détecteur de défauts réentraîné à 320 px

*18 décembre 2026.* **La question.** À l'étape 13, la chaîne à 320 px perdait une pièce défectueuse et un passage conforme, avec des détecteurs entraînés à 640 px. Son étape 2 réentraînée à 320 px, même recette et même graine, en perd-elle encore?

<!-- debut:avancees etape14 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape14_sombre.png">
  <img alt="Ce que la chaîne à 320 px intercepte et accepte, sans réentraînement puis avec son étape 2 réentraînée, à côté de la chaîne à 640 px" src="docs/medias/journal/etape14.png" width="720">
</picture>

**Mesuré**, dans 5 découpages, les 4 plis officiels et le découpage principal, avec Core ML INT8 : l'étape 2 y est réentraînée à 320 px, avec la recette de 640 px. Les 20 passages défectueux y sont jugés 100 fois en tout : la chaîne à 640 px les intercepte 71 fois; à 320 px, 74 fois sans réentraînement (1 perdue) et 71 fois avec l'étape 2 réentraînée (1 perdue). Les 14 passages conformes y sont jugés 19 fois : acceptés 17 fois à 640 px; à 320 px, 18 fois sans réentraînement (1 perdu) et 19 fois avec l'étape 2 réentraînée (aucun perdu). Lecture, selon la grille fixée avant la mesure : **chaîne à 320 px réentraînée non confirmée**.
<!-- fin:avancees -->

**La décision.** La chaîne à 320 px n'est pas proposée : la chaîne publiée garde 640 px. Le réentraînement efface une des deux pertes, le passage conforme, et laisse l'autre : une marque d'encre, jamais vue à l'entraînement. Les défauts appris restent tous interceptés. [Le détail dans le journal](docs/amelioration_continue.md#etape-14-le-detecteur-de-defauts-reentraine-a-320-px).

### Étape 15 : les trois images d'un instant en un seul appel

*18 décembre 2026.* **La question.** Les trois caméras livrent ensemble, et la chaîne traite leurs images l'une après l'autre : la troisième attend les deux autres. Données au moteur en un seul appel, avec les mêmes fichiers de modèles, ont-elles leur résultat plus tôt?

<!-- debut:avancees etape15 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape15_sombre.png">
  <img alt="Le total d'une image, de sa livraison au résultat : une image à la fois, puis les images d'un instant en un seul appel, face au budget" src="docs/medias/journal/etape15.png" width="720">
</picture>

**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant. Les images d'un même instant données au moteur en un seul appel : 95e centile du total de 51,6 à 52,4 ms, contre 52,3 à 52,5 ms une image à la fois, dans les mêmes répétitions, pour un budget de 22,2 ms par image; médiane de 47,1 à 47,5 ms, contre 30,6 à 31,1 ms. Aucune image perdue. Aux instants où les 3 caméras ont livré une image, hors de la grille : 52,0 à 52,9 ms au 95e centile, contre 52,5 à 52,7 ms. Lecture, selon la grille fixée avant la mesure : **pas plus court en un seul appel**.
<!-- fin:avancees -->

**La décision.** Le traitement en un seul appel n'est pas proposé : l'inspection en direct ne change pas. Avec ces fichiers, un lot de trois images coûte presque trois calculs d'une image. Les trois résultats sortent ensemble, quand le troisième sortait déjà : les deux premiers perdent leur avance. [Le détail dans le journal](docs/amelioration_continue.md#etape-15-les-trois-images-dun-instant-en-un-seul-appel).

### Étape 16 : un modèle exporté pour un lot de trois images

*19 décembre 2026.* **La question.** En un seul appel, les modèles exportés pour une image calculent trois fois. Exportés pour recevoir les trois images d'un instant dans une seule entrée, rendent-ils leurs résultats plus tôt?

<!-- debut:avancees etape16 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape16_sombre.png">
  <img alt="Le total d'une image, de sa livraison au résultat : une image à la fois, puis avec chacun des deux modèles exportés pour trois images, face au budget" src="docs/medias/journal/etape16.png" width="720">
</picture>

**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. Une image à la fois : 52,2 à 52,5 ms, puis 30,7 à 31,0 ms. Modèle exporté pour 3 images, traversé ensemble : 42,4 à 42,9 ms, puis 34,0 à 34,2 ms (**non suivi**, verdicts changés). Modèle exporté pour 3 images, traversé à tour de rôle : 38,6 à 39,7 ms, puis 33,7 à 34,0 ms (**plus court, budget dépassé**). Aucune image perdue. Aux instants où les 3 caméras ont livré une image, hors de la grille, 95e centile : 52,4 à 52,6 ms pour la référence, puis 43,4 à 44,0 ms et 38,6 à 39,6 ms. Lecture, selon la grille fixée avant la mesure : **plus court avec un modèle exporté pour trois images, budget dépassé**.
<!-- fin:avancees -->

**La décision.** L'export où chaque image traverse le réseau à son tour est proposé pour l'inspection en direct avec Core ML : mêmes verdicts, et le lot coûte moins que deux calculs d'une image. L'adopter serait une autre étape. L'export où les trois images traversent ensemble fausse des sorties : il n'est pas proposé. [Le détail dans le journal](docs/amelioration_continue.md#etape-16-un-modele-exporte-pour-un-lot-de-trois-images).

### Étape 17 : une copie du moteur par caméra

*19 décembre 2026.* **La question.** Une seule copie des deux modèles sert les trois caméras : à chaque instant, une image attend le calcul des autres. Si chaque caméra a sa copie, les résultats sortent-ils plus tôt?

<!-- debut:avancees etape17 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape17_sombre.png">
  <img alt="Le total d'une image, de sa livraison au résultat : une seule copie du moteur, puis une copie par caméra, dans trois fils et dans trois processus, face au budget" src="docs/medias/journal/etape17.png" width="720">
</picture>

**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. Une seule copie du moteur : 52,1 à 53,2 ms, puis 30,8 à 31,2 ms. Une copie par caméra, dans trois fils : 42,7 à 43,2 ms, puis 32,0 à 32,3 ms (**plus court, budget dépassé**). Une copie par caméra, dans trois processus : 27,2 à 27,7 ms, puis 20,9 à 21,1 ms (**plus court, budget dépassé**). Aucune image perdue. Aux instants où les 3 caméras ont livré une image, hors de la grille, 95e centile : 52,4 à 53,4 ms pour la référence, puis 42,8 à 43,4 ms et 27,1 à 27,6 ms. Lecture, selon la grille fixée avant la mesure : **plus court avec une copie du moteur par caméra, budget dépassé**.
<!-- fin:avancees -->

**La décision.** Une copie du moteur par caméra, dans trois processus, est proposée pour l'inspection en direct avec Core ML : mêmes verdicts, mêmes scores, et le 95e centile du total réduit de près de moitié. Le budget n'est pas tenu : le calcul d'une image s'allonge quand les trois copies travaillent ensemble. L'adopter serait une autre étape. [Le détail dans le journal](docs/amelioration_continue.md#etape-17-une-copie-du-moteur-par-camera).

### Étape 18 : une copie du moteur par caméra, avec l'étape 1 à 320 px

*21 décembre 2026.* **La question.** Une copie du moteur par caméra sort les résultats plus tôt; avec une seule copie, l'étape 1 à 320 px calcule plus vite, avec les mêmes verdicts. Ensemble, sortent-ils encore plus tôt?

<!-- debut:avancees etape18 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape18_sombre.png">
  <img alt="Le total d'une image, de sa livraison au résultat, avec une copie du moteur par caméra : la chaîne à 640 px, puis l'étape 1 à 320 px, face au budget" src="docs/medias/journal/etape18.png" width="720">
</picture>

**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. Une copie par caméra, chaîne à 640 px : 27,4 à 27,8 ms, puis 21,2 à 21,5 ms. Une copie par caméra, étape 1 à 320 px : 24,6 à 24,8 ms, puis 17,9 à 18,2 ms (**plus court, budget dépassé**). Aucune image perdue. Aux instants où les 3 caméras ont livré une image, hors de la grille, 95e centile : 27,4 à 27,6 ms pour la référence, puis 24,5 à 24,7 ms. Lecture, selon la grille fixée avant la mesure : **plus court avec l'étape 1 à 320 px, budget dépassé**.
<!-- fin:avancees -->

**La décision.** Ce traitement est proposé pour l'inspection en direct avec Core ML, à la place de la copie à 640 px : mêmes verdicts, 95e centile du total réduit d'un dixième environ. Le budget n'est pas tenu. L'adopter serait une autre étape, qui jugerait d'abord cette chaîne dans les plis. [Le détail dans le journal](docs/amelioration_continue.md#etape-18-une-copie-du-moteur-par-camera-avec-letape-1-a-320-px).

### Étape 19 : ce qui s'allonge quand trois copies calculent ensemble

*21 décembre 2026.* **La question.** Avec une copie du moteur par caméra, le calcul d'une image prend plus de temps qu'avec une seule copie. Où ce temps se loge-t-il? Et quelle part vient du banc, qui décode l'image suivante pendant le calcul?

<!-- debut:avancees etape19 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape19_sombre.png">
  <img alt="Le total d'une image avec une copie du moteur par caméra, le rejeu décodant pendant le calcul puis après, face au budget; dessous, le calcul d'une image avec une seule copie puis avec trois, part par part" src="docs/medias/journal/etape19.png" width="720">
</picture>

**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. Une copie par caméra, décodage pendant le calcul : 24,4 à 24,9 ms, puis 17,9 à 18,0 ms. Une copie par caméra, décodage après le calcul : 20,2 à 20,5 ms, puis 14,6 à 14,7 ms (**tenu**). Aucune image perdue. Aux instants où les 3 caméras ont livré une image, hors de la grille, 95e centile : 24,4 à 24,9 ms pour la référence, puis 20,2 à 20,4 ms. Hors de la grille aussi, le calcul d'une image à ces instants, à la médiane : 12,6 à 12,8 ms avec une seule copie, 17,1 à 17,2 ms avec trois. Ce que trois copies ajoutent : +1,7 à +2,1 ms dans les appels au moteur, +1,9 à +2,1 ms autour des appels, +0,4 ms pour la remise entre processus. Lecture, selon la grille fixée avant la mesure : **budget tenu quand le rejeu décode après le calcul**.
<!-- fin:avancees -->

**La décision.** Le budget tient dès que le rejeu décode après le calcul : une part de l'allongement venait du banc. La chaîne n'est pas plus rapide, et les mesures des étapes 11 à 18 ne sont pas réécrites. Ce rejeu est proposé pour les prochaines mesures, sans être adopté. [Le détail dans le journal](docs/amelioration_continue.md#etape-19-ce-qui-sallonge-quand-trois-copies-calculent-ensemble).

### Étape 20 : le recadrage sur plusieurs fils

*22 décembre 2026.* **La question.** Entre les deux modèles, la chaîne recadre un carré autour de la pièce, sur un seul fil : c'est la plus grosse part du calcul hors des appels au moteur. Sur plusieurs fils, les résultats sortent-ils plus tôt?

<!-- debut:avancees etape20 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape20_sombre.png">
  <img alt="Le total d'une image avec une copie du moteur par caméra, le recadrage calculé sur un fil puis sur plusieurs, face au budget; dessous, le calcul d'une image dans les deux cas, avec la part du recadrage" src="docs/medias/journal/etape20.png" width="720">
</picture>

**Mesuré**, 5 répétitions, avec Core ML INT8, les trois caméras livrant au même instant, pour un budget de 22,2 ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. Une copie par caméra, recadrage sur un fil : 20,2 à 20,7 ms, puis 14,5 à 14,9 ms. Une copie par caméra, recadrage sur plusieurs fils : 14,8 à 15,3 ms, puis 12,4 à 12,7 ms (**plus court, budget tenu**). Aucune image perdue. Aux instants où les 3 caméras ont livré une image, hors de la grille, 95e centile : 20,1 à 20,6 ms pour la référence, puis 14,7 à 15,1 ms. Hors de la grille aussi, à ces instants, à la médiane : le recadrage prend 4,0 à 4,1 ms sur un fil, 0,9 ms sur plusieurs; le calcul d'une image, 13,9 à 14,3 ms puis 11,7 à 12,0 ms. Lecture, selon la grille fixée avant la mesure : **plus court avec le recadrage sur plusieurs fils, budget tenu**.
<!-- fin:avancees -->

**La décision.** Les résultats sortent plus tôt, dans le budget, avec les mêmes verdicts, le carré recadré restant le même, octet pour octet. Le gain vient surtout de la caméra au recadrage le plus long. Ce traitement est proposé, sans être adopté : la chaîne publiée garde son recadrage sur un fil. [Le détail dans le journal](docs/amelioration_continue.md#etape-20-le-recadrage-sur-plusieurs-fils).

### Étape 21 : le traitement proposé dans les plis

*25 décembre 2026.* **La question.** Le traitement proposé à l'étape 20 n'avait été mesuré qu'avec une seule paire de modèles. Dans les 4 plis officiels, avec les modèles de chaque pli, rend-il les verdicts attendus, plus tôt que la chaîne publiée?

<!-- debut:avancees etape21 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape21_sombre.png">
  <img alt="Dans chacun des 4 plis officiels, le total d'une image avec la chaîne publiée puis avec le traitement proposé, face au budget, et la lecture de chaque pli" src="docs/medias/journal/etape21.png" width="720">
</picture>

**Mesuré**, dans les 4 plis officiels, 3 répétitions par pli, avec Core ML INT8 et les modèles de chaque pli, les trois caméras livrant au même instant, pour un budget de 22,2 ms par image. Total de la livraison au résultat sur les plis réunis, au 95e centile puis à la médiane. La chaîne publiée, une seule copie : 50,2 à 52,8 ms, puis 29,0 à 30,3 ms. Le traitement proposé, une copie par caméra : 14,9 à 15,3 ms, puis 12,6 à 12,7 ms. Pli par pli, au 95e centile, la chaîne publiée puis le traitement proposé : pli 0, 50,5 à 52,8 ms puis 15,1 à 15,2 ms (**confirmé, budget tenu**); pli 1, 50,2 à 51,0 ms puis 14,9 à 15,0 ms (**confirmé, budget tenu**); pli 2, 50,4 à 51,2 ms puis 15,0 à 15,1 ms (**confirmé, budget tenu**); pli 3, 50,8 à 51,0 ms puis 15,1 à 15,3 ms (**confirmé, budget tenu**). Passages qui reçoivent le verdict attendu avec le traitement proposé, toutes répétitions comptées : 282 sur 282. Aucune image perdue. Lecture, selon la grille fixée avant la mesure : **traitement confirmé dans les plis, budget tenu**.
<!-- fin:avancees -->

**La décision.** Oui, dans chaque pli : verdicts attendus, aucune image perdue, budget tenu, là où la chaîne publiée, avec une seule copie, le dépasse. L'écart tient surtout à l'attente : une image n'attend plus le calcul des deux autres. Le traitement reste proposé, sans être adopté : l'adopter fixerait d'abord le rejeu des mesures. [Le détail dans le journal](docs/amelioration_continue.md#etape-21-le-traitement-propose-dans-les-plis).

### Étape 22 : l'adoption du traitement

*26 décembre 2026.* **La question.** Avec le rejeu des mesures fixé et les références remesurées avec lui, le traitement tient-il le budget sans changer un verdict ni perdre une image, plus tôt que les deux références? Et l'inspection en direct, lancée avec lui?

<!-- debut:avancees etape22 -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/medias/journal/etape22_sombre.png">
  <img alt="Le total d'une image avec le rejeu fixé, pour le point de départ, la chaîne publiée avec Core ML et le traitement, puis la latence de l'inspection en direct lancée avec le traitement, face au budget" src="docs/medias/journal/etape22.png" width="720">
</picture>

**Mesuré**, 5 répétitions sur les 25 passages de test, les trois caméras livrant au même instant, avec le rejeu fixé, pour un budget de 22,2 ms par image. Total de la livraison au résultat, au 95e centile puis à la médiane. Le point de départ, PyTorch par lots : 49,2 à 51,2 ms, puis 42,4 à 43,6 ms. La chaîne publiée avec Core ML, une seule copie : 50,1 à 50,8 ms, puis 29,1 à 29,4 ms. Le traitement, une copie par caméra : 15,1 à 15,3 ms, puis 12,6 à 12,8 ms. L'inspection en direct lancée avec le traitement : 15,1 ms, puis 12,6 ms, et 25 sur 25 verdicts attendus. Passages qui reçoivent le verdict attendu avec le traitement, toutes répétitions comptées : 125 sur 125. Aucune image perdue dans les répétitions. Lecture, selon la grille fixée avant la mesure : **traitement adopté**.
<!-- fin:avancees -->

**La décision.** Oui : adopté. Verdicts attendus, aucune image perdue, budget tenu à chaque répétition, là où les deux références, mesurées avec le même rejeu, dépassent le double du budget; l'inspection en direct lancée avec lui aussi. Ce que la chaîne accepte ou rejette ne change pas, et aucune caméra n'est branchée. [Le détail dans le journal](docs/amelioration_continue.md#etape-22-ladoption-du-traitement).

Les étapes à venir s'ajouteront ici, à la suite. Les pistes ouvertes : [docs/resultats.md](docs/resultats.md#prochaines-etapes).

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
