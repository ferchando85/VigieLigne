# VigieLigne : une branche d'anomalies pour un défaut jamais vu

[← README](../README.md) · [Fonctionnement](fonctionnement.md) · [Résultats](resultats.md) · [Cycle MLOps](cycle_mlops.md) · **Branche d'anomalies** · [Reproduire](reproduire.md)

La chaîne publiée est supervisée : elle ne signale que les défauts qu'on lui a montrés. La marque d'encre n'est dans aucun passage d'entraînement de ConveyorAD, et la chaîne accepte tous les passages de test qui la portent ([Limites](resultats.md#limites)). Cette page rapporte une expérience faite à part : une branche qui n'apprend que des pièces conformes, et qui signale ce qui s'en écarte, intercepte-t-elle ces pièces? Et si oui, est-ce la marque d'encre qu'elle voit, ou seulement une pièce qu'elle ne connaît pas?

> **C'est une expérience déclarée, pas une amélioration de la chaîne.** Le protocole est entré dans le dépôt avant le code qui mesure, et avant qu'une seule image soit notée : `git log` le montre. Il fixe la méthode, les réglages, les contrôles et la grille de lecture. Aucune autre méthode et aucun autre réglage n'ont été essayés. Les résultats publiés de la chaîne ne changent pas : la branche n'y est pas ajoutée, et ce qui est mesuré ici est publié quel qu'en soit le sens.

Aucun chiffre mesuré n'est écrit à la main dans cette page : les tableaux et les phrases chiffrées sont générés par `scripts/remplir_readme.py` à partir des fichiers de `resultats/<découpage>/branche_anomalies/`, et le tableau du protocole à partir du fichier du protocole. Ce qui n'a pas été mesuré est écrit « à mesurer ».

1. [En bref](#en-bref)
2. [Pourquoi des contrôles](#pourquoi-des-controles)
3. [Le protocole](#le-protocole)
4. [La méthode](#la-methode)
5. [Sur le test](#sur-le-test)
6. [Des pièces conformes jamais vues](#des-pieces-conformes-jamais-vues)
7. [Ce qui fait le verdict](#ce-qui-fait-le-verdict)
8. [Ce que cette expérience ne montre pas](#ce-que-cette-experience-ne-montre-pas)
9. [Exécution et reproduction](#execution-et-reproduction)

## En bref

<!-- debut:anomalies bref -->
*À mesurer : la branche d'anomalies.* Commande qui produit le fichier manquant : `python scripts/branche_anomalies.py`
<!-- fin:anomalies -->

<a id="pourquoi-des-controles" name="pourquoi-des-controles"></a>

## Pourquoi des contrôles

L'auteur de ConveyorAD a mesuré plusieurs méthodes qui n'apprennent que des pièces conformes, et il prévient (README de ConveyorAD, « Object novelty versus the defect ») : sur ce test, un tel modèle peut séparer les pièces défectueuses des pièces conformes en reconnaissant un objet qu'il n'a jamais vu, sans voir le défaut. Le risque existe ici : la pièce à marque d'encre est un connecteur que la branche n'a jamais vu, alors que des connecteurs conformes du test ont été vus à l'entraînement. La rejeter ne prouve donc rien à lui seul.

D'où trois contrôles, écrits dans le protocole avant la mesure :

- **Des pièces conformes jamais vues.** Si la branche rejette aussi des connecteurs conformes qu'elle n'a jamais vus, c'est la nouveauté de l'objet qu'elle signale. Les plis officiels de ConveyorAD écartent des connecteurs conformes entiers de l'entraînement et de la validation : ils servent à cela.
- **Ce qui fait le verdict.** Si la branche voit l'encre, sa zone la plus anormale doit tomber sur l'encre, dans les images qui décident du verdict. Les masques de l'auteur ne servent qu'à le vérifier, après coup.
- **La pièce 7 et la pièce 8 à part.** C'est le même connecteur : d'après l'auteur du jeu de données, la 8 est la 7 avec deux points d'encre de plus.

## Le protocole

<!-- debut:anomalies protocole -->
| Point du protocole | Ce qui est fixé avant la mesure |
| --- | --- |
| Ce que la branche apprend | Les 7 passages conformes d'entraînement du découpage `supervised_all`. Aucune pièce défectueuse, aucun passage de validation, aucun passage de test. |
| La méthode | PatchCore, écrit pour le projet : le réseau `wide_resnet50_2` de torchvision (poids `IMAGENET1K_V1`, gelé), couches `layer2` et `layer3`; une banque par caméra, qui garde 10 % des zones vues. Aucun entraînement, aucun réglage par essais. |
| Où elle regarde | La pièce est repérée et suivie par l'étape 1 et le suiveur de la chaîne. Autour d'elle, une fenêtre carrée de côté fixe par caméra (centile 95 du plus grand côté des boîtes, fois 1,25), réduite à 256 px. Seules les zones situées dans la boîte de la pièce sont notées. |
| De l'image au verdict | Les règles de la chaîne, sans en changer une. Score d'une image : sa zone la plus anormale. Score d'une caméra : moyenne des 3 images les plus suspectes, si la pièce est suivie sur au moins 5 images. Score de la pièce : le plus élevé des caméras. Seuil : choisi sur la validation par la règle de la chaîne, sans le test. |
| La seule analyse secondaire | Moyenne de toutes les images, puis moyenne des caméras : la règle que recommande l'auteur du jeu de données. Elle est rapportée à côté et ne remplace pas l'analyse principale. |
| Contrôle a : des pièces conformes jamais vues | Dans chacun des 4 plis officiels, la banque, l'étape 1 et le seuil sont ceux du pli. On compte les passages conformes de test que la branche rejette (14 passages, dont le connecteur n'est ni dans l'entraînement ni dans la validation du pli). |
| Contrôle b : ce qui fait le verdict | Sur les images qui font le score de la pièce 7+8 : la zone la plus anormale touche-t-elle le masque d'encre de l'auteur? Et, dans une image, les pixels d'encre sont-ils classés au-dessus du reste de la pièce (AUROC des pixels)? Les masques ne servent qu'à cela. |
| Contrôle c | La pièce 7 et la pièce 8 à part : c'est le même connecteur. |
| Lecture « n'intercepte pas » | Au plus 2 des 6 passages de test de la pièce 7+8 (marque d'encre) rejetés. |
| Lecture « voit la marque d'encre » | Au moins 5 de ces 6 passages rejetés, aucune pièce conforme du test rejetée, au plus 2 des 14 passages conformes jamais vus rejetés, et la zone la plus anormale sur l'encre dans au moins 50 % des images qui font le score. |
| Lecture « partagé » | Tout autre cas, avec la condition qui manque. Rejeter la pièce sans que la zone la plus anormale soit sur l'encre, c'est reconnaître une pièce inconnue. |

Ce tableau est écrit à partir du fichier du protocole, [`configs/branche_anomalies.toml`](../configs/branche_anomalies.toml), qui dit aussi pourquoi.
<!-- fin:anomalies -->

Le fichier du protocole dit aussi ce qui est connu d'avance et qui limite la lecture. La règle « moyenne » recommandée par l'auteur du jeu de données vient de mesures faites sur ce même test : c'est pourquoi elle n'est ici que secondaire.

<a id="la-methode" name="la-methode"></a>

## La méthode

PatchCore (Roth et al., CVPR 2022) n'entraîne rien. Un réseau de classification d'images, préentraîné sur ImageNet et gelé, décrit chaque petite zone de l'image par ses activations intermédiaires. Pour chaque caméra, une banque garde une part de ces descriptions, prises sur des pièces conformes. Devant une nouvelle image, chaque zone de la pièce est comparée à la banque : plus sa plus proche voisine est loin, plus la zone est anormale.

La méthode est écrite pour le projet d'après l'article, dans `inspection/anomalie.py`, sans dépendance de plus : le réseau vient de torchvision, déjà installé avec Ultralytics. Ses poids ImageNet ont leurs propres conditions d'utilisation ([AVIS.md](../AVIS.md)).

La branche ne regarde pas l'image entière. L'étape 1 et le suiveur de la chaîne repèrent la pièce, comme en service. Autour d'elle, une fenêtre carrée de côté fixe garde l'échelle de la pièce : c'est le recadrage que décrit l'auteur du jeu de données. Seules les zones situées dans la boîte de la pièce sont notées : le convoyeur et les objets posés autour ne comptent pas. Aucun masque et aucune annotation n'entrent dans l'inférence.

Du score d'une image au verdict de la pièce, les règles sont celles de la chaîne, lues dans `inspection/passage.py` : la branche n'a pas de règle à elle qu'on aurait pu régler.

## Sur le test

Le test n'est noté qu'une fois, après que la banque et le seuil sont fixés. Aucun passage de test n'entre dans la banque, dans le choix du seuil ou dans le choix d'un réglage.

<!-- debut:anomalies test -->
*À mesurer : la branche d'anomalies.* Commande qui produit le fichier manquant : `python scripts/branche_anomalies.py`
<!-- fin:anomalies -->

<a id="des-pieces-conformes-jamais-vues" name="des-pieces-conformes-jamais-vues"></a>

## Des pièces conformes jamais vues

C'est le contrôle a du protocole.

<!-- debut:anomalies plis -->
*À mesurer : la branche d'anomalies.* Commande qui produit le fichier manquant : `python scripts/branche_anomalies.py`
<!-- fin:anomalies -->

## Ce qui fait le verdict

Ce sont les contrôles b et c du protocole. Ils se lisent à l'intérieur d'une image : la position de la pièce sur le convoyeur ne peut pas les déplacer.

<!-- debut:anomalies encre -->
*À mesurer : la branche d'anomalies.* Commande qui produit le fichier manquant : `python scripts/branche_anomalies.py`
<!-- fin:anomalies -->

<a id="ce-que-cette-experience-ne-montre-pas" name="ce-que-cette-experience-ne-montre-pas"></a>

## Ce que cette expérience ne montre pas

- **Une seule pièce physique porte la marque d'encre.** Elle est vue plusieurs fois, sous plusieurs conditions : ces passages ne sont pas indépendants. Ce que la branche fait d'elle ne dit pas ce qu'elle ferait d'une autre pièce tachée.
- **Très peu de pièces conformes.** Le test en compte une poignée, et les plis n'ajoutent que quelques connecteurs jamais vus. Un seul passage change le compte.
- **Une condition sans pièce conforme.** Aucun passage conforme n'existe avec le volet à moitié fermé : sous cette condition, un score d'anomalie ne se compare à rien.
- **Une méthode, un réglage, une graine.** Rien n'a été réglé, et c'est voulu : régler sur ce test serait s'y ajuster. Une autre méthode ferait peut-être autrement; ce serait une autre expérience, déclarée à son tour.
- **Le même petit jeu de validation que la chaîne.** Le seuil de la branche est choisi sur les quelques passages de validation du découpage.
- **La branche n'est pas dans la chaîne.** Elle n'a tourné ni en direct ni dans le cycle MLOps, et son temps par image s'ajouterait à celui de la chaîne.

<a id="execution-et-reproduction" name="execution-et-reproduction"></a>

## Exécution et reproduction

<!-- debut:anomalies execution -->
*À mesurer : la branche d'anomalies.* Commande qui produit le fichier manquant : `python scripts/branche_anomalies.py`
<!-- fin:anomalies -->

```bash
python scripts/branche_anomalies.py              # le découpage de base, les plis, puis la conclusion
python scripts/branche_anomalies.py --conclure   # relit les mesures et réécrit la conclusion, sans GPU
```

La première commande demande le jeu de données et l'étape 1 de chaque découpage : celle du découpage de base est publiée avec les poids, celles des plis se refont avec `python reproduire.py --plis`. À la première mesure, torchvision télécharge les poids ImageNet du réseau dans le dossier de travail (`cache/torch/`). Aucun réglage n'est une option de la commande : ils sont tous lus dans le fichier du protocole. `tests/test_branche_bout_en_bout.py` fait tourner la commande entière sur un petit jeu fabriqué, sans GPU.
