# VigieLigne : une branche d'anomalies pour un défaut jamais vu

[← README](../README.md) · [Fonctionnement](fonctionnement.md) · [Résultats](resultats.md) · [Cycle MLOps](cycle_mlops.md) · **Branche d'anomalies** · [Amélioration continue](amelioration_continue.md) · [Reproduire](reproduire.md)

La chaîne publiée est supervisée : elle ne signale que les défauts qu'on lui a montrés. La marque d'encre n'est dans aucun passage d'entraînement de ConveyorAD, et la chaîne accepte tous les passages de test qui la portent ([Limites](resultats.md#limites)). Cette page rapporte une expérience faite à part : une branche qui n'apprend que des pièces conformes, et qui signale ce qui s'en écarte, intercepte-t-elle ces pièces? Et si oui, est-ce la marque d'encre qu'elle voit, ou seulement une pièce qu'elle ne connaît pas?

> **C'est une expérience déclarée, pas une amélioration de la chaîne.** Le protocole est entré dans le dépôt avant le code qui mesure, et avant qu'une seule image soit notée : `git log` le montre. Il fixe la méthode, les réglages, les contrôles et la grille de lecture. Dans cette expérience, aucune autre méthode et aucun autre réglage n'ont été essayés. Une seconde méthode a été déclarée ensuite, avec son propre protocole et la même grille : [Seconde expérience : Dinomaly](#seconde-experience-dinomaly). Les résultats publiés de la chaîne ne changent pas : la branche n'y est pas ajoutée, et ce qui est mesuré ici est publié quel qu'en soit le sens.

Aucun chiffre mesuré n'est écrit à la main dans cette page : les tableaux et les phrases chiffrées sont générés par `scripts/remplir_readme.py` à partir des fichiers de `resultats/<découpage>/branche_anomalies/` (et de `resultats/<découpage>/branche_anomalies_dinomaly/` pour la seconde expérience), et le tableau du protocole à partir du fichier du protocole. Ce qui n'a pas été mesuré est écrit « à mesurer ».

1. [En bref](#en-bref)
2. [Pourquoi des contrôles](#pourquoi-des-controles)
3. [Le protocole](#le-protocole)
4. [La méthode](#la-methode)
5. [Sur le test](#sur-le-test)
6. [Des pièces conformes jamais vues](#des-pieces-conformes-jamais-vues)
7. [Ce qui fait le verdict](#ce-qui-fait-le-verdict)
8. [Ce que cette expérience ne montre pas](#ce-que-cette-experience-ne-montre-pas)
9. [Exécution et reproduction](#execution-et-reproduction)
10. [Seconde expérience : Dinomaly](#seconde-experience-dinomaly)

## En bref

<!-- debut:anomalies bref -->
- **Sur le test.** La branche rejette 6 des 6 passages de la pièce 7+8 (marque d'encre), et 3 des 5 passages conformes.
- **Des pièces conformes jamais vues (contrôle a).** Dans les 4 plis, la branche rejette 7 des 14 passages conformes dont elle n'a jamais vu le connecteur. Dans ces mêmes plis, elle rejette la pièce 7+8 20 fois sur 24.
- **Ce qui fait le verdict (contrôle b).** Sur les 18 images qui font le score de la pièce 7+8, la zone la plus anormale touche l'encre dans 1 d'entre elles.
- **Lecture, selon la grille fixée avant la mesure : résultat partagé. Conditions non remplies pour dire qu'elle voit la marque : des pièces conformes du test sont rejetées; trop de pièces conformes jamais vues sont rejetées; la zone la plus anormale est trop rarement sur l'encre.** Le protocole le disait d'avance : rejeter la pièce sans que la zone la plus anormale soit sur l'encre, c'est reconnaître une pièce inconnue.
- **Analyse secondaire** (moyenne des images, puis des caméras). Rejetés : 6 des 6 passages de la pièce 7+8, 3 des 5 passages conformes du test, 11 des 14 passages conformes jamais vus. Elle ne remplace pas l'analyse principale.
- **À côté de la chaîne publiée.** La chaîne seule intercepte 14 des 20 passages défectueux du test et rejette 1 des 5 passages conformes. Si une pièce était rejetée dès que la chaîne ou la branche dit NOK, ce seraient 20 sur 20 et 3 sur 5. Les résultats publiés de la chaîne ne changent pas : ajouter la branche serait une autre décision.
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
| Passages de test, par pièce physique | Branche d'anomalies | Analyse secondaire | Chaîne publiée | Chaîne ou branche |
| --- | --- | --- | --- | --- |
| Pièces conformes | 3 sur 5 | 3 sur 5 | 1 sur 5 | 3 sur 5 |
| Pièce 2 : vis manquante | 6 sur 6 | 6 sur 6 | 6 sur 6 | 6 sur 6 |
| Pièce 3 : fente de borne brisée | 8 sur 8 | 7 sur 8 | 8 sur 8 | 8 sur 8 |
| Pièce 7+8 : marque d'encre | 6 sur 6 | 6 sur 6 | 0 sur 6 | 6 sur 6 |

Chaque case : passages rejetés (verdict NOK) sur le nombre de passages. Pour une pièce défectueuse, un rejet est une interception; pour les pièces conformes, c'est un rejet à tort. « Chaîne ou branche » : NOK dès que l'une des deux dit NOK.

Seuil de la branche, choisi sur la validation : 2,21 (entre le score le plus bas d'une pièce défectueuse, 2,34, et le plus haut d'une pièce conforme sous lui, 2,07); la validation compte 2 passages défectueux et 2 passages conformes, dont 1 au-dessus du seuil. Analyse secondaire : 1,91, 1 au-dessus. Ces scores sont des distances dans l'espace du réseau : ils ne se comparent pas aux scores de la chaîne.
<!-- fin:anomalies -->

<a id="des-pieces-conformes-jamais-vues" name="des-pieces-conformes-jamais-vues"></a>

## Des pièces conformes jamais vues

C'est le contrôle a du protocole.

<!-- debut:anomalies plis -->
| Pli | Passages conformes dans la banque | Passages conformes jamais vus rejetés | Pièce 7+8 rejetée | Analyse secondaire : conformes jamais vus rejetés | Analyse secondaire : pièce 7+8 rejetée |
| --- | --- | --- | --- | --- | --- |
| `supervised_all_fold0` | 7 | 0 sur 4 | 3 sur 6 | 4 sur 4 | 6 sur 6 |
| `supervised_all_fold1` | 8 | 3 sur 4 | 5 sur 6 | 3 sur 4 | 6 sur 6 |
| `supervised_all_fold2` | 7 | 3 sur 4 | 6 sur 6 | 3 sur 4 | 6 sur 6 |
| `supervised_all_fold3` | 9 | 1 sur 2 | 6 sur 6 | 1 sur 2 | 6 sur 6 |
| **Les plis réunis** | — | **7 sur 14** | **20 sur 24** | 11 sur 14 | 24 sur 24 |

Dans chaque pli, la banque, l'étape 1 qui repère la pièce et le seuil sont ceux du pli : les connecteurs conformes de son test n'ont servi à rien d'autre.
<!-- fin:anomalies -->

## Ce qui fait le verdict

Ce sont les contrôles b et c du protocole. Ils se lisent à l'intérieur d'une image : la position de la pièce sur le convoyeur ne peut pas les déplacer.

<!-- debut:anomalies encre -->
| Passage de test | Pièce | Condition | Verdict de la branche | Score de la pièce | Caméra décisive | Images qui font le score : zone la plus anormale sur l'encre |
| --- | --- | --- | --- | --- | --- | --- |
| `connector/NOK/inc_speed/8/exp_20250812_155511` | 8 | convoyeur 1,55 fois plus rapide | NOK | 2,45 | caméra 1 | 1 sur 3 |
| `connector/NOK/inc_speed/8/exp_20250812_155542` | 8 | convoyeur 1,55 fois plus rapide | NOK | 2,39 | caméra 1 | 0 sur 3 |
| `connector/NOK/nominal/7/exp_20250812_155025` | 7 | nominale | NOK | 2,48 | caméra 1 | 0 sur 3 |
| `connector/NOK/nominal/7/exp_20250812_155209` | 7 | nominale | NOK | 2,35 | caméra 1 | 0 sur 3 |
| `connector/NOK/nominal/8/exp_20250812_155244` | 8 | nominale | NOK | 2,47 | caméra 1 | 0 sur 3 |
| `connector/NOK/nominal/8/exp_20250812_155326` | 8 | nominale | NOK | 2,34 | caméra 1 | 0 sur 3 |

Seuil de la branche : 2,21. Les images qui font le score sont les plus suspectes de la caméra décisive : c'est leur moyenne qui décide du verdict.

**La pièce 7 et la pièce 8 à part (contrôle c).** pièce 7 : 2 sur 2 passages rejetés, zone la plus anormale sur l'encre dans 0 sur 6 images qui font le score; pièce 8 : 4 sur 4 passages rejetés, zone la plus anormale sur l'encre dans 1 sur 12 images qui font le score.

**Dans une image, l'encre est-elle classée au-dessus du reste de la pièce?** AUROC des pixels « marque d'encre » contre les autres pixels de la pièce, sur les images de la pièce 7+8 où de l'encre est visible : caméra 0 : 0,93 (médiane de 119 images); caméra 1 : 0,71 (médiane de 119 images); caméra 2 : 0,94 (médiane de 117 images). 0,50 : l'encre n'est pas distinguée; 1,00 : toutes les zones d'encre sont plus anormales que le reste.
<!-- fin:anomalies -->

<a id="ce-que-cette-experience-ne-montre-pas" name="ce-que-cette-experience-ne-montre-pas"></a>

## Ce que cette expérience ne montre pas

- **Une seule pièce physique porte la marque d'encre.** Elle est vue plusieurs fois, sous plusieurs conditions : ces passages ne sont pas indépendants. Ce que la branche fait d'elle ne dit pas ce qu'elle ferait d'une autre pièce tachée.
- **Très peu de pièces conformes.** Le test en compte une poignée, et les plis n'ajoutent que quelques connecteurs jamais vus. Un seul passage change le compte.
- **Une condition sans pièce conforme.** Aucun passage conforme n'existe avec le volet à moitié fermé : sous cette condition, un score d'anomalie ne se compare à rien.
- **Une méthode, un réglage, une graine.** Rien n'a été réglé, et c'est voulu : régler sur ce test serait s'y ajuster. Une autre méthode ferait peut-être autrement; ce serait une autre expérience, déclarée à son tour : c'est l'objet de la [seconde expérience](#seconde-experience-dinomaly).
- **Le même petit jeu de validation que la chaîne.** Le seuil de la branche est choisi sur les quelques passages de validation du découpage.
- **La branche n'est pas dans la chaîne.** Elle n'a tourné ni en direct ni dans le cycle MLOps, et son temps par image s'ajouterait à celui de la chaîne.

<a id="execution-et-reproduction" name="execution-et-reproduction"></a>

## Exécution et reproduction

<!-- debut:anomalies execution -->
| Banque de la caméra | Côté de la fenêtre | Images conformes décrites | Zones vues | Zones gardées |
| --- | --- | ---: | ---: | ---: |
| caméra 0 | 881 px | 227 | 69 658 | 6 966 |
| caméra 1 | 664 px | 281 | 69 966 | 6 997 |
| caméra 2 | 1239 px | 222 | 66 018 | 6 602 |

Découpage `supervised_all` mesuré le 2026-12-07 01:24 sur Apple M4 Pro (GPU Apple, MPS), en 3,3 min, code au commit `d10ac95`; torch 2.15.0, torchvision 0.29.2. La pièce est repérée par l'étape 1 de ce découpage (`etape1.pt`). Temps de la branche seule, par image : médiane 16,5 ms, 95e centile 20,3 ms sur 2 775 images (découpe de la fenêtre, description et distance à la banque; lecture du fichier et étape 1 exclues). Ce temps s'ajouterait à celui de la chaîne : la branche n'y est pas intégrée. Plis : `supervised_all_fold0` le 2026-12-07 01:27 (3,2 min), `supervised_all_fold1` le 2026-12-07 01:31 (3,3 min), `supervised_all_fold2` le 2026-12-07 01:34 (3,3 min), `supervised_all_fold3` le 2026-12-07 01:37 (3,4 min).

Empreinte du protocole au moment des mesures : `0004d2a71a4d`. C'est celle du fichier versionné : le protocole n'a pas changé depuis.
<!-- fin:anomalies -->

```bash
python scripts/branche_anomalies.py              # le découpage de base, les plis, puis la conclusion
python scripts/branche_anomalies.py --conclure   # relit les mesures et réécrit la conclusion, sans GPU
```

La première commande demande le jeu de données et l'étape 1 de chaque découpage : celle du découpage de base est publiée avec les poids, celles des plis se refont avec `python reproduire.py --plis`. À la première mesure, torchvision télécharge les poids ImageNet du réseau dans le dossier de travail (`cache/torch/`), ou dans le dossier que désigne la variable `TORCH_HOME` si elle est déjà définie. Aucun réglage n'est une option de la commande : ils sont tous lus dans le fichier du protocole. `tests/test_branche_bout_en_bout.py` fait tourner la commande entière sur un petit jeu fabriqué, sans GPU.

<a id="seconde-experience-dinomaly" name="seconde-experience-dinomaly"></a>

## Seconde expérience : Dinomaly

La première expérience ne permet pas de dire que la branche voit la marque d'encre. La question reste entière, et elle est posée ici à une autre méthode : Dinomaly (Guo et al., CVPR 2025), celle qui arrive en tête des mesures principales de l'auteur de ConveyorAD. C'est l'étape 6 du [journal](amelioration_continue.md).

> **Une seconde expérience déclarée, avec son propre protocole.** [`configs/branche_anomalies_dinomaly.toml`](../configs/branche_anomalies_dinomaly.toml) est entré dans le dépôt avant le code, et le code avant toute mesure : `git log` le montre. Seuls changent la méthode, la taille de l'image qu'elle reçoit et l'ordre des mesures. Les passages appris, la fenêtre, les règles du verdict, le choix du seuil, les trois contrôles, l'analyse secondaire et la grille de lecture sont ceux de la première expérience. Le résultat est publié quel qu'en soit le sens, et la chaîne publiée ne change pas.

**La méthode.** Un encodeur d'images préentraîné sans étiquettes (DINOv2) reste gelé. Pour chaque caméra, un décodeur apprend, avec les seuls passages conformes d'entraînement, à redonner ce que l'encodeur décrit. Devant une nouvelle image, une zone est d'autant plus anormale que le décodeur redonne mal sa description. Les réglages sont ceux du script que les auteurs publient pour une classe apprise à part, sans en changer un; les écarts sont dits dans le protocole. Le code est écrit pour le projet d'après le leur, dans `inspection/dinomaly.py`, et comparé au leur avant toute mesure ([AVIS.md](../AVIS.md)). La note d'une image est celle de la méthode, telle que ses auteurs la publient : la moyenne des points les plus anormaux de la carte, parmi ceux de la boîte de la pièce. De cette note au verdict, les règles sont celles de la chaîne. Aucun réglage n'a été choisi par essais, et aucun masque n'entre dans l'inférence.

**L'ordre des mesures.** L'apprentissage est long : un modèle par caméra, des heures pour un seul découpage. Le protocole fixe donc un ordre. Le découpage principal passe d'abord. Les plis, qui servent au contrôle des pièces conformes jamais vues, ne sont mesurés que si les trois conditions lisibles sur le découpage principal sont remplies : c'est le seul cas où ils peuvent encore changer la lecture. Sinon, ce contrôle est écrit « non mesuré », avec la raison. `tests/test_branche_dinomaly.py` vérifie, sur toute la grille, que cet ordre ne change la lecture dans aucun cas.

### Dinomaly, en bref

<!-- debut:dinomaly bref -->
- **Sur le test.** Dinomaly rejette 6 des 6 passages de la pièce 7+8 (marque d'encre), et 1 des 5 passages conformes.
- **Des pièces conformes jamais vues (contrôle a).** Non mesuré. Le protocole fixe l'ordre des mesures : les plis ne sont mesurés que s'ils peuvent encore changer la lecture, et ici aucun de leurs résultats ne le pouvait.
- **Ce qui fait le verdict (contrôle b).** Sur les 18 images qui font le score de la pièce 7+8, la zone la plus anormale touche l'encre dans 18 d'entre elles. À côté de la grille : en moyenne, 97 % des points qui font la note de ces images sont dans une zone qui touche l'encre.
- **Lecture, selon la grille fixée avant la mesure : résultat partagé. Conditions non remplies pour dire qu'elle voit la marque : des pièces conformes du test sont rejetées. Les plis ne sont pas mesurés : aucun de leurs résultats ne pouvait plus changer cette lecture.**
- **Analyse secondaire** (moyenne des images, puis des caméras). Rejetés : 6 des 6 passages de la pièce 7+8, 2 des 5 passages conformes du test. Elle ne remplace pas l'analyse principale.
- **À côté de la première expérience.** PatchCore rejetait 6 des 6 passages de la pièce 7+8 et 3 des 5 passages conformes du test; sa zone la plus anormale touchait l'encre dans 1 sur 18 images qui font le score. Les deux méthodes sont lues avec la même grille; aucune n'est ajoutée à la chaîne.
- **À côté de la chaîne publiée.** La chaîne seule intercepte 14 des 20 passages défectueux du test et rejette 1 des 5 passages conformes. Si une pièce était rejetée dès que la chaîne ou Dinomaly dit NOK, ce seraient 20 sur 20 et 1 sur 5. Les résultats publiés de la chaîne ne changent pas.
<!-- fin:dinomaly -->

### Dinomaly sur le test

Comme dans la première expérience, le test n'est noté qu'une fois, après que les modèles et le seuil sont fixés.

<!-- debut:dinomaly test -->
| Passages de test, par pièce physique | Dinomaly | Analyse secondaire | Chaîne publiée | Chaîne ou branche |
| --- | --- | --- | --- | --- |
| Pièces conformes | 1 sur 5 | 2 sur 5 | 1 sur 5 | 1 sur 5 |
| Pièce 2 : vis manquante | 6 sur 6 | 6 sur 6 | 6 sur 6 | 6 sur 6 |
| Pièce 3 : fente de borne brisée | 7 sur 8 | 8 sur 8 | 8 sur 8 | 8 sur 8 |
| Pièce 7+8 : marque d'encre | 6 sur 6 | 6 sur 6 | 0 sur 6 | 6 sur 6 |

Chaque case : passages rejetés (verdict NOK) sur le nombre de passages. Pour une pièce défectueuse, un rejet est une interception; pour les pièces conformes, c'est un rejet à tort. « Chaîne ou branche » : NOK dès que l'une des deux dit NOK.

Seuil de la branche, choisi sur la validation : 0,20 (entre le score le plus bas d'une pièce défectueuse, 0,24, et le plus haut d'une pièce conforme sous lui, 0,16); la validation compte 2 passages défectueux et 2 passages conformes, dont 0 au-dessus du seuil. Analyse secondaire : 0,14, 0 au-dessus. Ces scores sont des écarts entre ce que l'encodeur décrit et ce que le décodeur redonne : ils ne se comparent ni aux scores de la chaîne ni à ceux de la première expérience.
<!-- fin:dinomaly -->

Le passage conforme rejeté a ensuite été examiné à part, selon un protocole écrit avant la mesure : [étape 8 du journal](amelioration_continue.md#etape-8-la-branche-danomalies-ne-note-que-la-piece).

<a id="dinomaly-et-les-pieces-conformes-jamais-vues" name="dinomaly-et-les-pieces-conformes-jamais-vues"></a>

### Dinomaly et les pièces conformes jamais vues

<!-- debut:dinomaly plis -->
Non mesuré. Le protocole fixe l'ordre des mesures : les plis ne sont mesurés que s'ils peuvent encore changer la lecture, et ici aucun de leurs résultats ne le pouvait.
<!-- fin:dinomaly -->

### Ce qui fait le verdict de Dinomaly

Dinomaly rend une carte d'anomalie, un point par pixel de la fenêtre réduite. Pour ce contrôle, la fenêtre est découpée selon la grille de l'encodeur, et la zone la plus anormale est celle où se trouve le point le plus anormal de la carte. Les masques de l'auteur du jeu de données ne servent qu'ici, après coup.

<!-- debut:dinomaly encre -->
| Passage de test | Pièce | Condition | Verdict de la branche | Score de la pièce | Caméra décisive | Images qui font le score : zone la plus anormale sur l'encre |
| --- | --- | --- | --- | --- | --- | --- |
| `connector/NOK/inc_speed/8/exp_20250812_155511` | 8 | convoyeur 1,55 fois plus rapide | NOK | 0,27 | caméra 0 | 3 sur 3 |
| `connector/NOK/inc_speed/8/exp_20250812_155542` | 8 | convoyeur 1,55 fois plus rapide | NOK | 0,24 | caméra 2 | 3 sur 3 |
| `connector/NOK/nominal/7/exp_20250812_155025` | 7 | nominale | NOK | 0,27 | caméra 2 | 3 sur 3 |
| `connector/NOK/nominal/7/exp_20250812_155209` | 7 | nominale | NOK | 0,27 | caméra 0 | 3 sur 3 |
| `connector/NOK/nominal/8/exp_20250812_155244` | 8 | nominale | NOK | 0,27 | caméra 0 | 3 sur 3 |
| `connector/NOK/nominal/8/exp_20250812_155326` | 8 | nominale | NOK | 0,26 | caméra 2 | 3 sur 3 |

Seuil de la branche : 0,20. Les images qui font le score sont les plus suspectes de la caméra décisive : c'est leur moyenne qui décide du verdict.

**La pièce 7 et la pièce 8 à part (contrôle c).** pièce 7 : 2 sur 2 passages rejetés, zone la plus anormale sur l'encre dans 6 sur 6 images qui font le score; pièce 8 : 4 sur 4 passages rejetés, zone la plus anormale sur l'encre dans 12 sur 12 images qui font le score.

**Dans une image, l'encre est-elle classée au-dessus du reste de la pièce?** AUROC des pixels « marque d'encre » contre les autres pixels de la pièce, sur les images de la pièce 7+8 où de l'encre est visible : caméra 0 : 0,98 (médiane de 119 images); caméra 1 : 0,88 (médiane de 120 images); caméra 2 : 0,99 (médiane de 117 images). 0,50 : l'encre n'est pas distinguée; 1,00 : toutes les zones d'encre sont plus anormales que le reste.

**La part des points du score sur l'encre.** La note d'une image est la moyenne de ses points les plus anormaux. Sur les images qui font le score de la pièce, 97 % de ces points, en moyenne, sont dans une zone qui touche l'encre. Cette mesure est rapportée à côté de la grille : elle n'entre pas dans la lecture.
<!-- fin:dinomaly -->

<a id="execution-de-la-seconde-experience" name="execution-de-la-seconde-experience"></a>

### Exécution de la seconde expérience

<!-- debut:dinomaly execution -->
| Modèle de la caméra | Côté de la fenêtre | Images conformes apprises | Itérations | Perte : 100 premières → 100 dernières itérations | Apprentissage |
| --- | --- | ---: | ---: | --- | --- |
| caméra 0 | 881 px | 227 | 5 000 | 0,232 → 0,023 | 103,7 min |
| caméra 1 | 664 px | 281 | 5 000 | 0,244 → 0,028 | 102,6 min |
| caméra 2 | 1239 px | 222 | 5 000 | 0,226 → 0,020 | 102,5 min |

Découpage `supervised_all` mesuré le 2026-12-08 01:12 sur Apple M4 Pro (GPU Apple, MPS), en 314,9 min, code au commit `ec8a8d1`; torch 2.15.0, timm 1.0.31. Encodeur gelé : `vit_base_patch14_reg4_dinov2.lvd142m`. La pièce est repérée par l'étape 1 de ce découpage (`etape1.pt`). Temps de Dinomaly seul, par image : médiane 68,6 ms, 95e centile 72,8 ms sur 2 775 images (découpe de la fenêtre, encodeur, décodeur, carte et score; lecture du fichier et étape 1 exclues). À lui seul, ce temps dépasse le budget de cadence de 22,2 ms par image : le protocole le disait d'avance. Ce temps s'ajouterait à celui de la chaîne : Dinomaly n'y est pas intégré.

Empreinte du protocole au moment des mesures : `73a2fe2634f3`. C'est celle du fichier versionné : le protocole n'a pas changé depuis.
<!-- fin:dinomaly -->

```bash
python scripts/branche_anomalies_dinomaly.py             # le découpage principal, les plis si le protocole y mène, puis la conclusion
python scripts/branche_anomalies_dinomaly.py --conclure  # relit les mesures et réécrit la conclusion, sans GPU
python scripts/branche_anomalies_dinomaly.py --essai 20  # essai rapide, à ne pas publier : les pages ne le lisent pas
```

La première commande demande le jeu de données, l'étape 1 de chaque découpage mesuré et les paquets de `requirements.txt`. À la première mesure, timm télécharge les poids de l'encodeur dans le dossier de travail (`cache/huggingface/`), ou dans le dossier que désigne la variable `HF_HOME` si elle est déjà définie. Les modèles appris restent dans le dossier de travail : une commande interrompue reprend après le dernier modèle terminé. `tests/test_dinomaly.py` vérifie la méthode avec un petit encodeur aux poids tirés au hasard, sans téléchargement.
