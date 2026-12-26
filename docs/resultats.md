# VigieLigne : résultats détaillés

[← README](../README.md) · [Fonctionnement](fonctionnement.md) · **Résultats** · [Cycle MLOps](cycle_mlops.md) · [Branche d'anomalies](branche_anomalies.md) · [Amélioration continue](amelioration_continue.md) · [Reproduire](reproduire.md)

Toutes les mesures du projet, leurs limites et leur provenance. Aucun chiffre mesuré n'est écrit à la main dans cette page : les tableaux sont générés par `scripts/remplir_readme.py` à partir des fichiers de `resultats/`. Ce qui n'a pas été mesuré est écrit « à mesurer ».

1. [En bref](#en-bref)
2. [Entraînement des deux détecteurs](#entrainement-des-deux-detecteurs)
3. [Verdict par pièce](#verdict-par-piece)
4. [Par vue et par image](#par-vue-et-par-image)
5. [Suivi](#suivi)
6. [Suiveur maison comparé à ByteTrack, et convoyeur plus rapide](#suiveur-maison-compare-a-bytetrack-et-convoyeur-plus-rapide)
7. [Ce que rapporte chaque choix de conception](#ce-que-rapporte-chaque-choix-de-conception)
8. [Validation croisée sur les 4 plis officiels](#validation-croisee-sur-les-4-plis-officiels)
9. [Latence, quantification et TensorRT](#latence-quantification-et-tensorrt)
10. [Limites](#limites)
11. [Prochaines étapes](#prochaines-etapes)
12. [Provenance des chiffres](#provenance-des-chiffres)

## En bref

<!-- debut:en_bref -->
| Mesure sur la partition de test | Résultat |
| --- | --- |
| Passages de test jugés | 25 (20 pièces défectueuses, 5 conformes), soit 75 vues et 2 422 images |
| Pièces défectueuses interceptées (verdict NOK) | **14 sur 20** (intervalle à 95 % : 48 % à 86 %) |
| … dont défauts d'un type vu à l'entraînement | **14 sur 14** |
| … dont défaut d'un type jamais vu à l'entraînement (marque d'encre) | **0 sur 6** |
| Pièces défectueuses acceptées à tort | 6 sur 20 |
| Pièces conformes acceptées | **4 sur 5** |
| Pièces conformes rejetées à tort | 1 sur 5 |
| Pièces « non concluantes » (renvoyées au contrôle manuel) | 0 sur 25 |
| Suivi : pièces retrouvées, identifiants en trop | 75 sur 75 vues, 0 identifiant en trop |
| Étape 1 : détecteur de pièces, mAP50 sur le test | 0,990 |
| Étape 2 : détecteur de défauts typés, mAP50 sur le test | 0,553 |
| Latence médiane de la chaîne, PyTorch sur Tesla T4 | 29,7 ms par image (budget de cadence : 22,2 ms) |
| Latence médiane de la chaîne, PyTorch sur Apple M4 Pro (GPU Apple, MPS) | 19,9 ms par image (budget de cadence : 22,2 ms) |
| Latence médiane de la chaîne, PyTorch sur Apple M4 Pro (processeur) | 45,6 ms par image (budget de cadence : 22,2 ms) |
| Inspection en direct, 3 caméras à 15 images/s, sur Apple M4 Pro (GPU Apple, MPS) | 2 422 images inspectées sur 2 422 livrées, latence médiane de bout en bout 45 ms, 25 sur 25 verdicts identiques au calcul hors ligne |
| Validation croisée sur les 4 plis officiels | 13 sur 14 pièces conformes acceptées, chacune jugée par un modèle qui n'a jamais vu son connecteur; de 14 à 15 pièces défectueuses détectées sur 20 selon le pli |
| Export ONNX Runtime et quantification INT8, sur Apple M4 Pro (processeur) | chaîne à 24,9 ms par image en FP32 et 26,7 ms en INT8, contre 42,8 ms pour les poids PyTorch sur le même matériel (même exécution qu'ONNX Runtime); en INT8, modèles 2,9 fois plus petits et 25 sur 25 verdicts identiques à la référence |
| Export TensorRT en FP32, FP16 et INT8, sur Tesla T4 | chaîne à 25,4 ms par image en FP32, 19,3 ms en FP16 et 18,8 ms en INT8, contre 32,0 ms pour les poids PyTorch sur le même GPU (même exécution que TensorRT); verdicts identiques à la référence : 25 sur 25 en FP32, 25 sur 25 en FP16 et 25 sur 25 en INT8 |
<!-- fin:en_bref -->

Les sections suivantes détaillent ces mesures, avec leurs intervalles de confiance.

Sauf mention contraire, tout est mesuré sur la partition de test du découpage `supervised_all`.

<a id="entrainement-des-deux-detecteurs" name="entrainement-des-deux-detecteurs"></a>

## Entraînement des deux détecteurs

<!-- debut:entrainement -->
| Modèle (YOLO26n) | Paramètres | Image | Lot | Époques | Durée | mAP50 / mAP50-95 validation | mAP50 / mAP50-95 test | Précision test | Rappel test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Étape 1 : détecteur de pièces | 2 533 886 | 640 px | 16 | 30 (max. 30, patience 10) | 34,2 min | 0,990 / 0,983 | 0,990 / 0,981 | 0,995 | 0,997 |
| Étape 2 : détecteur de défauts typés | 2 534 858 | 640 px | 16 | 80 (max. 80, patience 25) | 89,9 min | 0,971 / 0,522 | 0,553 / 0,273 | 0,613 | 0,534 |
| Ablation : étape 2 à une seule classe | 2 533 886 | 640 px | 16 | 63 (max. 80, patience 25) | 72,6 min | 0,970 / 0,512 | 0,616 / 0,293 | 0,919 | 0,605 |
| Ablation : détecteur direct, image complète | 2 533 886 | 1280 px | 8 | 30 (max. 30, patience 10) | 105,7 min | 0,962 / 0,457 | 0,601 / 0,265 | 0,892 | 0,572 |

Matériel d'entraînement : Apple M4 Pro (GPU Apple, MPS). Graine 0, poids de départ `yolo26n.pt` (préentraînés sur COCO). « Lot » : images par pas d'entraînement. « Patience » : nombre d'époques sans progrès sur la validation avant l'arrêt anticipé; les poids gardés sont ceux de l'époque où le mAP50-95 de validation est le plus haut.

Précision moyenne par classe sur le test (une classe sans exemple d'entraînement ne peut pas être apprise et tire la moyenne vers le bas) :

| Modèle | Classe | AP50 test | AP50-95 test |
| --- | --- | ---: | ---: |
| Étape 2 : détecteur de défauts typés | fente de borne brisée | 0,873 | 0,362 |
| Étape 2 : détecteur de défauts typés | vis manquante | 0,785 | 0,458 |
| Étape 2 : détecteur de défauts typés | marque d'encre | 0,000 | 0,000 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="medias/graphiques/entrainement_sombre.png">
  <img alt="Courbes de mAP sur la validation pendant l'entraînement des deux détecteurs" src="medias/graphiques/entrainement.png" width="860">
</picture>
<!-- fin:entrainement -->

Les durées sont des temps d'horloge. Pendant ces mesures, deux entraînements se partageaient le même GPU : un entraînement lancé seul est plus court.

<a id="verdict-par-piece" name="verdict-par-piece"></a>

## Verdict par pièce

<!-- debut:seuil -->
Seuil de décision : **0,43**, choisi sur la validation seulement (2 passages défectueux, 2 conformes) : c'est le milieu entre le score de la pièce défectueuse la moins suspecte (0,77) et celui de la pièce conforme la plus suspecte (0,08). Réglages fixés avant de regarder le test : suiveur « IoU maison », moyenne des 3 images les plus suspectes, vue concluante à partir de 5 images suivies, fusion des caméras par le maximum.
<!-- fin:seuil -->

<!-- debut:verdicts -->
**Matrice de confusion par pièce**

| Vérité ↓ · verdict → | OK | NOK | Non concluant | Total |
| --- | ---: | ---: | ---: | ---: |
| **pièce conforme** | 4 | 1 | 0 | 5 |
| **pièce défectueuse** | 6 | 14 | 0 | 20 |

| Mesure par pièce (test) | Valeur | Intervalle à 95 % (Wilson) |
| --- | ---: | ---: |
| Rappel des pièces défectueuses | 70 % (14 sur 20) | 48 % à 86 % |
| Précision du verdict NOK | 93 % | — |
| Taux de rejet des pièces conformes | 20 % (1 sur 5) | 4 % à 62 % |
| AUROC du score par pièce | 0,86 | — |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="medias/graphiques/verdicts_sombre.png">
  <img alt="Verdicts par type de défaut et par condition de prise de vue" src="medias/graphiques/verdicts.png" width="860">
</picture>

**Lecture des erreurs.** 6 pièces défectueuses acceptées à tort : 6 de type « marque d'encre » (pièce physique 7+8); 2 en condition « convoyeur 1,55 fois plus rapide », 4 en condition « nominale ». Le plus haut score parmi elles est 0,07 pour un seuil de 0,43, loin sous le seuil : le détecteur ne voit rien, il n'hésite pas. Pièce conforme rejetée à tort : condition « objets parasites sur le convoyeur », défaut annoncé « vis manquante » par la caméra 1, score 0,59 (passage `connector/OK/with_background_objects/-/exp_20250812_152527`).

**Par type de défaut**

| Type de défaut (vérité) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes acceptées | Conformes rejetées à tort | Non concluantes |
| --- | ---: | ---: | ---: | ---: | ---: |
| fente de borne brisée | 8 sur 8 | 0 | — | 0 | 0 |
| marque d'encre | 0 sur 6 | 6 | — | 0 | 0 |
| vis manquante | 6 sur 6 | 0 | — | 0 | 0 |

**Par condition de prise de vue**

| Condition | Défectueuses détectées | Défectueuses acceptées à tort | Conformes acceptées | Conformes rejetées à tort | Non concluantes |
| --- | ---: | ---: | ---: | ---: | ---: |
| volet fermé (peu de lumière) | 2 sur 2 | 0 | 1 sur 1 | 0 | 0 |
| volet à moitié fermé | 2 sur 2 | 0 | — | 0 | 0 |
| convoyeur 1,55 fois plus rapide | 0 sur 2 | 2 | 1 sur 1 | 0 | 0 |
| nominale | 9 sur 13 | 4 | 2 sur 2 | 0 | 0 |
| objets parasites sur le convoyeur | 1 sur 1 | 0 | 0 sur 1 | 1 | 0 |

**Par pièce physique**

| Pièce défectueuse (numéro) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes acceptées | Conformes rejetées à tort | Non concluantes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 6 sur 6 | 0 | — | 0 | 0 |
| 3 | 8 sur 8 | 0 | — | 0 | 0 |
| 7+8 | 0 sur 6 | 6 | — | 0 | 0 |

**Le type annoncé est-il le bon ?** (ligne : vérité; colonne : ce que le système annonce)

| Vérité ↓ · annonce → | aucun défaut (OK) | fente de borne brisée | vis manquante | marque d'encre | non concluant |
| --- | ---: | ---: | ---: | ---: | ---: |
| **vis manquante** | 0 | 0 | 6 | 0 | 0 |
| **fente de borne brisée** | 0 | 7 | 1 | 0 | 0 |
| **marque d'encre** | 6 | 0 | 0 | 0 | 0 |
| **pièce conforme** | 4 | 0 | 1 | 0 | 0 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="medias/graphiques/scores_sombre.png">
  <img alt="Score de chaque passage de test, comparé au seuil" src="medias/graphiques/scores.png" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="medias/graphiques/seuil_sombre.png">
  <img alt="Erreurs sur le test en fonction du seuil" src="medias/graphiques/seuil.png" width="860">
</picture>
<!-- fin:verdicts -->

## Par vue et par image

Une pièce défectueuse ne montre pas son défaut à toutes les caméras ni sur toutes les images. C'est la raison d'être du verdict par pièce.

<!-- debut:vues_images -->
| Mesure (test) | Valeur |
| --- | ---: |
| Vues (une caméra, un passage) | 75 |
| Vues où un défaut est annoté | 56 |
| … signalées par le système | 39 sur 56 |
| Vues sans défaut annoté | 19 |
| … signalées à tort | 1 sur 19 |
| Vues non concluantes | 0 |
| AUROC du score par vue | 0,84 (intervalle à 95 % : 0,74 à 0,92) |
| Images de test | 2 422 |
| AUROC de la confiance par image | 0,83 |
| Images avec défaut annoté où la pièce est suivie | 1 377 sur 1 378 |
| Images avec défaut annoté où un défaut est signalé | 874 sur 1 378 |
| … dont au bon endroit (la boîte prédite touche la boîte annotée) | 870 sur 874 |
<!-- fin:vues_images -->

## Suivi

Mesures par objet : pièces retrouvées, pièces manquées, identifiants en trop (une même pièce comptée deux fois), fausses pistes.

<!-- debut:suivi -->
| Vues | Pièces retrouvées | Pièces manquées | Identifiants en trop | Changements d'identifiant | Fausses pistes | Précision des pistes | Rappel des pièces | Images couvertes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **toutes les vues de test** | 75 sur 75 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 98,2 % |
| volet fermé (peu de lumière) | 9 sur 9 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 99,1 % |
| volet à moitié fermé | 6 sur 6 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 98,2 % |
| convoyeur 1,55 fois plus rapide | 9 sur 9 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 98,0 % |
| nominale | 45 sur 45 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 98,1 % |
| objets parasites sur le convoyeur | 6 sur 6 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 98,0 % |
| caméra 0 | 25 sur 25 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 97,2 % |
| caméra 1 | 25 sur 25 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 99,0 % |
| caméra 2 | 25 sur 25 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 98,2 % |
<!-- fin:suivi -->

<a id="suiveur-maison-compare-a-bytetrack-et-convoyeur-plus-rapide" name="suiveur-maison-compare-a-bytetrack-et-convoyeur-plus-rapide"></a>

## Suiveur maison comparé à ByteTrack, et convoyeur plus rapide

Les quatre variantes reçoivent exactement les mêmes détections. ByteTrack est utilisé avec les réglages par défaut d'Ultralytics, sans ajustement à ce jeu de données : la comparaison dit ce que donne chaque suiveur « tel quel », pas ce que ByteTrack pourrait donner une fois réglé.

<!-- debut:suiveurs -->
| Suiveur | Pièces retrouvées | Pièces manquées | Identifiants en trop | Changements d'identifiant | Fausses pistes | Précision des pistes | Rappel des pièces | Images couvertes | Temps du suiveur par image | Défectueuses détectées | Conformes acceptées |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IoU maison | 75 sur 75 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 98,2 % | 10,3 µs | 14 sur 20 | 4 sur 5 |
| IoU maison + prédiction du mouvement | 75 sur 75 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 99,2 % | 12,1 µs | 14 sur 20 | 4 sur 5 |
| ByteTrack (réglages par défaut) | 75 sur 75 | 0 | 51 | 51 | 0 | 100,0 % | 100,0 % | 94,3 % | 92,2 µs | 14 sur 20 | 4 sur 5 |
| aucun suivi | 75 sur 75 | 0 | 0 | 0 | 0 | 100,0 % | 100,0 % | 99,5 % | 0,4 µs | 14 sur 20 | 4 sur 5 |

**Où ByteTrack (réglages par défaut) coupe la piste.** Sur ses 51 changements d'identifiant, 43 surviennent pendant que la pièce touche le bord de l'image : elle entre dans le champ ou en sort, et sa boîte change de taille d'une image à l'autre.

**Ce que le suivi change au verdict.** Rien, sur ce jeu de données : les 4 variantes rendent les mêmes verdicts, y compris « aucun suivi », qui garde simplement la détection la plus confiante de chaque image. C'est attendu, puisqu'une seule pièce traverse le champ à chaque passage. Le suivi sert à compter chaque pièce une seule fois : sur une ligne où les pièces se suivent, chaque identifiant en trop serait une pièce comptée deux fois.

**Convoyeur plus rapide, simulé en ne gardant qu'une image sur N** (le seuil reste celui de la cadence réelle).

Vues où la pièce est retrouvée :

| Cadence simulée | IoU maison | IoU maison + prédiction du mouvement | ByteTrack (réglages par défaut) | aucun suivi |
| --- | ---: | ---: | ---: | ---: |
| toutes les images (15 images/s) | 75 sur 75 | 75 sur 75 | 75 sur 75 | 75 sur 75 |
| 1 image sur 2 (7,5 images/s) | 75 sur 75 | 75 sur 75 | 75 sur 75 | 75 sur 75 |
| 1 image sur 3 (5 images/s) | 75 sur 75 | 75 sur 75 | 71 sur 75 | 75 sur 75 |
| 1 image sur 4 (3,75 images/s) | 66 sur 75 | 66 sur 75 | 66 sur 75 | 75 sur 75 |
| 1 image sur 6 (2,5 images/s) | 0 sur 75 | 0 sur 75 | 0 sur 75 | 75 sur 75 |

Pièces défectueuses détectées · acceptées à tort · passages non concluants :

| Cadence simulée | IoU maison | IoU maison + prédiction du mouvement | ByteTrack (réglages par défaut) | aucun suivi |
| --- | ---: | ---: | ---: | ---: |
| toutes les images (15 images/s) | 14 · 6 · 0 | 14 · 6 · 0 | 14 · 6 · 0 | 14 · 6 · 0 |
| 1 image sur 2 (7,5 images/s) | 14 · 6 · 0 | 14 · 6 · 0 | 14 · 6 · 0 | 14 · 6 · 0 |
| 1 image sur 3 (5 images/s) | 14 · 6 · 0 | 14 · 6 · 0 | 14 · 6 · 1 | 14 · 6 · 0 |
| 1 image sur 4 (3,75 images/s) | 14 · 4 · 3 | 14 · 4 · 3 | 14 · 4 · 3 | 14 · 6 · 0 |
| 1 image sur 6 (2,5 images/s) | 1 · 0 · 24 | 1 · 0 · 24 | 1 · 0 · 24 | 14 · 6 · 0 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="medias/graphiques/suiveurs_sombre.png">
  <img alt="Suivi et verdicts selon la cadence simulée, pour chaque suiveur" src="medias/graphiques/suiveurs.png" width="860">
</picture>
<!-- fin:suiveurs -->

## Ce que rapporte chaque choix de conception

Pour chaque variante, le seuil est choisi de nouveau sur la validation avec la même règle, puis appliqué au test.

<!-- debut:ablations -->
**Caméras utilisées**

| Caméras | Seuil (validation) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes rejetées à tort | Non concluantes | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| caméra 0 | 0,38 | 13 sur 20 | 7 | 1 sur 5 | 0 | 0,72 |
| caméra 1 | 0,42 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,91 |
| caméra 2 | 0,39 | 12 sur 20 | 8 | 0 sur 5 | 0 | 0,90 |
| caméra 0 + caméra 1 | 0,42 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,83 |
| caméra 0 + caméra 2 | 0,39 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,81 |
| caméra 1 + caméra 2 | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,92 |
| **caméra 0 + caméra 1 + caméra 2** (chaîne publiée) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="medias/graphiques/cameras_sombre.png">
  <img alt="Pièces défectueuses détectées selon les caméras utilisées" src="medias/graphiques/cameras.png" width="860">
</picture>

**Règle de vote sur les images d'une vue**

| Règle | Seuil (validation) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes rejetées à tort | Non concluantes | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| image la plus suspecte (k=1) | 0,44 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| **moyenne des 3 plus suspectes (k=3)** (chaîne publiée) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| moyenne des 5 plus suspectes (k=5) | 0,41 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| moyenne de toutes les images | 0,31 | 14 sur 20 | 6 | 0 sur 5 | 0 | 0,87 |
| médiane de toutes les images | 0,36 | 14 sur 20 | 6 | 0 sur 5 | 0 | 0,85 |
| dernière image suivie seulement | 0,00 | 20 sur 20 | 0 | 5 sur 5 | 0 | 0,68 |

*« dernière image suivie seulement » : seuil de 0,00. Sur la validation, cette règle ne sépare pas les pièces défectueuses des conformes; avec un seuil nul, toutes les pièces sont rejetées.*

**Fusion des trois caméras**

| Règle | Seuil (validation) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes rejetées à tort | Non concluantes | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **maximum des caméras** (chaîne publiée) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| moyenne des caméras | 0,39 | 14 sur 20 | 6 | 0 sur 5 | 0 | 0,87 |

**Nombre d'images suivies exigé pour qu'une vue soit concluante**

| Exigence | Seuil (validation) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes rejetées à tort | Non concluantes | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| au moins 1 image suivie | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| **au moins 5 images suivies** (chaîne publiée) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| au moins 10 images suivies | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| au moins 15 images suivies | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |

**Images où la pièce touche le bord de l'image**

| Variante | Seuil (validation) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes rejetées à tort | Non concluantes | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **toutes les images suivies** (chaîne publiée) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| sans les images où la pièce touche le bord | 0,42 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,81 |

**Position du défaut par rapport à la boîte de la pièce**

| Variante | Seuil (validation) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes rejetées à tort | Non concluantes | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **tous les défauts du recadrage** (chaîne publiée) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| seulement les défauts dans la boîte de la pièce | 0,43 | 14 sur 20 | 6 | 0 sur 5 | 0 | 0,84 |

**Avec ou sans suivi**

| Variante | Seuil (validation) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes rejetées à tort | Non concluantes | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **suiveur IoU** (chaîne publiée) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| sans suivi (détection la plus confiante) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |

**Deux étapes ou une seule**

| Variante | Seuil (validation) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes rejetées à tort | Non concluantes | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **deux étapes : pièce, puis défaut sur le recadrage** (chaîne publiée) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| une étape : défaut sur l'image complète à 1280 px | 0,54 | 14 sur 20 | 6 | 0 sur 5 | 0 | 0,98 |

**Défauts typés ou une seule classe**

| Variante | Seuil (validation) | Défectueuses détectées | Défectueuses acceptées à tort | Conformes rejetées à tort | Non concluantes | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **défauts typés (fente brisée, vis manquante, marque d'encre)** (chaîne publiée) | 0,43 | 14 sur 20 | 6 | 1 sur 5 | 0 | 0,86 |
| une seule classe « defaut » | 0,42 | 15 sur 20 | 5 | 0 sur 5 | 0 | 0,84 |

**Lecture.** Sur ce test, 6 variantes font au moins aussi bien que la chaîne publiée (14 sur 20 défectueuses détectées, 1 sur 5 conforme rejetée à tort, AUROC 0,86) sur les deux types d'erreur, et mieux sur au moins un : *moyenne de toutes les images* (14 sur 20 détectées, 0 rejetée à tort, AUROC 0,87); *médiane de toutes les images* (14 sur 20 détectées, 0 rejetée à tort, AUROC 0,85); *moyenne des caméras* (14 sur 20 détectées, 0 rejetée à tort, AUROC 0,87); *seulement les défauts dans la boîte de la pièce* (14 sur 20 détectées, 0 rejetée à tort, AUROC 0,84); *une étape : défaut sur l'image complète à 1280 px* (14 sur 20 détectées, 0 rejetée à tort, AUROC 0,98); *une seule classe « defaut »* (15 sur 20 détectées, 0 rejetée à tort, AUROC 0,84). L'écart est de 2 pièces au plus sur 25 : c'est trop peu pour départager ces variantes.
<!-- fin:ablations -->

Ces tableaux mesurent ce que pèse chaque choix; ils ne servent pas à en changer après coup. Remplacer la chaîne publiée par la variante qui réussit le mieux ici reviendrait à régler le système sur le test. Une de ces variantes, *seulement les défauts dans la boîte de la pièce*, a donc été jugée ailleurs que sur ce test, dans les 4 plis officiels et selon une grille écrite avant la mesure : [étape 7 du journal](amelioration_continue.md#etape-7-un-defaut-ne-compte-que-sil-est-sur-la-piece).

<a id="validation-croisee-sur-les-4-plis-officiels" name="validation-croisee-sur-les-4-plis-officiels"></a>

## Validation croisée sur les 4 plis officiels

Dans le découpage de base, certains passages conformes du test viennent de connecteurs déjà vus à l'entraînement. Les 4 plis officiels de ConveyorAD corrigent ce point : chaque connecteur conforme est jugé une seule fois, par un modèle qui ne l'a jamais vu. Le côté défectueux est identique d'un pli à l'autre; il mesure donc la stabilité d'un entraînement à l'autre. Les entraînements des plis comptent deux fois moins d'époques que celui du découpage de base.

<!-- debut:plis -->
| Pli | Seuil | Défectueuses détectées | Défectueuses acceptées à tort | Conformes acceptées | Conformes rejetées à tort | Non concluantes | AUROC | Pièces retrouvées (vues) | Identifiants en trop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pli 0 | 0,50 | 14 sur 20 | 6 | 4 sur 4 | 0 | 0 | 0,91 | 72 sur 72 | 0 |
| pli 1 | 0,42 | 14 sur 20 | 6 | 3 sur 4 | 1 | 0 | 0,89 | 72 sur 72 | 0 |
| pli 2 | 0,41 | 15 sur 20 | 5 | 4 sur 4 | 0 | 0 | 0,90 | 72 sur 72 | 0 |
| pli 3 | 0,45 | 14 sur 20 | 6 | 2 sur 2 | 0 | 0 | 1,00 | 66 sur 66 | 0 |

- **Pièces conformes, connecteur jamais vu par le modèle qui les juge** : 13 sur 14 acceptées, 1 rejetée à tort, 0 non concluante (taux de rejet : 7 %, intervalle à 95 % : 1 % à 32 %).
- **Pièces défectueuses** (les mêmes 20 passages, jugés par 4 modèles entraînés séparément) : de 14 à 15 détectées selon le pli; 14 détectées par les 4 modèles, 5 par aucun.

| Type de défaut | Passages | Détectés par les 4 modèles | Détectés par aucun | Détections par pli |
| --- | ---: | ---: | ---: | ---: |
| vis manquante | 6 | 6 | 0 | 6 · 6 · 6 · 6 |
| fente de borne brisée | 8 | 8 | 0 | 8 · 8 · 8 · 8 |
| marque d'encre | 6 | 0 | 5 | 0 · 0 · 1 · 0 |
<!-- fin:plis -->

## Latence, quantification et TensorRT

<!-- debut:latence -->
| Moteur | Matériel | Étape 1 (ms) | Recadrage (ms) | Étape 2 (ms) | Chaîne, médiane (ms) | Chaîne, p95 (ms) | Images/s | Tient le budget au p95 ? |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch FP32 | Apple M4 Pro (GPU Apple, MPS) | 9,1 | 3,2 | 7,2 | **19,9** | 26,6 | 50,2 | non |
| PyTorch FP32 | Apple M4 Pro (processeur) | 20,1 | 3,2 | 21,7 | **45,6** | 51,8 | 21,9 | non |
| PyTorch FP32 | Tesla T4 | 12,2 | 7,0 | 10,4 | **29,7** | 36,5 | 33,7 | non |
| ONNX Runtime FP32 | Apple M4 Pro (processeur) | 8,8 | 3,3 | 12,4 | **24,9** | 28,7 | 40,2 | non |
| ONNX Runtime FP16 | Apple M4 Pro (processeur) | 9,7 | 3,3 | 13,7 | **27,1** | 30,9 | 36,9 | non |
| ONNX Runtime INT8 | Apple M4 Pro (processeur) | 9,7 | 3,3 | 13,3 | **26,7** | 30,6 | 37,5 | non |
| TensorRT FP32 | Tesla T4 | 9,4 | 6,9 | 8,8 | **25,4** | 31,8 | 39,3 | non |
| TensorRT FP16 | Tesla T4 | 6,8 | 6,7 | 5,7 | **19,3** | 25,4 | 51,7 | non |
| TensorRT INT8 | Tesla T4 | 6,7 | 6,6 | 5,3 | **18,8** | 25,1 | 53,1 | non |
| Core ML FP32 | Apple M4 Pro (processeur et moteur neuronal) | 14,3 | 2,9 | 16,8 | **34,3** | 39,1 | 29,1 | non |
| Core ML FP16 | Apple M4 Pro (processeur et moteur neuronal) | 5,3 | 3,0 | 5,9 | **14,4** | 19,5 | 69,3 | oui |
| Core ML INT8 | Apple M4 Pro (processeur et moteur neuronal) | 5,4 | 2,9 | 5,9 | **14,4** | 19,2 | 69,3 | oui |

Budget de cadence : 22,2 ms par image. C'est le temps dont dispose un seul accélérateur pour suivre 3 caméras à 15 images/s traitées en série; une chaîne ne le tient que si son 95e centile reste dessous. Lot de 1, images déjà en mémoire, premières images d'échauffement exclues; une latence ne se compare que sur le même matériel. Les lignes PyTorch du tableau viennent du banc de latence (300 images par matériel). Chaque banc de quantification remesure les poids PyTorch dans sa propre exécution : 42,8 ms de médiane sur Apple M4 Pro (processeur), sur 2 417 images; 32,0 ms de médiane sur Tesla T4, sur 2 417 images; 19,3 ms de médiane sur Apple M4 Pro (GPU Apple, MPS), sur 2 417 images. Le banc de latence et chaque banc de quantification sont des exécutions distinctes : pour un même matériel, leurs médianes diffèrent, et chaque variante quantifiée se compare à la référence de son propre banc.

Ce tableau mesure une image à la fois. En direct, les images passent par lots : 40 ms pour 2,6 images en moyenne, soit 15,3 ms par image. Sur le flux de 3 caméras à 15 images/s, 2 422 images sur 2 422 sont passées dans les deux modèles (voir [Inspection en direct](fonctionnement.md#inspection-en-direct)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="medias/graphiques/latence_sombre.png">
  <img alt="Latence de la chaîne par étape, comparée au budget de cadence" src="medias/graphiques/latence.png" width="860">
</picture>
<!-- fin:latence -->

**Quantification mesurée sur le processeur, avec ONNX Runtime.** Faute de GPU NVIDIA sur la machine de développement, le banc de quantification (`inspection/quantification.py`) tourne d'abord avec un moteur disponible partout : chaque étape est exportée en ONNX, en FP32, en FP16 puis en INT8 avec une calibration qui ne lit que des images d'entraînement, et chaque variante repasse toute la chaîne sur la validation et le test. En INT8, seules les couches à poids (les convolutions) passent en entiers sur 8 bits, avec une échelle par canal; les fonctions d'activation et la tête de détection restent en virgule flottante, avec une conversion à l'entrée et à la sortie de chaque convolution. C'est le même banc qui mesure TensorRT plus bas : seul le moteur change.

<!-- debut:quantification onnxruntime -->
| Variante | Étape 1 : mAP50 / mAP50-95 | Étape 2 : mAP50 / mAP50-95 | Seuil (validation) | Défectueuses détectées | Conformes acceptées | Mêmes verdicts que la référence | Chaîne : médiane / p95 (ms) | Taille des deux modèles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (référence) | 0,990 / 0,981 | 0,553 / 0,273 | 0,43 | 14 sur 20 | 4 sur 5 | — | 42,8 / 49,1 | 10,9 Mo |
| ONNX Runtime FP32 | 0,990 / 0,981 | 0,553 / 0,273 | 0,43 | 14 sur 20 | 4 sur 5 | 25 sur 25 | 24,9 / 28,7 | 20,8 Mo |
| ONNX Runtime FP16 | 0,990 / 0,980 | 0,554 / 0,273 | 0,45 | 14 sur 20 | 4 sur 5 | 25 sur 25 | 27,1 / 30,9 | 11,2 Mo |
| **ONNX Runtime INT8** | 0,990 / 0,976 | 0,548 / 0,264 | 0,44 | 14 sur 20 | 4 sur 5 | 25 sur 25 | 26,7 / 30,6 | 7,2 Mo |

Matériel : Apple M4 Pro (processeur); ONNX Runtime 1.32.0, ONNX 1.23.2, Ultralytics 8.4.226. Toutes les variantes sont mesurées dans la même exécution, sur les mêmes images; pour chacune, le seuil est choisi de nouveau sur la validation avec la même règle. Calibration INT8 : partition « train » seulement (50 % des images d'entraînement), aucune image de validation ni de test. Ultralytics enregistre les poids PyTorch en demi-précision : leur fichier est donc plus petit que l'export FP32. La référence PyTorch pèse 10,9 Mo dans ce banc et 11,0 Mo dans celui de TensorRT : chaque banc pèse les fichiers de poids qu'il a lus sur sa machine. Ces deux fichiers donnent les mêmes mAP : la copie que `scripts/preparer_poids.py` écrit pour partager les poids retire les chemins de la machine d'entraînement sans toucher aux tenseurs, et sa taille n'est pas celle de l'original.

**Lecture.** Les mêmes poids, exécutés par ONNX Runtime en FP32 plutôt que par PyTorch : la latence médiane de la chaîne passe de 42,8 à 24,9 ms par image, et le mAP50-95 ne change pas (0,981 à l'étape 1, 0,273 à l'étape 2). En FP16, la chaîne prend 27,1 ms par image et 25 sur 25 verdicts restent ceux de la référence. En INT8, les deux modèles sont 2,9 fois plus petits et la chaîne prend 26,7 ms par image; le mAP50-95 passe à 0,976 (étape 1) et à 0,264 (étape 2), et 25 sur 25 verdicts restent ceux de la référence (écart de score par pièce : 0,043 en moyenne, 0,305 au plus). Sur ce matériel, INT8 n'accélère pas la chaîne par rapport à FP32 : ce qu'il apporte ici, c'est la taille des modèles. Budget de cadence de 22,2 ms par image, sur ce matériel : aucune variante ne le tient, même à la médiane.
<!-- fin:quantification -->

**TensorRT, sur un GPU NVIDIA.** La machine de développement n'en a pas : cette mesure vient d'un GPU T4 gratuit de Kaggle, où le notebook du dépôt (`notebooks/vigieligne_kaggle_t4.ipynb`) a lancé `scripts/banc_tensorrt.py` sur les mêmes poids que le reste des mesures. Les moteurs sont exportés avec des axes dynamiques : l'étape 1 reçoit la même image rectangulaire qu'avec PyTorch et ONNX Runtime, et seuls le moteur et la précision changent.

<!-- debut:quantification tensorrt -->
| Variante | Étape 1 : mAP50 / mAP50-95 | Étape 2 : mAP50 / mAP50-95 | Seuil (validation) | Défectueuses détectées | Conformes acceptées | Mêmes verdicts que la référence | Chaîne : médiane / p95 (ms) | Taille des deux modèles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (référence) | 0,990 / 0,981 | 0,553 / 0,273 | 0,43 | 14 sur 20 | 4 sur 5 | — | 32,0 / 38,6 | 11,0 Mo |
| TensorRT FP32 | 0,990 / 0,981 | 0,553 / 0,273 | 0,43 | 14 sur 20 | 4 sur 5 | 25 sur 25 | 25,4 / 31,8 | 24,2 Mo |
| TensorRT FP16 | 0,990 / 0,981 | 0,553 / 0,273 | 0,43 | 14 sur 20 | 4 sur 5 | 25 sur 25 | 19,3 / 25,4 | 15,2 Mo |
| **TensorRT INT8** | 0,990 / 0,977 | 0,541 / 0,260 | 0,44 | 14 sur 20 | 4 sur 5 | 25 sur 25 | 18,8 / 25,1 | 13,7 Mo |

Matériel : Tesla T4; TensorRT 10.16.1.11 (paquet `tensorrt-cu12`), PyTorch 2.11.0+cu130, Ultralytics 8.4.226. Toutes les variantes sont mesurées dans la même exécution, sur les mêmes images; pour chacune, le seuil est choisi de nouveau sur la validation avec la même règle. Calibration INT8 : partition « train » seulement (50 % des images d'entraînement), aucune image de validation ni de test. Ultralytics enregistre les poids PyTorch en demi-précision : leur fichier est donc plus petit que l'export FP32. La référence PyTorch pèse 11,0 Mo dans ce banc et 10,9 Mo dans ceux d'ONNX Runtime et de Core ML : chaque banc pèse les fichiers de poids qu'il a lus sur sa machine. Ces fichiers donnent les mêmes mAP : la copie que `scripts/preparer_poids.py` écrit pour partager les poids retire les chemins de la machine d'entraînement sans toucher aux tenseurs, et sa taille n'est pas celle de l'original.

**Lecture.** Les mêmes poids, exécutés par TensorRT en FP32 plutôt que par PyTorch : la latence médiane de la chaîne passe de 32,0 à 25,4 ms par image, et le mAP50-95 ne change pas (0,981 à l'étape 1, 0,273 à l'étape 2). En FP16, la chaîne prend 19,3 ms par image et 25 sur 25 verdicts restent ceux de la référence. En INT8, les deux modèles sont 1,8 fois plus petits et la chaîne prend 18,8 ms par image; le mAP50-95 passe à 0,977 (étape 1) et à 0,260 (étape 2), et 25 sur 25 verdicts restent ceux de la référence (écart de score par pièce : 0,037 en moyenne, 0,130 au plus). Sur ce matériel, INT8 retire 26 % de la latence médiane de FP32. Budget de cadence de 22,2 ms par image, sur ce matériel : tenu à la médiane par FP16 et INT8, mais dépassé au 95e centile par toutes les variantes.
<!-- fin:quantification -->

**Core ML, sur la machine de développement.** C'est l'étape 5 du [journal](amelioration_continue.md) : les mêmes poids, exécutés par le moteur d'Apple, pour savoir si le budget de cadence tient au 95e centile sans changer un verdict. Le protocole est entré dans le dépôt avant la mesure (`configs/latence_coreml.toml`) : trois variantes et aucune autre, des formes d'entrée fixes, une référence PyTorch remesurée dans la même exécution, et une grille de lecture qui demande à la fois le 95e centile sous le budget et tous les verdicts de la référence. Le banc est celui des deux autres moteurs; il tourne dans un environnement à part (`requirements-coreml.txt`), parce que l'export Core ML demande une version de NumPy plus ancienne que celle des mesures publiées.

<!-- debut:quantification coreml -->
| Variante | Étape 1 : mAP50 / mAP50-95 | Étape 2 : mAP50 / mAP50-95 | Seuil (validation) | Défectueuses détectées | Conformes acceptées | Mêmes verdicts que la référence | Chaîne : médiane / p95 (ms) | Taille des deux modèles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (référence) | 0,990 / 0,981 | 0,553 / 0,273 | 0,43 | 14 sur 20 | 4 sur 5 | — | 19,3 / 26,0 | 10,9 Mo |
| Core ML FP32 | 0,990 / 0,964 | 0,551 / 0,273 | 0,43 | 14 sur 20 | 4 sur 5 | 25 sur 25 | 34,3 / 39,1 | 19,6 Mo |
| Core ML FP16 | 0,990 / 0,961 | 0,551 / 0,272 | 0,42 | 14 sur 20 | 4 sur 5 | 25 sur 25 | 14,4 / 19,5 | 10,0 Mo |
| **Core ML INT8** | 0,990 / 0,961 | 0,553 / 0,275 | 0,43 | 14 sur 20 | 4 sur 5 | 25 sur 25 | 14,4 / 19,2 | 5,4 Mo |

Matériel : Apple M4 Pro (processeur et moteur neuronal); Core ML Tools 9.0, macOS 26.6.2, PyTorch 2.15.0, NumPy 2.3.5, Ultralytics 8.4.226. Toutes les variantes sont mesurées dans la même exécution, sur les mêmes images; pour chacune, le seuil est choisi de nouveau sur la validation avec la même règle. « INT8 » désigne ici autre chose qu'avec les deux autres moteurs : poids sur 8 bits par palettisation (k-moyennes), calculs en FP16, aucune image lue. Formes d'entrée fixes : 480 × 640 px à l'étape 1, 640 × 640 px à l'étape 2. La référence PyTorch tourne sur Apple M4 Pro (GPU Apple, MPS). Core ML a chargé chaque modèle avec le processeur et le moteur neuronal. Opérations que Core ML annonce sur le moteur neuronal, les autres allant au processeur : Core ML FP32, 0 sur 279 à l'étape 1 et 0 sur 279 à l'étape 2; Core ML FP16, 279 sur 281 à l'étape 1 et 279 sur 281 à l'étape 2; Core ML INT8, 279 sur 281 à l'étape 1 et 279 sur 281 à l'étape 2. C'est une annonce de Core ML avant l'exécution, pas une mesure. Ultralytics enregistre les poids PyTorch en demi-précision : leur fichier est donc plus petit que l'export FP32. La référence PyTorch pèse 10,9 Mo dans ce banc et 11,0 Mo dans celui de TensorRT : chaque banc pèse les fichiers de poids qu'il a lus sur sa machine. Ces deux fichiers donnent les mêmes mAP : la copie que `scripts/preparer_poids.py` écrit pour partager les poids retire les chemins de la machine d'entraînement sans toucher aux tenseurs, et sa taille n'est pas celle de l'original.

**Lecture.** Les mêmes poids, exécutés par Core ML en FP32 plutôt que par PyTorch : la latence médiane de la chaîne passe de 19,3 à 34,3 ms par image, et le mAP50-95 passe de 0,981 à 0,964 (étape 1) et de 0,273 à 0,273 (étape 2). En FP16, la chaîne prend 14,4 ms par image et 25 sur 25 verdicts restent ceux de la référence. En INT8, les deux modèles sont 3,6 fois plus petits et la chaîne prend 14,4 ms par image; le mAP50-95 passe à 0,961 (étape 1) et à 0,275 (étape 2), et 25 sur 25 verdicts restent ceux de la référence (écart de score par pièce : 0,012 en moyenne, 0,040 au plus). Sur ce matériel, INT8 retire 58 % de la latence médiane de FP32. Budget de cadence de 22,2 ms par image, sur ce matériel : tenu à la médiane par les poids PyTorch, FP16 et INT8, et au 95e centile par FP16 et INT8 seulement.

**Lecture selon le protocole** (`configs/latence_coreml.toml`, écrit avant la mesure) : budget tenu. Core ML INT8 reste sous le budget au 95e centile et rend le verdict de la référence pour chacun des 25 passages de test; Core ML FP16 aussi.
<!-- fin:quantification -->

## Limites

<!-- debut:limites -->
- **Très peu de pièces défectueuses.** ConveyorAD ne contient que 6 pièces physiques défectueuses, dont 3 dans le test (20 passages). Les passages d'une même pièce ne sont pas indépendants : les intervalles de confiance, calculés par passage, sont donc optimistes, et aucun résultat d'ici ne se généralise à une ligne de production.
- **Un type de défaut n'est jamais montré à l'entraînement.** Dans les découpages officiels, « marque d'encre » n'existe que dans le test. Un détecteur supervisé ne peut pas apprendre ce qu'il n'a jamais vu : ici, aucun de ces 6 passages n'est détecté. Deux méthodes d'anomalies essayées à part en rejettent 6, la seconde en regardant l'encre, mais aussi des pièces conformes ([détail](branche_anomalies.md)). C'est la limite la plus importante de l'approche, et une vraie question d'une usine à l'autre.
- **Le seuil repose sur 4 passages de validation**, dont les pièces défectueuses (1, 4) sont aussi dans l'entraînement (ce sont d'autres passages des mêmes pièces). Le seuil est donc probablement optimiste; une usine le réglerait sur beaucoup plus de pièces.
<!-- fin:limites -->
- **Dans le découpage de base, des connecteurs conformes du test ont été vus à l'entraînement.** La validation croisée sur les 4 plis corrige ce point, avec des entraînements plus courts.
- **Une seule pièce à la fois.** Sur ConveyorAD, une seule pièce traverse le champ : le suivi n'est jamais mis en difficulté par des croisements ou des occlusions. L'essai à cadence réduite est une simulation (une image sur N), pas un convoyeur réellement plus rapide.
- **ByteTrack n'a pas été réglé.** Il est comparé avec ses réglages par défaut.
- **TensorRT est mesuré sur un GPU T4 partagé de Kaggle, pas sur un serveur d'usine.** La machine de développement n'a pas de GPU NVIDIA. Sur le T4, seuls le banc de quantification et la latence image par image ont tourné : l'inspection en direct, avec ses trois flux et son tampon, n'y a pas été rejouée. Le recadrage, fait par le processeur, y prend une part visible de la latence (voir le tableau), et un moteur TensorRT est lié au GPU et à la version qui l'ont construit : ces latences ne se transposent pas telles quelles à un autre matériel. De même, la quantification INT8 mesurée avec ONNX Runtime sur un processeur ne dit rien de ce que donne TensorRT sur un GPU : ce qu'un moteur INT8 gagne ou perd en vitesse dépend du matériel.
- **Le flux en direct est rejoué à partir du disque.** Aucune caméra physique n'est branchée : les fils de caméra relisent les enregistrements du test et les livrent à la cadence réelle. La latence de bout en bout part de cette livraison; elle ne couvre ni l'exposition du capteur, ni le transfert, ni le décodage. L'arrêt de ligne est simulé en relivrant la même image, sans le bruit d'un vrai capteur.
- **Le traitement en direct suppose une seule pièce à la fois dans le champ**, comme dans ConveyorAD : la sortie de la pièce est décidée quand plus aucune caméra ne la voit.
- **Le poste d'inspection est un outil de démonstration.** Il n'écoute que sur la machine locale, sans authentification ni gestion des utilisateurs. La file de révision produit des pré-annotations, mais aucun réentraînement n'est lancé à partir des corrections.
- **Une seule graine d'entraînement** pour le découpage de base. Les 4 plis donnent une idée de la variation d'un entraînement à l'autre, pas une étude de variance.

<a id="prochaines-etapes" name="prochaines-etapes"></a>

## Prochaines étapes

1. **Rejouer l'inspection en direct sur un GPU NVIDIA** avec les moteurs TensorRT : les trois flux, le tampon et le poste d'inspection, et pas seulement la latence image par image. Déplacer aussi le recadrage sur le GPU, puisque c'est aujourd'hui le processeur qui le fait.
2. **Détecter les défauts jamais vus.** Deux expériences, déclarées avant toute mesure, essaient une branche de détection d'anomalies qui n'apprend que des pièces conformes : [branche d'anomalies](branche_anomalies.md). Aucune n'est ajoutée à la chaîne : fusionner un tel score avec celui du détecteur supervisé serait une autre décision, à prendre sur d'autres pièces que celles de ce test.
3. **Caméras réelles.** Remplacer les fils qui rejouent le disque par une acquisition industrielle (caméras GigE Vision, déclenchement et horodatage matériels), et mesurer la latence capture comprise.
4. **Fermer la boucle de données.** Le second scénario du [cycle MLOps](cycle_mlops.md) réentraîne pour de bon, mais avec des passages d'entraînement retenus d'avance, qui arrivent comme des pièces de production. Il reste à réentraîner à partir de la file de révision corrigée par l'inspecteur, avec des pièces réellement nouvelles.
5. **Plusieurs pièces à la fois.** Éprouver le suiveur sur des scènes avec croisements et occlusions, et régler ByteTrack pour une comparaison à armes égales.
6. **Suivi des modèles en service.** Le registre, la vigilance et le retour arrière sont démontrés en laboratoire, sur un flux rejoué ([cycle MLOps](cycle_mlops.md)). Il reste à les brancher sur le journal de l'inspection en direct, avec de vraies étiquettes tardives, un échantillon d'audit des pièces acceptées et un déploiement progressif.

## Provenance des chiffres

<!-- debut:provenance -->
| Fichier de mesures | Commande qui le produit | Produit le |
| --- | --- | --- |
| `resultats/supervised_all/donnees.json` | `python scripts/conveyorad_vers_yolo.py` | présent |
| `resultats/supervised_all/entrainement_etape1.json` | `python scripts/entrainer.py --jeu etape1` | 2026-12-04 02:54 |
| `resultats/supervised_all/entrainement_etape2_type.json` | `python scripts/entrainer.py --jeu etape2_type` | 2026-12-04 03:52 |
| `resultats/supervised_all/brut/val.json.gz, resultats/supervised_all/brut/test.json.gz` | `python scripts/inferer_passages.py` | présent |
| `resultats/supervised_all/evaluation.json` | `python scripts/evaluer_passages.py` | 2026-12-04 03:54 |
| `resultats/supervised_all/suiveurs.json` | `python scripts/comparer_suiveurs.py` | 2026-12-04 03:54 |
| `resultats/supervised_all/ablations.json` | `python scripts/ablations.py` | 2026-12-04 12:48 |
| `resultats/supervised_all/defaut_sur_la_piece/confirmation.json` | `python scripts/defaut_sur_la_piece.py` | 2026-12-08 14:29 |
| `resultats/supervised_all/branche_anomalies_contour/contour.json` | `python scripts/branche_anomalies_contour.py` | 2026-12-08 15:12 |
| `resultats/supervised_all/chaine_v2/comparaison.json, resultats/supervised_all/chaine_v2/evaluation.json` | `python scripts/chaine_v2.py` | 2026-12-08 16:43 |
| `resultats/supervised_all/latence_mps.json` | `python scripts/mesurer_latence.py` | 2026-12-04 04:03 |
| `resultats/supervised_all/latence_cpu.json` | `python scripts/mesurer_latence.py --appareil cpu` | 2026-12-04 04:03 |
| `resultats/supervised_all/latence_cuda.json` | `python scripts/mesurer_latence.py --appareil 0` | 2026-12-04 13:50 |
| `resultats/supervised_all/onnxruntime.json` | `python scripts/banc_onnxruntime.py` | 2026-12-04 05:09 |
| `resultats/supervised_all/tensorrt.json` | `python scripts/banc_tensorrt.py` | 2026-12-04 13:50 |
| `resultats/supervised_all/coreml.json` | `python scripts/banc_coreml.py` | 2026-12-07 17:57 |
| `resultats/supervised_all/coreml_repetitions/modeles.json` | `python scripts/banc_coreml_repete.py exporter` | 2026-12-08 18:03 |
| `resultats/supervised_all/coreml_repetitions/ordinaire.json, resultats/supervised_all/coreml_repetitions/detail_ordinaire.json.gz` | `python scripts/banc_coreml_repete.py ordinaire` | 2026-12-08 18:06 |
| `resultats/supervised_all/coreml_repetitions/dedie.json, resultats/supervised_all/coreml_repetitions/detail_dedie.json.gz, resultats/supervised_all/coreml_repetitions/synthese.json` | `python scripts/banc_coreml_repete.py dedie` | 2026-12-08 19:07 |
| `resultats/supervised_all/flux_cameras/repetition_1.json, resultats/supervised_all/flux_cameras/detail_1.json.gz` | `python scripts/banc_flux.py mesurer` | 2026-12-10 10:12 |
| `resultats/supervised_all/flux_cameras/repetition_2.json, resultats/supervised_all/flux_cameras/detail_2.json.gz` | `python scripts/banc_flux.py mesurer` | 2026-12-10 10:25 |
| `resultats/supervised_all/flux_cameras/repetition_3.json, resultats/supervised_all/flux_cameras/detail_3.json.gz` | `python scripts/banc_flux.py mesurer` | 2026-12-10 10:37 |
| `resultats/supervised_all/flux_cameras/repetition_4.json, resultats/supervised_all/flux_cameras/detail_4.json.gz` | `python scripts/banc_flux.py mesurer` | 2026-12-10 10:50 |
| `resultats/supervised_all/flux_cameras/repetition_5.json, resultats/supervised_all/flux_cameras/detail_5.json.gz, resultats/supervised_all/flux_cameras/synthese.json` | `python scripts/banc_flux.py mesurer` | 2026-12-10 11:02 |
| `resultats/supervised_all/moins_de_pixels/modeles.json` | `python scripts/banc_pixels.py exporter` | 2026-12-16 00:28 |
| `resultats/supervised_all/moins_de_pixels/repetition_1.json, resultats/supervised_all/moins_de_pixels/detail_1.json.gz` | `python scripts/banc_pixels.py mesurer` | 2026-12-16 00:53 |
| `resultats/supervised_all/moins_de_pixels/repetition_2.json, resultats/supervised_all/moins_de_pixels/detail_2.json.gz` | `python scripts/banc_pixels.py mesurer` | 2026-12-16 01:08 |
| `resultats/supervised_all/moins_de_pixels/repetition_3.json, resultats/supervised_all/moins_de_pixels/detail_3.json.gz` | `python scripts/banc_pixels.py mesurer` | 2026-12-16 01:23 |
| `resultats/supervised_all/moins_de_pixels/repetition_4.json, resultats/supervised_all/moins_de_pixels/detail_4.json.gz` | `python scripts/banc_pixels.py mesurer` | 2026-12-16 01:38 |
| `resultats/supervised_all/moins_de_pixels/repetition_5.json, resultats/supervised_all/moins_de_pixels/detail_5.json.gz, resultats/supervised_all/moins_de_pixels/synthese.json` | `python scripts/banc_pixels.py mesurer` | 2026-12-16 01:53 |
| `resultats/supervised_all/moins_de_pixels/brut/` | `python scripts/banc_pixels.py mesurer` | présent |
| `resultats/moins_de_pixels_plis/modeles.json` | `python scripts/banc_pixels_plis.py exporter` | 2026-12-16 07:14 |
| `resultats/moins_de_pixels_plis/rapport.json` | `python scripts/banc_pixels_plis.py mesurer` | 2026-12-16 07:25 |
| `resultats/moins_de_pixels_plis/brut/` | `python scripts/banc_pixels_plis.py mesurer` | présent |
| `resultats/supervised_all_fold0/entrainement_etape2_type_320.json` | `python scripts/banc_pixels_reentraine.py entrainer` | 2026-12-18 00:55 |
| `resultats/supervised_all_fold1/entrainement_etape2_type_320.json` | `python scripts/banc_pixels_reentraine.py entrainer` | 2026-12-18 01:09 |
| `resultats/supervised_all_fold2/entrainement_etape2_type_320.json` | `python scripts/banc_pixels_reentraine.py entrainer` | 2026-12-18 01:22 |
| `resultats/supervised_all_fold3/entrainement_etape2_type_320.json` | `python scripts/banc_pixels_reentraine.py entrainer` | 2026-12-18 01:36 |
| `resultats/supervised_all/entrainement_etape2_type_320.json` | `python scripts/banc_pixels_reentraine.py entrainer` | 2026-12-18 01:59 |
| `resultats/moins_de_pixels_reentraine/modeles.json` | `python scripts/banc_pixels_reentraine.py exporter` | 2026-12-18 01:59 |
| `resultats/moins_de_pixels_reentraine/rapport.json` | `python scripts/banc_pixels_reentraine.py mesurer` | 2026-12-18 02:13 |
| `resultats/moins_de_pixels_reentraine/brut/` | `python scripts/banc_pixels_reentraine.py mesurer` | présent |
| `resultats/supervised_all/un_seul_appel/repetition_1.json, resultats/supervised_all/un_seul_appel/detail_1.json.gz` | `python scripts/banc_un_seul_appel.py mesurer` | 2026-12-18 07:37 |
| `resultats/supervised_all/un_seul_appel/repetition_2.json, resultats/supervised_all/un_seul_appel/detail_2.json.gz` | `python scripts/banc_un_seul_appel.py mesurer` | 2026-12-18 07:40 |
| `resultats/supervised_all/un_seul_appel/repetition_3.json, resultats/supervised_all/un_seul_appel/detail_3.json.gz` | `python scripts/banc_un_seul_appel.py mesurer` | 2026-12-18 07:44 |
| `resultats/supervised_all/un_seul_appel/repetition_4.json, resultats/supervised_all/un_seul_appel/detail_4.json.gz` | `python scripts/banc_un_seul_appel.py mesurer` | 2026-12-18 07:47 |
| `resultats/supervised_all/un_seul_appel/repetition_5.json, resultats/supervised_all/un_seul_appel/detail_5.json.gz, resultats/supervised_all/un_seul_appel/synthese.json` | `python scripts/banc_un_seul_appel.py mesurer` | 2026-12-18 07:50 |
| `resultats/supervised_all/lot_exporte/modeles.json` | `python scripts/banc_lot_exporte.py exporter` | 2026-12-19 20:15 |
| `resultats/supervised_all/lot_exporte/repetition_1.json, resultats/supervised_all/lot_exporte/detail_1.json.gz` | `python scripts/banc_lot_exporte.py mesurer` | 2026-12-19 20:26 |
| `resultats/supervised_all/lot_exporte/repetition_2.json, resultats/supervised_all/lot_exporte/detail_2.json.gz` | `python scripts/banc_lot_exporte.py mesurer` | 2026-12-19 20:31 |
| `resultats/supervised_all/lot_exporte/repetition_3.json, resultats/supervised_all/lot_exporte/detail_3.json.gz` | `python scripts/banc_lot_exporte.py mesurer` | 2026-12-19 20:36 |
| `resultats/supervised_all/lot_exporte/repetition_4.json, resultats/supervised_all/lot_exporte/detail_4.json.gz` | `python scripts/banc_lot_exporte.py mesurer` | 2026-12-19 20:41 |
| `resultats/supervised_all/lot_exporte/repetition_5.json, resultats/supervised_all/lot_exporte/detail_5.json.gz, resultats/supervised_all/lot_exporte/synthese.json` | `python scripts/banc_lot_exporte.py mesurer` | 2026-12-19 20:46 |
| `resultats/supervised_all/copies_du_moteur/repetition_1.json, resultats/supervised_all/copies_du_moteur/detail_1.json.gz` | `python scripts/banc_copies_du_moteur.py mesurer` | 2026-12-19 20:51 |
| `resultats/supervised_all/copies_du_moteur/repetition_2.json, resultats/supervised_all/copies_du_moteur/detail_2.json.gz` | `python scripts/banc_copies_du_moteur.py mesurer` | 2026-12-19 20:56 |
| `resultats/supervised_all/copies_du_moteur/repetition_3.json, resultats/supervised_all/copies_du_moteur/detail_3.json.gz` | `python scripts/banc_copies_du_moteur.py mesurer` | 2026-12-19 21:01 |
| `resultats/supervised_all/copies_du_moteur/repetition_4.json, resultats/supervised_all/copies_du_moteur/detail_4.json.gz` | `python scripts/banc_copies_du_moteur.py mesurer` | 2026-12-19 21:06 |
| `resultats/supervised_all/copies_du_moteur/repetition_5.json, resultats/supervised_all/copies_du_moteur/detail_5.json.gz, resultats/supervised_all/copies_du_moteur/synthese.json` | `python scripts/banc_copies_du_moteur.py mesurer` | 2026-12-19 21:11 |
| `resultats/supervised_all/copies_a_320/repetition_1.json, resultats/supervised_all/copies_a_320/detail_1.json.gz` | `python scripts/banc_copies_a_320.py mesurer` | 2026-12-21 08:00 |
| `resultats/supervised_all/copies_a_320/repetition_2.json, resultats/supervised_all/copies_a_320/detail_2.json.gz` | `python scripts/banc_copies_a_320.py mesurer` | 2026-12-21 08:04 |
| `resultats/supervised_all/copies_a_320/repetition_3.json, resultats/supervised_all/copies_a_320/detail_3.json.gz` | `python scripts/banc_copies_a_320.py mesurer` | 2026-12-21 08:07 |
| `resultats/supervised_all/copies_a_320/repetition_4.json, resultats/supervised_all/copies_a_320/detail_4.json.gz` | `python scripts/banc_copies_a_320.py mesurer` | 2026-12-21 08:11 |
| `resultats/supervised_all/copies_a_320/repetition_5.json, resultats/supervised_all/copies_a_320/detail_5.json.gz, resultats/supervised_all/copies_a_320/synthese.json` | `python scripts/banc_copies_a_320.py mesurer` | 2026-12-21 08:14 |
| `resultats/supervised_all/parts_du_calcul/repetition_1.json, resultats/supervised_all/parts_du_calcul/detail_1.json.gz` | `python scripts/banc_parts_du_calcul.py mesurer` | 2026-12-21 21:41 |
| `resultats/supervised_all/parts_du_calcul/repetition_2.json, resultats/supervised_all/parts_du_calcul/detail_2.json.gz` | `python scripts/banc_parts_du_calcul.py mesurer` | 2026-12-21 21:46 |
| `resultats/supervised_all/parts_du_calcul/repetition_3.json, resultats/supervised_all/parts_du_calcul/detail_3.json.gz` | `python scripts/banc_parts_du_calcul.py mesurer` | 2026-12-21 21:51 |
| `resultats/supervised_all/parts_du_calcul/repetition_4.json, resultats/supervised_all/parts_du_calcul/detail_4.json.gz` | `python scripts/banc_parts_du_calcul.py mesurer` | 2026-12-21 21:56 |
| `resultats/supervised_all/parts_du_calcul/repetition_5.json, resultats/supervised_all/parts_du_calcul/detail_5.json.gz, resultats/supervised_all/parts_du_calcul/synthese.json` | `python scripts/banc_parts_du_calcul.py mesurer` | 2026-12-21 22:01 |
| `resultats/supervised_all/recadrage_fils/repetition_1.json, resultats/supervised_all/recadrage_fils/detail_1.json.gz` | `python scripts/banc_recadrage_fils.py mesurer` | 2026-12-22 23:06 |
| `resultats/supervised_all/recadrage_fils/repetition_2.json, resultats/supervised_all/recadrage_fils/detail_2.json.gz` | `python scripts/banc_recadrage_fils.py mesurer` | 2026-12-22 23:10 |
| `resultats/supervised_all/recadrage_fils/repetition_3.json, resultats/supervised_all/recadrage_fils/detail_3.json.gz` | `python scripts/banc_recadrage_fils.py mesurer` | 2026-12-22 23:13 |
| `resultats/supervised_all/recadrage_fils/repetition_4.json, resultats/supervised_all/recadrage_fils/detail_4.json.gz` | `python scripts/banc_recadrage_fils.py mesurer` | 2026-12-22 23:16 |
| `resultats/supervised_all/recadrage_fils/repetition_5.json, resultats/supervised_all/recadrage_fils/detail_5.json.gz, resultats/supervised_all/recadrage_fils/synthese.json` | `python scripts/banc_recadrage_fils.py mesurer` | 2026-12-22 23:20 |
| `resultats/supervised_all_fold0/traitement_dans_les_plis/repetition_1.json, resultats/supervised_all_fold0/traitement_dans_les_plis/detail_1.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:27 |
| `resultats/supervised_all_fold0/traitement_dans_les_plis/repetition_2.json, resultats/supervised_all_fold0/traitement_dans_les_plis/detail_2.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:30 |
| `resultats/supervised_all_fold0/traitement_dans_les_plis/repetition_3.json, resultats/supervised_all_fold0/traitement_dans_les_plis/detail_3.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:33 |
| `resultats/supervised_all_fold1/traitement_dans_les_plis/repetition_1.json, resultats/supervised_all_fold1/traitement_dans_les_plis/detail_1.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:37 |
| `resultats/supervised_all_fold1/traitement_dans_les_plis/repetition_2.json, resultats/supervised_all_fold1/traitement_dans_les_plis/detail_2.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:40 |
| `resultats/supervised_all_fold1/traitement_dans_les_plis/repetition_3.json, resultats/supervised_all_fold1/traitement_dans_les_plis/detail_3.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:43 |
| `resultats/supervised_all_fold2/traitement_dans_les_plis/repetition_1.json, resultats/supervised_all_fold2/traitement_dans_les_plis/detail_1.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:46 |
| `resultats/supervised_all_fold2/traitement_dans_les_plis/repetition_2.json, resultats/supervised_all_fold2/traitement_dans_les_plis/detail_2.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:50 |
| `resultats/supervised_all_fold2/traitement_dans_les_plis/repetition_3.json, resultats/supervised_all_fold2/traitement_dans_les_plis/detail_3.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:53 |
| `resultats/supervised_all_fold3/traitement_dans_les_plis/repetition_1.json, resultats/supervised_all_fold3/traitement_dans_les_plis/detail_1.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 02:56 |
| `resultats/supervised_all_fold3/traitement_dans_les_plis/repetition_2.json, resultats/supervised_all_fold3/traitement_dans_les_plis/detail_2.json.gz` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 03:00 |
| `resultats/supervised_all_fold3/traitement_dans_les_plis/repetition_3.json, resultats/supervised_all_fold3/traitement_dans_les_plis/detail_3.json.gz, resultats/traitement_dans_les_plis/synthese.json` | `python scripts/banc_traitement_plis.py mesurer` | 2026-12-25 03:03 |
| `resultats/supervised_all/traitement_adopte/repetition_1.json, resultats/supervised_all/traitement_adopte/detail_1.json.gz` | `python scripts/banc_traitement_adopte.py mesurer` | 2026-12-26 10:11 |
| `resultats/supervised_all/traitement_adopte/repetition_2.json, resultats/supervised_all/traitement_adopte/detail_2.json.gz` | `python scripts/banc_traitement_adopte.py mesurer` | 2026-12-26 10:16 |
| `resultats/supervised_all/traitement_adopte/repetition_3.json, resultats/supervised_all/traitement_adopte/detail_3.json.gz` | `python scripts/banc_traitement_adopte.py mesurer` | 2026-12-26 10:21 |
| `resultats/supervised_all/traitement_adopte/repetition_4.json, resultats/supervised_all/traitement_adopte/detail_4.json.gz` | `python scripts/banc_traitement_adopte.py mesurer` | 2026-12-26 10:26 |
| `resultats/supervised_all/traitement_adopte/repetition_5.json, resultats/supervised_all/traitement_adopte/detail_5.json.gz, resultats/supervised_all/traitement_adopte/synthese.json` | `python scripts/banc_traitement_adopte.py mesurer` | 2026-12-26 10:31 |
| `resultats/supervised_all/traitement_adopte/en_ligne.json, resultats/supervised_all/traitement_adopte/en_ligne_detail.json.gz` | `python scripts/inspecter_en_direct.py --copie-par-camera` | 2026-12-26 10:38 |
| `resultats/supervised_all/mouvement.json` | `python scripts/mesurer_mouvement.py` | 2026-12-04 04:11 |
| `resultats/supervised_all/en_ligne_rejoue.json` | `python scripts/inspecter_en_direct.py --rejouer` | 2026-12-04 12:48 |
| `resultats/supervised_all/en_ligne.json` | `python scripts/inspecter_en_direct.py` | 2026-12-04 04:29 |
| `resultats/supervised_all/en_ligne_arret.json` | `python scripts/inspecter_en_direct.py --arret 2 --suffixe _arret` | 2026-12-04 04:31 |
| `resultats/supervised_all/en_ligne_ecran.json` | `python scripts/inspecter_en_direct.py --limite 4 --ordre alterne --pause 1.5 --suffixe _ecran --hors-index docs/medias/index.json --enregistrer docs/medias/en_direct.mp4 --ralenti 2` | 2026-12-04 11:15 |
| `resultats/plis.json` | `python reproduire.py --plis` | présent |
| `resultats/supervised_all/entrainement_etape2_type_ecourte.json` | `python scripts/entrainer.py --jeu etape2_type --epoques 2 --suffixe _ecourte` | 2026-12-04 16:44 |
| `resultats/supervised_all/cycle/brut/publiee_val.json.gz, resultats/supervised_all/cycle/brut/publiee_flux.json.gz` | `python scripts/inferer_derive.py --version publiee` | présent |
| `resultats/supervised_all/cycle/brut/ecourtee_val.json.gz, resultats/supervised_all/cycle/brut/ecourtee_flux.json.gz` | `python scripts/inferer_derive.py --version ecourtee --variantes origine` | présent |
| `resultats/supervised_all/cycle/scenario.json, resultats/supervised_all/cycle/fenetres.json, resultats/supervised_all/cycle/pieces.json.gz, resultats/supervised_all/cycle/sensibilite.json, resultats/supervised_all/cycle/demandes_reentrainement.json` | `python scripts/cycle_mlops.py` | 2026-12-04 18:10:55 |

Inférence des mesures publiées : Apple M4 Pro (GPU Apple, MPS); Ultralytics 8.4.226, PyTorch 2.15.0, NumPy 2.5.5; images de 640 px (étape 1) et recadrages de 640 px (étape 2).
<!-- fin:provenance -->
