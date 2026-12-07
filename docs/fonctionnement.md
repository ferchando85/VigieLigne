# VigieLigne : comment ça fonctionne

[← README](../README.md) · **Fonctionnement** · [Résultats](resultats.md) · [Cycle MLOps](cycle_mlops.md) · [Branche d'anomalies](branche_anomalies.md) · [Reproduire](reproduire.md)

Cette page décrit la chaîne d'inspection étape par étape, son architecture, les données et le traitement en direct. Aucun chiffre mesuré n'est écrit à la main dans cette page : les tableaux sont générés par `scripts/remplir_readme.py` à partir des fichiers de `resultats/`. Ce qui n'a pas été mesuré est écrit « à mesurer ».

1. [Comment lire les vidéos](#comment-lire-les-videos)
2. [La chaîne, étape par étape](#la-chaine-etape-par-etape)
3. [Architecture](#architecture)
4. [Données](#donnees)
5. [Inspection en direct](#inspection-en-direct)

<a id="comment-lire-les-videos" name="comment-lire-les-videos"></a>

## Comment lire les vidéos

Les vidéos sortent de `scripts/generer_medias.py`, qui redessine les détections enregistrées pendant l'inférence du test. Rien n'est retouché, et les passages montrés sont choisis par une règle fixe (le premier passage qui remplit la condition, dans l'ordre des clés), pas à la main. Un enregistrement n'apparaît que dans une seule vidéo courte. Le fichier `docs/medias/index.json` note, pour chaque vidéo, les passages montrés, leur vérité et leur verdict.

Les six images d'étape du README (`docs/medias/etapes/`) sortent du même script et des mêmes détections. Elles suivent la pièce défectueuse de la vidéo de démonstration. La caméra et l'instant montrés viennent d'une règle fixe (`inspection/etapes.py`) : la caméra qui voit la pièce de plus près, et l'image où le défaut est le plus confiant parmi celles où la pièce est entière dans le champ.

| À l'écran | Signification |
| --- | --- |
| Cadre **bleu**, étiquette « connecteur #1 » suivie d'un nombre | La pièce détectée par l'étape 1, son identifiant de piste et la confiance de la détection |
| Trait **bleu** à points blancs derrière la pièce | La trajectoire de la piste : le centre de la pièce à chaque image déjà suivie |
| Cadre **rouge**, étiquette « vis manquante » suivie d'un nombre | Un défaut détecté par l'étape 2 sur le gros plan : son type et sa confiance. Sur l'image complète, où les défauts sont minuscules, seul le plus confiant est nommé |
| Encadré « loupe » | Les pixels d'origine autour du défaut le plus confiant |
| Cadre **jaune pointillé**, étiquette « vérité » | L'annotation du jeu de données, montrée seulement dans les vidéos des types de défaut et des échecs |
| Barre de score sous chaque caméra | Le score de la vue comparé au seuil de décision |
| Bandeau du bas | Le verdict de la pièce, **vert** (OK), **rouge** (NOK) ou **ambre** (non concluant), et sa comparaison à la vérité |

Les vidéos courtes sont ralenties, et elles marquent un arrêt sur image à deux moments : la première fois qu'un score atteint le seuil, puis sur le verdict. La vidéo du test complet, elle, défile à la cadence réelle des caméras.

Dans le README, chaque vidéo courte est montrée par une animation GIF, qui joue seule dans la page et tourne en boucle. Elle montre les mêmes passages, les mêmes boîtes et les mêmes verdicts que la vidéo du même nom. Comme on ne peut pas la mettre en pause, elle garde moins d'images, les affiche plus longtemps, et ses deux arrêts sur image sont plus longs. Un GIF n'a que 256 couleurs : les couleurs des cadres, des étiquettes et des bandeaux y sont exactes, celles des images des caméras sont approchées.

<a id="la-chaine-etape-par-etape" name="la-chaine-etape-par-etape"></a>

## La chaîne, étape par étape

1. **Données.** `scripts/telecharger_conveyorad.py` télécharge une révision figée de ConveyorAD. `scripts/conveyorad_vers_yolo.py` la convertit en jeux YOLO en suivant les découpages officiels du jeu de données, qui regroupent les passages **par pièce physique** : une pièce défectueuse n'est jamais à la fois dans l'entraînement et dans le test.
2. **Étape 1, où est la pièce.** Un YOLO26n entraîné à une classe (« connecteur ») localise la pièce sur l'image complète réduite à 640 px.
3. **Suivi, une piste par pièce et par caméra.** Un suiveur IoU écrit pour ce dépôt (`inspection/suiveur.py`) relie les détections d'une image à l'autre. La pièce inspectée est la piste la plus longue; un reflet ou un objet de passage donne une piste courte et n'est pas retenu.
4. **Recadrage.** Autour de la boîte suivie, un carré 1,25 fois plus grand est découpé **dans l'image native** (2456 × 1842 px), puis ramené à 640 px. Le défaut est minuscule par rapport à la pièce : sur l'image complète réduite, il ne ferait que quelques pixels.
5. **Étape 2, y a-t-il un défaut et lequel.** Un second YOLO26n cherche sur le gros plan les défauts typés (fente de borne brisée, vis manquante, marque d'encre) et donne une confiance.
6. **Score d'une vue.** Pour une caméra, le score est la moyenne des 3 plus fortes confiances de défaut le long de la piste. Une seule image suspecte ne suffit donc pas, et une pièce suivie sur moins de 5 images ne reçoit pas de score.
7. **Verdict de la pièce.** Le score de la pièce est le maximum des trois caméras, parce que chaque caméra regarde une face différente et qu'un défaut vu par une seule suffit. **NOK** si le score atteint le seuil. **OK** seulement si les trois caméras ont suivi la pièce assez longtemps. Sinon, **non concluant** : le système ne déclare pas conforme ce qu'il n'a pas vu, et la pièce part au contrôle manuel.
8. **Seuil.** Il est choisi sur la partition de validation seulement, par une règle fixe, puis appliqué tel quel au test.
9. **Mesures.** L'inférence enregistre les détections brutes de chaque image (`resultats/<découpage>/brut/*.json.gz`). Toutes les mesures, les comparaisons de suiveurs, les ablations, les vidéos et les graphiques se recalculent ensuite à partir de ces fichiers, sans GPU.
10. **En direct.** Les étapes 2 à 7 tournent aussi au fil des images (`inspection/en_ligne.py`) : le suivi avance image par image, le score de chaque vue est tenu à jour, et le verdict tombe quand la pièce quitte le champ. Un test vérifie que ce traitement au fil de l'eau rend les mêmes verdicts et les mêmes scores que le calcul hors ligne.

## Architecture

La chaîne d'inspection, pour une pièce :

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

La même chaîne branchée sur un flux (`python scripts/inspecter_en_direct.py`) :

```mermaid
flowchart LR
    F0["Fil caméra 0"] --> T
    F1["Fil caméra 1"] --> T
    F2["Fil caméra 2"] --> T
    T["Tampon borné<br/>plein : écarte la plus vieille image"] --> A{"Image immobile ?<br/>ligne arrêtée"}
    A -- "oui" --> X["Écartée, comptée"]
    A -- "non" --> L["Inférence par lot<br/>étape 1, recadrages, étape 2"]
    L --> SV["Suivi et score tenus à jour<br/>par caméra, image par image"]
    SV --> Q{"Pièce encore vue ?"}
    Q -- "oui, score ≥ seuil" --> AL["Alerte immédiate"]
    Q -- "non, depuis 0,5 s" --> VD["Verdict de la pièce"]
    VD --> J["Journal SQLite"]
    VD --> R["File de révision<br/>gros plans + pré-annotations"]
    SV --> P["Poste d'inspection<br/>flux annoté, corrections"]
    P --> J
```

La chaîne de mesure, pour tout le dépôt (`python reproduire.py`) :

```mermaid
flowchart LR
    T["telecharger<br/>ConveyorAD, révision figée"] --> CV["convertir<br/>jeux YOLO, découpages officiels"]
    CV --> EN["entrainer<br/>étape 1 et étape 2"]
    EN --> IN["inferer<br/>détections brutes par image"]
    IN --> EV["evaluer<br/>verdicts, suiveurs, ablations, plis"]
    EN --> LA["latence<br/>par image, puis en direct"]
    EN --> RT["quantification<br/>ONNX Runtime sur processeur,<br/>TensorRT sur GPU NVIDIA"]
    EV --> ME["medias<br/>vidéos, graphiques"]
    LA --> RE["readme<br/>tableaux et légendes générés"]
    RT --> RE
    ME --> RE
```

Les détections brutes sont versionnées dans le dépôt : tout ce qui se trouve après « inferer » se refait sur un ordinateur portable, sans GPU et, pour les mesures, sans même télécharger les images.

<a id="donnees" name="donnees"></a>

## Données

[ConveyorAD](https://huggingface.co/datasets/ALeclerc/ConveyorAD) (licence CC BY 4.0) : un connecteur électrique industriel passe sur un convoyeur devant trois caméras synchronisées, à 15 images par seconde. Chaque passage est étiqueté conforme ou défectueux, et les défauts sont annotés image par image. Le jeu de données n'est **pas** copié dans ce dépôt : le script le télécharge depuis sa source.

Découpage utilisé partout, `supervised_all`, fourni par l'auteur du jeu de données :

<!-- debut:donnees -->
| Partition | Passages | Conformes | Défectueux | Vues | Images | Pièces physiques défectueuses | Types de défaut |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| entraînement | 17 | 7 | 10 | 51 | 1 786 | 1, 4, 5 | fente de borne brisée, vis manquante |
| validation | 4 | 2 | 2 | 12 | 421 | 1, 4 | fente de borne brisée, vis manquante |
| test | 25 | 5 | 20 | 75 | 2 422 | 2, 3, 7+8 | fente de borne brisée, marque d'encre, vis manquante |
| **total** | 46 | 14 | 32 | 138 | 4 629 | 6 pièces physiques |  |

- Aucune pièce physique défectueuse n'est à la fois dans l'entraînement et dans le test.
- Aucune pièce physique défectueuse n'est à la fois dans la validation et dans le test.
- Les pièces défectueuses de la validation (1, 4) sont aussi dans l'entraînement (ce sont d'autres passages des mêmes pièces) : la validation ne sert donc qu'à choisir le seuil, jamais à annoncer un résultat.
- Type de défaut absent de l'entraînement et de la validation, présent seulement dans le test : **marque d'encre**. Un détecteur supervisé ne l'a donc jamais vu.
- Conditions du test : volet fermé (peu de lumière) (2 défectueux, 1 conforme); volet à moitié fermé (2 défectueux, 0 conforme); convoyeur 1,55 fois plus rapide (2 défectueux, 1 conforme); nominale (13 défectueux, 2 conformes); objets parasites sur le convoyeur (1 défectueux, 1 conforme).
<!-- fin:donnees -->

Trois règles suivies sans exception :

- **Le découpage se fait par pièce physique, jamais par image.** Découper au hasard les images d'une même vidéo mettrait presque la même image à l'entraînement et au test, et gonflerait les résultats.
- **Le test ne sert qu'à mesurer.** Le seuil, la règle de vote, le suiveur et la fusion des caméras ont été fixés avant de regarder le test.
- **La calibration INT8 ne lit que des images d'entraînement.** Le banc de quantification, pour ONNX Runtime comme pour TensorRT, fabrique un fichier de données dont toutes les partitions pointent vers la liste d'entraînement, et un test vérifie cette propriété.

## Inspection en direct

Mesurer hors ligne ne dit pas si la chaîne tient sur une ligne qui avance. `scripts/inspecter_en_direct.py` la branche donc sur un flux : trois fils d'exécution jouent le rôle des caméras et livrent les images du test à leur cadence réelle, sans jamais attendre l'inférence.

- **Tampon borné.** Les images attendent dans une file de taille fixe. Pleine, elle écarte la plus vieille image : mieux vaut sauter une image que prendre du retard sur toutes les suivantes. Chaque image écartée est comptée.
- **Arrêt de ligne.** Quand le convoyeur s'arrête, les caméras continuent de livrer la même image. Un détecteur de mouvement écarte ces images immobiles avant les modèles, et la pièce arrêtée dans le champ n'est pas considérée comme sortie.
- **Inférence par lot.** Les images en attente passent ensemble dans l'étape 1, puis leurs gros plans ensemble dans l'étape 2. Les trois caméras d'un même instant livrent à quelques millisecondes d'écart : la boucle attend un court instant que le lot soit complet, plutôt que de payer deux appels des modèles.
- **Verdict à la sortie de la pièce.** La chaîne ne reçoit ni le nom du passage ni sa fin : elle décide seule qu'une pièce est sortie quand plus aucune caméra ne la voit, puis rend le verdict. Un défaut qui dépasse le seuil est signalé sans attendre, pendant que la pièce est encore dans le champ.
- **Journal et file de révision.** Chaque pièce est notée dans un journal SQLite. Les pièces NOK et non concluantes partent dans une file de révision : gros plans des images les plus suspectes et pré-annotations au format YOLO, prêts à être corrigés puis ajoutés à l'entraînement.
- **Poste d'inspection.** Avec `--afficher`, une page locale montre le flux annoté, les dernières pièces et deux boutons, « défaut confirmé » et « fausse alerte », dont la réponse est notée dans le journal.

Le flux vient du disque et non de caméras physiques : c'est la principale différence avec une vraie ligne (voir [Limites](resultats.md#limites)).

<!-- debut:en_ligne -->
![Écran du poste d'inspection pendant une exécution en direct](medias/en_direct.gif)

*Inspection en direct : l'écran du poste d'inspection, en animation, qui défile 3 fois plus lentement que l'écran n'a été capté (47 s, en boucle).* La chaîne traite 4 passages de test, livrés par 3 fils de caméra à 15 images/s (verdicts rendus, dans l'ordre : NOK, OK, NOK, OK). Pendant cet enregistrement : latence médiane de bout en bout 42 ms, 0 image écartée par le tampon sur 399, 4 sur 4 verdicts identiques au calcul hors ligne. [▶ La même séquence en vidéo, qu'on peut mettre en pause](medias/en_direct.mp4) : l'enregistrement, lu 2 fois plus lentement qu'il n'a été capté (32 s).

Le dessin de l'écran partage le processeur avec l'inférence : les mesures de référence, sans écran, sont dans le tableau.

| Traitement en direct, partition de test | Ligne en marche continue | Ligne qui s'arrête 2 s au milieu de chaque passage |
| --- | --- | --- |
| Matériel et moteur | Apple M4 Pro (GPU Apple, MPS), PyTorch | Apple M4 Pro (GPU Apple, MPS), PyTorch |
| Flux rejoué | 25 passages en 86 s | 25 passages en 136 s |
| Images livrées par les trois caméras | 2 422 | 4 672 |
| … écartées parce que le tampon était plein | 0 (0,0 %) | 0 (0,0 %) |
| … écartées parce que la ligne était arrêtée | 0 | 2 250 |
| … passées dans les deux modèles | 2 422 | 2 422 |
| Latence de bout en bout : médiane / p95 / maximum | **45 / 53 / 180 ms** | **44 / 64 / 193 ms** |
| Inférence d'un lot, médiane | 40 ms pour 2,6 images en moyenne | 38 ms pour 2,6 images en moyenne |
| Débit de l'inférence (taille moyenne du lot ÷ durée médiane d'un lot) | 65 images/s pour 45 livrées | 69 images/s pour 45 livrées |
| Alerte : délai médian entre l'entrée de la pièce et le premier dépassement du seuil | 313 ms (15 pièces) | 310 ms (15 pièces) |
| Durée médiane du passage d'une pièce | 2 407 ms | 4 406 ms |
| Verdict : délai médian après la dernière image de la pièce | 517 ms | 514 ms |
| Pièces rendues | 25 pour 25 passages (une par passage) | 25 pour 25 passages (une par passage) |
| Pièces défectueuses interceptées (NOK) | 14 sur 20 | 14 sur 20 |
| Pièces conformes acceptées (OK) | 4 sur 5 | 4 sur 5 |
| Pièces non concluantes | 0 | 0 |
| Mêmes verdicts que l'évaluation hors ligne | **25 sur 25** | **25 sur 25** |

Réglages : 3 caméras à 15 images/s, lots de 3 images au plus (la boucle attend au plus 10 ms que les caméras d'un même instant aient toutes livré), tampon de 6 images, verdict 500 ms après la dernière image où une caméra voit la pièce. La latence va de la livraison de l'image par le fil de la caméra au résultat de la chaîne; les images sont décodées en avance, comme pour une caméra qui livre une image prête, et les deux modèles sont échauffés avant le départ du flux. Une image écartée par le tampon n'est jamais inspectée : c'est le prix payé pour ne pas prendre de retard quand l'inférence ne suit pas la cadence des caméras.

**Rejeu sans modèle ni GPU** (`--rejouer`, à partir des détections brutes versionnées) : **25 sur 25** verdicts identiques à ceux de l'évaluation hors ligne, 25 pièces rendues pour 25 passages (une par passage).

**Détecteur d'arrêt de ligne.** Réglé sur 63 vues d'entraînement et de validation, jamais sur le test : quand la pièce avance, le bloc de l'image qui change le plus varie d'au moins 13,8 niveaux de gris d'une image gardée à la suivante (11 919 paires d'images, écarts de 1 à 6 images). Une image est jugée immobile sous 3,0 niveaux de gris.
<!-- fin:en_ligne -->

**Ce que la mesure en direct a changé dans le code.** La première version de cette boucle écartait des images alors que les deux modèles tenaient la cadence. Le profilage a montré deux pertes hors des modèles : le détecteur d'arrêt moyennait l'image native entière pour fabriquer sa vignette, et la boucle partait avec la première image arrivée au lieu d'attendre les deux autres caméras. La vignette est maintenant calculée sur une image sous-échantillonnée, et la boucle attend un court instant que le lot soit complet. Ce délai a été réglé sur les passages de validation (`--partition val --regroupement N`), pas sur le test.
