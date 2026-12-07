# VigieLigne : le cycle MLOps après le déploiement

[← README](../README.md) · [Fonctionnement](fonctionnement.md) · [Résultats](resultats.md) · **Cycle MLOps** · [Branche d'anomalies](branche_anomalies.md) · [Amélioration continue](amelioration_continue.md) · [Reproduire](reproduire.md)

La chaîne d'inspection rend un verdict par pièce. Cette page décrit ce qui se passe après son déploiement : savoir si le modèle en service se dégrade, ne promouvoir une nouvelle version que si elle le mérite, et revenir seul à la version précédente quand la nouvelle fait moins bien. Chaque choix y est expliqué : pourquoi ces signaux, pourquoi ces seuils, pourquoi N fenêtres, et ce que le retard des étiquettes changerait dans une usine.

> **C'est un cycle MLOps démontré en laboratoire, avec une dérive simulée sur un jeu de données public. Ce n'est pas une vigilance en production.** Le « flux de production » est un tirage de passages de test de ConveyorAD. L'« inspecteur » est la vérité terrain du jeu de données, livrée avec retard. La dérive vient des conditions non nominales du jeu de données, puis de perturbations synthétiques déclarées.

Aucun chiffre mesuré n'est écrit à la main dans cette page : les tableaux et les phrases chiffrées sont générés par `scripts/remplir_readme.py` à partir des fichiers de `resultats/<découpage>/cycle/` et, pour le second scénario, de `resultats/<découpage>/cycle_reentrainement/`. Ce qui n'a pas été mesuré est écrit « à mesurer ».

1. [Le cycle en bref](#le-cycle-en-bref)
2. [Le scénario rejoué](#le-scenario-rejoue)
3. [Le registre de modèles](#le-registre-de-modeles)
4. [La porte de qualité](#la-porte-de-qualite)
5. [La vigilance sans étiquette : pourquoi ces signaux](#la-vigilance-sans-etiquette-pourquoi-ces-signaux)
6. [Pourquoi ces seuils](#pourquoi-ces-seuils)
7. [La vigilance avec étiquettes tardives](#la-vigilance-avec-etiquettes-tardives)
8. [La décision : pourquoi N fenêtres, et l'hystérésis](#la-decision-pourquoi-n-fenetres-et-lhysteresis)
9. [Le challenger qui n'était pas moins bon](#le-challenger-qui-netait-pas-moins-bon)
10. [Le retour arrière, et ce que coûte le délai](#le-retour-arriere-et-ce-que-coute-le-delai)
11. [La demande de réentraînement](#la-demande-de-reentrainement)
12. [Le second scénario : la demande suivie d'effet](#le-second-scenario-la-demande-suivie-deffet)
13. [L'orchestration et le tableau de bord](#lorchestration-et-le-tableau-de-bord)
14. [Dans une usine réelle](#dans-une-usine-reelle)
15. [Limites](#limites)
16. [Reproduire et consulter](#reproduire-et-consulter)
17. [Fenêtre par fenêtre](#fenetre-par-fenetre)

## Le cycle en bref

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

| Maillon | Où | Ce qu'il fait |
| --- | --- | --- |
| Registre | `inspection/registre.py` | Note chaque entraînement et chaque version dans MLflow; tient les alias `champion`, `challenger` et `precedent` |
| Porte de qualité | `inspection/porte.py` | Compare un challenger au champion sur les mêmes passages de validation; l'accepte ou le refuse, avec le motif |
| Mesures de dérive | `inspection/derive.py` | PSI, test de Kolmogorov-Smirnov, test exact de Fisher; chacun rend un niveau : normal, avertissement ou alarme |
| Vigilance | `inspection/vigilance.py` | Mesure chaque fenêtre de pièces, sans étiquette puis avec étiquettes tardives, et la compare à une référence fixe |
| Décision | `inspection/decision.py` | Le Gardien : rien, avis, alerte, retour arrière ou demande de réentraînement, avec hystérésis |
| Étiquettes tardives | `inspection/journal.py` | Le journal SQLite des pièces reçoit la décision de l'inspecteur et rend les corrections |
| Perturbations | `inspection/perturbations.py` | Les quatre perturbations synthétiques déclarées et les statistiques d'image |
| Cycle | `inspection/cycle.py` | Enchaîne le tout sur un flux rejoué et écrit les mesures |
| Flux Prefect | `scripts/cycle_mlops.py` | Le même enchaînement en tâches Prefect, lancé par une seule commande |
| Inférence du flux | `scripts/inferer_derive.py` | Enregistre les détections brutes du flux, perturbations comprises (seule étape qui demande le jeu de données et les poids) |
| Graphiques et tableau de bord | `scripts/tracer_cycle.py` | Le graphique du scénario, son animation et le tableau de bord HTML |

Les réglages sont dans `configs/cycle_mlops.toml`. Le code du cycle ne contient aucun seuil.

<a id="le-scenario-rejoue" name="le-scenario-rejoue"></a>

## Le scénario rejoué

Le scénario suit cinq temps, repérés par une lettre dans les tableaux et sur le graphique : **a**, le champion travaille normalement; **b**, une dérive arrive, d'abord avec les conditions non nominales que ConveyorAD contient, puis avec des perturbations synthétiques déclarées; **c**, la vigilance la voit et prévient; **d**, une version moins bonne est promue à dessein, la vigilance la détecte et le système revient seul à la version précédente; **e**, les mesures reviennent.

<!-- debut:cycle flux -->
- **Le flux.** 435 pièces (42 503 images des trois caméras), tirées avec remise parmi 60 enregistrements distincts (un passage de test de ConveyorAD, tel quel ou sous une perturbation déclarée), avec la graine 0. Les 60 premières sont la période de rodage; les 375 suivantes forment 25 fenêtres de 15 pièces.
- **La référence, fixée une fois.** Pendant le rodage, la version 1 « publiée » rend 33 sur 60 verdicts NOK. Quand les étiquettes de ces pièces sont arrivées : 21 sur 54 pièces défectueuses acceptées, 0 sur 6 bonnes pièces rejetées.
- **L'inspecteur.** C'est la vérité terrain du jeu de données, livrée 15 pièces après le verdict. À la fin du scénario, 360 pièces du flux sont étiquetées, 15 attendent encore, et l'inspecteur a contredit 137 verdicts : ce sont les exemples du prochain réentraînement.
- **Contrôle du rejeu.** Sur les 25 passages de test, le cycle rend 25 sur 25 verdicts identiques à ceux de l'évaluation publiée, avec le même seuil (0,43).
- **L'exécution.** Scénario joué le 2026-12-04 18:10:55, orchestrateur : Prefect, registre : MLflow (SQLite, local), code au commit `ac18892`.
<!-- fin:cycle -->

<!-- debut:cycle figure -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="medias/cycle/scenario_sombre.png">
  <img alt="Le scénario du cycle MLOps : évènements, version en service, dérive, verdicts, pièces défectueuses acceptées et état du Gardien" src="medias/cycle/scenario.png" width="860">
</picture>

[![Le scénario, fenêtre par fenêtre (vidéo)](medias/cycle/scenario.jpg)](medias/cycle/scenario.mp4)

*Le même scénario en vidéo, une image par fenêtre, avec une pause à chaque évènement.* [Fichier MP4](medias/cycle/scenario.mp4)

[tableau de bord en ligne](https://ferchando85.github.io/VigieLigne/medias/cycle/tableau_de_bord.html) (un seul [fichier HTML](medias/cycle/tableau_de_bord.html), sans appel réseau).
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

<a id="le-registre-de-modeles" name="le-registre-de-modeles"></a>

## Le registre de modèles

Une « version » n'est pas un fichier de poids : c'est une chaîne complète, soit les poids de l'étape 1, ceux de l'étape 2 et le seuil de décision. Les trois vont ensemble, parce qu'un seuil choisi pour un modèle n'a pas de sens avec un autre. C'est aussi ce qui permet à ce cycle de traiter une erreur de configuration comme une version à part entière.

- **Chaque entraînement est noté.** `scripts/entrainer.py` écrit dans le registre MLflow les paramètres, les mesures, l'empreinte des données et le commit du code. L'empreinte est le SHA-256 de ce qui définit les données : la révision figée de ConveyorAD et le contenu du fichier de découpage. Le fichier de mesures de `resultats/` reste la source des chiffres publiés; le registre est la mémoire de qui a été entraîné avec quoi.
- **Trois alias.** `champion` désigne la version en service, `challenger` la candidate qui attend la porte de qualité, `precedent` le champion d'avant. Promouvoir ou revenir en arrière, c'est déplacer un nom : aucun fichier n'est copié, et l'opération est immédiate.
- **Chaque changement d'alias laisse une trace.** Promotion, refus, retour arrière et demande de réentraînement sont des « runs » datés, avec leur motif et les mesures du moment.
- **Tout est local.** Le registre est une base SQLite et un dossier d'artefacts, sans serveur ni compte, dans le dossier de travail et jamais dans le dépôt. Le scénario part d'un registre vide à chaque exécution, pour que le résultat ne dépende pas d'une exécution précédente.

Les versions du scénario :

<!-- debut:cycle versions -->
| Version | Ce que c'est | Étape 2 : époques · mAP50 validation / test | Seuil de décision | Validation : marge · pièces défectueuses acceptées | Test : pièces défectueuses acceptées · bonnes pièces rejetées | En conditions nominales, signaux sans étiquette en alarme | Sort dans le registre |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 « publiée » | Chaîne publiée : étape 1 (30 époques) et étape 2 typée (80 époques) | 80 · 0,971 / 0,553 | 0,43 (choisi sur la validation) | 0,691 · 0 sur 2 | 6 sur 20 · 1 sur 5 | rien | en service à la fin (champion) |
| 2 « écourtée » | Challenger sous-entraîné : étape 2 entraînée 2 époques au lieu de 80 | 2 · 0,800 / 0,495 | 0,60 (choisi sur la validation) | 0,507 · 0 sur 2 | 5 sur 20 · 1 sur 5 | confiance du défaut (étape 2), score de la pièce (dérive forte) | refusée par la porte de qualité |
| 3 « déréglée » | Version volontairement mauvaise : poids publiés, seuil de décision porté à 0,95 par erreur | 80 · 0,971 / 0,553 | 0,95 (imposé) | 0,691 · 2 sur 2 | 20 sur 20 · 0 sur 5 | part de pièces NOK | écartée après le retour arrière |

La colonne « Test » n'est jamais lue par la porte de qualité ni par la vigilance : elle sert ici à juger, après coup, si chaque décision était la bonne.
<!-- fin:cycle -->

<a id="la-porte-de-qualite" name="la-porte-de-qualite"></a>

## La porte de qualité

Un challenger ne devient champion que si tous les contrôles passent. Sinon il est refusé, et le motif est noté dans le registre.

- **Les mêmes passages de validation.** Le challenger et le champion sont mesurés sur les mêmes passages; si les deux listes diffèrent, la porte refuse sans comparer. La porte ne lit jamais le test ni le flux.
- **Des mesures par pièce.** Pièces défectueuses acceptées, bonnes pièces rejetées, pièces non concluantes, AUROC par pièce : ce sont les mesures qui comptent pour la ligne. Le mAP d'un détecteur n'y figure pas, parce qu'un meilleur mAP ne garantit pas de meilleurs verdicts.
- **La marge de séparation.** Le seuil de chaque version est choisi sur cette même validation : par construction, aucune pièce défectueuse n'y est acceptée, et les comptes ne départagent rien. La marge, soit l'écart entre le score le plus bas d'une pièce défectueuse et le score le plus haut d'une bonne pièce, dit si le modèle sépare nettement les deux familles ou de justesse.
- **La latence.** La médiane par image ne doit pas monter au-delà de la hausse permise par rapport au champion, mesuré sur la même machine et les mêmes passages; le 95e centile doit rester sous le budget. Les deux inférences se suivent sans être simultanées : la charge de la machine peut varier de l'une à l'autre, et la hausse permise sert aussi à absorber cet écart. Ce budget est une période de caméra, pas le budget de cadence des trois caméras de la page [Résultats](resultats.md#latence-quantification-et-tensorrt) : aucune des latences publiées ne tient ce dernier au 95e centile, et une porte réglée dessus refuserait toutes les versions, champion compris. La porte protège ici contre une régression de latence; elle ne certifie pas que la chaîne suit la cadence des trois caméras.
- **Le premier champion** n'a personne à qui se comparer : il est jugé sur des minimums absolus.

Les seuils de la porte ont été écrits et versionnés avant de lancer le scénario, sans regarder les passages de test, et n'ont pas changé depuis : `git log -p configs/cycle_mlops.toml` le montre.

<!-- debut:cycle porte -->
**Version 1 « publiée »**, présentée pendant le rodage (premier champion, jugé sur des minimums absolus) : **promue**.

| Contrôle | Valeur du candidat | Limite | Règle | Résultat |
| --- | ---: | --- | --- | --- |
| pièces défectueuses acceptées | 0 | au plus 0 | aucune sur la validation | passe |
| pièces non concluantes | 0 | au plus 0 | aucune sur la validation | passe |
| AUROC par pièce | 1,00 | au moins 1,00 | minimum absolu | passe |
| marge de séparation | 0,691 | au moins 0,200 | minimum absolu | passe |
| latence au 95e centile par image (ms) | 27,6 | au plus 66,7 | budget de latence | passe |

**Version 2 « écourtée »**, présentée avant la fenêtre 16 (contre la version 1, sur les mêmes 4 passages de validation) : **refusée**.

| Contrôle | Valeur du candidat | Limite | Règle | Résultat |
| --- | ---: | --- | --- | --- |
| pièces défectueuses acceptées | 0 | au plus 0 | pas plus que le champion | passe |
| bonnes pièces rejetées | 0 | au plus 0 | pas plus que le champion | passe |
| pièces non concluantes | 0 | au plus 0 | pas plus que le champion | passe |
| AUROC par pièce | 1,00 | au moins 1,00 | celui du champion, moins la tolérance | passe |
| marge de séparation | 0,507 | au moins 0,641 | celle du champion, moins la tolérance | **échoue** |
| latence médiane par image (ms) | 20,8 | au plus 22,8 | celle du champion, plus la hausse permise | passe |
| latence au 95e centile par image (ms) | 27,9 | au plus 66,7 | budget de latence | passe |

**Version 3 « déréglée »**, présentée avant la fenêtre 18 (contre la version 1, sur les mêmes 4 passages de validation) : **refusée, puis promue de force**.

| Contrôle | Valeur du candidat | Limite | Règle | Résultat |
| --- | ---: | --- | --- | --- |
| pièces défectueuses acceptées | 2 | au plus 0 | pas plus que le champion | **échoue** |
| bonnes pièces rejetées | 0 | au plus 0 | pas plus que le champion | passe |
| pièces non concluantes | 0 | au plus 0 | pas plus que le champion | passe |
| AUROC par pièce | 1,00 | au moins 1,00 | celui du champion, moins la tolérance | passe |
| marge de séparation | 0,691 | au moins 0,641 | celle du champion, moins la tolérance | passe |
| latence médiane par image (ms) | 20,7 | au plus 22,8 | celle du champion, plus la hausse permise | passe |
| latence au 95e centile par image (ms) | 27,6 | au plus 66,7 | budget de latence | passe |
<!-- fin:cycle -->

<a id="la-vigilance-sans-etiquette-pourquoi-ces-signaux" name="la-vigilance-sans-etiquette-pourquoi-ces-signaux"></a>

## La vigilance sans étiquette : pourquoi ces signaux

Sur une ligne, personne ne dit au modèle s'il a raison. Ce qui se mesure tout de suite, c'est ce qui entre dans le modèle, ce qui en sort et ce que la ligne en fait. Chaque famille de signaux répond à une question différente :

| Famille | Signaux | Ce qu'elle voit | Pourquoi elle est là |
| --- | --- | --- | --- |
| L'entrée | Luminosité, contraste et netteté de chaque image | Un éclairage qui change, une mise au point qui se dérègle, un capteur qui bruite | Elle se mesure avant le modèle, sur un pixel sur quatre, et prévient même quand le modèle répond encore bien |
| La géométrie | Taille et position de la boîte de la pièce suivie | Une caméra heurtée, une pièce posée autrement | Une caméra peut bouger sans que la lumière change |
| Les sorties | Confiance de la pièce (étape 1), confiance du défaut (étape 2), score de la pièce | Un modèle moins sûr de lui, ou un autre modèle | C'est le seul signal qui change quand le modèle change et que les images restent les mêmes |
| Les verdicts | Part de pièces NOK, part de pièces non concluantes | Ce que la ligne ressent : plus de rejets, plus de contrôles manuels | Un saut de « non concluant » veut dire que le système ne voit plus les pièces |
| Le service | Latence de la chaîne par image | Une machine qui ralentit | Suivie à part : elle dépend aussi de la charge de la machine, pas seulement du modèle |

Trois comparaisons, selon ce qu'on compare :

- **Une valeur par image : l'indice de stabilité de population (PSI).** Une fenêtre contient plus d'un millier d'images. Avec autant de valeurs, un test statistique déclare significatif le moindre écart; le PSI, lui, mesure la taille de l'écart et ne dépend pas du nombre d'images. Ses classes sont bornées par les déciles de la référence.
- **Une valeur par pièce : le test de Kolmogorov-Smirnov.** Le score de la pièce n'a qu'une valeur par pièce, donc une poignée par fenêtre : il faut un test qui tient compte de la taille de l'échantillon.
- **Une proportion : le test exact de Fisher.** Les parts de NOK, de « non concluant » et de pièces mal jugées sont de petits comptes; un test exact ne suppose rien sur leur taille.

Une « dérive forte » est une alarme sur un signal de l'entrée, de la géométrie ou des sorties. La latence et la part de NOK sont suivies à part : la première dépend de la machine, la seconde de la qualité de la production, et ni l'une ni l'autre ne dit à elle seule que le modèle a changé.

Ce que chaque signal voit de chaque dérive, mesuré sur les passages de test :

<!-- debut:cycle signaux -->
| Passages de test | Pièces | Images | Signaux en alarme (écart à la référence) | Signaux en avertissement | Dérive forte | Pièces défectueuses acceptées | Bonnes pièces rejetées |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| Condition de ConveyorAD : nominale | 15 | 1 471 | aucun | aucun | non | 4 sur 13 | 0 sur 2 |
| Condition de ConveyorAD : volet fermé (peu de lumière) | 3 | 324 | luminosité 4,93, contraste 4,59, confiance du défaut (étape 2) 0,62, netteté 0,46 | taille de la boîte 0,15, position horizontale de la boîte 0,13 | oui | 0 sur 2 | 0 sur 1 |
| Condition de ConveyorAD : volet à moitié fermé | 2 | 217 | contraste 4,24, luminosité 3,55, confiance du défaut (étape 2) 0,96 | taille de la boîte 0,22, latence par image 0,16, netteté 0,16, confiance de la pièce (étape 1) 0,14, position horizontale de la boîte 0,10 | oui | 0 sur 2 | 0 sur 0 |
| Condition de ConveyorAD : convoyeur 1,55 fois plus rapide | 3 | 196 | confiance du défaut (étape 2) 1,26, netteté 1,03, luminosité 0,40, contraste 0,30 | taille de la boîte 0,17 | oui | 2 sur 2 | 0 sur 1 |
| Condition de ConveyorAD : objets parasites sur le convoyeur | 2 | 214 | netteté 0,68, luminosité 0,63, contraste 0,39, position horizontale de la boîte 0,32, taille de la boîte 0,28, confiance du défaut (étape 2) 0,27 | aucun | oui | 0 sur 1 | 1 sur 1 |
| Perturbation déclarée : éclairage (surexposition) | 15 | 1 471 | contraste 7,17, luminosité 7,16, netteté 2,69 | confiance du défaut (étape 2) 0,11 | oui | 4 sur 13 | 0 sur 2 |
| Perturbation déclarée : flou (mise au point) | 15 | 1 471 | netteté 7,15, latence par image 1,32, confiance du défaut (étape 2) 1,01, contraste 0,26, score de la pièce (écart KS 0,55) | aucun | oui | 4 sur 13 | 0 sur 2 |
| Perturbation déclarée : bruit du capteur | 15 | 1 471 | netteté 7,17, confiance de la pièce (étape 1) 5,14, latence par image 0,99, luminosité 0,88, confiance du défaut (étape 2) 0,59, taille de la boîte 0,37, position verticale de la boîte 0,30 | position horizontale de la boîte 0,11 | oui | 3 sur 13 | 0 sur 2 |
| Perturbation déclarée : caméra décalée | 15 | 1 471 | netteté 0,94, luminosité 0,92, position horizontale de la boîte 0,50, contraste 0,34 | aucun | oui | 4 sur 13 | 0 sur 2 |

Tous les passages de chaque ligne, jugés par la version « publiée » et comparés à la référence du rodage. Le nombre qui suit un signal est son PSI.

**Une dérive des images n'est pas une dégradation du modèle.** La vigilance voit une dérive forte dans 4 des 4 conditions non nominales et dans 4 des 4 perturbations. Pourtant, sous 3 des 4 perturbations, appliquées aux mêmes passages nominaux, les pièces mal jugées sont exactement aussi nombreuses qu'en conditions nominales. C'est pourquoi une dérive seule ne déclenche jamais de retour arrière.
<!-- fin:cycle -->

## Pourquoi ces seuils

- **Des conventions, pas des réglages.** Les deux niveaux du PSI sont ceux de l'usage courant de cet indice, et les deux niveaux des tests sont les risques classiques. Les régler sur les données d'ici aurait été les ajuster à une poignée de passages de test : des seuils qui font réussir la démonstration ne prouvent rien.
- **Écrits avant le scénario.** Les seuils ont été versionnés avant la première exécution, et aucun n'a été retouché après. La conséquence se voit dans le tableau suivant : le niveau d'avertissement est bruyant sur un flux aussi petit, et il est laissé tel quel.
- **Une fenêtre courte.** La fenêtre est assez longue pour que les signaux par image aient plus d'un millier de valeurs, et assez courte pour qu'une dégradation ne dure pas longtemps avant d'être vue. Le revers : chaque fenêtre ne contient qu'une poignée de pièces, d'où les tests exacts.
- **Une référence fixée une fois.** La période de rodage n'est jamais mise à jour automatiquement. Une référence glissante absorberait une dérive lente : chaque fenêtre ressemblerait à la précédente, et l'alarme ne viendrait jamais.

Les fausses alertes, mesurées sur des fenêtres nominales tirées au hasard :

<!-- debut:cycle fausses_alertes -->
| Signal | Compte pour une « dérive forte » | Fenêtres en avertissement | Fenêtres en alarme |
| --- | --- | ---: | ---: |
| luminosité | oui | 3 | 0 |
| contraste | oui | 18 | 1 |
| netteté | oui | 0 | 0 |
| taille de la boîte | oui | 28 | 1 |
| position horizontale de la boîte | oui | 31 | 0 |
| position verticale de la boîte | oui | 0 | 0 |
| confiance de la pièce (étape 1) | oui | 0 | 0 |
| confiance du défaut (étape 2) | oui | 42 | 8 |
| latence par image | non | 0 | 0 |
| score de la pièce | oui | 7 | 0 |
| part de pièces NOK | non | 7 | 2 |
| part de pièces non concluantes | non | 0 | 0 |

Sur 200 fenêtres de 15 pièces tirées au hasard parmi les passages nominaux (sans aucune dérive) : 86 (43 %) ont au moins un signal hors de la référence, et 10 (5 %) seraient comptées comme une dérive forte.
<!-- fin:cycle -->

Tous les réglages du scénario, tels qu'ils ont été lus au moment de l'exécution :

<!-- debut:cycle reglages -->
| Réglage | Valeur du scénario | Dans `configs/cycle_mlops.toml` |
| --- | --- | --- |
| Porte : AUROC par pièce toléré sous celui du champion | 0,00 | `[porte] tolerance_auroc` |
| Porte : marge de séparation tolérée sous celle du champion | 0,050 | `[porte] tolerance_marge` |
| Porte : hausse permise de la latence médiane par image | 10 % | `[porte] hausse_latence_max` |
| Porte : budget de latence, 95e centile par image | 66,7 ms | `[porte] budget_latence_p95_ms` |
| Porte, premier champion : marge de séparation minimale | 0,200 | `[porte.premier_champion] marge_minimale` |
| Porte, premier champion : AUROC par pièce minimal | 1,00 | `[porte.premier_champion] auroc_minimal` |
| Vigilance : pièces par fenêtre | 15 | `[vigilance] taille_fenetre` |
| Vigilance : pièces de la période de rodage (la référence) | 60 | `[vigilance] pieces_reference` |
| Vigilance : classes du PSI (déciles de la référence) | 10 | `[vigilance] classes_psi` |
| Niveau d'avertissement : PSI à partir de | 0,10 | `[vigilance.niveaux] psi_avertissement` |
| Niveau d'alarme : PSI à partir de | 0,25 | `[vigilance.niveaux] psi_alarme` |
| Niveau d'avertissement : test de Kolmogorov-Smirnov ou de Fisher, p sous | 0,05 | `[vigilance.niveaux] p_avertissement` |
| Niveau d'alarme : test de Kolmogorov-Smirnov ou de Fisher, p sous | 0,01 | `[vigilance.niveaux] p_alarme` |
| Étiquettes tardives : retard de la décision de l'inspecteur, en pièces | 15 | `[vigilance.etiquettes] retard_pieces` |
| Étiquettes tardives : pièces étiquetées de la fenêtre mobile | 30 | `[vigilance.etiquettes] fenetre_mobile` |
| Étiquettes tardives : pièces étiquetées exigées pour conclure | 15 | `[vigilance.etiquettes] minimum_pieces` |
| Décision : fenêtres d'alarme de suite avant d'agir (N) | 2 | `[decision] fenetres_alarme` |
| Décision : fenêtres sans avertissement avant de lever l'alarme (hystérésis) | 2 | `[decision] fenetres_calme` |
| Décision : fenêtres sans promotion automatique après un changement de version | 3 | `[decision] fenetres_gel` |
| Décision : fenêtres de dérive forte avant la demande de réentraînement | 3 | `[decision] fenetres_derive_persistante` |
| Perturbation « éclairage » | gain = 1,8; caméra 0, caméra 1, caméra 2 | `[perturbations.eclairage]` |
| Perturbation « flou » | sigma = 6; caméra 0, caméra 1, caméra 2 | `[perturbations.flou]` |
| Perturbation « bruit du capteur » | sigma = 25; caméra 0, caméra 1, caméra 2 | `[perturbations.bruit]` |
| Perturbation « caméra décalée » | decalage_x = 0,2, decalage_y = 0,2; caméra 0 | `[perturbations.camera_decalee]` |
<!-- fin:cycle -->

<a id="la-vigilance-avec-etiquettes-tardives" name="la-vigilance-avec-etiquettes-tardives"></a>

## La vigilance avec étiquettes tardives

Quand l'inspecteur confirme ou corrige un verdict, sa décision est notée dans le journal des pièces (`inspection/journal.py`), à côté du verdict du système. Elle sert à deux choses.

- **Mesurer pour de vrai.** Les pièces défectueuses acceptées et les bonnes pièces rejetées sont recalculées sur une fenêtre mobile de pièces étiquetées, puis comparées aux comptes de la période de rodage. Seule une dégradation compte : une version qui fait mieux ne déclenche rien. Sous un nombre minimal de pièces étiquetées, le système ne conclut pas.
- **Nourrir le prochain réentraînement.** Chaque pièce où l'inspecteur a contredit le système est une correction, gardée avec le passage et la version qui l'a jugée. La demande de réentraînement les liste.

La fenêtre mobile ne mélange pas les versions : après une promotion ou un retour arrière, seules comptent les pièces que la version en service a jugées depuis sa mise en service. Les étiquettes des pièces jugées par l'ancienne version ne disent rien de la nouvelle.

Ce que ces étiquettes peuvent montrer, et ce qu'elles ne peuvent pas :

<!-- debut:cycle etiquettes -->
Avec 30 pièces étiquetées réparties comme pendant le rodage (27 défectueuses, 3 bonnes) : pour les pièces défectueuses acceptées (référence : 21 sur 54), l'avertissement vient à partir de 18 sur 27, l'alarme à partir de 19 sur 27; pour les bonnes pièces rejetées (référence : 0 sur 6), l'avertissement vient à partir de 3 sur 3, et l'alarme est hors d'atteinte avec si peu de pièces.
<!-- fin:cycle -->

<a id="la-decision-pourquoi-n-fenetres-et-lhysteresis" name="la-decision-pourquoi-n-fenetres-et-lhysteresis"></a>

## La décision : pourquoi N fenêtres, et l'hystérésis

Le Gardien (`inspection/decision.py`) ne connaît ni MLflow ni les images : il reçoit le constat d'une fenêtre et rend une liste d'actions.

- **Ce qui déclenche un retour arrière.** Une dégradation mesurée avec étiquettes, ou une dérive forte accompagnée d'un saut de « non concluant ». Une dérive seule ne suffit pas : l'éclairage peut changer sans que le modèle se trompe, et revenir à l'ancienne version n'y changerait rien.
- **Pourquoi N fenêtres de suite.** Une seule fenêtre peut être un hasard : le tableau des fausses alertes donne la part de fenêtres nominales qui sortent à tort de la référence. Exiger N fenêtres de suite rend ce hasard beaucoup plus rare. Le prix est un délai de N fenêtres, pendant lequel la mauvaise version continue de juger des pièces.
- **Pourquoi pas davantage.** Chaque fenêtre d'attente est une fenêtre de pièces mal jugées. Avec des étiquettes qui arrivent déjà en retard, une attente plus longue coûterait plus qu'elle ne rapporterait.
- **Quand revenir en arrière ne sert à rien.** Si la dérive forte persiste, c'est que les images ont changé : l'ancienne version verrait les mêmes images. Le Gardien ouvre alors une demande de réentraînement, une seule par épisode.

L'hystérésis empêche le système d'osciller. Elle tient en trois règles : l'alarme ne se lève qu'après plusieurs fenêtres sans aucun avertissement, et non dès que les mesures repassent sous le niveau d'alarme; après un changement de version, aucune promotion automatique n'est permise pendant quelques fenêtres; la version quittée par un retour arrière est écartée du registre, donc il n'existe plus de version vers laquelle repartir. Dans le scénario :

<!-- debut:cycle hysteresis -->
- Fenêtres 12 à 14 : les mesures sont repassées sous le niveau d'alarme, mais le Gardien reste en alarme; il la lève à la fenêtre 15, après 2 fenêtres de suite sans aucun avertissement.
- Fenêtre 21 : les mesures sont repassées sous le niveau d'alarme, mais le Gardien reste en alarme; il la lève à la fenêtre 22, après 2 fenêtres de suite sans aucun avertissement.
- Fenêtres 18 à 22 : un changement de version vient d'avoir lieu, et aucune promotion automatique n'est permise (gel).
- La version 3 « déréglée », quittée par le retour arrière, est écartée : l'alias « precedent » est vide à la fin du scénario, et aucun aller-retour n'est possible.
<!-- fin:cycle -->

<a id="le-challenger-qui-netait-pas-moins-bon" name="le-challenger-qui-netait-pas-moins-bon"></a>

## Le challenger qui n'était pas moins bon

Le scénario prévoyait de promouvoir de force un challenger sous-entraîné, entraîné pour de bon avec le script du dépôt et noté dans le registre comme n'importe quelle version. Le premier essai a montré autre chose :

<!-- debut:cycle challenger -->
**Le challenger 2 « écourtée », prévu comme « version moins bonne », ne l'est pas par pièce.** Sur le test, il accepte 5 sur 20 pièces défectueuses et rejette 1 sur 5 bonnes pièces; le champion, 6 sur 20 et 1 sur 5. Sa marge de séparation sur la validation est plus faible (0,507 contre 0,691) : c'est ce que la porte de qualité lui reproche. Promu quand même, il aurait changé les sorties du modèle assez pour compter comme une dérive forte (confiance du défaut (étape 2), score de la pièce) : de quoi donner l'alerte, pas de quoi revenir en arrière, puisque les étiquettes n'auraient montré aucune dégradation.
<!-- fin:cycle -->

Deux réponses étaient possibles. La première : retoucher les seuils jusqu'à ce que la vigilance retire ce challenger. La démonstration aurait « marché », et elle aurait été fausse. La seconde, retenue ici : garder les seuils, garder le challenger dans le scénario pour montrer ce que fait la porte de qualité, et démontrer le retour arrière avec une version qui dégrade vraiment les verdicts. Cette version reprend les poids publiés avec un seuil de décision déréglé : une erreur de configuration, qui est une cause fréquente de régression en service et que les mesures d'entraînement ne voient pas.

L'en-tête de `configs/cycle_mlops.toml` consigne ce changement : seules les sections qui décrivent le scénario ont été modifiées, pas les seuils.

<a id="le-retour-arriere-et-ce-que-coute-le-delai" name="le-retour-arriere-et-ce-que-coute-le-delai"></a>

## Le retour arrière, et ce que coûte le délai

<!-- debut:cycle delai -->
La version 3 « déréglée » entre en service à la fenêtre 18. Sans étiquette, la part de verdicts NOK sort en alarme dès la fenêtre 18 (0 sur 15 verdicts NOK, contre 55 % pendant le rodage). Ce signal ne déclenche pourtant pas le retour arrière : une part de NOK qui baisse peut aussi vouloir dire que la production s'améliore, et seules les étiquettes tranchent. Les premières étiquettes de cette version arrivent à la fenêtre 19 : 14 sur 14 pièces défectueuses acceptées, en alarme. La condition tient 2 fenêtres de suite à la fenêtre 20, et le retour arrière suit. Entre-temps, la mauvaise version a jugé 45 pièces et accepté 37 sur 37 pièces défectueuses.
<!-- fin:cycle -->

La première protection reste la porte de qualité : elle avait refusé cette version, et seule la promotion forcée du scénario l'a mise en service. Le retour arrière est le filet pour ce qui passe quand même, par exemple une configuration changée à la main ou une validation qui ne ressemble plus à la production. Deux choses raccourciraient le délai et ne sont pas faites ici : un déploiement progressif, où la nouvelle version juge d'abord une part des pièces ou tourne en parallèle sans décider, et des étiquettes plus rapides.

<a id="la-demande-de-reentrainement" name="la-demande-de-reentrainement"></a>

## La demande de réentraînement

Une demande s'ouvre dans deux cas : la dérive forte persiste, ou la condition de retour arrière est remplie alors qu'aucune version précédente n'existe. Elle n'entraîne rien elle-même : elle dit ce qui a dérivé, depuis quand, quelles pièces sont nouvelles et quelles corrections de l'inspecteur sont déjà disponibles. Elle est écrite dans `resultats/<découpage>/cycle/demandes_reentrainement.json`.

<!-- debut:cycle demandes -->
- **Demande 1**, ouverte le 2026-12-04 18:10:54 à la fin de la fenêtre 7, version 1 « publiée » en service. Motif : dérive forte pendant 3 fenêtres de suite : revenir à une version précédente ne corrigerait pas les images. Signaux en alarme : contraste, luminosité, netteté. L'épisode commence à la fenêtre 5 : 45 pièces nouvelles (volet fermé (peu de lumière) (11), volet à moitié fermé (3), convoyeur 1,55 fois plus rapide (16), objets parasites sur le convoyeur (15)), dont 14 déjà corrigées par l'inspecteur et 15 en attente d'étiquette.
<!-- fin:cycle -->

Aucun réentraînement n'est lancé dans ce scénario, et c'est voulu : les pièces du flux sont des passages de test de ConveyorAD, et s'en servir pour entraîner fausserait toutes les mesures publiées. Le chemin, lui, existe et a servi : le challenger du scénario a été entraîné par `scripts/entrainer.py`, noté dans le registre, puis présenté à la porte de qualité par la même fonction qu'une version réentraînée emprunterait. Une version réentraînée ne contourne donc jamais la porte.

Un second scénario ferme cette boucle sans toucher au test : la section suivante le décrit.

<a id="le-second-scenario-la-demande-suivie-deffet" name="le-second-scenario-la-demande-suivie-deffet"></a>

## Le second scénario : la demande suivie d'effet

Le premier scénario s'arrête à la demande. Celui-ci va au bout de la boucle : un type de défaut que le modèle en service n'a jamais vu arrive sur la ligne, les étiquettes tardives de l'inspecteur le montrent, le Gardien ouvre une demande, le cycle assemble le jeu de réentraînement et lance l'entraînement, puis la version produite passe par la porte de qualité, contre le champion.

**Comment le temps est simulé.** ConveyorAD est utilisé en entier : il n'y a pas de données nouvelles. Des passages d'entraînement et de validation sont donc retenus, ceux des pièces à vis manquante. Un modèle de départ est entraîné sans eux, puis ils arrivent dans le flux comme des pièces de production que l'inspecteur étiquette. Eux seuls peuvent rejoindre un jeu de réentraînement : les passages de test du flux ne font que mesurer, et le code refuse d'en mettre un dans un entraînement. Ce n'est pas une collecte réelle.

**Ce qui a été fixé d'avance.** Le protocole, [`configs/cycle_reentrainement.toml`](../configs/cycle_reentrainement.toml), et le découpage du modèle de départ, [`configs/decoupages_etapes/etapes_depart.json`](../configs/decoupages_etapes/etapes_depart.json), sont entrés dans le dépôt avant tout entraînement : `git log` le montre. Le protocole dit quel défaut arrive et pourquoi ce sens a été retenu. Il emprunte tous ses seuils au premier scénario, sans pouvoir les réécrire. Il nomme aussi ce qui serait publié si la démonstration échouait : un modèle de départ refusé par la porte, un défaut déjà détecté sans réentraînement, ou une version réentraînée refusée.

**Trois règles de plus que dans le premier scénario**, écrites dans le protocole :

- La validation grandit avec les données. La porte compare donc les deux versions sur la validation de la version réentraînée : le champion y est remesuré avec le seuil qu'il a en service, dans la même exécution que la version candidate.
- Une version qui répond à une demande ouverte peut être promue pendant l'alarme, si elle passe la porte : c'est le remède que la demande attend. Le gel après un changement de version s'applique toujours.
- Après cette promotion, la référence des signaux sans étiquette décrit un autre modèle. Une nouvelle période de rodage la refait. Pendant ce rodage, les signaux sans étiquette ne sont pas comparés; les mesures avec étiquettes le restent, et un retour arrière reste possible.

### Ce qui s'est passé

<!-- debut:reentrainement bref -->
- **Le modèle de départ.** La version 1 « de départ » est entraînée sur 12 passages et validée sur 3, sans aucune pièce à vis manquante : 6 passages sont retenus. Porte de qualité du premier champion : **promue**. Seuil de décision choisi sur sa validation : 0,44; marge de séparation : 0,865.
- **Avant l'arrivée (fenêtres 1 à 4).** Le flux ne contient que des pièces conformes et des pièces à fente de borne brisée. Vérité du rejeu : 0 sur 42 pièces défectueuses acceptées, 0 sur 18 bonnes pièces rejetées. Fenêtres normales / en avertissement / en alarme : 4 / 0 / 0.
- **Le nouveau défaut arrive (à partir de la fenêtre 5).** Des pièces à vis manquante entrent dans le flux. Tant que la version 1 « de départ » est en service (fenêtres 5 à 8), elle accepte 27 sur 29 de ces pièces (vérité du rejeu).
- **Ce que la vigilance voit.** Avis à la fin de la fenêtre 5 : signaux hors de la référence : confiance du défaut (étape 2), part de pièces NOK, score de la pièce. Alerte à la fin de la fenêtre 6 : alarme pendant 2 fenêtres de suite : confiance du défaut (étape 2), pièces défectueuses acceptées.
- **La demande de réentraînement 1.** Ouverte à la fin de la fenêtre 7 : dégradation mesurée avec étiquettes pendant 2 fenêtres de suite, sans version précédente vers laquelle revenir. À ce moment, 6 passages retenus sont arrivés et étiquetés, 0 attendent leur étiquette et 0 ne sont pas encore passés.
- **Le réentraînement 1.** Lancé avant la fenêtre 9, en réponse à la demande 1. Le cycle assemble le jeu `etapes_reentrainement` : 17 passages d'entraînement et 4 de validation, dont 5 et 1 viennent des pièces arrivées; le test ne change pas (25 passages). Étape 1 et étape 2 entraînées en 91,6 min (lancé par le cycle).
- **La porte de qualité.** Sur les 4 passages de la nouvelle validation, le champion, remesuré avec son seuil en service (0,44), accepte 1 sur 2 pièces défectueuses; la version 2 « réentraînée » en accepte 0 sur 2, avec un seuil de 0,43. Verdict : **promue**.
- **Après la promotion (fenêtres 9 à 18).** Vérité du rejeu : 0 sur 123 pièces défectueuses acceptées, 0 sur 27 bonnes pièces rejetées; parmi les pièces à vis manquante, 0 sur 55 sont acceptées.
- **La suite.** Nouvelle référence fixée à la fin de la fenêtre 12; retour au calme à la fin de la fenêtre 14; état du Gardien à la fin du scénario (fenêtre 18) : **normal**; version en service à la fin : 2 « réentraînée ».
<!-- fin:reentrainement -->

<!-- debut:reentrainement figure -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="medias/cycle_reentrainement/scenario_sombre.png">
  <img alt="Le second scénario du cycle MLOps : évènements, version en service, verdicts NOK, pièces défectueuses acceptées et état du Gardien" src="medias/cycle_reentrainement/scenario.png" width="860">
</picture>
<!-- fin:reentrainement -->

<!-- debut:reentrainement scenario -->
| Étape | Fenêtres | Version en service | Fenêtres normales / en avertissement / en alarme | Pièces défectueuses acceptées | Bonnes pièces rejetées | Ce que le système a fait |
| --- | --- | --- | --- | --- | --- | --- |
| période de rodage | — | 1 | — | 0 sur 43 | 0 sur 17 | **promotion de la version 1** (pendant le rodage), référence fixée (pendant le rodage) |
| avant l'arrivée : pièces conformes et défaut connu | 1 à 4 | 1 « de départ » | 4 / 0 / 0 | 0 sur 42 | 0 sur 18 | aucun évènement |
| le nouveau défaut arrive, avec les pièces retenues | 5 à 6 | 1 « de départ » | 0 / 0 / 2 | 16 sur 26 | 0 sur 4 | avis (fin de la fenêtre 5), **alerte** (fin de la fenêtre 6) |
| le nouveau défaut reste; seules des pièces de test passent | 7 à 8 | 1 « de départ » | 0 / 0 / 2 | 11 sur 25 | 0 sur 5 | **demande de réentraînement** (fin de la fenêtre 7) |
| le nouveau défaut reste; seules des pièces de test passent | 9 à 18 | 2 « réentraînée » | 10 / 0 / 0 | 0 sur 123 | 0 sur 27 | **réentraînement lancé** (avant la fenêtre 9), **promotion de la version 2** (avant la fenêtre 9), nouvelle référence fixée (fin de la fenêtre 12), étiquettes du nouveau rodage arrivées (fin de la fenêtre 13), retour au calme (fin de la fenêtre 14) |

Une fenêtre = 15 pièces; elle porte le niveau de son signal le plus grave. Pendant un nouveau rodage, les signaux sans étiquette ne sont pas comparés : seules les mesures avec étiquettes peuvent mettre la fenêtre en avertissement ou en alarme. Les deux colonnes de pièces mal jugées sont la vérité du rejeu : le système, lui, ne la connaît qu'avec le retard des étiquettes.
<!-- fin:reentrainement -->

### Ce que devient chaque sorte de pièce

Le flux mêle quatre sortes de pièces. Le tableau dit, pour chaque version en service, combien de pièces de chaque sorte reçoivent un verdict NOK.

<!-- debut:reentrainement pieces -->
| Fenêtres | Version en service | Pièces conformes (test) | Fente de borne brisée : pièce 3 (test) | Vis manquante : pièce 2 (test) | Vis manquante : pièces 1 et 5, retenues puis arrivées |
| --- | --- | --- | --- | --- | --- |
| rodage | 1 « de départ » | 0 sur 17 | 43 sur 43 | — | — |
| 1 à 4 | 1 « de départ » | 0 sur 18 | 42 sur 42 | — | — |
| 5 à 6 | 1 « de départ » | 0 sur 4 | 8 sur 8 | 0 sur 7 | 2 sur 11 |
| 7 à 8 | 1 « de départ » | 0 sur 5 | 14 sur 14 | 0 sur 11 | — |
| 9 à 18 | 2 « réentraînée » | 0 sur 27 | 68 sur 68 | 55 sur 55 | — |

Chaque case : verdicts NOK sur le nombre de pièces de cette sorte passées dans ces fenêtres (vérité du rejeu). Une pièce défectueuse est interceptée quand son verdict est NOK; une pièce conforme est rejetée à tort quand son verdict est NOK. Un même passage revient plusieurs fois dans le flux : ce sont 330 pièces tirées de 17 passages, pas autant de pièces différentes.
<!-- fin:reentrainement -->

### Les versions et la porte de qualité

<!-- debut:reentrainement versions -->
| Version | Ce que c'est | Passages d'entraînement / de validation | Étape 1 : époques · mAP50 validation / test | Étape 2 : époques · mAP50 validation / test | Seuil de décision | Validation : marge · pièces défectueuses acceptées | Latence par image sur la validation : médiane / 95e centile | Sort dans le registre |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 « de départ » | Modèle de départ : étape 1 et étape 2 entraînées sans aucun passage des pièces 1 et 5 (vis manquante) | 12 / 3 | 30 · 1,000 / 0,990 | 80 · 0,952 / 0,300 | 0,44 (choisi sur la validation) | 0,865 · 0 sur 1 | 19,6 / 26,6 ms | gardée comme version précédente |
| 2 « réentraînée » | Version réentraînée à la demande du cycle : données du modèle de départ, plus les pièces arrivées et étiquetées | 17 / 4 | 30 · 0,990 / 0,990 | 80 · 0,971 / 0,553 | 0,43 (choisi sur la validation) | 0,691 · 0 sur 2 | 21,8 / 29,5 ms | en service à la fin (champion) |
<!-- fin:reentrainement -->

<!-- debut:reentrainement porte -->
**Version 1 « de départ »**, présentée pendant le rodage (premier champion, jugé sur des minimums absolus) : **promue**.

| Contrôle | Valeur du candidat | Limite | Règle | Résultat |
| --- | ---: | --- | --- | --- |
| pièces défectueuses acceptées | 0 | au plus 0 | aucune sur la validation | passe |
| pièces non concluantes | 0 | au plus 0 | aucune sur la validation | passe |
| AUROC par pièce | 1,00 | au moins 1,00 | minimum absolu | passe |
| marge de séparation | 0,865 | au moins 0,200 | minimum absolu | passe |
| latence au 95e centile par image (ms) | 26,6 | au plus 66,7 | budget de latence | passe |

**Version 2 « réentraînée »**, présentée avant la fenêtre 9 (contre la version 1, sur les mêmes 4 passages de validation) : **promue**.

| Contrôle | Valeur du candidat | Limite | Règle | Résultat |
| --- | ---: | --- | --- | --- |
| pièces défectueuses acceptées | 0 | au plus 1 | pas plus que le champion | passe |
| bonnes pièces rejetées | 0 | au plus 0 | pas plus que le champion | passe |
| pièces non concluantes | 0 | au plus 0 | pas plus que le champion | passe |
| AUROC par pièce | 1,00 | au moins 1,00 | celui du champion, moins la tolérance | passe |
| marge de séparation | 0,691 | au moins 0,115 | celle du champion, moins la tolérance | passe |
| latence médiane par image (ms) | 21,8 | au plus 24,2 | celle du champion, plus la hausse permise | passe |
| latence au 95e centile par image (ms) | 29,5 | au plus 66,7 | budget de latence | passe |

Le champion (version 1) est remesuré sur ces 4 passages dans la même exécution que la version candidate, avec le seuil qu'il a en service (0,44) : 1 sur 2 pièces défectueuses acceptées, 0 sur 2 bonnes pièces rejetées, AUROC par pièce 1,00, marge de séparation 0,165, latence médiane 22,0 ms. Le seuil de la version candidate (0,43) est choisi sur cette même validation.
<!-- fin:reentrainement -->

### Le jeu de réentraînement

Le cycle assemble lui-même ce jeu au moment où il réentraîne : l'entraînement et la validation du modèle de départ, plus les passages arrivés que l'inspecteur a déjà étiquetés. Il l'écrit dans `configs/decoupages_etapes/`, et un rejeu refuse de continuer si le jeu qu'il assemble n'est pas, passage pour passage, celui qui a entraîné la version enregistrée.

<!-- debut:reentrainement jeu -->
**Réentraînement 1**, lancé avant la fenêtre 9, en réponse à la demande 1; version 1 « de départ » en service. Jeu `etapes_reentrainement` : 17 passages d'entraînement, 4 de validation, 25 de test; empreinte des données `3072441ccbbd`. Passages arrivés mais pas encore étiquetés, donc laissés de côté : 0; passages retenus qui n'étaient pas encore passés : 0.

| Passage arrivé, étiqueté par l'inspecteur, ajouté au jeu | Pièce physique | Liste rejointe |
| --- | --- | --- |
| `connector/NOK/nominal/1/exp_20250812_152819` | 1 | entraînement |
| `connector/NOK/nominal/1/exp_20250812_152838` | 1 | entraînement |
| `connector/NOK/nominal/1/exp_20250812_152858` | 1 | entraînement |
| `connector/NOK/nominal/5/exp_20250812_153210` | 5 | entraînement |
| `connector/NOK/nominal/5/exp_20250812_153435` | 5 | entraînement |
| `connector/NOK/nominal/1/exp_20250812_152917` | 1 | validation |

| Entraînement | Époques faites | Durée | Appareil | Terminé le | Code au commit |
| --- | --- | --- | --- | --- | --- |
| Étape 1 : détecteur de pièces | 30 sur 30 | 25,6 min | Apple M4 Pro (GPU Apple, MPS) | 2026-12-06 23:21 | `b1fda61` |
| Étape 2 : détecteur de défauts typés | 80 sur 80 | 66,0 min | Apple M4 Pro (GPU Apple, MPS) | 2026-12-07 00:28 | `b1fda61` |

Mode : lancé par le cycle. Du jeu assemblé à la version inférée (conversion, deux entraînements, inférence de la version et du champion) : 94,7 min, à partir du 2026-12-06 22:55. Cette durée n'est pas simulée dans le flux : le scénario attend 1 fenêtre entre la demande et la porte.

Les listes de passages du jeu `etapes_reentrainement` (entraînement, validation, test) sont celles du découpage `supervised_all` de la chaîne publiée, dans le même ordre. Les mesures de validation et de test des deux entraînements sont, à toutes les décimales notées, celles des entraînements de la chaîne publiée.
<!-- fin:reentrainement -->

### Sur les passages de test

Les passages de test ne servent qu'ici, après coup. La dernière colonne rappelle ce que fait la chaîne publiée des mêmes passages : ses poids et ses mesures ne changent pas. Quand toutes les pièces retenues sont arrivées et étiquetées, la version réentraînée a les mêmes passages d'entraînement et de validation que la chaîne publiée, et la même recette : c'est un second entraînement de cette recette, lancé par le cycle, pas un modèle amélioré.

<!-- debut:reentrainement test -->
| Passages de test, par pièce physique | Version 1 « de départ » | Version 2 « réentraînée » | Chaîne publiée |
| --- | --- | --- | --- |
| Pièces conformes | 1 sur 5 | 1 sur 5 | 1 sur 5 |
| Pièce 2 : vis manquante | 1 sur 6 | 6 sur 6 | 6 sur 6 |
| Pièce 3 : fente de borne brisée | 8 sur 8 | 8 sur 8 | 8 sur 8 |
| Pièce 7+8 : marque d'encre | 0 sur 6 | 0 sur 6 | 0 sur 6 |

Chaque case : verdicts NOK sur le nombre de passages. Pour une pièce défectueuse, un verdict NOK est une interception; pour les pièces conformes, c'est un rejet à tort. Ces passages ne servent à aucun entraînement, à aucune validation et à aucun choix de seuil, ni avant ni après le réentraînement.

Verdicts identiques à ceux de la chaîne publiée (seuil 0,43), passage par passage : version « de départ » : 18 sur 25 verdicts identiques (seuil 0,44); version « réentraînée » : 25 sur 25 verdicts identiques (seuil 0,43).
<!-- fin:reentrainement -->

### Ce que ce scénario ne montre pas

- **L'arrivée est simulée.** Les pièces « nouvelles » sont des passages d'entraînement retenus, choisis d'avance. Dans une usine, personne ne sait quel défaut arrivera, ni s'il ressemblera à ceux du jeu de données.
- **Un seul défaut, un seul sens, une seule graine.** Le scénario isole un mécanisme : un défaut qu'on peut apprendre, et qui arrive en condition nominale. Il ne dit rien d'un défaut absent de tout entraînement, comme la marque d'encre : le premier scénario et la page des résultats montrent que la chaîne ne le voit pas.
- **Peu de pièces physiques.** Les mêmes passages reviennent plusieurs fois dans le flux, et chaque sorte de défaut tient à une ou deux pièces physiques. Les comptes par fenêtre ne sont pas ceux de pièces indépendantes.
- **Une validation très petite.** La porte juge les deux versions sur quelques passages : un seul passage peut faire passer ou refuser une version.
- **La durée de l'entraînement n'est pas simulée.** Le flux attend un nombre fixe de fenêtres entre la demande et la porte, quelle que soit la durée réelle, et la ligne n'avance pas pendant l'entraînement.
- **Les latences comparées par la porte sont celles d'une seule exécution**, sur la machine qui a entraîné. Elles servent à comparer les deux versions entre elles, pas à qualifier la chaîne.
- **Les durées d'entraînement ne se comparent pas entre elles.** Pendant les deux entraînements du modèle de départ, d'autres programmes occupaient presque toute la mémoire de l'ordinateur. L'inférence du modèle de départ et le cycle, réentraînement compris, ont été lancés mémoire libre.

### Le second scénario, fenêtre par fenêtre

<!-- debut:reentrainement fenetres -->
| Fenêtre | Pièces | Version | Verdicts NOK | Signaux sans étiquette en alarme | Étiquettes tardives : pièces défectueuses acceptées | Vérité : pièces défectueuses acceptées | Niveau de la fenêtre | État du Gardien | Action du Gardien |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 61 à 75 | 1 | 11 sur 15 | aucun en alarme | pas assez d'étiquettes | 0 sur 11 | normal | normal | — |
| 2 | 76 à 90 | 1 | 11 sur 15 | aucun en alarme | 0 sur 11 (normal) | 0 sur 11 | normal | normal | — |
| 3 | 91 à 105 | 1 | 11 sur 15 | aucun en alarme | 0 sur 22 (normal) | 0 sur 11 | normal | normal | — |
| 4 | 106 à 120 | 1 | 9 sur 15 | aucun en alarme | 0 sur 22 (normal) | 0 sur 9 | normal | normal | — |
| 5 | 121 à 135 | 1 | 5 sur 15 | confiance du défaut (étape 2) 0,49 | 0 sur 20 (normal) | 8 sur 13 | alarme | avertissement | avis |
| 6 | 136 à 150 | 1 | 5 sur 15 | confiance du défaut (étape 2) 0,52 | 8 sur 22 (alarme) | 8 sur 13 | alarme | alarme | **alerte** |
| 7 | 151 à 165 | 1 | 7 sur 15 | aucun en alarme | 16 sur 26 (alarme) | 5 sur 12 | alarme | alarme | **demande de réentraînement** |
| 8 | 166 à 180 | 1 | 7 sur 15 | aucun en alarme | 13 sur 25 (alarme) | 6 sur 13 | alarme | alarme | — |
| 9 | 181 à 195 | 2 | 12 sur 15 | non comparés (nouveau rodage) | pas assez d'étiquettes | 0 sur 12 | normal | alarme | — |
| 10 | 196 à 210 | 2 | 13 sur 15 | non comparés (nouveau rodage) | 0 sur 12 (normal) | 0 sur 13 | normal | alarme | — |
| 11 | 211 à 225 | 2 | 11 sur 15 | non comparés (nouveau rodage) | 0 sur 25 (normal) | 0 sur 11 | normal | alarme | — |
| 12 | 226 à 240 | 2 | 12 sur 15 | non comparés (nouveau rodage) | 0 sur 24 (normal) | 0 sur 12 | normal | alarme | — |
| 13 | 241 à 255 | 2 | 13 sur 15 | aucun en alarme | 0 sur 23 (normal) | 0 sur 13 | normal | alarme | — |
| 14 | 256 à 270 | 2 | 12 sur 15 | aucun en alarme | 0 sur 25 (normal) | 0 sur 12 | normal | normal | retour au calme |
| 15 | 271 à 285 | 2 | 13 sur 15 | aucun en alarme | 0 sur 25 (normal) | 0 sur 13 | normal | normal | — |
| 16 | 286 à 300 | 2 | 12 sur 15 | aucun en alarme | 0 sur 25 (normal) | 0 sur 12 | normal | normal | — |
| 17 | 301 à 315 | 2 | 12 sur 15 | aucun en alarme | 0 sur 25 (normal) | 0 sur 12 | normal | normal | — |
| 18 | 316 à 330 | 2 | 13 sur 15 | aucun en alarme | 0 sur 24 (normal) | 0 sur 13 | normal | normal | — |

La colonne des étiquettes tardives porte sur la fenêtre mobile des pièces déjà étiquetées de la version en service; celle de la vérité, sur les pièces de la fenêtre elle-même.
<!-- fin:reentrainement -->

<!-- debut:reentrainement journal -->
| Date | Fenêtre | Évènement | Version | Motif noté |
| --- | --- | --- | --- | --- |
| 2026-12-06 22:55:35 | rodage | promotion | — → 1 | premier champion : minimums de la porte respectés |
| 2026-12-06 22:55:36 | rodage | référence fixée | 1 | période de rodage : 60 pièces jugées par la version 1 |
| 2026-12-06 22:55:36 | fin de la 5 | avis | 1 | signaux hors de la référence : confiance du défaut (étape 2), part de pièces NOK, score de la pièce |
| 2026-12-06 22:55:37 | fin de la 6 | **alerte** | 1 | alarme pendant 2 fenêtres de suite : confiance du défaut (étape 2), pièces défectueuses acceptées |
| 2026-12-06 22:55:37 | fin de la 7 | **demande de réentraînement** | 1 | dégradation mesurée avec étiquettes pendant 2 fenêtres de suite, sans version précédente vers laquelle revenir |
| 2026-12-07 00:30:21 | avant la 9 | réentraînement lancé | 1 | demande n° 1 : version « reentrainee » entraînée avec 6 passages arrivés et étiquetés, en plus des données de la version 1 |
| 2026-12-07 00:30:21 | avant la 9 | promotion | 1 → 2 | porte de qualité passée par la version réentraînée que la demande attendait |
| 2026-12-07 00:30:21 | fin de la 12 | référence fixée | 2 | nouveau rodage : 60 pièces jugées par la version 2; les signaux sans étiquette sont de nouveau comparés |
| 2026-12-07 00:30:21 | fin de la 13 | référence fixée | 2 | étiquettes du nouveau rodage toutes arrivées : les comptes de pièces mal jugées de la référence sont fixés |
| 2026-12-07 00:30:21 | fin de la 14 | retour au calme | 2 | aucun avertissement pendant 2 fenêtres de suite |

10 évènements. Chacun est aussi un « run » daté du registre MLflow du scénario, avec les mesures de la fenêtre. La date notée pour un réentraînement est celle où le cycle a reçu la version entraînée; l'heure de son lancement et sa durée sont sous « Le jeu de réentraînement ».
<!-- fin:reentrainement -->

<!-- debut:reentrainement execution -->
Scénario joué le 2026-12-07 00:30:21, orchestrateur : Prefect, registre : MLflow (SQLite, local), code au commit `b1fda61`. Flux : 330 pièces (31 813 images des trois caméras), dont 60 de rodage, puis 18 fenêtres de 15 pièces, tirées de 17 passages par permutations successives, avec la graine 0.
<!-- fin:reentrainement -->

## L'orchestration et le tableau de bord

Le flux Prefect de `scripts/cycle_mlops.py` enchaîne, pour chaque fenêtre de pièces : présenter une version candidate à la porte de qualité, s'il y en a une; vigiler; décider; appliquer la décision dans le registre. Chaque étape est une tâche, et l'état du cycle vit dans le code du dépôt, pas dans Prefect : la même boucle tourne sans orchestrateur avec `--sans-prefect`, et les tests comparent les deux.

Prefect tourne en local, sans compte : il lance un serveur temporaire sur `127.0.0.1`, que le script arrête à la fin du flux. La télémesure de MLflow et celle de Prefect sont désactivées par le script.

Le tableau de bord est un fichier HTML statique plutôt qu'un service Grafana. Il se reproduit sans rien installer ni démarrer, il n'expose aucun service avec des identifiants par défaut, et il s'ouvre hors ligne : toutes les mesures y sont incluses, sans aucun appel réseau. Il montre les mesures par fenêtre, les seuils, les promotions et le retour arrière, avec le journal des évènements et les contrôles de la porte.

<a id="dans-une-usine-reelle" name="dans-une-usine-reelle"></a>

## Dans une usine réelle

Le scénario est optimiste sur un point décisif : ici, l'inspecteur étiquette toutes les pièces, peu de temps après le verdict. Une usine ne fonctionne pas ainsi.

- **Les étiquettes ne viennent pas de toutes les pièces.** Une pièce rejetée ou non concluante part au contrôle manuel : son étiquette arrive vite, et une bonne pièce rejetée à tort est vite repérée. Une pièce acceptée, elle, continue sa route. Une pièce défectueuse acceptée n'est découverte que par un audit par échantillonnage, par un poste en aval ou par un retour du client, des jours ou des semaines plus tard. La mesure qui compte le plus est donc la plus lente et la moins complète.
- **Il faudrait un échantillon d'audit.** Pour mesurer les pièces défectueuses acceptées, une part fixe des pièces acceptées doit être contrôlée à la main, et le nombre de pièces à contrôler dépend de la rareté des défauts. Avec des défauts rares, la fenêtre mobile de ce scénario serait beaucoup trop courte.
- **Des pièces étalons donneraient des étiquettes sûres et immédiates.** Faire passer à intervalle régulier des pièces dont on connaît le défaut vérifie que la version en service les intercepte encore. C'est le moyen le plus direct de voir une version qui accepte tout.
- **La part de NOK ne suffirait pas.** Dans le scénario, la version déréglée se voit tout de suite à sa part de NOK, parce que la plupart des pièces du jeu de données sont défectueuses. Quand les défauts sont rares, une part de NOK qui tombe à zéro ressemble à une bonne journée.
- **La référence dépendrait du moment.** L'éclairage d'un atelier change entre le jour et la nuit, et d'un lot à l'autre. Une seule référence fixe donnerait des alertes à chaque changement d'équipe : il en faudrait une par régime de production, et des fenêtres comptées en temps autant qu'en pièces.
- **Le retour arrière demanderait plus qu'un alias.** L'ancienne version doit rester déployable sur la machine de la ligne, avec ses poids, son seuil et son prétraitement; quelqu'un doit être prévenu; et un responsable doit pouvoir bloquer ou forcer la décision.

## Limites

<!-- debut:cycle limites -->
- **Un petit flux, rejoué.** Les 435 pièces du scénario sont tirées avec remise parmi les 25 passages de test de ConveyorAD : la même pièce revient des dizaines de fois, et les fenêtres ne sont pas indépendantes comme le seraient des pièces d'usine.
- **La part de pièces défectueuses est celle du jeu de données, pas celle d'une usine.** 54 sur 60 pièces du rodage sont défectueuses. Avec une part réaliste, bien plus faible, il faudrait beaucoup plus de pièces étiquetées pour mesurer la même dégradation.
- **Le champion de départ laisse déjà passer des défauts.** Pendant le rodage, il accepte 21 sur 54 pièces défectueuses. La référence décrit donc un modèle imparfait, et la vigilance ne signale qu'un écart par rapport à lui.
- **La porte de qualité juge sur très peu de pièces.** La validation compte 4 passages : 2 pièces défectueuses et 2 bonnes. Les comptes de pièces mal jugées n'y départagent presque rien : c'est la marge de séparation qui décide, et elle ne garantit pas de meilleurs verdicts sur d'autres pièces.
- **Des seuils choisis avec peu de données.** La référence repose sur 60 pièces, et les niveaux sont des conventions, pas des seuils réglés. Le niveau d'avertissement est bruyant : 86 sur 200 fenêtres nominales tirées au hasard ont au moins un signal hors de la référence, et 10 sur 200 seraient comptées comme une dérive forte.
- **Les étiquettes ne montrent que les grosses dégradations.** Sur la fenêtre mobile de 30 pièces, l'alarme ne vient qu'à partir de 19 sur 27 pièces défectueuses acceptées, contre 21 sur 54 en référence. Une version un peu moins bonne passerait sans alarme.
- **Le retour arrière n'est pas immédiat.** La version dégradée a jugé 45 pièces et accepté 37 sur 37 pièces défectueuses avant d'être retirée : le délai des étiquettes, puis 2 fenêtres d'alarme de suite.
- **Le PSI voit mal un signal presque constant.** « confiance du défaut (étape 2) » n'a que 6 classes au lieu de 10 : sa valeur de référence se répète trop pour être découpée en déciles.
<!-- fin:cycle -->
- **Une dérive synthétique ne couvre pas tous les cas réels.** Quatre perturbations, aux paramètres fixes, appliquées d'un coup à toute l'image. Une vraie dérive est souvent lente, locale ou combinée : une lentille qui s'encrasse, une variante de la pièce, un fournisseur qui change. Un nouveau type de défaut, lui, peut ne déplacer aucun signal sans étiquette.
- **Les seuils n'ont pas été éprouvés.** Ils viennent de conventions et tournent sur un seul scénario, avec une seule graine. Rien ne dit qu'ils conviendraient à une autre pièce ou à une autre ligne.
- **L'inspecteur est parfait et voit tout.** La vérité terrain du jeu de données ne se trompe pas et couvre chaque pièce, ce qu'aucun contrôle manuel ne fait.
- **Le réentraînement n'est lancé que dans le second scénario**, sur une arrivée simulée de pièces, avec ses propres limites. Aucun déploiement progressif n'existe : une version promue juge toutes les pièces dès la première.
- **Le cycle n'est pas branché sur l'inspection en direct.** Il rejoue des détections enregistrées. Le journal du direct a déjà la colonne de l'inspecteur et la file de révision, mais la vigilance ne lit pas encore ce journal au fil de l'eau.
- **Une seule machine.** Le registre, le journal et l'orchestrateur sont locaux. Rien n'est prévu ici pour plusieurs lignes, pour la reprise après une panne ou pour les droits d'accès.

## Reproduire et consulter

```bash
python reproduire.py --depuis cycle                           # rejoue le scénario, retrace les graphiques, remplit les pages
python scripts/cycle_mlops.py --sans-prefect --sans-mlflow    # les mêmes étapes en simple boucle, sans base MLflow
python scripts/tracer_cycle.py --sans-animation               # le graphique et le tableau de bord seulement
```

La première commande ne demande ni GPU ni jeu de données : elle rejoue les détections versionnées dans `resultats/<découpage>/cycle/brut/`. Seuls l'entraînement du challenger et l'inférence du flux (`scripts/inferer_derive.py`) demandent les données et les poids; `python reproduire.py` les lance à leur place, dans les étapes « entrainer » et « inferer ».

Le second scénario se refait à part, parce qu'il entraîne deux fois la chaîne. Il demande le jeu de données et, pour une durée raisonnable, un GPU :

```bash
python scripts/conveyorad_vers_yolo.py --decoupages etapes_depart          # les images du modèle de départ
python scripts/entrainer.py --jeu etape1 --decoupage etapes_depart         # le modèle de départ, étape 1
python scripts/entrainer.py --jeu etape2_type --decoupage etapes_depart    # le modèle de départ, étape 2
python scripts/inferer_derive.py --scenario reentrainement --version depart    # ses détections sur le flux
python scripts/cycle_mlops.py --scenario reentrainement --entrainer        # le cycle; il réentraîne s'il ouvre une demande
python scripts/tracer_cycle.py --scenario reentrainement                   # le graphique du second scénario
```

Sans `--entrainer`, `scripts/cycle_mlops.py --scenario reentrainement` rejoue le scénario à partir des détections déjà enregistrées, sans GPU ni jeu de données, et vérifie que le jeu de réentraînement qu'il assemble est bien celui qui a entraîné la version enregistrée.

Les poids des deux versions de ce scénario, le modèle de départ et la version réentraînée, sont publiés à part ([`poids-v2`](https://github.com/ferchando85/VigieLigne/releases/tag/poids-v2)) : `python scripts/telecharger_poids.py --version poids-v2` les récupère et vérifie leur empreinte, et les deux commandes `scripts/inferer_derive.py` refont alors leurs détections sans aucun entraînement ([docs/reproduire.md](reproduire.md#avec-les-poids-publies)). Comparés tenseur par tenseur, les poids de la version réentraînée n'ont aucun écart avec ceux de la chaîne publiée (`poids-v1`).

À la fin, `scripts/cycle_mlops.py` affiche la commande `mlflow ui` qui ouvre le registre du scénario, avec son adresse de base. L'interface n'écoute que sur `127.0.0.1` : versions, alias, mesures de chaque fenêtre et évènements s'y consultent en local. Le tableau de bord, lui, est le fichier `docs/medias/cycle/tableau_de_bord.html`, à ouvrir dans un navigateur.

Les tests du cycle tournent sans données ni GPU : la porte de qualité (`tests/test_porte.py`), le calcul de dérive (`tests/test_derive.py`), la décision, le retour arrière et l'hystérésis (`tests/test_decision.py`), la vigilance (`tests/test_vigilance.py`), le registre (`tests/test_registre.py`), le cycle de bout en bout (`tests/test_cycle.py`), les graphiques (`tests/test_tracer_cycle.py`), et pour le second scénario les passages retenus (`tests/test_etapes.py`) et la boucle avec réentraînement, sur des modèles imités (`tests/test_reentrainement.py`).

<a id="fenetre-par-fenetre" name="fenetre-par-fenetre"></a>

## Fenêtre par fenêtre

Les mesures brutes de chaque fenêtre sont dans `resultats/<découpage>/cycle/fenetres.json`, celles de chaque pièce dans `pieces.json.gz`. En résumé :

<!-- debut:cycle fenetres -->
| Fenêtre | Ce que le flux contient | Version | Verdicts NOK | Signal par image le plus éloigné de la référence (PSI) | Étiquetées : pièces défectueuses acceptées | Étiquetées : bonnes pièces rejetées | Niveau de la fenêtre | État du Gardien | Action |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | nominal | 1 | 8 sur 15 | taille de la boîte 0,13 | — | — | avertissement | avertissement | avis |
| 2 | nominal | 1 | 10 sur 15 | position horizontale de la boîte 0,10 | 6 sur 14 | 0 sur 1 | avertissement | avertissement |  |
| 3 | nominal | 1 | 9 sur 15 | contraste 0,08 | 9 sur 27 | 0 sur 3 | normal | avertissement |  |
| 4 | nominal | 1 | 8 sur 15 | position horizontale de la boîte 0,05 | 8 sur 27 | 0 sur 3 | normal | normal | retour au calme |
| 5 | dérive réelle | 1 | 9 sur 15 | luminosité 0,85 | 10 sur 27 | 0 sur 3 | alarme | avertissement | avis |
| 6 | dérive réelle | 1 | 9 sur 15 | luminosité 0,85 | 8 sur 22 | 3 sur 8 | alarme | alarme | alerte |
| 7 | dérive réelle | 1 | 8 sur 15 | luminosité 0,64 | 8 sur 20 | 6 sur 10 (avertissement) | alarme | alarme | demande de réentraînement |
| 8 | dérive synthétique : éclairage | 1 | 8 sur 15 | contraste 7,16 | 10 sur 21 | 6 sur 9 (avertissement) | alarme | alarme |  |
| 9 | dérive synthétique : flou | 1 | 5 sur 15 | netteté 7,16 | 10 sur 23 | 3 sur 7 | alarme | alarme |  |
| 10 | dérive synthétique : bruit du capteur | 1 | 8 sur 15 | netteté 7,17 | 9 sur 22 | 0 sur 8 | alarme | alarme |  |
| 11 | dérive synthétique : caméra décalée | 1 | 8 sur 15 | luminosité 0,87 | 6 sur 19 | 0 sur 11 | alarme | alarme |  |
| 12 | retour au nominal | 1 | 9 sur 15 | position horizontale de la boîte 0,03 | 7 sur 23 | 0 sur 7 | normal | alarme |  |
| 13 | retour au nominal | 1 | 10 sur 15 | taille de la boîte 0,13 | 9 sur 26 | 0 sur 4 | avertissement | alarme |  |
| 14 | retour au nominal | 1 | 10 sur 15 | position horizontale de la boîte 0,06 | 6 sur 25 | 0 sur 5 | normal | alarme |  |
| 15 | retour au nominal | 1 | 9 sur 15 | taille de la boîte 0,02 | 7 sur 27 | 0 sur 3 | normal | normal | retour au calme |
| 16 | challenger présenté | 1 | 6 sur 15 | position horizontale de la boîte 0,12 | 10 sur 29 | 0 sur 1 | avertissement | avertissement | avis |
| 17 | challenger présenté | 1 | 9 sur 15 | position horizontale de la boîte 0,10 | 11 sur 26 | 0 sur 4 | avertissement | avertissement |  |
| 18 | version déréglée | 3 | 0 sur 15 | confiance du défaut (étape 2) 0,13 | — | — | alarme | avertissement |  |
| 19 | version déréglée | 3 | 0 sur 15 | confiance du défaut (étape 2) 0,03 | 14 sur 14 (alarme) | 0 sur 1 | alarme | avertissement |  |
| 20 | version déréglée | 3 | 0 sur 15 | position horizontale de la boîte 0,08 | 26 sur 26 (alarme) | 0 sur 4 | alarme | alarme | alerte, retour arrière automatique |
| 21 | après le retour arrière | 1 | 7 sur 15 | confiance du défaut (étape 2) 0,08 | — | — | normal | alarme |  |
| 22 | après le retour arrière | 1 | 9 sur 15 | confiance du défaut (étape 2) 0,10 | 6 sur 13 | 0 sur 2 | normal | normal | retour au calme |
| 23 | après le retour arrière | 1 | 10 sur 15 | confiance du défaut (étape 2) 0,06 | 10 sur 26 | 0 sur 4 | normal | normal |  |
| 24 | après le retour arrière | 1 | 8 sur 15 | position horizontale de la boîte 0,12 | 7 sur 26 | 0 sur 4 | avertissement | avertissement | avis |
| 25 | après le retour arrière | 1 | 9 sur 15 | position horizontale de la boîte 0,10 | 7 sur 25 | 0 sur 5 | normal | avertissement |  |

Les colonnes « Étiquetées » sont la fenêtre mobile de pièces dont l'étiquette est arrivée : c'est ce que le système sait à ce moment-là, pas la vérité de la fenêtre.
<!-- fin:cycle -->

Le journal des évènements, tel que le registre l'a noté :

<!-- debut:cycle journal -->
| Date | Fenêtre | Évènement | Version | Motif noté |
| --- | --- | --- | --- | --- |
| 2026-12-04 18:10:53 | rodage | promotion | — → 1 | premier champion : minimums de la porte respectés |
| 2026-12-04 18:10:53 | rodage | référence fixée | 1 | période de rodage : 60 pièces jugées par la version 1 |
| 2026-12-04 18:10:54 | fin de la 1 | avis | 1 | signaux hors de la référence : taille de la boîte, position horizontale de la boîte, confiance du défaut (étape 2) |
| 2026-12-04 18:10:54 | fin de la 4 | retour au calme | 1 | aucun avertissement pendant 2 fenêtres de suite |
| 2026-12-04 18:10:54 | fin de la 5 | avis | 1 | signaux hors de la référence : contraste, luminosité, netteté, taille de la boîte |
| 2026-12-04 18:10:54 | fin de la 6 | **alerte** | 1 | alarme pendant 2 fenêtres de suite : contraste, luminosité |
| 2026-12-04 18:10:54 | fin de la 7 | **demande de réentraînement** | 1 | dérive forte pendant 3 fenêtres de suite : revenir à une version précédente ne corrigerait pas les images |
| 2026-12-04 18:10:54 | fin de la 15 | retour au calme | 1 | aucun avertissement pendant 2 fenêtres de suite |
| 2026-12-04 18:10:54 | avant la 16 | refus de la porte de qualité | 2 | marge de séparation : 0,507, limite au moins 0,641 (celle du champion, moins la tolérance) |
| 2026-12-04 18:10:54 | fin de la 16 | avis | 1 | signaux hors de la référence : position horizontale de la boîte, contraste |
| 2026-12-04 18:10:55 | avant la 18 | refus de la porte de qualité | 3 | pièces défectueuses acceptées : 2, limite au plus 0 (pas plus que le champion) |
| 2026-12-04 18:10:55 | avant la 18 | **promotion forcée** | 1 → 3 | version promue à dessein pour la démonstration (porte : refusée) |
| 2026-12-04 18:10:55 | fin de la 20 | **alerte** | 3 | alarme pendant 2 fenêtres de suite : pièces défectueuses acceptées, part de pièces NOK |
| 2026-12-04 18:10:55 | fin de la 20 | **retour arrière automatique** | 3 → 1 | dégradation mesurée avec étiquettes pendant 2 fenêtres de suite |
| 2026-12-04 18:10:55 | fin de la 22 | retour au calme | 1 | aucun avertissement pendant 2 fenêtres de suite |
| 2026-12-04 18:10:55 | fin de la 24 | avis | 1 | signaux hors de la référence : taille de la boîte, position horizontale de la boîte |

16 évènements. Chacun est aussi un « run » daté du registre MLflow du scénario, avec les mesures de la fenêtre.
<!-- fin:cycle -->
