# Optimisation des hyperparamètres

## Détection d'intrusions réseau : comparaison de méthodes d'optimisation sur le jeu de données NSL-KDD

**Réalisé par :** MANSOUR Abderezak & MAMOUNI Badreddine  
**Formation :** 4e année d'ingéniorat, Génie Logiciel  
**Université :** Université de Béjaïa, Faculté des Sciences Exactes, Département d'Informatique  
**Module :** Data Mining  
**Année :** Décembre 2026

---

## Résumé

Ce rapport présente une étude d'optimisation d'hyperparamètres appliquée à la détection d'intrusions réseau (NIDS), en classification binaire (trafic normal ou attaque), sur le jeu de données NSL-KDD et son découpage officiel `KDDTrain+` / `KDDTest+`. Après un prétraitement sans fuite de données (40 variables utiles, 121 colonnes après encodage One-Hot, 114 après filtrage des corrélations et 50 après sélection par importance Random Forest), quatre algorithmes sont évalués avec leurs paramètres par défaut : régression logistique, arbre de décision, Random Forest et XGBoost. XGBoost, meilleur baseline en validation croisée, est ensuite optimisé par Grid Search, Random Search et optimisation bayésienne (Optuna, estimateur TPE). Les sept expériences sont comparées par validation croisée stratifiée à 5 plis sur `KDDTrain+`, avec le F1-score de la classe Attaque comme critère.

XGBoost optimisé par Grid Search obtient le meilleur F1 moyen en validation croisée (0,9990 ± 0,0002), devant Optuna (0,9990 ± 0,0002), XGBoost par défaut (0,9989 ± 0,0002) et Random Search (0,9989 ± 0,0002). L'écart entre ces configurations est toutefois inférieur à l'écart-type entre plis : il n'est pas significatif. Sur le jeu de test officiel isolé de 22 544 flux, le modèle retenu obtient 80,10 % d'accuracy, un F1 de 0,7936, un rappel de 67,21 % sur les attaques, une précision de 96,87 % et un ROC-AUC de 0,9665. Le baseline XGBoost fait légèrement mieux au test (F1 de 0,8051) : le critère « modèle optimisé > baseline sur le test » n'est donc pas atteint. L'écart important entre la validation croisée et le test s'explique par la présence, dans `KDDTest+`, de 17 types d'attaque absents de l'entraînement : le rappel tombe à 77,30 % sur les attaques déjà vues et à 42,77 % sur les attaques nouvelles, et à 6,10 % pour la famille R2L. Des expériences complémentaires (validation croisée groupée par type d'attaque, validation répétée 2×5 plis avec tests de Wilcoxon, ajustement du seuil de décision et pondération des familles rares) complètent l'étude. L'abaissement du seuil à 0,01 porte notamment le rappel du champion de 67,21 % à 80,18 % et son F1 de 0,7936 à 0,8763 sur le test, avec un FPR de 3,72 %. Le rapport décrit la méthode, les résultats, l'analyse par famille d'attaque, les améliorations expérimentales et les limites de l'étude.

**Mots-clés :** détection d'intrusions, NIDS, NSL-KDD, optimisation d'hyperparamètres, XGBoost, Grid Search, Random Search, Optuna, validation croisée, généralisation.

## Table des matières

1. Introduction
    - 1.1 Contexte
    - 1.2 Sujet et objectifs
    - 1.3 Organisation du rapport
2. État de l'art
3. Jeu de données et prétraitement
    - 3.1 Le jeu NSL-KDD
    - 3.2 Nettoyage et découpage
    - 3.3 Encodage, standardisation et sélection
4. Méthodologie expérimentale
    - 4.1 Chaîne de traitement
    - 4.2 Protocole d'évaluation
    - 4.3 Algorithmes de base
    - 4.4 Méthodes d'optimisation
5. Résultats de la comparaison
    - 5.1 Baseline
    - 5.2 Effet de l'optimisation
    - 5.3 Coût de calcul
    - 5.4 Choix du modèle
6. Évaluation du modèle retenu sur `KDDTest+`
    - 6.1 Performances sur le jeu de test
    - 6.2 Comparaison des candidats sur le test
    - 6.3 Matrice de confusion et courbe ROC
    - 6.4 Détection par famille et par statut de l'attaque
    - 6.5 Latence d'inférence
7. Améliorations expérimentales
    - 7.1 Validation croisée groupée par type d'attaque
    - 7.2 Validation croisée répétée et tests de Wilcoxon
    - 7.3 Ajustement du seuil de décision
    - 7.4 Pondération des familles rares
8. Limites et perspectives
    - 8.1 Limites actuelles
    - 8.2 Pistes d'amélioration
9. Conclusion
10. Bibliographie

---

## 1. Introduction

### 1.1 Contexte

Un système de détection d'intrusion réseau (NIDS, pour *Network Intrusion Detection System*) surveille le trafic d'un réseau et signale les flux qui ressemblent à une attaque. Les NIDS à signatures reconnaissent bien les attaques déjà cataloguées, mais ils laissent passer les variantes modifiées et les attaques inédites. L'apprentissage automatique propose une autre approche : un modèle apprend, à partir de flux étiquetés, ce qui distingue le trafic normal du trafic malveillant, puis il classe les nouveaux flux.

Choisir un algorithme ne suffit pas. Le même algorithme donne des résultats différents selon ses hyperparamètres (nombre d'arbres, profondeur, taux d'apprentissage, etc.), qui ne sont pas appris pendant l'entraînement et doivent être fixés avant. Les régler à la main prend du temps. Des méthodes de recherche automatique existent, avec des coûts de calcul très différents d'une méthode à l'autre [1].

Un NIDS doit en outre satisfaire trois exigences qui tirent dans des sens opposés : un rappel élevé, pour laisser passer peu d'attaques ; un faible taux de faux positifs, pour ne pas noyer les analystes d'un centre opérationnel de sécurité (SOC) sous de fausses alertes ; une latence d'inférence assez basse pour suivre le débit du réseau. Le cahier des charges du projet fixe ainsi cinq indicateurs : le rappel sur la classe Attaque, la précision, le F1-score comme métrique principale, la comparaison des trois méthodes d'optimisation par score et temps de recherche, et la reproductibilité par `random_state=42`.

### 1.2 Sujet et objectifs

Le sujet demande de développer un modèle d'apprentissage automatique avec des hyperparamètres optimaux, pour un problème de data mining dans un contexte applicatif au choix, en testant plusieurs méthodes d'optimisation. Nous avons retenu le contexte Sécurité : détection d'intrusions réseau sur NSL-KDD, en classification binaire. Le travail comprend les étapes suivantes :

1. charger le découpage officiel `KDDTrain+` / `KDDTest+` de NSL-KDD et construire la cible binaire Normal/Attaque ;
2. nettoyer les données et prétraiter dans un pipeline sans fuite d'information entre l'apprentissage et le test ;
3. évaluer quatre algorithmes avec leurs hyperparamètres par défaut (baseline) : régression logistique, arbre de décision, Random Forest et XGBoost ;
4. optimiser XGBoost avec trois méthodes : Grid Search, Random Search et optimisation bayésienne (Optuna, estimateur TPE) ;
5. comparer les sept expériences sur la même validation croisée stratifiée à 5 plis et retenir une configuration ;
6. évaluer cette configuration une seule fois sur le jeu de test isolé `KDDTest+` et mesurer la latence d'inférence ;
7. analyser les erreurs par famille d'attaque et distinguer les attaques déjà vues de celles absentes de l'entraînement.

### 1.3 Organisation du rapport

La section 2 résume les travaux sur lesquels nous nous appuyons. La section 3 décrit le jeu de données et son prétraitement, et la section 4 la méthodologie expérimentale. La section 5 présente la comparaison des sept expériences, puis la section 6 l'évaluation du modèle retenu sur `KDDTest+` et la comparaison des candidats sur ce même test. La section 7 détaille les expériences complémentaires menées pour traiter les limites de l'étude initiale, la section 8 regroupe les limites restantes et les pistes d'amélioration, et la section 9 conclut.

## 2. État de l'art

NSL-KDD est une version révisée du jeu KDD Cup 1999, proposée par Tavallaee et al. [2]. Les auteurs ont montré que KDD'99 contenait de nombreux enregistrements redondants, qui biaisaient l'évaluation des détecteurs : un modèle pouvait obtenir un très bon score en mémorisant des flux répétés. NSL-KDD supprime ces redondances et fournit un découpage officiel `KDDTrain+` / `KDDTest+`. Les attaques y sont réparties en quatre familles : **DoS** (*Denial of Service*), **Probe** (scan et reconnaissance), **R2L** (*Remote to Local*) et **U2R** (*User to Root*). Le jeu de test contient volontairement des types d'attaque absents du train, ce qui en fait un banc d'essai plus réaliste pour la généralisation.

Pour les données tabulaires, le boosting de gradient fait partie des méthodes de référence. XGBoost [3] construit les arbres l'un après l'autre, ajoute des termes de régularisation à l'objectif et exploite efficacement les données creuses. Il est particulièrement adapté aux variables hétérogènes de NSL-KDD, qui mélangent volumes de données, compteurs de connexions et indicateurs binaires. Le Random Forest [8] combine de nombreux arbres décorrélés par tirage aléatoire (bagging) et moyenne leurs prédictions ; il constitue un ensemble robuste souvent utilisé comme référence sur les données tabulaires.

Côté optimisation, Yang et Shami [1] passent en revue les méthodes de recherche d'hyperparamètres : grille, recherche aléatoire, optimisation bayésienne et méthodes évolutionnaires. Bergstra et Bengio [4] ont montré qu'à budget égal la recherche aléatoire trouve souvent de meilleures configurations que la grille, parce que quelques hyperparamètres seulement pèsent vraiment sur le résultat. L'estimateur TPE (*Tree-structured Parzen Estimator*) [5] choisit les essais suivants d'après les résultats déjà obtenus ; il est disponible dans Optuna [6]. Notre étude réunit ces éléments dans un même protocole : mêmes données, même validation croisée et même métrique pour toutes les méthodes d'optimisation.

## 3. Jeu de données et prétraitement

### 3.1 Le jeu NSL-KDD

NSL-KDD décrit chaque connexion réseau par 41 variables : durée, protocole, service, drapeau TCP, volumes échangés, indicateurs de contenu, compteurs de connexions et statistiques sur l'hôte de destination. Trois variables sont catégorielles (`protocol_type`, `service`, `flag`) ; les autres sont numériques. Le fichier officiel ne possède pas d'en-tête et contient 43 colonnes : les 41 variables, puis `label` et `difficulty`.

**Précision sur le découpage utilisé :** nous conservons le découpage officiel fourni avec NSL-KDD. `KDDTrain+.txt` sert à l'apprentissage et à la validation croisée ; `KDDTest+.txt` reste totalement isolé jusqu'à l'évaluation finale. Aucun split aléatoire n'est refait, car il mélangerait des types d'attaque identiques entre train et test et produirait des scores artificiellement élevés.

**Tableau 1 : Caractéristiques du corpus**

| Élément | `KDDTrain+` | `KDDTest+` |
| :--- | :---: | :---: |
| Flux | 125 973 | 22 544 |
| Normal (0) | 67 343 | 9 711 |
| Attaque (1) | 58 630 | 12 833 |
| Part d'attaques | 46,54 % | 56,92 % |
| DoS | 45 927 | 7 458 |
| Probe | 11 656 | 2 421 |
| R2L | 995 | 2 887 |
| U2R | 52 | 67 |
| Types d'attaque distincts | 22 | 37 |

Le jeu de test contient **37 types d'attaque**, dont **17 absents de `KDDTrain+`** : `apache2`, `httptunnel`, `mailbomb`, `mscan`, `named`, `processtable`, `ps`, `saint`, `sendmail`, `snmpgetattack`, `snmpguess`, `sqlattack`, `udpstorm`, `worm`, `xlock`, `xsnoop` et `xterm`. Deux types du train (`spy`, `warezclient`) ne sont pas présents dans le test. Au total, le mapping couvre **39 types d'attaque**, regroupés en quatre familles.

<figure>
  <img src="../figures/figure1_dataset_overview.png" alt="Aperçu du jeu de données NSL-KDD">
  <figcaption>Figure 1 : Aperçu du jeu de données et des familles d'attaque (KDDTrain+ et KDDTest+)</figcaption>
</figure>

### 3.2 Nettoyage et découpage

Les 43 colonnes sont nommées explicitement. La colonne `difficulty` est supprimée, car elle ne doit pas être utilisée comme variable d'entrée. La variable `num_outbound_cmds` est constante (toujours égale à 0) dans les deux partitions : elle n'apporte aucune information et est retirée. Il reste **40 variables utiles** : 37 numériques et 3 catégorielles. L'audit de qualité ne relève aucune valeur manquante, aucune valeur infinie et aucun doublon exact dans l'une ou l'autre partition.

Comme les données sont séparées selon le découpage officiel, il n'y a ni rééchantillonnage de type SMOTE ni re-découpage : les classes sont déséquilibrées différemment dans les deux partitions (46,54 % d'attaques dans `KDDTrain+`, 56,92 % dans `KDDTest+`), et le test n'intervient ni dans le choix des variables, ni dans l'ajustement du scaler, ni dans la recherche d'hyperparamètres. Il sert une seule fois, à la fin (section 6).

### 3.3 Encodage, standardisation et sélection

Le tableau 2 donne la suite des opérations appliquées à l'intérieur d'un pipeline scikit-learn [7]. Chaque transformation est ajustée sur le jeu d'entraînement du pli courant, puis appliquée telle quelle aux données de validation ou de test ; le pipeline est réajusté à chaque pli de la validation croisée, ce qui évite toute fuite de données.

**Tableau 2 : Étapes du prétraitement**

| N° | Étape | Détail | Résultat |
| :---: | :--- | :--- | :---: |
| 1 | Suppression de la colonne constante | `num_outbound_cmds` toujours égale à 0 | 40 variables utiles |
| 2 | Encodage One-Hot | `OneHotEncoder(handle_unknown='ignore')` sur `protocol_type`, `service`, `flag` | 121 variables |
| 3 | Standardisation | `StandardScaler` sur les variables numériques, ajusté sur le train du pli | moyenne 0, variance 1 |
| 4 | Filtre de corrélation | Élimination des variables corrélées linéairement au-delà de 0,95 (calcul sur le train du pli) | 114 variables |
| 5 | Sélection par importance | Importance Random Forest seuil ≥ 1e-4 (calculée sur le train du pli) | **50 variables** |

Les variables conservées après sélection sont en grande partie des indicateurs de volume et de comportement de connexion : `src_bytes` et `dst_bytes` en tête, puis `flag_SF`, `dst_host_srv_count`, `dst_host_same_srv_rate`, `logged_in`, `same_srv_rate`, `count`, `dst_host_diff_srv_rate`, `diff_srv_rate`, `dst_host_same_src_port_rate`, ainsi que `protocol_type_icmp` et `service_http`. Cette importance Random Forest sert uniquement à filtrer les variables ; elle ne constitue pas une explication des décisions du modèle final.

## 4. Méthodologie expérimentale

### 4.1 Chaîne de traitement

Chaque expérience utilise le même pipeline de prétraitement, la même validation croisée et la même métrique d'optimisation et d'évaluation, ce qui permet de comparer directement les sept configurations : quatre baselines et trois optimisations de XGBoost. La figure 2 donne un aperçu comparatif de leurs F1 moyens.

<figure>
  <img src="../figures/figure2_f1_scores.png" alt="Comparaison des F1 scores des sept expériences">
  <figcaption>Figure 2 : F1-score moyen des sept expériences en validation croisée à 5 plis (les barres d'erreur représentent l'écart-type entre plis ; les méthodes baseline sont en bleu)</figcaption>
</figure>

### 4.2 Protocole d'évaluation

Toutes les expériences utilisent la même validation croisée stratifiée à 5 plis (`StratifiedKFold`, `k = 5`, `shuffle=True`, `random_state=42`) sur les 125 973 flux de `KDDTrain+`. Les métriques du tableau 3 sont calculées avec la classe Attaque comme classe positive. Nous optimisons le F1-score, parce qu'un NIDS doit à la fois détecter les attaques (rappel) et limiter les fausses alertes (précision). Le temps indiqué pour une expérience est la durée totale de la recherche ou de l'évaluation en validation croisée, validation croisée comprise, mesurée sur notre machine. La graine `random_state=42` est fixée pour tous les modèles, les découpages et les méthodes aléatoires.

**Tableau 3 : Métriques utilisées**

| Métrique | Définition | Lecture en détection d'intrusions |
| :--- | :--- | :--- |
| Accuracy | (TP + TN) / total | part des flux correctement classés |
| Précision | TP / (TP + FP) | part des alertes qui sont de vraies attaques |
| Rappel | TP / (TP + FN) | part des attaques détectées |
| F1-score | 2 · P · R / (P + R) | compromis entre précision et rappel |
| Taux de faux positifs (FPR) | FP / (FP + TN) | part du trafic normal signalée à tort |
| Taux de faux négatifs (FNR) | FN / (FN + TP) | part des attaques manquées |
| ROC-AUC | aire sous la courbe ROC | capacité à séparer les deux classes, quel que soit le seuil |

Pour les deux méthodes de recherche aléatoire et bayésienne, le meilleur jeu d'hyperparamètres est choisi pendant la recherche, puis **réévalué de façon standardisée** avec le même `cross_validate` à 5 plis que les baselines. Les scores du tableau 6 sont donc tous obtenus dans les mêmes conditions, ce qui explique de légers écarts entre le meilleur score affiché pendant une recherche et le score final du tableau.

### 4.3 Algorithmes de base

Quatre algorithmes de familles différentes servent de point de départ, avec leurs hyperparamètres par défaut (tableau 4). Les implémentations viennent de scikit-learn [7], sauf XGBoost [3].

**Tableau 4 : Algorithmes de la baseline**

| Algorithme | Famille | Configuration par défaut |
| :--- | :--- | :--- |
| Régression logistique | modèle linéaire | `max_iter=1000` |
| Arbre de décision | arbre seul (CART) | `criterion='gini'` |
| Random Forest | ensemble par bagging [8] | `n_estimators=100` |
| XGBoost | boosting de gradient [3] | `n_estimators=100`, `max_depth=6` |

### 4.4 Méthodes d'optimisation

XGBoost est le seul algorithme optimisé : il obtient le meilleur F1 en baseline (0,9989) et offre le meilleur compromis entre qualité et coût de calcul, ce qui permet de consacrer le budget expérimental à la comparaison des méthodes d'optimisation. Chaque méthode maximise le F1 moyen de la validation croisée à 5 plis (tableau 5).

**Tableau 5 : Méthodes d'optimisation et budgets**

| Méthode | Budget | Espace de recherche |
| :--- | :---: | :--- |
| Grid Search (`GridSearchCV`) | 18 combinaisons | `n_estimators` ∈ {100, 200, 300}, `max_depth` ∈ {4, 6, 8}, `learning_rate` ∈ {0,05 ; 0,1} |
| Random Search (`RandomizedSearchCV`) | 20 tirages | 8 hyperparamètres : `n_estimators` ∈ [100, 300], `max_depth` ∈ [3, 10], `learning_rate` ∈ [0,03 ; 0,15] (log), `subsample` ∈ [0,7 ; 1,0], `colsample_bytree` ∈ [0,7 ; 1,0], `min_child_weight` ∈ [1, 6], `reg_alpha` et `reg_lambda` ∈ [1e-3 ; 5] (log) |
| Optuna (échantillonneur TPE) | 20 essais | Même espace à 8 hyperparamètres que Random Search, avec `TPESampler(seed=42)` |

Les budgets sont proches (18 évaluations pour Grid Search, 20 pour Random Search et Optuna) et chaque évaluation correspond à une validation croisée complète à 5 plis. Pour XGBoost, les paramètres fixes non optimisés sont `random_state=42`, `n_jobs=1`, `eval_metric='logloss'` et `verbosity=0`. L'optimisation est réalisée sans réentraînement final (`refit=False`), le modèle champion étant reconstruit et entraîné sur tout `KDDTrain+` après le choix (section 6).

## 5. Résultats de la comparaison

### 5.1 Baseline

Les performances de la baseline en validation croisée s'échelonnent de 0,9681 pour la régression logistique à 0,9989 pour XGBoost (tableau 6). Le F1 progresse du modèle linéaire (0,9681) à l'arbre de décision (0,9980), puis aux ensembles Random Forest (0,9988) et XGBoost (0,9989). L'écart entre les trois méthodes à base d'arbres est très faible, ce qui indique que le problème est déjà presque parfaitement appris sur `KDDTrain+` : les familles d'attaque du train sont séparables par des frontières non linéaires simples.

**Tableau 6 : Résultats des sept expériences (validation croisée à 5 plis sur `KDDTrain+`, classés par F1)**

| N° | Modèle | Méthode | Hyperparamètres retenus | Acc. | Préc. | Rappel | F1 (moy. ± écart-type) | ROC-AUC | Temps (s) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | XGBoost | Grid Search | `n_est=300, depth=6, lr=0,1` | 0,9991 | 0,9993 | 0,9988 | **0,9990 ± 0,0002** | 0,99999 | 337,15 |
| 2 | XGBoost | Optuna (TPE) | `n_est=113, depth=10, lr=0,1419, sub=0,9425, col=0,7914` | 0,9991 | 0,9993 | 0,9987 | 0,9990 ± 0,0002 | 0,99999 | 397,56 |
| 3 | XGBoost | Baseline (défaut) | `n_est=100, depth=6` | 0,9990 | 0,9991 | 0,9987 | 0,9989 ± 0,0002 | 0,99998 | 18,05 |
| 4 | XGBoost | Random Search | `n_est=215, depth=8, lr=0,0433, sub=0,7494, col=0,733` | 0,9990 | 0,9992 | 0,9986 | 0,9989 ± 0,0002 | 0,99999 | 373,70 |
| 5 | Random Forest | Baseline (défaut) | `n_est=100` | 0,9989 | 0,9993 | 0,9982 | 0,9988 ± 0,0002 | 0,99999 | 28,10 |
| 6 | Arbre de décision | Baseline (défaut) | `criterion=gini` | 0,9982 | 0,9981 | 0,9980 | 0,9980 ± 0,0003 | 0,99820 | 22,52 |
| 7 | Régression logistique | Baseline (défaut) | `max_iter=1000` | 0,9705 | 0,9757 | 0,9605 | 0,9681 ± 0,0015 | 0,99591 | 19,49 |

`n_est = n_estimators` ; `depth = max_depth` ; `lr = learning_rate` ; `sub = subsample` ; `col = colsample_bytree` ; pour Optuna, `min_child_weight=1`, `reg_alpha=0,3396` et `reg_lambda=0,04247` sont aussi retenus. Temps mesurés sur notre machine, validation croisée comprise.

### 5.2 Effet de l'optimisation

Pour XGBoost, les trois méthodes d'optimisation améliorent la baseline en validation croisée, mais de façon infime. Le F1 passe de 0,9989 avec les paramètres par défaut à 0,9990 avec Grid Search, soit un gain de **0,0001** (0,01 point), et à 0,9990 avec Optuna (+0,00009). Random Search donne 0,9989, pratiquement identique au baseline (-0,00001). Surtout, ces écarts sont **inférieurs à l'écart-type entre plis** (environ 0,0002) : les quatre variantes XGBoost (baseline, Grid, Random, Optuna) sont statistiquement indiscernables sur cette validation croisée.

La figure 3 montre la progression d'Optuna lors de ses 20 essais. Le premier essai atteint déjà un F1 de 0,9990, niveau qui ne sera jamais dépassé ; les essais suivants oscillent entre 0,9954 et 0,9990, avec un meilleur score cumulé atteint aux essais 1, 5, 12 et 18. La recherche bayésienne n'améliore donc pas sensiblement la configuration initiale, ce qui confirme que le score est saturé près de 1 sur ce jeu d'entraînement.

<figure>
  <img src="../figures/figure3_optuna_progression.png" alt="Progression d'Optuna sur ses 20 essais">
  <figcaption>Figure 3 : Progression d'Optuna sur ses 20 essais (F1 moyen en validation croisée à 5 plis)</figcaption>
</figure>

### 5.3 Coût de calcul

Le temps de recherche varie beaucoup plus que le F1 (figure 4). XGBoost avec ses paramètres par défaut demande 18,05 s pour une évaluation en validation croisée. Les trois recherches demandent 337,15 s (Grid Search), 373,70 s (Random Search) et 397,56 s (Optuna), soit respectivement environ **18,7 fois, 20,7 fois et 22,0 fois** le coût du baseline, pour un gain de F1 inférieur à 0,0001 en validation croisée. Rapporté au nombre de configurations évaluées, le coût est comparable entre méthodes : 18,7 s par combinaison pour Grid Search, 18,7 s par tirage pour Random Search et 19,9 s par essai pour Optuna. Le coût total dépend donc surtout du nombre de configurations évaluées, et non de la méthode de recherche elle-même ; Optuna est ici la méthode la plus coûteuse en temps total.

<figure>
  <img src="../figures/figure4_search_time_vs_f1.png" alt="Temps de recherche et F1-score moyen">
  <figcaption>Figure 4 : Temps de recherche et F1-score moyen (échelle logarithmique en abscisse)</figcaption>
</figure>

### 5.4 Choix du modèle

Nous retenons XGBoost optimisé par **Grid Search** comme champion de la validation croisée : il possède le meilleur F1 moyen (0,9990) et la meilleure accuracy (0,9991) de l'étude. La configuration retenue est `n_estimators=300`, `max_depth=6` et `learning_rate=0.1`. Ce choix repose uniquement sur la validation croisée de `KDDTrain+`, pas sur le jeu de test. Il faut toutefois souligner que son avance sur Optuna (+0,00003) et sur le baseline XGBoost (+0,0001) est inférieure à l'écart-type entre plis : elle n'est pas significative. Optuna aurait été un choix tout aussi défendable sur le plan statistique.

## 6. Évaluation du modèle retenu sur `KDDTest+`

### 6.1 Performances sur le jeu de test

Le modèle retenu est réentraîné sur les 125 973 flux de `KDDTrain+` (11,52 s), puis évalué une seule fois sur les 22 544 flux de `KDDTest+` (tableau 7).

**Tableau 7 : Résultats du champion (XGBoost — Grid Search) sur le jeu de test**

| Métrique | Valeur sur le test | Valeur en validation croisée |
| :--- | :---: | :---: |
| Accuracy | 80,10 % | 99,91 % |
| Précision (classe Attaque) | 96,87 % | 99,93 % |
| Rappel (classe Attaque) | 67,21 % | 99,88 % |
| F1-score (classe Attaque) | 79,36 % (0,7936) | 99,90 % (0,9990) |
| ROC-AUC | 0,9665 | 0,99999 |
| Taux de faux positifs (FPR) | 2,87 % | non calculé |
| Taux de faux négatifs (FNR) | 32,79 % | non calculé |
| Macro : précision / rappel / F1 | 0,8301 / 0,8217 / 0,8007 | non calculé |
| Pondérée : précision / rappel / F1 | 0,8493 / 0,8010 / 0,7997 | non calculé |

L'écart entre la validation croisée et le test est très important : le F1 passe de 0,9990 à 0,7936 et le rappel de 99,88 % à 67,21 %. Le modèle ne souffre pas d'un simple surapprentissage au sens classique, puisque l'accuracy reste élevée (80,10 %) et la précision très bonne (96,87 %) ; le problème est un **décalage de distribution** : `KDDTest+` contient des types d'attaque que le modèle n'a jamais vus pendant l'entraînement, ce que la validation croisée aléatoire sur `KDDTrain+` ne peut pas simuler.

### 6.2 Comparaison des candidats sur le test

Bien que le choix du champion ait été effectué uniquement sur la validation croisée, nous avons évalué les sept configurations une seule fois sur `KDDTest+` à la fin de l'étude, afin de comparer leur généralisation et de vérifier le critère du cahier des charges (« modèle optimisé > baseline sur le test »). Le tableau 8 classe les candidats par F1 sur le test.

**Tableau 8 : Comparaison des sept configurations sur `KDDTest+` (triées par F1 test)**

| Modèle | Méthode | F1 CV | F1 test | Rappel test | Précision test | ROC-AUC test |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost | Baseline (défaut) | 0,9989 | **0,8051** | 0,6884 | 0,9695 | 0,9669 |
| Arbre de décision | Baseline (défaut) | 0,9980 | 0,7943 | 0,6779 | 0,9591 | 0,8199 |
| XGBoost | Grid Search (champion CV) | 0,9990 | 0,7936 | 0,6721 | 0,9687 | 0,9665 |
| XGBoost | Optuna (TPE) | 0,9990 | 0,7888 | 0,6652 | 0,9690 | 0,9699 |
| XGBoost | Random Search | 0,9989 | 0,7885 | 0,6647 | 0,9691 | 0,9729 |
| Random Forest | Baseline (défaut) | 0,9988 | 0,7725 | 0,6423 | 0,9687 | 0,9587 |
| Régression logistique | Baseline (défaut) | 0,9681 | 0,7633 | 0,6526 | 0,9193 | 0,8649 |

Ce classement contredit celui de la validation croisée. Le meilleur modèle au test est **XGBoost avec ses paramètres par défaut** (F1 0,8051), devant l'arbre de décision (0,7943) et le champion Grid Search (0,7936). Les trois configurations optimisées de XGBoost (Grid, Optuna, Random) obtiennent toutes un F1 test inférieur au baseline XGBoost, avec un écart d'environ 1,15 point pour Grid Search. **Le critère « modèle optimisé > baseline sur le test » n'est donc pas atteint.** L'optimisation, qui gagne moins de 0,01 point en CV pour un coût multiplié par 18 à 22, ne se traduit pas par un gain de généralisation ; elle semble même légèrement dégrader le rappel au test (68,84 % pour le baseline contre 66,47 à 67,21 % pour les variantes optimisées) sans améliorer la précision.

### 6.3 Matrice de confusion et courbe ROC

Sur les 9 711 flux normaux de `KDDTest+`, 9 432 sont correctement classés et 279 déclenchent une fausse alerte, soit un FPR de 2,87 %. Sur les 12 833 attaques, 8 625 sont détectées et 4 208 sont manquées, soit un taux de faux négatifs de 32,79 %. Pour un analyste sécurité, le volume de fausses alertes reste modéré (279 sur 22 544 flux), mais le nombre d'attaques manquées est élevé : près d'une attaque sur trois n'est pas signalée. Le seuil de décision par défaut privilégie donc la précision au détriment du rappel.

<figure>
  <img src="../figures/figure5_confusion_matrix.png" alt="Matrice de confusion sur KDDTest+">
  <figcaption>Figure 5 : Matrice de confusion du champion sur `KDDTest+` (effectifs à gauche, taux par classe réelle à droite)</figcaption>
</figure>

La courbe ROC du champion atteint une aire de 0,9665 (figure 6). Le modèle conserve donc une bonne capacité de séparation globale entre les deux classes, même si le point de fonctionnement au seuil par défaut donne un rappel de seulement 67,21 %. L'écart entre un ROC-AUC élevé (0,9665) et un rappel plus faible montre que le problème vient en partie du seuil de décision et de la calibration des probabilités sur un jeu contenant des attaques nouvelles. Déplacer le seuil vers le bas augmenterait le rappel, au prix d'un plus grand nombre de fausses alertes.

<figure>
  <img src="../figures/figure6_roc_curve.png" alt="Courbe ROC sur KDDTest+">
  <figcaption>Figure 6 : Courbe ROC du modèle retenu sur `KDDTest+` (AUC = 0,9665)</figcaption>
</figure>

### 6.4 Détection par famille et par statut de l'attaque

Le tableau 9 et la figure 7 détaillent les performances du champion par famille d'attaque. La spécificité sur le trafic normal est de 97,13 %. Le modèle détecte bien les attaques majoritaires : 88,25 % des DoS et 76,58 % des Probe. En revanche, il échoue presque complètement sur les familles minoritaires : **6,10 % de détection pour R2L** et **19,40 % pour U2R**. Ces deux familles ne représentent respectivement que 995 et 52 flux dans `KDDTrain+`, contre 45 927 DoS et 11 656 Probe : le déséquilibre des classes dans l'entraînement pèse directement sur la détection.

**Tableau 9 : Performance du champion par famille sur `KDDTest+`**

| Catégorie | Flux dans le test | Détectés / corrects | Taux | Métrique |
| :--- | :---: | :---: | :---: | :--- |
| Normal | 9 711 | 9 432 | 97,13 % | Taux de classification correcte (spécificité) |
| DoS | 7 458 | 6 582 | 88,25 % | Taux de détection (rappel) |
| Probe | 2 421 | 1 854 | 76,58 % | Taux de détection (rappel) |
| R2L | 2 887 | 176 | 6,10 % | Taux de détection (rappel) |
| U2R | 67 | 13 | 19,40 % | Taux de détection (rappel) |

<figure>
  <img src="../figures/figure8_detection_by_category.png" alt="Taux de détection par famille sur KDDTest+">
  <figcaption>Figure 7 : Taux de détection par famille d'attaque sur `KDDTest+`</figcaption>
</figure>

Le tableau 10 distingue les attaques déjà vues dans `KDDTrain+` (9 083 flux, 70,8 % des attaques du test) de celles qui sont absentes du train (3 750 flux, 29,2 % des attaques, réparties sur 17 types). Le rappel passe de **77,30 %** sur les attaques vues à **42,77 %** sur les attaques nouvelles (figure 8). Le détail par famille et par statut (tableau 11) montre que cette chute concerne surtout DoS (99,97 % sur les vues contre 49,10 % sur les nouvelles) et Probe (100 % contre 56,88 %), tandis que R2L reste très faible dans les deux cas (7,69 % et 1,02 %). Ce résultat est la principale explication de l'écart entre les 0,9990 de la validation croisée et les 0,7936 du test.

**Tableau 10 : Détection des attaques vues et des attaques nouvelles**

| Statut | Flux dans le test | Détectées | Taux de détection |
| :--- | :---: | :---: | :---: |
| Attaques vues au train | 9 083 | 7 021 | 77,30 % |
| Attaques nouvelles (absentes du train) | 3 750 | 1 604 | 42,77 % |

<figure>
  <img src="../figures/figure9_seen_vs_novel.png" alt="Généralisation aux attaques nouvelles">
  <figcaption>Figure 8 : Taux de détection des attaques vues au train et des attaques nouvelles sur `KDDTest+`</figcaption>
</figure>

**Tableau 11 : Détail par famille et par statut de l'attaque**

| Catégorie | Statut | Flux | Détectées | Taux de détection |
| :--- | :--- | :---: | :---: | :---: |
| DoS | Vue | 5 741 | 5 739 | 99,97 % |
| DoS | Nouvelle | 1 717 | 843 | 49,10 % |
| Probe | Vue | 1 106 | 1 106 | 100,00 % |
| Probe | Nouvelle | 1 315 | 748 | 56,88 % |
| R2L | Vue | 2 199 | 169 | 7,69 % |
| R2L | Nouvelle | 688 | 7 | 1,02 % |
| U2R | Vue | 37 | 7 | 18,92 % |
| U2R | Nouvelle | 30 | 6 | 20,00 % |

### 6.5 Latence d'inférence

La prédiction des 22 544 flux de `KDDTest+` avec le pipeline complet (prétraitement et modèle) prend en médiane 12,66 µs par flux, soit environ 79 000 flux par seconde sur un processeur standard. Cette mesure inclut l'encodage, la standardisation, la sélection et la prédiction, mais pas la capture du trafic ni le calcul des attributs de flux. L'entraînement final sur tout `KDDTrain+` prend 11,52 s. Le modèle est sauvegardé dans `models/ids_nslkdd_champion.joblib` pour être rechargé par le notebook de démonstration.

## 7. Améliorations expérimentales

Les limites de l'étude initiale ont fait l'objet d'expériences complémentaires regroupées dans `scripts/ameliorations.py` et enregistrées dans `results/`. Les modèles réentraînés utilisent l'environnement Python courant, dont les versions de scikit-learn et de XGBoost diffèrent légèrement de celles du notebook 02 : les valeurs de référence de cette section sont donc recalculées dans le même environnement, ce qui peut produire de légers écarts de quelques millièmes avec les tableaux 6 et 8 sans modifier les conclusions. Pour l'ajustement du seuil, l'évaluation sur `KDDTest+` utilise le modèle champion sauvegardé par le notebook 02 (`models/ids_nslkdd_champion.joblib`).

### 7.1 Validation croisée groupée par type d'attaque

Pour mesurer la capacité du modèle à détecter des attaques inédites, nous avons remplacé la validation croisée stratifiée standard par une validation croisée groupée (`StratifiedGroupKFold`, 5 plis, `random_state=42`). Les groupes sont les types d'attaque : un même type d'attaque n'apparaît jamais à la fois dans l'apprentissage et dans la validation d'un pli ; les flux normaux sont répartis en cinq groupes pour garder des plis équilibrés. Les sept configurations sont réévaluées avec ce protocole (tableau 12 et figure 9). Le F1 groupé présenté est calculé sur l'ensemble des prédictions hors-pli, ce qui évite de moyenner des plis de tailles très différentes ; l'écart-type entre plis est élevé (environ 0,16 à 0,18 pour les modèles à base d'arbres) en raison de la répartition inégale des types d'attaque.

**Tableau 12 : Validation croisée standard et validation croisée groupée par type d'attaque**

| Modèle | Méthode | F1 CV standard | F1 groupé (OOF) | Rappel groupé | Précision groupée | ROC-AUC groupé |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| XGBoost | Optuna (TPE) | 0,9990 | **0,9177** | 0,8483 | 0,9994 | 0,9962 |
| XGBoost | Random Search | 0,9989 | 0,9122 | 0,8391 | 0,9993 | 0,9964 |
| XGBoost | Baseline (défaut) | 0,9989 | 0,8740 | 0,7766 | 0,9993 | 0,9944 |
| Régression logistique | Baseline (défaut) | 0,9681 | 0,8410 | 0,7406 | 0,9729 | 0,9516 |
| XGBoost | Grid Search (champion CV) | 0,9990 | 0,8166 | 0,6904 | 0,9992 | 0,9935 |
| Random Forest | Baseline (défaut) | 0,9988 | 0,6960 | 0,5340 | 0,9990 | 0,9931 |
| Arbre de décision | Baseline (défaut) | 0,9980 | 0,4674 | 0,3055 | 0,9946 | 0,6524 |

La chute est nette par rapport à la validation croisée standard : le F1 passe de 0,999 à 0,817 pour le champion Grid Search, de 0,999 à 0,874 pour le baseline XGBoost, et de 0,998 à 0,467 pour l'arbre de décision. Le classement change également : les configurations XGBoost optimisées par Optuna et Random Search résistent le mieux (F1 groupé de 0,918 et 0,912), devant le baseline XGBoost (0,874), tandis que le champion de la validation croisée standard (Grid Search) tombe à 0,817. Pour le champion, le détail par famille hors-pli (`results/grouped_cv_by_category.csv`) donne une spécificité de 99,95 % sur Normal, un rappel de 65,14 % sur DoS, 90,29 % sur Probe, 2,91 % sur R2L et 21,15 % sur U2R. La validation groupée confirme donc que la validation croisée standard surestime fortement la généralisation et que le choix du modèle dépend du protocole de validation retenu.

<figure>
  <img src="../figures/figure10_grouped_cv.png" alt="Validation standard et validation groupée par type d'attaque">
  <figcaption>Figure 9 : F1-score en validation croisée standard et en validation croisée groupée par type d'attaque</figcaption>
</figure>

### 7.2 Validation croisée répétée et tests de Wilcoxon

Pour vérifier si les écarts entre configurations sont robustes, les sept expériences ont été réévaluées sur une validation croisée répétée `RepeatedStratifiedKFold` (2 répétitions × 5 plis, `random_state=42`), soit 10 scores F1 par configuration obtenus sur exactement les mêmes plis. Pour chaque configuration, un test de Wilcoxon apparié bilatéral compare ses 10 scores à ceux du champion Grid Search et à ceux du baseline XGBoost (tableau 13).

**Tableau 13 : Validation croisée répétée 2×5 plis et tests de Wilcoxon appariés**

| Modèle | Méthode | F1 (moy. ± écart-type) | p vs champion Grid | p vs baseline XGBoost |
| :--- | :--- | :---: | :---: | :---: |
| XGBoost | Optuna (TPE) | 0,9990 ± 0,0001 | 0,846 (n.s.) | 0,160 (n.s.) |
| XGBoost | Grid Search (champion CV) | 0,9990 ± 0,0002 | — | 0,129 (n.s.) |
| XGBoost | Baseline (défaut) | 0,9990 ± 0,0002 | 0,129 (n.s.) | — |
| XGBoost | Random Search | 0,9989 ± 0,0002 | 0,0195 (sig.) | 0,131 (n.s.) |
| Random Forest | Baseline (défaut) | 0,9988 ± 0,0002 | 0,0059 (sig.) | 0,0098 (sig.) |
| Arbre de décision | Baseline (défaut) | 0,9981 ± 0,0003 | 0,0020 (sig.) | 0,0020 (sig.) |
| Régression logistique | Baseline (défaut) | 0,9680 ± 0,0014 | 0,0020 (sig.) | 0,0020 (sig.) |

n.s. : non significatif au seuil de 0,05 ; sig. : significatif. Test bilatéral, sans correction pour comparaisons multiples.

Les quatre variantes XGBoost (Grid, Optuna, baseline, Random) sont statistiquement indiscernables : aucune différence significative n'est observée entre Grid, Optuna et le baseline (p = 0,846 et p = 0,129). Random Search est significativement inférieur au champion (p = 0,0195), mais l'écart de F1 moyen est de seulement 0,0001, ce qui n'a pas de portée pratique ; de plus, sans correction pour comparaisons multiples (seuil de Bonferroni 0,05/7 ≈ 0,007), cette différence ne resterait pas significative. Les modèles plus faibles (Random Forest, arbre, régression logistique) restent nettement en dessous. Ce protocole confirme donc que l'optimisation de XGBoost n'apporte pas de gain statistique décisif sur `KDDTrain+`.

### 7.3 Ajustement du seuil de décision

Le seuil par défaut de 0,50 donne un rappel de 67,21 % sur `KDDTest+`, alors que le ROC-AUC de 0,9665 indique que le modèle classe globalement bien les flux. Pour exploiter cette marge, nous avons calculé des probabilités hors-pli sur `KDDTrain+` (validation croisée à 5 plis) et recherché plusieurs seuils sur une grille de 0,01 à 0,95 : le seuil qui maximise le F1 hors-pli, celui qui maximise le F2 (qui donne plus de poids au rappel), et le seuil le plus bas respectant un FPR hors-pli inférieur ou égal à 5 %. Ces seuils sont ensuite appliqués une seule fois au modèle champion sauvegardé sur `KDDTest+` (tableau 14).

**Tableau 14 : Effet de l'ajustement du seuil de décision sur `KDDTest+` (champion Grid Search)**

| Critère de choix du seuil | Seuil | Accuracy | Précision | Rappel | F1 | FPR | FNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Seuil par défaut | 0,50 | 80,10 % | 96,87 % | 67,21 % | 0,7936 | 2,87 % | 32,79 % |
| F1 maximal hors-pli | 0,30 | 80,82 % | 96,86 % | 68,52 % | 0,8026 | 2,93 % | 31,48 % |
| F2 maximal hors-pli (rappel) | 0,17 | 82,23 % | 96,89 % | 71,07 % | 0,8200 | 3,02 % | 28,93 % |
| FPR ≤ 5 % hors-pli | 0,01 | **87,11 %** | 96,61 % | **80,18 %** | **0,8763** | 3,72 % | **19,82 %** |

L'abaissement du seuil améliore nettement le rappel sans dégrader la précision : avec un seuil de 0,01, le rappel passe de 67,21 % à 80,18 % (+12,97 points), le F1 de 0,7936 à 0,8763 (+8,27 points), le FNR de 32,79 % à 19,82 % et le FPR reste contenu à 3,72 % (361 faux positifs sur 9 711 flux normaux). Le modèle dépasse alors largement le baseline XGBoost (F1 de 0,8051) et toutes les configurations initiales. Le même réglage appliqué au baseline XGBoost (réentraîné) donne un F1 de 0,8690 et un rappel de 78,94 % pour un FPR de 3,64 %, ce qui montre que le gain vient principalement du choix du seuil et n'est pas propre au champion. Le seuil hors-pli très bas (0,01) traduit toutefois une calibration optimiste des probabilités sur `KDDTrain+` : le FPR hors-pli reste inférieur à 1 % alors qu'il atteint 3,72 % sur le test, ce qui impose de recalibrer le seuil sur des données représentatives avant une mise en production.

### 7.4 Pondération des familles rares

Pour améliorer la détection des familles minoritaires, nous avons réentraîné les modèles XGBoost avec des poids par échantillon calculés uniquement à partir des effectifs de `KDDTrain+` : `w = 1 + log(1 + N_max / N_catégorie)`, où `N_max` est l'effectif de la famille d'attaque majoritaire (DoS, 45 927 flux). Les poids obtenus sont 1,00 pour Normal, 1,69 pour DoS, 2,60 pour Probe, 4,85 pour R2L et 7,79 pour U2R. Le tableau 15 compare les modèles sans et avec pondération sur `KDDTest+` (même environnement d'exécution pour les quatre lignes).

**Tableau 15 : Effet de la pondération des familles rares sur `KDDTest+`**

| Modèle | Pondération | F1 | Rappel | Rappel DoS | Rappel Probe | Rappel R2L | Rappel U2R |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost Baseline | Aucune | 0,7822 | 65,60 % | 86,56 % | 72,49 % | 6,82 % | 16,42 % |
| XGBoost Baseline | Familles rares pondérées | 0,8072 | 69,18 % | 88,35 % | 79,43 % | 12,02 % | 28,36 % |
| XGBoost Grid Search | Aucune | 0,7870 | 66,28 % | 87,61 % | 73,11 % | 6,51 % | 20,90 % |
| XGBoost Grid Search | Familles rares pondérées | **0,8144** | **70,22 %** | 89,93 % | 85,17 % | 7,86 % | 22,39 % |

La pondération améliore les deux modèles : pour le baseline, le F1 gagne 2,50 points (0,7822 → 0,8072), le rappel 3,58 points et le rappel R2L passe de 6,82 % à 12,02 % et celui des U2R de 16,42 % à 28,36 %. Pour Grid Search, le F1 gagne 2,74 points (0,7870 → 0,8144), le rappel 3,94 points et le rappel Probe de 73,11 % à 85,17 %, mais le rappel R2L ne progresse que de 6,51 % à 7,86 %. La précision reste stable autour de 96,9 % dans les quatre cas. Le déséquilibre des familles est donc bien un levier important, même si R2L reste très difficile à détecter avec seulement 995 exemples d'entraînement.

## 8. Limites et perspectives

### 8.1 Limites actuelles

- **Décalage de distribution et validation croisée optimiste.** La validation croisée aléatoire sur `KDDTrain+` mélange des flux des mêmes types d'attaque entre les plis et atteint un score saturé (F1 ≈ 0,999). La validation groupée par type d'attaque (section 7.1) le confirme : le F1 hors-pli tombe à 0,8166 pour le champion Grid Search, 0,8740 pour le baseline XGBoost et entre 0,467 et 0,918 selon le modèle. Le test officiel, qui contient 17 types d'attaque absents du train, fait chuter le rappel du champion à 67,21 % et son F1 à 0,7936 au seuil par défaut.
- **L'optimisation n'améliore pas le test.** Le critère « modèle optimisé > baseline sur le test » du cahier des charges n'est pas atteint au seuil par défaut : le baseline XGBoost obtient F1 = 0,8051 contre 0,7936 pour le champion Grid Search, et les trois variantes optimisées sont derrière le baseline. La validation croisée répétée 2×5 plis confirme que Grid, Optuna et le baseline ne diffèrent pas significativement (p = 0,846 et p = 0,129). L'amélioration du test vient du seuil de décision (F1 0,8763) et de la pondération (F1 0,8144), pas du réglage des hyperparamètres seul.
- **Familles rares encore insuffisamment détectées.** Le rappel initial est de 6,10 % pour R2L et 19,40 % pour U2R. La pondération des familles améliore ces taux (jusqu'à 12,02 % pour R2L et 28,36 % pour U2R pour le baseline), et l'abaissement du seuil porte le rappel global à 80,18 %, mais R2L reste très faible et le FNR demeure à 19,82 % au meilleur réglage.
- **Protocole expérimental encore perfectible.** Les budgets initiaux ne sont pas strictement égaux (18 combinaisons pour Grid Search, 20 tirages ou essais pour Random Search et Optuna), la recherche principale utilise une seule graine, la validation répétée ne comporte que deux répétitions et les tests de Wilcoxon ne sont pas corrigés pour les comparaisons multiples. La validation groupée donne des plis très déséquilibrés (écart-type du F1 supérieur à 0,16) et le seuil calibré sur les probabilités hors-pli de `KDDTrain+` se transfère avec un FPR plus élevé sur `KDDTest+` (3,72 % contre moins de 1 % hors-pli), ce qui révèle un décalage de calibration. Enfin, la sélection des variables et le réglage des hyperparamètres utilisent le même jeu d'entraînement que la validation croisée ; le jeu de test isolé n'est pas concerné.
- **Périmètre de l'étude.** La classification est binaire uniquement, le jeu NSL-KDD est ancien et dérivé de trafic généré en laboratoire, et la latence mesurée ne couvre pas la capture ni l'extraction des attributs de flux en conditions réelles.

### 8.2 Pistes d'amélioration

1. **Protocole statistique renforcé** : budgets strictement égaux entre méthodes, plusieurs graines, validation croisée répétée et imbriquée (nested CV), correction pour comparaisons multiples et comparaison des prédictions sur des plis identiques.
2. **Traitement du déséquilibre et calibration** : perte focalisée, rééchantillonnage ou modèle hiérarchique (détection binaire puis identification de la famille) pour R2L et U2R, et calibration des probabilités (Platt, isotonique) pour rendre le seuil de décision transférable d'un jeu à l'autre.
3. **Extension à la détection d'anomalies** : associer au classifieur supervisé un détecteur non supervisé (autoencodeur, Isolation Forest) pour repérer les comportements jamais vus et les 17 types d'attaque absents de l'entraînement.
4. **Généralisation à d'autres jeux** : tester la chaîne complète sur des jeux plus récents (par exemple UNSW-NB15 ou CIC-IDS2017) et envisager une classification multi-classe des familles d'attaque.

## 9. Conclusion

Nous avons construit un pipeline complet de détection d'intrusions sur NSL-KDD, de la préparation des données à l'évaluation finale et à l'analyse des erreurs. L'étude compare sept expériences sur la même validation croisée stratifiée à 5 plis : quatre baselines et trois méthodes d'optimisation appliquées à XGBoost (Grid Search, Random Search, Optuna/TPE). En validation croisée, XGBoost optimisé par Grid Search arrive en tête avec un F1 de 0,9990 ± 0,0002, à égalité pratique avec Optuna et le baseline XGBoost (0,9989) : l'écart est inférieur à l'écart-type et n'est pas significatif, pour un temps de recherche 18 à 22 fois plus long.

Sur le jeu de test officiel `KDDTest+`, le champion obtient 80,10 % d'accuracy, un rappel de 67,21 %, une précision de 96,87 %, un F1 de 0,7936 et un ROC-AUC de 0,9665. Le baseline XGBoost fait légèrement mieux (F1 de 0,8051) : le critère « modèle optimisé > baseline sur le test » n'est pas atteint au seuil par défaut. L'analyse par famille et par statut explique cet écart : le modèle détecte 88,25 % des DoS et 76,58 % des Probe, mais seulement 6,10 % des R2L et 19,40 % des U2R, et son rappel chute de 77,30 % sur les attaques vues à 42,77 % sur les 17 types d'attaque absents de l'entraînement.

Les expériences complémentaires ont traité plusieurs de ces limites. La validation groupée par type d'attaque confirme que la validation croisée standard surestime la généralisation (F1 groupé de 0,8166 pour le champion, avec un pic à 0,9177 pour Optuna et 0,9122 pour Random Search). La validation répétée 2×5 plis et les tests de Wilcoxon montrent que les variantes XGBoost ne se distinguent pas statistiquement. L'ajustement du seuil à 0,01 sur les probabilités hors-pli porte le rappel du champion à 80,18 % et son F1 à 0,8763 avec un FPR de 3,72 %, et la pondération des familles rares améliore le F1 du baseline de 0,7822 à 0,8072 et le rappel U2R de 16,42 % à 28,36 %. Sur NSL-KDD, la qualité du protocole de validation, le seuil de décision et le traitement du déséquilibre comptent donc davantage que le réglage fin des hyperparamètres ; R2L reste toutefois la principale difficulté à traiter.

## 10. Bibliographie

[1] L. Yang et A. Shami, « On hyperparameter optimization of machine learning algorithms: theory and practice », *Neurocomputing*, vol. 415, 2020, p. 295-316.

[2] M. Tavallaee, E. Bagheri, W. Lu et A. A. Ghorbani, « A detailed analysis of the KDD CUP 99 data set », *Proceedings of the IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA)*, 2009, p. 1-6.

[3] T. Chen et C. Guestrin, « XGBoost: a scalable tree boosting system », *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, p. 785-794.

[4] J. Bergstra et Y. Bengio, « Random search for hyper-parameter optimization », *Journal of Machine Learning Research*, vol. 13, 2012, p. 281-305.

[5] J. Bergstra, R. Bardenet, Y. Bengio et B. Kégl, « Algorithms for hyper-parameter optimization », *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 24, 2011, p. 2546-2554.

[6] T. Akiba, S. Sano, T. Yanase, T. Ohta et M. Koyama, « Optuna: a next-generation hyperparameter optimization framework », *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2019, p. 2623-2631.

[7] F. Pedregosa et al., « Scikit-learn: machine learning in Python », *Journal of Machine Learning Research*, vol. 12, 2011, p. 2825-2830.

[8] L. Breiman, « Random forests », *Machine Learning*, vol. 45, n° 1, 2001, p. 5-32.

[9] P. Virtanen et al., « SciPy 1.0: fundamental algorithms for scientific computing in Python », *Nature Methods*, vol. 17, 2020, p. 261-272.
