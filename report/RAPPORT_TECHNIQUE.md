# Rapport de projet — Data Mining
## Optimisation des hyperparamètres
### Détection d'intrusions réseau : comparaison de méthodes d'optimisation sur le jeu de données NSL-KDD

**Réalisé par :**  
MANSOUR Abderezak  
MAMOUNI Badreddine  
*4e année d'ingéniorat, Génie Logiciel*  
*Université de Béjaïa, Faculté des Sciences Exactes, Département d'Informatique*  
*Décembre 2026*

---

### Résumé

Ce rapport présente une étude d'optimisation d'hyperparamètres appliquée à la détection d'intrusions réseau (NIDS), en classification binaire (trafic normal ou attaque), sur le jeu de données NSL-KDD et son découpage officiel `KDDTrain+` / `KDDTest+`.

Après un prétraitement sans fuite de données (40 variables utiles, 121 colonnes après One-Hot, 114 après filtrage des corrélations et 50 après sélection par importance), cinq algorithmes sont évalués avec leurs paramètres par défaut. XGBoost est ensuite optimisé par Grid Search, Random Search, optimisation bayésienne (Optuna, estimateur TPE) et algorithme génétique (DEAP). Les neuf expériences sont comparées par validation croisée stratifiée à 5 plis sur `KDDTrain+`, avec le F1-score comme critère.

XGBoost optimisé par Optuna obtient le meilleur F1 en validation croisée (0,9991 ± 0,0002). Grid Search (0,9990), XGBoost par défaut (0,9989) et Random Search (0,9989) sont à un niveau pratiquement identique. Sur le jeu de test officiel isolé de 22 544 flux, le modèle retenu obtient 79,62 % d'accuracy, un F1 de 0,7875, un rappel de 66,33 % sur les attaques et un ROC-AUC de 0,9702. Le rappel chute à 39,79 % sur les 17 types d'attaque absents de `KDDTrain+`, ce qui met en évidence la difficulté propre au découpage officiel de NSL-KDD. Le rapport décrit la méthode, les résultats, l'interprétation des décisions par valeurs SHAP et les limites de l'étude.

**Mots-clés :** détection d'intrusions, NIDS, NSL-KDD, optimisation d'hyperparamètres, XGBoost, Optuna, Random Search, algorithme génétique, SHAP.

---

### Table des matières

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
6. Évaluation du modèle retenu
   - 6.1 Performances sur `KDDTest+`
   - 6.2 Matrice de confusion et courbe ROC
   - 6.3 Latence d'inférence
   - 6.4 Détection par famille et par statut de l'attaque
   - 6.5 Interprétation par valeurs SHAP
7. Limites et perspectives
   - 7.1 Limites actuelles
   - 7.2 Pistes d'amélioration
8. Conclusion
Bibliographie

---

## 1. Introduction

### 1.1 Contexte
Un système de détection d'intrusion réseau (NIDS, pour *Network Intrusion Detection System*) surveille le trafic d'un réseau et signale les flux qui ressemblent à une attaque. Les NIDS à signatures reconnaissent bien les attaques déjà cataloguées, mais ils laissent passer les variantes modifiées et les attaques inédites. L'apprentissage automatique propose une autre approche : un modèle apprend, à partir de flux étiquetés, ce qui distingue le trafic normal du trafic malveillant, puis il classe les nouveaux flux.

Choisir un algorithme ne suffit pas. Le même algorithme donne des résultats différents selon ses hyperparamètres (nombre d'arbres, profondeur, taux d'apprentissage, etc.), qui ne sont pas appris pendant l'entraînement et doivent être fixés avant. Les régler à la main prend du temps. Des méthodes de recherche automatique existent, avec des coûts de calcul très différents d'une méthode à l'autre [1].

Un NIDS doit en outre satisfaire trois exigences qui tirent dans des sens opposés : un rappel élevé, pour laisser passer peu d'attaques ; un faible taux de faux positifs, pour ne pas noyer les analystes d'un centre opérationnel de sécurité (SOC) sous de fausses alertes ; une latence d'inférence assez basse pour suivre le débit du réseau.

### 1.2 Sujet et objectifs
Le sujet demande de développer un modèle d'apprentissage automatique avec des hyperparamètres optimaux, pour un problème de data mining dans un contexte applicatif au choix, en testant plusieurs méthodes d'optimisation. Nous avons retenu le contexte Sécurité : détection d'intrusions réseau sur NSL-KDD, en classification binaire. Le travail comprend les étapes suivantes :
1. préparer les données en évitant toute fuite d'information entre l'apprentissage et le test ;
2. évaluer cinq algorithmes avec leurs hyperparamètres par défaut (baseline) ;
3. optimiser XGBoost avec quatre méthodes : Grid Search, Random Search, optimisation bayésienne (Optuna, TPE) et algorithme génétique (DEAP) ;
4. comparer les neuf expériences obtenues sur la même validation croisée et retenir une configuration ;
5. évaluer cette configuration une seule fois sur le jeu de test officiel `KDDTest+`, puis interpréter ses décisions avec SHAP.

### 1.3 Organisation du rapport
La section 2 résume les travaux sur lesquels nous nous appuyons. La section 3 décrit le jeu de données et son prétraitement, et la section 4 la méthodologie expérimentale. La section 5 présente la comparaison des neuf expériences, puis la section 6 l'évaluation du modèle retenu sur `KDDTest+`. La section 7 regroupe les limites de l'étude et les pistes d'amélioration.

---

## 2. État de l'art

NSL-KDD est une version révisée du jeu KDD Cup 1999, proposée par Tavallaee et al. [2]. Les auteurs ont montré que KDD'99 contenait de nombreux enregistrements redondants, qui biaisaient l'évaluation des détecteurs : un modèle pouvait obtenir un très bon score en mémorisant des flux répétés. NSL-KDD supprime ces redondances et fournit un découpage officiel `KDDTrain+` / `KDDTest+`. Les attaques y sont réparties en quatre familles : **DoS** (*Denial of Service*), **Probe** (scan et reconnaissance), **R2L** (*Remote to Local*) et **U2R** (*User to Root*). Le jeu de test contient volontairement des types d'attaque absents du train, ce qui en fait un banc d'essai plus réaliste pour la généralisation.

Pour les données tabulaires, le boosting de gradient fait partie des méthodes de référence. XGBoost [3] construit les arbres l'un après l'autre, ajoute des termes de régularisation à l'objectif et exploite efficacement les données creuses. Il est particulièrement adapté aux variables hétérogènes de NSL-KDD, qui mélangent volumes de données, compteurs de connexions et indicateurs binaires.

Côté optimisation, Yang et Shami [1] passent en revue les méthodes de recherche d'hyperparamètres : grille, recherche aléatoire, optimisation bayésienne et méthodes évolutionnaires. Bergstra et Bengio [4] ont montré qu'à budget égal la recherche aléatoire trouve souvent de meilleures configurations que la grille, parce que quelques hyperparamètres seulement pèsent vraiment sur le résultat. L'estimateur TPE (*Tree-structured Parzen Estimator*) [5] choisit les essais suivants d'après les résultats déjà obtenus ; il est disponible dans Optuna [6]. Les algorithmes génétiques, que nous utilisons avec la bibliothèque DEAP [7], font évoluer une population de configurations par sélection, croisement et mutation.

Pour expliquer les décisions d'un modèle, Lundberg et Lee [8] ont proposé SHAP, qui attribue à chaque variable une contribution à chaque prédiction à partir des valeurs de Shapley. SHAP dispose d'une variante pour les modèles à base d'arbres (*TreeExplainer*), applicable à XGBoost. Notre étude réunit ces éléments dans un même protocole : mêmes données, même validation croisée et même métrique pour toutes les méthodes d'optimisation.

---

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

### 3.2 Nettoyage et découpage
Les 43 colonnes sont nommées explicitement. La colonne `difficulty` est supprimée, car elle ne doit pas être utilisée comme variable d'entrée. La variable `num_outbound_cmds` est constante (toujours égale à 0) dans les deux partitions : elle n'apporte aucune information et est retirée. Il reste **40 variables utiles** : 37 numériques et 3 catégorielles.

La cible binaire vaut `1` si le label est différent de `normal`, sinon `0`. Le type d'attaque d'origine (`attack_type`) et sa famille (`attack_category`) sont conservés uniquement pour l'analyse des résultats ; ils ne participent jamais à l'entraînement. Aucun rééchantillonnage de type SMOTE n'est appliqué : le jeu est déséquilibré, mais les modèles à base d'arbres gèrent correctement cette situation, et un rééchantillonnage aurait modifié la distribution officielle.

Le jeu de test n'intervient ni dans le choix des variables, ni dans l'ajustement du scaler, ni dans la recherche d'hyperparamètres, ni dans le choix du champion. Il sert une seule fois, à la fin (section 6).

### 3.3 Encodage, standardisation et sélection
Le tableau 2 donne la suite des opérations. Chaque transformation est ajustée sur les seules données d'entraînement du pli courant, puis appliquée telle quelle aux données de validation ou de test.

**Tableau 2 : Étapes du prétraitement**

| N° | Étape | Détail | Résultat de référence |
| :---: | :--- | :--- | :--- |
| 1 | Nettoyage | Suppression de `difficulty` et de `num_outbound_cmds` | 40 variables |
| 2 | Encodage One-Hot | `OneHotEncoder(handle_unknown='ignore')` sur `protocol_type`, `service`, `flag` | 121 colonnes |
| 3 | Standardisation | `StandardScaler` sur les 37 variables numériques | moyenne 0, variance 1 |
| 4 | Filtre de corrélation | Suppression des variables dont la corrélation absolue dépasse 0,95 | 114 colonnes |
| 5 | Sélection par importance | Random Forest ajusté sur le pli, seuil d'importance `1e-4` | 50 colonnes |

Les compteurs ci-dessus correspondent à un ajustement de référence sur tout `KDDTrain+`. En validation croisée, le pipeline est réajusté dans chaque pli et les variables sélectionnées peuvent varier légèrement d'un pli à l'autre. Ce fonctionnement évite toute fuite : le filtre de corrélation et le sélecteur d'importance ne voient jamais les données de validation ni `KDDTest+`.

Les variables conservées les plus importantes sont `src_bytes`, `dst_bytes`, `dst_host_srv_count`, `count`, `dst_host_same_srv_rate`, `logged_in`, `same_srv_rate`, `dst_host_diff_srv_rate` et `diff_srv_rate`, auxquelles s'ajoutent des modalités issues du One-Hot comme `flag_SF`, `service_http` et `protocol_type_icmp`.

---

## 4. Méthodologie expérimentale

### 4.1 Chaîne de traitement
La figure 1 résume le déroulement. Chaque étape produit des mesures calculées de la même façon, ce qui permet de comparer directement les neuf expériences : cinq baselines et quatre optimisations de XGBoost.

![Figure 1 : Aperçu du jeu de données et des familles d'attaque](../figures/figure1_dataset_overview.png)

### 4.2 Protocole d'évaluation
Toutes les expériences utilisent la même validation croisée stratifiée à 5 plis (`StratifiedKFold`, `k=5`, `shuffle=True`, `random_state=42`) sur les 125 973 flux de `KDDTrain+`. Les métriques du tableau 3 sont calculées avec la classe Attaque comme classe positive. Nous optimisons le F1-score, parce qu'un NIDS doit à la fois détecter les attaques (rappel) et limiter les fausses alertes (précision). Le temps indiqué pour une expérience est la durée totale de la recherche, validation croisée comprise, mesurée sur notre machine.

**Tableau 3 : Métriques utilisées**

| Métrique | Définition | Lecture en détection d'intrusions |
| :--- | :--- | :--- |
| Accuracy | `(TP+TN)/total` | part des flux correctement classés |
| Précision | `TP/(TP+FP)` | part des alertes qui sont de vraies attaques |
| Rappel | `TP/(TP+FN)` | part des attaques détectées |
| F1-score | `2·P·R/(P+R)` | compromis entre précision et rappel |
| Taux de faux positifs (FPR) | `FP/(FP+TN)` | part du trafic normal signalée à tort |
| Taux de faux négatifs (FNR) | `FN/(FN+TP)` | part des attaques manquées |
| ROC-AUC | aire sous la courbe ROC | capacité à séparer les deux classes, quel que soit le seuil |

### 4.3 Algorithmes de base
Cinq algorithmes de familles différentes servent de point de départ, avec leurs hyperparamètres par défaut (tableau 4). Les implémentations viennent de scikit-learn [10], sauf XGBoost [3]. Le SVM à noyau RBF est volontairement laissé de côté : sur 125 973 flux, une validation croisée complète aurait un coût prohibitif, et les ensembles d'arbres dominent déjà notre baseline tout en restant beaucoup plus rapides à entraîner.

**Tableau 4 : Algorithmes de la baseline**

| Algorithme | Famille | Configuration par défaut |
| :--- | :--- | :--- |
| Régression logistique | modèle linéaire | `max_iter=1000` |
| Arbre de décision | arbre seul (CART) | `criterion='gini'` |
| KNN | distances | `n_neighbors=5` |
| Random Forest | ensemble par bagging [9] | `n_estimators=100` |
| XGBoost | boosting de gradient [3] | `n_estimators=100`, `max_depth=6` |

### 4.4 Méthodes d'optimisation
XGBoost, meilleur modèle de la baseline, est optimisé par quatre méthodes. Chaque méthode maximise le F1 moyen de la validation croisée à 5 plis (tableau 5). Random Search et Optuna partagent exactement le même espace de recherche et le même budget de 20 évaluations, ce qui rend leur comparaison équitable.

**Tableau 5 : Méthodes d'optimisation et budgets**

| Méthode | Budget | Espace de recherche |
| :--- | :--- | :--- |
| Grid Search (`GridSearchCV`) | 18 combinaisons | `n_estimators` ∈ {100, 200, 300}, `max_depth` ∈ {4, 6, 8}, `learning_rate` ∈ {0,05 ; 0,1} |
| Random Search (`RandomizedSearchCV`) | 20 tirages | 8 hyperparamètres : `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha`, `reg_lambda` |
| Optuna (échantillonneur TPE, graine 42) | 20 essais | même espace que Random Search |
| Algorithme génétique (DEAP) | 15 évaluations effectives (5 individus, 3 générations) | 8 gènes dans [0, 1], décodés vers le même espace |

Dans l'algorithme génétique, une configuration XGBoost est un individu de huit gènes. Les parents sont choisis par tournoi de taille 3, croisés par un croisement Blend (probabilité 0,6) puis modifiés par une mutation gaussienne (probabilité 0,3, écart-type 0,15). Les gènes sont bornés à [0, 1] après croisement et mutation.

---

## 5. Résultats de la comparaison

### 5.1 Baseline
Les performances de la baseline s'échelonnent de 0,9681 pour la régression logistique à 0,9989 pour XGBoost (tableau 6, lignes 3 à 9). Le F1 progresse du modèle linéaire à l'arbre, puis aux ensembles, ce qui indique des frontières de décision fortement non linéaires. La régression logistique est nettement décrochée, avec un rappel de 0,9605 : elle manque davantage d'attaques que les modèles à base d'arbres.

KNN reste compétitif (F1 de 0,9959) mais coûte 42,14 s en validation croisée, car il doit parcourir l'ensemble des distances. L'arbre de décision seul atteint 0,9980 en seulement 3,07 s, ce qui confirme que les variables de NSL-KDD contiennent déjà des seuils très discriminants. Random Forest améliore légèrement ce résultat (0,9988) grâce à l'agrégation de 100 arbres.

**Tableau 6 : Résultats des neuf expériences (validation croisée à 5 plis, classés par F1)**

| N° | Modèle | Méthode | Hyperparamètres retenus | Acc. | Préc. | Rappel | F1 (moyenne ± σ) | ROC-AUC | Temps (s) |
|:---:|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | XGBoost | Optuna (TPE) | `n_est=161, depth=9, lr=0.12, sub=0.925, col=0.707, mcw=1, α=0.00157, λ=0.0122` | 0,9992 | 0,9994 | 0,9988 | **0,9991 ± 0,0002** | 0,99999 | 90,75 |
| 2 | XGBoost | Grid Search | `n_est=300, depth=6, lr=0.1` | 0,9991 | 0,9992 | 0,9988 | 0,9990 ± 0,0002 | 0,99999 | 73,63 |
| 3 | XGBoost | Baseline | `n_est=100, depth=6` | 0,9990 | 0,9992 | 0,9987 | 0,9989 ± 0,0002 | 0,99998 | 2,96 |
| 4 | XGBoost | Random Search | `n_est=215, depth=8, lr=0.0433, sub=0.749, col=0.733, mcw=1, α=0.0201, λ=0.0134` | 0,9990 | 0,9992 | 0,9986 | 0,9989 ± 0,0002 | 0,99999 | 84,06 |
| 5 | Random Forest | Baseline | `n_est=100` | 0,9989 | 0,9993 | 0,9982 | 0,9988 ± 0,0002 | 0,99998 | 18,20 |
| 6 | XGBoost | Algo. génétique | `n_est=156, depth=7, lr=0.110, sub=0.702, col=0.918, mcw=4, α=0.00295, λ=0.00376` | 0,9987 | 0,9989 | 0,9983 | 0,9986 ± 0,0002 | 0,99999 | 65,09 |
| 7 | Arbre de décision | Baseline | `criterion=gini` | 0,9982 | 0,9981 | 0,9980 | 0,9980 ± 0,0003 | 0,9982 | 3,07 |
| 8 | KNN | Baseline | `k=5` | 0,9962 | 0,9963 | 0,9956 | 0,9959 ± 0,0003 | 0,9992 | 42,14 |
| 9 | Régression log. | Baseline | `max_iter=1000` | 0,9705 | 0,9757 | 0,9605 | 0,9681 ± 0,0015 | 0,9959 | 5,23 |

*Note : n_est = n_estimators ; depth = max_depth ; lr = learning_rate ; sub = subsample ; col = colsample_bytree ; mcw = min_child_weight ; α = reg_alpha ; λ = reg_lambda. Pour Optuna, les huit hyperparamètres sont listés. Temps mesurés sur notre machine, validation croisée complète incluse.*

![Figure 2 : F1-score moyen des neuf expériences](../figures/figure2_f1_scores.png)

### 5.2 Effet de l'optimisation
Pour XGBoost, les quatre méthodes font mieux que la baseline, mais l'écart est très faible. Le F1 passe de 0,9989 à 0,9991 avec Optuna, soit 0,02 point. Grid Search (0,9990), la baseline (0,9989) et Random Search (0,9989) sont à un niveau pratiquement identique. L'algorithme génétique (0,9986) fait légèrement moins bien. Ces écarts sont du même ordre de grandeur que l'écart-type entre plis (environ 0,0002) : nous ne pouvons donc pas affirmer qu'ils sont significatifs, et nous les traitons comme une égalité pratique.

Cette convergence s'explique par la nature du jeu. À l'intérieur de `KDDTrain+`, les mêmes types d'attaque et des motifs très proches se retrouvent dans tous les plis. Une fois le pipeline de prétraitement appliqué, même un modèle peu réglé sépare presque parfaitement les classes. L'optimisation ne peut donc grignoter que des fractions de point.

La figure 3 montre la progression d'Optuna lors de sa recherche séquentielle. Le premier essai donne déjà un F1 de 0,9990 ; le meilleur score apparaît à l'essai 11 (0,9991) et n'est plus amélioré jusqu'à l'essai 20. Les essais 8 et 6 descendent à 0,9957 et 0,9976, ce qui montre que l'espace contient aussi des configurations moins bonnes, mais le TPE retrouve rapidement les bons réglages.

![Figure 3 : Progression d'Optuna sur ses 20 essais](../figures/figure3_optuna_progression.png)

### 5.3 Coût de calcul
Le temps de recherche varie beaucoup plus que le F1 (figure 4). XGBoost avec ses paramètres par défaut demande 2,96 s. Grid Search en demande 73,63 s, Random Search 84,06 s, Optuna 90,75 s et DEAP 65,09 s. Random Search et Optuna ont pourtant le même budget de 20 évaluations et le même espace : l'écart de temps (84,06 s contre 90,75 s) reflète surtout la surcharge d'Optuna (création des essais, échantillonnage TPE, journalisation), pas un budget différent. Grid Search est plus rapide que Random Search parce que ses 18 combinaisons sont moins nombreuses que les 20 tirages.

![Figure 4 : Temps de recherche et F1-score moyen](../figures/figure4_search_time_vs_f1.png)

Dans notre expérience, le coût dépend donc davantage du budget d'évaluations que de la méthode elle-même. Pour un gain de F1 inférieur à 0,001, l'optimisation multiplie le temps de recherche par 22 à 31 par rapport à la baseline XGBoost.

### 5.4 Choix du modèle
Nous retenons XGBoost optimisé par Optuna. Il a le meilleur F1 (0,9991) et la meilleure accuracy (0,9992) de l'étude. La configuration retenue est :  
`n_estimators = 161`, `max_depth = 9`, `learning_rate = 0.12`, `subsample = 0.9251`, `colsample_bytree = 0.7068`, `min_child_weight = 1`, `reg_alpha = 0.001568` et `reg_lambda = 0.01221`.  
Ce choix repose uniquement sur la validation croisée de `KDDTrain+`, pas sur `KDDTest+`.

---

## 6. Évaluation du modèle retenu

### 6.1 Performances sur `KDDTest+`
Le modèle retenu est réentraîné sur les 125 973 flux de `KDDTrain+` (pipeline compris, en 3,53 s), puis évalué une seule fois sur les 22 544 flux de `KDDTest+` (tableau 7).

**Tableau 7 : Résultats sur `KDDTest+` (22 544 flux)**

| Métrique | Valeur sur le test | Valeur en validation croisée |
| :--- | :---: | :---: |
| Accuracy | 79,62 % | 99,92 % |
| Précision (classe Attaque) | 0,9689 | 0,9994 |
| Rappel (classe Attaque) | 0,6633 | 0,9988 |
| F1-score (classe Attaque) | **0,7875** | 0,9991 |
| ROC-AUC | 0,9702 | 0,99999 |
| Précision macro | 0,8274 | non calculé |
| Rappel macro | 0,8176 | non calculé |
| F1 macro | 0,7959 | non calculé |
| FPR | 2,81 % | non calculé |
| FNR | 33,67 % | non calculé |
| Latence par flux | 12,67 µs/flux | non calculé |

L'écart entre la validation croisée (F1 de 0,9991) et le test officiel (F1 de 0,7875) est important. Il ne traduit pas un surapprentissage au sens classique : le modèle est réentraîné sur tout le train et ses performances sur le test restent cohérentes avec sa capacité à généraliser. Il traduit surtout un **changement de distribution** entre `KDDTrain+` et `KDDTest+`, décrit en section 6.4.

### 6.2 Matrice de confusion et courbe ROC
Sur 9 711 flux normaux, 9 438 sont bien classés et 273 déclenchent une fausse alerte, soit un FPR de 2,81 %. Sur 12 833 attaques, 8 512 sont détectées et 4 321 sont manquées, soit un FNR de 33,67 %. Le modèle est donc très précis lorsqu'il alerte (96,89 %), mais il manque une attaque sur trois. Pour un SOC, cela signifie peu de fausses alertes, mais un risque réel de laisser passer des intrusions.

**Tableau 8 : Matrice de confusion sur `KDDTest+`**

| | Prédit Normal | Prédit Attaque |
| :--- | :---: | :---: |
| **Réel Normal** | 9 438 (TN) | 273 (FP) |
| **Réel Attaque** | 4 321 (FN) | 8 512 (TP) |

![Figure 5 : Matrice de confusion sur `KDDTest+`](../figures/figure5_confusion_matrix.png)

La courbe ROC monte rapidement, pour une aire de 0,9702 (figure 6). Le modèle sépare donc bien les deux classes en probabilité, même si le seuil par défaut de 0,5 privilégie la précision au détriment du rappel. Un seuil plus bas augmenterait le rappel, au prix d'un FPR plus élevé. Ce réglage n'a pas été optimisé dans cette étude ; il constitue une piste directe d'amélioration.

![Figure 6 : Courbe ROC du modèle retenu sur `KDDTest+`](../figures/figure6_roc_curve.png)

### 6.3 Latence d'inférence
La prédiction sur les 22 544 flux de `KDDTest+` prend environ 0,286 s, soit **12,67 µs par flux** pour le pipeline complet (prétraitement et XGBoost). Cela correspond à un débit théorique d'environ 79 000 flux par seconde. Cette mesure inclut le One-Hot, la standardisation, les filtres et la prédiction, mais elle exclut la capture du trafic et le calcul des attributs de flux, qui dépendent de l'infrastructure réseau.

### 6.4 Détection par famille et par statut de l'attaque
Le taux de détection d'une famille est le rappel : nombre d'attaques de cette famille détectées divisé par le nombre d'attaques de cette famille. Pour la classe Normal, nous reportons le taux de classification correcte (spécificité).

**Tableau 9 : Taux de détection par famille sur `KDDTest+`**

| Famille | Flux dans le test | Détectés / corrects | Taux |
| :--- | :---: | :---: | :---: |
| Normal | 9 711 | 9 438 corrects | 97,19 % |
| DoS | 7 458 | 6 453 | 86,52 % |
| Probe | 2 421 | 1 874 | 77,41 % |
| R2L | 2 887 | 175 | 6,06 % |
| U2R | 67 | 10 | 14,93 % |

![Figure 8 : Taux de détection par famille sur `KDDTest+`](../figures/figure8_detection_by_category.png)

Les attaques **R2L** et **U2R** sont très mal détectées. Elles sont pourtant minoritaires dans `KDDTrain+` (995 flux R2L et 52 flux U2R), alors que `KDDTest+` en contient beaucoup plus (2 887 R2L et 67 U2R), avec des types nouveaux. Le modèle a donc peu d'exemples pour apprendre leurs signatures, et le déséquilibre s'aggrave au test.

Pour distinguer l'effet de la nouveauté de l'effet de la rareté, nous séparons les attaques dont le type est présent dans `KDDTrain+` de celles qui ne le sont pas.

**Tableau 10 : Attaques vues au train et attaques nouvelles**

| Statut | Flux dans `KDDTest+` | Détectées | Taux de détection |
| :--- | :---: | :---: | :---: |
| Attaques vues au train | 9 083 | 7 020 | 77,29 % |
| Attaques nouvelles (absentes du train) | 3 750 | 1 492 | 39,79 % |

![Figure 9 : Attaques vues au train et attaques nouvelles](../figures/figure9_seen_vs_novel.png)

Le modèle détecte 77,29 % des attaques dont le type était présent dans le train, mais seulement 39,79 % des attaques nouvelles. C'est le principal facteur d'écart entre la validation croisée et le test officiel. Le détail par famille et par statut est donné dans le tableau 11.

**Tableau 11 : Détection par famille et par statut**

| Famille | Statut | Flux | Détectées | Taux |
| :--- | :--- | :---: | :---: | :---: |
| DoS | Vue | 5 741 | 5 739 | 99,97 % |
| DoS | Nouvelle | 1 717 | 714 | 41,58 % |
| Probe | Vue | 1 106 | 1 106 | 100,00 % |
| Probe | Nouvelle | 1 315 | 768 | 58,40 % |
| R2L | Vue | 2 199 | 170 | 7,73 % |
| R2L | Nouvelle | 688 | 5 | 0,73 % |
| U2R | Vue | 37 | 5 | 13,51 % |
| U2R | Nouvelle | 30 | 5 | 16,67 % |

Ce tableau montre deux phénomènes distincts. Pour DoS et Probe, le modèle reconnaît presque parfaitement les types vus (99,97 % et 100 %), mais chute sur les types nouveaux (41,58 % et 58,40 %). Pour R2L, même les types vus sont mal détectés (7,73 %) : la famille est trop rare dans le train pour être apprise, indépendamment de la nouveauté. U2R reste anecdotique en volume (67 flux), ce qui rend son taux très instable.

### 6.5 Interprétation par valeurs SHAP
Nous avons calculé les valeurs SHAP avec `TreeExplainer` sur un échantillon de 2 000 flux de `KDDTest+`, après le prétraitement du champion. Le tableau 12 donne les quinze variables ayant le plus fort impact moyen absolu.

**Tableau 12 : Variables les plus influentes selon SHAP**

| Rang | Variable | Impact moyen absolu |
| :---: | :--- | :---: |
| 1 | `src_bytes` | 3,285 |
| 2 | `dst_host_srv_count` | 1,237 |
| 3 | `dst_bytes` | 1,225 |
| 4 | `count` | 1,010 |
| 5 | `dst_host_same_srv_rate` | 0,651 |
| 6 | `dst_host_same_src_port_rate` | 0,595 |
| 7 | `service_private` | 0,529 |
| 8 | `dst_host_rerror_rate` | 0,503 |
| 9 | `dst_host_diff_srv_rate` | 0,468 |
| 10 | `service_http` | 0,358 |
| 11 | `serror_rate` | 0,352 |
| 12 | `dst_host_count` | 0,352 |
| 13 | `logged_in` | 0,346 |
| 14 | `hot` | 0,326 |
| 15 | `same_srv_rate` | 0,321 |

![Figure 7 : Diagramme SHAP du modèle retenu](../figures/figure7_shap_summary.png)

Le volume échangé (`src_bytes`, `dst_bytes`), les compteurs d'hôtes et de services (`dst_host_srv_count`, `count`, `dst_host_same_srv_rate`, `dst_host_same_src_port_rate`) et le service (`service_private`, `service_http`) dominent. Des valeurs élevées de `src_bytes` ont tendance à pousser la prédiction vers la classe Attaque, ce qui correspond à des transferts anormaux ou à des scans. À l'inverse, un service très courant comme `http` peut tirer vers le trafic normal lorsqu'il est associé à des volumes et des taux habituels.

SHAP décrit le comportement du modèle, pas une relation causale. Ces indications restent utiles pour vérifier que le modèle s'appuie sur des variables réseau plausibles et non sur des artefacts du jeu.

---

## 7. Limites et perspectives

### 7.1 Limites actuelles
- Le rappel de 66,33 % sur `KDDTest+` reste insuffisant pour un NIDS opérationnel : une attaque sur trois est manquée. Le seuil de décision par défaut (0,5) privilégie la précision.
- Les scores de validation croisée sont très élevés (F1 de 0,9991), mais optimistes par construction : les plis de `KDDTrain+` partagent les mêmes types d'attaque et des motifs très proches.
- Les écarts entre méthodes d'optimisation sont inférieurs à 0,001 et du même ordre que l'écart-type entre plis. Aucun test statistique n'a été réalisé pour vérifier leur significativité.
- Les budgets d'optimisation sont petits (15 à 20 évaluations), et seuls Random Search et Optuna partagent un espace de recherche identique. Un budget plus large pourrait modifier le classement.
- Les familles R2L et U2R sont très minoritaires dans le train, ce qui limite leur apprentissage. Le jeu de test contient en plus des types nouveaux.
- L'étude porte sur un seul jeu de données, avec un seul découpage officiel. La classification est binaire : elle ne distingue pas les familles d'attaque, alors que cette information serait utile à un SOC.
- NSL-KDD est un jeu ancien, dérivé de traces de 1998-1999. Ses services, ses protocoles et ses schémas d'attaque ne reflètent pas entièrement les réseaux actuels.

### 7.2 Pistes d'amélioration
1. Régler le seuil de décision à partir de la courbe précision-rappel, selon la politique du SOC : un seuil plus bas augmente le rappel au prix de plus de fausses alertes, et inversement.
2. Utiliser une pondération de classes ou une fonction de coût asymétrique pour pénaliser davantage les faux négatifs, surtout sur R2L et U2R.
3. Répéter la validation croisée avec plusieurs graines et appliquer un test statistique (par exemple un test de Wilcoxon) pour vérifier si les écarts entre méthodes d'optimisation sont réels.
4. Passer à une classification hiérarchique : un premier modèle binaire détecte l'attaque, un second identifie sa famille (DoS, Probe, R2L, U2R), ce qui permettrait d'adapter la réponse.
5. Compléter le modèle supervisé par une méthode non supervisée (autoencodeur, isolation forest) pour repérer les attaques jamais vues, et comparer leurs scores sur les 17 types nouveaux.
6. Évaluer le modèle sur un jeu plus récent, comme CIC-IDS2017 ou UNSW-NB15 [11], pour mesurer sa capacité de généralisation à d'autres distributions et à d'autres familles d'attaque.

---

## 8. Conclusion

Nous avons construit un pipeline de détection d'intrusions sur NSL-KDD, de la préparation des données à l'interprétation des décisions, et comparé neuf expériences : cinq algorithmes avec leurs paramètres par défaut et quatre optimisations d'hyperparamètres de XGBoost. XGBoost optimisé par Optuna arrive en tête (F1 de 0,9991 ± 0,0002 en validation croisée), à égalité pratique avec Grid Search (0,9990), la baseline XGBoost (0,9989) et Random Search (0,9989).

Le passage de la régression logistique (F1 de 0,9681) à XGBoost avec ses paramètres par défaut (0,9989) apporte plus de trois points. En revanche, l'optimisation des hyperparamètres n'ajoute que 0,02 point, au prix d'un temps de recherche 22 à 31 fois plus long. Ce résultat est cohérent avec la nature du jeu : à l'intérieur de `KDDTrain+`, les classes sont déjà presque parfaitement séparables.

Sur les 22 544 flux de `KDDTest+`, le modèle retenu obtient 79,62 % d'accuracy, un F1 de 0,7875, un ROC-AUC de 0,9702 et une latence de 12,67 µs par flux. Il détecte 86,52 % des DoS, 77,41 % des Probe, mais seulement 6,06 % des R2L et 14,93 % des U2R. La distinction entre attaques vues et attaques nouvelles explique l'essentiel de l'écart avec la validation croisée : 77,29 % des attaques vues sont détectées, contre 39,79 % des attaques nouvelles.

Le découpage officiel de NSL-KDD remplit donc son rôle : il révèle qu'un modèle excellent sur des attaques connues ne se généralise pas automatiquement à des attaques inédites. Les perspectives les plus prometteuses sont le réglage du seuil, la pondération des classes minoritaires et l'ajout d'une détection non supervisée pour les attaques nouvelles.

---

## Bibliographie

[1] L. Yang et A. Shami, « On hyperparameter optimization of machine learning algorithms: theory and practice », *Neurocomputing*, vol. 415, 2020, p. 295-316.  
[2] M. Tavallaee, E. Bagheri, W. Lu et A. A. Ghorbani, « A detailed analysis of the KDD CUP 99 data set », *Proceedings of the IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA)*, 2009, p. 1-6.  
[3] T. Chen et C. Guestrin, « XGBoost: a scalable tree boosting system », *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, p. 785-794.  
[4] J. Bergstra et Y. Bengio, « Random search for hyper-parameter optimization », *Journal of Machine Learning Research*, vol. 13, 2012, p. 281-305.  
[5] J. Bergstra, R. Bardenet, Y. Bengio et B. Kégl, « Algorithms for hyper-parameter optimization », *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 24, 2011, p. 2546-2554.  
[6] T. Akiba, S. Sano, T. Yanase, T. Ohta et M. Koyama, « Optuna: a next-generation hyperparameter optimization framework », *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2019, p. 2623-2631.  
[7] F.-A. Fortin, F.-M. De Rainville, M.-A. Gardner, M. Parizeau et C. Gagné, « DEAP: evolutionary algorithms made easy », *Journal of Machine Learning Research*, vol. 13, 2012, p. 2171-2175.  
[8] S. M. Lundberg et S.-I. Lee, « A unified approach to interpreting model predictions », *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, p. 4765-4774.  
[9] L. Breiman, « Random forests », *Machine Learning*, vol. 45, n° 1, 2001, p. 5-32.  
[10] F. Pedregosa et al., « Scikit-learn: machine learning in Python », *Journal of Machine Learning Research*, vol. 12, 2011, p. 2825-2830.  
[11] N. Moustafa et J. Slay, « The evaluation of network anomaly detection systems: statistical analysis of the UNSW-NB15 dataset and the comparison with the KDD99 dataset », *Information Security Journal: A Global Perspective*, vol. 25, n° 1-3, 2016, p. 18-31.
