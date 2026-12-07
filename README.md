# Détection d'intrusions réseau (NIDS) et optimisation d'hyperparamètres sur NSL-KDD

Ce dépôt contient le code source, les notebooks, les scripts, les figures et les résultats du projet de Data Mining consacré à la **détection d'intrusions réseau (NIDS)** en classification binaire (trafic normal ou attaque) sur le jeu de données **NSL-KDD**.

L'objectif est de comparer plusieurs familles de modèles et plusieurs stratégies d'optimisation d'hyperparamètres selon un protocole strict **sans fuite de données** : le découpage officiel `KDDTrain+` / `KDDTest+` est conservé, et `KDDTest+` n'est utilisé qu'une seule fois, pour l'évaluation finale.

---

## Résumé du projet

- **Jeu de données :** NSL-KDD, découpage officiel.
  - `KDDTrain+.txt` : **125 973** flux (67 343 normaux, 58 630 attaques, soit 46,54 % d'attaques).
  - `KDDTest+.txt` : **22 544** flux (9 711 normaux, 12 833 attaques, soit 56,92 % d'attaques).
- **Variables :** 41 variables officielles, dont 3 catégorielles (`protocol_type`, `service`, `flag`). `difficulty` et la variable constante `num_outbound_cmds` sont supprimées ; **40 variables utiles** restent en entrée.
- **Cible binaire :** `y = 1` si `label != "normal"`, sinon `0`. Le type d'attaque et sa famille (Normal, DoS, Probe, R2L, U2R) sont conservés uniquement pour l'analyse.
- **Prétraitement sans fuite :** standardisation, One-Hot Encoding (`handle_unknown="ignore"`), filtre de corrélation (> 0,95) et sélection par importance Random Forest (seuil 1e-4) sont regroupés dans un `Pipeline` scikit-learn, réajusté à chaque pli de la validation croisée.
- **Validation :** validation croisée stratifiée à 5 plis sur `KDDTrain+` uniquement (`random_state=42`).
- **Optimisation :** Grid Search, Random Search et Optuna (TPE, graine fixée) sur XGBoost, à budget égal pour Random Search et Optuna (20 évaluations, même espace de recherche), puis algorithme génétique DEAP.
- **Champion :** XGBoost optimisé par **Optuna (TPE)**, choisi **uniquement sur le F1 moyen de la validation croisée**.
- **Évaluation finale :** une seule évaluation sur `KDDTest+`, avec métriques globales, taux de détection par catégorie, distinction attaques vues / attaques nouvelles, latence par flux, courbe ROC, matrice de confusion et analyse SHAP.

Les scores de validation croisée sont très élevés (F1 proche de 0,999), mais ils ne doivent pas être confondus avec la performance sur `KDDTest+` (F1 de 0,7875). Le test officiel contient **17 types d'attaque absents du train**, ce qui crée un vrai décalage de distribution. Cette différence est analysée en détail plus bas.

---

## 1. Données et prétraitement

### 1.1 Découpage officiel

| Élément | `KDDTrain+` | `KDDTest+` |
|:---|:---:|:---:|
| Flux | 125 973 | 22 544 |
| Normal (0) | 67 343 | 9 711 |
| Attaque (1) | 58 630 | 12 833 |
| Part d'attaques | 46,54 % | 56,92 % |
| Familles DoS / Probe / R2L / U2R | 45 927 / 11 656 / 995 / 52 | 7 458 / 2 421 / 2 887 / 67 |
| Types d'attaque distincts | 22 | 37 |

Le découpage officiel est utilisé tel quel : aucun split aléatoire n'est refait. `KDDTest+` ne sert ni à la sélection des variables, ni à l'optimisation, ni au choix du champion.

### 1.2 Nettoyage et cible

- Les fichiers officiels n'ont pas d'en-tête : les 43 colonnes sont nommées explicitement (41 variables + `label` + `difficulty`).
- `difficulty` est supprimée.
- `num_outbound_cmds` est constante (0 partout) et supprimée.
- `label_binary = 1` si le type d'attaque est différent de `normal`, sinon `0`.
- Le mapping complet couvre les **39 types d'attaque** de NSL-KDD (22 présents dans `KDDTrain+`, 37 dans `KDDTest+`), y compris les 17 types présents uniquement dans `KDDTest+` : `apache2`, `httptunnel`, `mailbomb`, `mscan`, `named`, `processtable`, `ps`, `saint`, `sendmail`, `snmpgetattack`, `snmpguess`, `sqlattack`, `udpstorm`, `worm`, `xlock`, `xsnoop`, `xterm`.

### 1.3 Pipeline sans fuite

Le pipeline est réajusté dans chaque pli de la validation croisée :

1. `StandardScaler` sur les variables numériques ;
2. `OneHotEncoder(handle_unknown="ignore")` sur `protocol_type`, `service`, `flag` ;
3. `CorrelationFilter(threshold=0.95)` : suppression des variables dont la corrélation absolue dépasse 0,95 ;
4. `ImportanceSelector(threshold=1e-4)` : Random Forest ajusté sur le pli, conservation des variables d'importance ≥ 1e-4.

À titre indicatif, un ajustement de référence sur tout le train fait passer de **40 variables utiles** à **121 colonnes après One-Hot**, puis **114 après le filtre de corrélation** et **50 après la sélection par importance**. Ces compteurs servent uniquement à décrire le pipeline : en validation croisée, chaque pli possède ses propres compteurs et ses propres variables sélectionnées.

---

## 2. Résultats en validation croisée (5 plis, `KDDTrain+`)

Les neuf expériences sont classées par F1 moyen décroissant. Les colonnes Accuracy, Précision et Rappel sont des moyennes sur les plis ; le F1 est donné avec son écart-type.

| Modèle | Méthode | Hyperparamètres retenus | Accuracy | Précision | Rappel | F1 (moyenne ± écart-type) | ROC-AUC | Temps (s) |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| XGBoost | Optuna (TPE) | `n_estimators=161, max_depth=9, lr=0.12, subsample=0.925, colsample=0.707, min_child_weight=1, alpha=0.00157, lambda=0.0122` | 0,9992 | 0,9994 | 0,9988 | **0,9991 ± 0,0002** | 0,99999 | 90,75 |
| XGBoost | Grid Search | `n_estimators=300, max_depth=6, lr=0.1` | 0,9991 | 0,9992 | 0,9988 | 0,9990 ± 0,0002 | 0,99999 | 73,63 |
| XGBoost | Baseline (défaut) | `n_estimators=100, max_depth=6` | 0,9990 | 0,9992 | 0,9987 | 0,9989 ± 0,0002 | 0,99998 | 2,96 |
| XGBoost | Random Search | `n_estimators=215, max_depth=8, lr=0.0433, subsample=0.749, colsample=0.733, min_child_weight=1, alpha=0.0201, lambda=0.0134` | 0,9990 | 0,9992 | 0,9986 | 0,9989 ± 0,0002 | 0,99999 | 84,06 |
| Random Forest | Baseline (défaut) | `n_estimators=100` | 0,9989 | 0,9993 | 0,9982 | 0,9988 ± 0,0002 | 0,99998 | 18,20 |
| XGBoost | Algorithme génétique (DEAP) | `n_estimators=156, max_depth=7, lr=0.110, subsample=0.702, colsample=0.918, min_child_weight=4, alpha=0.00295, lambda=0.00376` | 0,9987 | 0,9989 | 0,9983 | 0,9986 ± 0,0002 | 0,99999 | 65,09 |
| Arbre de décision | Baseline (défaut) | `criterion='gini'` | 0,9982 | 0,9981 | 0,9980 | 0,9980 ± 0,0003 | 0,9982 | 3,07 |
| KNN | Baseline (défaut) | `n_neighbors=5` | 0,9962 | 0,9963 | 0,9956 | 0,9959 ± 0,0003 | 0,9992 | 42,14 |
| Régression logistique | Baseline (défaut) | `max_iter=1000` | 0,9705 | 0,9757 | 0,9605 | 0,9681 ± 0,0015 | 0,9959 | 5,23 |

*Note : `lr` = `learning_rate`, `colsample` = `colsample_bytree`, `alpha` = `reg_alpha`, `lambda` = `reg_lambda`. Les temps sont mesurés sur la machine d'exécution, validation croisée complète incluse. Le cache disque de prétraitement ne mémorise que les transformeurs ajustés sur un même pli d'entraînement ; il ne modifie ni les scores ni la sélection. DEAP a réalisé 15 évaluations effectives avec une population de 5 individus sur 3 générations.*

### Lecture des résultats de validation croisée

- Les scores sont très serrés : l'écart entre le meilleur F1 (0,9991 pour Optuna) et la baseline XGBoost (0,9989) est de **0,0002**, du même ordre que l'écart-type entre plis. À l'intérieur de `KDDTrain+`, toutes les méthodes d'optimisation convergent donc vers une performance quasi identique.
- Optuna obtient le meilleur F1 moyen, suivi de Grid Search, de la baseline XGBoost et de Random Search. DEAP est légèrement en retrait (0,9986).
- Le coût de recherche varie fortement : **2,96 s** pour la baseline XGBoost, **65,09 s** pour DEAP, **73,63 s** pour Grid Search, **84,06 s** pour Random Search et **90,75 s** pour Optuna.
- Random Search et Optuna ont pourtant le même budget (20 évaluations) et le même espace de recherche. L'écart de temps observe donc surtout la surcharge d'Optuna (création des essais, échantillonnage TPE, journalisation), pas un budget différent.
- La régression logistique est nettement décrochée (F1 de 0,9681), ce qui confirme que les frontières de décision de NSL-KDD sont fortement non linéaires.

### Choix du champion

Le champion est **XGBoost optimisé par Optuna (TPE)**, avec :

```text
n_estimators=161, max_depth=9, learning_rate=0.12,
subsample=0.9251, colsample_bytree=0.7068, min_child_weight=1,
reg_alpha=0.001568, reg_lambda=0.01221
```

Ce choix repose exclusivement sur le F1 moyen de validation croisée. `KDDTest+` n'a pas été consulté pour départager les modèles.

---

## 3. Évaluation finale sur `KDDTest+` (une seule fois)

Le champion est réentraîné sur l'intégralité de `KDDTrain+` (pipeline compris), puis évalué une seule fois sur les 22 544 flux de `KDDTest+`.

| Métrique | Valeur sur `KDDTest+` | Valeur en validation croisée |
|:---|:---:|:---:|
| Accuracy | 0,7962 | 0,9992 |
| Précision (Attaque) | 0,9689 | 0,9994 |
| Rappel (Attaque) | 0,6633 | 0,9988 |
| F1-score (Attaque) | **0,7875** | 0,9991 |
| ROC-AUC | 0,9702 | 0,99999 |
| Taux de faux positifs (FPR) | 0,0281 (273 / 9 711) | non calculé |
| Taux de faux négatifs (FNR) | 0,3367 (4 321 / 12 833) | non calculé |
| Latence par flux | 12,67 µs/flux | non calculé |

**Matrice de confusion :**

| | Prédit Normal | Prédit Attaque |
|:---|:---:|:---:|
| **Réel Normal** | 9 438 (TN) | 273 (FP) |
| **Réel Attaque** | 4 321 (FN) | 8 512 (TP) |

Le modèle est très précis lorsqu'il alerte (96,89 %), mais il manque **33,67 % des attaques** du test officiel. Le FPR reste faible (2,81 %), ce qui montre que le problème n'est pas un excès de fausses alertes mais une difficulté à reconnaître des attaques nouvelles ou très minoritaires.

### 3.1 Taux de détection par catégorie

| Catégorie | Flux dans `KDDTest+` | Détectés / corrects | Taux |
|:---|:---:|:---:|:---:|
| Normal | 9 711 | 9 438 corrects | 97,19 % de classification correcte |
| DoS | 7 458 | 6 453 | 86,52 % |
| Probe | 2 421 | 1 874 | 77,41 % |
| R2L | 2 887 | 175 | 6,06 % |
| U2R | 67 | 10 | 14,93 % |

Les attaques **R2L** et **U2R** sont très mal détectées. Elles sont pourtant minoritaires dans `KDDTrain+` (995 flux R2L et 52 flux U2R), et le test en contient beaucoup plus (2 887 R2L et 67 U2R), avec des types nouveaux.

### 3.2 Attaques vues au train vs attaques nouvelles

| Statut | Flux dans `KDDTest+` | Détectées | Taux de détection |
|:---|:---:|:---:|:---:|
| Attaques vues au train | 9 083 | 7 020 | 77,29 % |
| Attaques nouvelles (absentes du train) | 3 750 | 1 492 | 39,79 % |

Le modèle détecte **77,29 %** des attaques dont le type était présent dans le train, mais seulement **39,79 %** des attaques nouvelles. C'est le principal facteur d'écart entre la validation croisée et le test officiel.

Détail par catégorie et par statut :

| Catégorie | Statut | Flux | Détectées | Taux |
|:---|:---|:---:|:---:|:---:|
| DoS | Vue | 5 741 | 5 739 | 99,97 % |
| DoS | Nouvelle | 1 717 | 714 | 41,58 % |
| Probe | Vue | 1 106 | 1 106 | 100,00 % |
| Probe | Nouvelle | 1 315 | 768 | 58,40 % |
| R2L | Vue | 2 199 | 170 | 7,73 % |
| R2L | Nouvelle | 688 | 5 | 0,73 % |
| U2R | Vue | 37 | 5 | 13,51 % |
| U2R | Nouvelle | 30 | 5 | 16,67 % |

### 3.3 Interprétation de l'écart validation croisée / test

L'écart entre un F1 de **0,9991** en validation croisée et **0,7875** sur `KDDTest+` peut surprendre. Il s'explique par plusieurs facteurs, tous liés au protocole officiel :

1. **Attaques nouvelles :** 17 types d'attaque du test n'existent pas dans le train. Un modèle supervisé ne peut pas apprendre leur signature exacte ; il doit généraliser à partir de comportements proches.
2. **Décalage de distribution :** les proportions de familles diffèrent fortement. Le train contient 46,54 % d'attaques, le test 56,92 %, avec beaucoup plus de R2L dans le test.
3. **Validation croisée interne :** les 5 plis sont tirés dans `KDDTrain+`, où les mêmes types d'attaque et des motifs très proches se retrouvent dans les plis d'entraînement et de validation. Les scores CV sont donc optimistes par construction, même si le pipeline est réajusté à chaque pli.
4. **Classes minoritaires :** R2L et U2R restent très rares dans le train, alors qu'elles pèsent davantage dans le test.

En production, c'est bien le score sur `KDDTest+` qu'il faut retenir, et non le score de validation croisée.

---

## 4. Interprétabilité SHAP

L'analyse SHAP est calculée avec `TreeExplainer` sur un échantillon de 2 000 flux de `KDDTest+`, après le prétraitement du champion. Les variables ayant le plus fort impact moyen absolu sont :

| Rang | Variable | Impact moyen absolu |
|:---:|:---|:---:|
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

Le volume échangé (`src_bytes`, `dst_bytes`), les compteurs d'hôtes/services (`dst_host_srv_count`, `count`, `dst_host_same_srv_rate`) et le service (`service_private`, `service_http`) dominent. Le diagramme SHAP complet est disponible dans `figures/figure7_shap_summary.png`.

---

## 5. Figures

| Figure | Contenu |
|:---|:---|
| `figures/figure1_dataset_overview.png` | Aperçu EDA : classes, familles, top types d'attaque, attaques vues/nouvelles |
| `figures/figure2_f1_scores.png` | F1 moyen ± écart-type des neuf expériences |
| `figures/figure3_optuna_progression.png` | Progression d'Optuna sur ses 20 essais |
| `figures/figure4_search_time_vs_f1.png` | Compromis temps de recherche / F1 |
| `figures/figure5_confusion_matrix.png` | Matrice de confusion sur `KDDTest+` (effectifs et taux) |
| `figures/figure6_roc_curve.png` | Courbe ROC sur `KDDTest+` |
| `figures/figure7_shap_summary.png` | Résumé SHAP du modèle champion |
| `figures/figure8_detection_by_category.png` | Taux de détection par catégorie |
| `figures/figure9_seen_vs_novel.png` | Attaques vues au train vs attaques nouvelles |

---

## 6. Structure du dépôt

```text
.
├── data/
│   ├── KDDTrain+.txt                     # Découpage officiel d'entraînement (125 973 flux)
│   ├── KDDTest+.txt                      # Découpage officiel de test (22 544 flux)
│   ├── nsl_kdd_train_clean.parquet       # Train nettoyé + métadonnées d'attaque
│   └── nsl_kdd_test_clean.parquet        # Test nettoyé + métadonnées d'attaque
├── figures/                              # Figures générées par les notebooks/scripts
├── models/
│   └── ids_nslkdd_champion.joblib        # Pipeline complet du champion (prétraitement + XGBoost)
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb         # EDA, audit d'intégrité, nettoyage
│   └── 02_preprocessing_and_baselines.ipynb  # Pipeline, baselines, optimisation, test, SHAP
├── report/
│   ├── RAPPORT_TECHNIQUE.md              # Rapport technique complet (NSL-KDD)
│   └── Rapport_DataMining_NIDS.pdf       # Version PDF générée depuis le Markdown
├── results/
│   ├── cv_experiments.csv                # Résultats CV des neuf expériences
│   ├── final_metrics.json                # Métriques finales sur KDDTest+
│   ├── detection_by_category.csv         # Taux par catégorie
│   ├── detection_seen_vs_novel.csv       # Attaques vues vs nouvelles
│   ├── detection_by_category_status.csv  # Détail catégorie × statut
│   └── shap_importance.csv               # Importance SHAP moyenne absolue
├── scripts/
│   ├── 01_eda_and_cleaning.py            # Version script du Notebook 01
│   ├── 02_preprocessing_and_baselines.py # Version script du Notebook 02
│   ├── build_notebooks.py                # Génération des notebooks depuis les scripts
│   └── build_report.py                   # Génération du rapport PDF depuis le Markdown
├── src/
│   ├── __init__.py
│   └── nslkdd.py                         # Constantes, chargement, mapping, transformeurs, pipeline
├── predict.py                            # Inférence sur fichiers 41/42/43 colonnes
├── requirements.txt                      # Dépendances du pipeline de machine learning
├── requirements-report.txt               # Dépendances optionnelles du rapport PDF
├── .gitignore
├── LICENSE
└── README.md
```

Le rapport technique complet est disponible dans `report/RAPPORT_TECHNIQUE.md` et `report/Rapport_DataMining_NIDS.pdf`. Le dossier `docs/` contient des documents de cadrage antérieurs, sans incidence sur le pipeline.

---

## 7. Installation et reproduction

### 7.1 Environnement Python

Python 3.11 ou supérieur est recommandé.

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\Activate.ps1    # Windows PowerShell

pip install -r requirements.txt
```

### 7.2 Données

Placer les fichiers officiels dans `data/` :

```text
data/KDDTrain+.txt
data/KDDTest+.txt
```

Ils sont déjà présents dans ce dépôt.

### 7.3 Exécution complète

Deux voies équivalentes sont fournies : les notebooks (avec sorties déjà exécutées) et les scripts.

**Avec les notebooks :**

```bash
jupyter lab
```

1. Exécuter `notebooks/01_eda_and_cleaning.ipynb` pour l'EDA et la génération des fichiers Parquet.
2. Exécuter `notebooks/02_preprocessing_and_baselines.ipynb` pour le pipeline, les baselines, les optimisations, l'évaluation finale et SHAP.

**Avec les scripts :**

```bash
python scripts/01_eda_and_cleaning.py
python scripts/02_preprocessing_and_baselines.py
```

Les scripts produisent les mêmes fichiers que les notebooks (`data/*.parquet`, `results/*`, `figures/*`, `models/ids_nslkdd_champion.joblib`).

### 7.4 Inférence avec `predict.py`

Le script accepte un fichier de **41, 42 ou 43 colonnes**, avec ou sans en-tête, aux formats `.txt`, `.csv` ou `.parquet` :

- 41 colonnes : variables seules ;
- 42 colonnes : variables + `label` ;
- 43 colonnes : variables + `label` + `difficulty` (la difficulté est ignorée).

```bash
# Démonstration sur un échantillon de KDDTest+
python predict.py

# Inférence sur un fichier externe
python predict.py --file data/KDDTest+.txt

# Écriture des prédictions dans un CSV
python predict.py --file mon_fichier.csv --output predictions.csv

# Seuil de décision personnalisé
python predict.py --file mon_fichier.csv --threshold 0.7
```

Si le label est présent, le script affiche l'accuracy, la précision, le rappel, le F1, le FPR, le FNR et les taux de détection par catégorie.

### 7.5 Génération du rapport PDF

Le rapport est rédigé en Markdown dans `report/RAPPORT_TECHNIQUE.md`. Sa version PDF est produite avec les dépendances optionnelles de `requirements-report.txt` :

```bash
pip install -r requirements-report.txt
python scripts/build_report.py
```

Le script met à jour `report/Rapport_DataMining_NIDS.pdf` en conservant les figures du dossier `figures/`.

---

## 8. Note sur la comparabilité avec UNSW-NB15

Les scores obtenus ici **ne sont pas comparables** aux résultats UNSW-NB15 parfois cités dans d'anciens documents du dépôt :

- NSL-KDD et UNSW-NB15 sont deux jeux différents, avec des variables, des familles d'attaque et des protocoles de collecte différents.
- L'étude NSL-KDD utilise le **découpage officiel** `KDDTrain+` / `KDDTest+`. `KDDTest+` contient 17 types d'attaque absents du train, ce qui rend l'évaluation volontairement plus difficile qu'un split aléatoire.
- Un split aléatoire de `KDDTrain+` produirait des scores très élevés, proches de la validation croisée (F1 ≈ 0,999), parce que les mêmes types d'attaque et des motifs proches se retrouvent des deux côtés du split. Ce chiffre ne mesure pas la capacité à détecter des attaques nouvelles.
- Le score de référence de ce dépôt est donc le **F1 de 0,7875 sur `KDDTest+`**, avec un rappel de 0,6633 et un taux de détection de 0,3979 sur les attaques nouvelles. Il ne doit pas être mis en regard direct des anciens scores UNSW-NB15 (F1 ≈ 0,92), qui reposaient sur un autre jeu et un autre découpage.

---

## Auteurs et affiliation

- **MANSOUR Abderezak**
- **MAMOUNI Badreddine**

4ᵉ année d'ingéniorat d'État en Informatique, spécialité Génie Logiciel  
Faculté des Sciences Exactes, Département d'Informatique  
Université de Béjaïa — Décembre 2026
