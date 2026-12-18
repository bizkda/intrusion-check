# NIDS — Optimisation d'hyperparamètres sur NSL-KDD

## Sujet et objectif
Ce projet applique le Data Mining à la **détection d'intrusions réseau** (contexte Sécurité). Il compare des modèles de classification puis étudie l'effet de plusieurs méthodes d'optimisation d'hyperparamètres sur XGBoost.

## Démarche
1. Charger les partitions officielles `KDDTrain+` et `KDDTest+` de NSL-KDD.
2. Nettoyer les données et construire la cible binaire Normal/Attaque.
3. Prétraiter dans un pipeline sans fuite : encodage, standardisation, filtrage de corrélation et sélection de variables.
4. Comparer trois algorithmes avec leurs paramètres par défaut : Decision Tree, Random Forest et XGBoost.
5. Optimiser XGBoost par **Grid Search**, **Random Search** et **Optuna/TPE**.
6. Comparer F1-score moyen, dispersion et temps de recherche sur validation croisée stratifiée à 5 plis.
7. Choisir le champion uniquement sur `KDDTrain+`, puis effectuer une évaluation finale unique sur `KDDTest+`.

## Résultats
Tableaux dans `results/`, figures dans `figures/`, rapport dans `reports/RAPPORT.md`. Champion en CV : XGBoost + Grid Search (F1 CV 0,9990). Sur `KDDTest+`, F1 = 0,79 (0,805 pour le baseline XGBoost) : l'optimisation n'améliore pas le test par rapport au baseline XGBoost (voir `results/test_comparison.csv`).

## Arborescence
- `data/` : données NSL-KDD brutes et nettoyées
- `notebooks/01_eda_and_cleaning.ipynb` : exploration et nettoyage
- `notebooks/02_preprocessing_baselines_optimisation_evaluation.ipynb` : pipeline, baselines, optimisations, évaluation finale
- `notebooks/03_prediction_demo.ipynb` : démonstration de prédiction avec le modèle champion
- `src/nslkdd.py` : fonctions et transformateurs du dataset
- `reports/` : rapport final
- `models/` : modèle champion sauvegardé
- `results/` : tableaux de résultats et métriques finales
- `figures/` : graphiques d'évaluation

## Installation et exécution
```bash
conda env create -f environment.yml && conda activate intrusion-detection
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing_baselines_optimisation_evaluation.ipynb
```
Les données sont incluses dans `data/` (`KDDTrain+.txt`, `KDDTest+.txt`). Lancer depuis la racine du projet.
