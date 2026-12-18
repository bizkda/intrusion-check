# NIDS — Optimisation d'hyperparamètres sur NSL-KDD

Projet de Data Mining : détection d'intrusions réseau en classification binaire
(Normal / Attaque) sur le découpage officiel NSL-KDD `KDDTrain+` / `KDDTest+`.
Le rapport final est disponible dans **`reports/rapport.pdf`**.

## Installation

Depuis la racine du projet, avec Conda (environnement recommandé) :

```bash
conda env create -f environment.yml
conda activate intrusion-detection
```

Sinon, avec `pip` :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

Toujours lancer les commandes depuis la racine du projet.

### 1. Lire le rapport

Ouvrir `reports/rapport.pdf`.

### 2. Exécuter les notebooks

Dans Jupyter, ouvrir les notebooks dans l'ordre :

1. `notebooks/01_eda_and_cleaning.ipynb` — exploration et nettoyage des données ;
2. `notebooks/02_preprocessing_baselines_optimisation_evaluation.ipynb` — pipeline,
   baselines, optimisation des hyperparamètres et évaluation sur `KDDTest+` ;
   ce notebook entraîne et sauvegarde le modèle champion ;
3. `notebooks/03_prediction_demo.ipynb` — démonstration de prédiction avec le
   modèle sauvegardé.

Ils peuvent aussi être exécutés en ligne de commande :

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_cleaning.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing_baselines_optimisation_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_prediction_demo.ipynb
```

### 3. Relancer les expériences complémentaires

Le script suivant recalcule la validation groupée, la validation croisée répétée
avec tests de Wilcoxon, l'ajustement du seuil et la pondération des familles rares
(environ 3 à 4 minutes) :

```bash
python scripts/ameliorations.py
```

### 4. Utiliser le modèle champion dans son propre code

```python
import joblib

from src.nslkdd import add_attack_metadata, read_nslkdd_file, xy_from_dataframe

artifact = joblib.load("models/ids_nslkdd_champion.joblib")
pipeline = artifact["pipeline"]

df = add_attack_metadata(read_nslkdd_file("data/KDDTest+.txt"))
X, _ = xy_from_dataframe(df)

predictions = pipeline.predict(X)          # 0 = Normal, 1 = Attaque
probabilites = pipeline.predict_proba(X)[:, 1]
```

## Arborescence

- `data/` : jeux NSL-KDD bruts et versions nettoyées (Parquet) ;
- `notebooks/` : exploration, pipeline complet et démonstration de prédiction ;
- `src/nslkdd.py` : fonctions de chargement, de prétraitement et du pipeline ;
- `scripts/ameliorations.py` : expériences complémentaires ;
- `models/ids_nslkdd_champion.joblib` : modèle champion sauvegardé ;
- `results/` : résultats des expériences (CSV et métriques JSON) ;
- `figures/` : figures du rapport ;
- `reports/rapport.pdf` : rapport final.
