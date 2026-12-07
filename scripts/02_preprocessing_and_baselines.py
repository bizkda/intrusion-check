# -*- coding: utf-8 -*-
# %% [markdown]
# # Projet Data Mining : Détection d'Intrusions Réseau (NIDS)
# ## Notebook 02 : Prétraitement sans fuite, baselines, optimisation & évaluation finale — NSL-KDD
#
# ---
# ### Informations du projet
# - **Auteurs :** MANSOUR Abderezak & MAMOUNI Badreddine
# - **Formation :** 4ᵉ année d'ingéniorat, Génie Logiciel — Université de Béjaïa
# - **Module :** Data Mining & Apprentissage Automatique
# - **Jeu de données :** NSL-KDD, découpage officiel `KDDTrain+` / `KDDTest+`
# - **Objectif :** comparer des baselines et quatre stratégies d'optimisation
#   d'hyperparamètres pour XGBoost, choisir le champion **uniquement sur la
#   validation croisée**, puis l'évaluer une seule fois sur `KDDTest+`.
#
# ### Protocole
# - Validation croisée stratifiée à 5 plis sur `KDDTrain+` uniquement.
# - Prétraitement complet dans un `Pipeline` : standardisation, One-Hot,
#   filtre de corrélation (> 0,95), sélection par importance Random Forest
#   (seuil 1e-4). Le pipeline est réajusté à chaque pli.
# - `KDDTest+` n'intervient ni dans la sélection des variables, ni dans la
#   recherche d'hyperparamètres, ni dans le choix du champion.
# - Métrique d'optimisation : F1-score de la classe Attaque.
# ---

# %%
import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd

# En script pur, on force un backend non interactif pour que plt.show() ne
# bloque pas. Dans un notebook, le backend inline de Jupyter est conservé.
try:
    get_ipython  # type: ignore[name-defined]
    IN_NOTEBOOK = True
except NameError:
    IN_NOTEBOOK = False

import matplotlib

if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path.cwd()
if not (ROOT / "data").exists() and (ROOT.parent / "data").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.nslkdd import (
    ATTACK_CATEGORIES,
    MODEL_FEATURES,
    RANDOM_STATE,
    SCORING_METRICS,
    build_pipeline,
    load_official_dataset,
    summarize_cv,
    xy_from_dataframe,
)

try:
    from IPython.display import display
except ImportError:  # exécution en script pur
    display = print

FIG_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
for directory in (FIG_DIR, MODELS_DIR, RESULTS_DIR):
    directory.mkdir(exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 120
pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 180)
optuna.logging.set_verbosity(optuna.logging.WARNING)

print("✔ Bibliothèques chargées.")
print(f"Racine du dépôt : {ROOT}")

# %% [markdown]
# ## 1. Chargement des jeux nettoyés et du découpage officiel
#
# Le Notebook 01 a produit les fichiers Parquet. S'ils sont absents, on recharge
# directement les fichiers officiels avec le même prétraitement de colonnes.

# %%
train_clean = ROOT / "data" / "nsl_kdd_train_clean.parquet"
test_clean = ROOT / "data" / "nsl_kdd_test_clean.parquet"
if train_clean.exists() and test_clean.exists():
    train = pd.read_parquet(train_clean)
    test = pd.read_parquet(test_clean)
    print("Jeux nettoyés chargés depuis les fichiers Parquet du Notebook 01.")
else:
    train, test = load_official_dataset(str(ROOT / "data"))
    print("Fichiers Parquet absents : chargement direct des fichiers officiels.")

X_train, y_train = xy_from_dataframe(train)
X_test, y_test = xy_from_dataframe(test)

print(f"Train : {X_train.shape[0]:,} flux × {X_train.shape[1]} variables")
print(f"Test  : {X_test.shape[0]:,} flux × {X_test.shape[1]} variables")
print(f"Part d'attaques dans le train : {y_train.mean() * 100:.2f} %")
print(f"Part d'attaques dans le test  : {y_test.mean() * 100:.2f} %")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {metric: metric for metric in SCORING_METRICS}

print("\nRépartition des familles dans le test :")
display(test["attack_category"].value_counts().reindex(ATTACK_CATEGORIES, fill_value=0).to_frame("Effectif"))

# %% [markdown]
# ## 2. Pipeline de prétraitement sans fuite
#
# Le pipeline contient quatre étapes, toutes ajustées sur les seules données
# d'entraînement du pli courant :
# 1. `StandardScaler` sur les 37 variables numériques ;
# 2. `OneHotEncoder(handle_unknown="ignore")` sur `protocol_type`, `service`, `flag` ;
# 3. `CorrelationFilter(threshold=0.95)` ;
# 4. `ImportanceSelector(threshold=1e-4)` avec un Random Forest.
#
# On ajuste une instance sur tout le train uniquement pour afficher les
# dimensions. Les expériences ci-dessous réajustent ce pipeline dans chaque pli.

# %%
reference_pipeline = build_pipeline(
    XGBClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1, eval_metric="logloss")
)
t0 = time.perf_counter()
reference_pipeline.fit(X_train, y_train)
print(f"Ajustement de référence sur tout le train : {time.perf_counter() - t0:.2f} s")

reference_pre = reference_pipeline.named_steps["preprocess"]
n_after_ohe = len(reference_pre.named_steps["features"].get_feature_names_out())
n_after_corr = len(reference_pre.named_steps["correlation"].selected_features_)
n_after_importance = len(reference_pre.named_steps["importance"].selected_features_)

preprocessing_summary = pd.DataFrame(
    {
        "Étape": ["Variables brutes utiles", "Après One-Hot", "Après filtre corrélation (> 0,95)", "Après importance RF (>= 1e-4)"],
        "Nombre de variables": [len(MODEL_FEATURES), n_after_ohe, n_after_corr, n_after_importance],
    }
)
display(preprocessing_summary)

importance_ref = reference_pre.named_steps["importance"].importance_table_.head(15)
display(importance_ref.to_frame("Importance RF"))

# %% [markdown]
# ## 3. Baselines en validation croisée stratifiée à 5 plis
#
# Cinq familles d'algorithmes sont évaluées avec leurs hyperparamètres par
# défaut : régression logistique, arbre de décision, KNN, Random Forest et
# XGBoost. Le SVM RBF est volontairement laissé en option : sur 125 973 flux,
# son coût de validation croisée serait prohibitif.

# %%
XGB_DEFAULTS = dict(random_state=RANDOM_STATE, n_jobs=1, eval_metric="logloss", verbosity=0)

baseline_models = {
    "Régression logistique": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Arbre de décision": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=1),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1),
    "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, **XGB_DEFAULTS),
}

baseline_labels = {
    "Régression logistique": "defaut (max_iter=1000)",
    "Arbre de décision": "defaut (criterion='gini')",
    "KNN (k=5)": "defaut (n_neighbors=5)",
    "Random Forest": "defaut (n_estimators=100)",
    "XGBoost": "defaut (n_estimators=100, max_depth=6)",
}

experiments: list[dict] = []
candidates: dict[int, object] = {}


def add_experiment(model_name: str, method: str, params_str: str, scores: dict, search_time: float, estimator) -> dict:
    """Ajoute une expérience au tableau et conserve l'estimateur candidat."""
    row = summarize_cv(scores, search_time)
    row.update(
        {
            "id": len(experiments),
            "Modèle": model_name,
            "Méthode": method,
            "Hyperparamètres": params_str,
            "f1_std": row["f1_std"],
        }
    )
    experiments.append(row)
    candidates[row["id"]] = clone(estimator)
    print(
        f"✔ {model_name} | {method} : F1 = {row['f1_mean']:.4f} ± {row['f1_std']:.4f} "
        f"en {search_time:.2f} s"
    )
    return row


def run_cv(estimator):
    """Validation croisée 5 plis d'un pipeline complet, réajusté par pli."""
    pipeline = build_pipeline(clone(estimator))
    t0 = time.perf_counter()
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score="raise",
    )
    return scores, time.perf_counter() - t0


baseline_start = time.perf_counter()
for name, estimator in baseline_models.items():
    scores, elapsed = run_cv(estimator)
    add_experiment(name, "Baseline (défaut)", baseline_labels[name], scores, elapsed, estimator)
print(f"\nTemps total des baselines : {time.perf_counter() - baseline_start:.2f} s")

# %% [markdown]
# ## 4. Optimisation des hyperparamètres de XGBoost
#
# Quatre stratégies partagent la même métrique (F1) et la même validation
# croisée. Random Search et Optuna utilisent **20 évaluations** et le même
# espace de recherche. Grid Search explore 18 combinaisons. DEAP fait évoluer
# 5 individus sur 3 générations, soit au plus 20 évaluations.
#
# L'espace commun est :
# `n_estimators` ∈ [100, 300], `max_depth` ∈ [3, 10],
# `learning_rate` ∈ [0.03, 0.15] (log), `subsample` ∈ [0.7, 1.0],
# `colsample_bytree` ∈ [0.7, 1.0], `min_child_weight` ∈ [1, 6],
# `reg_alpha` et `reg_lambda` ∈ [1e-3, 5] (log).

# %%
N_ITER = 20
N_TRIALS = 20


def format_params(params: dict) -> str:
    """Formate les hyperparamètres pour le tableau de synthèse."""
    keys = [
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
        "reg_alpha",
        "reg_lambda",
    ]
    parts = []
    for key in keys:
        if key not in params:
            continue
        value = params[key]
        if isinstance(value, (float, np.floating)):
            parts.append(f"{key}={value:.4g}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def xgb_from_params(params: dict) -> XGBClassifier:
    return XGBClassifier(**{**XGB_DEFAULTS, **params})


# %% [markdown]
# ### 4.1 Grid Search (18 combinaisons)

# %%
param_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [4, 6, 8],
    "classifier__learning_rate": [0.05, 0.1],
}
grid_pipeline = build_pipeline(XGBClassifier(**XGB_DEFAULTS))
t0 = time.perf_counter()
grid_search = GridSearchCV(
    estimator=grid_pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=False,
    verbose=0,
)
grid_search.fit(X_train, y_train)
grid_time = time.perf_counter() - t0
grid_best_params = {k.replace("classifier__", ""): v for k, v in grid_search.best_params_.items()}
print(f"Grid Search : meilleur F1 pendant la recherche = {grid_search.best_score_:.4f}")
print(f"Paramètres : {grid_best_params}")
print(f"Temps de recherche : {grid_time:.2f} s")

grid_scores, grid_eval_time = run_cv(xgb_from_params(grid_best_params))
add_experiment("XGBoost", "Grid Search", format_params(grid_best_params), grid_scores, grid_time, xgb_from_params(grid_best_params))

# %% [markdown]
# ### 4.2 Random Search (20 tirages)

# %%
param_distributions = {
    "classifier__n_estimators": randint(100, 301),
    "classifier__max_depth": randint(3, 11),
    "classifier__learning_rate": loguniform(0.03, 0.15),
    "classifier__subsample": uniform(0.7, 0.3),
    "classifier__colsample_bytree": uniform(0.7, 0.3),
    "classifier__min_child_weight": randint(1, 7),
    "classifier__reg_alpha": loguniform(1e-3, 5.0),
    "classifier__reg_lambda": loguniform(1e-3, 5.0),
}
random_pipeline = build_pipeline(XGBClassifier(**XGB_DEFAULTS))
t0 = time.perf_counter()
random_search = RandomizedSearchCV(
    estimator=random_pipeline,
    param_distributions=param_distributions,
    n_iter=N_ITER,
    scoring="f1",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    refit=False,
    verbose=0,
)
random_search.fit(X_train, y_train)
random_time = time.perf_counter() - t0
random_best_params = {k.replace("classifier__", ""): v for k, v in random_search.best_params_.items()}
print(f"Random Search : meilleur F1 pendant la recherche = {random_search.best_score_:.4f}")
print(f"Paramètres : {random_best_params}")
print(f"Temps de recherche : {random_time:.2f} s")

random_scores, random_eval_time = run_cv(xgb_from_params(random_best_params))
add_experiment("XGBoost", "Random Search", format_params(random_best_params), random_scores, random_time, xgb_from_params(random_best_params))

# %% [markdown]
# ### 4.3 Optuna (TPE, graine fixée, 20 essais)

# %%
def objective_xgb(trial: optuna.Trial) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 6),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
    }
    pipeline = build_pipeline(xgb_from_params(params))
    return float(cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1).mean())


def print_optuna_trial(study, trial):
    if trial.value is not None:
        print(f"Essai {trial.number + 1}/{N_TRIALS} — F1 = {trial.value:.4f} — meilleur = {study.best_value:.4f}")


t0 = time.perf_counter()
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study.optimize(objective_xgb, n_trials=N_TRIALS, callbacks=[print_optuna_trial])
optuna_time = time.perf_counter() - t0
optuna_best_params = dict(study.best_params)
print(f"Optuna : meilleur F1 pendant la recherche = {study.best_value:.4f}")
print(f"Paramètres : {optuna_best_params}")
print(f"Temps de recherche : {optuna_time:.2f} s")

optuna_scores, optuna_eval_time = run_cv(xgb_from_params(optuna_best_params))
add_experiment("XGBoost", "Optuna (TPE)", format_params(optuna_best_params), optuna_scores, optuna_time, xgb_from_params(optuna_best_params))

# %% [markdown]
# ### 4.4 Algorithme génétique (DEAP)
#
# Chaque individu est un vecteur de 8 gènes dans [0, 1], décodés vers l'espace
# de recherche commun. La sélection est un tournoi de taille 3, le croisement
# est un Blend (alpha=0,5) et la mutation est gaussienne (sigma=0,15).

# %%
from deap import algorithms, base, creator, tools

if "FitnessMax" in creator.__dict__:
    del creator.FitnessMax
if "Individual" in creator.__dict__:
    del creator.Individual
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)


def decode_genes(genes) -> dict:
    """Décode 8 gènes [0, 1] vers l'espace de recherche de XGBoost."""
    genes = np.clip(np.asarray(genes, dtype=float), 0.0, 1.0)
    log_lr = np.log10(0.03) + genes[2] * (np.log10(0.15) - np.log10(0.03))
    log_alpha = np.log10(1e-3) + genes[6] * (np.log10(5.0) - np.log10(1e-3))
    log_lambda = np.log10(1e-3) + genes[7] * (np.log10(5.0) - np.log10(1e-3))
    return {
        "n_estimators": int(round(100 + genes[0] * 200)),
        "max_depth": int(round(3 + genes[1] * 7)),
        "learning_rate": float(10 ** log_lr),
        "subsample": float(0.7 + genes[3] * 0.3),
        "colsample_bytree": float(0.7 + genes[4] * 0.3),
        "min_child_weight": int(round(1 + genes[5] * 5)),
        "reg_alpha": float(10 ** log_alpha),
        "reg_lambda": float(10 ** log_lambda),
    }


toolbox = base.Toolbox()
toolbox.register("attr_float", random.random)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_float, n=8)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

deap_eval_count = 0


def eval_ga(individual):
    global deap_eval_count
    deap_eval_count += 1
    params = decode_genes(individual)
    pipeline = build_pipeline(xgb_from_params(params))
    score = float(cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1).mean())
    print(f"Individu évalué #{deap_eval_count} — F1 = {score:.4f}")
    return (score,)


def mate_ga(ind1, ind2):
    tools.cxBlend(ind1, ind2, alpha=0.5)
    for individual in (ind1, ind2):
        for i in range(len(individual)):
            individual[i] = float(np.clip(individual[i], 0.0, 1.0))
    return ind1, ind2


def mutate_ga(individual):
    for i in range(len(individual)):
        if random.random() < 0.3:
            individual[i] = float(np.clip(individual[i] + random.gauss(0.0, 0.15), 0.0, 1.0))
    return (individual,)


toolbox.register("evaluate", eval_ga)
toolbox.register("mate", mate_ga)
toolbox.register("mutate", mutate_ga)
toolbox.register("select", tools.selTournament, tournsize=3)

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
t0 = time.perf_counter()
population = toolbox.population(n=5)
hall_of_fame = tools.HallOfFame(1)
algorithms.eaSimple(
    population,
    toolbox,
    cxpb=0.6,
    mutpb=0.3,
    ngen=3,
    halloffame=hall_of_fame,
    verbose=False,
)
deap_time = time.perf_counter() - t0
deap_best_params = decode_genes(hall_of_fame[0])
print(f"DEAP : meilleur F1 pendant la recherche = {hall_of_fame[0].fitness.values[0]:.4f}")
print(f"Paramètres : {deap_best_params}")
print(f"Évaluations effectives : {deap_eval_count}")
print(f"Temps de recherche : {deap_time:.2f} s")

deap_scores, deap_eval_time = run_cv(xgb_from_params(deap_best_params))
add_experiment("XGBoost", "Algorithme génétique (DEAP)", format_params(deap_best_params), deap_scores, deap_time, xgb_from_params(deap_best_params))

# %% [markdown]
# ## 5. Synthèse des expériences et choix du champion
#
# Le classement est fait **uniquement** sur le F1 moyen de validation croisée.
# En cas d'égalité, l'écart-type le plus faible est retenu. Le jeu de test n'est
# pas consulté pour ce choix.

# %%
experiments_df = pd.DataFrame(experiments)
experiments_df = experiments_df.sort_values(["f1_mean", "f1_std"], ascending=[False, True]).reset_index(drop=True)

display_columns = [
    "Modèle",
    "Méthode",
    "Hyperparamètres",
    "accuracy_mean",
    "accuracy_std",
    "precision_mean",
    "recall_mean",
    "f1_mean",
    "f1_std",
    "roc_auc_mean",
    "search_time_s",
]
experiments_df["F1 (moyenne ± écart-type)"] = experiments_df.apply(
    lambda row: f"{row['f1_mean']:.4f} ± {row['f1_std']:.4f}", axis=1
)
display(experiments_df[display_columns].rename(
    columns={
        "accuracy_mean": "Accuracy",
        "accuracy_std": "Accuracy (std)",
        "precision_mean": "Précision",
        "recall_mean": "Rappel",
        "f1_mean": "F1",
        "f1_std": "F1 (std)",
        "roc_auc_mean": "ROC-AUC",
        "search_time_s": "Temps (s)",
    }
))

experiments_df.drop(columns=["F1 (moyenne ± écart-type)"]).to_csv(
    RESULTS_DIR / "cv_experiments.csv", index=False
)

best_row = experiments_df.iloc[0]
best_id = int(best_row["id"])
best_estimator = candidates[best_id]
print(
    f"\nChampion retenu sur la CV : {best_row['Modèle']} | {best_row['Méthode']} "
    f"(F1 = {best_row['f1_mean']:.4f} ± {best_row['f1_std']:.4f})"
)
print(f"Hyperparamètres : {best_row['Hyperparamètres']}")

# %% [markdown]
# ### 5.1 Figures de comparaison

# %%
plot_df = experiments_df.iloc[::-1].copy()
labels = plot_df["Modèle"] + " — " + plot_df["Méthode"]
colors = ["#2b5c8f" if "Baseline" in method else "#2ca02c" for method in plot_df["Méthode"]]

fig, ax = plt.subplots(figsize=(11, 7))
ax.barh(labels, plot_df["f1_mean"], xerr=plot_df["f1_std"], color=colors, edgecolor="black", alpha=0.88, capsize=3)
for i, (score, std) in enumerate(zip(plot_df["f1_mean"], plot_df["f1_std"])):
    ax.text(score + std + 0.001, i, f"{score:.4f} ± {std:.4f}", va="center", fontsize=8.5)
ax.set_xlabel("F1-score de la classe Attaque (CV 5 plis, moyenne ± écart-type)")
ax.set_title("Comparaison des expériences — NSL-KDD", fontweight="bold")
ax.set_xlim(max(0.0, plot_df["f1_mean"].min() - 0.05), min(1.0, plot_df["f1_mean"].max() + 0.04))
ax.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "figure2_f1_scores.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
trial_numbers = np.arange(1, len(study.trials) + 1)
trial_values = np.array([t.value for t in study.trials], dtype=float)
best_so_far = np.maximum.accumulate(trial_values)

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(trial_numbers, trial_values, marker="o", linestyle=":", color="#7f7f7f", label="Score de l'essai")
ax.plot(trial_numbers, best_so_far, marker="s", linewidth=2.2, color="#d62728", label="Meilleur F1 cumulé")
ax.set_xticks(trial_numbers)
ax.set_xlabel("Essai Optuna (TPE)")
ax.set_ylabel("F1-score (CV 5 plis)")
ax.set_title("Progression d'Optuna sur 20 essais", fontweight="bold")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "figure3_optuna_progression.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(10, 6))
for _, row in experiments_df.iterrows():
    is_baseline = "Baseline" in row["Méthode"]
    ax.scatter(
        max(row["search_time_s"], 1e-3),
        row["f1_mean"],
        s=110,
        marker="o" if is_baseline else "^",
        color="#2b5c8f" if is_baseline else "#2ca02c",
        edgecolors="black",
        zorder=4,
    )
    short = f"{row['Modèle']} ({row['Méthode'].split(' ')[0]})"
    ax.annotate(short, (max(row["search_time_s"], 1e-3), row["f1_mean"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("Temps de recherche en secondes (échelle log)")
ax.set_ylabel("F1-score (CV 5 plis)")
ax.set_title("Compromis temps / performance", fontweight="bold")
ax.grid(True, which="both", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "figure4_search_time_vs_f1.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Entraînement final du champion et évaluation unique sur KDDTest+
#
# Le champion est réentraîné sur l'intégralité de `KDDTrain+` (pipeline de
# prétraitement inclus), puis évalué une seule fois sur `KDDTest+`.

# %%
champion_pipeline = build_pipeline(clone(best_estimator))
t0 = time.perf_counter()
champion_pipeline.fit(X_train, y_train)
train_time = time.perf_counter() - t0
print(f"Entraînement final : {train_time:.2f} s")

# Latence du pipeline complet (prétraitement + prédiction), répétée 3 fois.
latencies = []
for _ in range(3):
    t0 = time.perf_counter()
    y_pred = champion_pipeline.predict(X_test)
    y_proba = champion_pipeline.predict_proba(X_test)[:, 1]
    latencies.append(time.perf_counter() - t0)
latency_per_flow_us = float(np.median(latencies) / len(X_test) * 1e6)

tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)
fpr = fp / (fp + tn)
fnr = fn / (fn + tp)

final_metrics = {
    "champion": {
        "modele": best_row["Modèle"],
        "methode": best_row["Méthode"],
        "hyperparametres": best_row["Hyperparamètres"],
        "cv_f1_mean": float(best_row["f1_mean"]),
        "cv_f1_std": float(best_row["f1_std"]),
        "cv_accuracy_mean": float(best_row["accuracy_mean"]),
        "cv_precision_mean": float(best_row["precision_mean"]),
        "cv_recall_mean": float(best_row["recall_mean"]),
        "cv_roc_auc_mean": float(best_row["roc_auc_mean"]),
        "search_time_s": float(best_row["search_time_s"]),
    },
    "test": {
        "n_flux": int(len(X_test)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "vrais_negatifs": int(tn),
        "faux_positifs": int(fp),
        "faux_negatifs": int(fn),
        "vrais_positifs": int(tp),
        "latence_us_par_flux": latency_per_flow_us,
        "train_time_s": float(train_time),
        "n_variables_apres_selection": int(len(champion_pipeline.named_steps["preprocess"].named_steps["importance"].selected_features_)),
    },
}

print("=== ÉVALUATION FINALE SUR KDDTest+ (une seule fois) ===")
print(f"Accuracy    : {accuracy:.4f}")
print(f"Précision   : {precision:.4f}")
print(f"Rappel      : {recall:.4f}")
print(f"F1-score    : {f1:.4f}")
print(f"ROC-AUC     : {roc_auc:.4f}")
print(f"FPR         : {fpr:.4f} ({fp:,} faux positifs sur {tn + fp:,} flux normaux)")
print(f"FNR         : {fnr:.4f} ({fn:,} attaques manquées sur {tp + fn:,} attaques)")
print(f"Latence     : {latency_per_flow_us:.2f} µs/flux (pipeline complet)")
print("\nMatrice de confusion :")
print(pd.DataFrame([[tn, fp], [fn, tp]], index=["Réel Normal", "Réel Attaque"], columns=["Prédit Normal", "Prédit Attaque"]))
print("\nRapport détaillé :")
print(classification_report(y_test, y_pred, target_names=["Normal (0)", "Attaque (1)"], digits=4))

# %% [markdown]
# ## 7. Taux de détection par catégorie et par statut (vue / nouvelle)
#
# Le taux de détection d'une catégorie d'attaque est le rappel :
# `attaques de la catégorie détectées / attaques de la catégorie`.
# Pour la catégorie Normal, on reporte le taux de classification correcte
# (spécificité), c'est-à-dire les flux normaux non signalés.

# %%
category_rows = []
for category in ATTACK_CATEGORIES:
    mask = test["attack_category"].eq(category)
    n = int(mask.sum())
    if category == "Normal":
        detected = int(((y_pred == 0) & mask.to_numpy()).sum())
        metric = "Taux de classification correcte (spécificité)"
    else:
        detected = int(((y_pred == 1) & mask.to_numpy()).sum())
        metric = "Taux de détection (rappel)"
    category_rows.append(
        {
            "Catégorie": category,
            "Flux dans le test": n,
            "Détectés / corrects": detected,
            "Taux": detected / n if n else 0.0,
            "Métrique": metric,
        }
    )
category_df = pd.DataFrame(category_rows)
display(category_df.assign(Taux=lambda df: (df["Taux"] * 100).round(2)))
category_df.to_csv(RESULTS_DIR / "detection_by_category.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.8))
colors_cat = ["#6c757d", "#d9534f", "#f0ad4e", "#5bc0de", "#5cb85c"]
bars = ax.bar(category_df["Catégorie"], category_df["Taux"] * 100, color=colors_cat, edgecolor="black")
for bar, row in zip(bars, category_df.itertuples()):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{row.Taux * 100:.1f}%\n({row._3:,})", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, 112)
ax.set_ylabel("Taux de détection / classification correcte (%)")
ax.set_title("Performance par catégorie sur KDDTest+", fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "figure8_detection_by_category.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
seen_types = set(train.loc[train["label_binary"] == 1, "attack_type"])
attack_mask = test["label_binary"].eq(1).to_numpy()
novel_mask = attack_mask & ~test["attack_type"].isin(seen_types).to_numpy()
seen_mask = attack_mask & test["attack_type"].isin(seen_types).to_numpy()

status_rows = []
for label, mask in [
    ("Attaques vues au train", seen_mask),
    ("Attaques nouvelles (absentes du train)", novel_mask),
]:
    n = int(mask.sum())
    detected = int(((y_pred == 1) & mask).sum())
    status_rows.append(
        {
            "Statut": label,
            "Flux dans le test": n,
            "Détectées": detected,
            "Taux de détection": detected / n if n else 0.0,
        }
    )
status_df = pd.DataFrame(status_rows)
display(status_df.assign(**{"Taux de détection": lambda df: (df["Taux de détection"] * 100).round(2)}))
status_df.to_csv(RESULTS_DIR / "detection_seen_vs_novel.csv", index=False)

# Détail par catégorie et par statut.
detail_rows = []
for category in ATTACK_CATEGORIES[1:]:
    for status_label, status_mask in [("Vue", seen_mask), ("Nouvelle", novel_mask)]:
        mask = status_mask & test["attack_category"].eq(category).to_numpy()
        n = int(mask.sum())
        if n == 0:
            continue
        detected = int(((y_pred == 1) & mask).sum())
        detail_rows.append(
            {
                "Catégorie": category,
                "Statut": status_label,
                "Flux": n,
                "Détectées": detected,
                "Taux de détection": detected / n,
            }
        )
detail_df = pd.DataFrame(detail_rows)
display(detail_df.assign(**{"Taux de détection": lambda df: (df["Taux de détection"] * 100).round(2)}))
detail_df.to_csv(RESULTS_DIR / "detection_by_category_status.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(status_df))
bars = ax.bar(x, status_df["Taux de détection"] * 100, color=["#5cb85c", "#d9534f"], edgecolor="black")
for bar, row in zip(bars, status_df.itertuples()):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{row._4 * 100:.1f}%\n({row._2:,} flux)", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(["Attaques vues au train", "Attaques nouvelles"])
ax.set_ylim(0, 112)
ax.set_ylabel("Taux de détection (%)")
ax.set_title("Généralisation aux attaques nouvelles", fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "figure9_seen_vs_novel.png", dpi=150, bbox_inches="tight")
plt.show()

final_metrics["detection_by_category"] = category_df.to_dict(orient="records")
final_metrics["detection_seen_vs_novel"] = status_df.to_dict(orient="records")
final_metrics["detection_by_category_status"] = detail_df.to_dict(orient="records")

# %% [markdown]
# ## 8. Matrice de confusion et courbe ROC

# %%
cm = np.array([[tn, fp], [fn, tp]])
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    ax=axes[0],
    xticklabels=["Prédit Normal (0)", "Prédit Attaque (1)"],
    yticklabels=["Réel Normal (0)", "Réel Attaque (1)"],
)
axes[0].set_title("Matrice de confusion — effectifs", fontweight="bold")
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".2%",
    cmap="Greens",
    cbar=False,
    ax=axes[1],
    xticklabels=["Prédit Normal (0)", "Prédit Attaque (1)"],
    yticklabels=["Réel Normal (0)", "Réel Attaque (1)"],
)
axes[1].set_title("Matrice de confusion — taux par classe réelle", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "figure5_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(7, 6))
RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax, name=f"{best_row['Modèle']} — {best_row['Méthode']}")
ax.plot([0, 1], [0, 1], "k--", label="Aléatoire (AUC = 0,50)")
ax.set_title(f"Courbe ROC sur KDDTest+ (AUC = {roc_auc:.4f})", fontweight="bold")
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "figure6_roc_curve.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Interprétabilité SHAP
#
# Les valeurs SHAP sont calculées avec `TreeExplainer` sur un échantillon de
# 2 000 flux de test, après le prétraitement du champion.

# %%
X_test_preprocessed = champion_pipeline.named_steps["preprocess"].transform(X_test)
X_shap_sample = X_test_preprocessed.sample(n=min(2000, len(X_test_preprocessed)), random_state=RANDOM_STATE)
explainer = shap.TreeExplainer(champion_pipeline.named_steps["classifier"])
shap_values = explainer.shap_values(X_shap_sample)
if isinstance(shap_values, list):
    shap_values = shap_values[1]
shap_values = np.asarray(shap_values)

shap_importance = pd.DataFrame(
    {
        "Variable": X_shap_sample.columns,
        "Impact moyen absolu": np.abs(shap_values).mean(axis=0),
    }
).sort_values("Impact moyen absolu", ascending=False)
shap_importance.to_csv(RESULTS_DIR / "shap_importance.csv", index=False)
display(shap_importance.head(15))

plt.figure()
shap.summary_plot(shap_values, X_shap_sample, max_display=15, show=False)
plt.title("SHAP — impact des variables sur la probabilité d'attaque", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "figure7_shap_summary.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"✔ Figure SHAP sauvegardée : {FIG_DIR / 'figure7_shap_summary.png'}")

# %% [markdown]
# ## 10. Sauvegarde du modèle champion et des résultats
#
# Le binaire contient le pipeline complet (prétraitement + XGBoost), les noms
# des variables d'entrée et les métadonnées de sélection. `predict.py` peut
# ainsi appliquer exactement le même prétraitement.

# %%
artifact = {
    "pipeline": champion_pipeline,
    "feature_columns": MODEL_FEATURES,
    "model_name": best_row["Modèle"],
    "method": best_row["Méthode"],
    "hyperparameters": best_row["Hyperparamètres"],
    "cv_f1_mean": float(best_row["f1_mean"]),
    "cv_f1_std": float(best_row["f1_std"]),
    "test_f1": float(f1),
    "test_roc_auc": float(roc_auc),
    "selected_features": champion_pipeline.named_steps["preprocess"].named_steps["importance"].selected_features_,
}
model_path = MODELS_DIR / "ids_nslkdd_champion.joblib"
joblib.dump(artifact, model_path)

final_metrics["modele_sauvegarde"] = str(model_path.relative_to(ROOT))
with open(RESULTS_DIR / "final_metrics.json", "w", encoding="utf-8") as handle:
    json.dump(final_metrics, handle, ensure_ascii=False, indent=2, default=float)

# Tableau lisible des résultats finaux.
final_table = pd.DataFrame(
    [
        ("Accuracy", accuracy),
        ("Précision (Attaque)", precision),
        ("Rappel (Attaque)", recall),
        ("F1-score (Attaque)", f1),
        ("ROC-AUC", roc_auc),
        ("FPR", fpr),
        ("FNR", fnr),
        ("Latence (µs/flux)", latency_per_flow_us),
    ],
    columns=["Métrique", "Valeur"],
)
display(final_table)

print(f"✔ Modèle sauvegardé : {model_path}")
print(f"✔ Résultats CSV/JSON : {RESULTS_DIR}")
print(f"✔ Figures : {FIG_DIR}")
print("\n=== FIN DU BENCHMARK NSL-KDD ===")
