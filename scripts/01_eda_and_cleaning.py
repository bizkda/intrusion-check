# -*- coding: utf-8 -*-
# %% [markdown]
# # Projet Data Mining : Détection d'Intrusions Réseau (NIDS)
# ## Notebook 01 : Exploration des Données (EDA) & Nettoyage — NSL-KDD
#
# ---
# ### Informations générales
# - **Auteurs :** MANSOUR Abderezak & MAMOUNI Badreddine
# - **Formation :** 4ᵉ année d'ingéniorat, Génie Logiciel — Université de Béjaïa
# - **Module :** Data Mining & Apprentissage Automatique
# - **Jeu de données :** NSL-KDD (`KDDTrain+.txt` / `KDDTest+.txt`)
# - **Objectif :** explorer le découpage officiel, vérifier l'intégrité des données,
#   analyser les classes et les familles d'attaque, puis produire les fichiers
#   nettoyés utilisés par le Notebook 02.
#
# Le découpage officiel est conservé : `KDDTrain+.txt` sert à l'apprentissage et
# à la validation croisée, `KDDTest+.txt` reste isolé pour l'évaluation finale.
# ---

# %%
import os
import sys
from pathlib import Path

import numpy as np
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

# Racine du dépôt, que le script soit exécuté depuis la racine ou notebooks/.
ROOT = Path.cwd()
if not (ROOT / "data").exists() and (ROOT.parent / "data").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.nslkdd import (
    ATTACK_CATEGORIES,
    FEATURE_COLUMNS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_COLUMNS,
    load_official_dataset,
    xy_from_dataframe,
)

try:
    from IPython.display import display
except ImportError:  # exécution en script pur
    display = print

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 120
pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 160)

print("✔ Bibliothèques chargées et chemins configurés.")

# %% [markdown]
# ## 1. Chargement du découpage officiel NSL-KDD
#
# Les fichiers officiels n'ont pas d'en-tête et contiennent 43 colonnes :
# 41 variables, puis `label` et `difficulty`. Le module `src.nslkdd` attribue
# les noms officiels, supprime `difficulty` et crée :
# - `label_binary` : 1 si le type d'attaque est différent de `normal`, sinon 0 ;
# - `attack_type` : le type d'attaque d'origine ;
# - `attack_category` : la famille (Normal, DoS, Probe, R2L, U2R).

# %%
train_path = ROOT / "data" / "KDDTrain+.txt"
test_path = ROOT / "data" / "KDDTest+.txt"
train, test = load_official_dataset(str(ROOT / "data"))

print(f"KDDTrain+ : {train.shape[0]:,} lignes × {train.shape[1]} colonnes (après enrichissement)")
print(f"KDDTest+  : {test.shape[0]:,} lignes × {test.shape[1]} colonnes (après enrichissement)")
display(train.head(3))

# %% [markdown]
# ## 2. Structure et typologie des variables

# %%
summary = pd.DataFrame(
    {
        "Type": ["Numériques", "Catégorielles", "Colonne constante supprimée"],
        "Nombre": [len(NUMERIC_FEATURES), len(CATEGORICAL_COLUMNS), 1],
        "Colonnes": [
            ", ".join(NUMERIC_FEATURES[:8]) + ", ...",
            ", ".join(CATEGORICAL_COLUMNS),
            "num_outbound_cmds",
        ],
    }
)
display(summary)
print("Variables utilisées après suppression de num_outbound_cmds :", len(MODEL_FEATURES))
print("Variables catégorielles :", CATEGORICAL_COLUMNS)

# %% [markdown]
# ## 3. Distribution binaire normal / attaque
#
# Le jeu d'entraînement contient 46,5 % d'attaques, le jeu de test 56,9 %.
# Les proportions diffèrent volontairement : le test officiel n'est pas un
# échantillon aléatoire du train, il contient des attaques nouvelles.

# %%
def class_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    counts = df["label_binary"].value_counts().sort_index()
    pcts = df["label_binary"].value_counts(normalize=True).sort_index() * 100
    return pd.DataFrame(
        {
            "Jeu": name,
            "Normal (0)": [int(counts.get(0, 0))],
            "Attaque (1)": [int(counts.get(1, 0))],
            "Part attaques (%)": [round(float(pcts.get(1, 0.0)), 2)],
        }
    )


class_summary = pd.concat(
    [class_table(train, "KDDTrain+"), class_table(test, "KDDTest+")],
    ignore_index=True,
)
display(class_summary)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (name, df) in zip(axes, [("KDDTrain+", train), ("KDDTest+", test)]):
    counts = df["label_binary"].value_counts().sort_index()
    bars = ax.bar(["Normal (0)", "Attaque (1)"], [counts.get(0, 0), counts.get(1, 0)],
                  color=["#2b5c8f", "#d9534f"], edgecolor="black", alpha=0.88)
    ax.set_title(f"Distribution des classes — {name}", fontweight="bold")
    ax.set_ylabel("Nombre de flux")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Familles d'attaque et types présents dans chaque partition
#
# NSL-KDD regroupe les attaques en quatre familles : **DoS**, **Probe**, **R2L**
# et **U2R**. Le mapping complet couvre les 39 types d'attaque (22 dans le
# train, 37 dans le test), y compris les 17 types qui n'apparaissent que dans
# `KDDTest+`.

# %%
def category_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    counts = df["attack_category"].value_counts().reindex(ATTACK_CATEGORIES, fill_value=0)
    pcts = (counts / len(df) * 100).round(2)
    return pd.DataFrame({"Jeu": name, "Catégorie": counts.index, "Effectif": counts.values, "Part (%)": pcts.values})


category_summary = pd.concat(
    [category_table(train, "KDDTrain+"), category_table(test, "KDDTest+")],
    ignore_index=True,
)
display(category_summary)

fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(ATTACK_CATEGORIES))
width = 0.38
tr_counts = train["attack_category"].value_counts().reindex(ATTACK_CATEGORIES, fill_value=0)
te_counts = test["attack_category"].value_counts().reindex(ATTACK_CATEGORIES, fill_value=0)
ax.bar(x - width / 2, tr_counts.values, width, label="KDDTrain+", color="#2b5c8f", edgecolor="black")
ax.bar(x + width / 2, te_counts.values, width, label="KDDTest+", color="#d9534f", edgecolor="black")
ax.set_xticks(x)
ax.set_xticklabels(ATTACK_CATEGORIES)
ax.set_ylabel("Nombre de flux")
ax.set_title("Répartition des familles d'attaque", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.show()

# %%
train_types = train.loc[train["label_binary"] == 1, "attack_type"].value_counts()
test_types = test.loc[test["label_binary"] == 1, "attack_type"].value_counts()
attack_types = pd.DataFrame(
    {
        "Type d'attaque": sorted(set(train_types.index) | set(test_types.index)),
    }
)
attack_types["KDDTrain+"] = attack_types["Type d'attaque"].map(train_types).fillna(0).astype(int)
attack_types["KDDTest+"] = attack_types["Type d'attaque"].map(test_types).fillna(0).astype(int)
type_to_category = (
    pd.concat([train[["attack_type", "attack_category"]], test[["attack_type", "attack_category"]]])
    .drop_duplicates()
    .drop_duplicates("attack_type")
    .set_index("attack_type")["attack_category"]
)
attack_types["Catégorie"] = attack_types["Type d'attaque"].map(type_to_category)
attack_types = attack_types.sort_values(["Catégorie", "KDDTest+"], ascending=[True, False]).reset_index(drop=True)
display(attack_types)

# %% [markdown]
# ## 5. Protocoles, services et drapeaux TCP
#
# `protocol_type`, `service` et `flag` sont les trois variables catégorielles.
# Le service `-` (non identifié) est très fréquent, ce qui est courant dans les
# traces KDD.

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
for ax, col in zip(axes, CATEGORICAL_COLUMNS):
    top = train[col].value_counts().head(12)
    ax.barh(top.index[::-1], top.values[::-1], color="#2b5c8f", edgecolor="black", alpha=0.88)
    ax.set_title(f"Top {len(top)} — {col}", fontweight="bold")
    ax.set_xlabel("Nombre de flux (KDDTrain+)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Audit de qualité et intégrité
#
# Contrôles : valeurs manquantes, valeurs infinies, doublons exacts, colonnes
# constantes. NSL-KDD est un jeu déjà nettoyé ; l'audit le confirme.

# %%
def quality_audit(df: pd.DataFrame, name: str) -> dict:
    numeric_inf = np.isinf(df[NUMERIC_FEATURES].to_numpy(dtype=float)).sum()
    return {
        "Jeu": name,
        "Lignes": len(df),
        "Valeurs manquantes": int(df.isna().sum().sum()),
        "Valeurs infinies": int(numeric_inf),
        "Doublons exacts": int(df[FEATURE_COLUMNS + ["label"]].duplicated().sum()),
        "Colonnes constantes": ", ".join(
            [c for c in FEATURE_COLUMNS if df[c].nunique(dropna=False) <= 1]
        ) or "aucune",
    }


quality = pd.DataFrame([quality_audit(train, "KDDTrain+"), quality_audit(test, "KDDTest+")])
display(quality)

# %% [markdown]
# `num_outbound_cmds` vaut 0 pour tous les flux des deux partitions : c'est une
# variable constante, sans pouvoir discriminant. Elle est supprimée du modèle.

# %%
for name, df in [("KDDTrain+", train), ("KDDTest+", test)]:
    print(f"{name} — valeurs de num_outbound_cmds : {sorted(df['num_outbound_cmds'].unique())}")

# %% [markdown]
# ## 7. Comparaison train / test : ce qui rend KDDTest+ difficile
#
# Le test officiel contient des **types d'attaque absents du train**. Un modèle
# supervisé ne peut pas apprendre leur signature : il doit généraliser à partir
# de comportements proches. C'est la principale raison pour laquelle les scores
# sur KDDTest+ sont plus bas que sur un split aléatoire.

# %%
seen_attack_types = set(train.loc[train["label_binary"] == 1, "attack_type"])
test_attack_types = set(test.loc[test["label_binary"] == 1, "attack_type"])
novel_types = sorted(test_attack_types - seen_attack_types)
train_only_types = sorted(seen_attack_types - test_attack_types)

comparison = pd.DataFrame(
    {
        "Élément": [
            "Types d'attaque dans le train",
            "Types d'attaque dans le test",
            "Attaques vues au train",
            "Attaques nouvelles (absentes du train)",
            "Types présents uniquement dans le test",
            "Types présents uniquement dans le train",
        ],
        "Valeur": [
            len(seen_attack_types),
            len(test_attack_types),
            int(test.loc[test["attack_type"].isin(seen_attack_types), "label_binary"].sum()),
            int(test.loc[~test["attack_type"].isin(seen_attack_types), "label_binary"].sum()),
            ", ".join(novel_types),
            ", ".join(train_only_types),
        ],
    }
)
display(comparison)

novel_detail = (
    test.loc[test["attack_type"].isin(novel_types), ["attack_type", "attack_category"]]
    .value_counts()
    .rename("Effectif")
    .reset_index()
    .sort_values("Effectif", ascending=False)
)
display(novel_detail)

# %%
fig, ax = plt.subplots(figsize=(11, 5))
plot_df = novel_detail.sort_values("Effectif")
ax.barh(plot_df["attack_type"] + " (" + plot_df["attack_category"] + ")",
        plot_df["Effectif"], color="#d9534f", edgecolor="black", alpha=0.88)
ax.set_xlabel("Nombre de flux dans KDDTest+")
ax.set_title("Les 17 types d'attaque absents de KDDTrain+", fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Corrélations entre variables numériques
#
# La matrice complète est difficile à lire. On affiche les variables les plus
# corrélées en valeur absolue, pour justifier le filtre de corrélation (> 0,95)
# qui sera appliqué **dans chaque pli** du pipeline.

# %%
num_corr = train[NUMERIC_FEATURES].corr().abs()
upper = num_corr.where(np.triu(np.ones(num_corr.shape, dtype=bool), k=1))
high_pairs = (
    upper.stack()
    .sort_values(ascending=False)
    .head(20)
    .rename("Corrélation absolue")
    .reset_index()
    .rename(columns={"level_0": "Variable 1", "level_1": "Variable 2"})
)
display(high_pairs)

top_features = list(dict.fromkeys(high_pairs["Variable 1"].tolist()[:8] + high_pairs["Variable 2"].tolist()[:8]))
if len(top_features) > 1:
    plt.figure(figsize=(10, 8))
    sns.heatmap(train[top_features].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True)
    plt.title("Corrélations des variables les plus redondantes (KDDTrain+)", fontweight="bold")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 9. Sauvegarde des jeux nettoyés
#
# Les fichiers Parquet conservent les variables, la cible binaire et les
# métadonnées d'attaque (`attack_type`, `attack_category`) utiles à l'analyse
# finale. Ces métadonnées ne seront jamais utilisées comme variables d'entrée.

# %%
train_out = ROOT / "data" / "nsl_kdd_train_clean.parquet"
test_out = ROOT / "data" / "nsl_kdd_test_clean.parquet"
train.to_parquet(train_out, index=False)
test.to_parquet(test_out, index=False)

# Figure de synthèse de l'EDA.
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
counts = train["label_binary"].value_counts().sort_index()
axes[0, 0].bar(["Normal", "Attaque"], [counts.get(0, 0), counts.get(1, 0)], color=["#2b5c8f", "#d9534f"], edgecolor="black")
axes[0, 0].set_title("Classes — KDDTrain+", fontweight="bold")
axes[0, 0].set_ylabel("Flux")
axes[0, 1].bar(ATTACK_CATEGORIES, tr_counts.values, color=["#6c757d", "#d9534f", "#f0ad4e", "#5bc0de", "#5cb85c"], edgecolor="black")
axes[0, 1].set_title("Familles d'attaque — KDDTrain+", fontweight="bold")
top_types = train_types.head(10).sort_values()
axes[1, 0].barh(top_types.index, top_types.values, color="#2b5c8f", edgecolor="black")
axes[1, 0].set_title("Top 10 des types d'attaque — KDDTrain+", fontweight="bold")
axes[1, 1].bar(["Vues", "Nouvelles"], [comparison.loc[2, "Valeur"], comparison.loc[3, "Valeur"]], color=["#5cb85c", "#d9534f"], edgecolor="black")
axes[1, 1].set_title("Attaques du test : vues vs nouvelles", fontweight="bold")
axes[1, 1].set_ylabel("Flux")
for ax in axes.ravel():
    ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
fig.savefig(FIG_DIR / "figure1_dataset_overview.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"✔ Jeu d'entraînement nettoyé : {train_out} ({len(train):,} lignes)")
print(f"✔ Jeu de test nettoyé       : {test_out} ({len(test):,} lignes)")
print(f"✔ Figure de synthèse        : {FIG_DIR / 'figure1_dataset_overview.png'}")

# %% [markdown]
# ## 10. Bilan
#
# - Le découpage officiel est conservé : **125 973** flux pour l'entraînement,
#   **22 544** pour le test.
# - `difficulty` et la variable constante `num_outbound_cmds` sont supprimées.
# - La cible binaire est `1` pour toute attaque, `0` pour `normal`.
# - Les 39 types d'attaque sont couverts par le mapping vers DoS, Probe, R2L, U2R.
# - Le test contient **17 types d'attaque absents du train**, ce qui explique sa
#   difficulté et interdit de le comparer directement aux résultats UNSW-NB15.
# - Les fichiers nettoyés sont prêts pour le Notebook 02.
