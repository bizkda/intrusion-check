# -*- coding: utf-8 -*-
"""
Améliorations expérimentales sur NSL-KDD.

Ce script complète l'étude initiale (notebook 02) sur quatre points :
1. validation croisée groupée par type d'attaque (attaques inédites) ;
2. validation croisée répétée 2x5 plis et tests de Wilcoxon appariés ;
3. ajustement du seuil de décision à partir des probabilités hors-pli ;
4. pondération des familles rares (R2L, U2R) par échantillon.

Les résultats sont enregistrés dans `results/` et la figure comparant la
validation standard à la validation groupée dans `figures/`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RANDOM_STATE = 42
ATTACK_CATEGORIES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

import sys

sys.path.insert(0, str(ROOT))
from src.nslkdd import build_pipeline, xy_from_dataframe  # noqa: E402

XGB_DEFAULTS = dict(
    random_state=RANDOM_STATE,
    n_jobs=1,
    eval_metric="logloss",
    verbosity=0,
)


def make_configs() -> dict[tuple[str, str], object]:
    """Reconstruit les sept configurations de l'étude initiale."""
    return {
        ("Régression logistique", "Baseline (défaut)"): LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        ("Arbre de décision", "Baseline (défaut)"): DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        ("Random Forest", "Baseline (défaut)"): RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=1
        ),
        ("XGBoost", "Baseline (défaut)"): XGBClassifier(
            n_estimators=100, max_depth=6, **XGB_DEFAULTS
        ),
        ("XGBoost", "Grid Search"): XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            **XGB_DEFAULTS,
        ),
        ("XGBoost", "Random Search"): XGBClassifier(
            n_estimators=215,
            max_depth=8,
            learning_rate=0.043295334192546886,
            subsample=0.7493967559428825,
            colsample_bytree=0.733015577358303,
            min_child_weight=1,
            reg_alpha=0.020143810352642465,
            reg_lambda=0.013408393036007946,
            **XGB_DEFAULTS,
        ),
        ("XGBoost", "Optuna (TPE)"): XGBClassifier(
            n_estimators=113,
            max_depth=10,
            learning_rate=0.1419283262069553,
            subsample=0.9425192044349383,
            colsample_bytree=0.7913841307520112,
            min_child_weight=1,
            reg_alpha=0.33959199243313637,
            reg_lambda=0.042472797953697176,
            **XGB_DEFAULTS,
        ),
    }


def score_predictions(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def main() -> None:
    t_start = time.perf_counter()
    train = pd.read_parquet(ROOT / "data" / "nsl_kdd_train_clean.parquet")
    test = pd.read_parquet(ROOT / "data" / "nsl_kdd_test_clean.parquet")
    X_train, y_train = xy_from_dataframe(train)
    X_test, y_test = xy_from_dataframe(test)
    cv_experiments = pd.read_csv(RESULTS_DIR / "cv_experiments.csv")
    standard_f1 = {
        (row["Modèle"], row["Méthode"]): float(row["f1_mean"])
        for _, row in cv_experiments.iterrows()
    }
    configs = make_configs()

    # ------------------------------------------------------------------
    # 1. Validation croisée groupée par type d'attaque
    #    Les types d'attaque ne sont jamais partagés entre train et validation ;
    #    les flux normaux sont répartis en 5 groupes pour garder des plis équilibrés.
    # ------------------------------------------------------------------
    print("=== 1. Validation croisée groupée par type d'attaque ===")
    normal_idx = np.flatnonzero(y_train.to_numpy() == 0)
    groups = train["attack_type"].astype(str).to_numpy().copy()
    normal_groups = np.array([f"normal_{i % 5}" for i in range(len(normal_idx))])
    groups[normal_idx] = normal_groups
    cv_grouped = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(
            X_train, y_train, groups
        )
    )
    grouped_rows = []
    champion_oof_pred = None
    champion_oof_proba = None
    for (model_name, method), estimator in configs.items():
        t0 = time.perf_counter()
        oof_pred = np.empty(len(y_train), dtype=int)
        oof_proba = np.empty(len(y_train), dtype=float)
        fold_f1 = []
        for train_idx, val_idx in cv_grouped:
            pipe = build_pipeline(clone(estimator), use_cache=True)
            pipe.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            pred = pipe.predict(X_train.iloc[val_idx])
            proba = pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
            oof_pred[val_idx] = pred
            oof_proba[val_idx] = proba
            fold_f1.append(f1_score(y_train.iloc[val_idx], pred))
        metrics = score_predictions(y_train, oof_pred, oof_proba)
        grouped_rows.append(
            {
                "Modèle": model_name,
                "Méthode": method,
                "F1 CV standard": standard_f1.get((model_name, method), np.nan),
                "F1 groupé (moyenne)": float(np.mean(fold_f1)),
                "F1 groupé (écart-type)": float(np.std(fold_f1)),
                "F1 groupé (OOF)": metrics["f1"],
                "Rappel groupé (OOF)": metrics["recall"],
                "Précision groupée (OOF)": metrics["precision"],
                "Accuracy groupée (OOF)": metrics["accuracy"],
                "ROC-AUC groupé (OOF)": metrics["roc_auc"],
                "Temps (s)": time.perf_counter() - t0,
            }
        )
        if (model_name, method) == ("XGBoost", "Grid Search"):
            champion_oof_pred = oof_pred.copy()
            champion_oof_proba = oof_proba.copy()
        print(
            f"  {model_name} | {method}: F1 groupé OOF = {metrics['f1']:.4f}, "
            f"rappel = {metrics['recall']:.4f} ({time.perf_counter() - t0:.1f} s)"
        )
    grouped_df = pd.DataFrame(grouped_rows).sort_values(
        "F1 groupé (OOF)", ascending=False
    )
    grouped_df.to_csv(RESULTS_DIR / "grouped_cv.csv", index=False)

    # Détail par famille pour le champion en validation groupée.
    category_rows = []
    for category in ATTACK_CATEGORIES:
        mask = train["attack_category"].eq(category).to_numpy()
        n = int(mask.sum())
        if category == "Normal":
            correct = int(((champion_oof_pred == 0) & mask).sum())
            metric = "Taux de classification correcte (spécificité)"
        else:
            correct = int(((champion_oof_pred == 1) & mask).sum())
            metric = "Taux de détection (rappel)"
        category_rows.append(
            {
                "Catégorie": category,
                "Flux dans KDDTrain+": n,
                "Détectés / corrects": correct,
                "Taux": correct / n if n else 0.0,
                "Métrique": metric,
            }
        )
    pd.DataFrame(category_rows).to_csv(
        RESULTS_DIR / "grouped_cv_by_category.csv", index=False
    )

    # Figure : validation standard vs validation groupée.
    plot_df = grouped_df.sort_values("F1 CV standard", ascending=True)
    y_pos = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    height = 0.38
    ax.barh(
        y_pos + height / 2,
        plot_df["F1 CV standard"],
        height=height,
        color="#2b5c8f",
        edgecolor="black",
        label="CV standard (5 plis stratifiés)",
    )
    ax.barh(
        y_pos - height / 2,
        plot_df["F1 groupé (OOF)"],
        height=height,
        color="#d9534f",
        edgecolor="black",
        label="CV groupée par type d'attaque",
    )
    labels = plot_df["Modèle"] + " — " + plot_df["Méthode"]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1-score (classe Attaque)")
    ax.set_title(
        "Validation standard vs validation groupée par type d'attaque",
        fontweight="bold",
    )
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "figure10_grouped_cv.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Validation croisée répétée 2x5 plis + tests de Wilcoxon appariés
    # ------------------------------------------------------------------
    print("\n=== 2. Validation croisée répétée 2x5 plis ===")
    repeated = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=2, random_state=RANDOM_STATE
    )
    cv_repeated = list(repeated.split(X_train, y_train))
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    repeated_rows = []
    f1_folds = {}
    for (model_name, method), estimator in configs.items():
        t0 = time.perf_counter()
        pipe = build_pipeline(estimator, use_cache=True)
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv_repeated,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )
        f1_scores = scores["test_f1"]
        f1_folds[f"{model_name} | {method}"] = f1_scores
        repeated_rows.append(
            {
                "Modèle": model_name,
                "Méthode": method,
                "Accuracy (moy ± std)": f"{scores['test_accuracy'].mean():.4f} ± {scores['test_accuracy'].std():.4f}",
                "Précision (moy ± std)": f"{scores['test_precision'].mean():.4f} ± {scores['test_precision'].std():.4f}",
                "Rappel (moy ± std)": f"{scores['test_recall'].mean():.4f} ± {scores['test_recall'].std():.4f}",
                "F1 (moy ± std)": f"{f1_scores.mean():.4f} ± {f1_scores.std():.4f}",
                "F1 moyenne": float(f1_scores.mean()),
                "F1 écart-type": float(f1_scores.std()),
                "ROC-AUC (moy ± std)": f"{scores['test_roc_auc'].mean():.4f} ± {scores['test_roc_auc'].std():.4f}",
                "Temps (s)": time.perf_counter() - t0,
            }
        )
        print(
            f"  {model_name} | {method}: F1 = {f1_scores.mean():.4f} ± {f1_scores.std():.4f} "
            f"({time.perf_counter() - t0:.1f} s)"
        )
    repeated_df = pd.DataFrame(repeated_rows).sort_values(
        "F1 moyenne", ascending=False
    )
    repeated_df.drop(columns=["F1 moyenne", "F1 écart-type"]).to_csv(
        RESULTS_DIR / "repeated_cv.csv", index=False
    )
    pd.DataFrame(f1_folds).to_csv(
        RESULTS_DIR / "repeated_cv_f1_folds.csv", index_label="pli"
    )

    # Tests de Wilcoxon appariés (10 plis identiques pour toutes les configs).
    champion_key = "XGBoost | Grid Search"
    baseline_key = "XGBoost | Baseline (défaut)"
    wilcoxon_rows = []
    for key, values in f1_folds.items():
        row = {"Configuration": key, "F1 moyen (2x5 plis)": float(np.mean(values))}
        for ref_name, ref_key in [
            ("p vs champion (Grid Search)", champion_key),
            ("p vs baseline XGBoost", baseline_key),
        ]:
            ref_values = f1_folds[ref_key]
            diff = values - ref_values
            if np.allclose(diff, 0):
                p_value = 1.0
            else:
                try:
                    p_value = float(
                        wilcoxon(
                            values, ref_values, alternative="two-sided", zero_method="wilcox"
                        ).pvalue
                    )
                except ValueError:
                    p_value = np.nan
            row[ref_name] = p_value
        wilcoxon_rows.append(row)
    wilcoxon_df = pd.DataFrame(wilcoxon_rows).sort_values(
        "F1 moyen (2x5 plis)", ascending=False
    )
    wilcoxon_df["Significatif < 0,05 vs champion"] = (
        wilcoxon_df["p vs champion (Grid Search)"] < 0.05
    )
    wilcoxon_df.to_csv(RESULTS_DIR / "repeated_cv_wilcoxon.csv", index=False)
    print("\nWilcoxon vs champion :")
    print(wilcoxon_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Ajustement du seuil de décision (probabilités hors-pli)
    # ------------------------------------------------------------------
    print("\n=== 3. Ajustement du seuil de décision ===")
    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    cv_splits = list(cv.split(X_train, y_train))
    threshold_rows = []
    thresholds_grid = np.round(np.arange(0.01, 0.951, 0.01), 2)
    artifact_path = ROOT / "models" / "ids_nslkdd_champion.joblib"
    for model_name, method in [
        ("XGBoost", "Grid Search"),
        ("XGBoost", "Baseline (défaut)"),
    ]:
        estimator = configs[(model_name, method)]
        pipe = build_pipeline(estimator, use_cache=True)
        oof_proba_xgb = cross_val_predict(
            pipe,
            X_train,
            y_train,
            cv=cv_splits,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        # Pour le champion, on évalue le modèle sauvegardé par le notebook 02
        # afin de rester cohérent avec les résultats principaux du rapport.
        if model_name == "XGBoost" and method == "Grid Search" and artifact_path.exists():
            test_proba = joblib.load(artifact_path)["pipeline"].predict_proba(X_test)[:, 1]
        else:
            full_pipe = build_pipeline(estimator, use_cache=True).fit(X_train, y_train)
            test_proba = full_pipe.predict_proba(X_test)[:, 1]

        def best_threshold(metric_name: str) -> tuple[float, float]:
            best_score = -1.0
            best_t = 0.5
            for t in thresholds_grid:
                pred = (oof_proba_xgb >= t).astype(int)
                if metric_name == "f1":
                    score = f1_score(y_train, pred, zero_division=0)
                elif metric_name == "f2":
                    score = fbeta_score(y_train, pred, beta=2, zero_division=0)
                else:
                    raise ValueError(metric_name)
                if score > best_score:
                    best_score = score
                    best_t = float(t)
            return best_t, float(best_score)

        t_f1, oof_f1 = best_threshold("f1")
        t_f2, oof_f2 = best_threshold("f2")
        # Seuil respectant FPR <= 5 % sur les probabilités hors-pli, avec le
        # rappel le plus élevé possible (donc le seuil le plus bas admissible).
        t_fpr = 0.5
        for t in thresholds_grid:
            pred = (oof_proba_xgb >= t).astype(int)
            fp = int(((pred == 1) & (y_train.to_numpy() == 0)).sum())
            tn = int(((pred == 0) & (y_train.to_numpy() == 0)).sum())
            fpr = fp / (fp + tn)
            if fpr <= 0.05:
                t_fpr = float(t)
                break
        candidates = [
            ("Seuil par défaut (0,50)", 0.50, "référence"),
            ("F1 maximal hors-pli", t_f1, f"seuil {t_f1:.2f} (F1 OOF {oof_f1:.4f})"),
            ("F2 maximal hors-pli (rappel)", t_f2, f"seuil {t_f2:.2f} (F2 OOF {oof_f2:.4f})"),
            ("FPR <= 5 % hors-pli", t_fpr, f"seuil {t_fpr:.2f}"),
        ]
        for label, threshold, note in candidates:
            pred = (test_proba >= threshold).astype(int)
            metrics = score_predictions(y_test, pred, test_proba)
            fp = int(((pred == 1) & (y_test.to_numpy() == 0)).sum())
            tn = int(((pred == 0) & (y_test.to_numpy() == 0)).sum())
            fn = int(((pred == 0) & (y_test.to_numpy() == 1)).sum())
            tp = int(((pred == 1) & (y_test.to_numpy() == 1)).sum())
            threshold_rows.append(
                {
                    "Modèle": model_name,
                    "Méthode": method,
                    "Critère": label,
                    "Seuil": threshold,
                    "Note": note,
                    "Accuracy": metrics["accuracy"],
                    "Précision": metrics["precision"],
                    "Rappel": metrics["recall"],
                    "F1": metrics["f1"],
                    "ROC-AUC": metrics["roc_auc"],
                    "FPR": fp / (fp + tn),
                    "FNR": fn / (fn + tp),
                    "Vrais négatifs": tn,
                    "Faux positifs": fp,
                    "Faux négatifs": fn,
                    "Vrais positifs": tp,
                }
            )
            print(
                f"  {model_name} | {method} | {label}: seuil={threshold:.2f} "
                f"F1={metrics['f1']:.4f}, rappel={metrics['recall']:.4f}, FPR={fp / (fp + tn):.4f}"
            )
    pd.DataFrame(threshold_rows).to_csv(
        RESULTS_DIR / "threshold_tuning.csv", index=False
    )

    # ------------------------------------------------------------------
    # 4. Pondération des familles rares (poids par échantillon)
    # ------------------------------------------------------------------
    print("\n=== 4. Pondération des familles rares ===")
    category_counts = train.loc[y_train == 1, "attack_category"].value_counts()
    max_attack_count = int(category_counts.max())
    family_weights = {
        cat: 1.0 + math.log1p(max_attack_count / count)
        for cat, count in category_counts.items()
    }
    family_weights["Normal"] = 1.0
    print("Poids par famille :", {k: round(v, 3) for k, v in family_weights.items()})
    sample_weights = train["attack_category"].map(family_weights).astype(float).to_numpy()

    weighting_rows = []
    for model_name, method in [
        ("XGBoost", "Baseline (défaut)"),
        ("XGBoost", "Grid Search"),
    ]:
        estimator = configs[(model_name, method)]
        for weighting, weights in [("Aucune", None), ("Familles rares pondérées", sample_weights)]:
            pipe = build_pipeline(clone(estimator), use_cache=True)
            if weights is None:
                pipe.fit(X_train, y_train)
            else:
                pipe.fit(X_train, y_train, classifier__sample_weight=weights)
            pred = pipe.predict(X_test)
            proba = pipe.predict_proba(X_test)[:, 1]
            metrics = score_predictions(y_test, pred, proba)
            row = {
                "Modèle": model_name,
                "Méthode": method,
                "Pondération": weighting,
                "Accuracy": metrics["accuracy"],
                "Précision": metrics["precision"],
                "Rappel": metrics["recall"],
                "F1": metrics["f1"],
                "ROC-AUC": metrics["roc_auc"],
            }
            for category in ["DoS", "Probe", "R2L", "U2R"]:
                mask = test["attack_category"].eq(category).to_numpy()
                row[f"Rappel {category}"] = float(
                    ((pred == 1) & mask).sum() / mask.sum()
                )
            weighting_rows.append(row)
            print(
                f"  {model_name} | {method} | {weighting}: F1={metrics['f1']:.4f}, "
                f"rappel={metrics['recall']:.4f}, R2L={row['Rappel R2L']:.4f}, U2R={row['Rappel U2R']:.4f}"
            )
    pd.DataFrame(weighting_rows).to_csv(
        RESULTS_DIR / "family_weighting.csv", index=False
    )

    print(f"\nTerminé en {time.perf_counter() - t_start:.1f} s.")


if __name__ == "__main__":
    main()
