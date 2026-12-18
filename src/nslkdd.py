# -*- coding: utf-8 -*-
"""
Utilitaires communs pour le benchmark NIDS sur NSL-KDD.

Ce module centralise :
- les noms officiels des 41 variables de NSL-KDD ;
- le chargement robuste des fichiers KDDTrain+/KDDTest+ (41, 42 ou 43 colonnes) ;
- la construction de la cible binaire et des catégories d'attaque ;
- les transformeurs personnalisés de filtrage de corrélation et de sélection
  par importance Random Forest ;
- la construction du pipeline scikit-learn sans fuite de données.

Auteurs : MANSOUR Abderezak & MAMOUNI Badreddine (Université de Béjaïa)
"""

from __future__ import annotations

import os
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# Cache disque optionnel : il ne mémorise que les transformeurs ajustés sur un
# même pli d'entraînement. Il accélère les recherches d'hyperparamètres sans
# modifier les résultats (les transformeurs restent ajustés sans le test).
CACHE_DIR = os.environ.get(
    "NSLKDD_CACHE_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".cache")),
)
PIPELINE_MEMORY = joblib.Memory(location=CACHE_DIR, verbose=0)

# Noms officiels des 41 variables, puis label et difficulty.
RAW_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
    "difficulty",
]

FEATURE_COLUMNS = RAW_COLUMNS[:41]
LABEL_COLUMN = "label"
DIFFICULTY_COLUMN = "difficulty"
CONSTANT_COLUMNS = ["num_outbound_cmds"]
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]
MODEL_FEATURES = [c for c in FEATURE_COLUMNS if c not in CONSTANT_COLUMNS]
NUMERIC_FEATURES = [c for c in MODEL_FEATURES if c not in CATEGORICAL_COLUMNS]

# Mapping complet des 39 types d'attaque de NSL-KDD (22 présents dans le train,
# 37 dans le test, dont 17 qui n'apparaissent que dans KDDTest+) vers les
# quatre familles officielles.
ATTACK_TYPE_TO_CATEGORY = {
    # Normal
    "normal": "Normal",
    # DoS
    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "apache2": "DoS",
    "udpstorm": "DoS",
    "processtable": "DoS",
    "mailbomb": "DoS",
    # Probe
    "satan": "Probe",
    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "mscan": "Probe",
    "saint": "Probe",
    # R2L
    "warezclient": "R2L",
    "guess_passwd": "R2L",
    "warezmaster": "R2L",
    "imap": "R2L",
    "ftp_write": "R2L",
    "multihop": "R2L",
    "phf": "R2L",
    "spy": "R2L",
    "snmpguess": "R2L",
    "snmpgetattack": "R2L",
    "httptunnel": "R2L",
    "named": "R2L",
    "sendmail": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "rootkit": "U2R",
    "sqlattack": "U2R",
    "ps": "U2R",
    "xterm": "U2R",
}

ATTACK_CATEGORIES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
SCORING_METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def _looks_like_header(columns: Iterable[object]) -> bool:
    """Détecte si la première ligne lue ressemble à un en-tête nommé."""
    known = {c.lower() for c in RAW_COLUMNS}
    return any(str(c).strip().lower() in known for c in columns)


def read_nslkdd_file(path: str) -> pd.DataFrame:
    """
    Lit un fichier NSL-KDD (TXT/CSV) avec ou sans en-tête.

    Le fichier officiel ne possède pas d'en-tête et contient 43 colonnes.
    La fonction accepte aussi 41 colonnes (variables seules) ou 42 colonnes
    (variables + label), avec ou sans noms de colonnes.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".parquet":
        df = pd.read_parquet(path)
        return normalize_raw_columns(df)

    probe = pd.read_csv(path, nrows=1, header=None)
    # Si la première cellule correspond à un nom connu, on relit avec en-tête.
    first_row = [str(v) for v in probe.iloc[0].tolist()] if len(probe) else []
    if _looks_like_header(first_row):
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, header=None)

    return normalize_raw_columns(df)


def normalize_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attribue les noms officiels et supprime les colonnes techniques."""
    df = df.copy()

    # Colonne d'index exportée par pandas (CSV) : inutile.
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed:
        df = df.drop(columns=unnamed)

    if {"duration", "protocol_type", "service", "flag"}.issubset(set(df.columns)):
        pass
    else:
        n_cols = df.shape[1]
        if n_cols not in (41, 42, 43):
            raise ValueError(
                f"Fichier inattendu : {n_cols} colonnes. "
                "NSL-KDD doit en contenir 41 (X), 42 (X+label) ou 43 (X+label+difficulty)."
            )
        df.columns = RAW_COLUMNS[:n_cols]

    # Certains exports peuvent contenir un label nommé différemment.
    if "label" not in df.columns and "class" in df.columns:
        df = df.rename(columns={"class": "label"})

    if "difficulty" in df.columns:
        df = df.drop(columns=["difficulty"])

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes NSL-KDD manquantes : {missing}")

    # Les 41 variables sont numériques ou catégorielles ; on force les
    # numériques pour éviter qu'une valeur textuelle parasite ne passe.
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def add_attack_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute le type d'attaque normalisé, sa catégorie et la cible binaire."""
    df = df.copy()
    if LABEL_COLUMN not in df.columns:
        raise ValueError("La colonne 'label' est absente : impossible de créer la cible.")

    attack_type = df[LABEL_COLUMN].astype(str).str.strip().str.lower()
    df["attack_type"] = attack_type
    df["attack_category"] = attack_type.map(ATTACK_TYPE_TO_CATEGORY)

    unknown = sorted(df.loc[df["attack_category"].isna(), "attack_type"].unique())
    if unknown:
        raise ValueError(f"Types d'attaque non couverts par le mapping : {unknown}")

    df["label_binary"] = (df["attack_type"] != "normal").astype(int)
    return df


def load_official_dataset(data_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Charge le découpage officiel NSL-KDD.

    KDDTrain+.txt sert à l'apprentissage et à la validation croisée.
    KDDTest+.txt est isolé et ne sert qu'à l'évaluation finale.
    """
    train_path = os.path.join(data_dir, "KDDTrain+.txt")
    test_path = os.path.join(data_dir, "KDDTest+.txt")
    train = add_attack_metadata(read_nslkdd_file(train_path))
    test = add_attack_metadata(read_nslkdd_file(test_path))
    return train, test


def xy_from_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Retourne X (41 variables utiles, sans colonne constante) et y binaire."""
    X = df[MODEL_FEATURES].copy()
    y = df["label_binary"].astype(int).copy()
    return X, y


def _as_dataframe(X) -> pd.DataFrame:
    """Convertit l'entrée d'un transformeur en DataFrame nommé."""
    if isinstance(X, pd.DataFrame):
        return X
    raise TypeError(
        "Ce transformeur attend un DataFrame nommé. "
        "Utilisez ColumnTransformer(..., verbose_feature_names_out=False).set_output(transform='pandas')."
    )


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """
    Supprime les variables dont la corrélation absolue dépasse un seuil.

    Pour chaque paire corrélée, la première variable rencontrée dans l'ordre
    des colonnes est conservée. Le calcul est fait uniquement sur les données
    de fit (donc sur le pli d'entraînement en validation croisée).
    """

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X_df = _as_dataframe(X)
        self.feature_names_in_ = np.asarray(X_df.columns, dtype=object)
        self.n_features_in_ = X_df.shape[1]

        corr = X_df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        self.columns_to_drop_ = [
            col for col in upper.columns if any(upper[col].fillna(0.0) > self.threshold)
        ]
        dropped = set(self.columns_to_drop_)
        self.selected_features_ = [c for c in X_df.columns if c not in dropped]
        if not self.selected_features_:
            self.selected_features_ = [X_df.columns[0]]
        return self

    def transform(self, X):
        X_df = _as_dataframe(X)
        return X_df.loc[:, self.selected_features_].copy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_features_, dtype=object)


class ImportanceSelector(BaseEstimator, TransformerMixin):
    """
    Conserve les variables dont l'importance Random Forest atteint le seuil.

    Un RandomForestClassifier est réajusté à chaque fit du pipeline, donc à
    chaque pli de validation croisée. Aucune information du test ne participe
    à la sélection.
    """

    def __init__(
        self,
        threshold: float = 1e-4,
        n_estimators: int = 100,
        random_state: int = RANDOM_STATE,
        n_jobs: int = -1,
    ):
        self.threshold = threshold
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X_df = _as_dataframe(X)
        if y is None:
            raise ValueError("ImportanceSelector requiert y pour ajuster le Random Forest.")

        self.feature_names_in_ = np.asarray(X_df.columns, dtype=object)
        self.n_features_in_ = X_df.shape[1]

        selector = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        selector.fit(X_df, y)

        importances = pd.Series(selector.feature_importances_, index=X_df.columns)
        self.importance_table_ = importances.sort_values(ascending=False)
        self.importances_ = selector.feature_importances_

        selected = importances[importances >= self.threshold].index.tolist()
        if not selected:
            selected = [importances.idxmax()]
        self.selected_features_ = selected
        return self

    def transform(self, X):
        X_df = _as_dataframe(X)
        return X_df.loc[:, self.selected_features_].copy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_features_, dtype=object)


def build_preprocessor(
    importance_threshold: float = 1e-4,
    importance_n_estimators: int = 100,
    importance_n_jobs: int = -1,
    correlation_threshold: float = 0.95,
) -> Pipeline:
    """
    Prétraitement complet, réajusté à chaque pli :

    1. standardisation des variables numériques ;
    2. One-Hot Encoding des variables catégorielles (handle_unknown='ignore') ;
    3. suppression des corrélations absolues > 0,95 ;
    4. sélection par importance Random Forest >= 1e-4.
    """
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", encoder, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    column_transformer.set_output(transform="pandas")

    return Pipeline(
        steps=[
            ("features", column_transformer),
            ("correlation", CorrelationFilter(threshold=correlation_threshold)),
            (
                "importance",
                ImportanceSelector(
                    threshold=importance_threshold,
                    n_estimators=importance_n_estimators,
                    random_state=RANDOM_STATE,
                    n_jobs=importance_n_jobs,
                ),
            ),
        ]
    )


def build_pipeline(estimator, use_cache: bool = False, **preprocessor_kwargs) -> Pipeline:
    """Assemble le prétraitement sans fuite et un estimateur scikit-learn."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(**preprocessor_kwargs)),
            ("classifier", estimator),
        ],
        memory=PIPELINE_MEMORY if use_cache else None,
    )


def summarize_cv(scores: dict, search_time: float) -> dict:
    """Transforme un résultat de cross_validate en ligne de tableau."""
    return {
        "accuracy_mean": float(scores["test_accuracy"].mean()),
        "accuracy_std": float(scores["test_accuracy"].std()),
        "precision_mean": float(scores["test_precision"].mean()),
        "precision_std": float(scores["test_precision"].std()),
        "recall_mean": float(scores["test_recall"].mean()),
        "recall_std": float(scores["test_recall"].std()),
        "f1_mean": float(scores["test_f1"].mean()),
        "f1_std": float(scores["test_f1"].std()),
        "roc_auc_mean": float(scores["test_roc_auc"].mean()),
        "roc_auc_std": float(scores["test_roc_auc"].std()),
        "search_time_s": float(search_time),
    }
