#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
SCRIPT D'INFÉRENCE — NIDS NSL-KDD
Modèle champion : pipeline scikit-learn sauvegardé (prétraitement + XGBoost)
================================================================================
Auteurs : MANSOUR Abderezak & MAMOUNI Badreddine (Université de Béjaïa)

Le script accepte un fichier NSL-KDD de 41, 42 ou 43 colonnes :
- 41 colonnes : les variables seules (durée, protocole, ..., dst_host_srv_rerror_rate) ;
- 42 colonnes : variables + label ;
- 43 colonnes : variables + label + difficulty (la difficulté est ignorée).

Le fichier peut avoir un en-tête nommé ou non. Les formats .txt, .csv et
.parquet sont acceptés. Si le label est présent, les métriques et les taux de
détection par catégorie sont affichés en complément.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.nslkdd import (  # noqa: E402
    ATTACK_CATEGORIES,
    MODEL_FEATURES,
    add_attack_metadata,
    read_nslkdd_file,
)

DEFAULT_MODEL = BASE_DIR / "models" / "ids_nslkdd_champion.joblib"
DEFAULT_TEST = BASE_DIR / "data" / "KDDTest+.txt"


def load_champion(model_path: str | Path = DEFAULT_MODEL) -> dict:
    """Charge l'artefact contenant le pipeline complet et ses métadonnées."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}\n"
            "Exécutez d'abord notebooks/02_preprocessing_and_baselines.ipynb "
            "ou scripts/02_preprocessing_and_baselines.py."
        )
    artifact = joblib.load(model_path)
    if "pipeline" not in artifact:
        raise ValueError("Artefact invalide : la clé 'pipeline' est absente.")
    return artifact


def prepare_input(df_input: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None, pd.DataFrame | None]:
    """
    Nettoie un fichier d'entrée et retourne X, le label éventuel et les
    métadonnées d'attaque éventuelles.
    """
    df = df_input.copy()

    # Nettoyage des colonnes parasites ou des métadonnées.
    for column in ["difficulty", "attack_type", "attack_category", "label_binary"]:
        if column in df.columns:
            df = df.drop(columns=[column])

    label = None
    metadata = None
    if "label" in df.columns:
        df = add_attack_metadata(df)
        label = df["label_binary"].astype(int).copy()
        metadata = df[["attack_type", "attack_category"]].copy()
        X = df[MODEL_FEATURES].copy()
    else:
        missing = [c for c in MODEL_FEATURES if c not in df.columns]
        if missing:
            raise ValueError(
                "Colonnes NSL-KDD manquantes dans le fichier : " + ", ".join(missing)
            )
        X = df[MODEL_FEATURES].copy()

    # Remplacement défensif des valeurs non finies.
    X = X.replace([np.inf, -np.inf], np.nan)
    if X.isna().any().any():
        X = X.fillna(0)

    return X, label, metadata


def predict_dataframe(
    df_input: pd.DataFrame,
    pipeline,
    threshold: float = 0.5,
) -> tuple[pd.DataFrame, float, float]:
    """
    Applique le pipeline complet et retourne les prédictions, le temps total
    et la latence par flux en microsecondes.
    """
    X, label, metadata = prepare_input(df_input)

    t0 = time.perf_counter()
    probabilities = pipeline.predict_proba(X)[:, 1]
    elapsed_total = time.perf_counter() - t0
    predictions = (probabilities >= threshold).astype(int)
    latency_per_sample_us = elapsed_total / max(len(X), 1) * 1e6

    results = pd.DataFrame(
        {
            "Statut_Pred": np.where(predictions == 1, "ATTAQUE", "NORMAL"),
            "Score_Menace": np.round(probabilities, 4),
            "Decision_Binaire": predictions,
        },
        index=df_input.index,
    )

    if label is not None and metadata is not None:
        results["Verite_Terrain"] = np.where(label.to_numpy() == 1, "ATTAQUE", "NORMAL")
        results["Type_Attaque_Reel"] = metadata["attack_type"].to_numpy()
        results["Categorie_Reelle"] = metadata["attack_category"].to_numpy()

    return results, elapsed_total, latency_per_sample_us


def print_metrics(results: pd.DataFrame) -> None:
    """Affiche un bilan si le label de vérité terrain est disponible."""
    if "Verite_Terrain" not in results.columns:
        return

    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    y_true = (results["Verite_Terrain"] == "ATTAQUE").astype(int)
    y_pred = results["Decision_Binaire"].astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print("\n" + "-" * 78)
    print("BILAN SUR LE FICHIER FOURNI")
    print("-" * 78)
    print(f"Accuracy  : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Précision : {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Rappel    : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score  : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"FPR       : {fp / (fp + tn) if (fp + tn) else 0.0:.4f}")
    print(f"FNR       : {fn / (fn + tp) if (fn + tp) else 0.0:.4f}")
    print(f"Matrice de confusion : TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    categories = results["Categorie_Reelle"]
    if categories.notna().any():
        print("\nTaux de détection par catégorie :")
        for category in ATTACK_CATEGORIES:
            mask = categories.eq(category)
            n = int(mask.sum())
            if n == 0:
                continue
            if category == "Normal":
                correct = int(((y_pred == 0) & mask).sum())
                print(f"  - {category:<7} : {correct / n * 100:6.2f} % de classification correcte ({n:,} flux)")
            else:
                detected = int(((y_pred == 1) & mask).sum())
                print(f"  - {category:<7} : {detected / n * 100:6.2f} % de détection ({n:,} flux)")


def run_demo(model_path: str | Path = DEFAULT_MODEL) -> None:
    """Démonstration sur un échantillon de KDDTest+."""
    print("=" * 78)
    print("   NIDS NSL-KDD — MOTEUR D'INFÉRIENCE")
    print("=" * 78)
    print(f"Chargement du pipeline : {model_path}")
    artifact = load_champion(model_path)
    pipeline = artifact["pipeline"]
    print("Pipeline chargé avec succès.")
    print(f"  • Modèle          : {artifact.get('model_name', 'inconnu')}")
    print(f"  • Méthode         : {artifact.get('method', 'inconnue')}")
    print(f"  • F1 CV (5 plis)  : {artifact.get('cv_f1_mean', float('nan')):.4f}")
    print(f"  • Variables       : {len(artifact.get('selected_features', []))} après sélection")

    if DEFAULT_TEST.exists():
        print(f"\nÉchantillon de KDDTest+ : {DEFAULT_TEST}")
        df_test = read_nslkdd_file(str(DEFAULT_TEST))
        sample = df_test.sample(n=10, random_state=42)
    else:
        print("\nKDDTest+.txt absent : création d'un échantillon synthétique de démonstration.")
        sample = pd.DataFrame(
            {
                "duration": [0, 0, 0, 1, 0],
                "protocol_type": ["tcp", "udp", "tcp", "tcp", "icmp"],
                "service": ["ftp_data", "other", "private", "http", "eco_i"],
                "flag": ["SF", "SF", "S0", "SF", "SF"],
                "src_bytes": [491, 146, 0, 232, 0],
                "dst_bytes": [0, 0, 0, 8153, 0],
                "count": [2, 13, 123, 5, 1],
                "srv_count": [2, 1, 6, 5, 1],
                "dst_host_count": [150, 255, 255, 30, 255],
                "dst_host_srv_count": [25, 1, 26, 30, 1],
                "label": ["normal", "normal", "neptune", "normal", "smurf"],
            }
        )
        # Complète les variables manquantes par zéro.
        for column in MODEL_FEATURES:
            if column not in sample.columns:
                sample[column] = "0" if column in ["protocol_type", "service", "flag"] else 0

    print(f"\nPrédiction sur {len(sample)} flux réseau ...\n")
    results, elapsed, latency = predict_dataframe(sample, pipeline)
    print(results.to_string())
    print_metrics(results)
    print("-" * 78)
    print(f"Temps total       : {elapsed * 1000:.2f} ms")
    print(f"Latence par flux  : {latency:.2f} µs/flux")
    print(f" Débit théorique  : {int(1e6 / latency):,} flux/seconde" if latency > 0 else "")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inférence NIDS sur un fichier NSL-KDD (41, 42 ou 43 colonnes)."
    )
    parser.add_argument("--file", type=str, default=None, help="Fichier .txt, .csv ou .parquet à analyser.")
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL),
        help="Chemin de l'artefact joblib du modèle champion.",
    )
    parser.add_argument("--output", type=str, default=None, help="Fichier CSV où écrire les prédictions.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Seuil de décision sur la probabilité d'attaque (défaut : 0,5).",
    )
    args = parser.parse_args()

    if args.file is None:
        run_demo(args.model)
        return

    file_path = Path(args.file)
    if not file_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    print(f"Chargement du fichier : {file_path}")
    df_input = read_nslkdd_file(str(file_path))
    print(f"{len(df_input):,} lignes lues, {df_input.shape[1]} colonnes après normalisation.")

    artifact = load_champion(args.model)
    results, elapsed, latency = predict_dataframe(df_input, artifact["pipeline"], threshold=args.threshold)

    print(results.head(20).to_string())
    print_metrics(results)
    print(f"\nAnalysé {len(df_input):,} flux en {elapsed:.3f} s ({latency:.2f} µs/flux).")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)
        print(f"Prédictions écrites dans : {output_path}")


if __name__ == "__main__":
    main()
