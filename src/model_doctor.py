from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


@dataclass
class RunConfig:
    data_path: str
    target: str = "churn"
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    scoring: str = "f1"
    models: Tuple[str, ...] = ("logreg", "rf", "gb")
    output_model_path: str = "models/best_model.joblib"
    report_md_path: str = "reports/model_report.md"
    metrics_json_path: str = "reports/metrics.json"
    recommended_threshold: float = 0.30


def load_data(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    return df


def split_xy(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    if target not in df.columns:
        raise ValueError(f"Target '{target}' não existe no dataset. Colunas: {list(df.columns)}")
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def infer_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    # numéricas: int/float/bool; categóricas: object/string/category
    num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return num_cols, cat_cols


def build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def get_candidate_models(random_state: int = 42) -> Dict[str, BaseEstimator]:
    # Baselines simples e fortes
    return {
        "logreg": LogisticRegression(max_iter=1500, n_jobs=None),
        "rf": RandomForestClassifier(
            n_estimators=350,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "gb": GradientBoostingClassifier(random_state=random_state),
    }


def build_pipeline(preprocessor: ColumnTransformer, model: BaseEstimator) -> Pipeline:
    return Pipeline(steps=[("prep", preprocessor), ("model", model)])


def _average_for_f1(y: pd.Series) -> str:
    # Se binário: "binary", senão "macro"
    uniq = pd.Series(y).dropna().unique()
    return "binary" if len(uniq) == 2 else "macro"


def _scoring_map(scoring: str, y: pd.Series) -> Dict[str, str]:
    uniq = pd.Series(y).dropna().unique()
    is_binary = len(uniq) == 2

    if scoring == "f1":
        return {"score": "f1" if is_binary else "f1_macro"}
    if scoring == "precision":
        return {"score": "precision" if is_binary else "precision_macro"}
    if scoring == "recall":
        return {"score": "recall" if is_binary else "recall_macro"}
    if scoring == "accuracy":
        return {"score": "accuracy"}

    raise ValueError("scoring inválido. Use: f1 | precision | recall | accuracy")


def evaluate_on_holdout(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Dict:
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    avg = _average_for_f1(y_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average=avg, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    # ROC-AUC somente se binário e tiver predict_proba
    try:
        if len(pd.Series(y_test).dropna().unique()) == 2 and hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(X_test)[:, 1]
            metrics["roc_auc"] = float(roc_auc_score(y_test, proba))
    except Exception:
        pass

    return metrics


def cross_validate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int,
    scoring: str,
    random_state: int,
) -> Dict:
    scoring_dict = _scoring_map(scoring, y)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    cv_res = cross_validate(
        pipeline,
        X,
        y,
        scoring=scoring_dict,
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
    )

    scores = cv_res["test_score"]
    return {
        "cv_metric_name": list(scoring_dict.values())[0],
        "cv_mean": float(np.mean(scores)),
        "cv_std": float(np.std(scores)),
        "cv_folds": int(cv_folds),
    }


def pick_best_model(results: List[Dict], scoring: str) -> Dict:
    # critério: cv_mean do scoring principal
    # fallback: f1 holdout
    best = None
    for r in results:
        key = "cv_mean" if "cv_mean" in r else None
        val = r.get(key, None)
        if val is None:
            val = r["holdout"].get("f1", 0.0)

        if best is None or val > best["_rank_value"]:
            best = dict(r)
            best["_rank_value"] = float(val)

    if best is None:
        raise RuntimeError("Não foi possível selecionar o melhor modelo.")
    best.pop("_rank_value", None)
    return best


def save_artifacts(
    best_pipeline: Pipeline,
    report_md: str,
    metrics_payload: Dict,
    output_model_path: str,
    report_md_path: str,
    metrics_json_path: str,
) -> None:
    Path(output_model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_md_path).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, output_model_path)

    Path(report_md_path).write_text(report_md, encoding="utf-8")
    Path(metrics_json_path).write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_model_doctor(cfg: RunConfig) -> Dict:
    df = load_data(cfg.data_path)
    X, y = split_xy(df, cfg.target)

    num_cols, cat_cols = infer_feature_types(X)
    preprocessor = build_preprocessor(num_cols, cat_cols)

    # split estratificado (classificação)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y if len(pd.Series(y).dropna().unique()) > 1 else None,
    )

    models_dict = get_candidate_models(cfg.random_state)

    results: List[Dict] = []
    for name in cfg.models:
        if name not in models_dict:
            raise ValueError(f"Modelo '{name}' não suportado. Opções: {list(models_dict.keys())}")

        pipe = build_pipeline(preprocessor, models_dict[name])

        holdout = evaluate_on_holdout(pipe, X_train, X_test, y_train, y_test)

        cv_info = {}
        if cfg.cv_folds and cfg.cv_folds >= 2:
            cv_info = cross_validate_model(pipe, X, y, cfg.cv_folds, cfg.scoring, cfg.random_state)

        results.append(
            {
                "model_name": name,
                "holdout": holdout,
                "cv": cv_info,
            }
        )

    best = pick_best_model(
        [
            {
                "model_name": r["model_name"],
                "holdout": r["holdout"],
                **({"cv_mean": r["cv"]["cv_mean"], "cv_std": r["cv"]["cv_std"], "cv_metric_name": r["cv"]["cv_metric_name"]}
                   if r.get("cv") else {}),
            }
            for r in results
        ],
        cfg.scoring,
    )

    # treina o melhor no treino e salva pipeline treinado
    best_model_name = best["model_name"]
    best_pipe = build_pipeline(preprocessor, models_dict[best_model_name])
    best_pipe.fit(X_train, y_train)
    
    # relatório simples
    class_balance = (pd.Series(y).value_counts(normalize=True) * 100).round(2).to_dict()

    report_lines = []
    report_lines.append("# Model Doctor — Relatório\n")
    report_lines.append(f"- Dataset: `{cfg.data_path}`")
    report_lines.append(f"- Target: `{cfg.target}`")
    report_lines.append(f"- Linhas: {len(df)} | Colunas (total): {df.shape[1]}")
    report_lines.append(f"- Features numéricas: {len(num_cols)} | categóricas: {len(cat_cols)}")
    report_lines.append(f"- Split: {int((1-cfg.test_size)*100)}/{int(cfg.test_size*100)} (train/test) estratificado")
    report_lines.append(f"- CV: {cfg.cv_folds} folds" if cfg.cv_folds and cfg.cv_folds >= 2 else "- CV: não usado")
    report_lines.append(f"- Scoring principal (para ranking): `{cfg.scoring}`")
    report_lines.append("\n## Balanceamento do target (em %)\n")
    for k, v in class_balance.items():
        report_lines.append(f"- {k}: {v}%")

    report_lines.append("\n## Resultados por modelo\n")
    for r in results:
        h = r["holdout"]
        report_lines.append(f"\n### {r['model_name']}\n")
        report_lines.append(f"- Holdout: accuracy={h['accuracy']:.4f} | precision={h['precision']:.4f} | recall={h['recall']:.4f} | f1={h['f1']:.4f}")
        if "roc_auc" in h:
            report_lines.append(f"- Holdout: roc_auc={h['roc_auc']:.4f}")
        if r.get("cv"):
            report_lines.append(f"- CV ({r['cv']['cv_metric_name']}): mean={r['cv']['cv_mean']:.4f} | std={r['cv']['cv_std']:.4f}")

    report_lines.append("\n## Melhor modelo selecionado\n")
    report_lines.append(f"- **{best_model_name}**")
    if "cv_mean" in best:
        report_lines.append(f"- Critério: CV mean ({best.get('cv_metric_name','')}): {best['cv_mean']:.4f}")
    report_lines.append(f"- Holdout f1: {best['holdout']['f1']:.4f}")

    report_md = "\n".join(report_lines) + "\n"

    payload = {
        "best_model": best_model_name,
        "target": cfg.target,
        "scoring": cfg.scoring,
        "recommended_threshold": float(cfg.recommended_threshold),
        "results": results,
        "best_holdout": best["holdout"],
        "dataset_rows": int(len(df)),
        "dataset_cols": int(df.shape[1]),
    }


    save_artifacts(
        best_pipeline=best_pipe,
        report_md=report_md,
        metrics_payload=payload,
        output_model_path=cfg.output_model_path,
        report_md_path=cfg.report_md_path,
        metrics_json_path=cfg.metrics_json_path,
    )

    return payload
