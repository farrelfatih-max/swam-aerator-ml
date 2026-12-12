"""Training & evaluasi model forecasting 1 jam ke depan.

Protokol (tanpa data leakage):
  1. Histori bersih -> fitur (<= t) & target (t+1) -> chronological split 80/20.
  2. Pemilihan hyperparameter DAN algoritma memakai TimeSeriesSplit HANYA pada data train
     (kriteria: rata-rata MAE lintas fold). Test set tidak dipakai untuk memilih apa pun.
  3. Setiap keluarga (XGBoost, RandomForest, Ridge, Naive Persistence) dengan hyperparameter
     terbaik hasil CV di-fit ulang pada seluruh train lalu dilaporkan di test (MAE/RMSE/R2).
  4. Status kualitas air: rule engine pada prediksi vs rule engine pada nilai aktual t+1
     -> confusion matrix & Recall kelas Kritis.
  5. Artefak produksi: algoritma terpilih di-fit ulang pada seluruh data (train+test),
     disimpan sebagai bundle .joblib secara atomik + models/metrics.json.

Jalankan:  python -m src.train
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config.settings import SENSOR_COLUMNS, get_settings
from src import setup_logging
from src.adapters import DataAdapter, get_adapter
from src.features import AERATOR_COL, make_supervised, should_include_aerator
from src.model_store import ModelBundle, PersistenceRegressor, save_bundles
from src.rules import RuleEngine

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
TEST_FRACTION = 0.2
CV_SPLITS = 5
MIN_TRAINING_HISTORY_ROWS = 168  # >= 7 hari data per jam (spesifikasi bagian 7)
STATUS_LABELS = ["Optimal", "Waspada", "Kritis"]
FAMILIES = ["xgboost", "random_forest", "ridge", "naive_persistence"]
REPORT_FAMILIES = [*FAMILIES, "seasonal_naive"]

PARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "xgboost": [
        {"max_depth": d, "learning_rate": lr, "n_estimators": n}
        for d in (3, 4, 5)
        for lr in (0.03, 0.1)
        for n in (150, 400)
    ],
    "random_forest": [
        {"max_depth": d, "min_samples_leaf": leaf} for d in (4, 8, None) for leaf in (1, 5)
    ],
    "ridge": [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0)],
    "naive_persistence": [{}],
}


def make_estimator(family: str, params: dict[str, Any], target: str):
    if family == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=4,
            **params,
        )
    if family == "random_forest":
        # n_jobs=1: menghindari overhead & potensi deadlock loky di thread BackgroundTasks Windows
        return RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1, **params)
    if family == "ridge":
        return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(**params))])
    if family == "naive_persistence":
        return PersistenceRegressor(source_column=target)
    raise ValueError(family)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def cv_select(
    X: pd.DataFrame, y: pd.Series, target: str, n_splits: int = CV_SPLITS
) -> dict[str, dict[str, Any]]:
    """TimeSeriesSplit pada data TRAIN saja. Return hasil terbaik per keluarga."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    folds = list(tscv.split(X))
    results: dict[str, dict[str, Any]] = {}
    for family in FAMILIES:
        best: dict[str, Any] | None = None
        for params in PARAM_GRIDS[family]:
            maes = []
            for tr, va in folds:
                est = make_estimator(family, params, target)
                est.fit(X.iloc[tr], y.iloc[tr])
                maes.append(mean_absolute_error(y.iloc[va], est.predict(X.iloc[va])))
            score = float(np.mean(maes))
            if best is None or score < best["cv_mae"]:
                best = {"best_params": params, "cv_mae": score, "cv_mae_std": float(np.std(maes))}
        results[family] = best  # type: ignore[assignment]
    return results


def status_series(values: pd.DataFrame, engine: RuleEngine) -> list[str]:
    return [engine.overall_status(row) for row in values[list(SENSOR_COLUMNS)].to_dict("records")]


def status_metrics(true_status: list[str], pred_status: list[str]) -> dict[str, Any]:
    cm = confusion_matrix(true_status, pred_status, labels=STATUS_LABELS)
    prec, rec, f1, support = precision_recall_fscore_support(
        true_status, pred_status, labels=STATUS_LABELS, zero_division=0
    )
    return {
        "labels": STATUS_LABELS,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_note": "baris = aktual (rule engine pada nilai aktual t+1), kolom = prediksi",
        "accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else None,
        "per_class": {
            label: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(STATUS_LABELS)
        },
        "recall_kritis": float(rec[STATUS_LABELS.index("Kritis")]) if support[2] else None,
    }


def _iso(ts) -> str:
    return pd.Timestamp(ts).isoformat()


def _atomic_write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_training(
    adapter: DataAdapter | None = None,
    models_dir: Path | None = None,
    n_splits: int = CV_SPLITS,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    adapter = adapter or get_adapter()
    models_dir = Path(models_dir) if models_dir else settings.models_dir
    log = progress or logger.info
    t0 = time.perf_counter()

    history = adapter.get_history(limit=None)
    if len(history) < MIN_TRAINING_HISTORY_ROWS:
        raise ValueError(
            f"Histori hanya {len(history)} baris; minimal {MIN_TRAINING_HISTORY_ROWS} baris (7 hari) untuk training"
        )
    include_aerator = should_include_aerator(history)
    X, Y = make_supervised(history, include_aerator)
    # Seasonal naive: prediksi t+1 = nilai pada jam yang sama kemarin (t-23 pada grid per jam).
    seasonal_all = history[list(SENSOR_COLUMNS)].shift(23).reindex(X.index)
    if seasonal_all.isna().any(axis=None):
        raise ValueError("Data seasonal naive (t-23) mengandung NaN pada sampel supervised")
    n_test = int(round(len(X) * TEST_FRACTION))
    n_train = len(X) - n_test
    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]
    Y_train, Y_test = Y.iloc[:n_train], Y.iloc[n_train:]
    seasonal_train, seasonal_test = seasonal_all.iloc[:n_train], seasonal_all.iloc[n_train:]
    log(
        f"Data: {len(history)} jam histori -> {len(X)} sampel supervised | "
        f"train {n_train} ({_iso(X_train.index[0])} .. {_iso(X_train.index[-1])}) | "
        f"test {n_test} ({_iso(X_test.index[0])} .. {_iso(X_test.index[-1])}) | aerator={include_aerator}"
    )

    trained_at = datetime.now(settings.tz).replace(microsecond=0)
    tag = "dummy" if adapter.data_source_label == "csv" else "pg"
    model_version = f"{settings.model_version_base}-{tag}-{trained_at:%Y%m%d%H%M}"
    engine = RuleEngine()

    per_target: dict[str, Any] = {}
    test_preds: dict[str, dict[str, np.ndarray]] = {f: {} for f in REPORT_FAMILIES}
    selected_preds: dict[str, np.ndarray] = {}
    final_models: dict[str, Any] = {}
    cv_folds = list(TimeSeriesSplit(n_splits=n_splits).split(X_train))

    for target in SENSOR_COLUMNS:
        log(f"[{target}] TimeSeriesSplit(n_splits={n_splits}) pada train ...")
        cv = cv_select(X_train, Y_train[target], target, n_splits)
        seasonal_maes = [
            mean_absolute_error(Y_train[target].iloc[va], seasonal_train[target].iloc[va])
            for _, va in cv_folds
        ]
        cv["seasonal_naive"] = {
            "best_params": {},
            "cv_mae": float(np.mean(seasonal_maes)),
            "cv_mae_std": float(np.std(seasonal_maes)),
        }
        selected = min(FAMILIES, key=lambda f: cv[f]["cv_mae"])
        test_metrics = {}
        for family in FAMILIES:
            est = make_estimator(family, cv[family]["best_params"], target)
            est.fit(X_train, Y_train[target])
            pred = est.predict(X_test)
            test_preds[family][target] = pred
            test_metrics[family] = regression_metrics(Y_test[target], pred)
        s_pred = seasonal_test[target].to_numpy(dtype=float)
        test_preds["seasonal_naive"][target] = s_pred
        test_metrics["seasonal_naive"] = regression_metrics(Y_test[target], s_pred)
        selected_preds[target] = test_preds[selected][target]
        final = make_estimator(selected, cv[selected]["best_params"], target)
        final.fit(X, Y[target])  # refit pada seluruh data untuk artefak produksi
        final_models[target] = (selected, final)
        per_target[target] = {
            "selected_algorithm": selected,
            "selected_params": cv[selected]["best_params"],
            "selection_criterion": "mean CV MAE (TimeSeriesSplit pada train)",
            "cv": cv,
            "test_metrics": test_metrics,
            "selected_beats_naive_on_test": test_metrics[selected]["mae"] < test_metrics["naive_persistence"]["mae"],
            "selected_beats_seasonal_naive_on_test": (
                test_metrics[selected]["mae"] < test_metrics["seasonal_naive"]["mae"]
            ),
        }
        log(f"[{target}] terpilih: {selected} {cv[selected]['best_params']} (CV MAE {cv[selected]['cv_mae']:.4f})")

    true_status = status_series(Y_test, engine)
    water_quality = {
        "selected_models": status_metrics(
            true_status, status_series(pd.DataFrame(selected_preds, index=Y_test.index), engine)
        ),
        "per_family": {
            f: status_metrics(true_status, status_series(pd.DataFrame(test_preds[f], index=Y_test.index), engine))
            for f in REPORT_FAMILIES
        },
        "test_status_distribution": pd.Series(true_status).value_counts().reindex(STATUS_LABELS, fill_value=0).to_dict(),
    }
    water_quality["test_status_distribution"] = {k: int(v) for k, v in water_quality["test_status_distribution"].items()}

    metrics: dict[str, Any] = {
        "model_version": model_version,
        "trained_at": trained_at.isoformat(),
        "data_source": adapter.data_source_label,
        "rows_history": int(len(history)),
        "rows_supervised": int(len(X)),
        "split": {
            "method": "chronological 80/20",
            "train_rows": int(n_train),
            "test_rows": int(n_test),
            "train_period": [_iso(X_train.index[0]), _iso(X_train.index[-1])],
            "test_period": [_iso(X_test.index[0]), _iso(X_test.index[-1])],
        },
        "cv": {"method": "TimeSeriesSplit (train only)", "n_splits": n_splits, "scoring": "MAE"},
        "feature_columns": list(X.columns),
        "include_aerator": include_aerator,
        "targets": per_target,
        "water_quality": water_quality,
        "final_model_fit": "train+test (seluruh data) setelah evaluasi",
        "training_seconds": round(time.perf_counter() - t0, 1),
    }

    bundles = {
        target: ModelBundle(
            target=target,
            model=model,
            feature_columns=list(X.columns),
            model_version=model_version,
            trained_at=trained_at.isoformat(),
            data_source=adapter.data_source_label,
            metrics={
                "algorithm": family,
                "params": per_target[target]["selected_params"],
                "cv_mae": per_target[target]["cv"][family]["cv_mae"],
                "test": per_target[target]["test_metrics"][family],
            },
        )
        for target, (family, model) in final_models.items()
    }
    save_bundles(bundles, models_dir)
    _atomic_write_json(metrics, Path(models_dir) / "metrics.json")
    log(f"Model tersimpan di {models_dir} (versi {model_version})")
    return metrics


def format_report(m: dict[str, Any]) -> str:
    lines = [
        "=" * 78,
        f"LAPORAN EVALUASI  | versi {m['model_version']} | sumber {m['data_source']}",
        f"Train {m['split']['train_rows']} baris, Test {m['split']['test_rows']} baris "
        f"(test: {m['split']['test_period'][0]} .. {m['split']['test_period'][1]})",
        "=" * 78,
    ]
    for target, info in m["targets"].items():
        lines.append(f"\n[{target}]  terpilih (via CV di train): {info['selected_algorithm']} {info['selected_params']}")
        lines.append(f"  {'model':<18}{'CV MAE':>9}{'Test MAE':>10}{'RMSE':>9}{'R2':>9}")
        for fam in REPORT_FAMILIES:
            t = info["test_metrics"][fam]
            mark = " *" if fam == info["selected_algorithm"] else ""
            lines.append(
                f"  {fam:<18}{info['cv'][fam]['cv_mae']:>9.4f}{t['mae']:>10.4f}{t['rmse']:>9.4f}{t['r2']:>9.4f}{mark}"
            )
    wq = m["water_quality"]
    lines.append(f"\nDistribusi status aktual di test: {wq['test_status_distribution']}")
    for name, sm in [("model terpilih", wq["selected_models"])] + [
        (f, wq["per_family"][f]) for f in REPORT_FAMILIES
    ]:
        rk = sm["recall_kritis"]
        lines.append(
            f"  {name:<18} akurasi {sm['accuracy']:.3f} | Recall Kritis "
            f"{'n/a' if rk is None else f'{rk:.3f}'} | Recall Waspada {sm['per_class']['Waspada']['recall']:.3f}"
        )
    cm = wq["selected_models"]["confusion_matrix"]
    lines.append("\nConfusion matrix model terpilih (baris=aktual, kolom=prediksi):")
    lines.append(f"  {'':<10}" + "".join(f"{lbl:>10}" for lbl in STATUS_LABELS))
    for lbl, row in zip(STATUS_LABELS, cm):
        lines.append(f"  {lbl:<10}" + "".join(f"{v:>10}" for v in row))
    lines.append(f"\nWaktu training: {m['training_seconds']} s")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Training model forecasting t+1")
    parser.add_argument("--splits", type=int, default=CV_SPLITS, help="jumlah fold TimeSeriesSplit")
    args = parser.parse_args()
    setup_logging()
    metrics = run_training(n_splits=args.splits)
    print(format_report(metrics))


if __name__ == "__main__":
    main()
