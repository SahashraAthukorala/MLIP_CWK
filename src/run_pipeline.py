"""
run_pipeline.py - Runs the whole pipeline end to end with one command.

"""
from __future__ import annotations

import json
import platform
import time

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from src import config, data, evaluate, features, registry, train


def candidate_models() -> dict:
    """the three candidate models"""
    return {
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=2000),
        "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                random_state=config.RANDOM_STATE),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=200, class_weight="balanced",
                                                                 random_state=config.RANDOM_STATE),
    }


def main() -> dict:
    start = time.time()
    results = {}

    # Notebook 01 load with schema check -> clean -> stratified split, saved for notebook 03
    raw = data.load_data(config.RAW_DATA_PATH)
    X_train, X_test, y_train, y_test = data.split_data(data.clean_data(raw))
    data.save_processed(X_train, X_test, y_train, y_test)
    X_train, X_test = X_train[config.MODEL_INPUT_COLUMNS], X_test[config.MODEL_INPUT_COLUMNS]
    print(f"[data] train {len(X_train):,} rows, test {len(X_test):,} rows")

    # Q4.3 MLflow tracking
    session = train.setup_mlflow() + " (run_pipeline)"

    # Q4.4 GridSearchCV with stratified 5-fold CV for every model, every setting logged
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    searches = {}
    for name, model in candidate_models().items():
        search = GridSearchCV(features.build_pipeline(model), config.PARAM_GRIDS[name],
                              scoring=config.CV_SCORING, refit=config.SELECTION_METRIC,
                              cv=cv, n_jobs=-1, return_train_score=True)
        search.fit(X_train, y_train)
        searches[name] = search
        train.log_grid_search(name, search, session)
        print(f"[Q4.4] {name}: best {search.best_params_} | CV PR-AUC {search.best_score_:.3f}")

    # Q4.5 Test: every tuned model predicts the correct shape
    rows = X_train.sample(config.SHAPE_TEST_ROWS, random_state=config.RANDOM_STATE)
    for name, search in searches.items():
        proba = search.predict_proba(rows)
        assert proba.shape == (len(rows), 2) and ((proba >= 0) & (proba <= 1)).all(), name
    print("[Q4.5] shape test passed for every model")

    # Q4.6 Save every tuned model with a version identifier and a metadata file
    config.CANDIDATES.mkdir(parents=True, exist_ok=True)
    cv_metrics = {}
    for name, search in searches.items():
        best = pd.DataFrame(search.cv_results_).loc[search.best_index_]
        cv_metrics[name] = {f"cv_{m}_{s}": float(best[f"{s}_test_{m}"])
                            for m in config.CV_SCORING for s in ["mean", "std"]}
        metadata = {
            "model_name": name, "model_version": config.MODEL_VERSION,
            "created_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "cv_metrics": cv_metrics[name], "input_columns": config.MODEL_INPUT_COLUMNS,
            "data_file_md5": data.file_md5(config.RAW_DATA_PATH), "train_rows": len(X_train),
        }
        model_file = config.CANDIDATES / f"{name}_v{config.MODEL_VERSION}.joblib"
        joblib.dump(search.best_estimator_, model_file, compress=3)
        model_file.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(f"[Q4.6] tuned models saved in {config.CANDIDATES.relative_to(config.ROOT)}")

    # Q5.1 Test set metrics at threshold 0.5
    test_proba = {name: search.predict_proba(X_test)[:, 1] for name, search in searches.items()}
    results["test_at_0.5"] = {name: evaluate.compute_metrics(y_test, proba, 0.5)
                              for name, proba in test_proba.items()}
    results["cv"] = cv_metrics

    # Q5.4 Choose the model with the highest mean CV PR-AUC (training data only)
    chosen_name = max(cv_metrics, key=lambda n: cv_metrics[n][f"cv_{config.SELECTION_METRIC}_mean"])
    chosen = searches[chosen_name].best_estimator_
    print(f"[Q5.4] chosen model: {chosen_name}")

    # Q5.5 (a) Cost optimal threshold from out-of-fold predictions on the training data
    oof_proba = cross_val_predict(chosen, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    threshold, _ = evaluate.choose_threshold(y_train, oof_proba)
    test_metrics = evaluate.compute_metrics(y_test, test_proba[chosen_name], threshold)
    print(f"[Q5.5] threshold {threshold:.2f} | test recall {test_metrics['recall']:.3f}, "
          f"precision {test_metrics['precision']:.3f}, cost £{test_metrics['expected_cost_gbp']:,}")

    # Q5.5 (d) Release: the chosen model with its threshold becomes the live version
    metadata = json.loads((config.CANDIDATES / f"{chosen_name}_v{config.MODEL_VERSION}.json").read_text())
    metadata.update({
        "stage": "run_pipeline: GridSearchCV over three model families",
        "selection_rule": f"highest mean CV {config.SELECTION_METRIC} (stratified {config.CV_FOLDS}-fold)",
        "threshold": threshold,
        "threshold_rule": f"lowest out-of-fold cost (missed incident £{config.COST_FALSE_NEGATIVE:,}, "
                          f"false alarm £{config.COST_FALSE_POSITIVE:,})",
        "test_metrics": test_metrics,
        "features": {"numeric": config.NUMERIC_FEATURES, "categorical": config.CATEGORICAL_FEATURES,
                     "new": config.NEW_FEATURES},
    })
    model_path, meta_path = train.save_artefacts(chosen, metadata, version=config.MODEL_VERSION, promote=False)
    registry.promote(config.MODEL_VERSION)
    run_id = train.log_released_model(chosen, json.loads(meta_path.read_text()), X_train, session)
    print(f"[release] {model_path.name} is live (models/LATEST = {registry.live_version()}); "
          f"MLflow model: runs:/{run_id}/model")

    results.update({"chosen_model": chosen_name, "threshold": threshold, "test_at_threshold": test_metrics,
                    "runtime_seconds": round(time.time() - start, 1)})
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"Done in {results['runtime_seconds']:.0f} s -> reports/results.json")
    return results


if __name__ == "__main__":
    main()
