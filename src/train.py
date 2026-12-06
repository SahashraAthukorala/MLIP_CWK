"""
train.py - Experiment logging with MLflow and saving versioned model artefacts

"""
from __future__ import annotations

import json
import logging
import platform
import warnings
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from mlflow.models import infer_signature

from src import config


# Q4.3 · Experimental logging: where the log is kept
def setup_mlflow() -> str:
    """Use the project's MLflow log and experiment. Returns a 'session' label (date and time)
    that groups all runs of one training run"""
    logging.getLogger("mlflow").setLevel(logging.ERROR)    # keep MLflow's routine notices out of the output
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT) is None:
        # artefacts go to mlruns/ 
        mlflow.create_experiment(config.MLFLOW_EXPERIMENT, artifact_location=config.MLFLOW_ARTIFACTS.as_posix())
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# Q4.3 Experimental logging of a grid search
def log_grid_search(name: str, search, session: str) -> None:
    """Log the grid search results to MLflow. Each setting is a nested run, and the best setting is logged
    as a separate run with the best parameters and the mean and std of each CV metric"""
    results = pd.DataFrame(search.cv_results_)
    best = results.loc[search.best_index_]
    with mlflow.start_run(run_name=f"{name}_grid_search"):
        mlflow.set_tags({"session": session, "model": name, "stage": "grid_search",
                         "cv": f"StratifiedKFold(n_splits={config.CV_FOLDS})"})
        mlflow.log_param("search_space", json.dumps(config.PARAM_GRIDS[name]))
        mlflow.log_params({f"best_{k.replace('model__', '')}": v for k, v in search.best_params_.items()})
        for metric in config.CV_SCORING:
            mlflow.log_metric(f"best_cv_{metric}_mean", best[f"mean_test_{metric}"])
            mlflow.log_metric(f"best_cv_{metric}_std", best[f"std_test_{metric}"])
        config.REPORTS.mkdir(parents=True, exist_ok=True)
        table = config.REPORTS / f"cv_results_{name}.csv"
        results.drop(columns="params").to_csv(table, index=False)
        mlflow.log_artifact(str(table))                     # every fold score of every setting

        for i, row in results.iterrows():
            with mlflow.start_run(run_name=f"{name}_setting_{i + 1}", nested=True):
                mlflow.set_tags({"session": session, "model": name, "stage": "setting"})
                mlflow.log_params({k.replace("model__", ""): v for k, v in row["params"].items()})
                for metric in config.CV_SCORING:
                    mlflow.log_metric(f"cv_{metric}_mean", row[f"mean_test_{metric}"])
                    mlflow.log_metric(f"cv_{metric}_std", row[f"std_test_{metric}"])
                mlflow.log_metric("train_pr_auc_mean", row["mean_train_pr_auc"])
                mlflow.log_metric("fit_time_s", row["mean_fit_time"])


# Q4.3 
# Q4.6 Log the released model as an MLflow model
def log_released_model(model, metadata: dict, X_example: pd.DataFrame, session: str) -> str:
    """Log the final model to MLflow, with the metadata and an example input for the signature"""
    example = X_example.head(5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # MLflow's note about integer columns
        signature = infer_signature(example, model.predict_proba(example)[:, 1])
    with mlflow.start_run(run_name=f"final_{metadata['model_name']}_v{metadata['model_version']}") as run:
        mlflow.set_tags({"session": session, "model": metadata["model_name"], "stage": "final",
                         "model_version": metadata["model_version"]})
        mlflow.log_params({**metadata["best_params"], "threshold": metadata["threshold"]})
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in metadata["test_metrics"].items()})
        mlflow.log_dict(metadata, "metadata.json")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mlflow.sklearn.log_model(
                model, name="model", signature=signature, input_example=example,
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,  # allows FeatureBuilder class
                code_paths=[str(config.ROOT / "src")],                 # own code, so the model loads anywhere
                pip_requirements=str(config.ROOT / "requirements.txt"),
            )
    return run.info.run_id


# Q4.6 Versioning & artefacts
def save_artefacts(model, metadata: dict, version: str = config.MODEL_VERSION, promote: bool = True):
    """Save the model and metadata to the versioned artefacts folder, and optionally promote it to LATEST"""
    config.MODELS.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS / f"tnr_model_v{version}.joblib"
    meta_path = config.MODELS / f"metadata_v{version}.json"
    metadata = {
        "model_version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        **metadata,
    }
    joblib.dump(model, model_path, compress=3)  # compressed to keep the file small
    meta_path.write_text(json.dumps(metadata, indent=2, default=str))
    if promote:
        (config.MODELS / "LATEST").write_text(version)
    return model_path, meta_path
