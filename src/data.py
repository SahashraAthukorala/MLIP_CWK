"""
data.py - Data ingestion, cleaning, splitting and the hand-over of the split between notebooks.

"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config



# Q1.2 Data ingestion : input schema check

def load_data(path: Path | str = config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw TNR CSV and check that it has the expected columns"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found at {path}. Put TNR_Data.csv in data/raw/."
        )
    df = pd.read_csv(path)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame, required: list[str] | None = None) -> None:
    """Raise a clear error if any required column is missing (input schema check)"""
    required = required or config.EXPECTED_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")


def file_md5(path: Path | str = config.RAW_DATA_PATH) -> str:
    """MD5 hash of the data file - stored with the model so we know which data trained it"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()



# Q1.5 Data cleaning: consistency fix

def fix_temperature(df: pd.DataFrame) -> pd.DataFrame:
    """Fix rows where temp is outside the min/max range (mid-point of min/max)"""
    df = df.copy()
    bad = (df["temp"] < df["temp_min"] - 0.01) | (df["temp"] > df["temp_max"] + 0.01)
    df.loc[bad, "temp"] = (df.loc[bad, "temp_min"] + df.loc[bad, "temp_max"]) / 2
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """The cleaning of notebook 01. It learns nothing from the data, so it is safe before the split"""
    df = fix_temperature(df)
    # Target as 0/1 integers - what scikit-learn metrics expect
    df[config.TARGET] = df[config.TARGET].astype(int)
    return df


 
# Stratified train/test split (made before anything is fitted: no leakage)

def split_data(df: pd.DataFrame):
    """Stratified 80/20 split so train and test keep the same incident rate"""
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )



# Q4.1 Reproducible hand over between notebooks: the prepared, split data

TRAIN_FILE = config.PROCESSED / "train.parquet"
TEST_FILE = config.PROCESSED / "test.parquet"
MANIFEST_FILE = config.PROCESSED / "manifest.json"


def save_processed(X_train, X_test, y_train, y_test) -> dict:
    """Save the split data and a manifest with the split details"""
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{config.TARGET: y_train}).to_parquet(TRAIN_FILE)
    X_test.assign(**{config.TARGET: y_test}).to_parquet(TEST_FILE)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_file": config.RAW_DATA_PATH.relative_to(config.ROOT).as_posix(),
        "raw_md5": file_md5(),
        "made_by": "notebooks/01_data_preparation.ipynb",
        "cleaning": ["temperature consistency fix (mid-point of temp_min/temp_max)", "target -> 0/1"],
        "split": {"method": "stratified train_test_split", "test_size": config.TEST_SIZE,
                  "random_state": config.RANDOM_STATE},
        "rows": {"train": len(X_train), "test": len(X_test)},
        "incident_rate": {"train": float(y_train.mean()), "test": float(y_test.mean())},
        "columns": list(X_train.columns),
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_processed(check_raw: bool = True):
    """Load the split data and check the manifest. If check_raw, also check the raw file's MD5"""
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError("No prepared data found - run notebooks/01_data_preparation.ipynb first.")
    manifest = json.loads(MANIFEST_FILE.read_text())
    if check_raw and manifest["raw_md5"] != file_md5():
        raise ValueError("data/raw has changed since the split was saved - re-run notebook 01.")
    train, test = pd.read_parquet(TRAIN_FILE), pd.read_parquet(TEST_FILE)
    return (train.drop(columns=[config.TARGET]), test.drop(columns=[config.TARGET]),
            train[config.TARGET], test[config.TARGET])
