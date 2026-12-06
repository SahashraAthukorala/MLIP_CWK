"""
config.py - configuration file (every path, column list and constant) 

"""
from pathlib import Path


# Q1.2  Data ingestion: paths 

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT / "data" / "raw" / "TNR_Data.csv"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
CANDIDATES = MODELS / "candidates"   # every tuned model, versioned 
FIGURES = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"
PREDICTION_LOG = LOGS / "predictions.csv"

# Q4.3 MLflow experiment tracking runs, parameters and metrics are kept in a local SQLite file, and artefacts (CV tables, the logged model) in mlruns/

MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACTS = ROOT / "mlruns"
MLFLOW_EXPERIMENT = "tnr-incident-prediction"


# Q4.1 Reproducibility: fixed seed, split and CV settings

RANDOM_STATE = 42
TEST_SIZE = 0.20          # 80 / 20 stratified hold-out split
CV_FOLDS = 5              # stratified k-fold
MODEL_VERSION = "1.0.0"   # bump when the model is retrained


# Q1.2 input schema
# Q3.4 feature selection (columns kept / dropped, with reasons)

TARGET = "is_incident"
INDEX_COLUMN = "Unnamed: 0"   # row number saved with the CSV (not a feature)

# The 32 columns the raw CSV must contain 
EXPECTED_COLUMNS = [
    "Unnamed: 0", "origin", "dest", "location", "dwell_time",
    "on_train_bookings", "on_train_forecast", "off_train_bookings", "off_train_forecast",
    "temp", "feels_like", "temp_min", "temp_max", "pressure", "humidity", "wind_speed",
    "rain_1h", "snow_1h", "clouds_all", "weather_main", "year", "month", "day",
    "location_hour", "location_part_of_day", "origin_part_of_day", "dest_part_of_day",
    "train_route_id", "train_service", "train_class", "train_amplitude_record", TARGET,
]


# Q2 / Q3  Analysis settings

MIN_ROWS_PER_GROUP = 100      
REDUNDANCY_THRESHOLD = 0.95   # |r| above this = two numeric columns carry the same information
FIGURE_DPI = 120             


# Q3.3 Feature crossing: new features 
 
NEW_FEATURES = ["location_time", "load_ratio"]   

# Q3.4 Feature selection: columns removed, with the reason
 
DROP_COLUMNS = {
    "Unnamed: 0": "row number saved with the file, no information",
    "train_class": "one value only ('Azuma'), no information",
    "train_amplitude_record": "different on every row and r = 0.00 with the target: random noise",
    "year": "only 2023 and 2024; any future year would be a value the model has never seen",
    "temp_min": "r > 0.99 with temp (redundant); used only for the cleaning fix in Q1.5",
    "temp_max": "r > 0.99 with temp (redundant); used only for the cleaning fix in Q1.5",
    "feels_like": "r = 0.99 with temp (redundant)",
    "on_train_forecast": "r = 0.98 with on_train_bookings; its useful part is kept in load_ratio",
    "off_train_forecast": "r = 0.97 with off_train_bookings (redundant)",
}

# Features that go into the model 
NUMERIC_FEATURES = [
    "dwell_time", "on_train_bookings", "off_train_bookings", "temp", "pressure", "humidity",
    "wind_speed", "rain_1h", "snow_1h", "clouds_all", "location_hour",
    "load_ratio",        # new feature: bookings / forecast
]
CATEGORICAL_FEATURES = [
    "origin", "dest", "location", "weather_main", "month", "day", "location_part_of_day",
    "origin_part_of_day", "dest_part_of_day", "train_route_id",
    "train_service",     
    "location_time",     # new feature: station x part of day
]


# Q4.2 / Q4.4 Candidate models and their GridSearchCV search spaces
# "model__" = the parameter belongs to the "model" step of the pipeline

PARAM_GRIDS = {
    "logistic_regression": {
        "model__C": [0.001, 0.01, 0.1, 1, 10],          # regularisation: small C = simpler model
    },
    "random_forest": {
        "model__max_depth": [12, 24],                   # how deep each tree may grow
        "model__min_samples_leaf": [2, 8],              # smallest group of rows a leaf may hold
    },
    "hist_gradient_boosting": {
        "model__learning_rate": [0.05, 0.1],            # how much each new tree corrects the last
        "model__max_leaf_nodes": [15, 31],              # size of each tree
    },
}

# Q5.1 / Q5.2  Metrics computed in every cross-validation fold

CV_SCORING = {
    "pr_auc": "average_precision",   # main metric: precision-recall AUC, suited to 14.6% positives
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
}
SELECTION_METRIC = "pr_auc"           # GridSearchCV and model selection use this metric

# Q4.1 Number of training rows used by the reproducibility check
REPRO_CHECK_ROWS = 10000

# Q4.5 Number of rows used by the prediction shape test 
SHAPE_TEST_ROWS = 100

# Q5.5 Decision thresholds compared in the trade off table
TRADEOFF_THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

# Q5.5 Permutation importance of the chosen model 
IMPORTANCE_SAMPLE_ROWS = 5000
IMPORTANCE_REPEATS = 3


# Q1.1 / Q5.5 Business cost assumptions used to choose the decision threshold
# The brief states each delay minute costs ~GBP 250. We Assume an incident that is
# missed causes ~10 minutes of delay (GBP 2,500), while a false alarm costs one
# proactive staff intervention, valued at ~1 delay minute (GBP 250).

COST_PER_DELAY_MINUTE = 250
ASSUMED_DELAY_MINUTES_PER_INCIDENT = 10
COST_FALSE_NEGATIVE = COST_PER_DELAY_MINUTE * ASSUMED_DELAY_MINUTES_PER_INCIDENT  # 2,500
COST_FALSE_POSITIVE = COST_PER_DELAY_MINUTE * 1                                   # 250

 
# Q5.6 Deployment

API_URL = "http://127.0.0.1:8000"   # where `uvicorn app.api:app --port 8000` serves the API (used by the web app)
API_DEMO_BATCH_ROWS = 300           # unseen test rows sent to /predict_batch 


# Q5.7 Monitoring thresholds

PSI_WARN = 0.10     # 0.10 - 0.20: moderate shift, watch
PSI_ALERT = 0.20    # > 0.20: significant shift, investigate / retrain
RECALL_DROP_ALERT = 0.10  # alert if recall falls 10 points below the test result

# Q5.6 · Raw fields the model needs at prediction time

MODEL_INPUT_COLUMNS = [
    "origin", "dest", "location", "dwell_time", "on_train_bookings", "on_train_forecast",
    "off_train_bookings", "temp", "feels_like", "temp_min", "temp_max", "pressure",
    "humidity", "wind_speed", "rain_1h", "snow_1h", "clouds_all", "weather_main",
    "month", "day", "location_hour", "location_part_of_day", "origin_part_of_day",
    "dest_part_of_day", "train_route_id", "train_service",
]
