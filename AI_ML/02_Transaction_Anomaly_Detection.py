# Databricks notebook source
# DBTITLE 1,02 — Transaction Anomaly Detection
# MAGIC %md
# MAGIC # 02 — Transaction Anomaly Detection (Isolation Forest)
# MAGIC
# MAGIC Trains an **unsupervised Isolation Forest** model over
# MAGIC `banking.ai.transaction_features` (built by 01) to flag unusual banking
# MAGIC transactions.
# MAGIC
# MAGIC **Methodology**
# MAGIC
# MAGIC * **Feature matrix**: numeric behavioural features (amount, time/calendar,
# MAGIC   per-account velocity, amount-vs-account-history statistics, channel/type
# MAGIC   familiarity, global amount percentile). Identity and context columns are
# MAGIC   excluded from the matrix.
# MAGIC * **Leakage control**: temporal split — the model is trained on the first 80% of
# MAGIC   transactions by `txn_timestamp` and evaluated on the most recent 20%, so the
# MAGIC   holdout metrics measure behaviour on unseen, *future* data. The median
# MAGIC   imputer is fit on the training period only.
# MAGIC * **Model**: `sklearn.ensemble.IsolationForest` with `contamination=0.01`
# MAGIC   (~1% of transactions flagged — a realistic alert rate for banking), fixed
# MAGIC   `random_state=42` for reproducibility.
# MAGIC * **Scores**: raw Isolation Forest score (higher = more anomalous) is normalized
# MAGIC   to `anomaly_score` in [0, 1]; the decision threshold is the training-period
# MAGIC   score quantile at `1 − contamination`. Both are embedded in the logged model,
# MAGIC   so inference (05) always uses the exact threshold the model was trained with.
# MAGIC * **MLflow**: parameters, training/holdout metrics (anomaly rate, score
# MAGIC   distribution, train-vs-holdout stability gap) and the model artifact are
# MAGIC   logged to experiment
# MAGIC   `/Users/chandanampavan@gmail.com/PKBank_AI/transaction_anomaly_detection`.
# MAGIC * **Unity Catalog**: the model is registered as
# MAGIC   `banking.ml_models.transaction_anomaly_model` and tagged alias **champion**,
# MAGIC   which routine inference resolves.
# MAGIC
# MAGIC This notebook is run by the separate **AI training job** — never on every
# MAGIC pipeline execution.

# COMMAND ----------

# DBTITLE 1,Setup — MLflow + constants
# DBTITLE 1,Setup — MLflow, UC registry, model constants
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

# Constants
MODEL_NAME = "banking.ml_models.transaction_anomaly_model"
EXPERIMENT_NAME = "/Users/chandanampavan@gmail.com/PKBank_AI/transaction_anomaly_detection"
CONTAMINATION = 0.01
RANDOM_STATE = 42
N_ESTIMATORS = 200

# Feature matrix — numeric behavioural features only (no identifiers)
FEATURE_COLS = [
    "amount", "hour_of_day", "day_of_week", "is_weekend", "is_night",
    "txn_count_prev_24h", "txn_count_prev_7d", "time_since_prev_txn_sec",
    "acct_txn_count", "acct_avg_amount", "acct_std_amount", "acct_max_amount",
    "acct_failed_txn_count", "acct_distinct_channels", "acct_distinct_types",
    "channel_share_acct", "type_share_acct", "is_acct_max_amount",
    "amount_vs_acct_avg", "amount_zscore_acct", "amount_vs_acct_max",
    "amount_pct_trainref",
]

spark.sql("CREATE SCHEMA IF NOT EXISTS banking.ml_models")
try:
    mlflow.set_registry_uri("databricks-uc")
    print("UC model registry active -> banking.ml_models")
except Exception as e:
    print("UC registry unavailable, falling back to workspace registry:", e)

mlflow.set_experiment(EXPERIMENT_NAME)
print(f"Experiment: {EXPERIMENT_NAME} | contamination={CONTAMINATION}")

# COMMAND ----------

# DBTITLE 1,Direction validation test (synthetic)
# DBTITLE 1,Direction validation test — synthetic normal vs anomalous points
# sklearn IsolationForest.score_samples returns LOWER values for MORE anomalous
# observations. This test proves the direction empirically before any real data
# is scored: synthetic inliers and planted outliers are scored, and we assert
# (1) raw scores are lower for outliers, and (2) the severity transform used in
# this notebook (1 - min-max) ranks outliers ABOVE inliers. If this fails, the
# model would silently flag the most NORMAL transactions.

_rng = np.random.RandomState(0)
X_in_synth = _rng.normal(0.0, 1.0, size=(1000, 2))
X_out_synth = _rng.uniform(20.0, 30.0, size=(25, 2))
X_synth = np.vstack([X_in_synth, X_out_synth])

_probe = IsolationForest(
    n_estimators=100, contamination=25 / len(X_synth), random_state=0
).fit(X_synth)
_raw_synth = _probe.score_samples(X_synth)

assert _raw_synth[:1000].mean() > _raw_synth[1000:].mean(), (
    "score_samples direction changed: raw scores are NOT lower for outliers — "
    "re-check the inversion logic below before training."
)

_s_min, _s_max = float(_raw_synth.min()), float(_raw_synth.max())
_sev_synth = 1.0 - (_raw_synth - _s_min) / (_s_max - _s_min)
assert _sev_synth[1000:].mean() > _sev_synth[:1000].mean(), (
    "severity transform does not rank outliers above inliers."
)

direction_test_passed = True
print(f"Direction test PASSED: synthetic outliers raw mean {_raw_synth[1000:].mean():.4f} "
      f"< inliers {_raw_synth[:1000].mean():.4f}; severity outliers {_sev_synth[1000:].mean():.3f} "
      f"> inliers {_sev_synth[:1000].mean():.3f}")


# COMMAND ----------

# DBTITLE 1,Load features + temporal split
# DBTITLE 1,Load features and split temporally (train = past, holdout = future)
tx_pdf = (
    spark.table("banking.ai.transaction_features")
    .select("txn_id", "txn_timestamp", *FEATURE_COLS)
    .toPandas()  # ~20k rows — safe for local scikit-learn training
)
print(f"Loaded {len(tx_pdf)} transactions")

# Clean numerics: infinities (e.g. division by a zero average) become NaN so the
# imputer can handle them; NaNs are structural (first txn, single-txn accounts).
tx_pdf[FEATURE_COLS] = tx_pdf[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)

# Temporal split: sort by time, first 80% trains, last 20% is the holdout.
tx_pdf = tx_pdf.sort_values("txn_timestamp").reset_index(drop=True)
split_idx = int(len(tx_pdf) * 0.8)
train_pdf = tx_pdf.iloc[:split_idx].copy()
holdout_pdf = tx_pdf.iloc[split_idx:].copy()
print(f"Train: {len(train_pdf)} rows | Holdout: {len(holdout_pdf)} rows")
print(f"Train window : {train_pdf['txn_timestamp'].min()} -> {train_pdf['txn_timestamp'].max()}")
print(f"Holdout window: {holdout_pdf['txn_timestamp'].min()} -> {holdout_pdf['txn_timestamp'].max()}")

# Imputer fit on TRAIN only (no holdout statistics leak into training)
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(train_pdf[FEATURE_COLS])
X_holdout = imputer.transform(holdout_pdf[FEATURE_COLS])
print(f"Feature matrix ready: {X_train.shape[1]} features")

# COMMAND ----------

# DBTITLE 1,Train Isolation Forest
# DBTITLE 1,Train Isolation Forest inside an MLflow run
iforest = IsolationForest(
    n_estimators=N_ESTIMATORS,
    contamination=CONTAMINATION,
    max_samples="auto",
    random_state=RANDOM_STATE,
)
iforest.fit(X_train)

# Raw scores: sklearn score_samples is LOWER for MORE anomalous points
# (negative = outlier) — proven by the synthetic direction test above.
train_raw = iforest.score_samples(X_train)
holdout_raw = iforest.score_samples(X_holdout)

# Threshold + normalization fitted on the TRAINING distribution: the lowest
# CONTAMINATION fraction of training scores defines the flagging cut-off.
threshold_raw = float(np.quantile(train_raw, CONTAMINATION))
raw_min, raw_max = float(train_raw.min()), float(train_raw.max())

def normalize_scores(raw):
    # Severity score in [0, 1]: HIGHER = more anomalous (raw inverted)
    return 1.0 - (raw - raw_min) / (raw_max - raw_min)

train_norm = normalize_scores(train_raw)
holdout_norm = normalize_scores(holdout_raw)
threshold_norm = float(1.0 - (threshold_raw - raw_min) / (raw_max - raw_min))

train_rate = float((train_norm >= threshold_norm).mean())
holdout_rate = float((holdout_norm >= threshold_norm).mean())

print(f"Threshold (normalized): {threshold_norm:.4f}")
print(f"Train anomaly rate   : {train_rate:.4%} (expected ≈ {CONTAMINATION:.0%})")
print(f"Holdout anomaly rate : {holdout_rate:.4%}")
print(f"Stability gap (holdout − train): {holdout_rate - train_rate:+.4%}")

# COMMAND ----------

# DBTITLE 1,Log to MLflow + register in UC
# DBTITLE 1,Pyfunc wrapper — embeds imputer, threshold and normalization
class AnomalyPyfuncModel(mlflow.pyfunc.PythonModel):
    """
    Isolation Forest wrapped for production inference. predict() takes a
    DataFrame with the training feature columns and returns anomaly_score
    (0–1, higher = more anomalous) and anomaly_label (NORMAL / ANOMALOUS)
    using the exact threshold and normalization fitted during training.
    """

    def __init__(self, model, imputer, feature_cols, threshold_norm, raw_min, raw_max):
        self.model = model
        self.imputer = imputer
        self.feature_cols = feature_cols
        self.threshold_norm = threshold_norm
        self.raw_min = raw_min
        self.raw_max = raw_max

    def predict(self, context, model_input):
        import numpy as np
        import pandas as pd

        X = pd.DataFrame(model_input).copy()
        X = X.replace([np.inf, -np.inf], np.nan)
        X = pd.DataFrame(
            self.imputer.transform(X[self.feature_cols]),
            columns=self.feature_cols,
            index=X.index,
        )
        # sklearn score_samples: LOWER raw = MORE anomalous. Invert into a
        # severity score in [0, 1] where HIGHER = more anomalous, and flag
        # rows whose severity clears the training-fitted threshold.
        raw = self.model.score_samples(X)
        severity = 1.0 - (raw - self.raw_min) / (self.raw_max - self.raw_min)
        return pd.DataFrame(
            {
                "anomaly_score": np.clip(severity, 0.0, 1.0),
                "anomaly_label": np.where(
                    severity >= self.threshold_norm, "ANOMALOUS", "NORMAL"
                ),
            },
            index=X.index,
        )


pyfunc_model = AnomalyPyfuncModel(
    iforest, imputer, FEATURE_COLS, threshold_norm, raw_min, raw_max
)

# Signature from real data so inference schema is enforced
input_example = train_pdf[FEATURE_COLS].head(50)
output_example = pyfunc_model.predict(None, input_example)


def _log_pyfunc(**kwargs):
    """mlflow 2.x uses artifact_path, 3.x uses name — support both."""
    try:
        return mlflow.pyfunc.log_model(name="model", **kwargs)
    except TypeError:
        return mlflow.pyfunc.log_model(artifact_path="model", **kwargs)


with mlflow.start_run(run_name=f"iforest_contam{CONTAMINATION}") as run:
    run_id = run.info.run_id

    mlflow.log_params({
        "algorithm": "IsolationForest",
        "n_estimators": N_ESTIMATORS,
        "contamination": CONTAMINATION,
        "random_state": RANDOM_STATE,
        "n_features": len(FEATURE_COLS),
        "train_rows": len(train_pdf),
        "holdout_rows": len(holdout_pdf),
        "train_start": str(train_pdf["txn_timestamp"].min()),
        "train_end": str(train_pdf["txn_timestamp"].max()),
        "threshold_norm": threshold_norm,
    })

    mlflow.log_metrics({
        "synthetic_direction_test_passed": 1.0 if direction_test_passed else 0.0,
        "train_anomaly_rate": train_rate,
        "holdout_anomaly_rate": holdout_rate,
        "anomaly_rate_stability_gap": holdout_rate - train_rate,
        "train_score_mean": float(train_norm.mean()),
        "train_score_std": float(train_norm.std()),
        "holdout_score_mean": float(holdout_norm.mean()),
        "holdout_score_std": float(holdout_norm.std()),
    })

    model_info = _log_pyfunc(
        python_model=pyfunc_model,
        input_example=input_example,
        signature=mlflow.models.infer_signature(input_example, output_example),
    )

    # Register in Unity Catalog and tag as champion for routine inference
    model_version = None
    try:
        mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
        model_version = mv.version
        client = MlflowClient(registry_uri="databricks-uc")
        client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        print(f"Registered {MODEL_NAME} version {mv.version} (alias: champion)")
    except Exception as e:
        print(f"UC registration skipped: {e}")
        print("The model artifact remains tracked in the MLflow run.")

print(f"MLflow run: {run_id}")

# COMMAND ----------

# DBTITLE 1,Evaluation — holdout behaviour
# DBTITLE 1,Evaluation — holdout behaviour of the flagged population
# Unsupervised sanity checks: (1) anomaly rate close to contamination target,
# (2) rate stable between train and holdout, (3) flagged rows look unusual.

holdout_pdf["anomaly_label"] = np.where(
    holdout_norm >= threshold_norm, "ANOMALOUS", "NORMAL"
)
holdout_pdf["anomaly_score"] = holdout_norm

print("Holdout flagged by anomaly label:")
display(
    holdout_pdf.groupby(["anomaly_label"])
    .agg(rows=("txn_id", "count"), avg_score=("anomaly_score", "mean"))
)

# The strongest anomalies in the holdout period, with their key drivers
anoms = holdout_pdf.nlargest(10, "anomaly_score")[
    ["txn_id", "anomaly_score", "amount", "amount_vs_acct_avg",
     "amount_zscore_acct", "txn_count_prev_24h", "time_since_prev_txn_sec",
     "is_night"]
]
print("Top 10 holdout anomalies (raw features that drive the score):")
display(anoms)

# COMMAND ----------

# DBTITLE 1,Exit — training summary
# DBTITLE 1,Exit — training summary for the AI driver
import json

summary = {
    "status": "SUCCESS",
    "mlflow_run_id": run_id,
    "model_name": MODEL_NAME,
    "model_version": str(model_version) if model_version else None,
    "train_rows": int(len(train_pdf)),
    "holdout_rows": int(len(holdout_pdf)),
    "train_anomaly_rate": round(train_rate, 4),
    "holdout_anomaly_rate": round(holdout_rate, 4),
    "threshold_norm": round(threshold_norm, 4),
}
print(json.dumps(summary, indent=2))

dbutils.notebook.exit(json.dumps(summary))

# COMMAND ----------

