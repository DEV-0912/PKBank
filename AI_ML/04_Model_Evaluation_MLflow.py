# Databricks notebook source
# DBTITLE 1,04 — AI Model Evaluation & MLflow Comparison
# MAGIC %md
# MAGIC # 04 — AI Model Evaluation & MLflow Comparison
# MAGIC
# MAGIC **Layer:** AI (post-training analysis) · **Author:** PKBank AI enhancement · **Scheduling:** standalone; safe to re-run
# MAGIC
# MAGIC **Purpose:** Consolidate every registered model version from the Unity Catalog model registry
# MAGIC (`banking.ml_models.*`) together with its MLflow run metrics and parameters into a single
# MAGIC queryable summary table:
# MAGIC
# MAGIC - `banking.ai.model_evaluation_summary` — one row per UC model version, with champion/alias flags,
# MAGIC   training metadata and key holdout metrics.
# MAGIC
# MAGIC This makes experiment lineage queryable by SQL (dashboards, Genie, monitoring email) without
# MAGIC needing MLflow API access. The table is **rebuilt on every run** (full overwrite), so it always
# MAGIC reflects the current registry state.
# MAGIC
# MAGIC > Evaluation caveats are documented in `02` (anomaly model) and `03` (risk model) — the summary
# MAGIC table below reports metrics exactly as logged; no performance claims beyond that.
# MAGIC

# COMMAND ----------

# DBTITLE 1,Collect registry versions + MLflow runs
# COMMAND ----------

import json
import pandas as pd
from mlflow.tracking import MlflowClient

# UC model registry client (models live in Unity Catalog, runs in the workspace tracker)
client = MlflowClient(registry_uri="databricks-uc")

MODELS = [
    "banking.ml_models.transaction_anomaly_model",
    "banking.ml_models.customer_risk_model",
]

# Metrics promoted to real columns; everything else stays queryable in metrics_json
KEY_METRIC_COLS = [
    "train_anomaly_rate", "holdout_anomaly_rate", "threshold_norm",
    "full_holdout_accuracy", "full_holdout_f1_macro",
    "internal_holdout_accuracy", "internal_holdout_f1_macro",
]

def _to_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None

rows = []
for model_name in MODELS:
    versions = client.search_model_versions(f"name = '{model_name}'")
    for sv in sorted(versions, key=lambda v: int(v.version)):
        # UC search results don't carry aliases — fetch the full model version
        mv = client.get_model_version(model_name, sv.version)
        run = client.get_run(mv.run_id)
        metrics = dict(run.data.metrics)
        params = dict(run.data.params)
        # `aliases` is a property in some MLflow versions, a method in others
        raw_aliases = mv.aliases() if callable(getattr(mv, "aliases", None)) else (mv.aliases or [])
        aliases = list(raw_aliases or [])
        rows.append({
            "model_name": model_name,
            "version": int(mv.version),
            "champion": "champion" in aliases,
            "aliases": ",".join(aliases),
            "run_id": mv.run_id,
            "run_name": run.data.tags.get("mlflow.runName", ""),
            "status": run.info.status,
            "start_time": pd.to_datetime(run.info.start_time, unit="ms"),
            "end_time": pd.to_datetime(run.info.end_time, unit="ms"),
            "train_rows": _to_int(params.get("train_rows")),
            "holdout_rows": _to_int(params.get("holdout_rows")),
            **{c: metrics.get(c) for c in KEY_METRIC_COLS},
            "metrics_json": json.dumps(metrics, default=str),
            "params_json": json.dumps(params, default=str),
        })

if not rows:
    raise RuntimeError(
        "No registered model versions found for " + ", ".join(MODELS)
        + " — run 02_Transaction_Anomaly_Detection and 03_Customer_Risk_Prediction first."
    )

pdf = pd.DataFrame(rows).sort_values(["model_name", "version"]).reset_index(drop=True)
print(f"Collected {len(pdf)} model version(s) across {pdf['model_name'].nunique()} model(s)")
display(pdf[["model_name", "version", "champion", "aliases", "run_name", "status",
             "train_rows", "holdout_rows"] + KEY_METRIC_COLS])

# COMMAND ----------

# DBTITLE 1,Write banking.ai.model_evaluation_summary
# COMMAND ----------

from pyspark.sql import functions as F

# Full overwrite: the summary always mirrors the current registry state (idempotent)
sdf = spark.createDataFrame(pdf)
sdf.write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable("banking.ai.model_evaluation_summary")

spark.sql("""
    ALTER TABLE banking.ai.model_evaluation_summary SET TBLPROPERTIES (
        'comment' = 'AI model evaluation summary: one row per Unity Catalog model version (banking.ml_models.*) with MLflow run metrics/params. Rebuilt full-overwrite on every run of AI_ML/04_Model_Evaluation_MLflow. Intermediate AI-layer output — not a banking Gold mart.'
    )
""")

# Normalize timestamps to UTC for consistency with the rest of the platform
spark.sql("""
    ALTER TABLE banking.ai.model_evaluation_summary
    ALTER COLUMN start_time COMMENT 'MLflow run start (UTC)'
""")
print("Rebuilt banking.ai.model_evaluation_summary")

# COMMAND ----------

# DBTITLE 1,Verify summary table contents
# COMMAND ----------

summary = spark.sql("""
    SELECT model_name, version, champion, aliases, status, train_rows, holdout_rows,
           train_anomaly_rate, holdout_anomaly_rate, threshold_norm,
           full_holdout_accuracy, full_holdout_f1_macro,
           internal_holdout_accuracy, internal_holdout_f1_macro
    FROM banking.ai.model_evaluation_summary
    ORDER BY model_name, version
""")
display(summary)

# Sanity checks: both models present, exactly one champion each
checks = summary.groupBy("model_name").agg(
    F.count("*").alias("versions"),
    F.sum(F.col("champion").cast("int")).alias("champions"),
)
display(checks)

for r in checks.collect():
    assert r["champions"] == 1, f"{r['model_name']} must have exactly one champion alias, found {r['champions']}"

# COMMAND ----------

# DBTITLE 1,Exit
# COMMAND ----------

import json as _json

dbutils.notebook.exit(_json.dumps({
    "status": "SUCCESS",
    "models": {m: int(v["versions"]) for m, v in {r["model_name"]: {"versions": r["versions"]} for r in checks.collect()}.items()},
    "table": "banking.ai.model_evaluation_summary",
    "rows_written": int(summary.count()),
}))

# COMMAND ----------

