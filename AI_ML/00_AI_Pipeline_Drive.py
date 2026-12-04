# Databricks notebook source
# DBTITLE 1,AI Pipeline Drive - Orchestrator
# MAGIC %md
# MAGIC # AI Pipeline Drive — Orchestrator
# MAGIC
# MAGIC Orchestrates the AI/ML layer: `01` features → (optional `02`/`03` training) → `05` inference (writes `banking.gold.transaction_anomaly_alerts` + `banking.gold.ai_customer_risk_predictions`) → `04` evaluation → `06` monitoring.
# MAGIC Every stage is wrapped in error handling: a failure is recorded in `banking.metadata.pipeline_runs` and reported in the exit JSON — **this notebook never raises**, so the master banking pipeline and e-mail alert are never broken by an AI failure.
# MAGIC
# MAGIC Widget `run_training` (default `false`): set to `true` to retrain both models before inference (used by the scheduled AI training job).

# COMMAND ----------

# DBTITLE 1,Run utils (audit helpers)
# MAGIC %run ./utils/ai_utils

# COMMAND ----------

# DBTITLE 1,Constants and stage runner
# --- Constants, widgets and shared stage runner ---------------------------------
from datetime import datetime, timezone
import json
import pandas as pd

# Unique run id for this AI driver execution (yyyymmddHHMMSS, matches pipeline_runs convention)
RUN_ID = int(datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"))
print(f"AI driver run_id: {RUN_ID}")

# Optional retraining (used by the scheduled AI training job; default false = inference only)
dbutils.widgets.text("run_training", "false")
RUN_TRAINING = dbutils.widgets.get("run_training").strip().lower() == "true"
print(f"run_training = {RUN_TRAINING}")

STAGE_TIMEOUT_SEC = 60 * 30
stages = {}

def run_stage(name):
    """Run a child notebook and capture its exit JSON. Errors are swallowed and recorded."""
    try:
        out = dbutils.notebook.run(f"/PKBank/AI_ML/{name}", STAGE_TIMEOUT_SEC)
        try:
            payload = json.loads(out) if (out or "").strip() else {}
        except ValueError:
            payload = {"raw": str(out)[:500]}
        payload.setdefault("status", "SUCCESS")
        stages[name] = payload
    except Exception as e:
        stages[name] = {"status": "FAILED", "error": str(e)[:500]}
    print(f"[stage] {name}: {stages[name].get('status')}")
    if stages[name].get("status") == "FAILED":
        print(f"[stage] {name} error: {stages[name].get('error')}")
    return stages[name]

# COMMAND ----------

# DBTITLE 1,Register AI gold tables in metadata
# --- Idempotent registration of the two AI gold tables in metadata.tables (ids 16, 17)
reg_rows = pd.DataFrame([
    {"table_id": 16, "table_name": "transaction_anomaly_alerts", "source_system": "ai",
     "source_schema": None, "source_table": None, "source_path": None,
     "target_layer": "gold", "bronze_schema": None, "silver_schema": None, "gold_schema": "gold",
     "active_flag": True, "load_order": 8, "created_at": datetime.now(timezone.utc)},
    {"table_id": 17, "table_name": "ai_customer_risk_predictions", "source_system": "ai",
     "source_schema": None, "source_table": None, "source_path": None,
     "target_layer": "gold", "bronze_schema": None, "silver_schema": None, "gold_schema": "gold",
     "active_flag": True, "load_order": 9, "created_at": datetime.now(timezone.utc)},
])
spark.createDataFrame(reg_rows).createOrReplaceTempView("v_ai_table_reg")
spark.sql("""
MERGE INTO banking.metadata.tables t
USING v_ai_table_reg s ON t.table_id = s.table_id
WHEN MATCHED THEN UPDATE SET
  t.table_name = s.table_name, t.source_system = s.source_system,
  t.target_layer = s.target_layer, t.gold_schema = s.gold_schema,
  t.active_flag = s.active_flag, t.load_order = s.load_order
WHEN NOT MATCHED THEN INSERT *
""")
display(spark.sql("""
SELECT table_id, table_name, source_system, target_layer, gold_schema, active_flag, load_order
FROM banking.metadata.tables WHERE table_id IN (16, 17) ORDER BY table_id
"""))

# COMMAND ----------

# DBTITLE 1,Run AI stages with audit
# --- Stage block 1: features -> (optional training) -> inference ----------------
# Inference (05) writes both AI gold tables (metadata table_ids 16/17), so the audit
# rows track the whole feature -> gold block. Training failures do NOT stop inference
# (the champion model version stays in place).
start_ai_audit(RUN_ID, 16, "gold.transaction_anomaly_alerts")
start_ai_audit(RUN_ID, 17, "gold.ai_customer_risk_predictions")

feat = run_stage("01_AI_Feature_Engineering")

if RUN_TRAINING:
    run_stage("02_Transaction_Anomaly_Detection")
    run_stage("03_Customer_Risk_Prediction")

inf = run_stage("05_AI_Inference_Pipeline") if feat.get("status") == "SUCCESS" else {"status": "SKIPPED"}

if feat.get("status") == "SUCCESS" and inf.get("status") == "SUCCESS":
    # Row counts straight from the exit JSON, with a direct count fallback
    anomaly_n = inf.get("anomaly_rows") or spark.table("banking.gold.transaction_anomaly_alerts").count()
    risk_n = inf.get("risk_rows") or spark.table("banking.gold.ai_customer_risk_predictions").count()
    finish_ai_audit(RUN_ID, 16, "SUCCESS", records=anomaly_n)
    finish_ai_audit(RUN_ID, 17, "SUCCESS", records=risk_n)
else:
    err = (inf if inf.get("status") != "SKIPPED" else feat).get("error", "upstream stage failed")
    finish_ai_audit(RUN_ID, 16, "FAILED", error_message=err)
    finish_ai_audit(RUN_ID, 17, "FAILED", error_message=err)

# --- Stage block 2: evaluation + monitoring (independent, errors swallowed) -----
run_stage("04_Model_Evaluation_MLflow")
run_stage("06_AI_Pipeline_Monitoring_Assistant")

# COMMAND ----------

# DBTITLE 1,Summary and exit JSON
# --- Summary and exit -----------------------------------------------------------
statuses = {k: v.get("status") for k, v in stages.items()}
gold_ok = feat.get("status") == "SUCCESS" and inf.get("status") == "SUCCESS"
if all(v == "SUCCESS" for v in statuses.values()):
    overall = "SUCCESS"
elif gold_ok:
    overall = "PARTIAL"
else:
    overall = "FAILED"

summary = {
    "status": overall,
    "run_id": RUN_ID,
    "driver": "00_AI_Pipeline_Drive",
    "run_training": RUN_TRAINING,
    "stages": statuses,
    "anomaly_alerts_rows": anomaly_n if statuses.get("05_AI_Inference_Pipeline") == "SUCCESS" else None,
    "ai_risk_rows": risk_n if statuses.get("05_AI_Inference_Pipeline") == "SUCCESS" else None,
    "metadata_rows_registered": [16, 17],
}
print(json.dumps(summary, indent=2))

display(spark.sql(f"""
SELECT run_id, table_id, layer, status, number_of_records, start_time, end_time
FROM banking.metadata.pipeline_runs WHERE run_id = {RUN_ID} AND table_id IN (16, 17) ORDER BY table_id
"""))

# Never raise: the master banking pipeline must not break on an AI failure.
dbutils.notebook.exit(json.dumps(summary))