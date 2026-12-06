# Databricks notebook source
# DBTITLE 1,05 — AI Inference Pipeline
# MAGIC %md
# MAGIC # 05 — AI Inference Pipeline (champion models → Gold AI tables)
# MAGIC
# MAGIC **Layer:** AI (scoring) · **Author:** PKBank AI enhancement · **Scheduling:** runs after 01 (features) via `00_AI_Pipeline_Drive`
# MAGIC
# MAGIC **Purpose:** Batch inference over the full feature population using the **champion** models from the
# MAGIC Unity Catalog registry (`banking.ml_models.*`), writing two idempotent Gold tables:
# MAGIC
# MAGIC | Gold table | Key | Contents |
# MAGIC | --- | --- | --- |
# MAGIC | `banking.gold.transaction_anomaly_alerts` | `txn_id` | Anomaly score (0–1), `NORMAL`/`ANOMALOUS` label, interpretable `flag_reason`, model version + score timestamp. The full scored population is kept (not only alerts) so dashboards/Genie can compute trends; alerts = rows labelled `ANOMALOUS`. |
# MAGIC | `banking.gold.ai_customer_risk_predictions` | `customer_id` | Predicted risk category, per-class probabilities, confidence, top-3 risk drivers, and the confirmed bureau grade for comparison. |
# MAGIC
# MAGIC **Idempotency:** Delta `MERGE` on the primary key — re-runs update scores in place; the champion
# MAGIC model version is recorded on every row, so re-scoring after a new champion is auditable.
# MAGIC
# MAGIC **Caveats:** Anomaly labels are AI-generated signals for review, **not** confirmed fraud. Risk
# MAGIC predictions are **not** credit decisions — the champion risk model's holdout accuracy is near
# MAGIC chance on this synthetic dataset (see notebook 03).
# MAGIC

# COMMAND ----------

# DBTITLE 1,Setup — load champion models + features
# DBTITLE 1,Setup — load champion models + feature tables
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

ANOMALY_MODEL = "banking.ml_models.transaction_anomaly_model"
RISK_MODEL = "banking.ml_models.customer_risk_model"

# Feature matrices must match the training-time contracts of 02 / 03 exactly
ANOMALY_FEATURES = [
    "amount", "hour_of_day", "day_of_week", "is_weekend", "is_night",
    "txn_count_prev_24h", "txn_count_prev_7d", "time_since_prev_txn_sec",
    "acct_txn_count", "acct_avg_amount", "acct_std_amount", "acct_max_amount",
    "acct_failed_txn_count", "acct_distinct_channels", "acct_distinct_types",
    "channel_share_acct", "type_share_acct", "is_acct_max_amount",
    "amount_vs_acct_avg", "amount_zscore_acct", "amount_vs_acct_max",
    "amount_pct_trainref",
]
RISK_FEATURES = [
    "age_years", "kyc_verified", "kyc_rejected",
    "num_accounts", "num_account_types", "total_balance", "avg_balance",
    "max_balance", "min_balance", "days_since_first_account",
    "txn_count", "txn_total_amount", "txn_avg_amount", "txn_max_amount",
    "failed_txn_count", "txn_distinct_channels", "night_txn_ratio",
    "weekend_txn_ratio", "days_since_last_txn",
    "gateway_events", "gateway_avg_processing_ms", "gateway_failed_count",
    "gateway_distinct_devices",
    "escrow_count", "escrow_overdue_count", "escrow_held_balance",
    "escrow_released_total",
    "credit_score", "external_active_loans", "external_overdue_amount",
]

mlflow.set_registry_uri("databricks-uc")

def champion_version(model_name):
    """Resolve the champion alias to a concrete version string (for audit columns)."""
    try:
        c = MlflowClient(registry_uri="databricks-uc")
        mv = c.get_model_version_by_alias(model_name, "champion")
        return f"v{mv.version}"
    except Exception:
        return "champion"

anomaly_model = mlflow.pyfunc.load_model(f"models:/{ANOMALY_MODEL}@champion")
risk_model = mlflow.pyfunc.load_model(f"models:/{RISK_MODEL}@champion")
anomaly_version = champion_version(ANOMALY_MODEL)
risk_version = champion_version(RISK_MODEL)
print(f"Loaded {ANOMALY_MODEL} {anomaly_version} and {RISK_MODEL} {risk_version}")

tx_pdf = spark.table("banking.ai.transaction_features").toPandas()
cust_pdf = spark.table("banking.ai.customer_risk_features").toPandas()
missing = (
    [c for c in ANOMALY_FEATURES if c not in tx_pdf.columns]
    + [c for c in RISK_FEATURES if c not in cust_pdf.columns]
)
assert not missing, f"Missing feature columns in AI feature tables: {missing}"
print(f"Loaded {len(tx_pdf):,} transactions and {len(cust_pdf):,} customers")

# COMMAND ----------

# DBTITLE 1,Score transactions + flag reasons
# DBTITLE 1,Score all transactions + build interpretable flag reasons
pred = anomaly_model.predict(tx_pdf[ANOMALY_FEATURES].copy()).set_index(tx_pdf.index)

alerts_pdf = tx_pdf[[
    "txn_id", "txn_timestamp", "customer_id", "account_id", "branch_code",
    "txn_type", "channel", "status", "amount",
    "amount_vs_acct_avg", "amount_zscore_acct", "amount_pct_trainref",
    "is_acct_max_amount", "is_night", "txn_count_prev_24h",
    "time_since_prev_txn_sec", "channel_share_acct", "acct_txn_count",
]].copy()
alerts_pdf["anomaly_score"] = pred["anomaly_score"].values
alerts_pdf["anomaly_label"] = pred["anomaly_label"].values

def flag_reason(r):
    """Human-readable explanation of why a transaction was flagged.
    Rules read the same interpretable features the model consumed."""
    if r["anomaly_label"] != "ANOMALOUS":
        return None
    reasons = []
    if pd.notnull(r["amount_vs_acct_avg"]) and r["amount_vs_acct_avg"] >= 3:
        reasons.append(f"amount {r['amount']:,.0f} is {r['amount_vs_acct_avg']:.1f}x this account's average")
    if pd.notnull(r["amount_zscore_acct"]) and abs(r["amount_zscore_acct"]) >= 3:
        reasons.append(f"amount is {r['amount_zscore_acct']:.1f} std deviations from this account's typical amount")
    if pd.notnull(r["is_acct_max_amount"]) and r["is_acct_max_amount"] == 1:
        reasons.append("largest amount recorded on this account so far (prior history)")
    if pd.notnull(r["amount_pct_trainref"]) and r["amount_pct_trainref"] >= 0.99:
        reasons.append("among the largest transactions bank-wide (vs training reference)")
    if pd.notnull(r["txn_count_prev_24h"]) and r["txn_count_prev_24h"] >= 5:
        reasons.append(f"high velocity: {int(r['txn_count_prev_24h'])} transactions in the prior 24h")
    if pd.notnull(r["time_since_prev_txn_sec"]) and r["time_since_prev_txn_sec"] <= 60:
        reasons.append("burst pattern: within 60 seconds of the previous transaction")
    if pd.notnull(r["is_night"]) and r["is_night"] == 1:
        reasons.append("night-time transaction (outside usual banking hours)")
    if (
        pd.notnull(r["channel_share_acct"]) and r["channel_share_acct"] <= 0.1
        and pd.notnull(r["acct_txn_count"]) and r["acct_txn_count"] >= 5
    ):
        reasons.append(f"rare channel for this account ({r['channel']}: {r['channel_share_acct']:.0%} of its history)")
    if not reasons:
        return f"composite deviation across multiple behavioural features (anomaly score {r['anomaly_score']:.3f})"
    return "; ".join(reasons) + f" [anomaly score {r['anomaly_score']:.3f}]"

alerts_pdf["flag_reason"] = alerts_pdf.apply(flag_reason, axis=1)
n_flagged = int((alerts_pdf["anomaly_label"] == "ANOMALOUS").sum())
print(f"Scored {len(alerts_pdf):,} transactions | flagged ANOMALOUS: {n_flagged} ({n_flagged / len(alerts_pdf):.2%})")
display(
    alerts_pdf.nlargest(10, "anomaly_score")
    [["txn_id", "txn_timestamp", "amount", "channel", "anomaly_score", "anomaly_label", "flag_reason"]]
)

# COMMAND ----------

# DBTITLE 1,MERGE transaction_anomaly_alerts
# DBTITLE 1,Idempotent MERGE into banking.gold.transaction_anomaly_alerts
spark.sql("""
    CREATE TABLE IF NOT EXISTS banking.gold.transaction_anomaly_alerts (
        txn_id BIGINT,
        txn_timestamp TIMESTAMP,
        customer_id INT,
        account_id BIGINT,
        branch_code VARCHAR(10),
        txn_type VARCHAR(20),
        channel VARCHAR(50),
        status VARCHAR(50),
        amount DOUBLE,
        anomaly_score DOUBLE,
        anomaly_label VARCHAR(20),
        flag_reason STRING,
        model_version VARCHAR(20),
        scored_at TIMESTAMP
    )
""")
spark.sql(
    "COMMENT ON TABLE banking.gold.transaction_anomaly_alerts IS "
    "'AI transaction anomaly scores from banking.ml_models.transaction_anomaly_model (Isolation Forest). "
    "Full scored population; alerts = rows with anomaly_label ANOMALOUS. AI-generated signals for review, "
    "NOT confirmed fraud. flag_reason explains each flag from interpretable features. "
    "Rebuilt idempotently by AI_ML/05 via MERGE on txn_id.'"
)

alerts_final = alerts_pdf[[
    "txn_id", "txn_timestamp", "customer_id", "account_id", "branch_code",
    "txn_type", "channel", "status", "amount",
    "anomaly_score", "anomaly_label", "flag_reason",
]]
spark.createDataFrame(alerts_final).createOrReplaceTempView("v_anomaly_alerts_src")

spark.sql(f"""
    MERGE INTO banking.gold.transaction_anomaly_alerts AS tgt
    USING (
        SELECT *, '{anomaly_version}' AS model_version, current_timestamp() AS scored_at
        FROM v_anomaly_alerts_src
    ) AS src
    ON tgt.txn_id = src.txn_id
    WHEN MATCHED THEN UPDATE SET *
    WHEN NOT MATCHED THEN INSERT *
""")
print(f"Merged {len(alerts_final):,} scored transactions into banking.gold.transaction_anomaly_alerts")

# COMMAND ----------

# DBTITLE 1,Score customers with champion risk model
# DBTITLE 1,Score all customers with the champion risk model
rpred = risk_model.predict(cust_pdf[RISK_FEATURES].copy()).set_index(cust_pdf.index)

risk_pdf = pd.DataFrame({
    "customer_id": cust_pdf["customer_id"].values,
    "predicted_risk_category": rpred["predicted_risk_category"].values,
    "confidence": rpred["confidence"].values,
    "top_risk_drivers": rpred["top_risk_drivers"].values,
})
for cls in ("high", "medium", "low"):
    col = f"prob_{cls}"
    risk_pdf[col] = rpred[col].values if col in rpred.columns else np.nan

# Confirmed bureau grade kept for comparison — clearly separated from the prediction
risk_pdf["confirmed_bureau_grade"] = cust_pdf["risk_grade"].values

print(f"Scored {len(risk_pdf):,} customers")
display(risk_pdf["predicted_risk_category"].value_counts().rename_axis("predicted_risk_category").reset_index(name="customers"))

# COMMAND ----------

# DBTITLE 1,MERGE ai_customer_risk_predictions
# DBTITLE 1,Idempotent MERGE into banking.gold.ai_customer_risk_predictions
spark.sql("""
    CREATE TABLE IF NOT EXISTS banking.gold.ai_customer_risk_predictions (
        customer_id INT,
        predicted_risk_category VARCHAR(10),
        confidence DOUBLE,
        prob_high DOUBLE,
        prob_medium DOUBLE,
        prob_low DOUBLE,
        top_risk_drivers STRING,
        confirmed_bureau_grade VARCHAR(10),
        model_version VARCHAR(20),
        scored_at TIMESTAMP
    )
""")
spark.sql(
    "COMMENT ON TABLE banking.gold.ai_customer_risk_predictions IS "
    "'AI-predicted customer risk categories from banking.ml_models.customer_risk_model (Random Forest). "
    "Predictive scores for review — NOT confirmed credit decisions or fraud findings. "
    "Champion model holdout accuracy is near chance on this synthetic dataset (see AI_ML/03). "
    "confirmed_bureau_grade is the independent bureau label kept for comparison. "
    "Rebuilt idempotently by AI_ML/05 via MERGE on customer_id.'"
)

spark.createDataFrame(risk_pdf).createOrReplaceTempView("v_risk_pred_src")

spark.sql(f"""
    MERGE INTO banking.gold.ai_customer_risk_predictions AS tgt
    USING (
        SELECT *, '{risk_version}' AS model_version, current_timestamp() AS scored_at
        FROM v_risk_pred_src
    ) AS src
    ON tgt.customer_id = src.customer_id
    WHEN MATCHED THEN UPDATE SET *
    WHEN NOT MATCHED THEN INSERT *
""")
print(f"Merged {len(risk_pdf):,} customer predictions into banking.gold.ai_customer_risk_predictions")

# COMMAND ----------

# DBTITLE 1,Verify Gold AI tables
# DBTITLE 1,Verify both Gold AI tables
from pyspark.sql import functions as F

anom = spark.table("banking.gold.transaction_anomaly_alerts")
risk = spark.table("banking.gold.ai_customer_risk_predictions")

anom_checks = anom.agg(
    F.count("*").alias("rows"), F.countDistinct("txn_id").alias("distinct_txns")
).collect()[0]
risk_checks = risk.agg(
    F.count("*").alias("rows"), F.countDistinct("customer_id").alias("distinct_customers")
).collect()[0]

assert anom_checks["rows"] == anom_checks["distinct_txns"] == len(alerts_final), (
    f"anomaly table rows {anom_checks['rows']} / distinct {anom_checks['distinct_txns']} != scored {len(alerts_final)}"
)
assert risk_checks["rows"] == risk_checks["distinct_customers"] == len(risk_pdf), (
    f"risk table rows {risk_checks['rows']} / distinct {risk_checks['distinct_customers']} != scored {len(risk_pdf)}"
)

print("Anomaly labels in Gold:")
display(anom.groupBy("anomaly_label").agg(
    F.count("*").alias("rows"),
    F.round(F.avg("anomaly_score"), 3).alias("avg_score"),
    F.max("anomaly_score").alias("max_score"),
))

print("Predicted risk categories in Gold:")
display(risk.groupBy("predicted_risk_category").agg(
    F.count("*").alias("customers"),
    F.round(F.avg("confidence"), 3).alias("avg_confidence"),
))

flagged = anom.filter("anomaly_label = 'ANOMALOUS'")
flagged_count = flagged.count()
assert flagged_count > 0, "Expected at least one ANOMALOUS transaction"
assert flagged.filter("flag_reason IS NOT NULL").count() == flagged_count, "Every flagged row must have a reason"

print("Top flagged transactions:")
display(flagged.orderBy(F.desc("anomaly_score")).select(
    "txn_id", "amount", "channel", "anomaly_score", "flag_reason"
).limit(10))
print(f"All verification checks passed ({flagged_count} flagged transactions, all with reasons)")

# COMMAND ----------

# DBTITLE 1,Exit
# DBTITLE 1,Exit — inference summary for the AI driver
import json

dbutils.notebook.exit(json.dumps({
    "status": "SUCCESS",
    "anomaly_table": "banking.gold.transaction_anomaly_alerts",
    "anomaly_rows": int(anom_checks["rows"]),
    "anomaly_flagged": int(flagged_count),
    "risk_table": "banking.gold.ai_customer_risk_predictions",
    "risk_rows": int(risk_checks["rows"]),
    "models": {"anomaly": anomaly_version, "risk": risk_version},
}))