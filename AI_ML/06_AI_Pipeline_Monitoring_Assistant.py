# Databricks notebook source
# DBTITLE 1,06 — AI Pipeline Monitoring Assistant
# MAGIC %md
# MAGIC # 06 — AI Pipeline Monitoring Assistant
# MAGIC
# MAGIC **Layer:** AI (monitoring) · **Author:** PKBank AI enhancement · **Scheduling:** runs after the banking pipeline via `00_AI_Pipeline_Drive` (or independently)
# MAGIC
# MAGIC **Purpose:** A **deterministic, rule-based monitoring assistant** that reads the platform's own
# MAGIC operational metadata and produces actionable findings — no invented information:
# MAGIC
# MAGIC * **Pipeline failures** from `banking.metadata.pipeline_runs` (joined to `banking.metadata.tables`
# MAGIC   to name the failed table and layer), grouped by table + normalized error signature.
# MAGIC * **Recurring failure patterns** — the same table failing with the same error signature ≥ 2 times.
# MAGIC * **Stale runs** — `INPROGRESS` runs that never recorded an end time (interrupted executions).
# MAGIC * **Escrow data-quality rejection patterns** from `banking.silver.escrow_ledger_rejects`, split by
# MAGIC   individual reject reason with sample escrow ids.
# MAGIC * **Root-cause hypotheses + troubleshooting steps** from a keyword rule base (connection, auth,
# MAGIC   schema drift, duplicate keys, watermark, resource exhaustion) — each finding carries its
# MAGIC   suggested cause and recommended next step.
# MAGIC
# MAGIC **Output:** `banking.ai.pipeline_health_summary` — one row per finding, fully rebuilt (overwrite)
# MAGIC on every run, timestamped via `generated_at`. The existing `Send_Email` notebook consumes this
# MAGIC table (guarded) to add an AI monitoring section to the Gmail digest.
# MAGIC
# MAGIC > This is deliberately **not** an LLM call: findings are derived from real audit data with a
# MAGIC > transparent rule base, so every claim in the email is traceable to a row in a Unity Catalog table.
# MAGIC

# COMMAND ----------

# DBTITLE 1,Setup — load run history + quarantine
# DBTITLE 1,Setup — load run history and escrow quarantine
import pandas as pd
from datetime import datetime, timezone
from pyspark.sql import functions as F

GENERATED_AT = datetime.now(timezone.utc)
STALE_HOURS = 6  # a run still INPROGRESS after this many hours is treated as interrupted

runs = spark.sql("""
    SELECT p.run_id, p.table_id, t.table_name, p.layer, p.start_time, p.end_time,
           p.status, p.number_of_records, p.error_message
    FROM banking.metadata.pipeline_runs p
    LEFT JOIN banking.metadata.tables t ON p.table_id = t.table_id
""")

overview = runs.agg(
    F.count("*").alias("total_runs"),
    F.sum(F.when(F.col("status") == "SUCCESS", 1).otherwise(0)).alias("successful"),
    F.sum(F.when(F.col("status") == "INPROGRESS", 1).otherwise(0)).alias("in_progress"),
    F.sum(F.when(~F.col("status").isin("SUCCESS", "INPROGRESS"), 1).otherwise(0)).alias("failed"),
    F.min("start_time").alias("first_seen"),
    F.max("start_time").alias("last_seen"),
).collect()[0]
ov = overview.asDict()
ov["success_rate"] = round(ov["successful"] / ov["total_runs"], 4) if ov["total_runs"] else None
print(f"Pipeline history: {ov['total_runs']} runs | success {ov['successful']} | "
      f"failed {ov['failed']} | in-progress {ov['in_progress']} | rate {ov['success_rate']:.1%}")
print(f"Window: {ov['first_seen']} -> {ov['last_seen']}")

rejects = spark.table("banking.silver.escrow_ledger_rejects")
print(f"Escrow quarantined rows: {rejects.count()}")

# COMMAND ----------

# DBTITLE 1,Build monitoring findings
# DBTITLE 1,Build findings — failures, recurring patterns, stale runs, escrow rejects
findings = []

# ---- Rule-based root-cause knowledge base (deterministic, data-grounded)
ROOT_CAUSE_RULES = [
    ("connection|timeout|jdbc|network|unreachable",
     "Source connectivity issue",
     "Check VPN/firewall rules for the Azure SQL Server / Unity Catalog Volume endpoint; verify the connection and retry the task."),
    ("auth|credential|permission|denied|403|token|secret",
     "Authentication or authorization failure",
     "Re-grant or rotate the credentials used by the ingestion job; verify Unity Catalog privileges on the target schema."),
    ("column|schema|cast|type mismatch|struct|parsing",
     "Schema drift in source data",
     "Compare the source schema against metadata.tables expectations; widen silver casts or route changed fields through _rescued_data."),
    ("duplicate|unique constraint|merge",
     "Key duplication during MERGE",
     "Validate the business keys in metadata.tables and de-duplicate the incoming batch before merge."),
    ("watermark|incremental",
     "Watermark / incremental state issue",
     "Validate watermark values in metadata.tables against source max timestamps; consider a one-off full reload."),
    ("quota|limit|memory|oom|shuffle",
     "Resource exhaustion",
     "Review compute sizing and batch sizes for the failing task; consider increasing shuffle partitions."),
]
DEFAULT_CAUSE = ("Unclassified failure",
                 "Inspect the run logs in the Lakeflow Jobs UI for this run_id; if it is a new error pattern, add it to the rule base in this notebook.")

def classify(error_message):
    msg = (error_message or "").lower()
    for pattern, cause, action in ROOT_CAUSE_RULES:
        if any(k in msg for k in pattern.split("|")):
            return cause, action
    return DEFAULT_CAUSE

# ---- 1) Failed runs grouped by table + normalized error signature
failed_pdf = (
    runs.filter("status NOT IN ('SUCCESS', 'INPROGRESS')")
    .withColumn("error_signature",
                F.regexp_replace(F.lower(F.coalesce(F.col("error_message"), F.lit("no error message"))), "[0-9]+", "#"))
    .groupBy("table_id", "table_name", "layer", "error_signature")
    .agg(F.count("*").alias("occurrences"),
         F.min("start_time").alias("first_seen"),
         F.max("start_time").alias("last_seen"),
         F.max("error_message").alias("error_message"))
    .toPandas()
)
for _, r in failed_pdf.iterrows():
    cause, action = classify(r["error_message"])
    recurring = r["occurrences"] >= 2
    findings.append({
        "finding_id": f"FAIL-{r['table_id']}-{abs(hash(r['error_signature'])) % 10**6}",
        "finding_type": "RECURRING_FAILURE" if recurring else "PIPELINE_FAILURE",
        "severity": "CRITICAL" if recurring else "HIGH",
        "table_name": r["table_name"], "layer": r["layer"],
        "occurrences": int(r["occurrences"]),
        "first_seen": r["first_seen"], "last_seen": r["last_seen"],
        "details": f"{r['occurrences']} failed run(s) for {r['table_name']} ({r['layer']}): {r['error_message']}",
        "suggested_root_cause": cause,
        "recommended_action": action,
    })

# ---- 2) Stale runs: started but never finished
stale_pdf = (
    runs.filter("status IN ('INPROGRESS', 'RUNNING')")
    .filter(F.col("start_time") < F.current_timestamp() - F.expr(f"INTERVAL {STALE_HOURS} HOURS"))
    .toPandas()
)
for _, r in stale_pdf.iterrows():
    findings.append({
        "finding_id": f"STALE-{r['run_id']}",
        "finding_type": "STALE_RUN", "severity": "HIGH",
        "table_name": r["table_name"], "layer": r["layer"], "occurrences": 1,
        "first_seen": r["start_time"], "last_seen": r["start_time"],
        "details": (f"Run {r['run_id']} for {r['table_name']} ({r['layer']}) started "
                    f"{r['start_time']} and never completed; no end time or record count recorded."),
        "suggested_root_cause": "Run interrupted before completion (cluster terminated, job cancelled, or process crash before the audit row was updated).",
        "recommended_action": (f"Compare run_id {r['run_id']} with the Lakeflow Jobs run history; if no active run "
                                "exists, mark the audit row as failed and re-run the affected table task."),
    })

# ---- 3) Escrow data-quality rejection patterns
ESCROW_ACTIONS = {
    "unknown_account": "Reconcile the referenced account against silver.accounts; fix the reference at source and reprocess the quarantined record.",
    "invalid_opened_amount": "Verify escrow opened_amount at source (must be positive); correct or write off the quarantined record.",
    "negative_current_balance": "Recompute current_balance = opened - released at source; investigate release events that made it negative.",
    "released_exceeds_opened": "Investigate source release events where released_amount exceeds opened_amount; correct before reprocessing.",
}
reject_pdf = (
    rejects.select("escrow_id", "reject_reasons", "rejected_at",
                  F.explode(F.split(F.col("reject_reasons"), ",")).alias("reason_raw"))
    .withColumn("reason", F.trim("reason_raw"))
    .groupBy("reason")
    .agg(F.count("*").alias("occurrences"),
         F.min("rejected_at").alias("first_seen"),
         F.max("rejected_at").alias("last_seen"),
         F.concat_ws(", ", F.collect_list("escrow_id")).alias("sample_escrow_ids"))
    .toPandas()
)
for _, r in reject_pdf.iterrows():
    findings.append({
        "finding_id": f"ESCROW-{r['reason'].upper()}",
        "finding_type": "ESCROW_REJECT_PATTERN", "severity": "MEDIUM",
        "table_name": "escrow_ledger", "layer": "Silver",
        "occurrences": int(r["occurrences"]),
        "first_seen": r["first_seen"], "last_seen": r["last_seen"],
        "details": (f"{r['occurrences']} quarantined escrow row(s) rejected for '{r['reason']}' "
                    f"(samples: {r['sample_escrow_ids']})."),
        "suggested_root_cause": "Source rows violating escrow data-quality expectations during Silver validation.",
        "recommended_action": ESCROW_ACTIONS.get(
            r["reason"],
            "Review the quarantined rows in banking.silver.escrow_ledger_rejects and correct at source before reprocessing."),
    })

# ---- 4) Overall health snapshot (feeds the email header)
findings.append({
    "finding_id": "OVERVIEW",
    "finding_type": "OVERVIEW", "severity": "INFO",
    "table_name": None, "layer": None,
    "occurrences": int(ov["total_runs"]),
    "first_seen": ov["first_seen"], "last_seen": ov["last_seen"],
    "details": (f"{ov['total_runs']} pipeline runs recorded: {ov['successful']} succeeded, "
                f"{ov['failed']} failed, {ov['in_progress']} in progress "
                f"(success rate {ov['success_rate']:.1%}). {rejects.count()} escrow rows quarantined."),
    "suggested_root_cause": None,
    "recommended_action": None,
})

findings_pdf = pd.DataFrame(findings, columns=[
    "finding_id", "finding_type", "severity", "table_name", "layer", "occurrences",
    "first_seen", "last_seen", "details", "suggested_root_cause", "recommended_action",
])
print(f"Generated {len(findings_pdf)} finding(s): {findings_pdf['finding_type'].value_counts().to_dict()}")

# COMMAND ----------

# DBTITLE 1,Write banking.ai.pipeline_health_summary
# DBTITLE 1,Rebuild banking.ai.pipeline_health_summary (full overwrite)
spark.sql("""
    CREATE TABLE IF NOT EXISTS banking.ai.pipeline_health_summary (
        finding_id STRING,
        finding_type VARCHAR(30),
        severity VARCHAR(10),
        table_name STRING,
        layer VARCHAR(10),
        occurrences INT,
        first_seen TIMESTAMP,
        last_seen TIMESTAMP,
        details STRING,
        suggested_root_cause STRING,
        recommended_action STRING,
        generated_at TIMESTAMP
    )
""")
spark.sql(
    "COMMENT ON TABLE banking.ai.pipeline_health_summary IS "
    "'AI pipeline monitoring findings derived from banking.metadata.pipeline_runs and "
    "banking.silver.escrow_ledger_rejects: pipeline failures, recurring failure patterns, stale runs "
    "and escrow data-quality rejection patterns, with rule-based root-cause hypotheses and "
    "recommended troubleshooting steps. Fully rebuilt (overwrite) on each run of AI_ML/06. "
    "Send_Email consumes this table (guarded) for the Gmail AI summary section.'"
)

findings_pdf["generated_at"] = GENERATED_AT
(spark.createDataFrame(findings_pdf)
 .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable("banking.ai.pipeline_health_summary"))
print(f"Wrote {len(findings_pdf)} finding(s) to banking.ai.pipeline_health_summary")

# COMMAND ----------

# DBTITLE 1,Verify findings vs sources
# DBTITLE 1,Verify findings against source tables
health = spark.table("banking.ai.pipeline_health_summary")

# OVERVIEW row must exist and match the total number of pipeline runs
ov_row = health.filter("finding_type = 'OVERVIEW'").collect()[0]
src_total = spark.table("banking.metadata.pipeline_runs").count()
assert ov_row["occurrences"] == src_total, "OVERVIEW occurrences must equal total pipeline runs"

# Failure findings must reconcile with actual failed runs in the audit table
src_failed = spark.sql(
    "SELECT COUNT(*) AS c FROM banking.metadata.pipeline_runs "
    "WHERE status NOT IN ('SUCCESS', 'INPROGRESS')"
).collect()[0]["c"]
fail_rows = health.filter("finding_type IN ('PIPELINE_FAILURE', 'RECURRING_FAILURE')")
if src_failed > 0:
    assert fail_rows.agg({"occurrences": "sum"}).collect()[0][0] == src_failed, \
        "Failure occurrences must sum to the failed-run count"
else:
    assert fail_rows.count() == 0, "No failures in audit table, but failure findings were generated"

# Escrow findings must cover every distinct reject reason
src_reasons = (rejects
               .select(F.explode(F.split("reject_reasons", ",")).alias("reason"))
               .select(F.trim("reason").alias("reason")).distinct().count())
escrow_rows = health.filter("finding_type = 'ESCROW_REJECT_PATTERN'")
assert escrow_rows.count() == src_reasons, \
    f"Escrow findings ({escrow_rows.count()}) must equal distinct reject reasons ({src_reasons})"

display(health.orderBy(F.col("severity"), F.desc("last_seen")).select(
    "finding_id", "finding_type", "severity", "table_name", "layer",
    "occurrences", "last_seen", "details", "suggested_root_cause", "recommended_action"))
print(f"Verified {health.count()} finding(s); all consistency checks passed")

# COMMAND ----------

# DBTITLE 1,Exit
# DBTITLE 1,Exit — monitoring summary for the AI driver
import json

by_type = {r["finding_type"]: int(r["count"]) for r in health.groupBy("finding_type").count().collect()}
dbutils.notebook.exit(json.dumps({
    "status": "SUCCESS",
    "table": "banking.ai.pipeline_health_summary",
    "findings": int(health.count()),
    "findings_by_type": by_type,
    "pipeline_success_rate": ov["success_rate"],
    "escrow_rejected_rows": int(rejects.count()),
}))