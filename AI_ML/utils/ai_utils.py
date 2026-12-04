# Databricks notebook source
# DBTITLE 1,AI Utils — shared helpers
# MAGIC %md
# MAGIC # AI Utils — shared helpers for the PKBank AI_ML module
# MAGIC
# MAGIC Shared functions used by the AI_ML notebooks: pipeline audit logging
# MAGIC (the same `banking.metadata.pipeline_runs` pattern as `Silver_to_Gold_Drive`),
# MAGIC an idempotent Delta MERGE writer for prediction tables, and champion-model
# MAGIC loading from the Unity Catalog model registry. Loaded from other notebooks with
# MAGIC `%run ./utils/ai_utils`.

# COMMAND ----------

# DBTITLE 1,Audit helpers (pipeline_runs)
# DBTITLE 1,Audit Helpers — banking.metadata.pipeline_runs
# Mirrors the audit pattern of Silver_to_Gold_Drive: one row per
# (run_id, table_id) with layer='AI'.

from datetime import datetime, timezone


def _utc_now_str():
    """Current UTC timestamp as a string safe for SQL literals."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def start_ai_audit(run_id, table_id, table_name="AI stage"):
    """Insert or reset an INPROGRESS audit entry for an AI stage."""
    run_id = int(run_id)
    table_id = int(table_id)
    now = _utc_now_str()

    exists = spark.sql(f"""
        SELECT 1 FROM banking.metadata.pipeline_runs
        WHERE run_id = {run_id} AND table_id = {table_id}
    """).count() > 0

    if exists:
        spark.sql(f"""
            UPDATE banking.metadata.pipeline_runs
            SET layer = 'AI',
                start_time = TIMESTAMP('{now}'),
                end_time = NULL,
                status = 'INPROGRESS',
                number_of_records = NULL,
                error_message = NULL
            WHERE run_id = {run_id} AND table_id = {table_id}
        """)
    else:
        spark.sql(f"""
            INSERT INTO banking.metadata.pipeline_runs
            VALUES ({run_id}, {table_id}, 'AI', TIMESTAMP('{now}'), NULL,
                    'INPROGRESS', NULL, NULL)
        """)

    print(f"[audit] INPROGRESS run_id={run_id} table_id={table_id} ({table_name})")


def finish_ai_audit(run_id, table_id, status, records=None, error_message=None):
    """Close an AI stage audit entry with status, record count and error."""
    run_id = int(run_id)
    table_id = int(table_id)
    now = _utc_now_str()

    error_sql = "NULL"
    if error_message:
        # Escape single quotes and cap length to keep the audit table clean
        safe = str(error_message).replace("'", "''")[:1800]
        error_sql = f"'{safe}'"

    records_sql = "NULL" if records is None else str(int(records))

    spark.sql(f"""
        UPDATE banking.metadata.pipeline_runs
        SET end_time = TIMESTAMP('{now}'),
            status = '{status}',
            number_of_records = {records_sql},
            error_message = {error_sql}
        WHERE run_id = {run_id} AND table_id = {table_id}
    """)

    print(f"[audit] {status} run_id={run_id} table_id={table_id} records={records}")

# COMMAND ----------

# DBTITLE 1,Idempotent MERGE writer
# DBTITLE 1,Idempotent Delta MERGE Writer
# Prediction tables are updated with MERGE (never CREATE OR REPLACE) so
# reruns never duplicate rows: matched keys are updated in place, new
# keys are inserted once.


def merge_upsert(target_table, source_df, view_name, key_columns, update_columns=None):
    """
    MERGE source_df into target_table on key_columns.

    key_columns    : list of column names present in both tables (join key)
    update_columns : columns refreshed when matched (default: all source
                     columns except the keys)
    """
    if update_columns is None:
        update_columns = [c for c in source_df.columns if c not in key_columns]

    source_df.createOrReplaceTempView(view_name)

    on_clause = " AND ".join(
        f"t.{k} = s.{k}" for k in key_columns
    )
    update_clause = ",\n            ".join(
        f"t.{c} = s.{c}" for c in update_columns
    )
    insert_cols = ", ".join(source_df.columns)
    insert_vals = ", ".join(f"s.{c}" for c in source_df.columns)

    spark.sql(f"""
        MERGE INTO {target_table} t
        USING {view_name} s
        ON {on_clause}
        WHEN MATCHED THEN UPDATE SET
            {update_clause}
        WHEN NOT MATCHED THEN INSERT (
            {insert_cols}
        ) VALUES (
            {insert_vals}
        )
    """)

    merged = spark.table(target_table).count()
    print(f"[merge] {target_table} now has {merged} rows (idempotent rerun safe)")
    return merged

# COMMAND ----------

# DBTITLE 1,Champion model loader
# DBTITLE 1,Champion Model Loader (Unity Catalog registry)


def load_champion_model(model_full_name, alias="champion"):
    """
    Load a model version from the UC model registry.

    Resolution order: the given alias (e.g. 'champion') if it exists,
    otherwise the latest version. Keeps routine inference decoupled
    from training runs.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient(registry_uri="databricks-uc")

    try:
        version = client.get_model_version_by_alias(model_full_name, alias)
        uri = f"models:/{model_full_name}@{alias}"
        print(f"[model] loaded {model_full_name} alias '{alias}' -> version {version.version}")
    except Exception:
        uri = f"models:/{model_full_name}/latest"
        mv = client.get_model_version(model_full_name, "latest")
        print(f"[model] alias '{alias}' not found, loaded {model_full_name} latest -> version {mv.version}")

    return mlflow.pyfunc.load_model(uri)

# COMMAND ----------

