# Databricks notebook source
# DBTITLE 1,01 — AI Feature Engineering
# MAGIC %md
# MAGIC # 01 — AI Feature Engineering
# MAGIC
# MAGIC Builds the ML feature layer for the PKBank AI module from **existing Silver tables
# MAGIC only** (never Bronze, never quarantined escrow records — those live only in
# MAGIC `banking.silver.escrow_ledger_rejects` and are deliberately excluded).
# MAGIC
# MAGIC **Outputs** (rebuilt deterministically each run — `CREATE OR REPLACE`, no
# MAGIC Bronze/Silver/Gold table is ever touched):
# MAGIC
# MAGIC * `banking.ai.transaction_features` — one row per transaction with behavioural
# MAGIC   features used by the anomaly-detection model (02) and inference (05):
# MAGIC   amount, time-of-day/calendar features, per-account velocity (previous 24 h /
# MAGIC   7 d counts, time since previous transaction), amount-vs-account-history
# MAGIC   statistics (z-score, ratio to average/max), channel/type familiarity, and a
# MAGIC   global amount percentile.
# MAGIC * `banking.ai.customer_risk_features` — one row per customer with features for
# MAGIC   the risk-prediction model (03): demographics/KYC, account balances, transaction
# MAGIC   behaviour, payment-gateway outcomes, escrow signals, and the bureau context
# MAGIC   (`credit_score`, `external_active_loans`, `external_overdue_amount`) plus the
# MAGIC   supervised label `risk_grade` (the bureau's confirmed grade — used only as a
# MAGIC   training label, never as an input feature).
# MAGIC
# MAGIC **Sensitivity**: no PAN numbers, emails, phone numbers or credentials are
# MAGIC included — only numeric behavioural features and non-identifying context.

# COMMAND ----------

# DBTITLE 1,Setup — widget + banking.ai schema
# DBTITLE 1,Setup — run widget and banking.ai schema
# The banking pipeline stays fully independent of this notebook: it only
# READS silver tables and writes to its own schema.

dbutils.widgets.text("run_id", "", "Lakeflow job run id (informational)")
run_id = dbutils.widgets.get("run_id") or "manual"

print("AI Feature Engineering | run_id:", run_id)

spark.sql("CREATE SCHEMA IF NOT EXISTS banking.ai")
spark.sql(
    """COMMENT ON SCHEMA banking.ai IS
    'AI layer for PKBank: ML feature tables, model evaluation and pipeline
    monitoring outputs. Reads banking.silver, feeds banking.gold AI prediction
    tables. Built by /PKBank/AI_ML notebooks.'"""
)

print("Schema banking.ai ready")

# COMMAND ----------

# DBTITLE 1,Build transaction features
# DBTITLE 1,Build transaction features — banking.ai.transaction_features
# Grain: one row per txn_id. ALL account-history features are CAUSAL: only
# transactions strictly BEFORE the scored transaction (ordered by
# txn_timestamp, txn_id) feed a row — future information never leaks into
# historical features. Velocity windows (24 h / 7 d) are causal RANGE windows.
# The global amount reference (amount_pct_trainref) is fitted on the TRAINING
# window only (first ~80% of transactions by time, matching 02's temporal
# split) and reused as-is for every later row, so holdout/inference rows never
# reshape their own reference statistics.

spark.sql("""
CREATE OR REPLACE TABLE banking.ai.transaction_features AS

WITH tx AS (
    SELECT
        txn_id,
        account_id,
        txn_type,
        channel,
        status,
        CAST(amount AS DOUBLE) AS amount,
        txn_timestamp,
        HOUR(txn_timestamp)                    AS hour_of_day,
        DAYOFWEEK(txn_timestamp)               AS day_of_week,
        CASE WHEN DAYOFWEEK(txn_timestamp) IN (1, 7)
             THEN 1 ELSE 0 END                 AS is_weekend,
        CASE WHEN HOUR(txn_timestamp) < 6
             THEN 1 ELSE 0 END                 AS is_night
    FROM banking.silver.transactions
    WHERE txn_id IS NOT NULL
      AND account_id IS NOT NULL
      AND amount IS NOT NULL
      AND txn_timestamp IS NOT NULL
),

train_cutoff AS (
    -- Training reference window: first ~80% of transactions by time,
    -- matching the chronological 80/20 split used by 02 for training/holdout.
    SELECT MAX(txn_timestamp) AS train_end_ts
    FROM (
        SELECT txn_timestamp,
               PERCENT_RANK() OVER (ORDER BY txn_timestamp) AS pr
        FROM tx
    )
    WHERE pr < 0.80
),

train_amt AS (
    -- Global amount reference statistics fitted on the TRAINING window only
    SELECT MIN(tx.amount) AS amt_min, MAX(tx.amount) AS amt_max
    FROM tx CROSS JOIN train_cutoff
    WHERE tx.txn_timestamp <= train_cutoff.train_end_ts
),

tx_windowed AS (
    SELECT
        t.*,
        CAST(t.txn_timestamp AS LONG) AS ts_long,
        LAG(CAST(t.txn_timestamp AS LONG)) OVER (
            PARTITION BY t.account_id ORDER BY t.txn_timestamp
        ) AS prev_ts,
        -- Causal velocity windows: strictly the 24 h / 7 d BEFORE this txn
        COUNT(*) OVER (
            PARTITION BY t.account_id ORDER BY CAST(t.txn_timestamp AS LONG)
            RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
        ) AS txn_count_prev_24h,
        COUNT(*) OVER (
            PARTITION BY t.account_id ORDER BY CAST(t.txn_timestamp AS LONG)
            RANGE BETWEEN 604800 PRECEDING AND 1 PRECEDING
        ) AS txn_count_prev_7d,
        -- Account history STRICTLY BEFORE the current transaction (causal):
        -- txn_id tie-break keeps rows deterministic for equal timestamps.
        COUNT(*) OVER (
            PARTITION BY t.account_id ORDER BY t.txn_timestamp, t.txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS acct_txn_count,
        AVG(t.amount) OVER (
            PARTITION BY t.account_id ORDER BY t.txn_timestamp, t.txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS acct_avg_amount,
        COALESCE(STDDEV_SAMP(t.amount) OVER (
            PARTITION BY t.account_id ORDER BY t.txn_timestamp, t.txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ), 0.0) AS acct_std_amount,
        MAX(t.amount) OVER (
            PARTITION BY t.account_id ORDER BY t.txn_timestamp, t.txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS acct_max_amount,
        COALESCE(SUM(CASE WHEN t.status <> 'SUCCESS' THEN 1 ELSE 0 END) OVER (
            PARTITION BY t.account_id ORDER BY t.txn_timestamp, t.txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ), 0) AS acct_failed_txn_count,
        SIZE(COLLECT_SET(t.channel) OVER (
            PARTITION BY t.account_id ORDER BY t.txn_timestamp, t.txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        )) AS acct_distinct_channels,
        SIZE(COLLECT_SET(t.txn_type) OVER (
            PARTITION BY t.account_id ORDER BY t.txn_timestamp, t.txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        )) AS acct_distinct_types,
        COUNT(*) OVER (
            PARTITION BY t.account_id, t.channel ORDER BY t.txn_timestamp, t.txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS acct_channel_count,
        COUNT(*) OVER (
            PARTITION BY t.account_id, t.txn_type ORDER BY t.txn_timestamp, t.txn_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS acct_type_count
    FROM tx t
)

SELECT
    w.txn_id,
    w.account_id,
    a.customer_id,
    a.branch_code,
    w.txn_timestamp,
    w.txn_type,
    w.channel,
    w.status,
    w.amount,
    w.hour_of_day,
    w.day_of_week,
    w.is_weekend,
    w.is_night,
    COALESCE(w.txn_count_prev_24h, 0)  AS txn_count_prev_24h,
    COALESCE(w.txn_count_prev_7d, 0)   AS txn_count_prev_7d,
    CASE WHEN w.prev_ts IS NULL
         THEN NULL
         ELSE w.ts_long - w.prev_ts END AS time_since_prev_txn_sec,
    w.acct_txn_count,
    w.acct_avg_amount,
    w.acct_std_amount,
    w.acct_max_amount,
    w.acct_failed_txn_count,
    w.acct_distinct_channels,
    w.acct_distinct_types,
    COALESCE(w.acct_channel_count, 0)  AS acct_channel_count,
    CASE WHEN w.acct_txn_count > 0
         THEN w.acct_channel_count / w.acct_txn_count END AS channel_share_acct,
    COALESCE(w.acct_type_count, 0)    AS acct_type_count,
    CASE WHEN w.acct_txn_count > 0
         THEN w.acct_type_count / w.acct_txn_count END AS type_share_acct,
    CASE WHEN w.acct_max_amount > 0
          AND w.amount >= w.acct_max_amount
         THEN 1 ELSE 0 END           AS is_acct_max_amount,
    w.amount / NULLIF(w.acct_avg_amount, 0) AS amount_vs_acct_avg,
    (w.amount - w.acct_avg_amount)
        / NULLIF(w.acct_std_amount, 0)       AS amount_zscore_acct,
    w.amount / NULLIF(w.acct_max_amount, 0) AS amount_vs_acct_max,
    LEAST(GREATEST((w.amount - r.amt_min)
        / NULLIF(r.amt_max - r.amt_min, 0), 0.0), 1.0) AS amount_pct_trainref,
    CURRENT_TIMESTAMP() AS feature_build_ts
FROM tx_windowed w
JOIN banking.silver.accounts a
    ON w.account_id = a.account_id
CROSS JOIN train_amt r
""")

tx_count = spark.table("banking.ai.transaction_features").count()
print(f"banking.ai.transaction_features built: {tx_count} rows")

# COMMAND ----------

# DBTITLE 1,Build customer risk features
# DBTITLE 1,Build customer risk features — banking.ai.customer_risk_features
# Grain: one row per customer_id. bureau columns (credit_score, external
# loans/overdue) are CONTEXT features; risk_grade is the supervised LABEL and
# is kept in a separate column. Customers with no bureau row keep a NULL label
# (excluded from training, still scored at inference). Escrow signals come from
# validated silver escrows only — quarantined rejects are never used.

spark.sql("""
CREATE OR REPLACE TABLE banking.ai.customer_risk_features AS

WITH bureau AS (
    SELECT
        CAST(customer_id AS INT)                 AS customer_id,
        TRY_CAST(credit_score AS DOUBLE)         AS credit_score,
        TRIM(UPPER(risk_grade))                   AS risk_grade,
        TRY_CAST(external_active_loans AS INT)    AS external_active_loans,
        TRY_CAST(external_overdue_amount AS DOUBLE) AS external_overdue_amount,
        TRY_CAST(bureau_pull_date AS DATE)       AS bureau_pull_date
    FROM banking.silver.credit_bureau_reports
    WHERE customer_id IS NOT NULL
),

bureau_dedup AS (
    SELECT *
    FROM (
        SELECT b.*,
               ROW_NUMBER() OVER (
                   PARTITION BY b.customer_id
                   ORDER BY b.bureau_pull_date DESC
               ) AS rn
        FROM bureau b
    )
    WHERE rn = 1
),

cust AS (
    SELECT
        customer_id,
        FLOOR(DATEDIFF(CURRENT_DATE, date_of_birth) / 365.25) AS age_years,
        CASE WHEN kyc_status = 'VERIFIED' THEN 1 ELSE 0 END AS kyc_verified,
        CASE WHEN kyc_status = 'REJECTED' THEN 1 ELSE 0 END AS kyc_rejected
    FROM banking.silver.customers
    WHERE customer_id IS NOT NULL
),

acct_agg AS (
    SELECT
        customer_id,
        COUNT(*)                             AS num_accounts,
        COUNT(DISTINCT account_type)         AS num_account_types,
        SUM(CAST(balance AS DOUBLE))         AS total_balance,
        AVG(CAST(balance AS DOUBLE))         AS avg_balance,
        MAX(CAST(balance AS DOUBLE))         AS max_balance,
        MIN(CAST(balance AS DOUBLE))         AS min_balance,
        MIN(DATEDIFF(CURRENT_DATE, opened_date)) AS days_since_first_account
    FROM banking.silver.accounts
    WHERE customer_id IS NOT NULL
    GROUP BY customer_id
),

txn_agg AS (
    SELECT
        a.customer_id,
        COUNT(*)                                         AS txn_count,
        SUM(CAST(t.amount AS DOUBLE))                   AS txn_total_amount,
        AVG(CAST(t.amount AS DOUBLE))                   AS txn_avg_amount,
        MAX(CAST(t.amount AS DOUBLE))                   AS txn_max_amount,
        SUM(CASE WHEN t.status <> 'SUCCESS'
                 THEN 1 ELSE 0 END)                     AS failed_txn_count,
        COUNT(DISTINCT t.channel)                       AS txn_distinct_channels,
        AVG(CASE WHEN HOUR(t.txn_timestamp) < 6
                 THEN 1.0 ELSE 0.0 END)                 AS night_txn_ratio,
        AVG(CASE WHEN DAYOFWEEK(t.txn_timestamp) IN (1, 7)
                 THEN 1.0 ELSE 0.0 END)                 AS weekend_txn_ratio,
        MAX(DATEDIFF(CURRENT_DATE, TO_DATE(t.txn_timestamp))) AS days_since_last_txn
    FROM banking.silver.transactions t
    JOIN banking.silver.accounts a
        ON t.account_id = a.account_id
    WHERE t.txn_id IS NOT NULL
      AND t.amount IS NOT NULL
      AND t.txn_timestamp IS NOT NULL
    GROUP BY a.customer_id
),

gw_agg AS (
    SELECT
        a.customer_id,
        COUNT(*)                                         AS gateway_events,
        AVG(TRY_CAST(g.processing_time_ms AS DOUBLE))   AS gateway_avg_processing_ms,
        SUM(CASE WHEN g.gateway_status <> 'SUCCESS'
                 THEN 1 ELSE 0 END)                     AS gateway_failed_count,
        COUNT(DISTINCT g.device_type)                    AS gateway_distinct_devices
    FROM banking.silver.payment_gateway_logs g
    JOIN banking.silver.transactions t
        ON TRY_CAST(g.txn_id AS LONG) = t.txn_id
    JOIN banking.silver.accounts a
        ON t.account_id = a.account_id
    GROUP BY a.customer_id
),

escrow_agg AS (
    SELECT
        a.customer_id,
        COUNT(*)                                         AS escrow_count,
        SUM(CASE WHEN e.current_balance > 0
                  AND e.expected_release_date < CURRENT_DATE
                 THEN 1 ELSE 0 END)                      AS escrow_overdue_count,
        SUM(CAST(e.current_balance AS DOUBLE))           AS escrow_held_balance,
        SUM(CAST(e.released_amount AS DOUBLE))          AS escrow_released_total
    FROM banking.silver.escrow_ledger e
    JOIN banking.silver.accounts a
        ON e.account_id = a.account_id
    WHERE e.escrow_id IS NOT NULL
    GROUP BY a.customer_id
)

SELECT
    c.customer_id,
    c.age_years,
    c.kyc_verified,
    c.kyc_rejected,
    COALESCE(ac.num_accounts, 0)          AS num_accounts,
    COALESCE(ac.num_account_types, 0)      AS num_account_types,
    COALESCE(ac.total_balance, 0)          AS total_balance,
    COALESCE(ac.avg_balance, 0)            AS avg_balance,
    COALESCE(ac.max_balance, 0)            AS max_balance,
    COALESCE(ac.min_balance, 0)            AS min_balance,
    COALESCE(ac.days_since_first_account, 0) AS days_since_first_account,
    COALESCE(t.txn_count, 0)               AS txn_count,
    COALESCE(t.txn_total_amount, 0)       AS txn_total_amount,
    COALESCE(t.txn_avg_amount, 0)          AS txn_avg_amount,
    COALESCE(t.txn_max_amount, 0)          AS txn_max_amount,
    COALESCE(t.failed_txn_count, 0)        AS failed_txn_count,
    COALESCE(t.txn_distinct_channels, 0)   AS txn_distinct_channels,
    COALESCE(t.night_txn_ratio, 0)         AS night_txn_ratio,
    COALESCE(t.weekend_txn_ratio, 0)       AS weekend_txn_ratio,
    COALESCE(t.days_since_last_txn, 0)     AS days_since_last_txn,
    COALESCE(gw.gateway_events, 0)        AS gateway_events,
    COALESCE(gw.gateway_avg_processing_ms, 0) AS gateway_avg_processing_ms,
    COALESCE(gw.gateway_failed_count, 0)  AS gateway_failed_count,
    COALESCE(gw.gateway_distinct_devices, 0) AS gateway_distinct_devices,
    COALESCE(es.escrow_count, 0)           AS escrow_count,
    COALESCE(es.escrow_overdue_count, 0)   AS escrow_overdue_count,
    COALESCE(es.escrow_held_balance, 0)    AS escrow_held_balance,
    COALESCE(es.escrow_released_total, 0)  AS escrow_released_total,
    b.credit_score,
    b.external_active_loans,
    b.external_overdue_amount,
    b.risk_grade,
    CURRENT_TIMESTAMP() AS feature_build_ts
FROM cust c
LEFT JOIN bureau_dedup b   ON c.customer_id = b.customer_id
LEFT JOIN acct_agg ac      ON c.customer_id = ac.customer_id
LEFT JOIN txn_agg t        ON c.customer_id = t.customer_id
LEFT JOIN gw_agg gw        ON c.customer_id = gw.customer_id
LEFT JOIN escrow_agg es    ON c.customer_id = es.customer_id
""")

cust_count = spark.table("banking.ai.customer_risk_features").count()
print(f"banking.ai.customer_risk_features built: {cust_count} rows")

# COMMAND ----------

# DBTITLE 1,Validation — counts, nulls, label balance
# DBTITLE 1,Validation — counts, nulls and label balance
import json

tx_feats = spark.table("banking.ai.transaction_features")
cust_feats = spark.table("banking.ai.customer_risk_features")

# Row counts and dedup checks
tx_total, tx_distinct = tx_feats.count(), tx_feats.select("txn_id").distinct().count()
cust_total, cust_distinct = cust_feats.count(), cust_feats.select("customer_id").distinct().count()

assert tx_total == tx_distinct, "transaction_features has duplicate txn_id rows!"
assert cust_total == cust_distinct, "customer_risk_features has duplicate customer_id rows!"

# Labelled customers available for supervised training
labeled = cust_feats.filter("risk_grade IS NOT NULL AND credit_score IS NOT NULL").count()

print(f"transaction_features : {tx_total} rows (txn_id unique)")
print(f"customer_risk_features: {cust_total} rows (customer_id unique, {labeled} labelled)")

# Feature null profile (informational — model imputes at fit time)
nulls_tx = {
    c: tx_feats.filter(f"{c} IS NULL").count()
    for c in ["time_since_prev_txn_sec", "amount_zscore_acct", "channel_share_acct"]
}
print("Transaction feature nulls:", nulls_tx)

# Label distribution — check class balance for the supervised model
print("risk_grade distribution:")
display(cust_feats.groupBy("risk_grade").count().orderBy("risk_grade"))

# COMMAND ----------

# DBTITLE 1,Causality self-test (leakage prevention)
# DBTITLE 1,Causality self-test — no future transactions may feed a feature
# Independent recomputation: for a sample of accounts, prior-transaction
# statistics are rebuilt with a plain self-join (all same-account transactions
# strictly before the scored one, same (txn_timestamp, txn_id) ordering) and
# compared to the window-computed features. Any mismatch = leakage.

chk = spark.sql("""
WITH sample_accts AS (
    SELECT account_id
    FROM banking.ai.transaction_features
    GROUP BY account_id
    HAVING COUNT(*) >= 5
    ORDER BY account_id
    LIMIT 25
),
f AS (
    SELECT * FROM banking.ai.transaction_features
    WHERE account_id IN (SELECT account_id FROM sample_accts)
),
expected AS (
    SELECT f1.txn_id,
           AVG(CAST(f2.amount AS DOUBLE)) AS exp_avg,
           COUNT(f2.txn_id)              AS exp_cnt,
           MAX(CAST(f2.amount AS DOUBLE)) AS exp_max
    FROM f f1
    JOIN banking.silver.transactions f2
      ON f1.account_id = f2.account_id
     AND (f2.txn_timestamp < f1.txn_timestamp
          OR (f2.txn_timestamp = f1.txn_timestamp AND f2.txn_id < f1.txn_id))
    GROUP BY f1.txn_id
)
SELECT
    COUNT(*) AS checked,
    SUM(CASE WHEN COALESCE(f.acct_txn_count, -1) <> COALESCE(e.exp_cnt, 0) THEN 1 ELSE 0 END) AS cnt_mismatch,
    SUM(CASE WHEN COALESCE(ROUND(f.acct_avg_amount, 6), -999.0)
                 <> COALESCE(ROUND(e.exp_avg, 6), -999.0) THEN 1 ELSE 0 END) AS avg_mismatch,
    SUM(CASE WHEN COALESCE(ROUND(f.acct_max_amount, 6), -999.0)
                 <> COALESCE(ROUND(e.exp_max, 6), -999.0) THEN 1 ELSE 0 END) AS max_mismatch
FROM f LEFT JOIN expected e ON f.txn_id = e.txn_id
""").collect()[0]

assert chk["cnt_mismatch"] == 0, f"acct_txn_count leaks future rows: {chk}"
assert chk["avg_mismatch"] == 0, f"acct_avg_amount leaks future rows: {chk}"
assert chk["max_mismatch"] == 0, f"acct_max_amount leaks future rows: {chk}"

# First transaction of every account must carry an empty (not future-shaped) history
firsts = spark.sql("""
    SELECT COUNT(*) AS bad
    FROM banking.ai.transaction_features
    WHERE acct_txn_count = 0 AND (acct_avg_amount IS NOT NULL OR acct_max_amount IS NOT NULL)
""").collect()[0]["bad"]
assert firsts == 0, f"{firsts} first transactions carry non-null history statistics"

print(f"Causality self-test PASSED: {chk['checked']} rows verified against independent "
      "prior-only recomputation (0 count / 0 avg / 0 max mismatches; "
      "all first transactions carry empty history)")


# COMMAND ----------

# DBTITLE 1,Exit — stage summary
# DBTITLE 1,Exit — stage summary for the AI driver
summary = {
    "transaction_features_rows": int(tx_total),
    "customer_risk_features_rows": int(cust_total),
    "labelled_customers": int(labeled),
    "status": "SUCCESS",
}

dbutils.notebook.exit(json.dumps(summary))

# COMMAND ----------

