# PKBank — End-to-End Banking Data Pipeline on Databricks

A fully **metadata-driven Medallion Architecture** pipeline that ingests banking data from two source systems (**Azure SQL Server** and **blob files in a Unity Catalog Volume**), lands it raw in Bronze, cleans and deduplicates it into Silver, builds eight Gold analytics marts, adds an **AI/ML intelligence layer** (transaction anomaly detection + customer risk scoring into two more gold tables), orchestrates everything with five Lakeflow Jobs, sends a Gmail run summary on every execution, and serves the results through an **AI/BI Dashboard** (6 pages, including AI Banking Intelligence) and a **Genie** conversational agent.

| | |
| --- | --- |
| **Workspace** | `dbc-74b9bcb5-736a.cloud.databricks.com` (serverless compute — no clusters to manage) |
| **Catalog** | `banking` (Unity Catalog, managed Delta tables) |
| **Sources** | Azure SQL Server `PK_Banking_DB` + UC Volume `/Volumes/banking/source/volume/` |
| **Pipeline** | 7 source tables → 7 silver tables (+ DQ quarantine) → 8 gold marts + 2 AI gold tables |
| **Orchestration** | 5 Lakeflow Jobs (1 master + 3 child + 1 AI training) |
| **Status** | ✅ Master job green end-to-end · AI layer audited, fixed & re-validated (2026-12-05 — anomaly model **v3** champion, risk model v2 champion) |

---

## 1. Architecture

```
Azure SQL Server                          UC Volume (blob files)
banking-sql-server-01.database.           /Volumes/banking/source/volume/
azurewindows.net:1433 · PK_Banking_DB        ├── credit_bureau_reports/
  schema `banking`:                          ├── payment_gateway_logs/
                                             └── escrow_ledger/
  ├── customers    (4→5,000 rows)
  ├── accounts     (4,500→5,500)
  ├── transactions (14,637→19,637)
  └── branches     (4)
        │                                        │
        └───────────────┬────────────────────────┘
                        ▼
     ┌─────────────────────────────────────┐
     │  BRONZE · banking.bronze            │  raw loads, append-only,
     │  + insert_timestamp audit column    │  no transformations
     └──────────────────┬──────────────────┘
                        ▼
     ┌─────────────────────────────────────┐
     │  SILVER · banking.silver            │  MERGE / APPEND / FULL per table,
     │  + update_timestamp lineage         │  dedup on primary key,
     │                                     │  watermark-based incremental loads
     │                                     │  + escrow DQ gate → quarantine
     └──────────────────┬──────────────────┘
                        ▼
     ┌─────────────────────────────────────┐
     │  GOLD · banking.gold (8 marts)      │  CREATE OR REPLACE AS SELECT
      │  customer_360 · branch_performance  │  aggregations for analytics
      │  daily_bank_kpi · risk_customer_…   │
      │  transaction_channel_summary ·      │
      │  escrow_summary · escrow_monthly_…  │
      │  escrow_account_detail              │
     └──────────────────┬──────────────────┘
                        ▼
      ┌─────────────────────────────────────┐
      │  AI/ML · banking.ai + ml_models    │  features → MLflow training →
      │  (notebooks 00–06, see §8)          │  champion scoring → 2 AI gold tables
      └──────────────────┬──────────────────┘
             ┌───────────┼───────────┐
             ▼           ▼           ▼
      AI/BI Dashboard   Genie      Gmail email
      (6 pages incl.     agent      (run summary
       AI page; auto     over 10    + AI section)
       refresh)          tables)
```

### How the metadata-driven design works

No notebook hard-codes what to load. Every run reads its configuration from the `banking.metadata` schema:

1. **`banking.metadata.tables`** — the master registry (17 rows): one entry per source table (source system, schema, source table or volume path, target layers, active flag, load order) and per gold mart (with `gold_schema` target and load order), plus the two AI gold tables (source_system `ai`, ids 16/17).
2. **`banking.metadata.table_parameters`** — per-table load config: `load_type` (MERGE / APPEND / FULL), `primary_key`, `watermark_column`.
3. **`banking.metadata.table_watermarks`** — last successfully loaded position per table, enabling incremental extraction.
4. **`banking.metadata.pipeline_runs`** — a run-by-run audit trail (run id, table, status, record counts) that the email notification reads to build its summary.

To onboard a **new source table**, you only add one row to `metadata.tables` plus its parameters — the jobs, loops and notebooks pick it up automatically on the next run. Same for a new **gold mart**: drop a notebook into `Silver_to_Gold/gold_transformations/` named after the table and register it in metadata.

## 2. Tech Stack

| Layer | Technology | Detail |
| --- | --- | --- |
| Ingestion | Spark JDBC | MSSQL JDBC driver against Azure SQL; blob files read from a UC Volume |
| Processing | PySpark + SQL | Serverless compute; notebooks parameterized with widgets (`dbutils.widgets`) |
| Storage | Delta Lake (managed) | Unity Catalog catalog `banking` with schemas `bronze` / `silver` / `gold` / `metadata` |
| Governance | Unity Catalog + secret scope | Credentials in `banking-scope`; no secrets in code or Git |
| Orchestration | Lakeflow Jobs | Master job + 3 child jobs, `for_each` task loops, task values |
| Analytics | AI/BI Dashboards | Lakeview dashboard, 6 pages (incl. AI Banking Intelligence), dashboard subscription task |
| Machine Learning | scikit-learn + MLflow | IsolationForest + RandomForest, tracked in MLflow, registered in UC `banking.ml_models` with `champion` alias |
| Conversational AI | Genie | Agent over the gold + AI tables |
| Notification | Gmail SMTP | Per-run summary email (SUCCESS/FAILED per table) |

---

## 3. Repository Structure

```
Source_to_Silver/
  00_Setup_Secret_Scope.ipynb        # one-time: create secret scope `banking-scope` and
                                      #   `sqlserver-connection-json` (host, port, database,
                                      #   user, password, driver)
  01_Read_Tables_List.py             # reads banking.metadata.tables (WHERE active_flag),
                                      #   filters by source_system param, sets task value
                                      #   `table_metadata` (JSON) for the for_each loop
  02_Read_Table_Parameters.ipynb     # reads table_parameters + watermarks for the incoming
                                      #   table_metadata, sets task value `table_parameters`
  03_Source_to_Bronze.ipynb          # connects to SQL Server (JDBC) or volume, extracts
                                      #   (watermark-filtered where applicable), appends to
                                      #   banking.bronze.<table> with insert_timestamp
  04_Bronze_to_Silver.ipynb          # bronze → silver using the table's load strategy:
                                      #   MERGE (upsert on PK), APPEND (new rows only),
                                      #   FULL (full copy); adds update_timestamp; runs the
                                      #   registered DQ gate first (escrow)
  silver_dq/
    escrow_ledger_dq.ipynb            # escrow DQ gate: 11 rules (types, non-negative
                                      #   amounts, balance identity, status whitelist,
                                      #   FK vs silver.accounts); rejects quarantined
Silver_to_Gold/
  Silver_to_Gold_Drive.ipynb         # gold orchestrator — widgets: run_id + table_metadata
                                      #   (needs BOTH table_id and table_name); guards with
                                      #   ValueError if empty; runs the matching child notebook
  gold_transformations/
    customer_360.ipynb               # per-customer 360° view (see §5); includes an idempotent
                                      #   silver repair cell (dedup via INSERT … REPLACE WHERE)
    branch_performance.ipynb         # per-branch KPIs
    transaction_channel_summary.ipynb # gateway × device daily performance
    daily_bank_kpi.ipynb             # daily bank-wide KPIs
    risk_customer_summary.ipynb      # customers by risk grade
    escrow_summary.ipynb             # escrow balances by type × status × opened_month
    escrow_monthly_trend.ipynb       # monthly opened vs released events (FULL OUTER
                                      #   join, dual reconciliation asserts)
    escrow_account_detail.ipynb      # 1:1 escrow grain: account context, overdue /
                                      #   pending-release flags, days metrics
Setup_Metadata/
  01_Setup_Metadata.ipynb            # one-time: creates banking catalog/schemas and seeds
                                      #   metadata.tables / table_parameters
Email_Notification/
  Send_Email.ipynb                   # Gmail SMTP summary driven by run_id widget; reads
                                      #   banking.metadata.pipeline_runs; app-password secret;
                                      #   guarded AI summary section (latest AI findings +
                                      #   AI gold counts) appended to the body
AI_ML/
  00_AI_Pipeline_Drive.ipynb         # AI orchestrator — widget run_training (false = inference
                                      #   only, true = retrain first); runs 01 → (02, 03) → 05
                                      #   → 04 → 06; registers AI gold tables in metadata
                                      #   (ids 16/17); audits each stage; NEVER raises
  01_AI_Feature_Engineering.ipynb    # banking.ai.transaction_features (19,637 rows) +
                                      #   customer_risk_features (5,000 rows, labelled)
  02_Transaction_Anomaly_Detection.ipynb  # IsolationForest (contamination 0.01, temporal
                                      #   80/20 split); MLflow → UC transaction_anomaly_model
  03_Customer_Risk_Prediction.ipynb  # RandomForest full vs internal-only features; honest
                                      #   caveat: synthetic labels are not predictive (§8)
  04_Model_Evaluation_MLflow.ipynb   # banking.ai.model_evaluation_summary — one row per UC
                                      #   model version with MLflow metrics
  05_AI_Inference_Pipeline.ipynb     # champion-alias scoring → idempotent MERGE into
                                      #   banking.gold.transaction_anomaly_alerts +
                                      #   ai_customer_risk_predictions
  06_AI_Pipeline_Monitoring_Assistant.ipynb  # banking.ai.pipeline_health_summary — stale runs,
                                      #   failure/DQ patterns, root causes, actions
  utils/
    ai_utils.ipynb                   # start/finish_ai_audit helpers (pipeline_runs layer 'AI')
```

All gold notebooks follow the same fixed pattern: a Python cell running `spark.sql("""CREATE OR REPLACE TABLE banking.gold.<name> AS SELECT …""")`, a row-count check, and `dbutils.notebook.exit(<count>)` so the driver can capture results.

## 4. Source Configuration (as stored in metadata)

| # | Table | Source | Load | Primary key | Watermark |
| --- | --- | --- | --- | --- | --- |
| 1 | customers | Azure SQL `banking.customers` | MERGE | customer_id | updated_at |
| 2 | accounts | Azure SQL `banking.accounts` | MERGE | account_id | updated_at |
| 3 | transactions | Azure SQL `banking.transactions` | APPEND | txn_id | txn_timestamp |
| 4 | branches | Azure SQL `banking.branches` | FULL | branch_code | — |
| 5 | credit_bureau_reports | Volume `…/credit_bureau_reports/` | MERGE | customer_id | bureau_pull_date |
| 6 | payment_gateway_logs | Volume `…/payment_gateway_logs/` | APPEND | txn_id | processed_timestamp |
| 7 | escrow_ledger | Volume `…/escrow_ledger/` | MERGE | escrow_id | updated_at |

Gold marts registered in metadata (source_system = `silver`): 7 customer_360, 8 branch_performance, 9 transaction_channel_summary, 10 daily_bank_kpi, 11 risk_customer_summary, 13 escrow_summary, 14 escrow_monthly_trend, 15 escrow_account_detail. Silver source table 12 (`escrow_ledger`, blob) feeds them. The AI gold tables are registered with source_system `ai`: 16 `transaction_anomaly_alerts`, 17 `ai_customer_risk_predictions` (load orders 8/9), written by `AI_ML/00–05` rather than `Silver_to_Gold`.

---

## 5. Data Model (data dictionary)

### Silver (deduplicated business data)

| Table | Rows | Columns |
| --- | --- | --- |
| customers | 5,000 | customer_id, first_name, last_name, date_of_birth, pan_number, email, phone_number, kyc_status, branch_code, created_at, updated_at, insert/update_timestamp |
| accounts | 5,500 | account_id, customer_id, account_type, balance, currency, branch_code, status, opened_date, created_at, updated_at, insert/update_timestamp |
| transactions | 19,637 | txn_id, account_id, txn_type, amount, txn_timestamp, channel, status, created_at, insert/update_timestamp |
| branches | 17 ⚠️ | branch_code, branch_name, city, state, region, created_at, insert/update_timestamp |
| credit_bureau_reports | 5,000 | customer_id, credit_score, risk_grade, external_active_loans, external_overdue_amount, bureau_pull_date, _rescued_data, insert/update_timestamp |
| payment_gateway_logs | 20,000 | txn_id, gateway_name, gateway_status, response_code, processing_time_ms, device_type, geo_location, processed_timestamp, _rescued_data, insert/update_timestamp |
| escrow_ledger | 2,601 | escrow_id, account_id, counterparty_name, escrow_type, status, opened_amount, released_amount, current_balance, opened_date, expected_release_date, released_date, updated_at, insert/update_timestamp |
| escrow_ledger_rejects | 2 | rows that failed the DQ gate: same escrow columns + reject_run_id, reject_reasons (every failed rule) |

Bronze mirrors the same columns (plus `insert_timestamp`) before cleansing. The blob tables keep raw string types in bronze (`_rescued_data` holds malformed lines) and are cast during silver loads.

**Escrow DQ gate** — `04_Bronze_to_Silver` routes escrow rows through `silver_dq/escrow_ledger_dq.ipynb` (11 rules: type casts, non-negative amounts, `opened_amount = released_amount + current_balance`, status whitelist, valid dates, FK — `account_id` must exist in `silver.accounts`). Failing rows never reach silver: they land in `banking.silver.escrow_ledger_rejects` stamped with `reject_run_id` + `reject_reasons`, and the run's email reports them.

### Gold (analytics marts)

| Mart | Rows | Grain | Key measures |
| --- | --- | --- | --- |
| **customer_360** | 19,343 | customer | total_accounts, total_balance, total_transactions, total_transaction_amount, credit_score, risk_grade, external loans/overdue, derived `customer_segment` (LOW/MEDIUM/HIGH) — joins customers + accounts + transactions + credit bureau |
| **branch_performance** | 5 | branch | total_customers, total_accounts, total_deposits, total_transactions, total_transaction_amount |
| **daily_bank_kpi** | 413 | date | total_customers/accounts/balance/transactions, avg_credit_score, high_risk_customers |
| **risk_customer_summary** | 3 | risk grade | total_customers, avg_credit_score, total_external_loans, total_overdue_amount |
| **transaction_channel_summary** | 6,148 | date × gateway × device | total/successful/failed transactions, avg_processing_time_ms |
| **escrow_summary** | 546 | escrow_type × status × opened_month | total_escrows, distinct_accounts, pending/overdue counts, total_opened/released_amount, total_current_balance, avg_days_to_release |
| **escrow_monthly_trend** | 36 | month | escrows_opened/released, amounts_opened/released, avg_days_to_release |
| **escrow_account_detail** | 2,601 | escrow | account + branch context, days_open, days_to_release, days_until_due, is_overdue, is_pending_release, released_pct |

> Row counts as of 2026-12-03; they evolve with each master-job run.

## 6. Orchestration — the 5 Jobs

### Master job

**[PKBank_Master_job](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/810393816920141)** (id `810393816920141`) — one run does everything:

```
PKBank_Master_job
├── 1. Source_to_Silver_SQLSERVER ───┐  run PKBank_Source_to_Silver
├── 2. clone_of_Source_to_Silver_BLOB ┘  twice, IN PARALLEL:
│        · task 1 with job param source_system=sqlserver
│        · task 2 with job param source_system=blob
│        (each filters banking.metadata.tables by source_system)
├── 3. Silver_to_Gold   (runs after BOTH finish) → PKBank_Silver_to_Gold
├── 4. AI_Pipeline      (00_AI_Pipeline_Drive, run_training=false) — leaf task after
│                       Silver_to_Gold: an AI failure is recorded, never blocks anything
├── 5. Send_Email       (notebook, run_id={{job.run_id}}) → Gmail summary
└── 6. PKBank           (dashboard task) → dashboard snapshot email
                          to the subscriber list
```

### Child jobs

| Job | Chain |
| --- | --- |
| **PKBank_Source_to_Silver** ([id 51239090741151](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/51239090741151)) | `01_Read_Tables_List` → **for_each** loop over `table_metadata` (concurrency 4) → inner job per table |
| **PKBank_Source_to_Silver_inner** ([id 340359519935274](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/340359519935274)) | `02_Read_Table_Parameters` (sets task value `table_parameters`) → `03_Source_to_Bronze` → `04_Bronze_to_Silver`, with `{{tasks.Get_list_of_Parameters.values.table_parameters}}` passed down |
| **PKBank_Silver_to_Gold** ([id 486501818413098](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/486501818413098)) | `01_Read_Tables_List` → **for_each** over gold tables → `Silver_to_Gold_Drive` per table |
| **PKBank_AI_Training_job** ([id 211204795865541](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/211204795865541)) | daily 02:00 UTC: `00_AI_Pipeline_Drive` with `run_training=true` — retrains both models, registers new champion versions, re-scores the AI gold tables |

The `for_each` pattern means a table added to metadata is picked up without touching any job definition; concurrency 4 keeps 4 tables loading in parallel.

## 7. Dashboard, Genie & Email

### 📊 [PKBank Dashboard — open live](https://dbc-74b9bcb5-736a.cloud.databricks.com/dashboardsv3/01f1ea37101e100387a170809ccd26cf)

#### Executive Dashboard

![Executive Dashboard](assets/executive_dashboard.png)

*Headline KPIs: total customers, total deposits, total transactions, high-risk customers.*

#### Customer Insights

![Customer Insights](assets/customer_insights.png)

*Value segments (HIGH/MEDIUM/LOW), risk-grade split, top customers by total balance.*

#### Branch Performance

![Branch Performance](assets/branch_performance.png)

*Deposits, customers and transaction amounts per branch.*

#### Transaction Channels

![Transaction Channels](assets/transaction_channels.png)

*Gateway success/failure split and device-type mix.*

#### Escrow

![Escrow](assets/escrow_dashboard.png)

*7 KPIs (funds held, total deposited, total released, active, pending release, overdue, avg. days to release) plus balances by status, counts by type, opened-by-month and released-by-month trends, opened vs released comparison, top-10 escrows by balance, and the overdue escrow list.*

#### AI Banking Intelligence

*Counters (scored transactions · flagged anomalies · flag rate · high-risk customers), a predicted-risk distribution, flag rate by channel and month, and the top flagged transactions — from the two AI gold tables (§8), with an on-page review-only caveat.*

The images above are generated from the gold marts (in [`assets/`](assets/)); open the [live dashboard](https://dbc-74b9bcb5-736a.cloud.databricks.com/dashboardsv3/01f1ea37101e100387a170809ccd26cf) for interactive filtering and the latest numbers. A **dashboard task** at the end of every master run also emails a snapshot of the dashboard to the subscriber, so the numbers land in the inbox alongside the run summary.

### 🧞 [PK Banking Branch and Customer Performance Insights (Genie)](https://dbc-74b9bcb5-736a.cloud.databricks.com/genie/rooms/01f1ea3f4eaf193a8469becb72952317)

Ask natural-language questions directly against the gold tables — e.g. *“Which branch has the most high-risk customers?”*, *“Show monthly transaction volume by channel”*, *“Who are the top 10 customers by balance and what's their risk grade?”*. The space spans **10 tables** — the five banking marts, the three escrow marts, and the two AI gold tables (`transaction_anomaly_alerts`, `ai_customer_risk_predictions`) — with escrow sample questions such as *“How much is currently held in escrow?”* and *“Which escrow types have the most overdue releases?”*, plus AI questions like *“How many transactions are flagged as anomalous?”* and *“Which customers are predicted high risk?”*.

### ✉️ Email notification

`Send_Email` reads `banking.metadata.pipeline_runs` for the incoming `run_id`, builds an HTML table (one row per gold table: name, status, records) and sends it via Gmail SMTP (subject like `NeoBank | SUCCESS | End to End Run`). Escrow runs add a **data-quality quarantine section**: rejected rows for the run (from `silver.escrow_ledger_rejects`, grouped by escrow type and reject reasons) render as a second table, and the subject line carries `Quarantined: N` so a DQ breach is visible before the email is opened. A failed SMTP send now **raises** instead of logging silently, so the job task fails loudly. A guarded **AI Banking Insights** block (try/except, same pattern as the quarantine section) computes the latest AI pipeline-health findings and AI gold counts (flagged transactions, high-risk customers) **before the email body is assembled**, so every send includes them — if the AI layer is unavailable, a short "unavailable" note is embedded and the email still goes out.

Credentials come from secret scope `banking-scope` — never stored in the repo.

---

## 8. AI/ML Banking Intelligence

An AI/ML layer extends the pipeline: two models scored over the banking data, published to two AI gold tables, and surfaced in the dashboard, Genie, and the run email. It is isolated by design — a leaf task in the master job and error-swallowing stage runners mean an AI failure is recorded in `pipeline_runs` and reported, but never breaks the banking pipeline, email, or dashboard.

### What is implemented

| Component | Where | Detail |
| --- | --- | --- |
| Feature engineering | `AI_ML/01` → `banking.ai.transaction_features` (19,637 rows) + `customer_risk_features` (5,000) | transaction features (amount z-scores, velocity, first-txn flags, channel/type patterns) and customer features (financial, engagement, bureau) with defensive casts for the untyped blob tables; **all account-history features are causal** — prior-transaction-only windows and a train-window amount reference (§8.1) |
| Anomaly model | `AI_ML/02` → `banking.ml_models.transaction_anomaly_model` | IsolationForest, 22 features, temporal 80/20 split, contamination 0.01; severity = 1 − minmax(raw) so **higher = more anomalous**; holdout flag rate 3.62% (142/3,928); current champion **v3** (2026-12-05, corrected score direction — §8.1) |
| Risk model | `AI_ML/03` → `banking.ml_models.customer_risk_model` | RandomForest, 5-fold CV, full (internal + bureau) vs internal-only feature sets; current champion v2 |
| Evaluation | `AI_ML/04` → `banking.ai.model_evaluation_summary` | one row per UC model version with MLflow metrics; exactly one champion per model asserted |
| Inference | `AI_ML/05` → `banking.gold.transaction_anomaly_alerts` (19,637; 300 ANOMALOUS ≈ 1.53%) + `ai_customer_risk_predictions` (5,000; HIGH 1,429 / MEDIUM 1,740 / LOW 1,831) | champion models loaded by `@champion` alias; idempotent MERGE on txn_id / customer_id; interpretable `flag_reason` per flagged row |
| Monitoring | `AI_ML/06` → `banking.ai.pipeline_health_summary` | stale runs, escrow DQ rejection patterns, run overview — each with a rule-based root cause and recommended action |
| Driver | `AI_ML/00_AI_Pipeline_Drive` | `run_training` widget (false = inference only); registers AI tables in metadata (ids 16/17); writes audit rows (layer `AI`); emits exit JSON; never raises |
| Jobs | master-job leaf task `AI_Pipeline` + **PKBank_AI_Training_job** (daily 02:00 UTC, `run_training=true`) | training run verified green 2026-12-04; 2026-12-05 audit fixes re-validated end-to-end (master job run 791197084009288 — all 6 tasks SUCCESS) |
| Consumption | dashboard page "AI Banking Intelligence", Genie (2 AI tables + 4 sample questions), email AI section | AI signals shown alongside the banking marts, with review-only caveats |

### 8.1 Score interpretation, causality and tests

**Score direction (fixed 2026-12-05).** `sklearn`'s `IsolationForest.score_samples` returns **lower** raw scores for **more** anomalous observations. The model inverts this into a severity score — `anomaly_score = 1 − (raw − raw_min) / (raw_max − raw_min)` — so in `transaction_anomaly_alerts` **higher = more anomalous**, always in [0, 1]. The flag threshold is the training score at the `contamination` quantile (the lowest 1% of training scores), and both the threshold and the normalization constants are embedded in the logged pyfunc model, so inference (`AI_ML/05`) always uses exactly what training fitted.

**Leakage prevention (fixed 2026-12-05).** Every account-history feature in `transaction_features` is computed from **prior transactions only** — `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` windows ordered by `(txn_timestamp, txn_id)` — so a row is never described by its own or later transactions. Velocity counters use causal 24 h / 7 d `RANGE` windows, and the bank-wide amount reference (`amount_pct_trainref`) is fitted (min/max) on the training window only and then reused unchanged, so holdout rows cannot reshape their own reference.

**Tests (notebook cells, results from the 2026-12-05 re-validation):**

* **Direction test** (`02`, runs before every training): synthetic inliers vs planted outliers — outliers raw mean −0.7713 < inliers −0.4345, severity 0.957 > 0.136. PASSED, and logged as the `synthetic_direction_test_passed` MLflow metric.
* **Causality self-test** (`01`): independent self-join recomputation of prior avg/count/max over sample accounts — 167 rows checked, 0 mismatches, first transactions carry empty history. PASSED.
* **Training → v3 champion:** train flag rate 1.0058% (matches contamination 0.01); holdout 142/3,928 = 3.62% with genuinely extreme top anomalies (up to 51× an account's average amount, z-score 231).
* **Inference re-score:** 300 ANOMALOUS (1.53%) with avg severity 0.745 vs 0.285 for NORMAL; the highest NORMAL score (0.6746) stays below the threshold (0.6752).
* **End-to-end:** master job run 791197084009288 — all 6 tasks SUCCESS, including AI_Pipeline and the restructured Send_Email (AI section computed before the body is assembled and sent).

### Honest caveats

* **The customer risk model is not a validated credit signal.** Holdout accuracy is ~35% against a 33% random baseline — the synthetic `risk_grade` labels are essentially uncorrelated with the features. The value is the training → MLflow → UC registry → inference plumbing, not the predictions.
* **Anomaly flags are review signals, not confirmed fraud.** The 1.5% flag rate is an artifact of the contamination parameter on clean data; flags are dominated by large-amount transactions relative to the account's own prior history.
* **Model versions v1/v2 of the anomaly model flagged the wrong end of the score distribution** (fixed 2026-12-05, see §10): sklearn's raw scores are lower for more anomalous rows and the original normalization inverted them, so v1/v2 flagged the most *normal* ~1%. Fixed in v3 and the gold tables were re-scored; any analysis based on rows flagged before 2026-12-05 is invalid.
* Predicted counts drift slightly between retrains (borderline customers can switch categories).

### Planned (not yet implemented)

* Real-time scoring through a Model Serving endpoint (batch only today)
* Champion–challenger promotion with acceptance criteria (the newest training run simply becomes champion today)
* SQL alerts / expectations for AI-table freshness and drift
* Drift-triggered retraining (fixed daily schedule today)
* A supervised risk model once real labels exist, and a human review feedback loop for flagged transactions

---

## 9. How to Run

### Prerequisites (one-time)

1. **Secrets** — scope `banking-scope` with:
   * `sqlserver-connection-json` — connection JSON `{host, port, database, user, password, driver}` (see `00_Setup_Secret_Scope.ipynb`)
   * `gmail_api_key` — a Gmail app password for the sending account
2. **Azure SQL firewall** — allow the workspace serverless egress IP (Azure portal → server firewall rules; note the egress IP can rotate over time).
3. **Metadata** — run `Setup_Metadata/01_Setup_Metadata.ipynb` to seed `banking.metadata.*`.
4. **Volume files** — credit bureau, payment gateway and escrow ledger files under `/Volumes/banking/source/volume/`.

### Run it

Trigger **PKBank_Master_job** (Run Now). That single run: ingests both sources in parallel → refreshes silver → rebuilds all 8 gold marts → re-scores the 2 AI gold tables (batch inference, champion models) → emails the run summary → emails the dashboard snapshot. To retrain the models as well, run **PKBank_AI_Training_job** (or the driver with `run_training=true`).

To run a single table manually instead, set `table_metadata` (JSON with **both** `table_id` and `table_name`) plus `run_id` as job/notebook parameters — `Silver_to_Gold_Drive` raises `ValueError` when its widgets are empty.

---

## 10. Project History — Issues Hit & Fixed

| Date | Issue | Fix |
| --- | --- | --- |
| 2026-11-26 | JDBC connection failed (`SQLSTATE HV000`) — Azure SQL firewall blocked the serverless egress IP | Firewall rule added for the egress IP range |
| 2026-11-26 | `Invalid object name 'dbo.customers'` | Source tables live in schema `banking`, not `dbo` — fixed via `source_schema` in metadata |
| 2026-11-26 | `banking.bronze` schema missing on first run | `CREATE SCHEMA IF NOT EXISTS` guards added to 03 |
| 2026-11-27 | Job run failed: `Task value … not found` — 04 referenced the wrong task's values | 04 now takes `{{tasks.Get_list_of_Parameters.values.table_parameters}}` |
| 2026-11-27 | SMTP `SMTPServerDisconnected` — Gmail account didn't match the app password | Secret updated with the correct account's app password; recipient corrected |
| 2026-11-27 | Silver corruption after manual test runs (duplicated customers/branches) | Idempotent repair cell: ROW_NUMBER dedup views + `INSERT INTO … REPLACE WHERE` atomic replace |
| 2026-12-02 | Escrow source rows used invalid `PENDING_RELEASE` status and future dates | Status domain normalized to `PENDING`; source CSVs regenerated with valid dates |
| 2026-12-03 | Gmail send failures were swallowed (task stayed green even on SMTP error) | `Send_Email` re-raises after logging, so failures surface in the job |
| 2026-12-03 | End-to-end validation: new/update/reject/reprocess scenarios + full master job | All verified (runs 20261203001, 20261203002; job run 222864900155578 — all SUCCESS) |
| 2026-12-04 | `04_Model_Evaluation_MLflow` title cell was Python holding markdown → SyntaxError when run via `dbutils.notebook.run` | Converted to a `%md` cell |
| 2026-12-04 | Genie PATCH rejected: `column_configs` must be sorted by column_name | Re-sorted, PATCH applied (10 tables, 10 questions) |
| 2026-12-04 | Dashboard page save rejected: counters need `spec.data.queryName`; line-chart y encoding must not carry `fieldName`/`displayName` | Fixed; page verified (all datasets SUCCESS) |
| 2026-12-04 | AI/ML layer added: notebooks 00–06, 2 UC models, 2 AI gold tables, jobs, dashboard page, Genie tables, email section | Training job run 83912491568869 SUCCESS — both models at v2 champion, gold re-scored, audits written |
| 2026-12-05 | Code audit found 3 real defects: anomaly score direction inverted (v1/v2 flagged the most *normal* 1%), account-history features leaked future transactions, and Send_Email computed its AI section *after* sending (insertion was a no-op) | Direction inverted into a severity score (higher = more anomalous) + synthetic direction test cell; causal prior-only feature windows + causality self-test cell; Send_Email reordered (AI computed → body assembled → one send). Retrained to v3 champion, gold re-scored (300 ANOMALOUS), master job E2E run 791197084009288 all green |


## 11. Quick Links

| Asset | Link |
| --- | --- |
| GitHub repo | https://github.com/DEV-0912/PKBank |
| Dashboard | https://dbc-74b9bcb5-736a.cloud.databricks.com/dashboardsv3/01f1ea37101e100387a170809ccd26cf |
| Genie (PK Banking Insights) | https://dbc-74b9bcb5-736a.cloud.databricks.com/genie/rooms/01f1ea3f4eaf193a8469becb72952317 |
| Master job | https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/810393816920141 |
| Source_to_Silver job | https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/51239090741151 |
| Source_to_Silver_inner job | https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/340359519935274 |
| Silver_to_Gold job | https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/486501818413098 |
| AI training job | https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/211204795865541 |

---

*Last updated: 2026-12-06*
