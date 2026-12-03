# PKBank — End-to-End Banking Data Pipeline on Databricks

A fully **metadata-driven Medallion Architecture** pipeline that ingests banking data from two source systems (**Azure SQL Server** and **blob files in a Unity Catalog Volume**), lands it raw in Bronze, cleans and deduplicates it into Silver, builds eight Gold analytics marts, orchestrates everything with four Lakeflow Jobs, sends a Gmail run summary on every execution, and serves the results through an **AI/BI Dashboard** and a **Genie** conversational agent.

| | |
| --- | --- |
| **Workspace** | `dbc-74b9bcb5-736a.cloud.databricks.com` (serverless compute — no clusters to manage) |
| **Catalog** | `banking` (Unity Catalog, managed Delta tables) |
| **Sources** | Azure SQL Server `PK_Banking_DB` + UC Volume `/Volumes/banking/source/volume/` |
| **Pipeline** | 7 source tables → 7 silver tables (+ DQ quarantine) → 8 gold marts |
| **Orchestration** | 4 Lakeflow Jobs (1 master + 3 child) |
| **Status** | ✅ Master job green end-to-end (last runs SUCCESS) |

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
            ┌───────────┼───────────┐
            ▼           ▼           ▼
     AI/BI Dashboard   Genie      Gmail email
     (5 pages, auto    agent      run summary
      refresh after    over gold  (status per
      each run)        marts     table)
```

### How the metadata-driven design works

No notebook hard-codes what to load. Every run reads its configuration from the `banking.metadata` schema:

1. **`banking.metadata.tables`** — the master registry (15 rows): one entry per source table (source system, schema, source table or volume path, target layers, active flag, load order) and per gold mart (with `gold_schema` target and load order).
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
| Analytics | AI/BI Dashboards | Lakeview dashboard, 5 pages, dashboard subscription task |
| Conversational AI | Genie | Agent over the gold marts |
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
                                      #   banking.metadata.pipeline_runs; app-password secret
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

Gold marts registered in metadata (source_system = `silver`): 7 customer_360, 8 branch_performance, 9 transaction_channel_summary, 10 daily_bank_kpi, 11 risk_customer_summary, 13 escrow_summary, 14 escrow_monthly_trend, 15 escrow_account_detail. Silver source table 12 (`escrow_ledger`, blob) feeds them.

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

## 6. Orchestration — the 4 Jobs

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
├── 4. Send_Email       (notebook, run_id={{job.run_id}}) → Gmail summary
└── 5. PKBank           (dashboard task) → dashboard snapshot email
                          to the subscriber list
```

### Child jobs

| Job | Chain |
| --- | --- |
| **PKBank_Source_to_Silver** ([id 51239090741151](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/51239090741151)) | `01_Read_Tables_List` → **for_each** loop over `table_metadata` (concurrency 4) → inner job per table |
| **PKBank_Source_to_Silver_inner** ([id 340359519935274](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/340359519935274)) | `02_Read_Table_Parameters` (sets task value `table_parameters`) → `03_Source_to_Bronze` → `04_Bronze_to_Silver`, with `{{tasks.Get_list_of_Parameters.values.table_parameters}}` passed down |
| **PKBank_Silver_to_Gold** ([id 486501818413098](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/486501818413098)) | `01_Read_Tables_List` → **for_each** over gold tables → `Silver_to_Gold_Drive` per table |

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

The images above are generated from the gold marts (in [`assets/`](assets/)); open the [live dashboard](https://dbc-74b9bcb5-736a.cloud.databricks.com/dashboardsv3/01f1ea37101e100387a170809ccd26cf) for interactive filtering and the latest numbers. A **dashboard task** at the end of every master run also emails a snapshot of the dashboard to the subscriber, so the numbers land in the inbox alongside the run summary.

### 🧞 [PK Banking Branch and Customer Performance Insights (Genie)](https://dbc-74b9bcb5-736a.cloud.databricks.com/genie/rooms/01f1ea3f4eaf193a8469becb72952317)

Ask natural-language questions directly against the gold tables — e.g. *“Which branch has the most high-risk customers?”*, *“Show monthly transaction volume by channel”*, *“Who are the top 10 customers by balance and what's their risk grade?”*. The space spans **8 tables** — the five banking marts plus all three escrow marts — with escrow sample questions such as *“How much is currently held in escrow?”* and *“Which escrow types have the most overdue releases?”*.

### ✉️ Email notification

`Send_Email` reads `banking.metadata.pipeline_runs` for the incoming `run_id`, builds an HTML table (one row per gold table: name, status, records) and sends it via Gmail SMTP (subject like `NeoBank | SUCCESS | End to End Run`). Escrow runs add a **data-quality quarantine section**: rejected rows for the run (from `silver.escrow_ledger_rejects`, grouped by escrow type and reject reasons) render as a second table, and the subject line carries `Quarantined: N` so a DQ breach is visible before the email is opened. A failed SMTP send now **raises** instead of logging silently, so the job task fails loudly.

Credentials come from secret scope `banking-scope` — never stored in the repo.

---

## 8. How to Run

### Prerequisites (one-time)

1. **Secrets** — scope `banking-scope` with:
   * `sqlserver-connection-json` — connection JSON `{host, port, database, user, password, driver}` (see `00_Setup_Secret_Scope.ipynb`)
   * `gmail_api_key` — a Gmail app password for the sending account
2. **Azure SQL firewall** — allow the workspace serverless egress IP (Azure portal → server firewall rules; note the egress IP can rotate over time).
3. **Metadata** — run `Setup_Metadata/01_Setup_Metadata.ipynb` to seed `banking.metadata.*`.
4. **Volume files** — credit bureau, payment gateway and escrow ledger files under `/Volumes/banking/source/volume/`.

### Run it

Trigger **PKBank_Master_job** (Run Now). That single run: ingests both sources in parallel → refreshes silver → rebuilds all 8 gold marts → emails the run summary → emails the dashboard snapshot.

To run a single table manually instead, set `table_metadata` (JSON with **both** `table_id` and `table_name`) plus `run_id` as job/notebook parameters — `Silver_to_Gold_Drive` raises `ValueError` when its widgets are empty.

---

## 9. Project History — Issues Hit & Fixed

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


## 10. Quick Links

| Asset | Link |
| --- | --- |
| GitHub repo | https://github.com/DEV-0912/PKBank |
| Dashboard | https://dbc-74b9bcb5-736a.cloud.databricks.com/dashboardsv3/01f1ea37101e100387a170809ccd26cf |
| Genie (PK Banking Insights) | https://dbc-74b9bcb5-736a.cloud.databricks.com/genie/rooms/01f1ea3f4eaf193a8469becb72952317 |
| Master job | https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/810393816920141 |
| Source_to_Silver job | https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/51239090741151 |
| Source_to_Silver_inner job | https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/340359519935274 |
| Silver_to_Gold job | https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/486501818413098 |

---

*Last updated: 2026-12-03*
