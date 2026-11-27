# PKBank — End-to-End Banking Data Pipeline on Databricks

A metadata-driven Medallion Architecture (Bronze → Silver → Gold) pipeline that ingests banking data from **Azure SQL Server** and **blob files (Unity Catalog Volume)** into Databricks, builds gold analytics marts, sends an email run summary, and powers an executive **AI/BI Dashboard** and a **Genie** conversational agent.

## Architecture

```
Azure SQL Server (PK_Banking_DB)          UC Volume (blob files)
  customers / accounts /                  credit_bureau_reports /
  transactions / branches                 payment_gateway_logs
        │                                        │
        └────────────┬───────────────────────────┘
                     ▼
              Bronze (banking.bronze)      ← raw loads, append-only
                     ▼
              Silver (banking.silver)     ← MERGE / APPEND / FULL per table
                     ▼
              Gold (banking.gold)         ← 5 analytics marts
                     ▼
     ┌───────────────┼──────────────────┐
     ▼               ▼                  ▼
AI/BI Dashboard   Genie Agent     Gmail email run summary
```

Everything is **metadata-driven**: `banking.metadata.tables` (11 entries) defines sources, load types and load order; `table_parameters`, `table_watermarks` and `pipeline_runs` track incremental state.

## Tech Stack

* **Platform:** Databricks (serverless compute — no clusters to manage)
* **Sources:** Azure SQL Server (`banking-sql-server-01.database.windows.net:1433`, DB `PK_Banking_DB`, schema `banking`) via JDBC; blob files via UC Volume `/Volumes/banking/source/volume/`
* **Processing:** PySpark + SQL notebooks, parameterized with widgets; credentials stored in Databricks secret scope `banking-scope` (never hard-coded)
* **Storage & governance:** Unity Catalog catalog `banking` — schemas `bronze`, `silver`, `gold`, `metadata` (managed Delta tables)
* **Orchestration:** 4 Lakeflow Jobs (master + 3 child jobs)
* **Analytics:** AI/BI Dashboard + Genie Agent
* **Notification:** Gmail SMTP email on run completion

## Repository Structure

```
Source_to_Silver/
  00_Setup_Secret_Scope.ipynb        # create secret scope + SQL Server connection JSON secret
  01_Read_Tables_List.py             # read banking.metadata.tables, set table_metadata task value
  02_Read_Table_Parameters.ipynb     # read load parameters (source, load type, keys, watermark)
  03_Source_to_Bronze.ipynb         # ingest SQL Server (JDBC) / blob (volume) → bronze
  04_Bronze_to_Silver.ipynb          # bronze → silver (MERGE / APPEND / FULL)
Silver_to_Gold/
  Silver_to_Gold_Drive.ipynb        # gold orchestrator (run_id + table_metadata widgets)
  gold_transformations/
    customer_360.ipynb               # per-customer 360 view
    branch_performance.ipynb         # branch-level KPIs
    transaction_channel_summary.ipynb
    daily_bank_kpi.ipynb             # daily totals (accounts, balances, transactions)
    risk_customer_summary.ipynb      # risk-grade customer summary
Setup_Metadata/
  01_Setup_Metadata.ipynb           # seeds banking.metadata.* tables
Email_Notification/
  Send_Email.ipynb                   # Gmail SMTP run summary (SUCCESS/FAILED per table)
```

## Orchestration (Jobs)

| Job | ID | What it does |
| --- | --- | --- |
| [PKBank_Master_job](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/810393816920141) | 810393816920141 | Top-level: SQL Server + blob ingestion in parallel → Silver_to_Gold → Send_Email → dashboard subscription |
| [PKBank_Source_to_Silver](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/51239090741151) | 51239090741151 | Reads table list, for-each loop (concurrency 4) over source tables |
| [PKBank_Source_to_Silver_inner](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/340359519935274) | 340359519935274 | Chains notebooks 02 → 03 → 04 for a single table |
| [PKBank_Silver_to_Gold](https://dbc-74b9bcb5-736a.cloud.databricks.com/jobs/486501818413098) | 486501818413098 | Reads table list, for-each loop over the 5 gold marts |

Load types: `customers` MERGE · `accounts` MERGE · `transactions` APPEND · `branches` FULL · blob tables via volume.

## Data Marts (Gold)

| Table | Rows | Description |
| --- | --- | --- |
| `banking.gold.customer_360` | 19,343 | Customer 360 view (segments, balances, risk grade) |
| `banking.gold.branch_performance` | 5 | Branch-level KPIs |
| `banking.gold.daily_bank_kpi` | 413 | Daily bank KPIs |
| `banking.gold.risk_customer_summary` | 3 | Risk-grade summaries |
| `banking.gold.transaction_channel_summary` | 6,148 | Transactions by channel |

Silver layer (deduplicated): customers 5,000 · accounts 5,500 · transactions 19,637 · branches 17 · credit_bureau_reports 5,000 · payment_gateway_logs 20,000.

## Dashboard & Genie

* **[PKBank Dashboard](https://dbc-74b9bcb5-736a.cloud.databricks.com/dashboardsv3/01f1ea37101e100387a170809ccd26cf)** — Executive Dashboard (customers, accounts, transactions, high-risk customers), Customer Insights, Branch Performance, and Transaction Channels pages. Refreshed automatically at the end of every master job run via the dashboard subscription task.
* **[PK Banking Branch and Customer Performance Insights (Genie)](https://dbc-74b9bcb5-736a.cloud.databricks.com/genie/rooms/01f1ea3f4eaf193a8469becb72952317)** — ask natural-language questions about branch and customer performance against the gold tables.

## How to Run

1. Prerequisites: secret scope `banking-scope` with the SQL Server connection JSON and Gmail app password (see `00_Setup_Secret_Scope.ipynb`); Azure SQL firewall must allow the workspace egress IP.
2. Seed metadata once via `Setup_Metadata/01_Setup_Metadata.ipynb`.
3. Run the master job: **PKBank_Master_job** → everything flows: ingestion → silver → gold → email → dashboard.

## Notes & Known Issues

* Bronze is append-only; FULL loads append instead of replacing (e.g. `bronze.branches` accumulates duplicates — silver needs re-dedup). Fix planned in `03_Source_to_Bronze`.
* SQL Server source tables live in the `banking` schema, not `dbo`.
* The workspace folder `/Workspace/PKBank` is the live copy jobs run from; this repo mirrors it. Re-point job paths to the Git folder to make Git the source of truth.

---

*Last updated: 2026-11-27*