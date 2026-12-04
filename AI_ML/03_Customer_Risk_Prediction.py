# Databricks notebook source
# DBTITLE 1,03 — Customer Risk Prediction
# MAGIC %md
# MAGIC # 03 — Customer Risk Prediction
# MAGIC
# MAGIC Trains a **supervised classifier** that predicts each customer's risk
# MAGIC category (**HIGH / MEDIUM / LOW**) from `banking.ai.customer_risk_features`
# MAGIC (built by 01).
# MAGIC
# MAGIC **Methodology**
# MAGIC
# MAGIC * **Target (label)**: `risk_grade` — the bureau's confirmed grade. It is used
# MAGIC   *only* as the training label, never as an input.
# MAGIC * **Two variants are trained and compared**:
# MAGIC   * **Full model (champion)** — internal behaviour features *plus* bureau
# MAGIC     context (`credit_score`, `external_active_loans`, `external_overdue_amount`),
# MAGIC     as required by the business use case.
# MAGIC   * **Internal-only model** — bank-internal signals alone (balances, transaction
# MAGIC     behaviour, gateway outcomes, escrow signals, KYC, age). Logged for
# MAGIC     comparison, to show how much risk signal the bank already holds.
# MAGIC * **Leakage control**: stratified 80/20 train/test split (`random_state=42`);
# MAGIC   median imputation lives *inside* the sklearn Pipeline, so cross-validation
# MAGIC   folds never see holdout statistics.
# MAGIC * **Evaluation**: 5-fold stratified CV (accuracy, macro-F1) on the training set
# MAGIC   + holdout accuracy, macro-F1, per-class precision/recall and confusion matrix.
# MAGIC * **Model**: `RandomForestClassifier` (300 trees, `class_weight=balanced`,
# MAGIC   fixed seed) — robust on a 5,000-row dataset and gives feature importances.
# MAGIC * **MLflow**: both variants' parameters and metrics are logged to
# MAGIC   `/Users/chandanampavan@gmail.com/PKBank_AI/customer_risk_prediction`.
# MAGIC * **Unity Catalog**: registered as `banking.ml_models.customer_risk_model`,
# MAGIC   alias **champion**.
# MAGIC
# MAGIC > ⚠️ **Scope note**: the predicted category is a *predictive risk signal* for
# MAGIC > prioritization — it is **not** a confirmed fraud determination and **not** a
# MAGIC > credit decision. This distinction is carried into the Gold table comments and
# MAGIC > the README.
# MAGIC
# MAGIC Run by the separate **AI training job** — never on every pipeline execution.

# COMMAND ----------

# DBTITLE 1,Setup — constants + feature groups
# DBTITLE 1,Setup — MLflow, constants, feature groups
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

MODEL_NAME = "banking.ml_models.customer_risk_model"
EXPERIMENT_NAME = "/Users/chandanampavan@gmail.com/PKBank_AI/customer_risk_prediction"
RANDOM_STATE = 42
N_TREES = 300

# Bank-internal behavioural features (no bureau data, no identifiers)
INTERNAL_FEATURES = [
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
]

# Bureau context features (label = risk_grade is NEVER an input)
BUREAU_FEATURES = ["credit_score", "external_active_loans", "external_overdue_amount"]
ALL_FEATURES = INTERNAL_FEATURES + BUREAU_FEATURES

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT_NAME)
print(f"Experiment: {EXPERIMENT_NAME}")
print(f"{len(INTERNAL_FEATURES)} internal + {len(BUREAU_FEATURES)} bureau features")

# COMMAND ----------

# DBTITLE 1,Load features + stratified split
# DBTITLE 1,Load features, clean, split (train 80% / holdout 20%, stratified)
pdf = spark.table("banking.ai.customer_risk_features").toPandas()

# Supervised training set: customers with a confirmed bureau label
labelled = pdf[pdf["risk_grade"].isin(["HIGH", "MEDIUM", "LOW"])].copy()

# Coerce numerics (age_years arrives as decimal; strings could appear) and
# neutralize infinities so the imputer can handle them.
for c in ALL_FEATURES:
    labelled[c] = pd.to_numeric(labelled[c], errors="coerce")
labelled[ALL_FEATURES] = labelled[ALL_FEATURES].replace([np.inf, -np.inf], np.nan)

train_df, test_df = train_test_split(
    labelled, test_size=0.2, stratify=labelled["risk_grade"], random_state=RANDOM_STATE
)
print(f"Labelled customers: {len(labelled)} | train: {len(train_df)} | holdout: {len(test_df)}")
print("Train label balance:")
print(train_df["risk_grade"].value_counts().to_string())

# COMMAND ----------

# DBTITLE 1,Train + evaluate full & internal variants
# DBTITLE 1,Train + evaluate both variants inside one MLflow run

def make_pipeline():
    """Imputer lives inside the pipeline so CV folds impute independently."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=N_TREES, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])


def evaluate(pipe, X, y):
    pred = pipe.predict(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro"),
    }


# ---- Full variant (internal + bureau) : the production champion ----
pipe_full = make_pipeline()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_full = cross_validate(
    pipe_full, train_df[ALL_FEATURES], train_df["risk_grade"],
    cv=cv, scoring=("accuracy", "f1_macro"),
)
pipe_full.fit(train_df[ALL_FEATURES], train_df["risk_grade"])
test_full = evaluate(pipe_full, test_df[ALL_FEATURES], test_df["risk_grade"])

# ---- Internal-only variant (bank signals alone) : comparison ----
pipe_internal = make_pipeline()
cv_internal = cross_validate(
    pipe_internal, train_df[INTERNAL_FEATURES], train_df["risk_grade"],
    cv=cv, scoring=("accuracy", "f1_macro"),
)
pipe_internal.fit(train_df[INTERNAL_FEATURES], train_df["risk_grade"])
test_internal = evaluate(pipe_internal, test_df[INTERNAL_FEATURES], test_df["risk_grade"])

print(f"FULL      | CV acc {cv_full['test_accuracy'].mean():.4f} | CV macro-F1 {cv_full['test_f1_macro'].mean():.4f} | holdout acc {test_full['accuracy']:.4f} | holdout macro-F1 {test_full['f1_macro']:.4f}")
print(f"INTERNAL  | CV acc {cv_internal['test_accuracy'].mean():.4f} | CV macro-F1 {cv_internal['test_f1_macro'].mean():.4f} | holdout acc {test_internal['accuracy']:.4f} | holdout macro-F1 {test_internal['f1_macro']:.4f}")

report_full = classification_report(
    test_df["risk_grade"], pipe_full.predict(test_df[ALL_FEATURES]), output_dict=True
)
cm_full = confusion_matrix(
    test_df["risk_grade"], pipe_full.predict(test_df[ALL_FEATURES]),
    labels=["HIGH", "MEDIUM", "LOW"],
)

clf_full = pipe_full.named_steps["clf"]
importances = dict(zip(ALL_FEATURES, clf_full.feature_importances_.tolist()))
top_features = dict(sorted(importances.items(), key=lambda kv: -kv[1])[:10])

with mlflow.start_run(run_name="rf_full_vs_internal") as run:
    run_id = run.info.run_id

    mlflow.log_params({
        "algorithm": "RandomForestClassifier",
        "n_estimators": N_TREES,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_features_full": len(ALL_FEATURES),
        "n_features_internal": len(INTERNAL_FEATURES),
        "train_rows": len(train_df),
        "holdout_rows": len(test_df),
        "cv_folds": 5,
    })

    mlflow.log_metrics({
        "full_cv_accuracy": cv_full["test_accuracy"].mean(),
        "full_cv_f1_macro": cv_full["test_f1_macro"].mean(),
        "full_holdout_accuracy": test_full["accuracy"],
        "full_holdout_f1_macro": test_full["f1_macro"],
        "internal_cv_accuracy": cv_internal["test_accuracy"].mean(),
        "internal_cv_f1_macro": cv_internal["test_f1_macro"].mean(),
        "internal_holdout_accuracy": test_internal["accuracy"],
        "internal_holdout_f1_macro": test_internal["f1_macro"],
    })

    mlflow.log_dict({"labels": ["HIGH", "MEDIUM", "LOW"], "matrix": cm_full.tolist()}, "confusion_matrix.json")
    mlflow.log_dict(report_full, "classification_report.json")
    mlflow.log_dict(top_features, "top_feature_importances.json")

print(f"MLflow run: {run_id}")
print("Top features:", {k: round(v, 4) for k, v in top_features.items()})

# COMMAND ----------

# DBTITLE 1,Pyfunc wrapper + register in UC
# DBTITLE 1,Pyfunc wrapper + register champion in UC
# predict() returns the category, per-class probabilities, confidence and the
# top-3 risk drivers (features where this customer deviates most from the
# training population, weighted by global feature importance).

X_train_imputed = pipe_full.named_steps["impute"].transform(train_df[ALL_FEATURES])
feat_mean = pd.Series(X_train_imputed.mean(axis=0), index=ALL_FEATURES)
feat_std = pd.Series(X_train_imputed.std(axis=0), index=ALL_FEATURES).replace(0, np.nan)
feat_imp = pd.Series(clf_full.feature_importances_, index=ALL_FEATURES)


class CustomerRiskPyfuncModel(mlflow.pyfunc.PythonModel):
    def __init__(self, pipeline, feature_cols, feat_mean, feat_std, feat_importances):
        self.pipeline = pipeline
        self.feature_cols = feature_cols
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.feat_importances = feat_importances

    def predict(self, context, model_input):
        import numpy as np
        import pandas as pd

        X = pd.DataFrame(model_input).copy()
        for c in self.feature_cols:
            if c in X.columns:
                X[c] = pd.to_numeric(X[c], errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)
        Xf = X[self.feature_cols].copy()

        probs = self.pipeline.predict_proba(Xf)
        classes = list(self.pipeline.classes_)
        pred = self.pipeline.predict(Xf)
        confidence = probs.max(axis=1)

        # Per-row top drivers: |z-score| weighted by global importance
        z = (Xf - self.feat_mean) / self.feat_std
        contrib = z.abs().fillna(0) * self.feat_importances
        top3_idx = np.argsort(-contrib.values, axis=1)[:, :3]
        drivers = []
        for i in range(len(Xf)):
            parts = [
                f"{self.feature_cols[j]}={Xf.iloc[i, j]:.2f}"
                for j in top3_idx[i]
            ]
            drivers.append("; ".join(parts))

        out = pd.DataFrame({
            "predicted_risk_category": pred,
            "confidence": confidence,
            "top_risk_drivers": drivers,
        })
        for cls in classes:
            out[f"prob_{cls.lower()}"] = probs[:, classes.index(cls)]
        return out


pyfunc_model = CustomerRiskPyfuncModel(
    pipe_full, ALL_FEATURES, feat_mean, feat_std, feat_imp
)

input_example = train_df[ALL_FEATURES].head(50)
output_example = pyfunc_model.predict(None, input_example)


def _log_pyfunc(**kwargs):
    """mlflow 2.x uses artifact_path, 3.x uses name — support both."""
    try:
        return mlflow.pyfunc.log_model(name="model", **kwargs)
    except TypeError:
        return mlflow.pyfunc.log_model(artifact_path="model", **kwargs)


# Re-enter the run to attach the model artifact to the same run
with mlflow.start_run(run_id=run_id):
    _log_pyfunc(
        python_model=pyfunc_model,
        input_example=input_example,
        signature=mlflow.models.infer_signature(input_example, output_example),
    )

    model_version = None
    try:
        mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
        model_version = mv.version
        client = MlflowClient(registry_uri="databricks-uc")
        client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        print(f"Registered {MODEL_NAME} version {mv.version} (alias: champion)")
    except Exception as e:
        print(f"UC registration skipped: {e}")

# COMMAND ----------

# DBTITLE 1,Evaluation display
# DBTITLE 1,Evaluation display — holdout report, confusion matrix, importances
print("Holdout classification report (full model):")
print(classification_report(
    test_df["risk_grade"], pipe_full.predict(test_df[ALL_FEATURES])
))

labels = ["HIGH", "MEDIUM", "LOW"]
cm_df = pd.DataFrame(cm_full, index=[f"actual_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
print("Confusion matrix (holdout, full model):")
display(cm_df)

imp_df = (
    pd.Series(importances).sort_values(ascending=False).head(10).rename("importance").to_frame()
)
print("Top 10 feature importances (full model):")
display(imp_df)

# COMMAND ----------

# DBTITLE 1,Observed performance — honest interpretation
# MAGIC %md
# MAGIC ### Observed performance — honest interpretation
# MAGIC
# MAGIC On the current dataset the full model reaches **~36.5% holdout accuracy**
# MAGIC (macro-F1 ~0.36) against a **33.3% random baseline** for three classes, and the
# MAGIC internal-only variant ~34.5%. The bureau `risk_grade` label is essentially
# MAGIC **uncorrelated with every available feature** — including `credit_score`
# MAGIC (highest importance at only ~0.23) — so no model trained on this data can be
# MAGIC accurate; the labels appear randomly assigned in the synthetic source.
# MAGIC
# MAGIC What this notebook demonstrates is the **correct production methodology**
# MAGIC (metadata-driven features, leakage-safe imputation, stratified CV, honest
# MAGIC holdout evaluation, MLflow tracking, UC registration). With a real bureau feed
# MAGIC whose grades correlate with credit history, the same pipeline would produce a
# MAGIC usable risk model. Predictions from the current model should be treated as a
# MAGIC demonstration of the scoring pipeline, **not** as a validated risk signal.
# MAGIC This caveat is repeated in the README and in the Gold table comment.

# COMMAND ----------

# DBTITLE 1,Exit — training summary
# DBTITLE 1,Exit — training summary for the AI driver
import json

summary = {
    "status": "SUCCESS",
    "mlflow_run_id": run_id,
    "model_name": MODEL_NAME,
    "model_version": str(model_version) if model_version else None,
    "train_rows": int(len(train_df)),
    "holdout_rows": int(len(test_df)),
    "full_holdout_accuracy": round(test_full["accuracy"], 4),
    "full_holdout_f1_macro": round(test_full["f1_macro"], 4),
    "internal_holdout_accuracy": round(test_internal["accuracy"], 4),
    "internal_holdout_f1_macro": round(test_internal["f1_macro"], 4),
}
print(json.dumps(summary, indent=2))

dbutils.notebook.exit(json.dumps(summary))

# COMMAND ----------

