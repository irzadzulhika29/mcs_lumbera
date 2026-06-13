"""
MCS (Member Credit Scoring) - XGBoost Training Pipeline
========================================================
Implements the full ML pipeline as specified in PLAN.md:
  1. Data extraction & preprocessing
  2. Time-based train/validation/test split
  3. XGBoost training with class balancing
  4. Isotonic calibration (probability → 0-100 score)
  5. Evaluation (ROC-AUC, PR-AUC, comparison with rule-based)
  6. SHAP interpretation
  7. Model export (.json + .pkl)
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

DATA_PATH = Path("mcs_sample.csv")
MODEL_DIR = Path("model_output")
MODEL_DIR.mkdir(exist_ok=True)

# Columns excluded from features (per PLAN.md)
ID_COLUMNS = ["member_id", "cooperative_id", "reference_loan_id"]

MANAGEMENT_COLUMNS = [
    "training_sample_id",
    "observation_start_date",
    "observation_end_date",
    "performance_start_date",
    "performance_end_date",
    "feature_version",
    "label_version",
    "sample_status",
    "created_at",
]

TARGET_COLUMN = "label_eligible"
BENCHMARK_COLUMN = "mcs_rule_score"

# Categorical columns for one-hot encoding
CATEGORICAL_COLUMNS = ["business_sector_code", "occupation_code"]

# Train / Validation / Test split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: DATA LOADING & PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_preprocess(path: Path) -> pd.DataFrame:
    """Load CSV, filter by sample_status='READY', sort by observation_end_date."""
    print("=" * 70)
    print("STEP 1: Data Loading & Preprocessing")
    print("=" * 70)

    df = pd.read_csv(path)
    print(f"  Raw rows loaded: {len(df)}")

    # Filter: only READY samples
    df = df[df["sample_status"] == "READY"].copy()
    print(f"  After filtering READY: {len(df)}")

    # Sort chronologically
    df["observation_end_date"] = pd.to_datetime(df["observation_end_date"])
    df = df.sort_values("observation_end_date").reset_index(drop=True)

    # Label distribution
    label_counts = df[TARGET_COLUMN].value_counts()
    print(f"  Label distribution:")
    for label, count in label_counts.items():
        print(f"    {label}: {count} ({count/len(df)*100:.1f}%)")

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_features(df: pd.DataFrame):
    """
    Separate features (X) and target (y).
    Apply one-hot encoding to categorical columns.
    Drop ID & management columns.
    """
    print("\n" + "=" * 70)
    print("STEP 2: Feature Engineering")
    print("=" * 70)

    # Separate benchmark before dropping
    benchmark = df[BENCHMARK_COLUMN].copy()

    # Columns to drop from features
    drop_cols = ID_COLUMNS + MANAGEMENT_COLUMNS + [TARGET_COLUMN, BENCHMARK_COLUMN]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()

    print(f"  Feature columns before encoding: {len(X.columns)}")
    print(f"  Categorical columns: {CATEGORICAL_COLUMNS}")

    # One-Hot Encoding for categorical columns
    X = pd.get_dummies(X, columns=CATEGORICAL_COLUMNS, drop_first=False)

    # Ensure all feature columns are numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    print(f"  Feature columns after encoding: {len(X.columns)}")
    print(f"  Features: {list(X.columns)}")

    return X, y, benchmark


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: TIME-BASED SPLIT
# ═══════════════════════════════════════════════════════════════════════════════

def time_based_split(X, y, benchmark):
    """
    Split data chronologically: Train 70%, Validation 15%, Test 15%.
    NO random shuffling (per PLAN.md requirement).
    """
    print("\n" + "=" * 70)
    print("STEP 3: Time-Based Data Split")
    print("=" * 70)

    n = len(X)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_val = X.iloc[train_end:val_end]
    y_val = y.iloc[train_end:val_end]

    X_test = X.iloc[val_end:]
    y_test = y.iloc[val_end:]

    benchmark_test = benchmark.iloc[val_end:]

    print(f"  Train:      {len(X_train)} rows ({len(X_train)/n*100:.0f}%)")
    print(f"  Validation: {len(X_val)} rows ({len(X_val)/n*100:.0f}%)")
    print(f"  Test:       {len(X_test)} rows ({len(X_test)/n*100:.0f}%)")

    # Show label balance per split
    for name, ys in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        pos = ys.sum()
        print(f"    {name} label=1: {pos}/{len(ys)} ({pos/len(ys)*100:.1f}%)")

    return X_train, y_train, X_val, y_val, X_test, y_test, benchmark_test


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def train_model(X_train, y_train, X_val, y_val):
    """
    Train XGBClassifier with:
      - binary:logistic objective
      - scale_pos_weight for class imbalance
      - early stopping on validation set
    """
    print("\n" + "=" * 70)
    print("STEP 4: XGBoost Model Training")
    print("=" * 70)

    # Calculate class imbalance ratio
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
    print(f"  Class balance -> neg: {neg_count}, pos: {pos_count}")
    print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

    model = XGBClassifier(
        objective="binary:logistic",
        scale_pos_weight=scale_pos_weight,
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="logloss",
        early_stopping_rounds=30,
        verbosity=0,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )

    best_iteration = model.best_iteration
    print(f"  Best iteration: {best_iteration}")
    print(f"  Best validation logloss: {model.best_score:.4f}")

    return model


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: PROBABILITY CALIBRATION & SCORE CONVERSION
# ═══════════════════════════════════════════════════════════════════════════════

def calibrate_and_score(model, X_val, y_val, X_test):
    """
    Apply Isotonic Regression calibration, then convert to 0-100 integer score.
    """
    print("\n" + "=" * 70)
    print("STEP 5: Probability Calibration & Score Conversion")
    print("=" * 70)

    # Calibrate using validation set
    if FrozenEstimator is not None:
        calibrator = CalibratedClassifierCV(
            estimator=FrozenEstimator(model),
            method="isotonic",
            cv=None,
        )
    else:
        calibrator = CalibratedClassifierCV(
            estimator=model,
            method="isotonic",
            cv="prefit",  # model is already trained
        )
    calibrator.fit(X_val, y_val)

    # Get calibrated probabilities on test set
    raw_proba = model.predict_proba(X_test)[:, 1]
    cal_proba = calibrator.predict_proba(X_test)[:, 1]

    # Convert to 0-100 score
    mcs_scores = np.round(cal_proba * 100).astype(int)
    mcs_scores = np.clip(mcs_scores, 0, 100)

    print(f"  Raw probability range:  [{raw_proba.min():.4f}, {raw_proba.max():.4f}]")
    print(f"  Calibrated prob range:  [{cal_proba.min():.4f}, {cal_proba.max():.4f}]")
    print(f"  Final score range:      [{mcs_scores.min()}, {mcs_scores.max()}]")
    print(f"  Mean score:             {mcs_scores.mean():.1f}")

    return calibrator, raw_proba, cal_proba, mcs_scores


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(y_test, cal_proba, mcs_scores, benchmark_test):
    """
    Evaluate using ROC-AUC, PR-AUC.
    Compare ML model vs rule-based scoring.
    """
    print("\n" + "=" * 70)
    print("STEP 6: Model Evaluation")
    print("=" * 70)

    # Binary predictions (threshold = 50)
    y_pred = (mcs_scores >= 50).astype(int)

    # --- Classification Metrics ---
    print("\n  [Classification Report]")
    report = classification_report(y_test, y_pred, target_names=["Not Eligible", "Eligible"])
    for line in report.split("\n"):
        print(f"    {line}")

    # --- ROC-AUC & PR-AUC ---
    try:
        roc_auc = roc_auc_score(y_test, cal_proba)
        pr_auc = average_precision_score(y_test, cal_proba)
        print(f"\n  ROC-AUC:  {roc_auc:.4f}")
        print(f"  PR-AUC:   {pr_auc:.4f}")
    except ValueError as e:
        roc_auc = None
        pr_auc = None
        print(f"\n  [WARNING] Could not compute AUC metrics: {e}")
        print(f"  This is expected with very small test sets or single-class test data.")

    # --- Compare with Rule-Based ---
    print("\n  [ML Model vs Rule-Based Comparison]")

    ml_accuracy = accuracy_score(y_test, y_pred)
    rule_pred = (benchmark_test >= 50).astype(int)
    rule_accuracy = accuracy_score(y_test, rule_pred)

    print(f"  ML Model Accuracy:    {ml_accuracy:.4f} ({ml_accuracy*100:.1f}%)")
    print(f"  Rule-Based Accuracy:  {rule_accuracy:.4f} ({rule_accuracy*100:.1f}%)")

    if ml_accuracy > rule_accuracy:
        print(f"  --> ML model outperforms rule-based by {(ml_accuracy-rule_accuracy)*100:.1f}pp")
    elif ml_accuracy < rule_accuracy:
        print(f"  --> Rule-based outperforms ML model by {(rule_accuracy-ml_accuracy)*100:.1f}pp")
    else:
        print(f"  --> Both have identical accuracy")

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "ml_accuracy": ml_accuracy,
        "rule_accuracy": rule_accuracy,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: SHAP INTERPRETATION
# ═══════════════════════════════════════════════════════════════════════════════

def interpret_with_shap(model, X_test, feature_names):
    """
    Use SHAP TreeExplainer for feature importance interpretation.
    Falls back to built-in feature importance if SHAP is not available.
    """
    print("\n" + "=" * 70)
    print("STEP 7: Model Interpretation (Feature Importance)")
    print("=" * 70)

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        # Mean absolute SHAP values
        mean_shap = np.abs(shap_values).mean(axis=0)
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": mean_shap,
        }).sort_values("mean_abs_shap", ascending=False)

        print("\n  [SHAP Feature Importance - Top 15]")
        for _, row in importance_df.head(15).iterrows():
            bar = "#" * int(row["mean_abs_shap"] / importance_df["mean_abs_shap"].max() * 30)
            print(f"    {row['feature']:40s} {row['mean_abs_shap']:.4f}  {bar}")

        # Save SHAP summary
        importance_df.to_csv(MODEL_DIR / "shap_importance.csv", index=False)
        print(f"\n  Saved: {MODEL_DIR / 'shap_importance.csv'}")

    except ImportError:
        print("  [INFO] SHAP library not installed. Using built-in feature importance.")
        print("         Install with: pip install shap")

        importance = model.feature_importances_
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False)

        print("\n  [XGBoost Feature Importance - Top 15]")
        for _, row in importance_df.head(15).iterrows():
            bar = "#" * int(row["importance"] / importance_df["importance"].max() * 30)
            print(f"    {row['feature']:40s} {row['importance']:.4f}  {bar}")

        importance_df.to_csv(MODEL_DIR / "feature_importance.csv", index=False)
        print(f"\n  Saved: {MODEL_DIR / 'feature_importance.csv'}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8: MODEL EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def export_model(model, calibrator, feature_names, metrics):
    """Export model (.json), calibrator (.pkl), and metadata."""
    print("\n" + "=" * 70)
    print("STEP 8: Model Export")
    print("=" * 70)

    # XGBoost native JSON
    xgb_path = MODEL_DIR / "mcs_xgboost_model.json"
    model.save_model(str(xgb_path))
    print(f"  XGBoost model   -> {xgb_path}")

    # Calibrator pickle
    cal_path = MODEL_DIR / "mcs_calibrator.pkl"
    with open(cal_path, "wb") as f:
        pickle.dump(calibrator, f)
    print(f"  Calibrator       -> {cal_path}")

    # Feature list
    features_path = MODEL_DIR / "feature_columns.json"
    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)
    print(f"  Feature columns  -> {features_path}")

    # Training metadata
    meta = {
        "model_type": "XGBClassifier",
        "objective": "binary:logistic",
        "calibration_method": "isotonic",
        "score_range": [0, 100],
        "threshold": 50,
        "n_features": len(feature_names),
        "metrics": {k: float(v) if v is not None else None for k, v in metrics.items()},
    }
    meta_path = MODEL_DIR / "model_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  Metadata         -> {meta_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print()
    print("*" * 70)
    print("  MCS - Member Credit Scoring Pipeline (XGBoost)")
    print("*" * 70)

    # Step 1: Load data
    df = load_and_preprocess(DATA_PATH)

    # Step 2: Prepare features
    X, y, benchmark = prepare_features(df)

    # Step 3: Time-based split
    X_train, y_train, X_val, y_val, X_test, y_test, benchmark_test = \
        time_based_split(X, y, benchmark)

    # Step 4: Train model
    model = train_model(X_train, y_train, X_val, y_val)

    # Step 5: Calibrate & score
    calibrator, raw_proba, cal_proba, mcs_scores = \
        calibrate_and_score(model, X_val, y_val, X_test)

    # Step 6: Evaluate
    metrics = evaluate(y_test, cal_proba, mcs_scores, benchmark_test)

    # Step 7: SHAP / Feature Importance
    feature_names = list(X.columns)
    interpret_with_shap(model, X_test, feature_names)

    # Step 8: Export
    export_model(model, calibrator, feature_names, metrics)

    # Final summary
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Model artifacts saved to: {MODEL_DIR.resolve()}")
    print()


if __name__ == "__main__":
    main()
