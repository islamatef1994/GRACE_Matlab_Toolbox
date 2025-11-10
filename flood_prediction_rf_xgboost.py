#!/usr/bin/env python3
"""
Flood Prediction using Random Forest and XGBoost
Adapted from Google Colab notebook for Spiders environment
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server environment
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# Rasterio imports
import rasterio
from rasterio.enums import Resampling

# Scikit-learn imports
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             roc_curve, precision_recall_curve)
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False
    print("[WARN] XGBoost not available. Install with: pip install xgboost")

# Optional SHAP
try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False
    print("[WARN] SHAP not available. Install with: pip install shap")


# ================================================================
# CONFIGURATION
# ================================================================
class Config:
    """Configuration for flood prediction model"""
    def __init__(self, data_path, output_dir):
        self.data_path = data_path
        self.output_dir = output_dir
        
        # Raster files (feature layers)
        self.raster_files = [
            'Elevation', 'Slope', 'Curvature', 'Aspect',
            'Rainfall', 'LULC', 'SPI', 'TWI',
            'Road_Dis', 'Water_dis', 'Drainage_density', 'Soil'
        ]
        
        # Target file (flood history)
        self.target_file = 'Flood_history'
        
        # Categorical features (use nearest-neighbor resampling)
        self.categorical = {'LULC', 'Soil'}
        
        # Model parameters
        self.fig_dpi = 180
        self.shap_bg_samples = 300
        self.shap_nsamples = 300
        self.tree_shap_test_sample = 2000
        self.random_state = 42
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)


# ================================================================
# DATA LOADING AND PREPROCESSING
# ================================================================
def read_and_align_raster(path, ref_shape, use_nearest=False):
    """Read and align raster to reference shape"""
    with rasterio.open(path) as src:
        nodata_val = src.nodata
        if src.shape != ref_shape:
            print(f"Resampling: {os.path.basename(path)} from {src.shape} to {ref_shape} "
                  f"({'nearest' if use_nearest else 'bilinear'})")
            data = src.read(
                out_shape=(1, ref_shape[0], ref_shape[1]),
                resampling=(Resampling.nearest if use_nearest else Resampling.bilinear)
            )[0]
        else:
            data = src.read(1)
    
    # Replace NoData with NaN, then flatten
    if nodata_val is not None:
        data = np.where(data == nodata_val, np.nan, data)
    return data.flatten()


def load_data(config):
    """Load and preprocess raster data"""
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)
    
    # Use first raster as reference for alignment
    ref_path = os.path.join(config.data_path, config.raster_files[0])
    with rasterio.open(ref_path) as ref:
        ref_meta = ref.meta.copy()
        ref_transform = ref.transform
        ref_crs = ref.crs
        ref_h, ref_w = ref.height, ref.width
    ref_shape = (ref_h, ref_w)
    
    print(f"Reference shape: {ref_shape}")
    
    # Load and stack features
    X_data = []
    for f in config.raster_files:
        print(f"Reading {f}")
        raster_path = os.path.join(config.data_path, f)
        X_data.append(read_and_align_raster(
            raster_path, 
            ref_shape, 
            use_nearest=(f in config.categorical)
        ))
    X = np.stack(X_data, axis=1)
    
    # Load target (flood history)
    print(f"Reading {config.target_file}")
    y = read_and_align_raster(
        os.path.join(config.data_path, config.target_file), 
        ref_shape, 
        use_nearest=True
    )
    
    # Clean NaNs
    print("\nCleaning data...")
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X_clean = X[mask]
    y_clean = y[mask]
    
    # Coerce to binary if needed
    if np.unique(y_clean).size > 2:
        print("[WARN] y has >2 distinct values; keeping as-is for multiclass.")
    else:
        y_clean = (y_clean > 0).astype(int)
    
    # Feature names
    feature_names = [os.path.splitext(f)[0] for f in config.raster_files]
    assert X_clean.shape[1] == len(feature_names), "Feature count mismatch."
    
    print(f"\nFinal dataset shape: {X_clean.shape}")
    print(f"Class distribution: {np.bincount(y_clean.astype(int))}")
    
    return X_clean, y_clean, feature_names, ref_meta


# ================================================================
# HELPER FUNCTIONS
# ================================================================
def to_scores(est, X):
    """Get prediction scores from estimator"""
    if hasattr(est, "predict_proba"):
        try: 
            return est.predict_proba(X)
        except Exception: 
            pass
    if hasattr(est, "decision_function"):
        return est.decision_function(X)
    return est.predict(X)


def auc_pr(y_true, scores):
    """Calculate AUC and PR AUC"""
    if scores is None: 
        return np.nan, np.nan
    
    y_true = np.asarray(y_true)
    s = np.asarray(scores)
    classes = np.unique(y_true)
    
    if s.ndim == 1:
        try: 
            auc = roc_auc_score(y_true, s)
        except Exception: 
            auc = np.nan
        try: 
            ap = average_precision_score(y_true, s)
        except Exception: 
            ap = np.nan
        return auc, ap
    
    if s.ndim == 2:
        if s.shape[1] == 2 and classes.size == 2:
            s1 = s[:, 1]
            return roc_auc_score(y_true, s1), average_precision_score(y_true, s1)
        y_bin = label_binarize(y_true, classes=classes)
        return (
            roc_auc_score(y_bin, s, multi_class="ovr", average="macro"),
            average_precision_score(y_bin, s, average="macro")
        )
    return np.nan, np.nan


def plot_roc_pr(curves, output_dir, fig_dpi):
    """Plot ROC and PR curves"""
    # ROC
    plt.figure(figsize=(8, 5))
    for name, (fpr, tpr, auc_score) in curves['roc'].items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_score:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/roc_curve.png", dpi=fig_dpi)
    plt.close()
    
    # PR
    plt.figure(figsize=(8, 5))
    for name, (prec, rec, ap) in curves['pr'].items():
        plt.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/pr_curve.png", dpi=fig_dpi)
    plt.close()


# ================================================================
# MODEL TRAINING AND EVALUATION
# ================================================================
def train_models(X_train, y_train, config):
    """Train RF, SVM, and optionally XGBoost models"""
    print("\n" + "="*60)
    print("TRAINING MODELS")
    print("="*60)
    
    is_binary = np.unique(y_train).size == 2
    
    # Random Forest
    print("Training Random Forest...")
    rf_params = dict(
        n_estimators=300, max_depth=20, max_features='sqrt',
        min_samples_split=5, min_samples_leaf=1, class_weight='balanced'
    )
    rf_model = RandomForestClassifier(random_state=config.random_state, **rf_params)
    rf_model.fit(X_train, y_train)
    
    # SVM
    print("Training SVM...")
    svm_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=1.0, gamma="scale",
                    probability=True, class_weight='balanced', 
                    random_state=config.random_state))
    ])
    svm_model.fit(X_train, y_train)
    
    # XGBoost (optional)
    xgb_model = None
    if _HAS_XGB:
        print("Training XGBoost...")
        if is_binary:
            pos = (y_train == 1).sum()
            neg = (y_train == 0).sum()
            spw = (neg / max(pos, 1.0)) if pos > 0 else 1.0
        else:
            spw = 1.0
        
        xgb_params = dict(
            colsample_bytree=0.7, learning_rate=0.01, max_depth=3,
            n_estimators=100, scale_pos_weight=spw, subsample=0.8,
            objective=('binary:logistic' if is_binary else 'multi:softprob'),
            eval_metric='logloss', base_score=0.5
        )
        xgb_model = XGBClassifier(random_state=config.random_state, **xgb_params)
        xgb_model.fit(X_train, y_train)
    
    return rf_model, svm_model, xgb_model, is_binary


def evaluate_models(models, X_test, y_test, is_binary, config):
    """Evaluate models and generate metrics"""
    print("\n" + "="*60)
    print("EVALUATING MODELS")
    print("="*60)
    
    avg = "binary" if is_binary else "macro"
    rows, curves = [], {"roc": {}, "pr": {}}
    
    for name, est in models.items():
        if est is None:
            continue
            
        scores = to_scores(est, X_test)
        
        if is_binary and isinstance(scores, np.ndarray) and scores.ndim == 2 and scores.shape[1] == 2:
            scores_1d = scores[:, 1]
        elif is_binary and isinstance(scores, np.ndarray) and scores.ndim == 1:
            scores_1d = scores
        else:
            scores_1d = None
        
        y_pred = est.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0, average=avg)
        rec = recall_score(y_test, y_pred, zero_division=0, average=avg)
        f1 = f1_score(y_test, y_pred, zero_division=0, average=avg)
        auc, ap = auc_pr(y_test, scores)
        
        cm = confusion_matrix(y_test, y_pred)
        tn = fp = fn = tp = np.nan
        if is_binary and cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        
        rows.append({
            "Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec,
            "F1": f1, "ROC AUC": auc, "PR AUC": ap, 
            "TN": tn, "FP": fp, "FN": fn, "TP": tp
        })
        
        if is_binary and scores_1d is not None:
            fpr, tpr, _ = roc_curve(y_test, scores_1d)
            prec_c, rec_c, _ = precision_recall_curve(y_test, scores_1d)
            curves["roc"][name] = (fpr, tpr, auc if not np.isnan(auc) else 0.0)
            curves["pr"][name] = (prec_c, rec_c, ap if not np.isnan(ap) else 0.0)
    
    results_df = pd.DataFrame(rows).sort_values(by=["ROC AUC", "F1"], ascending=False)
    
    # Format for display
    pretty = results_df.copy()
    for c in ["Accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC"]:
        pretty[c] = pretty[c].astype(float).round(3)
    
    print("\n=== Model Metrics ===")
    print(pretty.to_string(index=False))
    
    # Save results
    results_df.to_csv(f"{config.output_dir}/model_metrics.csv", index=False)
    
    if is_binary and curves["roc"]:
        plot_roc_pr(curves, config.output_dir, config.fig_dpi)
    
    return results_df


# ================================================================
# FEATURE IMPORTANCE
# ================================================================
def plot_feature_importance(model, feature_names, model_name, output_dir):
    """Plot feature importance for tree-based models"""
    if not hasattr(model, 'feature_importances_'):
        return
    
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1]
    imp_s = imp[order]
    feat_s = [feature_names[i] for i in order]
    
    plt.figure(figsize=(10, 6))
    plt.title(f"{model_name} — Feature Importance")
    plt.bar(range(len(imp_s)), imp_s, align='center')
    plt.xticks(range(len(imp_s)), feat_s, rotation=45, ha='right')
    plt.ylabel("Importance")
    plt.xlabel("Feature")
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f'{model_name.lower().replace(" ", "_")}_feature_importance.png')
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"{model_name} feature importance plot saved to: {plot_path}")
    
    # Save CSV
    pd.DataFrame({"feature": feat_s, "importance": imp_s}).to_csv(
        os.path.join(output_dir, f'{model_name.lower().replace(" ", "_")}_feature_importance.csv'),
        index=False
    )


def analyze_feature_importance(models, feature_names, config):
    """Analyze and plot feature importance for all models"""
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    # Random Forest
    if "Random Forest" in models and models["Random Forest"] is not None:
        plot_feature_importance(models["Random Forest"], feature_names, 
                              "Random Forest", config.output_dir)
    
    # XGBoost
    if "XGBoost" in models and models["XGBoost"] is not None:
        plot_feature_importance(models["XGBoost"], feature_names, 
                              "XGBoost", config.output_dir)


# ================================================================
# MAIN EXECUTION
# ================================================================
def main():
    parser = argparse.ArgumentParser(description='Flood Prediction using RF and XGBoost')
    parser.add_argument('--data-path', type=str, required=True,
                       help='Path to directory containing raster files')
    parser.add_argument('--output-dir', type=str, default='./flood_outputs',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    # Initialize configuration
    config = Config(args.data_path, args.output_dir)
    
    print("\n" + "="*60)
    print("FLOOD PREDICTION MODEL")
    print("="*60)
    print(f"Data path: {config.data_path}")
    print(f"Output directory: {config.output_dir}")
    print(f"XGBoost available: {_HAS_XGB}")
    print(f"SHAP available: {_HAS_SHAP}")
    
    # Load data
    X_clean, y_clean, feature_names, ref_meta = load_data(config)
    
    # Train/test split
    print("\nSplitting data...")
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_clean, y_clean, test_size=0.3, 
            random_state=config.random_state, stratify=y_clean
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X_clean, y_clean, test_size=0.3, random_state=config.random_state
        )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Train models
    rf_model, svm_model, xgb_model, is_binary = train_models(X_train, y_train, config)
    
    # Prepare models dictionary
    models = {
        "Random Forest": rf_model,
        "SVM": svm_model
    }
    if xgb_model is not None:
        models["XGBoost"] = xgb_model
    
    # Evaluate models
    results_df = evaluate_models(models, X_test, y_test, is_binary, config)
    
    # Feature importance analysis
    analyze_feature_importance(models, feature_names, config)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"Results saved to: {config.output_dir}")
    print("\nGenerated files:")
    print("  - model_metrics.csv")
    print("  - roc_curve.png (if binary classification)")
    print("  - pr_curve.png (if binary classification)")
    print("  - *_feature_importance.png")
    print("  - *_feature_importance.csv")


if __name__ == "__main__":
    main()
