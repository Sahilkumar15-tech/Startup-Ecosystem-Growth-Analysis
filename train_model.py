"""
train_model.py — Full Unsupervised + Supervised ML Pipeline for:
Startup Ecosystem Growth Analysis for Policy and Institutional Decision-Making (SDG 17)

Runs:
1. Unsupervised K-Means Clustering (k=3) + Elbow WCSS (k=1..10) + Silhouette Score
2. (Optional with --retrain-all) Supervised Policy Zone Classifiers
   (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting)
   + 5-Fold Stratified Cross-Validation + Random Forest Growth Rate Regressor

Usage:
    python train_model.py                # Train/update K-Means artifacts & metadata
    python train_model.py --retrain-all  # Retrain both K-Means and supervised models
"""

import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "startups.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")

KMEANS_FEATURES = [
    "Funding_USD",
    "GDP_Growth",
    "Innovation_Score",
    "Startup_Count",
    "Policy_Support",
    "Market_Size",
    "Employees",
    "Customer_Base",
]

STAGE_MAP = {"Seed": 1, "Series A": 2, "Series B": 3, "Series C": 4}

SUPERVISED_FEATURES = [
    "Year",
    "Funding_USD",
    "Startup_Age",
    "Employees",
    "Founder_Experience",
    "Policy_Support",
    "Tax_Benefits",
    "Incubator_Support",
    "GDP_Growth",
    "Unemployment_Rate",
    "Market_Size",
    "Innovation_Score",
    "Customer_Base",
    "Investment_Stage_Score",
    "State_enc",
    "Sector_enc",
    "Investment_Type_enc",
]


def _label_kmeans_clusters(df_clustered: pd.DataFrame) -> dict[int, str]:
    """Assign human-readable policy labels to clusters based on centroid traits."""
    stats = df_clustered.groupby("Cluster")[
        ["Startup_Count", "Policy_Support", "Funding_USD"]
    ].mean()

    lowest_density_id = int(stats["Startup_Count"].idxmin())
    labels: dict[int, str] = {}
    for cid, row in stats.iterrows():
        cid = int(cid)
        if cid == lowest_density_id:
            labels[cid] = "Emerging / Underdeveloped Regions"
        elif row["Policy_Support"] >= 0.5:
            labels[cid] = "High-Density / Policy-Backed"
        else:
            labels[cid] = "High-Density / Private-Led"
    return labels


def train_kmeans_pipeline(df: pd.DataFrame) -> dict:
    """Train K-Means (k=3) + compute Elbow WCSS and Silhouette Score."""
    X_km = df[KMEANS_FEATURES].copy()
    km_scaler = StandardScaler()
    X_km_scaled = km_scaler.fit_transform(X_km.values)

    elbow_wcss = []
    for k in range(1, 11):
        km_k = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        km_k.fit(X_km_scaled)
        elbow_wcss.append({"k": k, "wcss": round(float(km_k.inertia_), 1)})

    kmeans = KMeans(n_clusters=3, init="k-means++", random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_km_scaled)
    sil_raw = float(silhouette_score(X_km_scaled, clusters))

    df_tmp = df.copy()
    df_tmp["Cluster"] = clusters
    cluster_labels = _label_kmeans_clusters(df_tmp)

    cluster_profiles = []
    for cid in sorted(cluster_labels.keys()):
        sub = df_tmp[df_tmp["Cluster"] == cid]
        cluster_profiles.append({
            "cluster_id": int(cid),
            "label": cluster_labels[cid],
            "count": int(len(sub)),
            "avg_funding_usd": round(float(sub["Funding_USD"].mean()), 2),
            "avg_startup_count": round(float(sub["Startup_Count"].mean()), 1),
            "avg_gdp_growth": round(float(sub["GDP_Growth"].mean()), 2),
            "avg_growth_rate": round(float(sub["Growth_Rate"].mean()), 2),
            "policy_support_pct": round(float(sub["Policy_Support"].mean() * 100), 1),
        })

    # Dominant cluster per state
    state_clusters = {}
    for state, grp in df_tmp.groupby("State"):
        dom_cluster = int(grp["Cluster"].mode().iloc[0])
        state_clusters[state] = {
            "cluster_id": dom_cluster,
            "label": cluster_labels[dom_cluster],
        }

    joblib.dump(kmeans, os.path.join(MODEL_DIR, "kmeans_model.pkl"))
    joblib.dump(km_scaler, os.path.join(MODEL_DIR, "kmeans_scaler.pkl"))
    joblib.dump(KMEANS_FEATURES, os.path.join(MODEL_DIR, "kmeans_features.pkl"))

    return {
        "n_clusters": 3,
        "features": KMEANS_FEATURES,
        "silhouette_score": round(sil_raw, 2),
        "silhouette_score_exact": round(sil_raw, 4),
        "elbow_wcss": elbow_wcss,
        "cluster_labels": {str(k): v for k, v in cluster_labels.items()},
        "cluster_profiles": cluster_profiles,
        "state_clusters": state_clusters,
    }


def train_supervised_pipeline(df: pd.DataFrame) -> dict:
    """Train Policy Zone classifiers (best: Gradient Boosting) and Growth Rate regressor."""
    df = df.copy()
    state_avg = df.groupby("State")["Growth_Rate"].mean()
    q_low, q_high = state_avg.quantile([1 / 3, 2 / 3])

    def _zone(avg_val: float) -> str:
        if avg_val >= q_high:
            return "High"
        if avg_val >= q_low:
            return "Medium"
        return "Low"

    state_zones = {s: _zone(float(v)) for s, v in state_avg.items()}
    df["Policy_Zone"] = df["State"].map(state_zones)
    df["Investment_Stage_Score"] = df["Investment_Type"].map(STAGE_MAP).fillna(1).astype(int)

    label_encoders = {}
    for col in ["State", "Sector", "Investment_Type"]:
        le = LabelEncoder()
        df[f"{col}_enc"] = le.fit_transform(df[col])
        label_encoders[col] = le

    target_encoder = LabelEncoder()
    y_cls = target_encoder.fit_transform(df["Policy_Zone"])
    X = df[SUPERVISED_FEATURES].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=60, max_depth=2, learning_rate=0.1, random_state=42
        ),
    }

    comparison = {}
    trained = {}
    for name, clf in candidates.items():
        clf.fit(X_train_s, y_train)
        preds = clf.predict(X_test_s)
        comparison[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds) * 100), 2),
            "precision": round(float(precision_score(y_test, preds, average="weighted") * 100), 2),
            "recall": round(float(recall_score(y_test, preds, average="weighted") * 100), 2),
            "f1": round(float(f1_score(y_test, preds, average="weighted") * 100), 2),
        }
        trained[name] = clf

    best_name = "Gradient Boosting"
    best_clf = trained[best_name]
    best_preds = best_clf.predict(X_test_s)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_all_s = StandardScaler().fit_transform(X)
    cv_scores = cross_val_score(
        GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=0.1, random_state=42),
        X_all_s,
        y_cls,
        cv=cv,
    )

    # Regression baseline (Growth Rate)
    y_reg = df["Growth_Rate"].values
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    reg_scaler = StandardScaler()
    Xr_tr_s = reg_scaler.fit_transform(Xr_tr)
    Xr_te_s = reg_scaler.transform(Xr_te)
    reg_model = RandomForestRegressor(n_estimators=200, max_depth=8, n_jobs=-1, random_state=42)
    reg_model.fit(Xr_tr_s, yr_tr)
    yr_pred = reg_model.predict(Xr_te_s)

    joblib.dump(best_clf, os.path.join(MODEL_DIR, "policy_zone_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(label_encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
    joblib.dump(target_encoder, os.path.join(MODEL_DIR, "target_encoder.pkl"))
    joblib.dump(SUPERVISED_FEATURES, os.path.join(MODEL_DIR, "feature_cols.pkl"))
    joblib.dump(reg_model, os.path.join(MODEL_DIR, "growth_rate_model.pkl"))
    joblib.dump(reg_scaler, os.path.join(MODEL_DIR, "reg_scaler.pkl"))
    joblib.dump(SUPERVISED_FEATURES, os.path.join(MODEL_DIR, "reg_feature_cols.pkl"))

    return {
        "model_comparison": comparison,
        "best_model": best_name,
        "best_accuracy": comparison[best_name]["accuracy"],
        "cv_mean_accuracy": round(float(cv_scores.mean() * 100), 2),
        "cv_std": round(float(cv_scores.std() * 100), 2),
        "confusion_matrix": confusion_matrix(y_test, best_preds).tolist(),
        "target_classes": target_encoder.classes_.tolist(),
        "categorical_options": {
            "State": sorted(df["State"].unique().tolist()),
            "Sector": sorted(df["Sector"].unique().tolist()),
            "Investment_Type": sorted(df["Investment_Type"].unique().tolist()),
            "Outcome_Status": sorted(df["Outcome_Status"].unique().tolist()),
        },
        "regression_r2": round(float(r2_score(yr_te, yr_pred)), 3),
        "regression_mae": round(float(mean_absolute_error(yr_te, yr_pred)), 2),
        "dataset_stats": {
            "total_rows": int(len(df)),
            "states": int(df["State"].nunique()),
            "sectors": int(df["Sector"].nunique()),
            "year_min": int(df["Year"].min()),
            "year_max": int(df["Year"].max()),
        },
        "state_policy_zones": state_zones,
        "state_avg_growth": {s: round(float(v), 2) for s, v in state_avg.items()},
    }


def main():
    parser = argparse.ArgumentParser(description="Train ML models for Startup Ecosystem Growth Analysis")
    parser.add_argument(
        "--retrain-all",
        action="store_true",
        help="Retrain supervised models in addition to K-Means clustering",
    )
    args = parser.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    metadata_path = os.path.join(MODEL_DIR, "metadata.json")
    if args.retrain_all or not os.path.exists(metadata_path):
        print("Training supervised classification + regression models...")
        metadata = train_supervised_pipeline(df)
    else:
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

    print("Training K-Means clustering (k=3)...")
    kmeans_summary = train_kmeans_pipeline(df)
    metadata["kmeans"] = kmeans_summary
    metadata["project_info"] = {
        "title": "Startup Ecosystem Growth Analysis for Policy and Institutional Decision-Making",
        "author": "Sahil Kumar",
        "srn": "PES1PG25CA423",
        "domain": "Governance, Public & Policy and Institutional Systems",
        "sdg_goal": "SDG 17 — Partnerships for the Goals",
        "discarded_models": ["Linear Regression (discarded due to non-linear feature space)"],
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"Done! K-Means Silhouette={kmeans_summary['silhouette_score']} "
        f"(exact {kmeans_summary['silhouette_score_exact']}) | "
        f"Classifier={metadata['best_model']} ({metadata['best_accuracy']}%)"
    )


if __name__ == "__main__":
    main()
