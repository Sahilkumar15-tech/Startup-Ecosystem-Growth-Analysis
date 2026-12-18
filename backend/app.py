"""
app.py — Flask REST API serving the trained Policy Zone classifier
and Growth Rate regressor for the Startup Ecosystem Growth Analysis tool.

Run with:  python3 app.py
Serves on: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_from_directory
import joblib
import json
import numpy as np
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "startups.csv")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")

# ── LOAD MODEL ARTIFACTS ONCE AT STARTUP ─────────────────────────────────
print("Loading model artifacts...")
clf_model = joblib.load(os.path.join(MODEL_DIR, "policy_zone_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
target_encoder = joblib.load(os.path.join(MODEL_DIR, "target_encoder.pkl"))
feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))

reg_model = joblib.load(os.path.join(MODEL_DIR, "growth_rate_model.pkl"))
reg_scaler = joblib.load(os.path.join(MODEL_DIR, "reg_scaler.pkl"))
reg_feature_cols = joblib.load(os.path.join(MODEL_DIR, "reg_feature_cols.pkl"))

with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
    metadata = json.load(f)

dashboard_df = pd.read_csv(DATA_PATH)

print(f"Model loaded: {metadata['best_model']} ({metadata['best_accuracy']}% test accuracy)")

STAGE_MAP = {"Seed": 1, "Series A": 2, "Series B": 3, "Series C": 4}

# Reasonable defaults for fields the simple frontend form doesn't ask about,
# pinned to dataset medians so predictions stay realistic.
DEFAULTS = {
    "Year": 2023, "Startup_Age": 3, "Employees": 25, "Founder_Experience": 5,
    "Policy_Support": 1, "Tax_Benefits": 1, "Incubator_Support": 1,
    "GDP_Growth": 6.5, "Unemployment_Rate": 5.0, "Market_Size": 500000000,
    "Innovation_Score": 70, "Customer_Base": 1000,
}


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.route("/")
def serve_frontend():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:path>")
def serve_static(path):
    return send_from_directory(FRONTEND_DIR, path)


@app.route("/api/metadata", methods=["GET"])
def get_metadata():
    """Returns dropdown options, model comparison stats, dataset stats."""
    return jsonify(metadata)


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return "", 204

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON payload"}), 400

    state = data.get("state")
    sector = data.get("sector")
    investment_type = data.get("investment_type")
    funding_usd = data.get("funding_usd")

    if not all([state, sector, investment_type, funding_usd is not None]):
        return jsonify({"error": "Missing required fields: state, sector, investment_type, funding_usd"}), 400

    try:
        funding_usd = float(funding_usd)
    except (TypeError, ValueError):
        return jsonify({"error": "funding_usd must be numeric"}), 400

    if funding_usd <= 0:
        return jsonify({"error": "funding_usd must be greater than 0"}), 400

    if state not in label_encoders["State"].classes_:
        return jsonify({"error": f"Unknown state: {state}"}), 400
    if sector not in label_encoders["Sector"].classes_:
        return jsonify({"error": f"Unknown sector: {sector}"}), 400
    if investment_type not in label_encoders["Investment_Type"].classes_:
        return jsonify({"error": f"Unknown investment type: {investment_type}"}), 400

    # Build feature row matching the exact training feature order
    row = {**DEFAULTS, "Funding_USD": funding_usd}
    row["Investment_Stage_Score"] = STAGE_MAP.get(investment_type, 1)
    row["State_enc"] = label_encoders["State"].transform([state])[0]
    row["Sector_enc"] = label_encoders["Sector"].transform([sector])[0]
    row["Investment_Type_enc"] = label_encoders["Investment_Type"].transform([investment_type])[0]

    X = np.array([[row[c] for c in feature_cols]])
    X_scaled = scaler.transform(X)

    pred_class = clf_model.predict(X_scaled)[0]
    pred_proba = clf_model.predict_proba(X_scaled)[0]
    zone = target_encoder.inverse_transform([pred_class])[0]
    confidence = float(max(pred_proba))

    proba_dict = {
        target_encoder.inverse_transform([i])[0]: round(float(p) * 100, 1)
        for i, p in enumerate(pred_proba)
    }

    # Regression prediction for growth rate (reported with honest low-confidence framing)
    Xr = np.array([[row[c] for c in reg_feature_cols]])
    Xr_scaled = reg_scaler.transform(Xr)
    growth_pred = float(reg_model.predict(Xr_scaled)[0])

    # Risk + trend + action heuristics, derived transparently from zone + confidence
    risk_map = {"High": "Low", "Medium": "Medium", "Low": "High"}
    trend_map = {"High": "Increasing", "Medium": "Stable", "Low": "Declining"}
    action_map = {
        "High": "Continue Strategic Investment + Incubation Support",
        "Medium": "Startup Awareness Program + Tax Benefits + Mentorship",
        "Low": "Incubation Setup + Funding Scheme + Infrastructure Grant",
    }

    return jsonify({
        "policy_zone": zone,
        "confidence": round(confidence * 100, 1),
        "probabilities": proba_dict,
        "predicted_growth_rate": round(growth_pred, 2),
        "funding_trend": trend_map[zone],
        "risk_level": risk_map[zone],
        "recommended_action": action_map[zone],
        "model_used": metadata["best_model"],
        "model_accuracy": metadata["best_accuracy"],
        "input_echo": {
            "state": state, "sector": sector,
            "investment_type": investment_type, "funding_usd": funding_usd
        }
    })


@app.route("/api/dashboard-data", methods=["GET"])
def dashboard_data():
    """Aggregated stats for the dashboard charts, computed from real CSV data."""
    df = dashboard_df

    state_funding = df.groupby("State")["Funding_USD"].sum().sort_values(ascending=False).head(8)
    sector_counts = df["Sector"].value_counts()
    year_counts = df.groupby("Year").size().sort_index()
    outcome_counts = df["Outcome_Status"].value_counts()

    top_states = []
    for state, funding in state_funding.items():
        top_states.append({
            "state": state,
            "funding_usd": int(funding),
            "policy_zone": metadata["state_policy_zones"].get(state, "Unknown"),
            "avg_growth": metadata["state_avg_growth"].get(state, 0),
        })

    return jsonify({
        "top_states_by_funding": top_states,
        "sector_distribution": sector_counts.to_dict(),
        "year_wise_count": {str(k): int(v) for k, v in year_counts.to_dict().items()},
        "outcome_distribution": outcome_counts.to_dict(),
        "all_state_zones": metadata["state_policy_zones"],
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": metadata["best_model"], "accuracy": metadata["best_accuracy"]})


if __name__ == "__main__":
    print("\n🚀 Starting server at http://localhost:5000")
    print(f"   Model: {metadata['best_model']} | Test Accuracy: {metadata['best_accuracy']}%")
    app.run(host="0.0.0.0", port=5000, debug=False)
