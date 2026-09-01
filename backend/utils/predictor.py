import os
import joblib
import numpy as np
import shap


# ==========================================
# PATHS
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "ml",
    "models",
    "fraud_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "ml",
    "models",
    "scaler.pkl"
)


# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)


# ==========================================
# SHAP EXPLAINER
# ==========================================

explainer = shap.TreeExplainer(model)


# ==========================================
# RISK ENGINE
# ==========================================

def calculate_risk(probability):

    score = round(
        float(probability) * 100,
        2
    )

    if score < 30:

        level = "LOW"

        recommendation = "ALLOW"

    elif score < 70:

        level = "MEDIUM"

        recommendation = "REVIEW"

    else:

        level = "HIGH"

        recommendation = "BLOCK / REVIEW"

    return score, level, recommendation


# ==========================================
# PREDICTION
# ==========================================

def predict_transaction(features):

    original_features = np.array(
        features,
        dtype=float
    ).reshape(1, -1)


    # Copy for scaling
    processed_features = original_features.copy()


    # Scale Time and Amount
    processed_features[:, [0, 29]] = scaler.transform(
        processed_features[:, [0, 29]]
    )


    # ======================================
    # MODEL PREDICTION
    # ======================================

    probability = model.predict_proba(
        processed_features
    )[0][1]


    # ======================================
    # RISK SCORE
    # ======================================

    score, level, recommendation = calculate_risk(
        probability
    )


    # ======================================
    # SHAP EXPLANATION
    # ======================================

    shap_values = explainer.shap_values(
        processed_features
    )

    values = shap_values[0]


    feature_names = [
        "Time",
        "V1", "V2", "V3", "V4", "V5",
        "V6", "V7", "V8", "V9", "V10",
        "V11", "V12", "V13", "V14", "V15",
        "V16", "V17", "V18", "V19", "V20",
        "V21", "V22", "V23", "V24", "V25",
        "V26", "V27", "V28",
        "Amount"
    ]


    # Find strongest contributing features
    feature_importance = []

    for name, value in zip(
        feature_names,
        values
    ):

        feature_importance.append({
            "feature": name,
            "impact": round(
                float(value),
                5
            ),
            "direction":
                "increases_fraud_risk"
                if value > 0
                else "decreases_fraud_risk"
        })


    feature_importance.sort(
        key=lambda x: abs(x["impact"]),
        reverse=True
    )


    top_features = feature_importance[:5]


    return {

        "fraud_probability": round(
            float(probability) * 100,
            2
        ),

        "risk_score": score,

        "risk_level": level,

        "recommendation": recommendation,

        "top_factors": top_features

    }