import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt


# ==========================================
# PATHS
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "creditcard.csv"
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
# LOAD DATA + MODEL
# ==========================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop("Class", axis=1)


print("Loading model...")

model = joblib.load(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)


# ==========================================
# SCALE FEATURES
# ==========================================

X_scaled = X.copy()

X_scaled[["Time", "Amount"]] = scaler.transform(
    X_scaled[["Time", "Amount"]]
)


# ==========================================
# SAMPLE DATA
# ==========================================

# SHAP doesn't need all 284k transactions
sample = X_scaled.sample(
    n=2000,
    random_state=42
)


# ==========================================
# CREATE SHAP EXPLAINER
# ==========================================

print("Creating SHAP explainer...")

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(sample)


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

print("Creating feature importance plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    sample,
    show=False
)

plt.tight_layout()


os.makedirs(
    os.path.join(BASE_DIR, "screenshots"),
    exist_ok=True
)


plt.savefig(
    os.path.join(
        BASE_DIR,
        "screenshots",
        "shap_summary.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nSHAP analysis complete!")

print(
    "Saved: screenshots/shap_summary.png"
)