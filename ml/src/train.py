import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATA
# ==========================================

DATA_PATH = "data/creditcard.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop("Class", axis=1)
y = df["Class"]


print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)


# ==========================================
# 3. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()


X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)


X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)


# ==========================================
# 5. HANDLE CLASS IMBALANCE
# ==========================================

fraud_count = y_train.sum()

normal_count = len(y_train) - fraud_count

scale_pos_weight = normal_count / fraud_count


print("\nNormal transactions:", normal_count)
print("Fraud transactions:", fraud_count)
print("Scale positive weight:", scale_pos_weight)


# ==========================================
# 6. CREATE XGBOOST MODEL
# ==========================================

model = XGBClassifier(

    n_estimators=300,

    max_depth=6,

    learning_rate=0.05,

    subsample=0.8,

    colsample_bytree=0.8,

    objective="binary:logistic",

    eval_metric="aucpr",

    scale_pos_weight=scale_pos_weight,

    random_state=42,

    n_jobs=-1
)


# ==========================================
# 7. TRAIN
# ==========================================

print("\nTraining XGBoost model...")

model.fit(
    X_train,
    y_train
)

print("Training complete!")


# ==========================================
# 8. PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

y_probability = model.predict_proba(
    X_test
)[:, 1]


# ==========================================
# 9. EVALUATION
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred
    )
)


print("\n========== CONFUSION MATRIX ==========")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ROC-AUC

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


# PR-AUC

pr_auc = average_precision_score(
    y_test,
    y_probability
)


print("\n========== MODEL METRICS ==========")

print("ROC-AUC:", roc_auc)

print("PR-AUC:", pr_auc)


# ==========================================
# 10. SAVE MODEL
# ==========================================

os.makedirs(
    "ml/models",
    exist_ok=True
)


joblib.dump(
    model,
    "ml/models/fraud_model.pkl"
)


joblib.dump(
    scaler,
    "ml/models/scaler.pkl"
)


print("\n================================")
print("MODEL SAVED SUCCESSFULLY!")
print("================================")