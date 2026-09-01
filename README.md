# 🛡️ PayGuard AI

### AI-Powered Payment Fraud Detection & Explainable Risk Scoring

PayGuard AI is an end-to-end machine learning system designed to detect potentially fraudulent payment transactions and convert model predictions into an interpretable risk assessment.

The system uses **XGBoost** for fraud classification, handles severe class imbalance, exposes predictions through a **Flask REST API**, and uses **SHAP** to explain the factors influencing individual predictions. An interactive **Streamlit dashboard** provides a user-facing interface for transaction analysis and fraud analytics.

---

## 🚀 Key Features

* 🤖 **XGBoost Fraud Detection**
* 📊 Fraud probability prediction
* 🛡️ Risk score from 0–100
* 🚦 LOW / MEDIUM / HIGH risk classification
* ⚖️ Class-imbalance handling using `scale_pos_weight`
* 🧠 SHAP-based explainable AI
* 🔌 Flask REST API
* 📈 Interactive Streamlit dashboard
* 📊 Fraud analytics and visualizations
* 💾 Persistent ML model using Joblib

---

## 🏗️ System Architecture

```text
                    ┌──────────────────────┐
                    │   Transaction Data   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Data Preprocessing   │
                    │ & Feature Scaling    │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   XGBoost Classifier │
                    └──────────┬───────────┘
                               │
                     ┌─────────┴─────────┐
                     │                   │
                     ▼                   ▼
             Fraud Probability       SHAP
                     │              Explanation
                     ▼                   │
               Risk Engine               │
                     │                   │
                     └─────────┬─────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │     Flask REST API   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Streamlit Dashboard  │
                    └──────────────────────┘
```

---

## 🧠 Machine Learning Pipeline

```text
Raw Transaction Data
        ↓
Train / Test Split
        ↓
Feature Scaling
        ↓
Class Imbalance Handling
        ↓
XGBoost Training
        ↓
Probability Prediction
        ↓
Risk Scoring
        ↓
SHAP Explainability
        ↓
REST API
        ↓
Interactive Dashboard
```

---

## 📊 Dataset

PayGuard AI uses the **Credit Card Fraud Detection** dataset containing anonymized transaction features.

Dataset characteristics:

* **284,807 transactions**
* **30 input features**
* Highly imbalanced binary classification problem
* `Class = 0` → Legitimate transaction
* `Class = 1` → Fraudulent transaction

The dataset contains anonymized `V1–V28` features along with `Time` and `Amount`.

> The original dataset is not included in this repository because of its size. Download it separately and place `creditcard.csv` inside the `data/` directory.

---

## 🤖 Machine Learning Model

The primary classifier is **XGBoost**, selected because it performs well on structured/tabular data and supports probability-based classification.

### Class Imbalance

Fraud represents a very small fraction of the transactions, making this a highly imbalanced classification problem.

Instead of relying on accuracy alone, the model uses XGBoost's:

```python
scale_pos_weight
```

to give greater importance to the minority fraud class during training.

---

## 📈 Model Evaluation

PayGuard AI evaluates the model using metrics appropriate for an imbalanced fraud-detection problem:

* Precision
* Recall
* F1-score
* ROC-AUC
* PR-AUC
* Confusion Matrix

**PR-AUC is especially important** because it focuses on performance for the minority fraud class.

> Model metrics shown here should be updated with the final training results generated locally.

---

## 🧠 Explainable AI with SHAP

Fraud detection models can be difficult to interpret.

PayGuard AI uses **SHAP (SHapley Additive exPlanations)** to identify which features contributed most strongly to a prediction.

Example output:

```text
Fraud Probability: 91.2%

Risk Level: HIGH

Top Contributing Features:
├── V14
├── V10
├── V12
├── V17
└── Amount
```

This allows the system to provide more context than a simple:

```text
Fraud = YES
```

The `V1–V28` variables are anonymized by the dataset, so the project does not assign fabricated business meanings to them.

---

## 🛡️ Risk Scoring

The predicted fraud probability is converted into a simple risk score:

```text
0 ─────────────────────────────── 100
│          │           │
LOW       MEDIUM       HIGH
```

Current risk policy:

| Risk Score | Risk Level | Recommendation |
| ---------: | ---------- | -------------- |
|       0–30 | 🟢 LOW     | ALLOW          |
|      31–70 | 🟡 MEDIUM  | REVIEW         |
|     71–100 | 🔴 HIGH    | BLOCK / REVIEW |

The risk engine is designed as a decision-support layer on top of the ML probability rather than treating the model output as an automatic financial decision.

---

## 🔌 REST API

PayGuard AI exposes the trained model through Flask.

### Health Check

```http
GET /api/health
```

### Fraud Prediction

```http
POST /api/predict
```

Example request:

```json
{
  "features": [
    1000,
    -1.359807,
    -0.072781,
    2.536347,
    1.378155,
    -0.338321,
    0.462388,
    0.239599,
    0.098698,
    0.363787,
    0.090794,
    -0.551600,
    -0.617801,
    -0.991390,
    -0.311169,
    1.468177,
    -0.470400,
    0.207971,
    0.025791,
    0.403993,
    0.251412,
    -0.018307,
    0.277838,
    -0.110474,
    0.066928,
    0.128539,
    -0.189115,
    0.133558,
    -0.021053,
    149.62
  ]
}
```

Example response:

```json
{
  "success": true,
  "result": {
    "fraud_probability": 0.01,
    "risk_score": 0.01,
    "risk_level": "LOW",
    "recommendation": "ALLOW"
  }
}
```

---

## 💻 Dashboard

The Streamlit dashboard provides:

* Transaction analysis
* Fraud probability
* Risk score
* Risk classification
* Fraud analytics
* Transaction distribution
* Transaction amount distribution
* SHAP-based prediction explanations

### Dashboard Flow

```text
Enter Transaction
        ↓
Send Request to Flask API
        ↓
XGBoost Prediction
        ↓
Calculate Risk
        ↓
Generate Explanation
        ↓
Display Result
```

---

## 🛠️ Tech Stack

### Machine Learning

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* SHAP

### Backend

* Flask
* Flask-CORS

### Frontend

* Streamlit

### Model Persistence

* Joblib

### Development

* Git
* GitHub
* VS Code

---

## 📁 Project Structure

```text
PayGuard-AI/
│
├── backend/
│   ├── app.py
│   └── utils/
│       └── predictor.py
│
├── data/
│   └── creditcard.csv
│
├── frontend/
│   └── dashboard.py
│
├── ml/
│   ├── models/
│   │   ├── fraud_model.pkl
│   │   └── scaler.pkl
│   │
│   ├── notebooks/
│   │   └── 01_fraud_detection.ipynb
│   │
│   └── src/
│       ├── train.py
│       ├── predict.py
│       ├── preprocess.py
│       └── explain.py
│
├── screenshots/
│   └── shap_summary.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd PayGuard-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the dataset

Download the Credit Card Fraud Detection dataset and place:

```text
creditcard.csv
```

inside:

```text
data/
```

### 6. Train the model

```bash
python ml/src/train.py
```

This generates:

```text
ml/models/fraud_model.pkl
ml/models/scaler.pkl
```

### 7. Start the Flask API

```bash
python backend/app.py
```

The API will run on:

```text
http://127.0.0.1:5000
```

### 8. Start the dashboard

Open another terminal:

```bash
venv\Scripts\activate
streamlit run frontend/dashboard.py
```

The Streamlit dashboard will open in your browser.

---

## 🔬 Explainability Analysis

To generate the SHAP summary visualization:

```bash
python ml/src/explain.py
```

The resulting visualization is saved under:

```text
screenshots/shap_summary.png
```

---

## 📸 Screenshots

### Fraud Detection Dashboard

Add your dashboard screenshot here:

```text
screenshots/dashboard.png
```

### SHAP Feature Importance

Add the generated SHAP visualization here:

```text
screenshots/shap_summary.png
```

---

## 🔮 Future Improvements

Potential production-oriented extensions include:

* Real-time transaction streaming
* Model monitoring
* Data drift detection
* Automated model retraining
* Threshold optimization based on business costs
* Behavioral transaction features
* Device and session intelligence
* Database integration
* Authentication and authorization
* Cloud deployment
* Model versioning
* Production monitoring and logging

---

## ⚠️ Disclaimer

PayGuard AI is a portfolio and educational implementation built using a public anonymized dataset.

It is not intended to make real-world financial decisions or replace production fraud-risk systems.

---

## 👩‍💻 Author

**Maithili Pandey**

Computer Engineering Student | AI/ML | Full-Stack Development

---

⭐ If you found this project interesting, consider giving the repository a star!
