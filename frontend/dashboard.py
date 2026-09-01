import os
import sys
import pandas as pd
import streamlit as st
import requests
import joblib
import matplotlib.pyplot as plt


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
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


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PayGuard AI",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
    }

    .subtitle {
        font-size: 18px;
        opacity: 0.75;
    }

    .risk-high {
        padding: 20px;
        border-radius: 10px;
        font-size: 25px;
        font-weight: bold;
        text-align: center;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🛡️ PayGuard AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Payment Fraud Detection & Risk Scoring'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "An explainable machine-learning system for detecting "
    "potentially fraudulent payment transactions."
)

st.divider()


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    return pd.read_csv(DATA_PATH)


df = load_data()


# ============================================================
# DASHBOARD METRICS
# ============================================================

total_transactions = len(df)

fraud_transactions = int(
    df["Class"].sum()
)

legitimate_transactions = (
    total_transactions - fraud_transactions
)

fraud_rate = (
    fraud_transactions /
    total_transactions
) * 100


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )


with col2:

    st.metric(
        "Fraud Transactions",
        f"{fraud_transactions:,}"
    )


with col3:

    st.metric(
        "Legitimate Transactions",
        f"{legitimate_transactions:,}"
    )


with col4:

    st.metric(
        "Fraud Rate",
        f"{fraud_rate:.2f}%"
    )


st.divider()


# ============================================================
# ANALYTICS
# ============================================================

st.subheader("📊 Fraud Analytics")


col1, col2 = st.columns(2)


with col1:

    st.markdown("#### Transaction Distribution")

    distribution = pd.DataFrame(
        {
            "Type": [
                "Legitimate",
                "Fraud"
            ],
            "Count": [
                legitimate_transactions,
                fraud_transactions
            ]
        }
    )

    st.bar_chart(
        distribution.set_index("Type")
    )


with col2:

    st.markdown("#### Transaction Amount Distribution")

    fig, ax = plt.subplots()

    ax.hist(
        df["Amount"],
        bins=50
    )

    ax.set_xlabel(
        "Transaction Amount"
    )

    ax.set_ylabel(
        "Frequency"
    )

    st.pyplot(fig)


st.divider()


# ============================================================
# TRANSACTION ANALYZER
# ============================================================

st.subheader("🔍 Transaction Analyzer")

st.info(
    "Enter transaction features below. "
    "The trained XGBoost model will estimate fraud probability."
)


col1, col2 = st.columns(2)


with col1:

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=149.62,
        step=10.0
    )


with col2:

    transaction_time = st.number_input(
        "Transaction Time",
        min_value=0.0,
        value=1000.0,
        step=100.0
    )


st.markdown(
    "#### Anonymized Transaction Features"
)

st.caption(
    "V1–V28 are anonymized features provided by the "
    "public fraud-detection dataset."
)


features = [
    transaction_time
]


cols = st.columns(4)


for i in range(28):

    with cols[i % 4]:

        value = st.number_input(
            f"V{i + 1}",
            value=0.0,
            format="%.6f",
            key=f"v_{i}"
        )

        features.append(value)


features.append(amount)


# ============================================================
# PREDICTION
# ============================================================

if st.button(
    "🚀 ANALYZE TRANSACTION",
    use_container_width=True
):

    try:

        response = requests.post(

            "http://127.0.0.1:5000/api/predict",

            json={
                "features": features
            },

            timeout=10
        )


        if response.status_code == 200:

            result = response.json()["result"]


            st.divider()

            st.subheader(
                "🎯 Risk Assessment"
            )


            col1, col2, col3 = st.columns(3)


            with col1:

                st.metric(
                    "Fraud Probability",
                    f"{result['fraud_probability']}%"
                )


            with col2:

                st.metric(
                    "Risk Score",
                    f"{result['risk_score']}/100"
                )


            with col3:

                st.metric(
                    "Risk Level",
                    result["risk_level"]
                )


            # ==========================================
            # RISK MESSAGE
            # ==========================================

            if result["risk_level"] == "HIGH":

                st.error(
                    f"🚨 HIGH RISK — "
                    f"{result['recommendation']}"
                )

            elif result["risk_level"] == "MEDIUM":

                st.warning(
                    f"⚠️ MEDIUM RISK — "
                    f"{result['recommendation']}"
                )

            else:

                st.success(
                    f"✅ LOW RISK — "
                    f"{result['recommendation']}"
                )


            # ==========================================
            # PROBABILITY BAR
            # ==========================================

            st.markdown(
                "#### Fraud Probability"
            )

            st.progress(
                min(
                    int(result["fraud_probability"]),
                    100
                )
            )


            # ==========================================
            # EXPLANATION
            # ==========================================

            st.subheader(
                "🧠 Explainable AI"
            )

            st.caption(
                "Top features influencing the model's prediction"
            )


            for factor in result["top_factors"]:

                feature = factor["feature"]

                impact = factor["impact"]

                direction = factor["direction"]


                if direction == "increases_fraud_risk":

                    st.error(
                        f"🔴 **{feature}** — "
                        f"Increases fraud risk "
                        f"(impact: {impact})"
                    )

                else:

                    st.success(
                        f"🟢 **{feature}** — "
                        f"Decreases fraud risk "
                        f"(impact: {impact})"
                    )


        else:

            st.error(
                response.json().get(
                    "error",
                    "Prediction failed"
                )
            )


    except requests.exceptions.ConnectionError:

        st.error(
            "❌ PayGuard API is not running. "
            "Start Flask first."
        )


    except requests.exceptions.Timeout:

        st.error(
            "⏱️ Prediction request timed out."
        )


    except Exception as e:

        st.error(
            f"Unexpected error: {e}"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "PayGuard AI • XGBoost • SHAP • Flask • Streamlit"
)