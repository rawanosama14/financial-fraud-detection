import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide"
)

# =========================
# CSS
# =========================
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: "Segoe UI", sans-serif;
    background-color: #111827;
    color: white;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
    max-width: 1600px;
}

.dashboard-title {
    background: linear-gradient(90deg, #1f2937, #111827);
    border: 1px solid #334155;
    padding: 14px 18px;
    border-radius: 10px;
    font-size: 28px;
    font-weight: 700;
    color: #f9c74f;
    margin-bottom: 12px;
}

.top-filter {
    background: #1f2937;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 8px 12px;
    text-align: center;
    color: #e5e7eb;
    font-weight: 600;
    margin-bottom: 8px;
}

.kpi-card {
    background: #1f2937;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px;
    min-height: 95px;
    box-shadow: 0 0 0 1px rgba(255,255,255,0.02);
}

.kpi-title {
    font-size: 13px;
    color: #cbd5e1;
    margin-bottom: 6px;
    font-weight: 600;
}

.kpi-value {
    font-size: 28px;
    font-weight: 800;
    color: white;
}

.kpi-sub {
    font-size: 12px;
    color: #94a3b8;
}

.section-card {
    background: #1f2937;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 14px;
    margin-top: 10px;
}

.section-title {
    color: #f8fafc;
    font-weight: 700;
    font-size: 16px;
    margin-bottom: 8px;
}

.risk-high {
    background: rgba(239,68,68,0.15);
    border: 1px solid #ef4444;
    padding: 16px;
    border-radius: 10px;
}

.risk-medium {
    background: rgba(245,158,11,0.15);
    border: 1px solid #f59e0b;
    padding: 16px;
    border-radius: 10px;
}

.risk-low {
    background: rgba(34,197,94,0.15);
    border: 1px solid #22c55e;
    padding: 16px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD FILES
# =========================
MODEL_PATH = "best_fraud_model.pkl"
SCALER_PATH = "scaler.pkl"
DATA_PATH = "nibss_fraud_dataset.csv"

if not os.path.exists(MODEL_PATH):
    st.error("best_fraud_model.pkl not found.")
    st.stop()

if not os.path.exists(SCALER_PATH):
    st.error("scaler.pkl not found.")
    st.stop()

if not os.path.exists(DATA_PATH):
    st.error("nibss_fraud_dataset.csv not found.")
    st.stop()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
df = pd.read_csv(DATA_PATH)

# =========================
# PREP RAW DATA
# =========================
drop_cols = ["transaction_id", "customer_id", "timestamp", "fraud_technique", "is_fraud"]
df_raw = df.drop(columns=drop_cols, errors="ignore").copy()

# لو scaler متخزن من DataFrame هيكون عنده feature_names_in_
if hasattr(scaler, "feature_names_in_"):
    model_columns = list(scaler.feature_names_in_)
else:
    st.error("Scaler does not contain feature names. Please re-save scaler after fitting on a DataFrame.")
    st.stop()

# أنواع الأعمدة الخام
numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
bool_cols = df_raw.select_dtypes(include=["bool"]).columns.tolist()
cat_cols = df_raw.select_dtypes(include=["object", "category"]).columns.tolist()

# نظف التكرار لو bool دخل ضمن numeric
numeric_cols = [c for c in numeric_cols if c not in bool_cols]

# =========================
# HELPERS
# =========================
def safe_options(column_name):
    vals = df_raw[column_name].dropna().astype(str).unique().tolist()
    vals = sorted(vals)
    return vals if vals else ["unknown"]

def get_default_numeric(col):
    series = df_raw[col].dropna()
    if series.empty:
        return 0.0
    return float(series.median())

def build_model_input(user_values: dict) -> pd.DataFrame:
    row = {col: 0 for col in model_columns}

    # numeric + bool raw columns اللي موجودة كما هي
    for col in numeric_cols:
        if col in row:
            row[col] = user_values.get(col, 0)

    for col in bool_cols:
        if col in row:
            row[col] = int(user_values.get(col, False))

    # categorical one-hot manual
    for col in cat_cols:
        selected_val = str(user_values.get(col, ""))
        dummy_col = f"{col}_{selected_val}"
        if dummy_col in row:
            row[dummy_col] = 1
        # لو مش موجود يبقى غالبًا baseline category وده طبيعي

    return pd.DataFrame([row], columns=model_columns)

def infer_risk_level(prob: float) -> str:
    if prob >= 0.80:
        return "High"
    elif prob >= 0.50:
        return "Medium"
    return "Low"

def generate_reasons(user_values: dict, prob: float):
    reasons = []

    # thresholds من الداتا الأصلية
    if "amount" in df_raw.columns:
        q75 = df_raw["amount"].quantile(0.75)
        q90 = df_raw["amount"].quantile(0.90)
        amount = user_values.get("amount", 0)
        if amount > q90:
            reasons.append("Transaction amount is extremely high compared to normal patterns.")
        elif amount > q75:
            reasons.append("Transaction amount is higher than average.")

    if "hour" in user_values:
        hour = int(user_values["hour"])
        if hour <= 5 or hour >= 23:
            reasons.append("Transaction occurred at an unusual time.")

    if "is_outlier" in user_values and int(user_values["is_outlier"]) == 1:
        reasons.append("This transaction is flagged as an outlier.")

    for risk_col in ["velocity_score", "merchant_risk_score", "composite_risk", "amount_vs_mean_ratio"]:
        if risk_col in df_raw.columns and risk_col in user_values:
            threshold = df_raw[risk_col].quantile(0.75)
            if user_values[risk_col] > threshold:
                reasons.append(f"{risk_col.replace('_', ' ').title()} is higher than normal.")

    if "channel" in user_values:
        if str(user_values["channel"]).lower() in ["web", "ecom"]:
            reasons.append("Online channel transactions carry elevated fraud exposure.")

    if "location_diversity" in user_values and "location_diversity" in df_raw.columns:
        threshold = df_raw["location_diversity"].quantile(0.75)
        if user_values["location_diversity"] > threshold:
            reasons.append("Location pattern appears inconsistent with normal behavior.")

    if prob >= 0.80 and not reasons:
        reasons.append("Model detected a strong suspicious pattern across multiple features.")
    elif prob >= 0.50 and not reasons:
        reasons.append("Model detected moderate anomalies in transaction behavior.")
    elif not reasons:
        reasons.append("Transaction pattern appears close to normal behavior.")

    return reasons[:5]

def generate_actions(risk_level: str):
    if risk_level == "High":
        return [
            "Temporarily block the transaction.",
            "Trigger OTP / MFA verification.",
            "Send the transaction for manual review.",
            "Flag the account for short-term monitoring.",
            "Notify the customer immediately."
        ]
    elif risk_level == "Medium":
        return [
            "Require additional user verification.",
            "Monitor the transaction closely.",
            "Limit repeated attempts for this account.",
            "Review recent activity history."
        ]
    return [
        "Allow the transaction.",
        "Continue passive monitoring.",
        "No immediate action required."
    ]

# =========================
# HEADER
# =========================
st.markdown('<div class="dashboard-title">💳 Online Payments Fraud Intelligence Dashboard</div>', unsafe_allow_html=True)

f1, f2, f3, f4, f5 = st.columns([1.2, 1, 1, 1, 1])
with f1:
    st.markdown('<div class="top-filter">Year ▾</div>', unsafe_allow_html=True)
with f2:
    st.markdown('<div class="top-filter">Month ▾</div>', unsafe_allow_html=True)
with f3:
    st.markdown('<div class="top-filter">Type ▾</div>', unsafe_allow_html=True)
with f4:
    st.markdown('<div class="top-filter">Select date range</div>', unsafe_allow_html=True)
with f5:
    st.markdown('<div class="top-filter">Risk Status ▾</div>', unsafe_allow_html=True)

# =========================
# KPI ROW
# =========================
total_records = len(df)
fraud_cases = int(df["is_fraud"].sum()) if "is_fraud" in df.columns else 0
fraud_rate = (fraud_cases / total_records * 100) if total_records else 0
avg_amount = df["amount"].mean() if "amount" in df.columns else 0

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Total Records</div>
        <div class="kpi-value">{total_records:,}</div>
        <div class="kpi-sub">Transactions processed</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Fraud Cases</div>
        <div class="kpi-value">{fraud_cases:,}</div>
        <div class="kpi-sub">Detected fraud transactions</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Fraud Rate</div>
        <div class="kpi-value">{fraud_rate:.2f}%</div>
        <div class="kpi-sub">Fraud prevalence</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Average Amount</div>
        <div class="kpi-value">{avg_amount:,.0f}</div>
        <div class="kpi-sub">Average transaction amount</div>
    </div>
    """, unsafe_allow_html=True)

# =========================
# DASHBOARD CHARTS
# =========================
left, right = st.columns([1.05, 1.45])

with left:
    st.markdown('<div class="section-card"><div class="section-title">Fraud Distribution</div>', unsafe_allow_html=True)
    if "is_fraud" in df.columns:
        pie_df = pd.DataFrame({
            "Type": ["Normal", "Fraud"],
            "Count": [int((df["is_fraud"] == 0).sum()), int((df["is_fraud"] == 1).sum())]
        })
        fig_pie = go.Figure(data=[go.Pie(
            labels=pie_df["Type"],
            values=pie_df["Count"],
            hole=.65,
            marker=dict(colors=["#36cfc9", "#ff6b6b"])
        )])
        fig_pie.update_layout(
            height=280, paper_bgcolor="#1f2937", plot_bgcolor="#1f2937",
            font_color="white", margin=dict(l=10, r=10, t=10, b=10),
            showlegend=True
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card"><div class="section-title">Fraud by Channel</div>', unsafe_allow_html=True)
    if "channel" in df.columns and "is_fraud" in df.columns:
        fraud_by_channel = df.groupby("channel")["is_fraud"].sum().reset_index()
        fig_bar = px.bar(
            fraud_by_channel,
            x="channel",
            y="is_fraud",
            color="is_fraud",
            color_continuous_scale=["#21d4fd", "#ff6ec7"]
        )
        fig_bar.update_layout(
            height=280, paper_bgcolor="#1f2937", plot_bgcolor="#1f2937",
            font_color="white", margin=dict(l=10, r=10, t=10, b=10),
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="section-card"><div class="section-title">Fraud Trend by Hour</div>', unsafe_allow_html=True)
    if "hour" in df.columns and "is_fraud" in df.columns:
        trend_df = df.groupby("hour")["is_fraud"].sum().reset_index()
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=trend_df["hour"],
            y=trend_df["is_fraud"],
            mode="lines+markers",
            name="Fraud Cases",
            line=dict(color="#36cfc9", width=3)
        ))
        fig_line.update_layout(
            height=280, paper_bgcolor="#1f2937", plot_bgcolor="#1f2937",
            font_color="white", margin=dict(l=10, r=10, t=10, b=10)
        )
        st.plotly_chart(fig_line, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card"><div class="section-title">Top Risk Features</div>', unsafe_allow_html=True)
    if hasattr(model, "feature_importances_"):
        feat_imp = pd.DataFrame({
            "Feature": model_columns,
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=False).head(10)

        fig_feat = px.bar(
            feat_imp.sort_values(by="Importance"),
            x="Importance", y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#21d4fd", "#ff6ec7"]
        )
        fig_feat.update_layout(
            height=280, paper_bgcolor="#1f2937", plot_bgcolor="#1f2937",
            font_color="white", margin=dict(l=10, r=10, t=10, b=10),
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_feat, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# INPUT SECTION
# =========================
st.markdown('<div class="section-card"><div class="section-title">🧠 Analyze Transaction</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Basic Info", "Behavior & Risk", "Advanced"])

user_values = {}

with tab1:
    c1, c2, c3 = st.columns(3)

    with c1:
        if "amount" in numeric_cols:
            user_values["amount"] = st.number_input("Amount", min_value=0.0, value=get_default_numeric("amount"))
        if "hour" in numeric_cols:
            user_values["hour"] = st.slider("Hour", 0, 23, int(get_default_numeric("hour")))
        if "channel" in cat_cols:
            user_values["channel"] = st.selectbox("Channel", safe_options("channel"))

    with c2:
        if "merchant_category" in cat_cols:
            user_values["merchant_category"] = st.selectbox("Merchant Category", safe_options("merchant_category"))
        if "bank" in cat_cols:
            user_values["bank"] = st.selectbox("Bank", safe_options("bank"))
        if "location" in cat_cols:
            user_values["location"] = st.selectbox("Location", safe_options("location"))

    with c3:
        if "age_group" in cat_cols:
            user_values["age_group"] = st.selectbox("Age Group", safe_options("age_group"))
        if "day_of_week" in numeric_cols:
            user_values["day_of_week"] = st.slider("Day of Week", 0, 6, int(get_default_numeric("day_of_week")))
        if "month" in numeric_cols:
            user_values["month"] = st.slider("Month", 1, 12, max(1, int(get_default_numeric("month"))))

with tab2:
    c1, c2, c3 = st.columns(3)
    behavior_fields = [
        "tx_count_24h", "amount_sum_24h", "amount_mean_7d", "amount_std_7d",
        "tx_count_total", "amount_mean_total", "amount_std_total",
        "channel_diversity", "location_diversity", "amount_vs_mean_ratio",
        "online_channel_ratio", "velocity_score", "merchant_risk_score",
        "composite_risk", "is_outlier"
    ]

    cols = [c1, c2, c3]
    idx = 0
    for field in behavior_fields:
        if field in numeric_cols:
            with cols[idx % 3]:
                default_val = get_default_numeric(field)
                user_values[field] = st.number_input(field, value=float(default_val))
            idx += 1
        elif field in bool_cols:
            with cols[idx % 3]:
                user_values[field] = st.checkbox(field, value=bool(get_default_numeric(field)))
            idx += 1

with tab3:
    c1, c2, c3 = st.columns(3)
    advanced_fields = [
        "hour_sin", "hour_cos", "day_sin", "day_cos", "month_sin", "month_cos",
        "amount_log", "amount_rounded"
    ]

    cols = [c1, c2, c3]
    idx = 0
    for field in advanced_fields:
        if field in numeric_cols:
            with cols[idx % 3]:
                user_values[field] = st.number_input(field, value=float(get_default_numeric(field)))
            idx += 1

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# PREDICTION
# =========================
if st.button("Analyze Transaction", use_container_width=True):
    try:
        input_df = build_model_input(user_values)
        input_scaled = scaler.transform(input_df)

        pred = int(model.predict(input_scaled)[0])
        prob = float(model.predict_proba(input_scaled)[0][1])
        risk_level = infer_risk_level(prob)
        reasons = generate_reasons(user_values, prob)
        actions = generate_actions(risk_level)

        st.markdown('<div class="section-card"><div class="section-title">📊 Prediction Result</div>', unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Fraud Probability", f"{prob:.2%}")
        with m2:
            st.metric("Prediction", "Suspicious" if pred == 1 else "Safe")
        with m3:
            st.metric("Risk Level", risk_level)

        if risk_level == "High":
            st.markdown('<div class="risk-high"><b>⚠️ High Risk Transaction</b></div>', unsafe_allow_html=True)
        elif risk_level == "Medium":
            st.markdown('<div class="risk-medium"><b>⚠️ Medium Risk Transaction</b></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="risk-low"><b>✅ Low Risk Transaction</b></div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)

        with c1:
            st.subheader("Why is this suspicious?")
            for r in reasons:
                st.write(f"- {r}")

        with c2:
            st.subheader("Recommended Action")
            for a in actions:
                st.write(f"- {a}")

        # Gauge chart
        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={"text": "Risk Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#36cfc9"},
                "steps": [
                    {"range": [0, 50], "color": "#164e2d"},
                    {"range": [50, 80], "color": "#7c5a00"},
                    {"range": [80, 100], "color": "#7f1d1d"}
                ]
            }
        ))
        gauge_fig.update_layout(
            paper_bgcolor="#1f2937",
            font_color="white",
            height=300
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")