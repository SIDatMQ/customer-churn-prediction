import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide"
)

st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        border: 1px solid #e9ecef;
    }
    .risk-high { color: #dc3545; font-weight: 600; }
    .risk-med  { color: #fd7e14; font-weight: 600; }
    .risk-low  { color: #28a745; font-weight: 600; }
    h1 { font-size: 1.8rem !important; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; }
</style>
""", unsafe_allow_html=True)


# ── 1. Load real IBM Telco dataset ───────────────────────────────────────────
@st.cache_data
def generate_data():
    df = pd.read_csv("telco_churn.csv")
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    df = df.rename(columns={"customerID": "CustomerID", "tenure": "Tenure"})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])
    return df



# ── 2. Train XGBoost model ───────────────────────────────────────────────────
@st.cache_resource
def train_model(df):
    le = LabelEncoder()
    cat_cols = ["Contract","InternetService","TechSupport","Dependents","PaperlessBilling"]
    df_enc = df.copy()
    for c in cat_cols:
        df_enc[c] = le.fit_transform(df_enc[c])

    features = ["Tenure","Contract","MonthlyCharges","TotalCharges",
                "InternetService","TechSupport","SeniorCitizen","Dependents","PaperlessBilling"]
    X = df_enc[features]
    y = df_enc["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                          use_label_encoder=False, eval_metric="logloss", random_state=42)
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy":  round(accuracy_score(y_test, y_pred)  * 100, 1),
        "Precision": round(precision_score(y_test, y_pred) * 100, 1),
        "Recall":    round(recall_score(y_test, y_pred)    * 100, 1),
        "F1 Score":  round(f1_score(y_test, y_pred)        * 100, 1),
        "ROC-AUC":   round(roc_auc_score(y_test, y_proba)  * 100, 1),
    }
    importances = dict(zip(features, model.feature_importances_))
    cm   = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    # predict on full dataset
    df_enc["ChurnProbability"] = model.predict_proba(X)[:, 1]
    df["ChurnProbability"] = df_enc["ChurnProbability"]
    df["RiskLevel"] = pd.cut(df["ChurnProbability"],
                             bins=[0, 0.40, 0.70, 1.0],
                             labels=["Low", "Medium", "High"])
    return model, metrics, importances, cm, fpr, tpr, df


# ── Load data + train ────────────────────────────────────────────────────────
df_raw  = generate_data()
_, metrics, importances, cm, fpr, tpr, df = train_model(df_raw)

# ── Sidebar filters ──────────────────────────────────────────────────────────
st.sidebar.title("🔧 Filters")
contract_filter = st.sidebar.multiselect(
    "Contract type",
    options=df["Contract"].unique(),
    default=list(df["Contract"].unique())
)
risk_filter = st.sidebar.multiselect(
    "Risk level",
    options=["High","Medium","Low"],
    default=["High","Medium","Low"]
)
charge_range = st.sidebar.slider(
    "Monthly charges ($)",
    float(df["MonthlyCharges"].min()),
    float(df["MonthlyCharges"].max()),
    (float(df["MonthlyCharges"].min()), float(df["MonthlyCharges"].max()))
)

df_f = df[
    df["Contract"].isin(contract_filter) &
    df["RiskLevel"].isin(risk_filter) &
    df["MonthlyCharges"].between(*charge_range)
]

# ── Header ───────────────────────────────────────────────────────────────────
st.title("📉 Customer Churn Prediction Dashboard")
st.caption("XGBoost model trained on synthetic telecom data · Use sidebar to filter")
st.divider()

# ── KPI row ──────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Customers",   f"{len(df_f):,}")
k2.metric("Churn Rate",        f"{df_f['Churn'].mean()*100:.1f}%")
k3.metric("High-Risk",         f"{(df_f['RiskLevel']=='High').sum():,}")
k4.metric("Model Accuracy",    f"{metrics['Accuracy']}%")
k5.metric("ROC-AUC",           f"{metrics['ROC-AUC']}%")
st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔍 Customer Risk Table", "🤖 Model Performance", "🔮 Predict a Customer"])

# ════════════════════════════════════════════
# TAB 1 — Overview charts
# ════════════════════════════════════════════
with tab1:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Churn by contract type")
        ct = df_f.groupby("Contract")["Churn"].mean().reset_index()
        ct.columns = ["Contract","Churn Rate"]
        ct["Churn Rate"] = (ct["Churn Rate"] * 100).round(1)
        fig = px.bar(ct, x="Contract", y="Churn Rate",
                     color="Churn Rate",
                     color_continuous_scale=["#28a745","#fd7e14","#dc3545"],
                     text="Churn Rate", labels={"Churn Rate":"Churn Rate (%)"})
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False, height=350, margin=dict(t=20,b=20))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Churn probability distribution")
        fig2 = px.histogram(df_f, x="ChurnProbability", nbins=40,
                            color="RiskLevel",
                            color_discrete_map={"High":"#dc3545","Medium":"#fd7e14","Low":"#28a745"},
                            labels={"ChurnProbability":"Churn Probability"})
        fig2.update_layout(height=350, margin=dict(t=20,b=20), bargap=0.05)
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        st.subheader("Monthly charges vs churn probability")
        sample = df_f.sample(min(800, len(df_f)), random_state=1)
        fig3 = px.scatter(sample, x="MonthlyCharges", y="ChurnProbability",
                          color="RiskLevel",
                          color_discrete_map={"High":"#dc3545","Medium":"#fd7e14","Low":"#28a745"},
                          opacity=0.6,
                          labels={"MonthlyCharges":"Monthly Charges ($)",
                                  "ChurnProbability":"Churn Probability"})
        fig3.update_layout(height=350, margin=dict(t=20,b=20))
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        st.subheader("Churn rate by tenure bucket")
        df_f2 = df_f.copy()
        df_f2["TenureBucket"] = pd.cut(df_f2["Tenure"],
                                       bins=[0,6,12,24,36,48,72],
                                       labels=["0-6","7-12","13-24","25-36","37-48","49+"])
        tb = df_f2.groupby("TenureBucket")["Churn"].mean().reset_index()
        tb["Churn Rate"] = (tb["Churn"] * 100).round(1)
        fig4 = px.line(tb, x="TenureBucket", y="Churn Rate",
                       markers=True,
                       labels={"TenureBucket":"Tenure (months)","Churn Rate":"Churn Rate (%)"},
                       color_discrete_sequence=["#4361ee"])
        fig4.update_traces(line_width=2.5, marker_size=8)
        fig4.update_layout(height=350, margin=dict(t=20,b=20))
        st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════
# TAB 2 — Customer risk table
# ════════════════════════════════════════════
with tab2:
    st.subheader("High-risk customer list")
    col_a, col_b = st.columns([3,1])
    with col_a:
        search = st.text_input("Search by Customer ID", placeholder="e.g. C-10042")
    with col_b:
        sort_by = st.selectbox("Sort by", ["ChurnProbability","MonthlyCharges","Tenure"])

    display = df_f.copy()
    if search:
        display = display[display["CustomerID"].str.contains(search.upper())]

    display = display.sort_values(sort_by, ascending=False)

    def color_risk(val):
        colors = {"High":"#ffe0e0","Medium":"#fff3cd","Low":"#d4edda"}
        return f"background-color: {colors.get(val,'')}"

    show_cols = ["CustomerID","Contract","Tenure","MonthlyCharges","ChurnProbability","RiskLevel"]
    styled = (display[show_cols].head(50)
              .style
              .map(color_risk, subset=["RiskLevel"])
              .format({"ChurnProbability":"{:.1%}","MonthlyCharges":"${:.2f}"}))

    st.dataframe(styled, use_container_width=True, height=450)
    st.caption(f"Showing top 50 of {len(display):,} filtered customers")

    csv = display[show_cols].to_csv(index=False)
    st.download_button("⬇ Download CSV", csv, "churn_predictions.csv", "text/csv")


# ════════════════════════════════════════════
# TAB 3 — Model performance
# ════════════════════════════════════════════
with tab3:
    st.subheader("Model performance metrics")
    m1,m2,m3,m4,m5 = st.columns(5)
    for col, (name, val) in zip([m1,m2,m3,m4,m5], metrics.items()):
        col.metric(name, f"{val}%")

    st.divider()
    p1, p2 = st.columns(2)

    with p1:
        st.subheader("Confusion matrix")
        fig_cm = px.imshow(cm,
                           labels=dict(x="Predicted",y="Actual",color="Count"),
                           x=["Not Churned","Churned"],
                           y=["Not Churned","Churned"],
                           text_auto=True,
                           color_continuous_scale="Blues")
        fig_cm.update_layout(height=350, margin=dict(t=20,b=20))
        st.plotly_chart(fig_cm, use_container_width=True)

    with p2:
        st.subheader("ROC curve")
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                     name=f"XGBoost (AUC = {metrics['ROC-AUC']}%)",
                                     line=dict(color="#4361ee", width=2.5)))
        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                     name="Random", line=dict(dash="dash", color="gray")))
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=350, margin=dict(t=20,b=20))
        st.plotly_chart(fig_roc, use_container_width=True)

    st.subheader("Feature importance")
    imp_df = pd.DataFrame(list(importances.items()), columns=["Feature","Importance"])
    imp_df = imp_df.sort_values("Importance", ascending=True)
    fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Blues",
                     labels={"Importance":"Importance Score"})
    fig_imp.update_layout(coloraxis_showscale=False, height=350, margin=dict(t=20,b=20))
    st.plotly_chart(fig_imp, use_container_width=True)


# ════════════════════════════════════════════
# TAB 4 — Predict a single customer
# ════════════════════════════════════════════
with tab4:
    st.subheader("Predict churn risk for a new customer")
    st.caption("Enter customer details and click Predict")

    col1, col2, col3 = st.columns(3)
    with col1:
        tenure_in   = st.slider("Tenure (months)", 1, 72, 12)
        contract_in = st.selectbox("Contract type", ["Month-to-month","One year","Two year"])
        internet_in = st.selectbox("Internet service", ["DSL","Fiber optic","No"])
    with col2:
        monthly_in  = st.number_input("Monthly charges ($)", 20.0, 110.0, 65.0, step=0.5)
        techsup_in  = st.selectbox("Tech support", ["Yes","No"])
        senior_in   = st.selectbox("Senior citizen", ["No","Yes"])
    with col3:
        depend_in   = st.selectbox("Dependents", ["Yes","No"])
        paper_in    = st.selectbox("Paperless billing", ["Yes","No"])

    if st.button("🔮 Predict churn risk", type="primary"):
        enc = {"Month-to-month":0,"One year":1,"Two year":2,
               "DSL":0,"Fiber optic":1,"No":2,
               "Yes":1,"No":0}
        input_data = pd.DataFrame([{
            "Tenure":          tenure_in,
            "Contract":        enc[contract_in],
            "MonthlyCharges":  monthly_in,
            "TotalCharges":    tenure_in * monthly_in,
            "InternetService": enc[internet_in],
            "TechSupport":     enc[techsup_in],
            "SeniorCitizen":   1 if senior_in == "Yes" else 0,
            "Dependents":      enc[depend_in],
            "PaperlessBilling":enc[paper_in],
        }])

        model2, *_ = train_model(df_raw)
        prob = model2.predict_proba(input_data)[0][1]

        risk = "🔴 HIGH" if prob >= 0.70 else ("🟡 MEDIUM" if prob >= 0.40 else "🟢 LOW")
        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Churn Probability", f"{prob*100:.1f}%")
        r2.metric("Risk Level", risk)
        r3.metric("Recommendation",
                  "Immediate action" if prob >= 0.70 else
                  ("Monitor closely" if prob >= 0.40 else "Retain as-is"))

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(prob * 100, 1),
            title={"text": "Churn Risk Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#dc3545" if prob >= 0.7 else ("#fd7e14" if prob >= 0.4 else "#28a745")},
                "steps": [
                    {"range": [0,  40], "color": "#d4edda"},
                    {"range": [40, 70], "color": "#fff3cd"},
                    {"range": [70,100], "color": "#f8d7da"},
                ],
                "threshold": {"line": {"color":"black","width":3}, "thickness":0.8, "value": prob*100}
            }
        ))
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
