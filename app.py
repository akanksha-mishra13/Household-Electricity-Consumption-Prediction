
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="VoltIQ | Energy Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F4F7FB;
    color: #17243A;
}

/* Hide Streamlit default elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101D35 0%, #172B49 100%);
}

[data-testid="stSidebar"] * {
    color: #E8F0FC !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 12px;
    border-radius: 9px;
}

/* Headings */
h1 {
    color: #15243B !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #1B2C45 !important;
    font-weight: 700 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E4EAF2;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(20, 40, 70, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #718096 !important;
    font-size: 14px !important;
}

[data-testid="stMetricValue"] {
    color: #173B67 !important;
    font-weight: 800 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #2563EB, #0D9488);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    transform: translateY(-2px);
    color: white;
    box-shadow: 0 5px 15px rgba(37,99,235,0.25);
}

/* Cards */
.custom-card {
    background: white;
    border: 1px solid #E4EAF2;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
    box-shadow: 0 4px 15px rgba(20,40,70,0.04);
}

.hero {
    background: linear-gradient(110deg, #142B4D, #1D5682, #087E8B);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h2 {
    color: white !important;
    font-size: 30px;
    margin-bottom: 8px;
}

.hero p {
    color: #D8E9F8;
    font-size: 15px;
}

.section-label {
    color: #718096;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E4EAF2;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    return pd.read_csv(
        DATA_DIR / "cleaned_hourly_data.csv",
        index_col=0,
        parse_dates=True
    )

@st.cache_data
def load_model_data():
    return pd.read_csv(
        DATA_DIR / "modeling_dataset.csv",
        index_col=0,
        parse_dates=True
    )

@st.cache_data
def load_results():
    return pd.read_csv(MODEL_DIR / "model_results.csv")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "best_model.pkl")


try:
    df = load_data()
    model_data = load_model_data()
    results = load_results()
    model = load_model()

    with open(MODEL_DIR / "metrics.json") as f:
        metrics = json.load(f)

except Exception as e:
    st.error(f"Project files could not be loaded: {e}")
    st.info(
        "Run preprocessing.py, eda.py and train_model.py "
        "before starting the dashboard."
    )
    st.stop()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# ⚡ VoltIQ")
    st.caption("SMART ENERGY ANALYTICS")
    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select Page",
        [
            "Dashboard",
            "Data Analysis",
            "Model Performance",
            "Prediction"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Project Information")
    st.caption("Project 09")
    st.caption("Household Electricity Consumption")
    st.caption("Machine Learning Based Forecasting")

    st.divider()

    st.markdown("🟢 Model System Ready")
    st.caption("Powered by Python & Scikit-learn")


# ---------------- COMMON FUNCTIONS ----------------

def section_title(title, subtitle=None):
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def make_chart(fig, height=350):
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=15, r=15, t=45, b=15),
        font=dict(family="Arial", color="#334155"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        hoverlabel=dict(bgcolor="white")
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="section-label" style="color:#B9DDF5;">
            ENERGY INTELLIGENCE PLATFORM
        </div>
        <h2>Household Energy Dashboard ⚡</h2>
        <p>
        Monitor electricity consumption, explore energy patterns
        and understand machine learning predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Overview")

    c1, c2, c3, c4 = st.columns(4)

    avg = df["Global_active_power"].mean()
    maximum = df["Global_active_power"].max()
    total_records = len(df)

    c1.metric("Average Power", f"{avg:.3f} kW")
    c2.metric("Peak Power", f"{maximum:.3f} kW")
    c3.metric("Hourly Records", f"{total_records:,}")
    c4.metric("Best Model", metrics["best_model"])

    st.write("")

    # Historical trend
    section_title(
        "Electricity Consumption Trend",
        "Daily average active power consumption over the dataset period"
    )

    daily = df["Global_active_power"].resample("D").mean()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=daily.index,
        y=daily.values,
        mode="lines",
        name="Active Power",
        line=dict(color="#2563EB", width=1.5),
        fill="tozeroy",
        fillcolor="rgba(37,99,235,0.10)"
    ))

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Global Active Power (kW)",
        hovermode="x unified"
    )

    make_chart(fig, 380)

    # Two charts
    left, right = st.columns(2)

    with left:
        section_title("Hourly Consumption")
        hourly = df.groupby(df.index.hour)[
            "Global_active_power"
        ].mean()

        fig = px.bar(
            x=hourly.index,
            y=hourly.values,
            labels={
                "x": "Hour of Day",
                "y": "Average Power (kW)"
            }
        )
        fig.update_traces(marker_color="#0D9488")
        make_chart(fig, 320)

    with right:
        section_title("Monthly Consumption")

        monthly = df.groupby(df.index.month)[
            "Global_active_power"
        ].mean()

        fig = px.bar(
            x=monthly.index,
            y=monthly.values,
            labels={
                "x": "Month",
                "y": "Average Power (kW)"
            }
        )
        fig.update_traces(marker_color="#3B82F6")
        make_chart(fig, 320)

    st.success(
        f"Current best performing model: {metrics['best_model']}"
    )


# ---------------- DATA ANALYSIS ----------------

elif page == "Data Analysis":

    st.markdown("## 📊 Exploratory Data Analysis")
    st.caption(
        "Understand household electricity consumption patterns "
        "through interactive visualizations."
    )

    tab1, tab2, tab3 = st.tabs([
        "Consumption Trends",
        "Time Patterns",
        "Feature Correlation"
    ])

    with tab1:

        section_title("Historical Electricity Consumption")

        daily = df["Global_active_power"].resample("D").mean()

        fig = px.line(
            x=daily.index,
            y=daily.values,
            labels={
                "x": "Date",
                "y": "Active Power (kW)"
            }
        )

        fig.update_traces(
            line_color="#2563EB",
            fill="tozeroy",
            fillcolor="rgba(37,99,235,0.08)"
        )

        make_chart(fig, 400)

        section_title("Monthly Usage Pattern")

        monthly = df.groupby(df.index.month)[
            "Global_active_power"
        ].mean()

        fig = px.bar(
            x=monthly.index,
            y=monthly.values,
            labels={
                "x": "Month",
                "y": "Average Power (kW)"
            }
        )

        fig.update_traces(marker_color="#0D9488")
        make_chart(fig, 350)

    with tab2:

        section_title("Hourly Electricity Usage Profile")

        hourly = df.groupby(df.index.hour)[
            "Global_active_power"
        ].mean()

        fig = px.line(
            x=hourly.index,
            y=hourly.values,
            markers=True,
            labels={
                "x": "Hour",
                "y": "Average Power (kW)"
            }
        )

        fig.update_traces(
            line_color="#7C3AED",
            marker_color="#7C3AED"
        )

        make_chart(fig, 380)

        st.caption(
            "The chart shows average electricity consumption "
            "at different hours of the day."
        )

    with tab3:

        section_title("Feature Correlation Heatmap")

        corr = df.select_dtypes(
            include=np.number
        ).corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            aspect="auto"
        )

        make_chart(fig, 600)

        st.caption(
            "Correlation measures the relationship between "
            "numerical variables."
        )

    with st.expander("View Dataset Sample"):
        st.dataframe(
            df.head(100),
            use_container_width=True
        )


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.markdown("## 🧠 Machine Learning Performance")
    st.caption(
        "Evaluation and comparison of three regression algorithms."
    )

    st.markdown(
        f"""
        <div class="custom-card">
            <div class="section-label">SELECTED MODEL</div>
            <h2 style="color:#2563EB !important;">
                {metrics['best_model']}
            </h2>
            <p style="color:#718096;">
                Selected based on the lowest test-set RMSE.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", f"{metrics['MAE']:.4f}")
    c2.metric("MSE", f"{metrics['MSE']:.4f}")
    c3.metric("RMSE", f"{metrics['RMSE']:.4f}")
    c4.metric("R² Score", f"{metrics['R2']:.4f}")

    section_title(
        "Model Comparison",
        "Performance of Linear Regression, Decision Tree and Random Forest"
    )

    st.dataframe(
        results.style.format({
            "MAE": "{:.4f}",
            "MSE": "{:.4f}",
            "RMSE": "{:.4f}",
            "R2": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    metric_choice = st.selectbox(
        "Choose evaluation metric",
        ["RMSE", "MAE", "MSE", "R2"]
    )

    fig = px.bar(
        results,
        x="Model",
        y=metric_choice,
        color="Model",
        text_auto=".4f",
        title=f"Model Comparison - {metric_choice}"
    )

    make_chart(fig, 380)

    # Actual vs predicted
    st.divider()
    section_title("Actual vs Predicted Values")

    pred_path = MODEL_DIR / "test_predictions.csv"

    if pred_path.exists():

        pred_df = pd.read_csv(
            pred_path,
            index_col=0,
            parse_dates=True
        )

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=pred_df.index,
            y=pred_df["Actual"],
            name="Actual",
            line=dict(color="#2563EB", width=1.5)
        ))

        fig.add_trace(go.Scatter(
            x=pred_df.index,
            y=pred_df["Predicted"],
            name="Predicted",
            line=dict(color="#0D9488", width=1.5)
        ))

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Global Active Power (kW)"
        )

        make_chart(fig, 400)

    # Residuals
    section_title("Residual Analysis")

    residual_path = MODEL_DIR / "test_predictions.csv"

    if residual_path.exists():

        pred_df = pd.read_csv(
            residual_path,
            index_col=0,
            parse_dates=True
        )

        residual = pred_df["Actual"] - pred_df["Predicted"]

        fig = px.scatter(
            x=pred_df["Predicted"],
            y=residual,
            labels={
                "x": "Predicted Power (kW)",
                "y": "Residual"
            }
        )

        fig.add_hline(y=0, line_dash="dash",
                      line_color="red")

        make_chart(fig, 350)

    # Feature importance
    importance_path = MODEL_DIR / "feature_importance.csv"

    if importance_path.exists():

        section_title("Feature Importance")

        importance = pd.read_csv(
            importance_path,
            index_col=0
        ).iloc[:, 0].sort_values(ascending=False).head(12)

        fig = px.bar(
            x=importance.values,
            y=importance.index,
            orientation="h",
            labels={
                "x": "Importance",
                "y": "Feature"
            }
        )

        fig.update_traces(marker_color="#0D9488")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})

        make_chart(fig, 420)


# ---------------- PREDICTION ----------------

elif page == "Prediction":

    st.markdown("## ⚡ Electricity Prediction Center")

    st.markdown("""
    <div class="hero">
        <h2>Forecast Your Energy Consumption</h2>
        <p>
        Use our trained machine learning model to estimate
        electricity consumption for the next hour.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Prediction Details")

    st.write(
        "The model uses historical electricity readings "
        "and previously engineered features."
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        st.markdown(
            f"""
            <div class="custom-card">
                <div class="section-label">ACTIVE MODEL</div>
                <h3>{metrics['best_model']}</h3>
                <p style="color:#718096;">
                Trained and evaluated on historical data.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="custom-card">
                <div class="section-label">FORECAST TYPE</div>
                <h3>Next Hour Prediction</h3>
                <p style="color:#718096;">
                Historical time-series forecasting.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    if st.button("⚡ Generate Prediction", use_container_width=True):

        X = model_data.drop(columns=["target"])
        latest = X.iloc[[-1]]

        prediction = model.predict(latest)[0]

        next_time = latest.index[-1] + pd.Timedelta(hours=1)

        st.success("Prediction generated successfully!")

        st.markdown("### Forecast Result")

        c1, c2 = st.columns(2)

        c1.metric(
            "Predicted Active Power",
            f"{prediction:.3f} kW"
        )

        c2.metric(
            "Forecast Timestamp",
            next_time.strftime("%d %b %Y, %H:%M")
        )

        st.info(
            "This prediction corresponds to the hour "
            "following the latest observation in the dataset."
        )

        st.caption(
            "This is a historical-data-based demonstration, "
            "not a live electricity meter reading."
        )


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:15px; color:#718096;">
    <b style="color:#2563EB;">⚡ VoltIQ</b>
    <br>
    Household Electricity Consumption Prediction
    <br>
    <small>Machine Learning Project | Project 09</small>
</div>
""", unsafe_allow_html=True)
