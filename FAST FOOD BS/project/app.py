import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import plotly.express as px
import plotly.graph_objects as go

# --- Page Config ---
st.set_page_config(page_title="Fast Food Availability by State", layout="wide")

# --- Dataset ---
data = {
    "State": [
        "California", "Texas", "Florida", "New York", "Illinois",
        "Ohio", "Georgia", "North Carolina", "Michigan", "Arizona"
    ],
    "Population": [39538223, 29145505, 21538187, 20201249, 12812508,
                   11799448, 10711908, 10439388, 10077331, 7151502],
    "Urbanization_Rate": [95, 85, 91, 88, 89, 78, 76, 67, 75, 89],
    "Income": [78672, 62353, 59227, 74997, 69187, 59334, 63267, 60516, 62186, 65913],
    "FastFood_Outlets": [312, 280, 195, 210, 145, 118, 130, 108, 112, 138]
}

df = pd.DataFrame(data)

# --- Model Training ---
features = ["Population", "Urbanization_Rate", "Income"]
target = "FastFood_Outlets"

X = df[features]
y = df[target]

# Train on full dataset since it's small (for demo purposes)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# --- Helper: Classify prediction ---
def classify_outlets(count):
    if count <= 50:
        return "Low", "#2ecc71"
    elif count <= 150:
        return "Medium", "#f39c12"
    else:
        return "High", "#e74c3c"

# --- UI Layout ---
st.title("Fast Food Availability Predictor")
st.markdown("##### Predict the number of fast food outlets in a state based on demographic features")

st.divider()

# --- Two-column layout ---
col_left, col_right = st.columns([1, 1.6], gap="large")

with col_left:
    st.subheader("Enter State Demographics")

    population = st.number_input(
        "Population",
        min_value=500_000,
        max_value=50_000_000,
        value=10_000_000,
        step=100_000,
        help="Total state population"
    )

    urbanization_rate = st.slider(
        "Urbanization Rate (%)",
        min_value=0,
        max_value=100,
        value=75,
        help="Percentage of population living in urban areas"
    )

    income = st.number_input(
        "Median Household Income ($)",
        min_value=20_000,
        max_value=150_000,
        value=65_000,
        step=1_000,
        help="Median annual household income in the state"
    )

    predict_btn = st.button("Predict", type="primary", use_container_width=True)

with col_right:
    if predict_btn:
        # --- Prediction ---
        input_data = pd.DataFrame([[population, urbanization_rate, income]], columns=features)
        predicted_outlets = model.predict(input_data)[0]
        predicted_outlets = round(predicted_outlets)

        category, color = classify_outlets(predicted_outlets)

        st.subheader("Prediction Result")

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(label="Predicted Fast Food Outlets", value=f"{predicted_outlets}")
        with res_col2:
            st.markdown(f"""
                <div style='background-color:{color}22; border-left: 5px solid {color};
                padding: 12px 16px; border-radius: 6px; margin-top: 8px;'>
                    <span style='font-size:13px; color:#888;'>Availability Category</span><br>
                    <span style='font-size:26px; font-weight:700; color:{color};'>{category}</span>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("")
        st.markdown("""
        **Category Thresholds:**
        - **Low** — 0 to 50 outlets
        - **Medium** — 51 to 150 outlets
        - **High** — More than 150 outlets
        """)
    else:
        st.info("Fill in the fields on the left and click **Predict** to see results.")

st.divider()

# --- Visualizations ---
viz_col1, viz_col2 = st.columns(2, gap="large")

with viz_col1:
    st.subheader("Fast Food Outlets by State")

    bar_fig = px.bar(
        df.sort_values("FastFood_Outlets", ascending=True),
        x="FastFood_Outlets",
        y="State",
        orientation="h",
        color="FastFood_Outlets",
        color_continuous_scale=["#f8d7a0", "#e74c3c"],
        labels={"FastFood_Outlets": "Outlets", "State": ""},
        text="FastFood_Outlets"
    )
    bar_fig.update_traces(textposition="outside")
    bar_fig.update_layout(
        coloraxis_showscale=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=20, b=10),
        height=380
    )
    bar_fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0")
    bar_fig.update_yaxes(showgrid=False)
    st.plotly_chart(bar_fig, use_container_width=True)

with viz_col2:
    st.subheader("Feature Importance (Random Forest)")

    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    }).sort_values("Importance", ascending=True)

    imp_fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale=["#a8d8f0", "#1a6fa3"],
        labels={"Importance": "Importance Score", "Feature": ""},
        text=importance_df["Importance"].round(3)
    )
    imp_fig.update_traces(textposition="outside")
    imp_fig.update_layout(
        coloraxis_showscale=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=20, b=10),
        height=380
    )
    imp_fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0", range=[0, max(importances) + 0.1])
    imp_fig.update_yaxes(showgrid=False)
    st.plotly_chart(imp_fig, use_container_width=True)

# --- Dataset Preview ---
st.divider()
st.subheader("Dataset Overview")
st.dataframe(df, use_container_width=True, hide_index=True)
