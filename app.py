import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


def switch_theme(name):
    """Save the theme the same way Streamlit's Settings menu does and reload.

    The script is added to the app page itself (not the component iframe), so
    it can write the page's localStorage key and reload the page.
    """
    components.html(f"""
        <script>
        const doc = window.parent.document;
        const s = doc.createElement("script");
        s.textContent = `
            localStorage.setItem(
                "stActiveTheme-" + window.location.pathname + "-v1",
                JSON.stringify({{name: "{name}"}}));
            window.location.reload();`;
        doc.body.appendChild(s);
        </script>
        <!-- {time.time()} -->
    """, height=0)


model = load_model()

new_theme = None
with st.container(horizontal=True, horizontal_alignment="right"):
    if st.button("Light"):
        new_theme = "Light"
    if st.button("Dark"):
        new_theme = "Dark"

st.title("Machine Failure Predictor")
st.write("Enter the working conditions of a milling machine to predict if it "
         "will fail. The model is a Decision Tree trained on the AI4I 2020 "
         "Predictive Maintenance dataset (10,000 records).")

col1, col2 = st.columns(2)
with col1:
    product_type = st.selectbox("Product quality (Type)", ["L", "M", "H"],
                                help="L = low, M = medium, H = high quality")
    air_temp = st.number_input("Air temperature [K]", min_value=295.0,
                               max_value=305.0, value=300.0, step=0.1)
    process_temp = st.number_input("Process temperature [K]", min_value=305.0,
                                   max_value=315.0, value=310.0, step=0.1)
with col2:
    speed = st.number_input("Rotational speed [rpm]", min_value=1100,
                            max_value=2900, value=1500, step=10)
    torque = st.number_input("Torque [Nm]", min_value=3.0, max_value=80.0,
                             value=40.0, step=0.5)
    tool_wear = st.slider("Tool wear [min]", 0, 260, 100)

temp_diff = process_temp - air_temp
power = torque * speed * 2 * np.pi / 60
st.caption(f"Calculated features: Temp difference = {temp_diff:.1f} K, "
           f"Power = {power:,.0f} W")

if st.button("Predict", type="primary"):
    X = pd.DataFrame([{
        "Type": {"L": 0, "M": 1, "H": 2}[product_type],
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Temp difference [K]": temp_diff,
        "Power [W]": power,
    }])
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]
    if prediction == 1:
        st.error(f"Prediction: FAILURE (failure probability {probability:.0%})")
    else:
        st.success(f"Prediction: NO FAILURE "
                   f"(failure probability {probability:.0%})")

# Added last, so the invisible element does not shift the buttons above.
if new_theme:
    switch_theme(new_theme)
