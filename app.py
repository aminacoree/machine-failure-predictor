import base64
import time
from pathlib import Path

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


UI = Path(__file__).parent / "ui"

st.set_page_config(page_title="Machine Failure Predictor",
                   page_icon=":material/precision_manufacturing:",
                   layout="wide")
# Page styles, plus the animated factory scene as the page background.
_scene = base64.b64encode((UI / "factory.svg").read_bytes()).decode()
st.html("<style>" + (UI / "style.css").read_text()
        + '.stApp::before { background-image: url("data:image/svg+xml;base64,'
        + _scene + '"); }</style>')

model = load_model()

new_theme = None
with st.container(horizontal=True, horizontal_alignment="right"):
    if st.button("Light"):
        new_theme = "Light"
    if st.button("Dark"):
        new_theme = "Dark"

st.html("""
<div class="hero">
  <span class="hero-badge">Predictive maintenance &middot; AI4I 2020</span>
  <h1>Machine Failure Predictor</h1>
  <p>Enter the working conditions of a milling machine to predict if it will
  fail. The model is a Decision Tree trained on the AI4I 2020 Predictive
  Maintenance dataset (10,000 records).</p>
</div>
""")

col1, col2 = st.columns(2, gap="large")
with col1, st.container(border=True, key="card_product"):
    st.html('<p class="card-title"><span>01</span>Product &amp; temperatures</p>')
    product_type = st.selectbox("Product quality (Type)", ["L", "M", "H"],
                                help="L = low, M = medium, H = high quality")
    air_temp = st.number_input("Air temperature [K]", min_value=295.0,
                               max_value=305.0, value=300.0, step=0.1)
    process_temp = st.number_input("Process temperature [K]", min_value=305.0,
                                   max_value=315.0, value=310.0, step=0.1)
with col2, st.container(border=True, key="card_mechanics"):
    st.html('<p class="card-title"><span>02</span>Mechanics &amp; tool</p>')
    speed = st.number_input("Rotational speed [rpm]", min_value=1100,
                            max_value=2900, value=1500, step=10)
    torque = st.number_input("Torque [Nm]", min_value=3.0, max_value=80.0,
                             value=40.0, step=0.5)
    tool_wear = st.slider("Tool wear [min]", 0, 260, 100)

temp_diff = process_temp - air_temp
power = torque * speed * 2 * np.pi / 60
with st.container(border=True, key="card_calc"):
    st.html('<p class="card-title"><span>03</span>Calculated features</p>')
    with st.container(horizontal=True, gap="large"):
        st.metric("Temp difference", f"{temp_diff:.1f} K")
        st.metric("Power", f"{power:,.0f} W")

if st.button("Predict", type="primary", width="stretch", key="predict"):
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
    kind, verdict = (("fail", "FAILURE") if prediction == 1
                     else ("ok", "NO FAILURE"))
    st.html(f"""
    <div class="result {kind}">
      <div class="label">Prediction</div>
      <div class="verdict">{verdict}</div>
      <div class="bar"><div style="width:{max(probability, 0.01):.0%}"></div></div>
      <div class="prob">Failure probability: <b>{probability:.0%}</b></div>
    </div>
    """)

# Added last, so the invisible element does not shift the buttons above.
if new_theme:
    switch_theme(new_theme)
