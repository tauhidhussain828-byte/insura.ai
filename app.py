import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="InsuraAI",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# Load Model
# -------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("insurance_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_model()

# -------------------------------
# Custom CSS
# -------------------------------

st.markdown("""
<style>

.main{
    background-color:#0f172a;
}

section[data-testid="stSidebar"]{
    background:#111827;
}

h1,h2,h3,h4,h5,h6{
    color:white;
}

label{
    color:white !important;
}

.stMarkdown{
    color:white;
}

.metric-card{
    background:#1e293b;
    padding:20px;
    border-radius:18px;
    text-align:center;
    box-shadow:0px 8px 18px rgba(0,0,0,.35);
}

.result-card{
    background:#1e293b;
    padding:25px;
    border-radius:20px;
    text-align:center;
    border:2px solid #2563eb;
}

.title{
    font-size:45px;
    font-weight:800;
    color:white;
}

.subtitle{
    color:#cbd5e1;
    font-size:18px;
}

.footer{
    text-align:center;
    color:#94a3b8;
    margin-top:40px;
}

.stButton>button{

    background:#2563eb;
    color:white;
    border-radius:12px;
    height:55px;
    width:100%;
    font-size:18px;
    font-weight:bold;
    border:none;
}

.stButton>button:hover{

    background:#1d4ed8;
    transition:.3s;

}

</style>
""",unsafe_allow_html=True)

# -------------------------------
# Header
# -------------------------------

st.markdown(
"""
<div class="title">
🏥 InsuraAI
</div>

<div class="subtitle">

AI Powered Medical Insurance Charge Prediction

</div>

""",
unsafe_allow_html=True
)

st.divider()
# ======================================================
# Dashboard Layout
# ======================================================

left, right = st.columns([2, 1], gap="large")

# ------------------------------------------------------
# LEFT COLUMN
# ------------------------------------------------------

with left:

    st.subheader("🧑 Customer Information")

    age = st.slider(
        "Age",
        min_value=18,
        max_value=65,
        value=30
    )

    bmi = st.slider(
        "BMI",
        min_value=10.0,
        max_value=50.0,
        value=25.0,
        step=0.1
    )

    children = st.number_input(
        "Children",
        min_value=0,
        max_value=10,
        value=0,
        step=1
    )

    smoker = st.selectbox(
        "Smoker",
        ["No", "Yes"]
    )

    region = st.selectbox(
        "Region",
        [
            "Northwest",
            "Northeast",
            "Southeast",
            "Southwest"
            
        ]
    )

    st.write("")

    predict = st.button(
        "🚀 Predict Insurance Charges",
        use_container_width=True
    )

# ------------------------------------------------------
# RIGHT COLUMN
# ------------------------------------------------------

with right:

    st.subheader("📊 Model Summary")

    st.metric(
        "Best Model",
        "Gradient Boosting"
    )

    st.metric(
        "R² Score",
        "89.72%"
    )

    st.metric(
        "Dataset",
        "1338 Rows"
    )

    st.metric(
        "Features",
        "7"
    )

    st.success("✅ Ready for Prediction")

st.divider()
# -------------------------------
# Sidebar
# -------------------------------

with st.sidebar:

    st.title("📊 Dashboard")

    st.markdown("---")

    st.success("Model Status : Online")

    st.info("""
Model Used

✅ Gradient Boosting Regressor
""")

    st.markdown("---")

    st.write("### Technologies")

    st.write("• Python")

    st.write("• Streamlit")

    st.write("• Scikit-Learn")

    st.write("• Pandas")

    st.write("• NumPy")

    st.write("• Joblib")

    st.markdown("---")

    st.caption("Version 1.0")
if predict:

    is_smoker = 1 if smoker == "Yes" else 0

    region_northwest = 0
    region_southeast = 0
    region_southwest = 0

    if region == "Northwest":
        region_northwest = 1

    elif region == "Southeast":
        region_southeast = 1

    elif region == "Southwest":
        region_southwest = 1

    features = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "children": children,
        "is_smoker": is_smoker,
        "region_northwest": region_northwest,
        "region_southeast": region_southeast,
        "region_southwest": region_southwest
    }])

    cols = ["age", "bmi", "children"]

    features[cols] = scaler.transform(features[cols])

    with st.spinner("🧠 AI is analyzing your profile..."):
      time.sleep(1)
      
      progress = st.progress(0)
      for i in range(100):
         time.sleep(0.01)
         progress.progress(i+1)
      prediction = model.predict(features)[0]
    progress.empty()
    st.markdown("## 🎯 Prediction Result")
    if prediction < 10000:

       st.success("🟢 Low Insurance Cost")

    elif prediction < 30000:

       st.warning("🟡 Moderate Insurance Cost")

    else:

      st.error("🔴 High Insurance Cost")
      
    st.write("### Customer Summary")

    summary = pd.DataFrame({

    "Feature":[
        "Age",
        "BMI",
        "Children",
        "Smoker",
        "Region"
    ],

    "Value":[
        str(age),
        str(bmi),
        str(children),
        str(is_smoker),
        str(region)
    ]

 })

    st.table(summary)
    st.info("📈 Model Performance (R²): 89.72%")
    st.markdown(f"""
    <div style="
    background:#1e293b;
    padding:25px;
    border-radius:20px;
    text-align:center;
  ">

  <h2 style="color:white;">
  ₹ {prediction:,.2f}
  </h2>

  <p style="color:#94a3b8;">
  Estimated Medical Insurance Cost
  </p>

  </div>
  """,unsafe_allow_html=True)
st.divider()

st.caption(
   """
    Made with using

    Streamlit • Scikit-Learn • Python

    By Touheed
    """
)