import streamlit as st
import pickle
import pandas as pd
import plotly.express as px

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Sales Prediction App",
    page_icon="📈",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg,#0f172a,#111827);
}
h1,h2,h3 {
    color:white;
}
.stButton > button {
    background: linear-gradient(90deg,#2563eb,#06b6d4);
    color:white;
    border:none;
    border-radius:10px;
    height:50px;
    width:100%;
    font-size:22px;
    font-weight:bold;
}
.stButton > button:hover {
    background: linear-gradient(90deg,#1d4ed8,#0891b2);
}
.result-box {
    background:#14532d;
    padding:18px;
    border-radius:12px;
    color:#22c55e;
    font-size:30px;
    text-align:center;
    font-weight:bold;
}
.sidebar .sidebar-content {
    background:#111827;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("sales_model.pkl", "rb"))

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Controls")
st.sidebar.write("Adjust budgets here")

tv = st.sidebar.slider("📺 TV Budget", 0, 500, 100)
radio = st.sidebar.slider("📻 Radio Budget", 0, 100, 20)
news = st.sidebar.slider("📰 Newspaper Budget", 0, 100, 10)

# ---------------- MAIN TITLE ----------------
st.title("📈 Sales Prediction Dashboard")
st.write("### Predict Product Sales Using Advertising Budgets")

st.info("Model Accuracy: 89.94%")

# ---------------- BUTTON ----------------
if st.button("🚀 Predict Sales"):

    # Input Data
    data = pd.DataFrame(
        [[tv, radio, news]],
        columns=["TV", "Radio", "Newspaper"]
    )

    # Prediction
    result = model.predict(data)

    # Result Box
    st.markdown(f"""
    <div class="result-box">
        Predicted Sales = {result[0]:.2f}
    </div>
    """, unsafe_allow_html=True)

    # ---------------- CHARTS ----------------
    col1, col2 = st.columns(2)

    chart = pd.DataFrame({
        "Channel": ["TV", "Radio", "Newspaper"],
        "Budget": [tv, radio, news]
    })

    with col1:
        st.subheader("📊 Budget Comparison")
        st.bar_chart(chart.set_index("Channel"))

    with col2:
        st.subheader("🥧 Budget Distribution")
        fig = px.pie(
            chart,
            names="Channel",
            values="Budget",
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("Made by Kashish using Python + Machine Learning + Streamlit")