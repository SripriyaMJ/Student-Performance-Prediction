import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef2ff, #f5f3ff);
}
.block-container {
    max-width: 100%;
    padding: 2rem 4rem;
}
h1, h2, h3 {
    color: #253b80;
}
.hero {
    background: linear-gradient(120deg, #243b80, #7655d9);
    padding: 35px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 38px;
}
.hero p {
    color: #e0e7ff;
    font-size: 18px;
}
.card {
    background: white;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0 4px 15px #00000010;
    margin-bottom: 15px;
}
div.stButton > button {
    background: linear-gradient(90deg, #405de6, #7655d9);
    color: white;
    border-radius: 12px;
    height: 50px;
    width: 100%;
    font-size: 17px;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# Header
left, right = st.columns([1.3, 1])

with left:
    st.markdown("""
    <div class="hero">
        <h1>🎓 Student Performance AI</h1>
        <p>Smart learning insights and academic score prediction.</p>
        <h3 style="color:white">Learn Better. Perform Better.</h3>
    </div>
    """, unsafe_allow_html=True)

with right:
    st.image(
        "https://images.unsplash.com/photo-1434030216411-0b793f4b4173?w=1000",
        use_container_width=True
    )

st.title("📊 Student Dashboard")
st.write("Enter your academic details to estimate your exam performance.")

# Machine Learning Dataset
data = pd.DataFrame({
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "attendance": [50, 55, 60, 65, 70, 80, 90, 95],
    "previous_marks": [30, 35, 40, 50, 55, 65, 75, 85],
    "final_marks": [35, 40, 45, 55, 60, 70, 80, 90]
})

X = data[["study_hours", "attendance", "previous_marks"]]
y = data["final_marks"]

model = LinearRegression()
model.fit(X, y)

# Input section
st.markdown("### 📝 Academic Information")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown('<div class="card">📚 Study Hours</div>',
                unsafe_allow_html=True)
    hours = st.number_input(
        "Hours per day", 0, 12, 5
    )

with c2:
    st.markdown('<div class="card">📅 Attendance</div>',
                unsafe_allow_html=True)
    attendance = st.number_input(
        "Attendance percentage", 0, 100, 80
    )

with c3:
    st.markdown('<div class="card">📝 Previous Marks</div>',
                unsafe_allow_html=True)
    previous = st.number_input(
        "Previous exam score", 0, 100, 60
    )

st.write("")

predict = st.button("✨ PREDICT MY PERFORMANCE")

if predict:

    input_data = pd.DataFrame({
        "study_hours": [hours],
        "attendance": [attendance],
        "previous_marks": [previous]
    })

    prediction = model.predict(input_data)[0]
    prediction = float(np.clip(prediction, 0, 100))

    st.divider()
    st.header("🎯 Your Performance Report")

    # Score cards
    a, b, c = st.columns(3)

    with a:
        st.metric("Predicted Score", f"{prediction:.1f}/100")

    with b:
        st.metric("Previous Score", f"{previous}/100")

    with c:
        st.metric("Attendance", f"{attendance}%")

    # Score diagram
    st.subheader("📈 Performance Score Diagram")

    chart_data = pd.DataFrame({
        "Marks": [previous, prediction]
    }, index=["Previous Marks", "Predicted Marks"])

    st.bar_chart(chart_data, y="Marks", height=350)

    # Visual score indicator
    st.subheader("🏆 Your Estimated Score")
    st.progress(int(prediction))
    st.write(f"Your estimated score is {prediction:.1f} out of 100.")

    if prediction >= 75:
        st.success("Excellent prediction! Keep learning.")
    elif prediction >= 50:
        st.info("Good effort! Keep improving your learning.")
    else:
        st.warning("Consider getting extra academic support.")

    st.caption(
        "Educational demonstration using a small synthetic dataset. "
        "Results are illustrative, not real academic assessments."
    )

# Footer
st.divider()
st.markdown(
    "<center>🎓 Student Performance Prediction | "
    "Developed with Python, Streamlit & Machine Learning</center>",
    unsafe_allow_html=True
)