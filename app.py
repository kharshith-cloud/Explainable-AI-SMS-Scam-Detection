import plotly.graph_objects as go
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------
# LOAD SAVED FILES
# ---------------------------
accuracy = joblib.load("accuracy.pkl")
cm = joblib.load("confusion_matrix.pkl")
model = joblib.load("scam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(page_title="AI Scam Detection", layout="wide")

# ---------------------------
# DARK MODE CSS
# ---------------------------
st.markdown("""
<style>
body { background-color: #0e1117; color: #ffffff; }
.stApp { background-color: #0e1117; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0b1220 !important;
    border-right: 1px solid #1f2937;
}
section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Title */
.big-title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
    background: linear-gradient(90deg, #00f5ff, #7b2ff7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow: 0px 0px 25px rgba(0, 245, 255, 0.4);
}

.subtitle {
    text-align: center;
    color: #9ca3af;
    margin-bottom: 40px;
}

/* Result Card */
.result-card {
    padding: 25px;
    border-radius: 14px;
    background-color: #161b22;
    margin-top: 5px;
    box-shadow: 0px 0px 25px rgba(0, 245, 255, 0.1);
    animation: fadeIn 0.6s ease-in-out;
}

@keyframes fadeIn {
    from {opacity: 0; transform: translateY(10px);}
    to {opacity: 1; transform: translateY(0);}
}

/* Verdict */
.safe-box {
    background-color: #0b2f26;
    padding: 20px 26px;
    border-radius: 12px;
    color: #00ffae;
    font-weight: 700;
    font-size: 22px;
    border-left: 3px solid #00ffae;
    box-shadow: 0 0 10px rgba(0, 255, 174, 0.08);
}

.spam-box {
    background-color: #2a0a0d;
    padding: 20px 26px;
    border-radius: 12px;
    color: #ff5c74;
    font-weight: 700;
    font-size: 22px;
    border-left: 3px solid #ff5c74;
    box-shadow: 0 0 10px rgba(255, 92, 116, 0.08);
}

/* Risk */
.risk-high { color: #ff4d6d; font-weight: bold; }
.risk-medium { color: #ffc107; font-weight: bold; }
.risk-low { color: #00ffae; font-weight: bold; }

/* Button */
div.stButton > button {
    background: linear-gradient(90deg, #00f5ff, #7b2ff7);
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    padding: 8px 20px;
    transition: 0.3s ease;
}
div.stButton > button:hover {
    transform: scale(1.05);
}

/* Expander */
details {
    background-color: #111827 !important;
    border-radius: 10px;
    padding: 10px;
    box-shadow: 0px 0px 15px rgba(0,245,255,0.08);
}
details summary {
    color: white !important;
    font-weight: 600;
}

/* FIXED LABEL SIZE */
label {
    color: #b3bac5 !important;
    font-size: 18px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------
# HEADER
# ---------------------------
st.markdown("<div class='big-title'>🛡 Explainable AI Scam Detection</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-powered risk assessment for modern SMS scams</div>", unsafe_allow_html=True)

# ---------------------------
# SIDEBAR
# ---------------------------
st.sidebar.markdown("## ⚙ Model Information")
st.sidebar.markdown("---")
st.sidebar.write("Algorithm: Logistic Regression")
st.sidebar.write("Vectorizer: TF-IDF")
st.sidebar.write("Dataset: SMS Spam + Modern Augmentation")
st.sidebar.write("Explainability: Feature Weight Analysis")
st.sidebar.write(f"Model Accuracy: {accuracy*100:.2f}%")

# ---------------------------
# INPUT SECTION
# ---------------------------
st.markdown("<h2 style='color:#ffffff;'>📩 Enter Message for Analysis</h2>", unsafe_allow_html=True)
user_input = st.text_area("Type your message below:")

if st.button("Analyze Message"):

    if user_input.strip() != "":

        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)
        probability = model.predict_proba(input_vector)
        spam_prob = probability[0][1] * 100

        st.markdown("<div class='result-card'>", unsafe_allow_html=True)

        if prediction[0] == 1:
            st.markdown("<div class='spam-box'>🚨 FINAL VERDICT: This message is SPAM</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='safe-box'>✅ FINAL VERDICT: This message is SAFE</div>", unsafe_allow_html=True)

        risk_col1, risk_col2 = st.columns([1.5,1])

        with risk_col1:

            if spam_prob > 80:
                risk_text = "HIGH"
                risk_color = "#ff4d6d"
            elif spam_prob > 50:
                risk_text = "MEDIUM"
                risk_color = "#ffc107"
            else:
                risk_text = "LOW"
                risk_color = "#00ffae"

            st.markdown(f"""
            <div style="
                display:flex;
                align-items:center;
                height:140px;
                font-size:28px;
                letter-spacing: 0.5px;
                font-weight:700;
                margin-top:20px;
                color:{risk_color};
            ">
                🔎 RISK LEVEL : {risk_text}
            </div>
            """, unsafe_allow_html=True)

        with risk_col2:

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=spam_prob,
                number={'suffix': "%", 'font': {'size': 22}},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#00f5ff", 'thickness': 0.25},
                    'steps': [
                        {'range': [0, 40], 'color': "#063d2e"},
                        {'range': [40, 75], 'color': "#3d2e06"},
                        {'range': [75, 100], 'color': "#3d0c11"},
                    ],
                }
            ))

            fig.update_layout(
                paper_bgcolor="#0e1117",
                font={'color': "white"},
                margin=dict(l=10, r=10, t=30, b=20),
                height=160
            )

            st.plotly_chart(fig, use_container_width=True)

        if prediction[0] == 1:

            st.markdown("<h3 style='margin-top:10px; color:#00f5ff; font-size:26px;'>🔍 Why was this marked as SPAM?</h3>", unsafe_allow_html=True)

            feature_names = vectorizer.get_feature_names_out()
            coefficients = model.coef_[0]
            input_words = user_input.lower().split()
            word_scores = {}

            for word in input_words:
                if word in feature_names:
                    index = list(feature_names).index(word)
                    score = coefficients[index]
                    if score > 0:
                        word_scores[word] = score

            sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)

            if sorted_words:
                for word, score in sorted_words[:5]:
                    st.markdown(
                        f"<p style='color:#ffffff; font-size:18px;'>• <span style='color:#ff4d6d; font-weight:600;'>{word}</span> — strong spam indicator</p>",
                        unsafe_allow_html=True
                    )
            else:
                st.markdown("<p style='color:#ffffff;'>No strong spam indicators detected.</p>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.warning("Please enter a message.")

# ---------------------------
# CONFUSION MATRIX
# ---------------------------
with st.expander("📊 View Model Performance (Confusion Matrix)"):

    st.markdown("### Confusion Matrix")

    fig, ax = plt.subplots()
    fig.patch.set_facecolor('#111827')
    ax.set_facecolor('#111827')

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Ham", "Spam"],
                yticklabels=["Ham", "Spam"],
                ax=ax)

    plt.xlabel("Predicted", color="white")
    plt.ylabel("Actual", color="white")
    ax.tick_params(colors='white')

    st.pyplot(fig)

    st.markdown("""
<p style="color:#ffffff; font-size:16px;">
<b>How to read this matrix:</b><br><br>
• Top Left → Correct Ham predictions<br>
• Top Right → Ham wrongly predicted as Spam (False Positives)<br>
• Bottom Left → Spam wrongly predicted as Ham (False Negatives)<br>
• Bottom Right → Correct Spam predictions
</p>
""", unsafe_allow_html=True)

# ---------------------------
# FOOTER
# ---------------------------
st.markdown("<hr style='border: 1px solid #1f2937;'>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align: center; padding: 10px; color: #6b7280; font-size: 13px;'>
    Explainable AI Scam Detection System · Built with Python, Scikit-Learn & Streamlit  
    <br>
    © 2026 Harshith K
</div>
""", unsafe_allow_html=True)