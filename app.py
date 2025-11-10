import streamlit as st
import pandas as pd
from joblib import load

# === CONFIGURASI PAGE ===
st.set_page_config(page_title="Income Prediction", layout="centered")

# === CSS CUSTOM STYLE ===
st.markdown("""
    <style>
    /* Background dan font */
    body, .stApp {
        background-color: #0e1117;
        color: #FFFFFF;
        font-family: 'Helvetica Neue', sans-serif;
    }

    /* Judul utama */
    .title {
        font-size: 36px;
        font-weight: 700;
        background: linear-gradient(90deg, #ff00cc, #3333ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }

    /* Deskripsi */
    .description {
        text-align: center;
        font-size: 16px;
        color: #BBBBBB;
        margin-bottom: 1.5rem;
    }
    /* Tombol Prediksi */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #ff00cc, #3333ff);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 12px;
        font-size: 18px;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s ease-in-out;
    }
    div.stButton > button:first-child:hover {
        transform: scale(1.02);
        box-shadow: 0 0 12px rgba(255, 0, 200, 0.5);
    }

    /* Kotak hasil */
    .result-box {
        background-color: #112;
        padding: 1rem;
        border-radius: 10px;
        margin-top: 1.2rem;
        color: white;
    }

    .success {
        background-color: #006400;
        padding: 0.6rem;
        border-radius: 8px;
        text-align: center;
        font-weight: 600;
    }

    .warning {
        background-color: #803030;
        padding: 0.6rem;
        border-radius: 8px;
        text-align: center;
        font-weight: 600;
    }

    /* === Label input dan selectbox jadi putih === */
    label, .stNumberInput label, .stSelectbox label {
        color: #FFFFFF !important;
        font-weight: 500 !important;
    }

""", unsafe_allow_html=True)

# === LOAD MODEL ===
@st.cache_resource
def load_artifacts():
    model = load('BUNO_model_lgbm.joblib')
    feature_columns = load('feature_columns.joblib')
    return model, feature_columns

model, feature_columns = load_artifacts()

# === TITLE ===
st.markdown("<div class='title'>Income Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='description'>Predict whether a person earns more than 50K USD per year based on demographic data.</div>", unsafe_allow_html=True)
st.divider()

# === INPUT FORM ===
with st.container():
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 0, 100, 35)
        final_weight = st.number_input("Final Weight (fnlwgt)", 10000, 1500000, 200000)
        education_num = st.number_input("Education-num", 1, 16, 13)
        hours_per_week = st.number_input("Hours per week", 1, 99, 40)
        gender = st.selectbox("Sex", ['Male', 'Female'])
        race = st.selectbox("Race", [
            'White', 'Black', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo', 'Other'
        ])

    with col2:
        workclass = st.selectbox("Workclass", [
            'Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov',
            'Local-gov', 'State-gov', 'Without-pay', 'Never-worked'
        ])
        marital_status = st.selectbox("Marital Status", [
            'Never-married', 'Married-civ-spouse', 'Divorced', 'Separated', 'Widowed'
        ])
        occupation = st.selectbox("Occupation", [
            'Tech-support', 'Craft-repair', 'Other-service', 'Sales', 'Exec-managerial',
            'Prof-specialty', 'Handlers-cleaners', 'Machine-op-inspct', 'Adm-clerical',
            'Farming-fishing', 'Transport-moving', 'Priv-house-serv', 'Protective-serv',
            'Armed-Forces'
        ])
        relationship = st.selectbox("Relationship", [
            'Wife', 'Own-child', 'Husband', 'Not-in-family', 'Other-relative', 'Unmarried'
        ])
        capital_gain = st.number_input("Capital Gain", 0, 99999, 0)
        capital_loss = st.number_input("Capital Loss", 0, 4356, 0)


st.divider()

# === BAGIAN TOMBOL & TEKS BAWAH ===

# CSS biar tombol & teks sejajar rapi
st.markdown("""
    <style>
    /* Tombol gradasi full width */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #ff007f, #6a5acd);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        font-size: 18px;
        font-weight: 600;
        width: 100% !important;
        text-align: center;
        margin: auto;
        transition: all 0.3s ease-in-out;
    }
    div.stButton > button:first-child:hover {
        transform: scale(1.02);
        box-shadow: 0 0 12px rgba(255, 0, 200, 0.4);
    }

    /* Kotak teks biru di bawah tombol */
    .info-box {
        background-color: #0b213f;
        color: white;
        padding: 10px;
        border-radius: 8px;
        text-align: center;
        width: 100% !important;
        margin-top: 10px;
        font-size: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# Tombol Predict
if st.button("Predict", use_container_width=True):
    new_data = pd.DataFrame([{
        'Age': age,
        'Workclass': workclass,
        'Final Weight': final_weight,
        'EducationNum': education_num,
        'Marital Status': marital_status,
        'Occupation': occupation,
        'Relationship': relationship,
        'Race': race,
        'Gender': gender,
        'Capital Gain': capital_gain,
        'capital loss': capital_loss,
        'Hours per Week': hours_per_week
    }])

    new_data_encoded = pd.get_dummies(new_data)
    new_data_prepared = new_data_encoded.reindex(columns=feature_columns, fill_value=0)

    try:
        prob = model.predict_proba(new_data_prepared)[:, 1][0]
        pred = model.predict(new_data_prepared)[0]

        st.markdown("<div class='result-box'>", unsafe_allow_html=True)
        st.subheader("Result")
        if pred == 1:
            st.markdown("<div class='success'>Prediction: Income > 50K USD</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='warning'>Prediction: Income ≤ 50K USD</div>", unsafe_allow_html=True)
        st.write(f"**Prob >50K:** {prob:.3f}")
        st.markdown("</div>", unsafe_allow_html=True)

    except Exception as e:
        st.error("ERROR.")
        st.text(e)
else:
    st.markdown('<div class="info-box">Isi form lalu klik <b>Predict.</b></div>', unsafe_allow_html=True)

st.divider()


# === FOOTER ===
st.markdown("""
    <style>
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        text-align: center;
        color: #aaaaaa;
        font-size: 14px;
        padding: 10px 0;
        background-color: #0e1117;
        border-top: 1px solid #222;
    }
    </style>
    <div class="footer">
        © 2025 BUNO Team
    </div>
""", unsafe_allow_html=True)

