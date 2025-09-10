import streamlit as st
import pickle
import numpy as np
import pandas as pd

st.set_page_config(page_title="Chronic Kidney Disease Prediction")
st.write("# Chronic Kidney Disease Prediction")

@st.cache_resource
def load_model():
    model = pd.read_pickle("model.pkl")
    return model

@st.cache_resource
def load_label_encoder():
    le_encoder = pd.read_pickle("label_encoders.pickle")
    return le_encoder

@st.cache_resource
def load_scaler():
    scaler = pd.read_pickle("scaler.pickle")
    return scaler

def load_models():
    # Check if model is already cached
    if 'model' not in st.session_state:
        st.session_state.model = load_model()
    if 'le_encoder' not in st.session_state:
        st.session_state.le_encoder = load_label_encoder()
    if 'scaler' not in st.session_state:
        st.session_state.scaler = load_scaler()

load_models()

model = st.session_state.model
le_encoder = st.session_state.le_encoder
scaler = st.session_state.scaler

cat_cols_mapping = [
    {'gender': ['male', 'female']},
    {'pus_cell': ['normal', 'abnormal']},
    {'pus_cell_clumps': ['present', 'absent']},
    {'bacteria': ['present', 'absent']},
    {'hypertension': ['yes', 'no']},
    {'diabetes_mellitus': ['yes', 'no']},
    {'coronary_artery_disease': ['yes', 'no']},
    {'appetite': ['good', 'poor']},
    {'anemia': ['yes', 'no']},
    {'pedal_edema': ['yes', 'no']}
]

feature_order = [
    'age', 'gender', 'blood_pressure', 'specific_gravity', 'albumin',
    'sugar', 'pus_cell', 'pus_cell_clumps', 'bacteria',
    'blood_glucose_random', 'blood_urea', 'serum_creatinine',
    'sodium', 'potassium', 'hemoglobin', 'packed_cell_volume',
    'white_blood_cell_count', 'red_blood_cell_count',
    'hypertension', 'diabetes_mellitus', 'coronary_artery_disease',
    'appetite', 'anemia', 'pedal_edema'
]

num_cols_mapping = [
    {'age': {'min': 1, 'max': 90}},
    {'blood_pressure': {'min': 10.0, 'max': 200.0}},
    {'specific_gravity': {'min': 1.000, 'max': 1.050}},
    {'albumin': {'min': 0.0, 'max': 5.0}},
    {'sugar': {'min': 0.0, 'max': 5.0}},
    {'blood_glucose_random': {'min': 10.0, 'max': 500.0}},
    {'blood_urea': {'min': 0.0, 'max': 200.0}},
    {'serum_creatinine': {'min': 0.0, 'max': 10.0}},
    {'sodium': {'min': 100.0, 'max': 200.0}},
    {'potassium': {'min': 0.0, 'max': 5.0}},
    {'hemoglobin': {'min': 0.0, 'max': 20.0}},
    {'packed_cell_volume': {'min': 10.0, 'max': 80.0}},
    {'white_blood_cell_count': {'min': 1000, 'max': 20000}},
    {'red_blood_cell_count': {'min': 0.0, 'max': 10.0}}
]

def collect_inputs():
    inputs = {}

    # Collect categorical inputs
    for col_dict in cat_cols_mapping:        
        for col, options in col_dict.items():
            inputs[col] = st.sidebar.selectbox(f"Select {col.replace('_', ' ').title()}", options)

    # Collect numerical inputs
    for col_dict in num_cols_mapping:
        for col, range_dict in col_dict.items():
            average = (range_dict['min']+range_dict['max'])//2
            inputs[col] = st.sidebar.slider(
                f"Enter {col.replace('_', ' ').title()}",
                min_value=range_dict['min'],
                max_value=range_dict['max'],
                value=average
            )
    return inputs

st.sidebar.header("Enter Input Parameters")
inputs = collect_inputs()
input_df = pd.DataFrame([inputs])

st.header('Your Input Values:')
st.write(input_df)

def encode_and_transform(input_df):
    for col in [list(d.keys())[0] for d in cat_cols_mapping]:
        le = le_encoder[col]
        input_df[col] = le.transform(input_df[col])

    # Assuming scaler was fitted during training
    num_cols = [list(d.keys())[0] for d in num_cols_mapping]
    input_df[num_cols] = scaler.transform(input_df[num_cols])

    input_df = input_df[feature_order]
    return input_df

def map_prediction(prediction):
    st.header('The Prediction Is:')
    prediction = prediction[0]
    st.write(prediction)
    if prediction == 0:
        st.success("Chronic Kidney Disease Not Detected.")
    else:
        st.error("Chronic Kidney Disease Detected.")

if st.button("Predict"):
    input_df = encode_and_transform(input_df)
    prediction = model.predict(input_df)
    map_prediction(prediction)

