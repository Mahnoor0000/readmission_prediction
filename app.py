import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import random
import os
import csv
from datetime import datetime
from lime.lime_tabular import LimeTabularExplainer

st.set_page_config(page_title="Readmission Explainability Study", layout="wide")

# ---------- load saved artifacts ----------
xgb_model = joblib.load('xgb_model.pkl')
encoders = joblib.load('encoders.pkl')
cat_cols = joblib.load('cat_cols.pkl')
X_train_lbl = joblib.load('X_train_lbl.pkl')
defaults_raw = joblib.load('defaults_raw.pkl')

feature_order = X_train_lbl.columns.tolist()
cat_col_indices = [feature_order.index(c) for c in cat_cols]

# lime explainer, built once
lime_explainer = LimeTabularExplainer(
    X_train_lbl.values,
    feature_names=feature_order,
    categorical_features=cat_col_indices,
    class_names=['not readmitted', 'readmitted<30'],
    mode='classification',
    random_state=42
)

# ---------- plain language descriptions for features ----------
FEATURE_DESCRIPTIONS = {
    'number_inpatient': 'how many times the patient was hospitalized before',
    'discharge_disposition_id': 'where the patient was discharged to',
    'diag_1_cat': "the patient's primary diagnosis category",
    'diag_2_cat': "the patient's secondary diagnosis category",
    'diag_3_cat': "the patient's third diagnosis category",
    'age': "the patient's age group",
    'time_in_hospital': 'how many days the patient stayed in hospital',
    'num_lab_procedures': 'how many lab tests were run',
    'num_procedures': 'how many other procedures were performed',
    'num_medications': 'how many medications the patient was given',
    'number_diagnoses': 'how many diagnoses were recorded',
    'number_outpatient': 'how many outpatient visits the patient had before',
    'number_emergency': 'how many ER visits the patient had before',
    'race': "the patient's race",
    'gender': "the patient's gender",
    'admission_type_id': 'the reason for this admission',
    'admission_source_id': 'where the patient was admitted from',
    'diabetesMed': 'whether the patient is on diabetes medication',
    'change': "whether the patient's medication was changed during this visit",
    'insulin': "the patient's insulin dosage change",
}

def describe_feature(col):
    if col in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[col]
    # fallback: turn "some_column_name" into "some column name"
    return col.replace('_', ' ')

def build_sentence(col, contribution):
    desc = describe_feature(col)
    if contribution > 0:
        return f"- {desc} — pushed the prediction **toward** readmission"
    else:
        return f"- {desc} — pushed the prediction **away from** readmission"

def shap_to_text(shap_row, feature_names, n=5):
    vals = shap_row.values
    idx_sorted = np.argsort(np.abs(vals))[::-1][:n]
    lines = []
    for i in idx_sorted:
        lines.append(build_sentence(feature_names[i], vals[i]))
    return "\n".join(lines)

def extract_feature_name(feat_str, feature_names):
    # feat_str can look like "number_inpatient > 2.00" (feature first)
    # or "0.00 < number_outpatient <= 1.00" (feature in the middle) - search
    # for the actual column name instead of assuming it's the first token.
    # check longest names first so short names can't wrongly match inside longer ones
    for name in sorted(feature_names, key=len, reverse=True):
        if name in feat_str:
            return name
    return feat_str.split(' ')[0]  # fallback, shouldn't normally hit this

def lime_to_text(exp, feature_names, n=5):
    lines = []
    for feat_str, weight in exp.as_list(label=1)[:n]:
        col = extract_feature_name(feat_str, feature_names)
        lines.append(build_sentence(col, weight))
    return "\n".join(lines)

# ---------- form ----------
st.sidebar.subheader("Admin")
if os.path.isfile('evaluations.csv'):
    with open('evaluations.csv', 'rb') as f:
        st.sidebar.download_button("Download evaluations.csv", f, file_name="evaluations.csv")
else:
    st.sidebar.write("No evaluations yet.")

st.title("Hospital Readmission Prediction — Explainability Study")
st.write("Enter patient details below. The system will predict readmission risk and show two explanations, labeled A and B, without revealing which method produced each.")

with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.selectbox("Age group", sorted(encoders['age'].classes_))
        gender = st.selectbox("Gender", encoders['gender'].classes_)
        race = st.selectbox("Race", encoders['race'].classes_)
        time_in_hospital = st.slider("Days in hospital", 1, 14, 4)
        num_lab_procedures = st.slider("Number of lab procedures", 0, 120, 40)
        num_procedures = st.number_input("Number of procedures", min_value=0, max_value=6, value=1, step=1)
        num_medications = st.slider("Number of medications", 1, 80, 15)

    with col2:
        number_outpatient = st.slider("Prior outpatient visits", 0, 40, 0)
        number_emergency = st.slider("Prior emergency visits", 0, 40, 0)
        number_inpatient = st.slider("Prior inpatient visits", 0, 20, 0)
        number_diagnoses = st.slider("Number of diagnoses", 1, 16, 7)
        diag_1_cat = st.selectbox("Primary diagnosis category", sorted(encoders['diag_1_cat'].classes_))
        diabetesMed = st.selectbox("On diabetes medication?", encoders['diabetesMed'].classes_)
        insulin = st.selectbox("Insulin dosage change", encoders['insulin'].classes_)

    submitted = st.form_submit_button("Predict and Explain")

if submitted:
    # start from the most common value for every column, then override the ones shown above
    row = defaults_raw.copy()
    row.update({
        'age': age, 'gender': gender, 'race': race,
        'time_in_hospital': time_in_hospital, 'num_lab_procedures': num_lab_procedures,
        'num_procedures': num_procedures, 'num_medications': num_medications,
        'number_outpatient': number_outpatient, 'number_emergency': number_emergency,
        'number_inpatient': number_inpatient, 'number_diagnoses': number_diagnoses,
        'diag_1_cat': diag_1_cat, 'diabetesMed': diabetesMed, 'insulin': insulin,
    })

    # encode using the same label encoders used during training
    encoded_row = {}
    for col in feature_order:
        val = row[col]
        if col in cat_cols:
            encoded_row[col] = encoders[col].transform([str(val)])[0]
        else:
            encoded_row[col] = val

    input_df = pd.DataFrame([encoded_row])[feature_order]

    pred = xgb_model.predict(input_df)[0]
    prob = xgb_model.predict_proba(input_df)[0][1]

    st.subheader("Prediction")
    if pred == 1:
        st.error(f"Predicted: readmission within 30 days (probability: {prob:.2f})")
    else:
        st.success(f"Predicted: no readmission within 30 days (probability: {prob:.2f})")

    # SHAP explanation
    shap_explainer = shap.TreeExplainer(xgb_model)
    shap_values = shap_explainer(input_df)
    shap_text = shap_to_text(shap_values[0], feature_order)

    # LIME explanation
    lime_exp = lime_explainer.explain_instance(
        input_df.values[0], xgb_model.predict_proba, num_features=5, labels=[1]
    )
    lime_text = lime_to_text(lime_exp, feature_order)

    # blind the two explanations
    methods = [('SHAP', shap_text), ('LIME', lime_text)]
    random.shuffle(methods)
    label_a_method, explanation_a = methods[0]
    label_b_method, explanation_b = methods[1]

    st.session_state['label_a_method'] = label_a_method
    st.session_state['label_b_method'] = label_b_method
    st.session_state['explanation_a'] = explanation_a
    st.session_state['explanation_b'] = explanation_b
    st.session_state['prediction'] = int(pred)
    st.session_state['probability'] = float(prob)
    st.session_state['show_explanations'] = True

if st.session_state.get('show_explanations'):
    st.subheader("Explanation A")
    st.markdown(st.session_state['explanation_a'])

    st.subheader("Explanation B")
    st.markdown(st.session_state['explanation_b'])

    st.subheader("Your Evaluation")
    with st.form("eval_form"):
        better = st.radio("Which explanation is better at explaining this prediction?", ["Explanation A", "Explanation B"])
        comments = st.text_area("Any comments (optional)")
        eval_submitted = st.form_submit_button("Submit Evaluation")

    if eval_submitted:
        row_out = {
            'timestamp': datetime.now().isoformat(),
            'prediction': st.session_state['prediction'],
            'probability': st.session_state['probability'],
            'label_a_method': st.session_state['label_a_method'],
            'label_b_method': st.session_state['label_b_method'],
            'better': better,
            'comments': comments,
        }

        file_exists = os.path.isfile('evaluations.csv')
        with open('evaluations.csv', 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row_out.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_out)

        st.success("Evaluation saved. Thank you!")
        st.session_state['show_explanations'] = False