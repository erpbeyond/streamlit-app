# Readmission demo app (teaching only)
# Run on your computer with:  streamlit run app.py

from pathlib import Path

import pandas as pd
import streamlit as st

# ---------- Settings ----------
MODEL_FILE = Path(__file__).parent / "models_part3.pkl"   # keep it next to app.py
OUTPUTS = Path(__file__).parent / "outputs"           # copy of 03_outputs from Drive
MAX_DAYS = 8.625   # cap used in cleaning (notebook 01); update if you retrain on new data

# Page title and browser tab (must be the first Streamlit command)
st.set_page_config(page_title="Readmission Demo", page_icon="🏥", layout="wide")


# ---------- Load the saved models (done once, then remembered) ----------
@st.cache_resource
def load_models():
    # Only open pickle files you created yourself
    return pd.read_pickle(MODEL_FILE)


# ---------- Prepare one patient the same way as the training data ----------
def prepare(age, bmi, heart_rate, days, blood):
    row = {column: 0 for column in saved["columns"]}      # start with all zeros
    row["Age"] = age
    row["BMI"] = bmi
    row["Heart_Rate"] = heart_rate
    row["Admitted_Days"] = min(days, MAX_DAYS)            # same cap as in cleaning

    # Same age bands as in notebook 01
    group = "Under 40" if age < 40 else "40-59" if age < 60 else "60+"

    # Switch on the matching 0/1 columns
    for name in (f"Blood_Type_{blood}", f"Age_Group_{group}"):
        if name in row:
            row[name] = 1

    # Same column order and same scaler as training
    X = pd.DataFrame([row])[saved["columns"]]
    X = X.astype({c: float for c in saved["num_cols"]})
    X[saved["num_cols"]] = saved["scaler"].transform(X[saved["num_cols"]])
    return X


# Returns (yes/no answer, model score for "readmitted")
def predict(name, X):
    model = models[name]
    return int(model.predict(X)[0]), float(model.predict_proba(X)[0, 1])


# ---------- Tab 1: prediction ----------
def show_prediction():
    global saved, models
    if not MODEL_FILE.exists():
        st.error("models_part3.pkl not found. Put it in the same folder as app.py.")
        return
    try:
        saved = load_models()
    except Exception as error:     # usually a different scikit-learn version from Colab
        st.error(f"The model could not be loaded. Install the same library versions as Colab. ({error})")
        return
    models = saved["models"]       # the four trained models, by name
    # Blood types come from the training columns, e.g. "Blood_Type_O+" -> "O+"
    blood_types = [c.replace("Blood_Type_", "") for c in saved["columns"] if c.startswith("Blood_Type_")]

    # The end user chooses the algorithm; the result updates at once
    choice = st.selectbox("Choose an algorithm", list(models))

    # Inputs in two columns for a tidy layout
    st.subheader("Patient details")
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age (years)", 0, 110, 50)
        bmi = st.number_input("BMI", 10.0, 80.0, 26.0, step=0.1)
        blood = st.selectbox("Blood type", blood_types)
    with right:
        heart_rate = st.number_input("Heart rate (bpm)", 20, 250, 80)
        days = st.number_input("Admitted days", 0, 365, 4)

    X = prepare(age, bmi, heart_rate, days, blood)

    # Result of the selected algorithm
    st.subheader(f"Result: {choice}")
    answer, score = predict(choice, X)
    if answer == 1:
        st.warning("Likely to be readmitted")
    else:
        st.success("Not likely to be readmitted")
    st.metric("Model score for readmission", f"{score:.0%}")
    st.progress(score)
    st.caption("The score comes from the model and is not a calibrated clinical risk.")

    # The same patient across all four algorithms
    with st.expander("Compare all algorithms"):
        rows = []
        for name in models:
            a, s = predict(name, X)
            rows.append({"Algorithm": name, "Prediction": "Readmitted" if a else "Not readmitted", "Score": f"{s:.0%}"})
        st.table(pd.DataFrame(rows).set_index("Algorithm"))
        st.caption("Models can disagree, especially when trained on little data.")


# ---------- Other tabs: show the charts and tables saved by the notebooks ----------
def show_folder(folder):
    path = OUTPUTS / folder
    files = sorted(path.glob("*.png")) + sorted(path.glob("*.csv"))   # charts first, then tables
    if not files:
        st.info(f"No files yet. Copy them into outputs/{folder}")
        return
    for file in files:
        st.subheader(file.stem.replace("_", " ").capitalize())        # file name as heading
        if file.suffix == ".png":
            st.image(str(file))
        else:
            if file.name == "ten_splits_average.csv":                 # this table has two header rows
                table = pd.read_csv(file, header=[0, 1], index_col=0)
                table.columns = [" ".join(c) for c in table.columns]
                table = table.reset_index()
            else:
                table = pd.read_csv(file)
            st.dataframe(table, hide_index=True)
        # Let the user save any file for the report
        st.download_button("Download " + file.name, file.read_bytes(), file.name, key=f"{folder}/{file.name}")


# ---------- Screen ----------
st.title("🏥 30-Day Readmission Demo")
st.caption("Teaching demo trained on a very small sample. Not for clinical use. Do not enter real patient data.")

# Tab name -> folder inside outputs
PAGES = {"Data cleaning": "01_cleaning", "Training data": "02_training_ready",
         "Model comparison": "03_models", "Imbalance and SMOTE": "04_imbalance"}

tabs = st.tabs(["Predict"] + list(PAGES))
with tabs[0]:
    show_prediction()
for tab, folder in zip(tabs[1:], PAGES.values()):
    with tab:
        show_folder(folder)
