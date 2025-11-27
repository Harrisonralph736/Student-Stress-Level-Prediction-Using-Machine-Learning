# app.py
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------
# Config / paths
# -------------------------
DATA_PATH = "data/StressLevelDataset.csv"   # <- dataset path you provided
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_stress_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# -------------------------
# Helpers
# -------------------------
@st.cache_resource
def load_dataset(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def train_and_save_rf(X_train, y_train, X_test, y_test):
    # quick grid for reasonable tuning; adjust as needed
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'bootstrap': [True, False]
    }
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    grid = GridSearchCV(rf, param_grid=param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    return best, grid

def ensure_model(df):
    """Load existing model/scaler if present, otherwise train and save them."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    feature_cols = df.drop(columns="stress_level").columns.tolist()
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        trained = True
        grid_search = None
        test_metrics = None
    else:
        # Train quickly on dataset
        X = df[feature_cols]
        y = df["stress_level"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model, grid_search = train_and_save_rf(X_train_scaled, y_train, X_test_scaled, y_test)

        # Save model and scaler
        joblib.dump(model, MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)

        # Evaluate
        y_pred = model.predict(X_test_scaled)
        test_metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "classification_report": classification_report(y_test, y_pred, digits=4)
        }
        trained = True

    return trained, model, scaler, feature_cols, grid_search, test_metrics

# -------------------------
# Main app
# -------------------------
st.set_page_config(page_title="Student Stress Level Predictor", layout="wide")
st.title("🎓 Student Stress Level Predictor")

# load dataset
try:
    df = load_dataset(DATA_PATH)
except Exception as e:
    st.error(f"Could not load dataset at `{DATA_PATH}`: {e}")
    st.stop()

st.markdown(f"**Dataset loaded:** `{DATA_PATH}` — {df.shape[0]} rows × {df.shape[1]} columns")

# Ensure target exists
if "stress_level" not in df.columns:
    st.error("Target column `stress_level` not found in dataset.")
    st.stop()

# load or train model
with st.spinner("Loading (or training) model... this may take a moment if training is required"):
    trained, model, scaler, feature_cols, grid_search, test_metrics = ensure_model(df)

# Show model test metrics if available
if test_metrics is not None:
    st.subheader("Model test metrics (from initial training)")
    st.write(f"**Accuracy:** {test_metrics['accuracy']:.4f}")
    st.text("Classification report:")
    st.text(test_metrics["classification_report"])
    cm = test_metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# Sidebar inputs
st.sidebar.header("Input features")
st.sidebar.write("Set the feature values to predict stress level for a student.")

# Build input widgets dynamically from dataset stats
feature_stats = {}
for c in feature_cols:
    col_series = df[c].dropna()
    feature_stats[c] = {
        "min": float(col_series.min()),
        "max": float(col_series.max()),
        "mean": float(col_series.mean()),
        "median": float(col_series.median())
    }

# Create input form
with st.form("input_form"):
    user_vals = {}
    for c in feature_cols:
        s = feature_stats[c]
        min_v, max_v = s["min"], s["max"]
        median_v = s["median"]
        # if small integer range, use selectbox
        if (max_v - min_v) <= 10 and float(min_v).is_integer() and float(max_v).is_integer():
            opts = list(range(int(min_v), int(max_v)+1))
            default = int(median_v) if int(median_v) in opts else opts[0]
            user_vals[c] = st.sidebar.selectbox(c, opts, index=opts.index(default))
        else:
            step = (max_v - min_v) / 100 if (max_v - min_v) != 0 else 0.1
            user_vals[c] = st.sidebar.slider(c, min_value=float(np.floor(min_v)), max_value=float(np.ceil(max_v)),
                                             value=float(round(s["mean"], 2)), step=float(round(step, 4)) if step>0 else 0.01)

    submitted = st.form_submit_button("Predict stress level")

# Show input preview
st.subheader("Input preview")
input_df = pd.DataFrame([user_vals])
st.dataframe(input_df.T)

# Predict
if submitted:
    try:
        # scale
        X_input_scaled = scaler.transform(input_df[feature_cols])
        pred = model.predict(X_input_scaled)
        st.subheader("Prediction")
        st.write(f"Predicted `stress_level`: **{int(pred[0])}**")

        # probabilities if available
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_input_scaled)[0]
            proba_df = pd.DataFrame(proba.reshape(1, -1), columns=[f"Class_{c}" for c in model.classes_])
            st.write("Class probabilities:")
            st.dataframe(proba_df.T.rename(columns={0:"probability"}))

        # feature importances
        if hasattr(model, "feature_importances_"):
            fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
            st.subheader("Top feature importances")
            st.bar_chart(fi.head(10))

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# Option: allow user to upload their CSV to predict multiple rows
st.sidebar.header("Batch prediction (optional)")
uploaded_file = st.sidebar.file_uploader("Upload CSV with same feature columns", type=["csv"])
if uploaded_file is not None:
    try:
        df_upload = pd.read_csv(uploaded_file)
        missing = set(feature_cols) - set(df_upload.columns)
        if missing:
            st.sidebar.error(f"Uploaded file is missing columns: {missing}")
        else:
            X_u = df_upload[feature_cols]
            X_u_scaled = scaler.transform(X_u)
            preds = model.predict(X_u_scaled)
            df_upload["predicted_stress_level"] = preds
            st.subheader("Batch prediction results (first 20 rows)")
            st.dataframe(df_upload.head(20))
            # allow download
            csv = df_upload.to_csv(index=False).encode('utf-8')
            st.download_button("Download predictions CSV", data=csv, file_name="stress_predictions.csv", mime="text/csv")
    except Exception as e:
        st.sidebar.error(f"Failed to process uploaded file: {e}")

st.caption("Model: Random Forest (GridSearch tuned if no saved model was found).")
