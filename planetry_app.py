import pickle
import streamlit as st
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------
# 1. Page Configuration & Model Loading
# ---------------------------------------------------------
st.set_page_config(
    page_title="Asteroid PHA & Diameter Predictor",
    page_icon="☄️",
    layout="wide"
)

@st.cache_resource
def load_models():
    base_dir = Path(__file__).parent
    try:
        with open(base_dir / "models.pkl", "rb") as file1:
            pha_model = pickle.load(file1)
        with open(base_dir / "models2.pkl", "rb") as file2:
            diameter_model = pickle.load(file2)
        return pha_model, diameter_model
    except FileNotFoundError:
        return None, None

pha_pipeline, diameter_pipeline = load_models()

# ---------------------------------------------------------
# 2. Header & Status Check
# ---------------------------------------------------------
st.title("☄️ Asteroid Hazard (PHA) & Diameter Prediction")
st.markdown(
    "Enter an asteroid's orbital and physical parameters below to classify whether it is a "
    "**Potentially Hazardous Asteroid (PHA)** and estimate its **diameter (km)**."
)

if pha_pipeline is None or diameter_pipeline is None:
    st.error(
        "⚠️ **Model files not found!** Please ensure `models.pkl` and "
        "`models2.pkl` are saved in the same folder as this script."
    )
    st.stop()

# ---------------------------------------------------------
# 3. User Input Form
# ---------------------------------------------------------
with st.form("asteroid_input_form"):
    st.subheader("Orbital & Physical Parameters")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        neo_choice = st.selectbox("Near-Earth Object (neo)", options=["Yes", "No"])
        neo = 1 if neo_choice == "Yes" else 0
        H = st.number_input("Absolute Magnitude (H)", value=20.5, step=0.1, format="%.2f")
        epoch = st.number_input("Epoch (JD)", value=2459000.5, step=100.0, format="%.1f")
        e = st.number_input("Eccentricity (e)", value=0.25, step=0.01, format="%.4f")

    with col2:
        a = st.number_input("Semi-Major Axis (a)", value=1.50, step=0.01, format="%.4f")
        q = st.number_input("Perihelion Distance (q)", value=1.10, step=0.01, format="%.4f")
        ad = st.number_input("Aphelion Distance (ad)", value=1.90, step=0.01, format="%.4f")
        i = st.number_input("Inclination (i)", value=10.0, step=0.1, format="%.2f")

    with col3:
        om = st.number_input("Ascending Node (om)", value=150.0, step=1.0, format="%.2f")
        w = st.number_input("Arg. of Perihelion (w)", value=180.0, step=1.0, format="%.2f")
        ma = st.number_input("Mean Anomaly (ma)", value=180.0, step=1.0, format="%.2f")
        n = st.number_input("Mean Motion (n)", value=0.50, step=0.01, format="%.4f")

    with col4:
        tp = st.number_input("Time of Perihelion (tp)", value=2459000.0, step=100.0, format="%.1f")
        per = st.number_input("Orbital Period (per)", value=670.0, step=10.0, format="%.2f")
        moid = st.number_input("Earth MOID (moid)", value=0.04, step=0.005, format="%.4f")
        rms = st.number_input("RMS Residual (rms)", value=0.40, step=0.05, format="%.3f")

    orbit_class = st.selectbox(
        "Orbit Class",
        options=["APO", "AST", "ATE", "CEN", "IEO", "IMB", "MBA", "MCA", "OMB", "TJN", "TNO"],
        help="Select the asteroid's orbital classification."
    )

    submitted = st.form_submit_button("Predict Asteroid Properties", use_container_width=True)

# ---------------------------------------------------------
# 4. Prediction & Results Display
# ---------------------------------------------------------
if submitted:
    input_data = {
            "neo": neo,
            "H": H,
            "epoch": epoch,
            "e": e,
            "a": a,
            "q": q,
            "i": i,
            "om": om,
            "w": w,
            "ma": ma,
            "ad": ad,
            "n": n,
            "tp": tp,
            "per": per,
            "moid": moid,
            "rms": rms,
            "class_APO": 1 if orbit_class == "APO" else 0,
            "class_AST": 1 if orbit_class == "AST" else 0,
            "class_ATE": 1 if orbit_class == "ATE" else 0,
            "class_CEN": 1 if orbit_class == "CEN" else 0,
            "class_IEO": 1 if orbit_class == "IEO" else 0,
            "class_IMB": 1 if orbit_class == "IMB" else 0,
            "class_MBA": 1 if orbit_class == "MBA" else 0,
            "class_MCA": 1 if orbit_class == "MCA" else 0,
            "class_OMB": 1 if orbit_class == "OMB" else 0,
            "class_TJN": 1 if orbit_class == "TJN" else 0,
            "class_TNO": 1 if orbit_class == "TNO" else 0,
        }

    def build_X(model):
        X = pd.DataFrame([input_data])
        cols = getattr(model, "feature_names_in_", None)
        if cols is not None:
            X = X.reindex(columns=list(cols)) 
        return X

    try:
        X_pha = build_X(pha_pipeline)
        X_diam = build_X(diameter_pipeline)

        pha_pred = pha_pipeline.predict(X_pha)[0]

        diameter_pred = diameter_pipeline.predict(X_diam)[0]

        st.divider()
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            is_hazardous = str(pha_pred).strip().upper() in ["Y", "YES", "1", "TRUE"]
            if is_hazardous:
                st.error("### Hazard Status: Potentially Hazardous (PHA)")
            else:
                st.success("### Hazard Status: Not Hazardous")

        with res_col2:
            st.info(f"### Estimated Diameter: **{diameter_pred:.3f} km**")

    except Exception as err:
        st.error(f"Prediction error: {err}")