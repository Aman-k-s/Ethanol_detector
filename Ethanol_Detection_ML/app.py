"""
ETHANOL BLEND DETECTION SYSTEM
Presentation UI for Ethanol Concentration Identification in Petrol (E0–E20).
"""

import base64
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from src.config import (
    BLEND_CLASSES,
    METADATA_PATH,
    MODEL_PATH,
    OBSERVED_RANGES,
    RANDOM_STATE,
    TARGET_COL,
    UI_INPUT_FEATURES,
)
from src.preprocessing import build_preprocessor, load_clean_dataset, validate_sensor_inputs

pio.templates.default = "plotly_white"

st.set_page_config(
    page_title="Ethanol Blend Detection System",
    page_icon="⛽",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BG_IMAGE_PATH = Path(__file__).resolve().parent / "assets" / "ethanol_bg.jpg"


@st.cache_data
def get_base64_image(image_path: Path) -> str:
    """Read and base64-encode local background image for CSS embedding."""
    if not image_path.exists():
        return ""
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def apply_presentation_theme():
    """Apply light theme styling with ethanol laboratory background photo."""
    bg_b64 = get_base64_image(BG_IMAGE_PATH)
    bg_css = ""
    if bg_b64:
        bg_css = f"""
        [data-testid="stAppViewContainer"] {{
            background-image: linear-gradient(
                135deg,
                rgba(248, 251, 255, 0.78) 0%,
                rgba(255, 255, 255, 0.72) 55%,
                rgba(244, 248, 253, 0.80) 100%
            ), url("data:image/jpeg;base64,{bg_b64}");
            background-size: cover;
            background-position: center bottom;
            background-attachment: fixed;
            background-repeat: no-repeat;
        }}
        """

    st.markdown(
        f"""
        <style>
        {bg_css}
        [data-testid="stHeader"] {{
            background: rgba(248, 251, 255, 0.72);
            backdrop-filter: blur(6px);
        }}
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {{
            display: none;
        }}
        .block-container {{
            max-width: 920px;
            padding-top: 2.2rem;
            padding-bottom: 2.5rem;
        }}
        [data-testid="stMetric"] {{
            background: rgba(255, 255, 255, 0.90);
            border: 1px solid #dce6f2;
            border-radius: 12px;
            padding: 0.85rem 1.1rem;
            box-shadow: 0 2px 10px rgba(15, 41, 66, 0.05);
            backdrop-filter: blur(6px);
        }}
        [data-testid="stForm"] {{
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid #dce6f2;
            border-radius: 14px;
            padding: 1.4rem 1.5rem;
            box-shadow: 0 4px 16px rgba(15, 41, 66, 0.06);
            backdrop-filter: blur(8px);
        }}
        .title-box {{
            text-align: center;
            margin-bottom: 1.4rem;
        }}
        .main-header {{
            font-size: 2.25rem;
            font-weight: 700;
            color: #0f2942;
            margin-bottom: 0.2rem;
            letter-spacing: -0.01em;
        }}
        .sub-header {{
            font-size: 1.05rem;
            color: #36506c;
            font-weight: 500;
        }}
        .prediction-card {{
            background: linear-gradient(135deg, rgba(240, 247, 255, 0.96) 0%, rgba(228, 241, 252, 0.96) 100%);
            border-left: 6px solid #0f62fe;
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            margin-top: 1rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(15, 41, 66, 0.08);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model_and_metadata():
    """Load trained prediction pipeline, rebuilding from dataset if pickle version differs across Python/sklearn."""
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    try:
        model = joblib.load(MODEL_PATH)
        return model, metadata
    except (AttributeError, ImportError, ModuleNotFoundError, TypeError, ValueError):
        clean_df = load_clean_dataset()
        X = clean_df[UI_INPUT_FEATURES].copy()
        le = LabelEncoder()
        le.fit(BLEND_CLASSES)
        y_enc = le.transform(clean_df[TARGET_COL].astype(str))

        params = metadata.get("selected_model_best_params", {})
        use_eng = bool(metadata.get("engineered_features_enabled", True))
        model = Pipeline([
            ("prep", build_preprocessor(scale_features=False, use_engineered=use_eng)),
            ("clf", ExtraTreesClassifier(
                n_estimators=int(params.get("clf__n_estimators", 100)),
                max_depth=params.get("clf__max_depth", 15),
                min_samples_leaf=int(params.get("clf__min_samples_leaf", 1)),
                random_state=RANDOM_STATE,
                n_jobs=1,
            )),
        ])
        model.fit(X, y_enc)
        return model, metadata


def main():
    apply_presentation_theme()
    model, metadata = load_model_and_metadata()

    st.markdown(
        """
        <div class="title-box">
            <div class="main-header">ETHANOL BLEND DETECTION SYSTEM</div>
            <div class="sub-header">Ethanol Concentration Identification in Petrol (E0 – E20)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("sensor_prediction_form"):
        st.markdown("#### Enter Sensor Readings")
        c1, c2 = st.columns(2)
        ph_val = c1.number_input(
            "pH Sensor Reading",
            min_value=0.0,
            max_value=14.0,
            value=7.20,
            step=0.01,
            format="%.2f",
            help=f"Typical observed range: {OBSERVED_RANGES['Apparent_pH_Simulated']['min']} – {OBSERVED_RANGES['Apparent_pH_Simulated']['max']}",
        )
        mq3_val = c2.number_input(
            "MQ-3 Alcohol Sensor Reading",
            min_value=0.0,
            max_value=30.0,
            value=0.165,
            step=0.005,
            format="%.3f",
            help=f"Typical observed range: {OBSERVED_RANGES['MQ3_Normalized_Response_Index']['min']} – {OBSERVED_RANGES['MQ3_Normalized_Response_Index']['max']}",
        )
        c3, c4 = st.columns(2)
        rh_val = c3.number_input(
            "Relative Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=50.0,
            step=1.0,
            format="%.1f",
        )
        temp_val = c4.number_input(
            "Temperature (°C)",
            min_value=-20.0,
            max_value=80.0,
            value=25.0,
            step=0.5,
            format="%.1f",
        )
        submitted = st.form_submit_button("Predict Ethanol Blend", type="primary", use_container_width=True)

    if submitted:
        input_dict = {
            "Apparent_pH_Simulated": ph_val,
            "MQ3_Normalized_Response_Index": mq3_val,
            "Relative_Humidity_Percentage": rh_val,
            "Temperature_C": temp_val,
        }
        is_valid, errors, _ = validate_sensor_inputs(input_dict)
        if not is_valid:
            for err in errors:
                st.error(err)
            return

        # Warn cleanly in plain language only if MQ-3 or pH is outside normal sensor operating bounds
        mq3_bounds = OBSERVED_RANGES["MQ3_Normalized_Response_Index"]
        ph_bounds = OBSERVED_RANGES["Apparent_pH_Simulated"]
        if not (mq3_bounds["min"] <= mq3_val <= mq3_bounds["max"]) or not (ph_bounds["min"] <= ph_val <= ph_bounds["max"]):
            st.warning("One or more sensor readings lie outside the typical calibration range; prediction accuracy may be reduced.")

        X_input = pd.DataFrame([input_dict], columns=UI_INPUT_FEATURES)
        classes = metadata["classes"]
        probs = model.predict_proba(X_input)[0]
        pred_idx = int(np.argmax(probs))
        pred_blend = classes[pred_idx]
        eth_pct = int(pred_blend[1:])
        petrol_pct = 100 - eth_pct
        confidence = float(probs[pred_idx]) * 100.0

        st.markdown(
            f"""
            <div class="prediction-card">
                <h2 style="margin:0;color:#0f2942;">Predicted Blend: {pred_blend}</h2>
                <p style="margin:0.35rem 0 0 0;font-size:1.05rem;color:#24425e;">
                    <b>{eth_pct}% Ethanol</b> + <b>{petrol_pct}% Petrol</b> &nbsp;|&nbsp;
                    Confidence: <b>{confidence:.1f}%</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Blend", pred_blend)
        m2.metric("Ethanol Concentration", f"{eth_pct}%")
        m3.metric("Confidence", f"{confidence:.1f}%")

        prob_df = pd.DataFrame({
            "Blend": classes,
            "Probability (%)": probs * 100.0,
            "Status": ["Predicted Blend" if i == pred_idx else "Other Blends" for i in range(len(classes))],
        })
        fig = px.bar(
            prob_df,
            x="Blend",
            y="Probability (%)",
            color="Status",
            color_discrete_map={"Predicted Blend": "#0f62fe", "Other Blends": "#a6c8ff"},
            title="Blend Probability Distribution (E0–E20)",
            text=prob_df["Probability (%)"].map(lambda v: f"{v:.1f}%" if v >= 4.0 else ""),
        )
        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(255, 255, 255, 0.90)",
            plot_bgcolor="rgba(255, 255, 255, 0.90)",
            font=dict(color="#0f2942"),
            title_font=dict(color="#0f2942"),
            xaxis={"categoryorder": "array", "categoryarray": classes},
            showlegend=False,
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

        summary_df = pd.DataFrame([{
            "pH Reading": f"{ph_val:.2f}",
            "MQ-3 Reading": f"{mq3_val:.3f}",
            "Humidity (%)": f"{rh_val:.1f}%",
            "Temperature (°C)": f"{temp_val:.1f}°C",
            "Predicted Blend": pred_blend,
            "Ethanol (%)": f"{eth_pct}%",
        }])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
