import os

# Set before importing numerical libraries
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

sys.path.insert(0, str(ROOT / "src"))

from backend import (
    initialise_ecg,
    predict_ecg,
    initialise_clinical,
    predict_clinical
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Heartify",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #CBD5E1;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    min-height: 44px;
}

h1, h2, h3 {
    letter-spacing: -0.5px;
}

.hero {
    background: linear-gradient(
        120deg, #0F172A, #134E4A
    );
    padding: 40px;
    border-radius: 18px;
    color: white;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    font-size: 48px;
    margin-bottom: 8px;
}

.hero p {
    color: #CCFBF1;
    font-size: 17px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# CACHE MODEL RESOURCES
# ==========================================

@st.cache_resource
def get_ecg_backend():
    return initialise_ecg()


@st.cache_resource
def get_clinical_backend():
    return initialise_clinical()


@st.cache_data
def read_report(filename):
    return pd.read_csv(REPORTS / filename)


# ==========================================
# HELPERS
# ==========================================

def section_header(title, description):

    st.title(title)
    st.caption(description)
    st.divider()


def show_report(filename, caption=None):

    path = REPORTS / filename

    if path.exists():
        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )
    else:
        st.warning(f"Report unavailable: {filename}")


def medical_disclaimer():

    st.warning(
        "Academic research prototype. "
        "Not clinically validated and not intended "
        "for diagnosis, treatment or emergency decisions."
    )


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🫀 Heartify")

    st.caption(
        "Intelligent cardiac assessment"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "ECG Analysis",
            "Clinical Prediction",
            "Research Dashboard"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**System information**")

    st.caption("ECG model: ResNet-18")
    st.caption("Clinical models: LR, RF, XGBoost")
    st.caption("Reliability engine: PRE v1")
    st.caption("Inference: Local")

    st.divider()

    st.caption(
        "Department of Computer Science "
        "and Engineering"
    )

    st.caption(
        "Global Academy of Technology"
    )

    st.caption("Academic Mini Project | 2026")


# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <h1>Heartify</h1>
        <p>
        Reliability-aware cardiac classification
        using machine learning and deep learning.
        </p>
        <p>
        Local inference. Multiple models.
        Perturbation-based reliability assessment.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Trained Models", "4")
    c2.metric("ECG Test Accuracy", "91.89%")
    c3.metric("Best Clinical Accuracy", "88.52%")
    c4.metric("PRE Selective Accuracy", "95.31%")

    st.divider()

    st.subheader("System capabilities")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("ECG Image Analysis")

            st.write(
                "ResNet-18 classifies ECG report "
                "images into four cardiac categories."
            )

            st.write(
                "Heartify PRE evaluates prediction "
                "stability across eight image variants."
            )

    with right:

        with st.container(border=True):

            st.subheader("Clinical Prediction")

            st.write(
                "Compare Logistic Regression, "
                "Random Forest and XGBoost using "
                "13 structured clinical attributes."
            )

            st.write(
                "Inspect individual model predictions "
                "and agreement."
            )

    st.subheader("Research contribution")

    st.info(
        "Heartify PRE combines model confidence, "
        "perturbation agreement, mean confidence, "
        "confidence variability and predictive "
        "entropy into a reliability score."
    )

    st.write(
        "Predictions below the validation-selected "
        "reliability threshold are flagged for review."
    )

    st.caption(
        "The ECG and clinical branches operate "
        "independently. Their outputs are not fused "
        "into a single medical diagnosis."
    )

    medical_disclaimer()


# ==========================================
# ECG ANALYSIS PAGE
# ==========================================

elif page == "ECG Analysis":

    section_header(
        "ECG Image Analysis",
        "ResNet-18 classification with "
        "Perturbation-based Reliability Engine"
    )

    medical_disclaimer()

    st.info(
        "Use ECG report images matching the "
        "training dataset's layout. Arbitrary "
        "photographs and other report formats "
        "have not been validated."
    )

    uploaded = st.file_uploader(
        "Upload an ECG report",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded is not None:

        try:

            with Image.open(uploaded) as source:
                image = source.convert("RGB")

        except Exception:

            st.error("Unable to read the uploaded image.")
            st.stop()

        st.image(
            image,
            caption="Uploaded ECG report",
            use_container_width=True
        )

        if st.button(
            "Analyse ECG",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Running classification and "
                    "eight-variant reliability analysis..."
                ):

                    backend = get_ecg_backend()

                    result = predict_ecg(
                        image,
                        backend
                    )

                st.divider()

                st.subheader("Analysis result")

                if result["accepted"]:

                    st.info(
                        "PRE threshold passed. "
                        "This is an experimental "
                        "reliability decision, not "
                        "medical clearance."
                    )

                else:

                    st.warning(
                        "REVIEW REQUIRED — The system "
                        "abstains from issuing a final "
                        "classification because the "
                        "reliability threshold was not met."
                    )

                st.subheader(
                    "Model candidate: "
                    + result["display_prediction"]
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Model Confidence",
                    f"{result['original_confidence']:.2%}"
                )

                b.metric(
                    "Perturbation Agreement",
                    f"{result['agreement']:.2%}"
                )

                c.metric(
                    "PRE Score",
                    f"{result['reliability_score']:.4f}"
                )

                st.caption(
                    "PRE score is a reliability "
                    "indicator, not a calibrated "
                    "probability of correctness."
                )

                st.subheader("Reliability assessment")

                st.progress(
                    max(
                        0.0,
                        min(
                            1.0,
                            result["reliability_score"]
                        )
                    )
                )

                st.caption(
                    f"Frozen PRE threshold: "
                    f"{result['pre_threshold']:.4f}"
                )

                metrics = pd.DataFrame({

                    "Component": [
                        "Original confidence",
                        "Perturbation agreement",
                        "Mean class confidence",
                        "Confidence standard deviation",
                        "Normalised predictive entropy"
                    ],

                    "Value": [
                        result["original_confidence"],
                        result["agreement"],
                        result["mean_confidence"],
                        result["confidence_std"],
                        result["entropy"]
                    ]
                })

                st.dataframe(
                    metrics.style.format(
                        {"Value": "{:.4f}"}
                    ),
                    hide_index=True,
                    use_container_width=True
                )

                st.subheader(
                    "Original image class probabilities"
                )

                probabilities = pd.DataFrame({

                    "Class": list(
                        result["class_probabilities"].keys()
                    ),

                    "Probability": list(
                        result["class_probabilities"].values()
                    )
                })

                st.bar_chart(
                    probabilities.set_index("Class")
                )

                st.subheader("Perturbation analysis")

                variants = pd.DataFrame(
                    result["variant_results"]
                )

                variants["variant"] = (
                    variants["variant"]
                    .str.replace("_", " ")
                    .str.title()
                )

                variants["prediction"] = (
                    variants["prediction"]
                    .str.replace("_", " ")
                    .str.title()
                )

                variants.columns = [
                    "Image Variant",
                    "Prediction",
                    "Confidence",
                    "Original Class Confidence"
                ]

                st.dataframe(
                    variants.style.format({
                        "Confidence": "{:.2%}",
                        "Original Class Confidence": "{:.2%}"
                    }),
                    hide_index=True,
                    use_container_width=True
                )

                st.subheader(
                    "Reliability method comparison"
                )

                comparison = pd.DataFrame({

                    "Method": [
                        "Softmax confidence",
                        "Heartify PRE"
                    ],

                    "Decision": [
                        (
                            "Threshold passed"
                            if result["softmax_accepted"]
                            else "Review required"
                        ),
                        (
                            "Threshold passed"
                            if result["accepted"]
                            else "Review required"
                        )
                    ]
                })

                st.dataframe(
                    comparison,
                    hide_index=True,
                    use_container_width=True
                )

            except Exception as error:

                st.error(f"Analysis failed: {error}")


# ==========================================
# CLINICAL PREDICTION PAGE
# ==========================================

elif page == "Clinical Prediction":

    section_header(
        "Clinical Heart Disease Prediction",
        "Three-model comparison using structured "
        "clinical attributes"
    )

    medical_disclaimer()

    st.caption(
        "The default values represent a demonstration "
        "record. Input categories follow the original "
        "Cleveland dataset encoding."
    )

    with st.form("clinical_form"):

        c1, c2, c3 = st.columns(3)

        with c1:

            st.subheader("Patient attributes")

            age = st.number_input(
                "Age (years)", 18, 100, 63
            )

            sex = st.selectbox(
                "Sex",
                [0, 1],
                index=1,
                format_func=lambda x: {
                    0: "Female",
                    1: "Male"
                }[x]
            )

            cp = st.selectbox(
                "Chest pain type",
                [1, 2, 3, 4],
                index=2,
                format_func=lambda x: {
                    1: "Typical angina",
                    2: "Atypical angina",
                    3: "Non-anginal pain",
                    4: "Asymptomatic"
                }[x]
            )

            trestbps = st.number_input(
                "Resting blood pressure (mmHg)",
                60, 250, 145
            )

            chol = st.number_input(
                "Serum cholesterol (mg/dL)",
                80, 650, 233
            )

        with c2:

            st.subheader("Cardiac measurements")

            fbs = st.selectbox(
                "Fasting blood sugar > 120 mg/dL",
                [0, 1],
                index=1,
                format_func=lambda x: (
                    "Yes" if x else "No"
                )
            )

            restecg = st.selectbox(
                "Resting ECG result",
                [0, 1, 2],
                index=2,
                format_func=lambda x: {
                    0: "Normal",
                    1: "ST-T wave abnormality",
                    2: "Left ventricular hypertrophy"
                }[x]
            )

            thalach = st.number_input(
                "Maximum heart rate achieved (bpm)",
                50, 230, 150
            )

            exang = st.selectbox(
                "Exercise-induced angina",
                [0, 1],
                format_func=lambda x: (
                    "Yes" if x else "No"
                )
            )

        with c3:

            st.subheader("Additional measurements")

            oldpeak = st.number_input(
                "ST depression (oldpeak)",
                min_value=0.0,
                max_value=10.0,
                value=2.3,
                step=0.1
            )

            slope = st.selectbox(
                "Peak exercise ST slope",
                [1, 2, 3],
                index=2,
                format_func=lambda x: {
                    1: "Upsloping",
                    2: "Flat",
                    3: "Downsloping"
                }[x]
            )

            ca = st.selectbox(
                "Major vessels coloured by fluoroscopy",
                [0, 1, 2, 3]
            )

            thal = st.selectbox(
                "Thallium stress test result",
                [3, 6, 7],
                index=1,
                format_func=lambda x: {
                    3: "Normal",
                    6: "Fixed defect",
                    7: "Reversible defect"
                }[x]
            )

        submitted = st.form_submit_button(
            "Generate Predictions",
            type="primary",
            use_container_width=True
        )

    if submitted:

        patient_data = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }

        try:

            with st.spinner("Running clinical models..."):

                models = get_clinical_backend()

                result = predict_clinical(
                    patient_data,
                    models
                )

            st.divider()

            st.subheader("Model predictions")

            columns = st.columns(3)

            for column, model_result in zip(
                columns,
                result["results"]
            ):

                with column:

                    with st.container(border=True):

                        st.markdown(
                            f"**{model_result['model']}**"
                        )

                        st.metric(
                            "Disease presence estimate",
                            f"{model_result['probability']:.2%}"
                        )

                        st.write(
                            model_result["label"]
                        )

            if result["agreement"]:

                st.info(
                    "All three models agree on "
                    "the predicted class."
                )

            else:

                st.warning(
                    "The models disagree on "
                    "the predicted class."
                )

            comparison = pd.DataFrame(
                result["results"]
            )

            st.bar_chart(
                comparison.set_index("model")[
                    "probability"
                ]
            )

            st.caption(
                "These are uncalibrated model estimates "
                "of disease presence, not predictions "
                "of future cardiac events."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==========================================
# RESEARCH DASHBOARD
# ==========================================

elif page == "Research Dashboard":

    section_header(
        "Research & Performance",
        "Model evaluation, robustness experiments "
        "and reliability analysis"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "ECG Classification",
        "Heartify PRE",
        "Clinical Models",
        "Dataset & Limitations"
    ])

    with tab1:

        st.subheader("Independent ECG test results")

        a, b, c, d = st.columns(4)

        a.metric("Test Images", "74")
        b.metric("Accuracy", "91.89%")
        c.metric("Macro F1", "88.06%")
        d.metric("Correct Predictions", "68/74")

        left, right = st.columns(2)

        with left:

            show_report(
                "ecg_test_confusion_matrix.png",
                "Independent test confusion matrix"
            )

        with right:

            history = read_report(
                "ecg_training_history.csv"
            )

            st.subheader("Training history")

            st.dataframe(
                history,
                hide_index=True,
                use_container_width=True
            )

        st.subheader("Per-class performance")

        st.dataframe(
            read_report("ecg_test_per_class.csv"),
            hide_index=True,
            use_container_width=True
        )

    with tab2:

        st.subheader(
            "Perturbation-based Reliability Engine"
        )

        a, b, c, d = st.columns(4)

        a.metric("Selective Accuracy", "95.31%")
        b.metric("Coverage", "86.49%")
        c.metric("Errors Flagged", "3/6")
        d.metric("AURC Reduction", "9.87%")

        st.caption(
            "Independent test results using frozen "
            "validation-selected thresholds. "
            "AURC reduction is relative to the "
            "softmax confidence baseline."
        )

        st.subheader("Operating point comparison")

        operating = pd.DataFrame({

            "Method": [
                "No abstention",
                "Softmax threshold",
                "Heartify PRE"
            ],

            "Coverage": [
                "100.00%",
                "95.95%",
                "86.49%"
            ],

            "Accuracy on accepted cases": [
                "91.89%",
                "92.96%",
                "95.31%"
            ],

            "Accepted errors": [6, 5, 3],

            "Correct cases rejected": [0, 2, 7]
        })

        st.dataframe(
            operating,
            hide_index=True,
            use_container_width=True
        )

        left, right = st.columns(2)

        with left:

            show_report(
                "ecg_test_risk_coverage.png",
                "Independent test risk-coverage curve"
            )

        with right:

            st.subheader("Error detection AUROC")

            st.metric(
                "Softmax Confidence",
                "0.7034"
            )

            st.metric(
                "Heartify PRE",
                "0.7426",
                delta="+0.0392"
            )

            st.write(
                "PRE improved error detection "
                "on this test set but rejected "
                "more correct predictions."
            )

        st.subheader("Equal-coverage comparison")

        st.dataframe(
            read_report(
                "ecg_test_reliability_comparison.csv"
            ),
            hide_index=True,
            use_container_width=True
        )

        st.warning(
            "PRE did not detect every error. "
            "On the four myocardial infarction test "
            "images, it accepted one prediction, "
            "which was incorrect. Clinical safety "
            "has not been established."
        )

    with tab3:

        st.subheader("Clinical model comparison")

        comparison = read_report(
            "model_comparison_test.csv"
        )

        numeric_columns = (
            comparison.select_dtypes(
                include="number"
            ).columns
        )

        st.dataframe(
            comparison.style.format({
                column: "{:.2%}"
                for column in numeric_columns
            }),
            hide_index=True,
            use_container_width=True
        )

        left, right = st.columns(2)

        with left:

            show_report(
                "combined_roc_curve.png",
                "Clinical model ROC comparison"
            )

        with right:

            show_report(
                "model_comparison.png",
                "Clinical model performance comparison"
            )

        st.subheader("Cross-validation results")

        st.dataframe(
            read_report("model_comparison_cv.csv"),
            hide_index=True,
            use_container_width=True
        )

    with tab4:

        st.subheader("ECG dataset preparation")

        a, b, c, d = st.columns(4)

        a.metric("Original Images", "928")
        b.metric("Duplicates Removed", "437")
        c.metric("Unique Images", "491")
        d.metric("Corrupted Images", "0")

        split = pd.DataFrame({

            "Partition": [
                "Training",
                "Validation",
                "Testing"
            ],

            "Images": [343, 74, 74]
        })

        st.dataframe(
            split,
            hide_index=True,
            use_container_width=True
        )

        st.subheader("Clinical dataset")

        st.write(
            "UCI Cleveland Heart Disease dataset: "
            "303 records, 13 input attributes and "
            "one binary target."
        )

        st.subheader("Research limitations")

        st.markdown("""
- Small ECG dataset and imbalanced classes.
- Only four myocardial infarction test images.
- Patient-level independence is not established.
- ECG preprocessing assumes a specific report layout.
- Model probabilities are not clinically calibrated.
- PRE can accept incorrect predictions.
- No external clinical validation.
- No paired multimodal patient dataset.
- Not intended for clinical deployment.
        """)

        st.subheader("Dataset sources")

        st.markdown(
            "[ECG Images Dataset of Cardiac Patients]"
            "(https://data.mendeley.com/datasets/"
            "gwbz3fsgp8/2)"
        )

        st.markdown(
            "[UCI Heart Disease Dataset]"
            "(https://archive.ics.uci.edu/dataset/"
            "45/heart+disease)"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Heartify | Academic Research Prototype | "
    "Global Academy of Technology | 2026"
)