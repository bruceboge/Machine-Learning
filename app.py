import os
import json
import numpy as np
from PIL import Image
import streamlit as st

# -------------------- Streamlit setup --------------------
st.set_page_config(
    page_title="Coffee Leaf Disease Detection",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -------------------- App styling --------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(120deg, #1e4620 0%, #2e7d32 60%, #43a047 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .hero-subtitle {
        font-size: 1.05rem;
        color: #4b5563;
        margin-bottom: 1.25rem;
        font-weight: 500;
    }
    
    .status-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    
    .badge-healthy {
        background-color: #dcfce7;
        color: #15803d;
        border: 1px solid #86efac;
    }
    
    .badge-danger {
        background-color: #fee2e2;
        color: #b91c1c;
        border: 1px solid #fca5a5;
    }
    
    .card-container {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 1rem;
    }
    
    .advisory-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .advisory-item {
        margin-bottom: 0.75rem;
        font-size: 0.92rem;
        line-height: 1.5;
        color: #374151;
    }
    
    .mono-chip {
        font-family: 'JetBrains Mono', monospace;
        background: #f3f4f6;
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        font-size: 0.82rem;
        color: #1f2937;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- Disease information --------------------
DISEASE_INFO = {
    "Health": {
        "status": "Healthy Coffee Leaf",
        "scientific_name": "No disease detected",
        "badge_class": "badge-healthy",
        "severity": "Healthy",
        "description": "The model classified this leaf as healthy.",
        "cultural": "Keep the canopy open and maintain regular pruning.",
        "chemical": "No treatment needed."
    },
    "Diseased": {
        "status": "Coffee Leaf Classified as Diseased",
        "scientific_name": "Specific disease not identified by this model",
        "badge_class": "badge-danger",
        "severity": "Disease detected",
        "description": "The model detects disease, but does not distinguish disease types.",
        "cultural": "Inspect affected plants and seek local agricultural guidance.",
        "chemical": "Confirm the disease before choosing a treatment."
    }
}

# -------------------- Model and label paths --------------------
def resolve_path(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Coffe_Leaf_Disease_Models")
KERAS_CANDIDATES = [
    os.path.join(MODEL_DIR, "coffee_leaf_disease_mobilenetv2_1794917308.keras"),
    os.path.join(MODEL_DIR, "coffee_leaf_disease_mobilenetv2_1794692661.keras")
]
TFLITE_CANDIDATES = [
    os.path.join(MODEL_DIR, "coffee_leaf_disease_model_1794692661.tflite")
]
LABELS_CANDIDATES = [
    os.path.join(MODEL_DIR, "class_labels_1794692661.json")
]

KERAS_PATH = resolve_path(KERAS_CANDIDATES)
TFLITE_PATH = resolve_path(TFLITE_CANDIDATES)
LABELS_PATH = resolve_path(LABELS_CANDIDATES)

# Load class names once and cache the result.
@st.cache_data
def get_class_names():
    if not LABELS_PATH:
        raise FileNotFoundError("Could not find the model class-label metadata.")
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    classes = data.get("classes")
    if not isinstance(classes, list) or not classes or not all(
        isinstance(name, str) and name for name in classes
    ):
        raise ValueError(f"Invalid class list in '{LABELS_PATH}'.")

    class_to_idx = data.get("class_to_idx")
    if class_to_idx is not None and class_to_idx != {
        name: index for index, name in enumerate(classes)
    }:
        raise ValueError(f"Class order in '{LABELS_PATH}' does not match class_to_idx.")
    return classes

CLASS_NAMES = get_class_names()

# Load the native Keras model once and cache it.
@st.cache_resource
def load_keras_model(model_path):
    if model_path and os.path.exists(model_path):
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            return model
        except Exception:
            return None
    return None

# Load TFLite through the first supported runtime.
@st.cache_resource
def load_tflite_interpreter(tflite_path):
    if tflite_path and os.path.exists(tflite_path):
        # 1. Google LiteRT (Active on Python 3.11 - 3.14 with XNNPACK acceleration)
        try:
            from ai_edge_litert.interpreter import Interpreter
            interpreter = Interpreter(model_path=tflite_path)
            interpreter.allocate_tensors()
            return interpreter
        except Exception:
            pass
        # 2. Standard TensorFlow Lite
        try:
            import tensorflow as tf
            interpreter = tf.lite.Interpreter(model_path=tflite_path)
            interpreter.allocate_tensors()
            return interpreter
        except Exception:
            pass
        # 3. Legacy tflite-runtime
        try:
            import tflite_runtime.interpreter as tflite
            interpreter = tflite.Interpreter(model_path=tflite_path)
            interpreter.allocate_tensors()
            return interpreter
        except Exception:
            pass
    return None

# Load all available model backends.
keras_model = load_keras_model(KERAS_PATH)
tflite_interpreter = load_tflite_interpreter(TFLITE_PATH)

# -------------------- Model selection sidebar --------------------
with st.sidebar:
    st.title("☕ ML Coffee")
    st.markdown("---")
    
    st.subheader("Model")
    available_engines = []
    if keras_model is not None:
        available_engines.append("MobileNetV2 Native Keras")
    if tflite_interpreter is not None:
        available_engines.append("MobileNetV2 TFLite (Edge)")

    selected_engine = (
        st.selectbox("Active Model Backend:", available_engines, index=0)
        if available_engines else None
    )

    if selected_engine is None:
        st.error("No trained model could be loaded. Check the model files and runtime dependencies.")
    else:
        st.caption("Model active")

# -------------------- Page header --------------------
st.markdown('<div class="hero-title">☕ Coffee Leaf Disease Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Check whether a coffee leaf appears healthy or diseased.</div>', unsafe_allow_html=True)

# -------------------- Image input --------------------
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("Upload Coffee Leaf Photo")
    input_method = st.radio(
        "Select Input Mode:",
        ["Upload", "Camera"],
        horizontal=True
    )
    
    selected_image = None
    
    if input_method == "Upload":
        uploaded_file = st.file_uploader(
            "Choose a coffee leaf image",
            type=["jpg", "jpeg", "png"],
            help="Take a clear photo.",
            label_visibility="collapsed"
        )
        if uploaded_file is not None:
            selected_image = Image.open(uploaded_file).convert("RGB")
            
    elif input_method == "Camera":
        camera_file = st.camera_input("Capture instant photo using a camera")
        if camera_file is not None:
            selected_image = Image.open(camera_file).convert("RGB")

    if selected_image is not None:
        try:
            st.image(selected_image, caption="Selected leaf", width="stretch")
        except TypeError:
            st.image(selected_image, caption="Selected leaf", use_container_width=True)

# -------------------- Prediction and results --------------------
with col2:
    st.subheader("Diagnosis")
    
    if selected_image is None:
        st.info("Upload or capture a coffee leaf photo.")
    else:
        with st.spinner("Analyzing leaf..."):
            # Image Preprocessing: 224x224 and [-1, 1] normalization
            img_resized = selected_image.resize((224, 224), Image.Resampling.BILINEAR)
            img_array = np.array(img_resized, dtype=np.float32)
            # MobileNetV2 preprocessing: (x / 127.5) - 1.0
            img_norm = (img_array / 127.5) - 1.0
            input_tensor = np.expand_dims(img_norm, axis=0)
            
            # Execute Inference based on available engine
            predictions = None
            if "Keras" in str(selected_engine) and keras_model is not None:
                preds_raw = keras_model.predict(input_tensor, verbose=0)
                predictions = preds_raw[0]
            elif tflite_interpreter is not None:
                input_details = tflite_interpreter.get_input_details()
                output_details = tflite_interpreter.get_output_details()
                tflite_interpreter.set_tensor(input_details[0]['index'], input_tensor)
                tflite_interpreter.invoke()
                predictions = tflite_interpreter.get_tensor(output_details[0]['index'])[0]
            else:
                st.error("No trained model backend is available for inference.")
            
            if predictions is not None:
                predictions = np.asarray(predictions).reshape(-1)
                if predictions.size != len(CLASS_NAMES):
                    raise ValueError(
                        f"Model returned {predictions.size} scores for "
                        f"{len(CLASS_NAMES)} configured classes."
                    )

                top_idx = int(np.argmax(predictions))
                pred_class = CLASS_NAMES[top_idx]
                confidence_score = float(predictions[top_idx] * 100)
                info = DISEASE_INFO.get(pred_class, {
                    "status": pred_class,
                    "scientific_name": "N/A",
                    "badge_class": "badge-danger",
                    "severity": "Unspecified",
                    "description": "Disease detected.",
                    "cultural": "Consult a local agricultural officer.",
                    "chemical": "Follow local treatment guidance."
                })
                
                # Primary Verdict Display
                st.markdown(f"""
                <div class="card-container" style="border-left: 6px solid {'#15803d' if pred_class == 'Health' else '#b91c1c'};">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.5rem;">
                        <div>
                            <span class="status-badge {info['badge_class']}">{info['status']}</span>
                            <div style="font-size: 0.85rem; color: #6b7280; font-style: italic; margin-top: 0.25rem;">
                                {info['scientific_name']}
                            </div>
                        </div>
                        <div style="text-align: right;">
                            <div style="font-size: 1.6rem; font-weight: 800; color: {'#15803d' if pred_class == 'Health' else '#b91c1c'};">
                                {confidence_score:.1f}%
                            </div>
                            <div style="font-size: 0.75rem; text-transform: uppercase; color: #6b7280; font-weight: 600;">
                                Confidence
                            </div>
                        </div>
                    </div>
                    <div style="font-size: 0.9rem; color: #374151; margin-top: 0.5rem;">
                        <strong>Signs:</strong> {info['description']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Confidence Distribution Across Classes
                st.markdown("##### Results")
                chart_data = {CLASS_NAMES[i]: float(predictions[i] * 100) for i in range(len(CLASS_NAMES))}
                st.bar_chart(chart_data)
                
                # Farmer Advisory Cards
                st.markdown("##### Recommended Actions")
                adv_col_a, adv_col_b = st.columns(2)
                with adv_col_a:
                    st.markdown(f"""
                    <div class="card-container">
                        <div class="advisory-header">Field Care</div>
                        <div class="advisory-item">{info['cultural']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with adv_col_b:
                    st.markdown(f"""
                    <div class="card-container">
                        <div class="advisory-header">Treatment</div>
                        <div class="advisory-item">{info['chemical']}</div>
                    </div>
                    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #6b7280; font-size: 0.85rem;'>"
    "DeKUT • School of Engineering • ETI 4210 Machine Learning Project<br>"
    "Developed by Beverlyne, Blair, Bruce, Hezron, and Kilavi"
    "</div>",
    unsafe_allow_html=True
)
