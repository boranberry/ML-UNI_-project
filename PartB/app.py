import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import hog

MODELS_DIR = "models"
REQUIRED_FILES = [
    "part_b_preprocess.joblib",
    "part_b_lr.joblib",
    "part_b_knn.joblib",
    "part_b_kmeans.joblib",
]

st.set_page_config(
    page_title="Flower Recognition",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_artifacts():
    missing = [name for name in REQUIRED_FILES if not os.path.isfile(os.path.join(MODELS_DIR, name))]
    if missing:
        raise FileNotFoundError(
            "Missing model artifact files: " + ", ".join(missing)
        )
    bundle = joblib.load(os.path.join(MODELS_DIR, "part_b_preprocess.joblib"))
    lr_model = joblib.load(os.path.join(MODELS_DIR, "part_b_lr.joblib"))
    knn_model = joblib.load(os.path.join(MODELS_DIR, "part_b_knn.joblib"))
    km_data = joblib.load(os.path.join(MODELS_DIR, "part_b_kmeans.joblib"))
    return bundle, lr_model, knn_model, km_data

def color_hist_hsv(hsv, bins):
    hist, _ = np.histogramdd(
        hsv.reshape(-1, 3),
        bins=bins,
        range=((0, 1), (0, 1), (0, 1))
    )
    return (hist / hist.sum()).ravel()

def color_hist(img, bins=(12, 4, 4)):
    hsv = rgb2hsv(img)
    hist, _ = np.histogramdd(
        hsv.reshape(-1, 3),
        bins=bins,
        range=((0, 1), (0, 1), (0, 1))
    )
    return (hist / hist.sum()).ravel()

def spatial_color_hist(img, bins=(8, 3, 3), grid=2):
    hsv = rgb2hsv(img)
    n = img.shape[0]
    segment_size = n // grid
    features = [color_hist_hsv(hsv, bins)]
    for i in range(grid):
        for j in range(grid):
            features.append(
                color_hist_hsv(
                    hsv[i * segment_size:(i + 1) * segment_size,
                        j * segment_size:(j + 1) * segment_size],
                    bins
                )
            )
    center = n // 4
    features.append(color_hist_hsv(hsv[center:-center, center:-center], bins))
    return np.concatenate(features)

def hog_feat(img):
    gray = img.mean(axis=2)
    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

def extract_single_feature(img_norm, feature_name):
    if feature_name.startswith("Raw pixels"):
        return img_norm.reshape(1, -1)
    if feature_name == "Color hist":
        return color_hist(img_norm).reshape(1, -1)
    if feature_name == "Spatial color hist":
        return spatial_color_hist(img_norm).reshape(1, -1)
    if feature_name == "HOG":
        return hog_feat(img_norm).reshape(1, -1)
    if feature_name.startswith("Spatial color + HOG"):
        return np.hstack([
            spatial_color_hist(img_norm),
            hog_feat(img_norm)
        ]).reshape(1, -1)
    raise ValueError(f"Unsupported feature representation: {feature_name}")

def prepare_image(image, bundle):
    image = image.convert("RGB").resize(bundle["img_size"], Image.Resampling.BILINEAR)
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    feature = extract_single_feature(image_array, bundle["feature_name"])
    transformed = bundle["scaler"].transform(feature)
    if bundle.get("pca") is not None:
        transformed = bundle["pca"].transform(transformed)
    return transformed

def run_prediction(image, model_choice, artifacts):
    bundle, lr_model, knn_model, km_data = artifacts
    features = prepare_image(image, bundle)
    classes = bundle["classes"]

    if model_choice == "Logistic Regression":
        probabilities = lr_model.predict_proba(features)[0]
        index = int(np.argmax(probabilities))
        return classes[index], float(probabilities[index]), probabilities

    if model_choice == "K-Nearest Neighbors":
        probabilities = knn_model.predict_proba(features)[0]
        index = int(np.argmax(probabilities))
        return classes[index], float(probabilities[index]), probabilities

    cluster_id = int(km_data["model"].predict(features)[0])
    class_index = int(km_data["cluster_to_label"][cluster_id])
    return classes[class_index], None, None

st.markdown(
    """
    <style>
    .main-title {font-size: 2.15rem; font-weight: 700; margin-bottom: .2rem;}
    .sub-title {color: #64748b; font-size: 1rem; margin-bottom: 1.4rem;}
    .metric-card {
        border: 1px solid rgba(128,128,128,.25);
        border-radius: 12px;
        padding: 16px 18px;
        min-height: 95px;
    }
    .metric-label {font-size: .85rem; color: #64748b;}
    .metric-value {font-size: 1.55rem; font-weight: 700; margin-top: 4px;}
    .prediction-name {font-size: 1.8rem; font-weight: 700;}
    </style>
    """,
    unsafe_allow_html=True
)

st.sidebar.title("Flower Recognition")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Flower Prediction", "Model Comparison", "About"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Part B — Classical Machine Learning")

if page == "Home":
    st.markdown('<div class="main-title">Flower Recognition</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">A classical machine learning application for classifying flower images.</div>',
        unsafe_allow_html=True
    )
    st.write(
        "This application uses the trained models and preprocessing pipeline developed "
        "in Part B of the Flowers Recognition project."
    )
    c1, c2, c3 = st.columns(3)
    for col, label, value in [
        (c1, "Dataset images", "2,743"),
        (c2, "Flower classes", "5"),
        (c3, "Best test accuracy", "56.31%"),
    ]:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True
            )
    st.subheader("Supported flower classes")
    st.write("Daisy, Dandelion, Rose, Sunflower, and Tulip.")
    st.info("Open Flower Prediction from the sidebar to upload an image and run a model.")

elif page == "Flower Prediction":
    st.markdown('<div class="main-title">Flower Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Upload an image and select one of the trained models.</div>',
        unsafe_allow_html=True
    )
    try:
        artifacts = load_artifacts()
    except Exception as exc:
        st.error("The trained model files are not available.")
        st.write(str(exc))
        st.markdown(
            "Place the four `.joblib` files inside the `models` folder, then restart the app."
        )
        st.stop()

    model_choice = st.selectbox(
        "Select model",
        ["Logistic Regression", "K-Nearest Neighbors", "K-Means"]
    )
    uploaded_file = st.file_uploader(
        "Upload a flower image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        left, right = st.columns([1, 1.2], gap="large")
        with left:
            st.image(image, caption="Uploaded image", use_container_width=True)
        with right:
            if st.button("Classify Image", type="primary", use_container_width=True):
                with st.spinner("Processing image..."):
                    try:
                        predicted_class, confidence, probabilities = run_prediction(
                            image, model_choice, artifacts
                        )
                        st.success("Prediction completed")
                        st.markdown("**Predicted flower**")
                        st.markdown(
                            f'<div class="prediction-name">{predicted_class.title()}</div>',
                            unsafe_allow_html=True
                        )
                        if confidence is not None:
                            st.metric("Model confidence", f"{confidence:.2%}")
                            class_names = artifacts[0]["classes"]
                            probability_df = pd.DataFrame({
                                "Class": [name.title() for name in class_names],
                                "Probability": probabilities
                            }).sort_values("Probability", ascending=False)
                            st.subheader("Class probabilities")
                            st.bar_chart(
                                probability_df.set_index("Class"),
                                y="Probability"
                            )
                        else:
                            st.caption(
                                "K-Means is an unsupervised clustering model. "
                                "The displayed class is obtained from the cluster-to-label mapping; "
                                "a class probability is not available."
                            )
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")

elif page == "Model Comparison":
    st.markdown('<div class="main-title">Model Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Results measured on the held-out test set.</div>',
        unsafe_allow_html=True
    )
    comparison = pd.DataFrame({
        "Model": ["Logistic Regression", "K-Nearest Neighbors", "K-Means"],
        "Test Accuracy": [0.5631, 0.5194, 0.3350],
        "Macro F1": [0.5622, 0.5110, 0.3326],
    }).set_index("Model")
    st.dataframe(
        comparison.style.format({
            "Test Accuracy": "{:.2%}",
            "Macro F1": "{:.4f}"
        }),
        use_container_width=True
    )
    st.subheader("Test accuracy")
    st.bar_chart(comparison[["Test Accuracy"]])
    st.subheader("Selected hyperparameters")
    st.markdown(
        """
        - **Logistic Regression:** `C = 0.003`, `max_iter = 3000`
        - **KNN:** `k = 9`, Manhattan distance, uniform weights
        - **K-Means:** `n_clusters = 20`, `k-means++` initialization
        """
    )
    st.caption(
        "K-Means is unsupervised. Its class-based accuracy and Macro F1 are calculated "
        "after mapping clusters to labels using the training set."
    )

else:
    st.markdown('<div class="main-title">About the Project</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Part B — Classical Machine Learning for Flower Recognition</div>',
        unsafe_allow_html=True
    )
    st.subheader("Dataset")
    st.write(
        "The Flowers Recognition dataset contains five categories: daisy, dandelion, "
        "rose, sunflower, and tulip. The cleaned dataset used in the experiment contains 2,743 images."
    )
    st.subheader("Preprocessing")
    st.markdown(
        """
        1. Remove corrupted images and byte-identical duplicates.
        2. Convert images to RGB and resize them to 64 × 64 pixels.
        3. Normalize pixel values to the range [0, 1].
        4. Extract the selected spatial HSV color histogram representation.
        5. Apply the fitted StandardScaler and optional PCA saved from training.
        """
    )
    st.subheader("Models")
    st.markdown(
        """
        - **Logistic Regression:** supervised multi-class classification.
        - **K-Nearest Neighbors:** supervised classification based on distances to training samples.
        - **K-Means:** unsupervised clustering, followed by a training-set cluster-to-label mapping.
        """
    )
    st.subheader("Feature representation")
    st.write(
        "The selected representation is Spatial Color Histogram with 432 features. "
        "It describes the HSV color distribution across the full image, four quadrants, "
        "and a central region."
    )
    st.markdown(
        "[Dataset source: Flowers Recognition on Kaggle](https://www.kaggle.com/datasets/imsparsh/flowers-dataset)"
    )
