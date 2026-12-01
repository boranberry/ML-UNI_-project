
import os
import sys
import importlib.util
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="ML Models App",
    page_icon="🤖",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_1_PATH = (BASE_DIR / "PartA" / "models" / "model.py")
MODEL_2_PATH = (BASE_DIR / "PartB" /  "model.py")
MODEL_3_PATH = (BASE_DIR / "PartC" / "Final model with ui" / "model.py")



def load_model_app(path, module_name, working_dir):

    if not path.exists():
        st.error(f"Model file not found: {path}")
        st.stop()

    model_dir = str(path.parent)

    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)

    # Prevent preprocessing module conflicts between PartB and PartC
    sys.modules.pop("preprocessing", None)

    previous_dir = os.getcwd()

    try:
        os.chdir(working_dir)

        spec = importlib.util.spec_from_file_location(
            module_name, path
        )

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        # Some apps define run_app(), others execute directly
        if hasattr(module, "run_app") and callable(module.run_app):
            module.run_app()

    finally:
        os.chdir(previous_dir)

    return module


st.sidebar.title("Machine Learning Project")

selected_model = st.sidebar.selectbox(
    "Choose a Model",
    [
        "Car Price Prediction",
        "Flower Recognition",
        "Arabic News Classification"
    ]
)

if selected_model == "Car Price Prediction":

    load_model_app(
        MODEL_1_PATH,
        "model_1",
        BASE_DIR / "PartA"
    )

elif selected_model == "Flower Recognition":

    load_model_app(
        MODEL_2_PATH,
        "model_1",
        BASE_DIR / "PartB"
    )

else:

    load_model_app(
        MODEL_3_PATH,
        "model_2",
        BASE_DIR / "PartC"
    )
