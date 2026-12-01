
import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Price Prediction")
st.write("Enter the car specifications to predict its price.")


@st.cache_resource
def load_models():
    BASE_DIR = Path(__file__).resolve().parent
    MODEL_PATH = BASE_DIR / "car_price_models.joblib"
    return joblib.load(MODEL_PATH)

data = load_models()

models = data['models']
feature_cols = data['feature_cols']


st.subheader("Car Specifications")

col1, col2, col3 = st.columns(3)

with col1:
    manufacturer = st.selectbox(
        "Manufacturer",
        ["BMW", "Mercedes-Benz", "Toyota", "Hyundai", "KIA", "Lexus", "Other"]
    )

    prod_year = st.number_input(
        "Production Year",
        min_value=1950,
        max_value=2026,
        value=2018
    )

    category = st.selectbox(
        "Category",
        ["Sedan", "Jeep", "Hatchback", "Coupe", "Universal", "Microbus", "Other"]
    )

    leather = st.selectbox(
        "Leather Interior",
        ["Yes", "No"]
    )

    fuel_type = st.selectbox(
        "Fuel Type",
        ["Petrol", "Diesel", "Hybrid", "Electric", "LPG", "CNG", "Plug-in Hybrid"]
    )

with col2:
    engine_volume = st.number_input(
        "Engine Volume (L)",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.1
    )

    turbo = st.selectbox(
        "Turbo",
        ["No", "Yes"]
    )

    mileage = st.number_input(
        "Mileage (km)",
        min_value=0,
        value=100000
    )

    cylinders = st.number_input(
        "Cylinders",
        min_value=1,
        max_value=16,
        value=4
    )

    gearbox = st.selectbox(
        "Gear Box Type",
        ["Automatic", "Manual", "Tiptronic", "Variator"]
    )

with col3:
    drive_wheels = st.selectbox(
        "Drive Wheels",
        ["Front", "Rear", "4x4"]
    )

    doors = st.number_input(
        "Doors",
        min_value= 2,
        max_value= 5,
        value= 4
    )

    wheel = st.selectbox(
        "Wheel",
        ["Left wheel", "Right-hand drive"]
    )

    color = st.selectbox(
        "Color",
        ["Black", "White", "Silver", "Grey", "Blue", "Red", "Other"]
    )

    airbags = st.number_input(
        "Airbags",
        min_value=0,
        max_value=20,
        value=6
    )

    levy = st.number_input(
        "Levy",
        min_value=0,
        value=1000
    )


st.subheader("Prediction Settings")

model_name = st.selectbox(
    "Choose Prediction Model",
    list(models.keys())
)


if st.button("Predict Car Price", type="primary"):

    input_data = pd.DataFrame([{
        'Levy': levy,
        'Manufacturer': manufacturer,
        'Prod. year': prod_year,
        'Category': category,
        'Leather interior': leather,
        'Fuel type': fuel_type,
        'Engine volume': engine_volume,
        'Turbo': turbo,
        'Mileage': mileage,
        'Cylinders': cylinders,
        'Gear box type': gearbox,
        'Drive wheels': drive_wheels,
        'Doors': doors,
        'Wheel': wheel,
        'Color': color,
        'Airbags': airbags,
        'Age': 2026 - prod_year
    }])

    input_encoded = pd.get_dummies(input_data)

    input_encoded = input_encoded.reindex(
        columns=feature_cols,
        fill_value=0
    )

    selected_model = models[model_name]

    prediction = selected_model.predict(input_encoded)[0]

    if not np.isfinite(prediction) or prediction <= 0:

        st.error(
            "The model produced an invalid price prediction. "
            "Please check the entered specifications or try another model."
        )

    else:

        st.success("Prediction completed successfully!")

        st.metric(
            label=f"Predicted Car Price ({model_name})",
            value=f"{prediction:,.2f}"
        )

        
