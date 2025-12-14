# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# ---------------------------
# Load trained model
# ---------------------------
model = joblib.load("xgb_house_price_model.pkl")

app = FastAPI(title="House Price Prediction API")

# ---------------------------
# Input schema
# ---------------------------
class HouseInput(BaseModel):
    Location: str
    Size: float
    Bedrooms: int
    Bathrooms: int
    Year_Built: int
    Condition: str
    Type: str

# ---------------------------
# Prediction endpoint
# ---------------------------
@app.post("/predict")
def predict_price(data: HouseInput):

    # Convert input to DataFrame
    df = pd.DataFrame([{
        'Location': data.Location,
        'Size': data.Size,
        'Bedrooms': data.Bedrooms,
        'Bathrooms': data.Bathrooms,
        'Year Built': data.Year_Built,
        'Condition': data.Condition,
        'Type': data.Type,
        'Sale_Year': 2025   # assuming current year for prediction
    }])

    # Feature engineering (same as training)
    df['Property_Age'] = df['Sale_Year'] - df['Year Built']
    df['Beds_per_1000sqft'] = df['Bedrooms'] / (df['Size'] / 1000)
    df['Baths_per_1000sqft'] = df['Bathrooms'] / (df['Size'] / 1000)

    df['Age_Bucket'] = pd.cut(
        df['Property_Age'],
        bins=[0, 10, 30, 60, 150],
        labels=['New', 'Mid', 'Old', 'Very_Old']
    )

    df = df.drop(columns=['Sale_Year'])

    # Predict (log → exp)
    log_price = model.predict(df)[0]
    price = float(np.exp(log_price))

    return {"predicted_price": round(price, 2)}
