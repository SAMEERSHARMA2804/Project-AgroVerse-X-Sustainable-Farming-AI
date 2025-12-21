import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
data = pd.read_csv("powerbi_data.csv")

# Select features and target
X = data[[
    "Rainfall_mm",
    "Temperature_C",
    "Soil_Quality",
    "Fertilizer_kg_per_acre"
]]
y = data["Predicted_Yield"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save trained model
joblib.dump(model, "yield_model.pkl")

print("Model trained successfully")
