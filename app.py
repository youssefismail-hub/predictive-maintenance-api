from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Predictive Maintenance API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models
model_binary = joblib.load("modele_binaire_optimise.pkl")
model_type = joblib.load("modele_type_optimise.pkl")
scaler = joblib.load("scaler.pkl")
params = joblib.load("params.pkl")

SEUIL = params["seuil"]
FEATURES = params["features"]

# Input schema
class MachineData(BaseModel):
    air_temp: float
    process_temp: float
    rotational_speed: float
    torque: float
    tool_wear: float

def create_features(data: MachineData):
    air = data.air_temp
    process = data.process_temp
    rpm = data.rotational_speed
    torque = data.torque
    wear = data.tool_wear

    temp_diff = process - air
    temp_ratio = process / air
    power = torque * rpm
    strain = torque / (wear + 1)
    specific_power = power / (rpm + 1)
    thermal_stress = temp_diff * power
    wear_rate = wear / (rpm + 1)
    torque_temp = torque * process
    rpm_squared = rpm ** 2
    efficiency = rpm / (torque + 1)

    return np.array([[
        air, process, rpm, torque, wear,
        temp_diff, temp_ratio, power, strain,
        specific_power, thermal_stress, wear_rate,
        torque_temp, rpm_squared, efficiency
    ]])

@app.get("/")
def root():
    return {"message": "API is running ✅"}


@app.post("/predict")
def predict(data: MachineData):

    X = create_features(data)
    X_scaled = scaler.transform(X)

    # Binary prediction
    proba = model_binary.predict_proba(X_scaled)[0][1]
    failure = int(proba > SEUIL)

    result = {
        "failure_probability": float(proba),
        "failure": failure
    }

    # If failure → predict type
    if failure == 1:
        type_pred = model_type.predict(X_scaled)[0]
        result["failure_type"] = int(type_pred)
    else:
        result["failure_type"] = None

    return result