import os
import joblib
import pandas as pd

# Resolves path to: Machine Learning Project/freight_cost_prediction/models/predict_freight_model.pkl
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "freight_cost_prediction", "models", "predict_freight_model.pkl")

# Must match the feature order used in data_preprocessing.py / train.py
FEATURES = ["Quantity", "Dollars"]


def load_model(model_path: str = MODEL_PATH):
    """
    Load trained freight cost prediction model.
    """
    with open(model_path, "rb") as f:
        model = joblib.load(f)
    return model


def predict_freight_cost(input_data):
    """
    Predict freight cost for new vendor invoices.
    """
    model = load_model()
    input_df = pd.DataFrame(input_data)
    input_df = input_df[FEATURES]  # enforce correct column selection/order
    input_df['Predicted_Freight'] = model.predict(input_df).round()
    return input_df


if __name__ == "__main__":

    # Example inference run (local testing)
    sample_data = {
        "Quantity": [1200, 800, 400, 50],
        "Dollars": [18500, 9000, 3000, 200]
    }

    prediction = predict_freight_cost(sample_data)
    print(prediction)