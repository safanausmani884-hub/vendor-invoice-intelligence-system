import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# NOTE: confirm these match the folder train1.py actually saved into.
# Adjust "invoice_flagging" below if your project uses a different folder name.
MODEL_PATH = os.path.join(BASE_DIR, "invoice_flagging", "models", "predict_flag_invoice.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "invoice_flagging", "models", "scaler.pkl")

# Must match FEATURES order in train1.py exactly
FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]


def load_model(model_path: str = MODEL_PATH):
    """
    Load trained invoice risk classifier.
    """
    with open(model_path, "rb") as f:
        model = joblib.load(f)
    return model


def load_scaler(scaler_path: str = SCALER_PATH):
    """
    Load the StandardScaler fit during training.
    """
    with open(scaler_path, "rb") as f:
        scaler = joblib.load(f)
    return scaler


def predict_invoice_flag(input_data):
    """
    Predict whether a vendor invoice should be flagged for manual approval.
    """
    model = load_model()
    scaler = load_scaler()

    input_df = pd.DataFrame(input_data)
    input_df = input_df[FEATURES]  # enforce correct column selection/order

    scaled = scaler.transform(input_df)
    input_df['Predicted_Flag'] = model.predict(scaled)
    return input_df


if __name__ == "__main__":

    # Example inference run (local testing)
    sample_data = {
        "invoice_quantity": [50],
        "invoice_dollars": [352.95],
        "Freight": [1.73],
        "total_item_quantity": [162],
        "total_item_dollars": [2476.0]
    }

    prediction = predict_invoice_flag(sample_data)
    print(prediction)
