import os
from data_preprocessing1 import load_invoice_data, create_invoice_risk_label, split_data, scale_features, apply_labels
from modeling_evaluation1 import train_random_forest, evaluate_classifier
import joblib

# NOTE: this saves into Machine Learning Project/invoice_flagging/models/
# Make sure predict_invoice_flag.py's MODEL_PATH/SCALER_PATH point here too.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "invoice_flagging", "models")
os.makedirs(MODEL_DIR, exist_ok=True)
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
MODEL_PATH = os.path.join(MODEL_DIR, "predict_flag_invoice.pkl")

FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]

TARGET = "flag_invoice"

def main():

    # Load data
    df = load_invoice_data()
    df = apply_labels(df)

    # Prepare data
    X_train, X_test, y_train, y_test = split_data(df, FEATURES, TARGET)
    X_train_scaled, X_test_scaled = scale_features(
        X_train, X_test, SCALER_PATH
    )

    # Train and evaluate models
    grid_search = train_random_forest(X_train_scaled, y_train)

    evaluate_classifier(
        grid_search.best_estimator_,
        X_test_scaled,
        y_test,
        "Random Forest Classifier"
    )

    # Save best model
    joblib.dump(grid_search.best_estimator_, MODEL_PATH)
    print(f"\nModel saved: {MODEL_PATH}")
    print(f"Scaler saved: {SCALER_PATH}")

if __name__ == "__main__":
    main()