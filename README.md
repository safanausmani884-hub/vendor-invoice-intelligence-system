# 📦 Vendor Invoice Intelligence Portal

A machine learning project that helps finance and procurement teams by:
- **Predicting freight costs** for vendor invoices based on quantity and dollar amount
- **Flagging risky or abnormal invoices** for manual approval based on cost, freight, and delivery patterns

Built with `scikit-learn` for modeling and `Streamlit` for the interactive web app.

## Features

- **Freight Cost Prediction** — trains and compares Linear Regression, Decision Tree, and Random Forest models, automatically selecting the best-performing one (by MAE) to use in production.
- **Invoice Risk Flagging** — a Random Forest classifier (tuned via GridSearchCV) that flags invoices likely to need manual review, based on discrepancies between invoice and purchase-order data, plus receiving delays.
- **Interactive Dashboard** — a Streamlit app where users can input invoice details and get real-time predictions from both models.

## Project Structure

```
├── app.py                          # Streamlit web app
├── data/
│   └── inventory.db                # SQLite database (not included — see Setup)
├── freight_cost_prediction/
│   ├── data_preprocessing.py       # Loads & prepares freight data
│   ├── model_evaluation.py         # Trains/evaluates freight models
│   ├── train.py                    # Training entry point
│   └── models/
│       └── predict_freight_model.pkl
├── invoice_flagging/
│   ├── data_preprocessing1.py      # Loads & prepares invoice risk data
│   ├── modeling_evaluation1.py     # Trains/evaluates the classifier
│   ├── train1.py                   # Training entry point
│   └── models/
│       ├── predict_flag_invoice.pkl
│       └── scaler.pkl
├── inference/
│   ├── predict_freight.py          # Loads freight model, runs predictions
│   └── predict_invoice_flag.py     # Loads classifier, runs predictions
├── requirements.txt
└── README.md
```

## Setup

1. Clone the repository.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Place your `inventory.db` SQLite database in the `data/` folder. It should contain `vendor_invoice` and `purchases` tables (see `data_preprocessing.py` / `data_preprocessing1.py` for the expected schema).

## Training the Models

Train the freight cost model:
```
python freight_cost_prediction/train.py
```

Train the invoice risk classifier:
```
python invoice_flagging/train1.py
```

Both scripts save their trained model (and scaler, for the classifier) into their respective `models/` folders.

## Running the App

```
streamlit run app.py
```

This launches the dashboard at `http://localhost:8501`, where you can:
- Enter quantity and dollar amount to get a predicted freight cost
- Enter invoice details to check whether it should be flagged for manual approval

## Tech Stack

- Python, pandas, scikit-learn
- SQLite (data storage)
- Streamlit, Plotly (dashboard)
- joblib (model persistence)

## Notes

- Model files (`.pkl`) and the database (`.db`) are excluded from version control via `.gitignore` — you'll need to generate your own by running the training scripts against your data.
- This is an internal analytics tool; predictions are intended to support, not replace, human review of vendor invoices.
