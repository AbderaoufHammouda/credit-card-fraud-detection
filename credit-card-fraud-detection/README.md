# Credit Card Fraud Detection

A binary classification workflow for identifying potentially fraudulent card transactions. The project emphasizes the practical challenges of highly imbalanced data and threshold selection.

## Dataset
Download the **Credit Card Fraud Detection** dataset from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place `creditcard.csv` in `data/creditcard.csv`. Do not commit the dataset unless you have checked its license and GitHub file-size limits.

## Quick start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
streamlit run app/streamlit_app.py
```

## What it does
- Validates the expected `Class` target column
- Uses a stratified holdout split
- Compares a class-weighted Logistic Regression baseline with a Random Forest
- Reports precision, recall, F1, ROC-AUC, average precision, and confusion matrix
- Saves the best model and selected threshold

## Important interpretation
Accuracy is misleading for highly imbalanced fraud data. Prioritize precision/recall and the precision-recall curve. The default threshold is not automatically the business-optimal threshold; costs of false positives and missed fraud must be considered.

## Project structure
```text
credit-card-fraud-detection/
├── app/streamlit_app.py
├── data/                    # add creditcard.csv locally
├── models/                  # generated after training
├── src/
│   ├── __init__.py
│   ├── data.py
│   └── train.py
├── requirements.txt
└── README.md
```
