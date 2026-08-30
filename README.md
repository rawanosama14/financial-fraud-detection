
# Fraud Detection System

## Overview
An intelligent fraud detection system built using advanced machine learning models (specifically **XGBoost**) and powered by an interactive **Streamlit** dashboard for real-time anomaly detection and transaction analysis.

---

## Features
- **Real-time Prediction:** Instant classification of transactions as legitimate or fraudulent.
- **Interactive Dashboard:** Built with Streamlit for seamless data visualization and exploratory data analysis (EDA).
- **Optimized ML Pipeline:** Utilizes XGBoost with hyperparameter tuning for high precision and minimal false positives.

---

## Tech Stack
- **Machine Learning:** XGBoost, Scikit-Learn
- **Data Processing:** Pandas, NumPy
- **Dashboard Interface:** Streamlit
- **Language:** Python 3.9+

---

## Project Structure
```text
Fraud-Detection-System/
├── model/
│   └── xgboost_fraud_model.json    # Trained XGBoost model weights
├── data/
│   └── transactions.csv            # Sample dataset
├── app.py                          # Streamlit application entry point
├── requirements.txt                # Project dependencies
└── README.md                       # Project documentation

```

---

## Installation & Setup

1. **Clone the repository:**
```bash
git clone [https://github.com/your-username/Fraud-Detection-System.git](https://github.com/your-username/Fraud-Detection-System.git)
cd Fraud-Detection-System

```


2. **Install dependencies:**
```bash
pip install -r requirements.txt

```


3. **Run the Streamlit application:**
```bash
streamlit run app.py

```



---

## Requirements (`requirements.txt`)

```text
xgboost>=1.7.0
streamlit>=1.20.0
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.1.0
matplotlib>=3.6.0
seaborn>=0.12.0

