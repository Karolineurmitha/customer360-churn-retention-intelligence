# Customer360 – Churn Retention Intelligence

An interactive customer analytics and churn prediction platform powered by Machine Learning.

## Project Overview

Customer360 is a machine learning project designed to predict customer churn and help businesses identify customers who may be at risk of leaving.

The application analyzes customer demographics, service subscriptions, tenure, contract details, and billing information to estimate churn probability and provide retention recommendations.

## Key Features

- Customer data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Logistic Regression and Random Forest model comparison
- Machine learning probability calibration
- Churn probability prediction
- Adjustable classification threshold
- Interactive Streamlit dashboard
- Customer retention recommendations

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Git and GitHub

## Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains customer information, service details, billing information, and churn status.

The original dataset contains 7,043 records. After cleaning missing TotalCharges values, 7,032 records remain.

## Machine Learning

Two classification algorithms were evaluated:

1. Logistic Regression
2. Random Forest Classifier

Logistic Regression was selected based on its cross-validation ROC-AUC performance.

The selected model was calibrated using sigmoid calibration.

### Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 80.53% |
| Precision | 64.97% |
| Recall | 58.02% |
| F1-Score | 61.30% |
| ROC-AUC | 83.52% |

These metrics represent the calibrated model evaluated at a 0.50 classification threshold.

The dashboard uses a 0.40 decision threshold to identify more potentially at-risk customers.

*Note: The threshold comparison is exploratory and should be independently validated before production use.*

## Project Structure

```text
customer360-churn-retention-intelligence/
│
├── data/
│
├── dashboard/
│   └── app.py
│
├── notebooks/
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_model.py
│   ├── predict.py
│   ├── validate_model.py
│   └── tune_threshold.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Karolineurmitha/customer360-churn-retention-intelligence.git
```

### 2. Navigate into the project

```bash
cd customer360-churn-retention-intelligence
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```bash
.venv\Scripts\Activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Add the dataset

Download the IBM Telco Customer Churn CSV dataset and place the original file inside the `data` folder.

Expected filename:

```text
WA_Fn-UseC_-Telco-Customer-Churn.csv
```

### 7. Run data preprocessing

```bash
python src/data_preprocessing.py
```

### 8. Run exploratory data analysis

```bash
python src/eda.py
```

### 9. Train the machine learning model

```bash
python src/train_model.py
```

### 10. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

## Dashboard

The Streamlit application allows users to enter customer information and receive:

- Predicted churn probability
- CHURN or STAY classification
- Retention recommendations

![Customer360 Dashboard](screenshots/customer360_dashboard.png)
The Streamlit application allows users to enter customer information and receive

## Future Improvements

- Interactive customer segmentation
- Advanced model optimization
- Model explainability using SHAP
- Improved probability calibration evaluation
- Deployment to a cloud platform
