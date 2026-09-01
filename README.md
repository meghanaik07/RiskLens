# 🛡️ RiskLens

## Fraud Risk Intelligence System

RiskLens is a machine learning-based fraud risk assessment system designed to identify potentially fraudulent credit card transactions and provide an understandable risk assessment for each transaction.

The system uses a **Random Forest classifier**, **SMOTE** for handling class imbalance, and **SHAP TreeExplainer** for transaction-level model explainability. A **Streamlit dashboard** presents the fraud probability, risk score, risk level, SHAP feature contributions, and transaction details.

---

## 🎯 Project Objective

Credit card fraud detection is challenging because fraudulent transactions represent only a very small portion of the total transactions.

The objectives of RiskLens are to:

* Detect potentially fraudulent transactions
* Handle severe class imbalance using SMOTE
* Train a machine learning fraud detection model
* Calculate transaction-level fraud probability
* Convert fraud probability into an easy-to-understand risk score
* Categorize transactions into Low, Medium, or High Risk
* Explain individual predictions using SHAP
* Provide an interactive dashboard for transaction analysis

---

## 🚀 Key Features

### 1. Fraud Detection

RiskLens uses a **Random Forest Classifier** trained on SMOTE-balanced training data.

The model predicts whether a transaction is:

* `0` → Normal
* `1` → Fraudulent

### 2. Fraud Probability

The trained model generates a probability between 0 and 1 indicating the likelihood that a transaction is fraudulent.

### 3. Risk Score

The fraud probability is converted into a 0–100 risk score:

**Risk Score = Fraud Probability × 100**

For example:

* 1.06% fraud probability → 1.06/100 risk score
* 99.96% fraud probability → 99.96/100 risk score

### 4. Risk Classification

| Risk Score | Risk Level     |
| ---------- | -------------- |
| 0–29       | 🟢 Low Risk    |
| 30–69      | 🟠 Medium Risk |
| 70–100     | 🔴 High Risk   |

### 5. SHAP Explainability

RiskLens uses **SHAP (SHapley Additive exPlanations)** with `TreeExplainer` to explain individual Random Forest predictions.

For each analyzed transaction, the dashboard displays:

* Top contributing features
* SHAP contribution values
* Features increasing fraud risk
* Features decreasing fraud risk
* SHAP contribution chart

This helps answer:

> **"Why did the model make this prediction?"**

### 6. Interactive Streamlit Dashboard

The RiskLens dashboard allows a user to select a test transaction and view:

* Risk Score
* Fraud Probability
* Actual Class
* Risk Level
* SHAP feature contributions
* SHAP contribution chart
* Model input features

---

## 🧠 Machine Learning Approach

### Dataset

RiskLens uses a credit card transaction fraud dataset containing **284,807 transactions**.

The dataset contains:

* `Time`
* `V1`–`V28`
* `Amount`
* `Class`

The model uses **30 transaction features**:

> Time + V1–V28 + Amount

The target variable is:

* `0` → Normal transaction
* `1` → Fraudulent transaction

The dataset is highly imbalanced, with fraudulent transactions representing a very small fraction of the total data.

---

## 🔄 Machine Learning Pipeline

```text
Credit Card Transaction Dataset
              ↓
       Data Exploration
              ↓
        Preprocessing
              ↓
       Train/Test Split
              ↓
       SMOTE Balancing
       (Training Data)
              ↓
      Random Forest Model
              ↓
       Model Evaluation
              ↓
      Fraud Probability
              ↓
         Risk Score
     Probability × 100
              ↓
         Risk Level
   Low / Medium / High
              ↓
      SHAP TreeExplainer
              ↓
   Transaction Explanation
              ↓
    Streamlit RiskLens App
```

### Important

**SMOTE is applied only to the training data**, while the test data remains representative of the original class distribution for evaluation.

---

## 🏗️ System Architecture

The complete RiskLens system consists of data processing, machine learning, prediction, explainability, and dashboard components.

```mermaid
flowchart LR

    A["Credit Card Dataset<br/>Time, V1–V28, Amount"] --> B["Data Exploration<br/>Pandas + Visualization"]

    B --> C["Preprocessing<br/>Scaling + Data Preparation"]

    C --> D["Train / Test Split"]

    D --> E["SMOTE<br/>Training Data Balancing"]

    E --> F["Random Forest<br/>Fraud Classifier"]

    F --> G["Fraud Probability"]

    G --> H["Risk Score<br/>Probability × 100"]

    H --> I["Risk Level<br/>Low / Medium / High"]

    G --> J["SHAP TreeExplainer"]

    J --> K["Feature Contributions<br/>Increase / Decrease Risk"]

    I --> L["RiskLens<br/>Streamlit Dashboard"]

    K --> L

    G --> L

    L --> M["Risk Assessment<br/>SHAP Insights<br/>Transaction Features"]
```

---

## 📊 Model Performance

The Random Forest model with SMOTE achieved the following evaluation results on the test set:

| Metric    | Random Forest + SMOTE |
| --------- | --------------------- |
| Accuracy  | 99.84%                |
| Precision | 52.10%                |
| Recall    | 88.78%                |
| F1 Score  | 65.66%                |
| ROC-AUC   | 98.49%                |

### Confusion Matrix

```text
                 Predicted
                Normal  Fraud

Actual Normal    56784     80
Actual Fraud        11     87
```

The model achieves high recall, which is particularly important in fraud detection because missing fraudulent transactions can be costly.

---

## 🤖 Model Configuration

The Random Forest model used in RiskLens was configured with:

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
```

SMOTE was used to address the class imbalance in the training data.

---

## 🔎 Explainability with SHAP

RiskLens uses:

```python
shap.TreeExplainer(model)
```

to calculate feature-level contributions for an individual transaction.

The explanation distinguishes between:

* 🔴 Positive contribution → pushes the prediction toward fraud
* 🟢 Negative contribution → pushes the prediction away from fraud

This provides transaction-level interpretability rather than relying only on the model's final prediction.

---

## 🖥️ Dashboard

The application is developed using **Streamlit**.

The dashboard provides:

```text
Transaction Selection
        ↓
Fraud Probability
        ↓
Risk Score
        ↓
Risk Level
        ↓
SHAP Explanation
        ↓
Model Input Features
```

Example high-risk transaction demonstrated in the application:

```text
Transaction: #840
Fraud Probability: 99.96%
Risk Score: 99.96/100
Actual Class: Fraud
Risk Level: High Risk
```

Example low-risk transaction:

```text
Transaction: #0
Fraud Probability: 1.06%
Risk Score: 1.06/100
Actual Class: Normal
Risk Level: Low Risk
```

---

## 🛠️ Technology Stack

| Technology       | Purpose                            |
| ---------------- | ---------------------------------- |
| Python           | Core programming language          |
| Pandas           | Data manipulation and analysis     |
| NumPy            | Numerical operations               |
| Scikit-learn     | Machine learning and preprocessing |
| Imbalanced-learn | SMOTE class balancing              |
| SHAP             | Model explainability               |
| Joblib           | Model and data serialization       |
| Streamlit        | Interactive dashboard              |
| Matplotlib       | Data visualization                 |

---

## 📁 Project Structure

```text
RiskLens/
│
├── app/
│   └── app.py
│
├── data/
│   └── creditcard.csv
│
├── docs/
│
├── models/
│   ├── final_fraud_model.pkl
│   ├── fraud_rf_model.pkl
│   ├── processed_data.pkl
│   ├── risklens_final_model.pkl
│   └── test_data.pkl
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_model_training.ipynb
│
├── .gitignore
└── README.md
```

> **Note:** Dataset and trained model files are excluded from the Git repository through `.gitignore` because of file size and repository management considerations. The project can be reproduced locally using the notebooks and the required dataset/model artifacts.

---

## ▶️ Running RiskLens Locally

### 1. Clone the repository

```bash
git clone https://github.com/meghanaik07/RiskLens.git
cd RiskLens
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

**Windows PowerShell:**

```powershell
venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install streamlit pandas numpy scikit-learn imbalanced-learn shap joblib matplotlib
```

### 5. Ensure the required model and test-data files are available

Place the required `.pkl` files inside:

```text
models/
```

### 6. Run the Streamlit application

```bash
streamlit run app/app.py
```

The application will open in the browser.

---

## 📓 Notebooks

The project contains three notebooks covering the main machine learning workflow:

### `01_data_exploration.ipynb`

Includes:

* Dataset inspection
* Class distribution analysis
* Feature exploration
* Statistical analysis
* Data visualization

### `02_preprocessing.ipynb`

Includes:

* Data preparation
* Feature preprocessing
* Train/test split
* Class imbalance handling using SMOTE

### `03_model_training.ipynb`

Includes:

* Random Forest training
* Model evaluation
* Performance metrics
* Confusion matrix
* Feature importance analysis
* Model saving

---

## 🔬 Project Highlights

RiskLens demonstrates an end-to-end machine learning workflow:

**Data → Preprocessing → Imbalanced Data Handling → Model Training → Prediction → Risk Scoring → Explainability → Deployment**

The project focuses not only on detecting fraud but also on making individual model decisions easier to understand through SHAP explanations.

---

## 🎯 Future Improvements

Potential future improvements include:

* Real-time transaction ingestion
* Integration with a production database
* Model monitoring and drift detection
* Threshold optimization based on business requirements
* Additional fraud detection algorithms
* Automated model retraining
* Improved dashboard analytics
* Deployment as a cloud-based application
* Integration with an alert/notification system

---

## 👩‍💻 Author

**Megha Naik**

RiskLens was developed as a machine learning project focused on fraud detection, explainable AI, and interactive data applications.

---

## 📌 Project Repository

GitHub:
https://github.com/meghanaik07/RiskLens
