# Customer Churn Analysis

A machine learning project that explores customer churn patterns and builds a **Random Forest classification model** to predict whether a telecom customer is likely to leave the service.

The project uses Python for data preparation, exploratory data analysis (EDA), visualisation, model training, and evaluation. It also examines feature importance to identify customer attributes that contribute most to the model's predictions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Business Objective](#business-objective)
- [Dataset](#dataset)
- [Technologies and Libraries](#technologies-and-libraries)
- [Project Workflow](#project-workflow)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Machine Learning Model](#machine-learning-model)
- [Model Performance](#model-performance)
- [Feature Importance](#feature-importance)
- [Key Findings](#key-findings)
- [How to Run the Project](#how-to-run-the-project)
- [Project Structure](#project-structure)
- [Limitations and Future Improvements](#limitations-and-future-improvements)

---

## Project Overview

Customer churn occurs when a customer stops using a company's products or services. Understanding churn is important for businesses because retaining existing customers can be more cost-effective than acquiring new ones.

In this project, customer information is analysed to understand churn behaviour. A Random Forest classifier is trained using customer demographics, account details, service subscriptions, and billing information. The model's performance is evaluated using accuracy, a confusion matrix, and a classification report.

The notebook also ranks features by their importance to the trained model.

## Business Objective

The main objectives are to:

- Explore customer data and understand the distribution of churn.
- Identify patterns and customer characteristics associated with churn.
- Prepare the dataset for machine learning.
- Build a model that classifies customers as churned or not churned.
- Evaluate the model's predictive performance.
- Identify the features that have the greatest influence on model predictions.

**Business question:** Can customer and service information help identify customers who are at a higher risk of leaving?

## Dataset

The notebook uses a telecom customer churn dataset loaded from a CSV file named:

`Customer Churn Dataset.csv`

The dataset contains customer-level information, including:

| Feature group | Example columns | Description |
|---|---|---|
| Customer profile | `gender`, `SeniorCitizen`, `Partner`, `Dependents` | Basic customer and household information |
| Account information | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod` | Customer relationship and account details |
| Services | `PhoneService`, `InternetService`, `OnlineSecurity`, `TechSupport`, `StreamingTV` | Services subscribed to by the customer |
| Charges | `MonthlyCharges`, `TotalCharges` | Customer billing information |
| Target | `Churn` | Whether the customer left the service |

The notebook reports **7,032 rows and 21 columns** at the initial inspection stage. The `customerID` field is removed before modelling because it is an identifier rather than a useful customer-behaviour feature.

> **Dataset note:** The CSV file is not included in this notebook upload. Add the dataset to your repository only if you have the right to redistribute it, and update the loading path as described below.

## Technologies and Libraries

- **Python** — programming language
- **Pandas** — data loading, cleaning, and manipulation
- **NumPy** — numerical operations and missing-value handling
- **Matplotlib** — charts and visualisations
- **Seaborn** — statistical plots and heatmaps
- **Scikit-learn** — data splitting, label encoding, Random Forest, and model evaluation
- **Jupyter Notebook** — interactive analysis environment

## Project Workflow

The notebook follows these steps:

1. **Import libraries**  
   Imports NumPy, Pandas, Matplotlib, Seaborn, and the required Scikit-learn modules.

2. **Load and inspect the data**  
   Reads the CSV file and examines sample records, data types, dimensions, and dataset information.

3. **Check and prepare data**  
   Checks for missing values and duplicate records. Blank strings in `TotalCharges` are replaced with `NaN`, and the column is converted to a numeric data type.

4. **Remove unnecessary information**  
   Removes duplicate records and drops `customerID`.

5. **Perform exploratory data analysis**  
   Uses descriptive statistics and visualisations to examine churn distribution and relationships between churn and selected customer attributes.

6. **Explore correlations**  
   Encodes categorical columns in a copy of the dataset and plots a correlation heatmap.

7. **Encode categorical variables**  
   Applies `LabelEncoder` to object-type columns so they can be used by the machine learning model.

8. **Separate features and target**  
   Uses all remaining columns except `Churn` as input features (`X`) and `Churn` as the target (`y`).

9. **Split the data**  
   Divides the data into training and testing sets using an 80:20 split and `random_state=42`.

10. **Train and evaluate the model**  
    Trains a Random Forest classifier, predicts the test-set labels, and evaluates the results.

11. **Analyse feature importance**  
    Ranks the model's features by importance and visualises the top ten.

## Exploratory Data Analysis

The notebook includes the following analyses:

- A count plot showing the overall distribution of churn.
- A count plot comparing churn across contract types.
- A count plot comparing churn by gender.
- A count plot comparing churn across internet service types.
- A histogram showing the distribution of monthly charges.
- A correlation heatmap for encoded dataset variables.

These visualisations help explore customer behaviour and identify patterns worth investigating further.

## Machine Learning Model

### Random Forest Classifier

The project uses Scikit-learn's `RandomForestClassifier`.

The model is initialised with:

```python
RandomForestClassifier(random_state=42)
```

The dataset is split as follows:

- **Training set:** 80%
- **Testing set:** 20%
- **Random state:** 42

The model is trained on the training data and evaluated on the unseen test data.

### Evaluation methods

The notebook uses:

- **Accuracy:** Overall proportion of correct predictions.
- **Confusion matrix:** Counts correct and incorrect predictions for each class.
- **Precision:** How many customers predicted to belong to a class actually belong to that class.
- **Recall:** How many actual customers in a class the model correctly identifies.
- **F1-score:** Harmonic mean of precision and recall.

## Model Performance

The notebook produced the following results:

### Accuracy

**79.25%**

### Confusion Matrix

The target labels are encoded as `0` and `1`. In the notebook's label encoding, `0` represents `No` and `1` represents `Yes`.

| Actual \ Predicted | No churn (0) | Churn (1) |
|---|---:|---:|
| No churn (0) | 932 | 101 |
| Churn (1) | 191 | 183 |

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| No churn (0) | 0.83 | 0.90 | 0.86 | 1,033 |
| Churn (1) | 0.64 | 0.49 | 0.56 | 374 |
| **Accuracy** | — | — | **0.79** | **1,407** |
| Macro average | 0.74 | 0.70 | 0.71 | 1,407 |
| Weighted average | 0.78 | 0.79 | 0.78 | 1,407 |

### Performance interpretation

The model correctly classifies approximately 79% of the test records. It performs better at identifying customers who do not churn than customers who do churn.

In particular, the churn class has a recall of **0.49**. This means the model identifies fewer than half of the actual churn cases in the test set. For a business use case focused on customer retention, improving churn recall would be an important next step.

## Feature Importance

The notebook extracts feature importance scores from the trained Random Forest model and displays the ten highest-ranked features.

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `TotalCharges` | 0.184953 |
| 2 | `MonthlyCharges` | 0.178014 |
| 3 | `tenure` | 0.154510 |
| 4 | `Contract` | 0.080585 |
| 5 | `PaymentMethod` | 0.052031 |
| 6 | `OnlineSecurity` | 0.048509 |
| 7 | `TechSupport` | 0.047581 |
| 8 | `InternetService` | 0.026813 |
| 9 | `gender` | 0.026715 |
| 10 | `OnlineBackup` | 0.025883 |

The model gives the highest importance to `TotalCharges`, `MonthlyCharges`, and `tenure`, followed by `Contract` and `PaymentMethod`.

**Important:** Feature importance describes how the fitted model uses features to make predictions. It does not prove that a feature causes churn or establish the direction of its relationship with churn.

## Key Findings

Based on the notebook's exploratory analysis and model output:

- Billing-related features (`TotalCharges` and `MonthlyCharges`) rank highly in the model's feature importance results.
- Customer tenure is another important feature.
- Contract type and payment method also contribute to the model's predictions.
- Online security and technical support appear among the ten most important features.
- The model is more successful at identifying non-churning customers than churning customers.

These findings can help guide further investigation into customer retention strategies. They should be treated as analytical signals rather than proof of causation.

## How to Run the Project

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install the required libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 4. Add the dataset

Place `Customer Churn Dataset.csv` in the project directory, or update the notebook's CSV path to match its location.

The original notebook uses a local Windows file path. For easier use on another computer, replace it with a relative path, for example:

```python
df = pd.read_csv("Customer Churn Dataset.csv")
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `Customer Churn Analysis.ipynb` and run the cells from top to bottom.

## Project Structure

A suggested GitHub repository structure is:

```text
Customer-Churn-Analysis/
│
├── Customer Churn Analysis.ipynb
├── Customer Churn Dataset.csv   # Include only if redistribution is permitted
├── README.md
└── requirements.txt             # Optional: dependency list
```

## Limitations and Future Improvements

The current notebook provides a useful baseline, but several improvements could make the analysis and model more reliable:

1. **Use a preprocessing pipeline:** Fit categorical encoders on the training data only and apply the same fitted transformations to the test data. This avoids using test-set information during preprocessing.
2. **Improve categorical encoding:** Consider one-hot encoding for nominal categories instead of assigning arbitrary integer values with `LabelEncoder`.
3. **Handle class imbalance:** Evaluate class weights or resampling techniques to improve detection of churn cases.
4. **Tune model parameters:** Use cross-validation and `GridSearchCV` or `RandomizedSearchCV` to identify better Random Forest settings.
5. **Evaluate more metrics:** Track ROC-AUC, precision-recall AUC, and class-specific recall, not just accuracy.
6. **Compare models:** Test Logistic Regression, Decision Tree, Gradient Boosting, or other suitable classifiers against the Random Forest baseline.
7. **Improve interpretability:** Use permutation importance or SHAP to better understand model predictions.
8. **Validate data cleaning:** Check the number of missing values after converting `TotalCharges` and explicitly decide how to handle any missing records.
9. **Make the analysis reproducible:** Add a `requirements.txt` file, use relative paths, and document the dataset source and version.

---

## Conclusion

This project demonstrates an end-to-end customer churn analysis workflow, from data preparation and exploratory analysis to machine learning and model interpretation.

The Random Forest model achieved **79.25% accuracy** on the test set. The analysis identified total charges, monthly charges, tenure, and contract type among the most important model features. However, the churn recall of 0.49 indicates that the model misses a substantial share of actual churn cases.

The project provides a starting point for using customer data to understand churn patterns and support data-driven customer retention decisions.
