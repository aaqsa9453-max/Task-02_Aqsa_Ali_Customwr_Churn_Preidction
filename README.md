# Customer Churn Prediction

**Devixo Solutions - Task 02: Build and Compare Machine Learning Models**

## Objective

Predict whether a telecom customer will churn, then compare classification models using a held-out test set and cross-validation.

## Dataset

This project uses the Telco Customer Churn dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The CSV contains 7,043 records and 21 columns, including the churn target. See [data/README.md](data/README.md) for download and placement instructions.

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, and Jupyter Notebook.

## Workflow

1. Convert `TotalCharges` to numeric and impute missing values within the training pipeline.
2. Check for duplicate rows, remove the customer identifier, then remove duplicate feature/target rows.
3. Engineer `AvgMonthlySpend`; stratify the data into 80% training and 20% test sets.
4. One-hot encode categorical columns and scale numerical columns using a training-only preprocessing pipeline.
5. Train Logistic Regression, Decision Tree, Random Forest, and K-Nearest Neighbors classifiers.
6. Evaluate accuracy, precision, recall, F1 score, and confusion matrices. Compare training time and model trade-offs.
7. Use 5-fold stratified cross-validation and GridSearchCV to tune Logistic Regression and Random Forest.

## Baseline Model Comparison

The table reports held-out test metrics. Training time is the single measured model-fit duration and can vary by machine.

| Model | Training Time (s) | CV F1 | Accuracy | Precision | Recall | F1 Score | Advantages | Limitations |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Logistic Regression | 0.2142 | 0.5957 | 0.8014 | 0.6587 | 0.5188 | 0.5805 | Simple, fast, easy to interpret | Assumes a linear decision boundary in log-odds |
| Decision Tree | 0.2110 | 0.5584 | 0.7957 | 0.6239 | 0.5753 | 0.5986 | Easy to visualize and explain | Can overfit; sensitive to data changes |
| Random Forest | 5.5886 | 0.5577 | 0.7865 | 0.6277 | 0.4758 | 0.5413 | Captures non-linear patterns; more stable than one tree | Slower and harder to interpret |
| KNN | 0.1858 | 0.5891 | 0.7843 | 0.6049 | 0.5349 | 0.5678 | Simple approach with little training work | Slow prediction on large data; sensitive to scaling |

## Hyperparameter Tuning

| Tuned Model | CV F1 | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6314 | 0.7388 | 0.5043 | 0.7823 | 0.6133 |
| Random Forest | 0.6389 | 0.7594 | 0.5322 | 0.7554 | 0.6244 |

## Conclusion

**Recommended model: tuned Random Forest.** It achieved the highest mean 5-fold cross-validation F1 score (0.6389) among the baseline and tuned candidates. On the held-out test set it achieved an F1 score of 0.6244 and recall of 0.7554. Its higher recall means it identified more churners than the untuned models, at the cost of lower precision and accuracy. Selection is based on cross-validation F1 rather than test-set performance, keeping the test set for final evaluation.

## How to Run

From the project root:

```bash
pip install -r requirements.txt
jupyter notebook
```

Open `notebooks/customer_churn_prediction.ipynb` and run all cells. The notebook reads the CSV from `data/` and writes the comparison CSVs and charts to `results/`. See [data/README.md](data/README.md) if the CSV is not present in your checkout.

## Project Structure

```text
customer-churn-prediction/
├── data/
│   ├── README.md
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # locally available; excluded by .gitignore
├── notebooks/
│   └── customer_churn_prediction.ipynb
├── results/
│   ├── README.md
│   ├── churn_distribution.png
│   ├── confusion_matrices.png
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   └── tuned_results.csv
├── .gitignore
├── LICENSE
└── requirements.txt
```
