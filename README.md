# Machine Learning Assignment 2

## 1. Problem Statement
The objective is to implement multiple classification algorithms on a common dataset, evaluate them using standard classification metrics, and demonstrate the trained models through an interactive Streamlit application.

## 2. Dataset Description
**Dataset:** Breast Cancer Wisconsin (Diagnostic)

The dataset is a binary classification dataset originally available through the UCI Machine Learning Repository. It contains **569 instances and 30 numerical features**, satisfying the assignment minimum of 500 instances and 12 features.

Target column: `diagnosis`
- `malignant` = 0
- `benign` = 1

## 3. GitHub Repository Link
`https://github.com/2025ac05577-ctrl/ML_Assignment_2`

## 4. Models Used
1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbor Classifier
4. Gaussian Naive Bayes
5. Random Forest Classifier (Ensemble)

### Train/Test Setup
- Test size: 20%
- Random state: 42
- Stratification: enabled
- StandardScaler is used inside pipelines for Logistic Regression and kNN.

## 5. Model Comparison

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9035 | 0.9373 | 0.9420 | 0.9028 | 0.9220 | 0.7969 |
| kNN | 0.9737 | 0.9884 | 0.9600 | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest | 0.9474 | 0.9937 | 0.9583 | 0.9583 | 0.9583 | 0.8869 |

## 6. Observations on Model Performance

| ML Model Name | Observation |
|---|---|
| Logistic Regression | Accuracy=0.9825, AUC=0.9954, Precision=0.9861, Recall=0.9861, F1=0.9861, MCC=0.9623. Strong linear baseline with feature scaling. |
| Decision Tree | Accuracy=0.9035, AUC=0.9373, Precision=0.9420, Recall=0.9028, F1=0.9220, MCC=0.7969. Captures non-linear relationships; performance depends on tree depth and split structure. |
| kNN | Accuracy=0.9737, AUC=0.9884, Precision=0.9600, Recall=1.0000, F1=0.9796, MCC=0.9442. Distance-based model; scaling is important for reliable performance. |
| Naive Bayes | Accuracy=0.9386, AUC=0.9878, Precision=0.9452, Recall=0.9583, F1=0.9517, MCC=0.8676. Simple probabilistic classifier with useful performance under its Gaussian conditional-independence assumption. |
| Random Forest (Ensemble) | Accuracy=0.9474, AUC=0.9937, Precision=0.9583, Recall=0.9583, F1=0.9583, MCC=0.8869. Combines many decision trees and provides robust non-linear classification. |

### Overall Winner
**Logistic Regression**

Logistic Regression achieved the highest F1 Score (0.9861) among all five models. It also achieved the highest MCC (0.9623) and AUC (0.9954). Therefore, Logistic Regression was selected as the overall best-performing model for this experiment.

## 7. Streamlit Application
The application provides:
- CSV test-data upload
- Model-selection dropdown
- Accuracy, AUC, Precision, Recall, F1 and MCC
- Confusion matrix
- Classification report
- Prediction preview

Live app: `<YOUR_STREAMLIT_APP_URL>`

## 8. Repository Structure
```text
ML_Assignment_2/
├── app.py
├── train_models.py
├── ML_Assignment_2.ipynb
├── requirements.txt
├── README.md
├── test_data.csv
├── model_metrics.csv
└── model/
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── naive_bayes.pkl
    ├── random_forest.pkl
    └── metadata.json
```

## 9. How to Run
```bash
pip install -r requirements.txt
python train_models.py
streamlit run app.py
```

## 10. Deployment
The Streamlit application is deployed using Streamlit Community Cloud.

**Live Application:** `<YOUR_STREAMLIT_APP_URL>`

## 11. Conclusion

Among the five classification models evaluated, Logistic Regression achieved the best overall performance with an F1 Score of 0.9861, MCC of 0.9623, and AUC of 0.9954. Therefore, Logistic Regression was selected as the best-performing model for this dataset.
