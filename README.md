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
https://github.com/2025ac05577-ctrl/ML_Assignment_2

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
| Random Forest (Ensemble) | 0.9474 | 0.9937 | 0.9583 | 0.9583 | 0.9583 | 0.8869 |

## 6. Observations on Model Performance

| ML Model Name | Observation |
|---|---|
| Logistic Regression | Achieved the highest overall performance, with the best Accuracy (0.9825), AUC (0.9954), Precision (0.9861), F1 Score (0.9861), and MCC (0.9623). |
| Decision Tree | Achieved the lowest overall performance among the five models, with an accuracy of 0.9035 and F1 Score of 0.9220. The model was able to capture non-linear relationships but was less effective than the other models on this dataset. |
| kNN | Achieved an accuracy of 0.9737 and the highest recall of 1.0000. The use of feature scaling is important because kNN relies on distances between observations. |
| Naive Bayes | Achieved an accuracy of 0.9386 and F1 Score of 0.9517. Its performance was reasonable despite the simplifying Gaussian conditional-independence assumption. |
| Random Forest (Ensemble) | Achieved an accuracy of 0.9474 and AUC of 0.9937. Although it performed well on AUC, its F1 Score was lower than Logistic Regression and kNN for this experiment. |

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

Live app: https://mlassignment2-jmfau6yhkkxhxnuxzr7qvc.streamlit.app/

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

**Live Application:** https://mlassignment2-jmfau6yhkkxhxnuxzr7qvc.streamlit.app/

## 11. Conclusion

Among the five classification models evaluated, Logistic Regression achieved the best overall performance with an F1 Score of 0.9861, MCC of 0.9623, and AUC of 0.9954. Therefore, Logistic Regression was selected as the best-performing model for this dataset.
