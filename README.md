# Bank Marketing — Term Deposit Prediction using Logistic Regression

## Overview
This project predicts whether a bank customer will subscribe to a term deposit using Machine Learning and Logistic Regression.
The project includes data cleaning, encoding, class imbalance handling with SMOTE, model training, evaluation, and visualization.

## Dataset
The dataset used is a bank marketing campaign dataset containing customer details and telemarketing call records.

## Tools And Libraries
- Python
- Pandas
- Seaborn
- Matplotlib
- Scikit-Learn
- Imbalanced-Learn (SMOTE)
- Jupyter Notebook

## Machine Learning Workflow

**Data Cleaning**
Checked for missing values and removed duplicate records to improve data quality.

**Label Encoding**
Converted binary text columns like `y` (yes/no) and `contact` into numerical format using Label Encoding.

**One-Hot Encoding**
Converted multi-category columns like job, marital, education, month, and others into numerical binary columns.

**Train-Test Split**
Split the dataset into 80% training and 20% testing sets with stratification to preserve class balance.

**Feature Scaling**
Applied StandardScaler to normalize all features so the model trains more effectively.

**Handling Class Imbalance**
Used SMOTE to generate synthetic samples of the minority class (subscribed = yes) only on training data.

**Model Training**
Trained a Logistic Regression model on the SMOTE-balanced training data.

**Model Evaluation**
Evaluated the model using Accuracy Score, Precision, Recall, F1-Score, Confusion Matrix, and ROC-AUC Score.

## Visualizations

**Confusion Matrix**
Shows how many predictions were correct and incorrect for each class.

![Confusion Matrix](images/Confusion_Matrix.png)

**ROC Curve**
Plots True Positive Rate vs False Positive Rate. Higher AUC means better model performance.

![ROC Curve](images/ROC_Curve.png)

**Actual vs Predicted**
Compares real labels vs predicted labels for the first 50 test samples to visually check model accuracy.

![Actual vs Predicted](images/Actual_vs_Predicted.png)

**Top Feature Coefficients**
Shows which features most influence the model's prediction — positive values push toward subscription, negative toward no subscription.

![Feature Coefficients](images/coefficients.png)

## Model Evaluation
The model was evaluated using:
- Accuracy Score
- Precision, Recall, F1-Score
- Confusion Matrix
- ROC-AUC Score

## Key Insights
- Customers contacted via cellular tend to subscribe more.
- Previous campaign success (poutcome) strongly influences subscription.
- Economic indicators like emp.var.rate have high impact on the model.
- SMOTE significantly improved recall for the minority class.

## Future Improvements
- Random Forest Classifier
- XGBoost Classifier
- Streamlit Web App
- Hyperparameter Tuning

## Author
**Vishal Kumar**
LinkedIn: https://www.linkedin.com/in/vishal-kumar-7a4003393/