
# Household Electricity Consumption Prediction

## Project Overview
A machine learning project that predicts household
electricity consumption using historical power measurements.

## Dataset

UCI Individual Household Electric Power Consumption.

## Algorithms
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. polynomial regression

## Evaluation Metrics
- MAE
- MSE
- RMSE
- R2 Score

## Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn,
Scikit-learn, Streamlit and Joblib.

## Run Instructions

Install dependencies:
pip install -r requirements.txt

Preprocess data:
python src/preprocessing.py

Generate graphs:
python src/eda.py

Train models:
python src/train_model.py

Run prediction:
python src/prediction.py

Launch dashboard:
streamlit run app.py
