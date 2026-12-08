# House Price Prediction (XGBoost Regression)

An end-to-end regression project predicting median house values on the California Housing dataset using Python, `pandas`, `scikit-learn`, and `XGBRegressor`.

## Overview

This project walks through exploratory data analysis, feature correlation inspection, reproducible train/test splitting, gradient-boosted regression modeling, and train-versus-test error analysis.

- **Dataset:** California Housing (`sklearn.datasets.fetch_california_housing`), containing **20,640** block-group records and **8** numerical features (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`) with no missing values.
- **Target (`price`):** Median house value measured in hundreds of thousands of dollars (`$100,000` units), capped at `5.00001` (`$500,001`).
- **Model:** `XGBRegressor()` trained on an 80/20 split (`16,512` training samples, `4,128` test samples) with `random_state=42`.

## Key Findings & Results

- **Feature Correlation:** Median income (`MedInc`) shows the strongest linear correlation with house price ($r \approx 0.7$), while `Latitude` and `Longitude` exhibit strong negative spatial correlation ($r \approx -0.9$).
- **Model Performance:**

| Split | $R^2$ Score | Mean Absolute Error (MAE) | Approximate Dollar Error |
| :--- | :--- | :--- | :--- |
| **Train** | `0.9431` | `0.1944` | ~$19,440 |
| **Test** | `0.8367` | `0.3107` | ~$31,070 |

- **Generalization Note:** On unseen test data, the model explains **83.7%** of target variance ($R^2 \approx 0.8367$) with an average error of roughly **$31,070**. Comparing training ($R^2 \approx 0.9431$) and test ($R^2 \approx 0.8367$) performance shows moderate overfitting from default `XGBRegressor` settings, alongside visible target-capping effects at `$500,000` in residual scatter plots.

## Tech Stack

- **Data Manipulation & Analysis:** `numpy`, `pandas`
- **Visualization:** `matplotlib`, `seaborn`
- **Modeling & Evaluation:** `scikit-learn`, `xgboost`

## Project Structure

```text
house-price-prediction/
├── README.md
└── house_price_prediction.ipynb
