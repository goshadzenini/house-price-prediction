# House Price Prediction (Regression)

A regression project in Python (`scikit-learn` and `pandas`) that prepares housing feature data, splits it into training and testing sets with a fixed `random_state`, and evaluates model performance using **R-squared ($R^2$)** and **Mean Absolute Error (MAE)**.

## Dataset & Workflow

- **Data preparation:** Converts feature arrays and feature names into a `pandas.DataFrame` (`df`) while keeping target values separate (`y`) to avoid overwriting the raw dataset object.
- **Train/Test split:** Splits features and target variables using `train_test_split` with a fixed `random_state` for reproducible evaluation on unseen test data.
- **Evaluation:** Compares training and test metrics to check generalization and overfitting.

## Results

| Split | $R^2$ Score | Mean Absolute Error (MAE) |
| :--- | :--- | :--- |
| **Train** | `0.9431` | `0.1944` |
| **Test** | `0.8367` | `0.3107` |

### Key Takeaways

- On unseen test data, the model explains about **83.7%** of target variance ($R^2 \approx 0.837$) with a mean absolute error of **0.311** in target units.
- Comparing training ($R^2 \approx 0.943$, $\text{MAE} \approx 0.194$) and test scores indicates **moderate overfitting**, leaving room to test regularization, tree depth/model complexity limits, or cross-validation.

