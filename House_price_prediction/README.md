# House Price Prediction (Linear Regression from Scratch)

A machine learning project predicting California median house values (`median_house_value`) using a custom **Linear Regression** model built from scratch in Python.

---

## 📋 Overview
* **Notebook:** `House_prediction_scratch.ipynb`
* **Dataset:** California Housing Dataset (`20,640` rows × `10` columns)
* **Target Variable:** `median_house_value`
* **Model:** Custom baseline `LinearRegression` trained on standardized features

---

## 🛠️ Tech Stack
* **Python 3**
* **NumPy** – Matrix operations and custom model math
* **Pandas** – Data loading, inspection, and cleaning
* **Matplotlib & Seaborn** – Exploratory data analysis and visualization

---

## 🔄 Workflow

1. **Data Loading & Inspection**
   * Loaded `1553768847-housing.csv` into a Pandas DataFrame (`20,640` entries across `10` features).
   * Inspected data types (`float64`, `int64`, and categorical `ocean_proximity`) and missing values.

2. **Data Cleaning & Preprocessing**
   * Identified `207` missing values in `total_bedrooms` (`20,433` non-null entries out of `20,640`).
   * Removed incomplete rows using `dropna()`, resulting in a clean dataset of `20,433` rows.
   * Prepared train/test splits and applied feature standardization (`x_train_stand`, `x_test_stand`).

3. **Model Training & Evaluation**
   * Trained a baseline `LinearRegression` model from scratch.
   * Evaluated model performance using the **$R^2$ (Coefficient of Determination)** metric.

---

## 📊 Results

| Split | $R^2$ Score |
| :--- | :---: |
| **Train** | `0.6052` (`0.60517`) |
| **Test** | `0.6073` (`0.60734`) |

*The close alignment between the training (`~60.5%`) and testing (`~60.7%`) $R^2$ scores indicates the baseline linear model generalizes consistently without overfitting.*




### Diagnosis
The train and test $R^2$ scores are virtually identical (a difference of only `0.0022`). This indicates that the model is **not overfitting**, meaning it generalizes well to unseen data. However, an $R^2$ of ~`0.61` shows that the model is **underfitting** (high bias) — it is too simple to capture all the underlying patterns in the data.

### Rationale for Trying Other Algorithms
Because Linear Regression assumes a strictly linear relationship between the features and the target, it cannot capture curves, thresholds, or complex feature interactions. To improve predictive performance, the next step is to evaluate more flexible, non-linear algorithms and feature engineering approaches.

### Next Steps :- Future Improvements
1. **Check Residual Plots:** Inspect residuals vs. predicted values to confirm whether non-linear patterns exist.
2. **Test Tree-Based Ensemble Models:** Evaluate algorithms such as **Random Forest Regressor**, **XGBoost**, or **LightGBM** to capture non-linear relationships and feature interactions.
3. **Feature Engineering:** Explore polynomial features (`PolynomialFeatures` with Ridge/Lasso) or domain-specific interaction terms.
---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```
2. Install the required libraries:
   ```bash
   pip install numpy pandas matplotlib seaborn jupyter
   ```
3. Update the CSV file path in Cell `[2]` to match your local dataset location, then launch Jupyter:
   ```bash
   jupyter notebook House_prediction_scratch.ipynb
   ```

---
