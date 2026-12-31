
# Salary Prediction using Linear Regression (From Scratch)

A machine learning project implementing Linear Regression from scratch in Python to predict salaries based on employee dataset features, without relying on high-level ML model libraries like `scikit-learn` for training.

---

## 📌 Project Overview

* **Notebook:** `salary_prediction_simpleLR.ipynb`
* **Objective:** Build and evaluate a custom Linear Regression model from scratch using gradient descent and compare its predictive performance across training and test splits.
* **Dataset:** `Salary Data.csv`

---

## 🛠️ Tech Stack

* **Python 3**
* **NumPy** – Matrix operations, gradient updates, and loss calculations
* **Pandas** – Data loading, cleaning, and exploratory data analysis (EDA)
* **Matplotlib / Seaborn** – Feature visualization and model fit plots

---

## ⚙️ Workflow & Methodology

1. **Exploratory Data Analysis (EDA):** Inspected feature distributions, missing values, and correlations with target salary.
2. **Data Preprocessing:** Handled missing/categorical values, standardized numerical features, and split the dataset into training and testing sets.
3. **Model Implementation (`From Scratch`):**
   * Initialized model weights ($w$) and bias ($b$).
   * Computed predictions ($\hat{y} = Xw + b$) and Mean Squared Error (MSE) cost function.
   * Updated parameters iteratively using **Gradient Descent**.
4. **Evaluation:** Measured goodness-of-fit using custom **$R^2$ (Coefficient of Determination)** scoring on both training and test sets.

---

## 📊 Results

| Dataset Split | $R^2$ Score |
| :--- | :---: |
| **Training Set** | `0.8760` (~87.6%) |
| **Test Set** | `0.8284` (~82.8%) |

The model captures **~82.8% of the variance** on unseen test data, demonstrating strong generalization without overfitting.

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Linear_regression_scratch/Salary_prediction
   ```
2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn jupyter
   ```
3. **Launch the notebook:**
   ```bash
   jupyter notebook salary_prediction_simpleLR.ipynb
   ```
