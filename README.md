# Linear Regression from Scratch

A collection of machine learning projects implementing **Linear Regression from scratch** in Python using **NumPy**, **Pandas**, and **Matplotlib**, without relying on `scikit-learn` for model training.

---

## 📁 Repository Structure

Each project folder below is self-contained and includes **its own dedicated `README.md`** with detailed explanations, workflow steps, and evaluation results:

| Folder | Description |
| :--- | :--- |
| **[Simple_LR](./Simple_LR)** | Core implementation of simple linear regression from scratch using gradient descent and Z-score standardization on basic data. |
| **[Salary_prediction](./Salary_prediction)** | Exploratory data analysis (EDA), preprocessing, and linear regression model trained from scratch to predict employee salaries (`Salary Data.csv`). |
| **[House_price_prediction](./House_price_prediction)** | End-to-end EDA, feature visualization, and linear regression modeling from scratch on housing data. |

---

## 🧠 Core Concepts Covered

* **Hypothesis Function:** $\hat{y} = Xw + b$
* **Cost Function (MSE):** Measures the average squared difference between actual and predicted values.
* **Gradient Descent:** Iteratively updates weights ($w$) and bias ($b$) to minimize loss.
* **Feature Scaling:** Standardization (Z-score) for faster and more stable gradient descent convergence.
* **Model Evaluation:** Measuring performance using $R^2$ score and error metrics.

---

## 🛠️ Tools & Libraries

* **Python 3**
* **NumPy** – Matrix math and gradient descent optimization
* **Pandas** – Data cleaning and manipulation
* **Matplotlib / Seaborn** – Data visualization and regression line plots
* **Jupyter Notebook** – Interactive coding and documentation

---

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Linear_regression_scratch
   ```

2. **Install required libraries:**
   ```bash
   pip install numpy pandas matplotlib seaborn jupyter
   ```

3. **Explore a project:**
   Open any project folder (`Simple_LR`, `Salary_prediction`, or `House_price_prediction`), read its local `README.md`, and run the notebook:
   ```bash
   jupyter notebook
   ```
