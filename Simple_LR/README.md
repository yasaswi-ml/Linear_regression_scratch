
## Simple Linear Regression from Scratch

An implementation of univariate linear regression built from scratch using **NumPy**, **Pandas**, and **Matplotlib**.

---

### 1. Setup & Data Initialization

* **Libraries:** Imports `pandas`, `numpy`, `matplotlib.pyplot`, `seaborn`, and `random`.
* **Dataset:** Defines the independent variable (`x`, years of experience) and target variable (`y`, salary) as Python lists before converting them into NumPy arrays for vectorized calculations.

### 2. Feature Standardization (Z-Score Scaling)

To help gradient descent converge faster and avoid large gradient updates, `x` is standardized to have a mean of `0` and a standard deviation of `1`:

* **Mean ($\mu$):** $\mu = \frac{1}{n} \sum x_i$
* **Variance ($\sigma^2$):** $\sigma^2 = \frac{1}{n} \sum (x_i - \mu)^2$
* **Standardization ($z$):** $z = \frac{x - \mu}{\sqrt{\sigma^2}}$

### 3. Model Architecture & Training (Gradient Descent)

The `linear_regression` class implements:

* **Prediction:** $\hat{y} = w \cdot z + b$
* **Loss Function (Half-MSE):** $J(w, b) = \frac{1}{2n} \sum (\hat{y}_i - y_i)^2$
* **Optimization:** Updates `weight` and `bias` iteratively using learning rate $\alpha = 0.1$ until the change in loss is less than `1e-6`.
