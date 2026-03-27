# 📈 Stock Price Prediction using SVM

## 📌 Overview

This project applies **Machine Learning (Support Vector Machine - SVM)** to predict stock price movement (up or down) based on historical data.

It also implements a **trading strategy** and compares its performance against the overall market.

---

## 🎯 Objective

* Predict whether the stock price will increase or decrease the next day
* Build a simple trading strategy using predictions
* Evaluate model performance using accuracy and classification metrics
* Compare strategy returns vs market returns

---

## 🧠 Machine Learning Model

This project uses:

* **Support Vector Classifier (SVC)** from `scikit-learn`
* Multiple kernels tested:

  * Linear
  * Polynomial (degree = 3)
  * RBF (Radial Basis Function)
  * Sigmoid

---

## 📊 Features Used

### 🔹 Basic Features

* `Open - Close`
* `High - Low`

### 🔹 Advanced Features

* `MA10` → 10-day Moving Average
* `MA50` → 50-day Moving Average
* `Volatility` → Rolling standard deviation (10 days)

---

## ⚙️ Data Processing

* Converted `Date` column to datetime index
* Created engineered features
* Handled missing values using `.dropna()`
* Standardized features using:

  * `StandardScaler`

---

## 🧪 Model Training

* Dataset split:

  * **80% Training**
  * **20% Testing**
* Model trained using SVM
* Evaluated using:

  * Accuracy score
  * Classification report (precision, recall, F1-score)

---

## 📈 Trading Strategy

A simple strategy is implemented:

* If model predicts **price increase → Buy**
* If model predicts **price decrease → Stay out**

### Calculations:

* Market Return = `Close.pct_change()`
* Strategy Return = `Return × Predicted Signal`
* Cumulative Returns computed for comparison

---

## 📉 Results Visualization

The project visualizes:

* 📍 Market performance (Red line)
* 📍 Strategy performance (Blue line)

This helps determine if the ML model outperforms the market.

---

## 🧾 Sample Output

* Training Accuracy
* Testing Accuracy
* Accuracy for different SVM kernels
* Classification Report

---

## 🛠️ Technologies Used

* Python
* pandas
* numpy
* matplotlib
* scikit-learn

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/stock-ml-prediction.git
cd stock-ml-prediction
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/Scripts/activate   # Windows (Git Bash)
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib scikit-learn
```

### 4. Run the script

```bash
python your_script_name.py
```

---

## 📌 Future Improvements

* Add technical indicators (RSI, MACD)
* Hyperparameter tuning (GridSearchCV)
* Use more advanced models (Random Forest, XGBoost)
* Backtest with transaction costs
* Deploy as a web app

---

## ⚠️ Disclaimer

This project is for **educational purposes only** and does not provide financial advice.

---

## 👨‍💻 Author

**Lindokuhle Nyoka**
Electrical Engineering Student | Aspiring Data Scientist

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and connect with me!
