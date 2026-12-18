<p align="center">
  <img src="assets/banner.svg" alt="Car Price Prediction" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
</p>

## 📌 Overview

A regression project that predicts the **selling price of a used car** from its year, present price, kilometres driven, fuel type, seller type, transmission and number of previous owners. Two models, **Linear Regression** and **Lasso Regression**, are trained on the same split and compared using the R² score.

<p align="center">
  <img src="assets/stats.svg" alt="Dataset statistics" width="100%">
</p>

## 🔄 Workflow

<p align="center">
  <img src="assets/pipeline.svg" alt="Workflow pipeline" width="100%">
</p>

## 📂 Dataset

`car data.csv` — 301 rows × 9 columns, no missing values.

| Column | Type | Role |
|---|---|---|
| `Car_Name` | object | Dropped before training |
| `Year` | int64 | Feature |
| `Selling_Price` | float64 | **Target** |
| `Present_Price` | float64 | Feature |
| `Kms_Driven` | int64 | Feature |
| `Fuel_Type` | object | Feature (encoded) |
| `Seller_Type` | object | Feature (encoded) |
| `Transmission` | object | Feature (encoded) |
| `Owner` | int64 | Feature |

### Numeric summary

| | Year | Selling_Price | Present_Price | Kms_Driven | Owner |
|---|---|---|---|---|---|
| mean | 2013.63 | 4.66 | 7.63 | 36947.21 | 0.04 |
| std | 2.89 | 5.08 | 8.64 | 38886.88 | 0.25 |
| min | 2003 | 0.10 | 0.32 | 500 | 0 |
| 25% | 2012 | 0.90 | 1.20 | 15000 | 0 |
| 50% | 2014 | 3.60 | 6.40 | 32000 | 0 |
| 75% | 2016 | 6.00 | 9.90 | 48767 | 0 |
| max | 2018 | 35.00 | 92.60 | 500000 | 3 |

### Categorical distribution

<p align="center">
  <img src="assets/distribution.svg" alt="Categorical distribution" width="100%">
</p>

## 🔢 Encoding

| Column | Encoding |
|---|---|
| `Fuel_Type` | Petrol → `0`, Diesel → `1`, CNG → `2` |
| `Seller_Type` | Dealer → `0`, Individual → `1` |
| `Transmission` | Manual → `0`, Automatic → `1` |

## ✂️ Train / Test Split

```python
X = car_dataset.drop(['Car_Name', 'Selling_Price'], axis=1)
Y = car_dataset['Selling_Price']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.1, random_state=69)
```

| Set | Share | Rows |
|---|---|---|
| Train | 90% | 270 |
| Test | 10% | 31 |

## 🤖 Models

| Model | Class | Parameters |
|---|---|---|
| Linear Regression | `sklearn.linear_model.LinearRegression` | defaults |
| Lasso Regression | `sklearn.linear_model.Lasso` | defaults |

## 📊 Results

<p align="center">
  <img src="assets/r2_scores.svg" alt="R2 score comparison" width="100%">
</p>

| Model | R² (Train) | R² (Test) |
|---|---|---|
| **Linear Regression** | 0.8770 | **0.9068** |
| Lasso Regression | 0.8429 | 0.8476 |

Linear Regression scores higher than Lasso on both the training and test sets.

## 📈 Actual vs Predicted Prices

### Linear Regression

<table>
  <tr>
    <td align="center"><b>Train</b></td>
    <td align="center"><b>Test</b></td>
  </tr>
  <tr>
    <td><img src="assets/linear_train.png" alt="Linear Regression - Train" width="100%"></td>
    <td><img src="assets/linear_test.png" alt="Linear Regression - Test" width="100%"></td>
  </tr>
</table>

### Lasso Regression

<table>
  <tr>
    <td align="center"><b>Train</b></td>
    <td align="center"><b>Test</b></td>
  </tr>
  <tr>
    <td><img src="assets/lasso_train.png" alt="Lasso Regression - Train" width="100%"></td>
    <td><img src="assets/lasso_test.png" alt="Lasso Regression - Test" width="100%"></td>
  </tr>
</table>

## 🛠️ Tech Stack

| Library | Used for |
|---|---|
| `numpy` | Numerical operations |
| `pandas` | Data loading and processing |
| `matplotlib` | Actual vs predicted plots |
| `seaborn` | Visualization |
| `scikit-learn` | Train/test split, models, R² metric |

## 🚀 Run It

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Car_Price_Prediction.ipynb
```

The notebook reads the data from `/content/car data.csv` (Google Colab path). Change that path to where your `car data.csv` is stored.

## 🗂️ Project Structure

```
├── Car_Price_Prediction.ipynb
├── car data.csv
├── README.md
└── assets/
    ├── banner.svg
    ├── stats.svg
    ├── pipeline.svg
    ├── distribution.svg
    ├── r2_scores.svg
    ├── linear_train.png
    ├── linear_test.png
    ├── lasso_train.png
    └── lasso_test.png
```

## ⚠️ Limitations

- The dataset has 301 rows, so the test set is only 31 cars.
- `CNG` appears in just 2 rows.

## 🔭 Future Scope

- Try tree-based models for comparison.
- Tune the Lasso `alpha` value.
