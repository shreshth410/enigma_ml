# DeFiShield: Ethereum Fraud Detection Pipeline

This repository contains a **high-performance machine learning pipeline** designed to identify fraudulent Ethereum addresses based on transaction patterns, ERC20 behavior, and DeFi-specific risk signals.

---

## 🚀 Project Overview

The goal of this project is to **predict the `is_fraudulent` flag** for a given set of wallet addresses.

The pipeline is optimized to handle the unique challenges of blockchain data:

- **Extreme outliers** (whales)
- **High-cardinality categorical data** (tokens)
- **Significant class imbalance**

---

## 🛠️ Tech Stack

**Language**

- Python 3.13+

**Core Libraries**

- Pandas
- NumPy
- Scikit-Learn

**Models**

- XGBoost
- LightGBM
- CatBoost
- RandomForest

**Ensemble Techniques**

- `StackingClassifier` with **LogisticRegression** meta-learner

---

## Validation Strategy

- **5-Fold Stratified Cross-Validation**

Ensures fraud/non-fraud distribution remains consistent across folds.

---

## Handling Class Imbalance

Optimized using:

```python
scale_pos_weight
class_weight = "balanced"
```

# 📋 Pipeline Architecture

## 1. Advanced Preprocessing

To handle the **noisy nature of blockchain data**, the preprocessing pipeline includes:

### Date Engineering
Converts Unix/ISO timestamps into behavioral features:

- `derived_active_span`
- `derived_first_days_ago`

### Log Transformation
Applies `np.log1p` to financial columns to normalize whale transactions:

Example:
- `total_eth_sent`
- `total_eth_received`

### Robustness Fixes
Prevents model instability:

- Clips **negative time spans**
- Replaces **Infinity values with NaN**

### Missing Value Imputation
Handles missing transaction history using:
strategy = "median"


---

## 2. Feature Engineering

We derive **20+ interaction features** to capture fraud patterns.

### Key Features

**`feat_gas_per_eth`**

Detects accounts paying unusually high gas relative to transaction value — often seen when quickly exiting positions.

**`feat_active_intensity`**

Measures **transaction frequency relative to wallet lifespan**.

**`TokenFrequencyEncoder`**

A custom transformer that encodes ERC20 token tickers based on:

- Global frequency
- Top-N token status

---

## 3. Model Suite & Hyperparameter Tuning

The pipeline performs **Grid Search** across multiple feature sets:

- `with_risk`
- `no_risk`

### Models Used

**Random Forest**

- Baseline stability
- Feature importance analysis

**XGBoost & LightGBM**

- Capture **non-linear gradient boosted patterns**

**CatBoost**

- Handles **categorical blockchain strings efficiently**
- Uses **symmetric trees**

---

## 4. Ensemble Stacking

To maximize **ROC-AUC performance**, a **Stacking Classifier** combines the predictions of top-performing models.

## Validation Strategy

- **5-Fold Stratified Cross-Validation**

Ensures fraud/non-fraud distribution remains consistent across folds.

---

## Handling Class Imbalance

Optimized using:

```python
scale_pos_weight
class_weight = "balanced"
