# Deep Learning Project — Body Performance Multi-Class Classification

**Author:** Bassel Hasan Badrakhan (`BasselHB20`) 
**Scope:** A supervised deep learning workflow that classifies physical and athletic performance into four balanced tiers (`A`, `B`, `C`, `D`, mapped to  `0–3` for training) using tabular body and fitness measurements with **TensorFlow/Keras**.

## Table of Contents
- [Project Overview](#project-overview)
- [Preprocessing & Cleaning Steps](#preprocessing--cleaning-steps)
- [Model Building & Training](#model-building--training)
- [Model Evaluation](#model-evaluation)
- [Technologies Used](#technologies-used)
- [How to Run](#how-to-run)

---

## Project Overview
This repository implements an end-to-end deep learning pipeline in **TensorFlow/Keras** on a tabular body performance dataset (**13,393 records**, **11 numeric/categorical features**, evenly balanced across classes `A`, `B`, `C`, and `D`):
- **Multi-Class Classification (`A–D`):** Predicts overall physical performance tier from anthropometric and fitness attributes.

## Preprocessing & Cleaning Steps
- **Removing duplicate rows:** Audited and dropped duplicate entries to prevent biased training and evaluation.
- **Handling outliers and logical errors:** Checked domain sanity rules (such as blood pressure thresholds and extreme values) and audited anomalies.
- **Converting categorical columns into numerical values:** Encoded categorical attributes cleanly for neural network ingestion.
- **Converting the target column into numerical values :** Mapped performance classes to numeric labels (and `0–3` indices where required by the loss function), confirming near-identical counts across `A`, `B`, `C`, and `D` (~3,348 samples each).

  ![Class Balance Distribution](images/class_distribution.png)

- **Visualizing correlations (Correlation Heatmap + ordering by class):** Inspected feature relationships using a correlation heatmap ordered by class relevance (notable relationships with `class` include `sit and bend forward_cm` at `-0.59`, `sit-ups counts` at `-0.45`, and `body fat_%` at `+0.34`).

  ![Feature Correlation Matrix](images/correlations.png)

- **Splitting the data (train/val/test):** Partitioned the dataset using stratified splitting so class balance is preserved across training, validation, and test sets.
- **Scaling the data:** Fitted `StandardScaler` strictly on the training split (`scaler.joblib`) to avoid data leakage, then applied it consistently to validation, test, and inference inputs.
- **Storage note:** Raw dataset files were loaded from **Google Drive** during Google Colab runs and are excluded from GitHub version control.

## Model Building & Training
- Built a **Keras Sequential MLP**:
  - `Input` → `Dense(128)` → `BatchNormalization` → `ReLU` → `Dropout(0.2)` → `Dense(4)` logits.
  - Trained with `SparseCategoricalCrossentropy(from_logits=True)` over 40 epochs (validation loss drops from ~0.88 to ~0.68–0.70, and validation accuracy reaches ~73–74%).
- Saved trained weights (`body_class.weights.h5`) and the fitted scaler (`scaler.joblib`) under `artifacts/` and verified reload parity.

  ![Loss and Accuracy Curves](images/loss_acc_curves.png)

## Model Evaluation
- Tracked training/validation loss and accuracy curves to monitor convergence and plateaus.
- Evaluated class-level performance and adjacent-class overlap using the confusion matrix (strong diagonal separation for `A` [307], `D` [262], and `C` [225], with main overlap between `B` and `A` [105]).

  ![Confusion Matrix](images/confusion_matrix.png)

## Technologies Used
- **Language & Runtime:** Python 3.12 (Windows PowerShell virtual environments), VS Code / Jupyter Notebooks, Google Colab
- **Deep Learning & Data Stack:** TensorFlow/Keras, `pandas`, `NumPy`, `scikit-learn`, `SciPy`, `joblib`
- **Visualization:** `Matplotlib`, `Seaborn`

## How to Run
Create a virtual environment:
```bash
python -m venv venv
```
Activate the virtual environment on Windows:
```bash
venv\Scripts\Activate
```
Install any listed dependencies:
```bash
pip install -r requirements.txt
```
Running the Assignment
```bash
python BodyPerformance.ipynb
```