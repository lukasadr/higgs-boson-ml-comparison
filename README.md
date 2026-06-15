# Higgs Boson Signal Classification: Random Forest vs. XGBoost

A comparative machine learning analysis evaluating the performance profiles of a **Random Forest Classifier** and an **XGBoost (Extreme Gradient Boosting) Classifier**. This project uses the historical dataset from the **2014 Kaggle Higgs Boson Machine Learning Challenge** to accurately distinguish between background noise events and signal events indicating the decay of a Higgs Boson ($H \rightarrow \tau \tau$).

---

## 📑 Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset & Physics Context](#dataset--physics-context)
3. [Algorithmic Profiles](#algorithmic-profiles)
4. [Evaluation Matrix & AMS Metric](#evaluation-matrix--ams-metric)
5. [Project Structure](#project-structure)

---

## 🎯 Project Overview

In high-energy particle physics colliders (like the Large Hadron Collider at CERN), detecting rare events like the Higgs Boson requires separating a minute signal from massive, overlapping quantum background noise. 

This project implements and evaluates two distinct ensemble learning methods to determine which architecture delivers higher classification accuracy and better optimization scores under strict statistical constraints.

---

## ⚛️ Dataset & Physics Context

The dataset originates from the official 2014 Kaggle competition, containing simulated particle collision events:
* **Signal ($s$):** Higgs Boson decay events ($H \rightarrow \tau \tau$).
* **Background ($b$):** Standard Model background noise processes that mimic the signal signature.
* **Features:** Missing transverse energy, invariant mass variables, and specific jet topologies resulting from the collisions.

### Data Preprocessing Requirements
* **Missing Value Allocation:** Missing values (often represented as `-999.0` due to undefined jet counts) are systematically handled before training.
* **Class Imbalance:** Background events vastly outnumber signal events, requiring rigorous weight normalization.

---

## 🧠 Algorithmic Profiles

This project pits two top-tier tree-based ensemble methods against one another:

### 1. Random Forest Classifier
An averaging ensemble method that constructs a multitude of independent decision trees during training.
* **Mechanism:** Employs **Bagging** (Bootstrap Aggregating) and random feature selection to reduce model variance and prevent overfitting.
* **Execution:** Trees are built completely in parallel, making it highly stable but occasionally less aggressive at capturing complex, non-linear edge boundaries.

### 2. XGBoost Classifier (Extreme Gradient Boosting)
A highly optimized distributed gradient boosting library designed to be flexible and ultra-efficient.
* **Mechanism:** Employs **Boosting**, where trees are built sequentially. Each consecutive tree learns explicitly from the residual errors made by the previous trees.
* **Execution:** Utilizes advanced regularization ($\Omega(f)$) to control overfitting and optimizes custom objective functions at scale.

---

## 🧮 Evaluation Matrix & AMS Metric

While standard metrics like Accuracy, Precision, Recall, and ROC-AUC are tracked, the ultimate benchmark for this dataset is the **Approximate Median Significance (AMS)** score. 

The AMS evaluates the statistical significance of the discovered signal over the background variance:

$$AMS = \sqrt{2 \left( (s + b + b_{reg}) \ln \left( 1 + \frac{s}{b + b_{reg}} \right) - s \right)}$$

Where:
* $s$ represents the true positive unnormalized signal weight.
* $b$ represents the false positive unnormalized background weight.
* $b_{reg}$ is a regularization term (conventionally set to $10$) to stabilize variance from low background counts.

---

## 🚀 Getting Started

The code is developed inside interactive Jupyter Notebooks (`.ipynb`), which run natively inside standard data science environments.

### Execution Prerequisites
Ensure your Python environment has the necessary libraries installed:
```bash
pip install numpy pandas scikit-learn xgboost