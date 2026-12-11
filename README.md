# An Explainable Machine Learning Framework for Customer Churn Prediction in E-Commerce

## Overview 

This repository contains the dataset and research materials associated with the study:

**An Explainable Machine Learning Framework for Customer Churn Prediction in E-Commerce**

The research proposes an explainable machine learning framework for predicting customer churn in e-commerce using data augmentation, ensemble learning, decision threshold optimization, and SHAP-based interpretation.

## Dataset Description

- **Dataset:** E-Commerce Customer Churn Dataset
- **Source:** Public dataset obtained from Kaggle
- **Number of records:** 5,630
- **Number of features:** 20
- **Target variable:** `Churn`
- **Task:** Binary classification

The dataset includes customer demographic information, purchasing behavior, platform interactions, and customer feedback.

## Methodology

The proposed research framework includes the following steps:

1. Data preprocessing and missing value imputation.
2. Stratified train-test splitting (80% training and 20% testing).
3. Class balancing using Conditional Tabular Generative Adversarial Networks (CTGAN) on the training data only.
4. Training and evaluation of XGBoost, CatBoost, and LightGBM.
5. Soft Voting ensemble using XGBoost and LightGBM.
6. Decision threshold optimization.
7. Model interpretation using SHAP.

## Main Results

The proposed optimized framework achieved the following results:

| Metric | Result |
|---|---:|
| Accuracy | 96.71% |
| Macro F1-Score | 94.30% |
| Recall | 93.68% |

## Repository Contents

- `churn_retail.xlsx` – Original e-commerce customer dataset.

Additional research materials and implementation files may be added to this repository.

## Research Purpose

This repository is provided to support research transparency and facilitate access to the dataset used in the study.

## Author

**Mohammad Zarrinfar**

Department of Information Technology, Islamic Azad University, Tehran Central Branch, Tehran, Iran.

## Corresponding Author

**Seyed Javad Mirabedini**

Email: j_mirabedini@iauctb.ac.ir

Department of Computer Engineering, Central Tehran Branch, Islamic Azad University, Tehran, Iran.
