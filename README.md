This is a submission for assignment 4 of Kanishq Garg ED22B051 for course Data Analytics Lab DA5401

# DA5401 A4: GMM-Based Synthetic Sampling for Imbalanced Data

## Overview

This assignment explores the use of Gaussian Mixture Models (GMM) for synthetic sampling to address the challenges of imbalanced datasets, specifically in the context of credit card fraud detection. The project compares a baseline Logistic Regression model trained on imbalanced data with models trained on datasets rebalanced using GMM-based oversampling and a hybrid Clustering-Based Undersampling (CBU) + GMM approach. The evaluation focuses on appropriate metrics for imbalanced data: Precision, Recall, and F1-score, particularly for the minority (fraud) class.

## Project Structure

The notebook is divided into the following parts:

### Part A — Baseline Model and Data Analysis
- Loading and initial analysis of the dataset.
- Visualization of the class distribution, highlighting the severe imbalance.
- Training of a baseline Logistic Regression model on the original imbalanced dataset.
- Evaluation of the baseline model using Precision, Recall, and F1-score for both majority and minority classes.

### Part B — Gaussian Mixture Model (GMM) for Synthetic Sampling
- Theoretical foundation of GMM-based sampling and its differences from SMOTE.
- Model selection for GMM (determining the optimal number of components) using BIC and AIC.
- Implementation of plain GMM-based oversampling to balance the minority class to match the majority class count.

### Part B.4 — Rebalancing with CBU + GMM
- Explanation of the combined Clustering-Based Undersampling (CBU) and GMM oversampling process.
- Implementation of the CBU + GMM approach to rebalance the training dataset.

### Part C — Performance Evaluation
- Comparison of the performance of the Baseline, Full GMM-based, and CBU+GMM models using Precision, Recall, and F1-score for the minority class.
- Discussion of the impact of different rebalancing strategies on model performance.

### Part C.2 — Impact of GMM-based Oversampling
- Detailed observations on the performance changes introduced by GMM oversampling, particularly the trade-off between Recall and Precision.

### Part C.3 — Final Recommendation
- Initial recommendation based on the comparison of the three models.

### OPTIONAL: Improved GMM Oversampling Strategy
- Analysis of the reasons for poor performance with plain GMM oversampling.
- Proposed fix: Partial oversampling with diagonal covariance.
- Implementation and evaluation of the improved Fixed GMM strategy.
- Updated final recommendation based on the performance of the Fixed GMM approach.

## Requirements

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

These libraries can be installed using pip:
