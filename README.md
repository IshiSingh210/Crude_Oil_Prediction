# Crude Oil Crash Prediction using Machine Learning

## Project Overview

This project analyzes four years of historical Crude Oil market data and develops machine learning models to predict potential market crash events based on recent price movements.

The objective is to identify "crash-like" price drops and train classification models capable of predicting whether a sequence of historical prices is associated with an upcoming crash event.

---

## Dataset

The dataset contains historical Crude Oil market data, including:

* Date
* Open Price
* High Price
* Low Price
* Close Price (Crude Oil Value)

The analysis focuses primarily on the **Close Price**, which is used for crash detection and machine learning model development.

---

## Project Workflow

### 1. Data Preprocessing

* Checked for missing values.
* Missing observations (if present) were handled using appropriate imputation techniques.
* Converted date fields into datetime format.
* Sorted records chronologically.

---

### 2. Exploratory Data Analysis (EDA)

Several visualizations were performed to understand market behavior:

#### Time Series Analysis

* Entire 4-year Crude Oil price trend.
* Individual yearly price trends.

#### Additional Exploratory Plots

* Price distribution histogram
* Daily return distribution
* Boxplot of prices by year
* Correlation heatmap
* Monthly average price trend
* Daily price change analysis

---

## Crash Detection Methodology

A crash-like event is defined as a significant negative daily price movement.

### Daily Change

Daily change is calculated as:

```
Daily Change = Close(t) - Close(t-1)
```

### Crash Threshold (K)

Instead of selecting an arbitrary threshold, K was determined automatically using:

* 5th percentile of all negative daily price changes

Result:

```
K = 2.21
```

A day is labeled as a **crash-like date** if:

```
Close(t) <= Close(t-1) - K
```

### Results

* Crash threshold (K): 2.21
* Total crash-like events detected: 26

Most crash events occurred during highly volatile periods such as:

* Early 2016
* Late 2018

---

## Feature Engineering

A rolling-window approach was used.

For a window size W:

```
[a1, a2, ..., aW]
```

becomes one observation.

Example for W = 10:

```
Row 1: a1 a2 a3 a4 a5 a6 a7 a8 a9 a10
Row 2: a2 a3 a4 a5 a6 a7 a8 a9 a10 a11
Row 3: a3 a4 a5 a6 a7 a8 a9 a10 a11 a12
...
```

### Target Variable

Crash Label (C):

* C = 1 if the window contains or immediately precedes a crash-like event.
* C = 0 otherwise.

This transforms the problem into a binary classification task.

---

## Machine Learning Models

The following supervised learning algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. AdaBoost
6. Bagging Classifier
7. Support Vector Machine (SVM)
8. K-Nearest Neighbors (KNN)
9. Gaussian Naive Bayes

### Evaluation Metrics

Models were evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report

---

## Experimental Results

Different rolling window sizes were tested:

```
W = 5
W = 10
W = 20
W = 30
W = 45+
```

### Key Observations

#### Small Windows (W = 5, 10)

* Poor predictive performance.
* Insufficient historical context.

#### Medium Windows (W = 20, 30)

* Best balance between predictive power and generalization.
* Consistently strong results across multiple models.

#### Large Windows (W > 45)

* Extremely high performance scores.
* Likely influenced by overfitting caused by overlapping windows.

---

## Model Comparison

### Best Performing Models

* Random Forest
* Bagging Classifier
* Gradient Boosting

These models provided:

* Strong recall
* Stable F1 scores
* Better robustness across window sizes

### Models Showing Potential Overfitting

* KNN

Although KNN achieved near-perfect performance at larger windows, results are likely inflated because neighboring observations share many overlapping price values.

### Lower Performing Models

* Logistic Regression
* Gaussian Naive Bayes

These models struggled to capture the nonlinear patterns associated with crash events.

### Inconsistent Performance

* AdaBoost

Performance varied significantly across window sizes, indicating unstable learning behavior.

---

## Key Findings

* Crude Oil prices exhibited substantial volatility during the study period.
* OHLC variables showed extremely high correlation.
* Daily returns were approximately normally distributed around zero.
* 26 crash-like events were identified using a data-driven threshold.
* Window size has a major impact on prediction performance.
* Ensemble methods consistently outperformed simpler classifiers.
* A window size between 20 and 30 days provided the most realistic and reliable results.

---

## Conclusion

This project demonstrates how historical price patterns can be used to identify and predict crash-like events in financial markets.

Among all evaluated approaches, ensemble learning methods such as Random Forest, Bagging, and Gradient Boosting delivered the most reliable performance. However, care must be taken when interpreting results obtained from highly overlapping rolling windows, as they may introduce optimistic estimates of model accuracy.

Future improvements could include:

* Time-series cross-validation
* Additional technical indicators
* Volatility-based features
* Deep learning approaches (LSTM/GRU)
* Testing on larger financial datasets

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
