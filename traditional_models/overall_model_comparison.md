# Overall Model Comparison — Sentiment Analysis

This report presents a comparative summary of all trained classical and deep learning models across the four sentiment datasets.

## AIRLINE Dataset

| Model Name | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) | MCC | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM** | 0.8009 | 0.7706 | 0.7033 | 0.7303 | 0.7933 | 0.6118 | 0.30s |
| **CNN** | 0.7835 | 0.7358 | 0.6808 | 0.6969 | 0.7712 | 0.5791 | 549.08s |
| **Logistic Regression** | 0.7821 | 0.7309 | 0.7444 | 0.7343 | 0.7876 | 0.6101 | 2.83s |
| **Naive Bayes** | 0.7760 | 0.7084 | 0.7156 | 0.7103 | 0.7746 | 0.5833 | 0.00s |
| **ANN** | 0.7667 | 0.7040 | 0.6996 | 0.7014 | 0.7674 | 0.5656 | 51.87s |
| **Gradient Boosting** | 0.7572 | 0.7348 | 0.6234 | 0.6570 | 0.7355 | 0.5133 | 144.75s |
| **Random Forest** | 0.7483 | 0.7067 | 0.6873 | 0.6907 | 0.7514 | 0.5373 | 1.11s |
| **KNN** | 0.7100 | 0.6456 | 0.6111 | 0.6256 | 0.7045 | 0.4402 | 0.00s |
| **Decision Tree** | 0.6035 | 0.6250 | 0.6047 | 0.5783 | 0.6265 | 0.3837 | 1.20s |

## IMDB Dataset

| Model Name | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) | MCC | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM** | 0.9060 | 0.9060 | 0.9060 | 0.9060 | 0.9060 | 0.8120 | 0.40s |
| **Logistic Regression** | 0.8935 | 0.8935 | 0.8935 | 0.8935 | 0.8935 | 0.7870 | 2.52s |
| **Naive Bayes** | 0.8760 | 0.8760 | 0.8760 | 0.8760 | 0.8760 | 0.7520 | 0.01s |
| **Random Forest** | 0.8585 | 0.8586 | 0.8585 | 0.8585 | 0.8585 | 0.7170 | 1.40s |
| **Gradient Boosting** | 0.8510 | 0.8514 | 0.8509 | 0.8509 | 0.8509 | 0.7023 | 242.83s |
| **ANN** | 0.8445 | 0.8450 | 0.8444 | 0.8444 | 0.8444 | 0.6894 | 46.90s |
| **KNN** | 0.7895 | 0.7895 | 0.7895 | 0.7895 | 0.7895 | 0.5790 | 0.01s |
| **Decision Tree** | 0.7030 | 0.7045 | 0.7027 | 0.7023 | 0.7024 | 0.4072 | 6.77s |

## STOCK Dataset

| Model Name | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) | MCC | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7998 | 0.7834 | 0.7908 | 0.7866 | 0.8011 | 0.5741 | 2.12s |
| **SVM** | 0.7981 | 0.7895 | 0.7634 | 0.7725 | 0.7934 | 0.5523 | 0.06s |
| **Naive Bayes** | 0.7886 | 0.7717 | 0.7794 | 0.7749 | 0.7901 | 0.5510 | 0.00s |
| **Random Forest** | 0.7791 | 0.7614 | 0.7592 | 0.7603 | 0.7787 | 0.5206 | 0.56s |
| **ANN** | 0.7601 | 0.7415 | 0.7311 | 0.7353 | 0.7575 | 0.4725 | 16.12s |
| **KNN** | 0.7550 | 0.7369 | 0.7204 | 0.7263 | 0.7505 | 0.4570 | 0.00s |
| **Gradient Boosting** | 0.7541 | 0.7503 | 0.6983 | 0.7086 | 0.7401 | 0.4455 | 16.76s |
| **Decision Tree** | 0.7092 | 0.6919 | 0.6452 | 0.6502 | 0.6895 | 0.3338 | 0.34s |

## TWITTER Dataset

| Model Name | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | F1 (Weighted) | MCC | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7718 | 0.7718 | 0.7717 | 0.7717 | 0.7717 | 0.5435 | 2.40s |
| **SVM (LinearSVC)** | 0.7658 | 0.7658 | 0.7657 | 0.7657 | 0.7657 | 0.5315 | 0.15s |
| **Naive Bayes (ComplementNB)** | 0.7488 | 0.7492 | 0.7488 | 0.7486 | 0.7486 | 0.4979 | 0.00s |
| **Gradient Boosting** | 0.7348 | 0.7366 | 0.7348 | 0.7342 | 0.7342 | 0.4714 | 49.73s |
| **Random Forest** | 0.7285 | 0.7286 | 0.7285 | 0.7285 | 0.7285 | 0.4571 | 0.92s |
| **ANN (Feed-Forward)** | 0.7242 | 0.7243 | 0.7243 | 0.7242 | 0.7242 | 0.4485 | 66.18s |
| **K-Nearest Neighbors** | 0.6947 | 0.6949 | 0.6947 | 0.6947 | 0.6947 | 0.3896 | 0.00s |
| **Decision Tree** | 0.6235 | 0.6421 | 0.6235 | 0.6107 | 0.6107 | 0.2650 | 1.11s |


---
*Report generated automatically.*