# Held-out evaluation

Class 0 is negative and class 1 is positive. Confusion matrices use true classes as rows and predicted classes as columns, in order 0, 1.

| Approach | Accuracy | Class | Precision | Recall | F1 | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| TF-IDF + Logistic Regression | 0.7852 | 0 | 0.7931 | 0.7718 | 0.7823 | [[230, 68], [60, 238]] |
| TF-IDF + Logistic Regression | 0.7852 | 1 | 0.7778 | 0.7987 | 0.7881 |   |
| TF-IDF + Multinomial Naive Bayes | 0.7987 | 0 | 0.7947 | 0.8054 | 0.8000 | [[240, 58], [62, 236]] |
| TF-IDF + Multinomial Naive Bayes | 0.7987 | 1 | 0.8027 | 0.7919 | 0.7973 |   |
| TF-IDF + Linear SVM | 0.8054 | 0 | 0.7993 | 0.8154 | 0.8073 | [[243, 55], [61, 237]] |
| TF-IDF + Linear SVM | 0.8054 | 1 | 0.8116 | 0.7953 | 0.8034 |   |
| TF-IDF + Logistic Regression + stop words | 0.8154 | 0 | 0.8032 | 0.8356 | 0.8191 | [[249, 49], [61, 237]] |
| TF-IDF + Logistic Regression + stop words | 0.8154 | 1 | 0.8287 | 0.7953 | 0.8116 |   |
