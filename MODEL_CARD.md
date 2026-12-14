
# MODEL CARD – Malligai Fibernet Churn Prediction

## 1. What the model does

This project predicts whether a broadband customer is likely to leave Malligai Fibernet. It helps the retention team identify customers who may need attention.

## 2. Data

The model uses 600 cleaned customer records. Numerical features include tenure, monthly fee, internet speed, outages, support calls and late payments. Categorical features include plan and payment mode.

Customer IDs and location information are excluded from prediction. The final_bill_raised column is also excluded because it creates data leakage.

## 3. Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |

Balanced Logistic Regression identifies more potential churners than ordinary Logistic Regression.

## 4. Fairness check

The model was evaluated separately for Rural and Urban customers. Rural recall was 0.500, while Urban recall was 0.682. Although actual churn rates were similar, the model detected fewer rural churners. This difference requires further investigation.

## 5. Limitations and safe use

The model is trained on a limited dataset and may not perform equally well for every customer group. Predictions are estimates, not guarantees. The model should support human decision-making and must not automatically cancel services, deny customers benefits or make discriminatory decisions. The leakage experiment must never be used in production.
