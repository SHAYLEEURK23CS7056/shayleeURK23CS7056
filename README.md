# Machine Learning Project – Customer Churn Prediction & Support Ticket Classification

## Project Overview
This project implements machine learning solutions for customer churn prediction and automated support ticket classification.

## Features
- Customer data preprocessing and cleaning.
- Exploratory Data Analysis (EDA).
- Customer churn prediction using multiple machine learning models.
- Model evaluation using accuracy, precision, recall and F1-score.
- Fairness evaluation across customer groups.
- Support ticket classification using NLP.
- TF-IDF feature extraction and Naive Bayes classification.
- Automated unit testing using pytest.
- GitHub Actions for continuous integration.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- NLP
- Pytest
- GitHub Actions

## Project Structure
```text
├── data/
├── tests/
├── .github/workflows/
├── ml_utils.py
├── prep.py
├── train.py
├── tickets.py
├── requirements.txt
├── BUGS.md
├── MODEL_CARD.md
├── AI_USAGE_LOG.md
└── README.md
```

## Installation
```bash
pip install -r requirements.txt
```

## Execution
Run the following commands:

```bash
python prep.py
python train.py
python tickets.py "My internet connection is not working"
```

## Testing
```bash
python -m pytest tests/test_ml.py -v
```

## Continuous Integration
GitHub Actions automatically executes the unit tests whenever changes are pushed to the main branch or a pull request is created.

## Documentation
- BUGS.md – Bug identification and fixes.
- MODEL_CARD.md – Model documentation.
- AI_USAGE_LOG.md – AI assistance and human verification details.

## Conclusion
The project demonstrates machine learning-based customer churn prediction, NLP-based support ticket classification, model evaluation, fairness analysis and automated testing.
