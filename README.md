# IMDb Movie Review Sentiment Analysis

## Project Overview

This project performs sentiment analysis on IMDb movie reviews using Natural Language Processing (NLP) and Machine Learning.

The model classifies reviews as Positive or Negative based on their textual content.

## Dataset

* IMDb Dataset of 50,000 movie reviews
* Balanced dataset:

  * 25,000 Positive Reviews
  * 25,000 Negative Reviews

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib
* Seaborn

## Machine Learning Pipeline

1. Data Loading
2. Exploratory Data Analysis (EDA)
3. Text Cleaning
4. Label Encoding
5. Train-Test Split
6. TF-IDF Vectorization
7. Logistic Regression Training
8. Model Evaluation
9. Model Saving

## Model Performance

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 89.53% |
| Precision | 88.72% |
| Recall    | 90.58% |
| F1 Score  | 89.64% |

## Confusion Matrix

The confusion matrix was generated and saved in the outputs folder.

## Project Structure

IMDb-Sentiment-Analysis/

├── data/

├── models/

├── outputs/

├── sentiment_analysis.py

├── README.md

└── requirements.txt

## Future Improvements

* Use BERT or DistilBERT
* Hyperparameter Tuning
* Web Application Deployment

## Author

Jai Singh
