import pandas as pd
import re

# Load Dataset
df = pd.read_csv("data/IMDB Dataset.csv")

print("Loading dataset...")
print("Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

print("\nSentiment Percentage:")
print(df["sentiment"].value_counts(normalize=True) * 100)

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(6,4))

sns.countplot(
    x="sentiment",
    data=df
)

plt.title("Sentiment Distribution")
plt.savefig("outputs/sentiment_distribution.png")

plt.show()



def clean_text(text):
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Convert to lowercase
    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


print("\nCleaning reviews...")

df["review"] = df["review"].apply(clean_text)

print("Cleaning Complete!")

print("\nSample Cleaned Review:")
print(df["review"][0][:300])

df["label"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

print("\nLabel Distribution:")
print(df["label"].value_counts())


from sklearn.model_selection import train_test_split

print("\nSplitting Dataset...")

X = df["review"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples :", len(X_test))


from sklearn.feature_extraction.text import TfidfVectorizer

print("\nApplying TF-IDF Vectorization...")

tfidf = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("Training Matrix Shape:", X_train_tfidf.shape)
print("Testing Matrix Shape :", X_test_tfidf.shape)
print("Vocabulary Size:", len(tfidf.vocabulary_))

from sklearn.linear_model import LogisticRegression

print("\nTraining Logistic Regression Model...")

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train_tfidf,
    y_train
)

print("Model Training Complete!")

print("\nMaking Predictions...")

y_pred = model.predict(X_test_tfidf)

print("Predictions Complete!")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("-" * 30)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")
plt.close()

print("Confusion Matrix Saved!")

import pickle

pickle.dump(
    model,
    open("models/sentiment_model.pkl", "wb")
)

pickle.dump(
    tfidf,
    open("models/tfidf_vectorizer.pkl", "wb")
)

print("Model Saved Successfully!")

sample_reviews = [
    "This movie was fantastic and amazing",
    "Worst movie ever made",
    "The story was boring and predictable"
]

sample_vectors = tfidf.transform(sample_reviews)

predictions = model.predict(sample_vectors)

for review, pred in zip(sample_reviews, predictions):

    sentiment = "Positive 😊" if pred == 1 else "Negative 😞"

    print("\nReview:", review)
    print("Prediction:", sentiment)