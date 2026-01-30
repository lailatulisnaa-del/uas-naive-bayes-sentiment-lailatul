import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from preprocessing import preprocess_text

def train_model():
    data = pd.read_csv("data/dataset_sentimen.csv")

    data['clean_text'] = data['review_text'].apply(preprocess_text)

    X = data['clean_text']
    y = data['sentiment']

    vectorizer = TfidfVectorizer()
    X_tfidf = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    joblib.dump(model, "model_naive_bayes.pkl")
    joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

    return X_test, y_test
