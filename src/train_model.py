import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os


CLEANED_DATA_PATH = "data/train_clean.csv"


try:
    df = pd.read_csv(CLEANED_DATA_PATH)
except FileNotFoundError:
    print(f"Error: Cleaned data file not found at {CLEANED_DATA_PATH}.")
    print("Please run data_prep.py first to create the file.")
    exit()

print(f"Loaded {df.shape[0]} total articles from the cleaned file.")
print("Label distribution:\n", df["label"].value_counts())


X = df["combined_text"].astype(str) 
y = df["label"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Data split done.")


print("Creating TF-IDF features")

tfidf = TfidfVectorizer(
    stop_words="english",
    max_df=0.8,
    min_df=5,
    ngram_range=(1, 2),
    max_features=15000
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
print("TF-IDF features created.")


print("Training model")

model = LogisticRegression(max_iter=300, solver="saga", n_jobs=-1, random_state=42)
model.fit(X_train_tfidf, y_train)
print("Model trained successfully")


y_pred = model.predict(X_test_tfidf)
print("\nModel Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/fake_news_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
print("\nModel and vectorizer saved in 'models/' folder.")