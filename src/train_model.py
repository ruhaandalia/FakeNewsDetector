import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os


fake_path = "data/Fake.csv"
real_path = "data/True.csv"


fake_df = pd.read_csv(fake_path)
real_df = pd.read_csv(real_path)


fake_df["label"] = 0   
real_df["label"] = 1   


df = pd.concat([fake_df, real_df], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
print(f" Loaded {df.shape[0]} total articles.")
print(df["label"].value_counts())


df["text"] = df["text"].astype(str)


X = df["text"]
y = df["label"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(" Data split done.")


print(" Creating TF-IDF features")
tfidf = TfidfVectorizer(
    stop_words="english",
    max_df=0.8,
    min_df=5,
    ngram_range=(1,2),
    max_features=15000
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)



print(" Training model")
model = LogisticRegression(max_iter=300, solver="saga", n_jobs=-1)
model.fit(X_train_tfidf, y_train)
print(" Model trained successfully!")


y_pred = model.predict(X_test_tfidf)
print("\n Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/fake_news_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
print("\n Model and vectorizer saved in 'models/' folder.")
