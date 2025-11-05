import pandas as pd
from pathlib import Path

data_dir = Path("data")
fake_path = data_dir / "Fake.csv"
true_path = data_dir / "True.csv"


fake = pd.read_csv(fake_path)
true = pd.read_csv(true_path)


fake["label"] = 1
true["label"] = 0

df = pd.concat([fake, true], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True) 


df["combined_text"] = df.get("title", "").fillna("") + " " + df.get("text", "").fillna("")


df = df[["combined_text", "label"]].dropna(subset=["combined_text", "label"])
df["label"] = df["label"].astype(int)

print("Original combined shape:", len(df))
print("Label counts:\n", df["label"].value_counts())


df.to_csv(data_dir / "train_clean.csv", index=False)
print("Saved cleaned data to data/train_clean.csv")
