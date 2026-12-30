from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the dataset
df = pd.read_csv("online_shoppers_intention.csv")
original_size = df.shape

# Explore
print(df.head())
print("Rows and columns:", df.shape)
print(df.dtypes)
print("Missing values:")
print(df.isnull().sum())
print("Duplicated rows:", df.duplicated().sum())
print(df["Revenue"].value_counts())

# Clean
df = df.drop_duplicates()
df["Revenue"] = df["Revenue"].astype(int)

# Split 80% train / 20% test
train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Revenue"])

# Fill missing values using the training set only (no data leakage)
medians = train.median(numeric_only=True)
modes = train.mode().iloc[0]
train = train.fillna(medians).fillna(modes)
test = test.fillna(medians).fillna(modes)

# Save
Path("data").mkdir(exist_ok=True)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

# Summary
print("\n--- Summary ---")
print("Original size:", original_size)
print("Cleaned size:", df.shape)
print("Train size:", train.shape)
print("Test size:", test.shape)
print("Missing values:", train.isnull().sum().sum() + test.isnull().sum().sum())
print("Train purchases:")
print(train["Revenue"].value_counts(normalize=True))
print("Test purchases:")
print(test["Revenue"].value_counts(normalize=True))
print("Files saved: data/train.csv and data/test.csv")
