import pandas as pd

df = pd.read_csv("data/House_Rent_Dataset.csv")

print("Before Cleaning:", df.shape)
print(df.isnull().sum())

df = df.dropna()
df = df.drop_duplicates()

# Removing unnecessary columns
df = df.drop(columns=["Posted On", "Area Locality", "Point of Contact", "Floor"])

print("After Cleaning:", df.shape)
print(df.head())

df.to_csv("data/cleaned_data.csv", index=False)
print("Cleaned data saved successfully")