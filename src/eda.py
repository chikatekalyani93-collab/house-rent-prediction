import pandas as pd

df = pd.read_csv("data/cleaned_data.csv")

print(df.describe())
print("\nAverage Rent by City:")
print(df.groupby("City")["Rent"].mean().sort_values(ascending=False))

print("\nAverage Rent by BHK:")
print(df.groupby("BHK")["Rent"].mean())

print("\nAverage Rent by Furnishing Status:")
print(df.groupby("Furnishing Status")["Rent"].mean())