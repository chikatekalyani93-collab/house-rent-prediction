import pandas as pd

df = pd.read_csv("data/cleaned_data.csv")

print("Before Feature Engineering:", df.shape)

# New Features
df["Total_Rooms"] = df["BHK"] + df["Bathroom"]
df["Size_per_BHK"] = df["Size"] / df["BHK"]

# Selecting useful columns
df = df[["BHK", "Size", "Bathroom", "Total_Rooms", "Size_per_BHK",
         "City", "Furnishing Status", "Area Type", "Tenant Preferred", "Rent"]]

# Converting text columns into numbers
df = pd.get_dummies(df, columns=["City", "Furnishing Status", "Area Type", "Tenant Preferred"], drop_first=True)

print("After Feature Engineering:", df.shape)
print(df.head())

df.to_csv("data/featured_data.csv", index=False)

print("Featured data saved successfully")