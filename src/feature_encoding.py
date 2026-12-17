import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/House_Rent_Dataset.csv")
df.columns = df.columns.str.replace(" ", "_")

# Convert text columns to numbers
le = LabelEncoder()
df["City"] = le.fit_transform(df["City"])
df["Area_Type"] = le.fit_transform(df["Area_Type"])
df["Furnishing_Status"] = le.fit_transform(df["Furnishing_Status"])
df["Tenant_Preferred"] = le.fit_transform(df["Tenant_Preferred"])
df["Point_of_Contact"] = le.fit_transform(df["Point_of_Contact"])

print(df.columns.tolist())
print(df.head())