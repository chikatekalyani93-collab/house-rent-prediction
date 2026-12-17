import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# Load cleaned dataset
df = pd.read_csv("data/House_Rent_Dataset.csv")
df.columns=df.columns.str.replace(" ","_")
# Extract number from Floor column
# Example: "Ground out of 2" -> 0, "1 out of 3" -> 1
df["Floor_Num"] = df["Floor"].str.split(" ").str[0]
df["Floor_Num"] = df["Floor_Num"].replace("Ground", "0")
df["Floor_Num"] = df["Floor_Num"].replace("Upper", "0")
df["Floor_Num"] = pd.to_numeric(df["Floor_Num"], errors="coerce")
df["Floor_Num"] = df["Floor_Num"].fillna(0)

# Convert categorical columns into numbers
le = LabelEncoder()
df["City"] = le.fit_transform(df["City"])
df["Area_Type"] = le.fit_transform(df["Area_Type"])
df["Furnishing_Status"] = le.fit_transform(df["Furnishing_Status"])
df["Tenant_Preferred"] = le.fit_transform(df["Tenant_Preferred"])

# Select Features and Target
X = df[["BHK", "Size", "Bathroom", "Floor_Num", "City", "Area_Type", "Furnishing_Status", "Tenant_Preferred"]]
y = df["Rent"]

# Train-Test split 80% - 20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make prediction
y_pred = model.predict(X_test)
print(y_pred[:10])