import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/House_Rent_Dataset.csv")
df.columns = df.columns.str.replace(" ", "_")

le = LabelEncoder()
df["City"] = le.fit_transform(df["City"])
df["Area_Type"] = le.fit_transform(df["Area_Type"])
df["Furnishing_Status"] = le.fit_transform(df["Furnishing_Status"])
df["Tenant_Preferred"] = le.fit_transform(df["Tenant_Preferred"])
df["Point_of_Contact"] = le.fit_transform(df["Point_of_Contact"])
df=df[df["Rent"]<100000]
X = df[["BHK", "Size", "City", "Area_Type", "Furnishing_Status", "Tenant_Preferred", "Bathroom", "Point_of_Contact"]]
y = df["Rent"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(name)
    print("MAE : ", mean_absolute_error(y_test, y_pred))
    print("MSE : ", mean_squared_error(y_test, y_pred))
    print("R2 : ", r2_score(y_test, y_pred))
    print("-------------------")