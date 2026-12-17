import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

st.title("House Rent Prediction")

df = pd.read_csv("data/House_Rent_Dataset.csv")
df = df[df["Rent"] < 100000]

features = ["BHK", "Size", "Bathroom", "City", "Furnishing Status"]
X = pd.get_dummies(df[features], columns=["City", "Furnishing Status"])
y = df["Rent"]

model = RandomForestRegressor(random_state=42)
model.fit(X, y)

bhk = st.number_input("Number Of BHK", 1, 6, 2)
size = st.number_input("Size in sqft", 200, 5000, 1000)
bathroom = st.number_input("Number Of Bathrooms", 1, 6, 2)
city = st.selectbox("Select City", df["City"].unique())
furnishing = st.selectbox("Furnishing Status", df["Furnishing Status"].unique())

if st.button("Predict Rent"):
    input_data = pd.DataFrame([{
        "BHK": bhk,
        "Size": size,
        "Bathroom": bathroom,
        "City": city,
        "Furnishing Status": furnishing
    }])
    input_data = pd.get_dummies(input_data, columns=["City", "Furnishing Status"])
    input_data = input_data.reindex(columns=X.columns, fill_value=0)
    
    rent = model.predict(input_data)[0]
    st.success(f"Predicted Rent : Rs. {int(rent)}")