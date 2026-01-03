# app.py
import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")

st.title("🏠 House Price Prediction App")
st.write("Enter the details below to predict the house price:")

# Check if model exists, else train
model_file = "house_price_model.pkl"
if os.path.exists(model_file):
    model = pickle.load(open(model_file, "rb"))
else:
    st.warning("Model not found! Training a new model...")
    from sklearn.linear_model import LinearRegression
    data = pd.read_csv("dataset.csv")
    data["Location"] = data["Location"].map({"Rural":0, "Suburban":1, "Urban":2})
    X = data[["Area", "Rooms", "Location"]]
    y = data["Price"]
    model = LinearRegression()
    model.fit(X, y)
    pickle.dump(model, open(model_file, "wb"))
    st.success("Model trained and saved!")

# User Inputs
area = st.number_input("Enter Area (in sq.ft)", min_value=100, max_value=10000, value=800, step=50)
rooms = st.number_input("Enter Number of Rooms", min_value=1, max_value=10, value=2, step=1)
location = st.selectbox("Select Location", ["Urban", "Suburban", "Rural"])

# Encode location
location_dict = {"Urban":2, "Suburban":1, "Rural":0}
location_encoded = location_dict[location]

# Predict
if st.button("Predict Price"):
    price = model.predict([[area, rooms, location_encoded]])[0]
    st.success(f"🏡 Estimated House Price: ₹{int(price)}")
    st.balloons()

# Optional: Show Dataset
if st.checkbox("Show Sample Dataset"):
    data = pd.read_csv("dataset.csv")
    st.write(data)
