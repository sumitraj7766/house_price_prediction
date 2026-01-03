# model.py
import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle
import os

# Load dataset
data = pd.read_csv("dataset.csv")

# Encode Location
data["Location"] = data["Location"].map({"Rural":0, "Suburban":1, "Urban":2})

# Features & target
X = data[["Area", "Rooms", "Location"]]
y = data["Price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
model_file = "house_price_model.pkl"
pickle.dump(model, open(model_file, "wb"))
print(f"Model saved as {model_file}")
