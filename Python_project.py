# House Price Prediction using Linear Regression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("train.csv")

# Display first few rows
print("Dataset preview:")
print(data.head())

# Features and target
# Example columns: Size (sqft), Bedrooms, Age, Price
X = data[['Size', 'Bedrooms', 'Age']]
y = data['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Model accuracy
score = model.score(X_test, y_test)
print(f"Model Accuracy: {score:.2f}")

# Predict new house price
sample_house = [[2000, 3, 5]]  # Size, Bedrooms, Age
predicted_price = model.predict(sample_house)

print(f"Predicted Price: {predicted_price[0]:.2f}")

# Plot predictions vs actual
predictions = model.predict(X_test)

plt.scatter(y_test, predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted Prices")
plt.show()