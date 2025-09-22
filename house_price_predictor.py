
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Sample data: house size (sq meters) vs price ($1000s)
size = np.array([50, 60, 70, 80, 90, 100]).reshape(-1, 1)
price = np.array([150, 180, 210, 240, 270, 300])

# Train model
model = LinearRegression()
model.fit(size, price)

# Predict for new house sizes
new_sizes = np.array([[65], [95]])
predicted_prices = model.predict(new_sizes)
print("Predicted prices for houses of 65 and 95 sqm:", predicted_prices)

# Plot
plt.scatter(size, price, color='blue', label='Data')
plt.plot(size, model.predict(size), color='red', label='Model')
plt.xlabel('Size (sqm)')
plt.ylabel('Price ($1000s)')
plt.title('House Price Predictor')
plt.legend()
plt.show()
EOF
