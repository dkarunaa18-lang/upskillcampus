import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load the dataset
data = pd.read_csv(r"C:\Users\Cloud\Documents\DS inernship\Project_9_Traffic\data\archive\traffic.csv")

# Display first 5 rows
print("========== FIRST 5 ROWS ==========")
print(data.head())

# Dataset information
print("\n========== DATASET INFORMATION ==========")
data.info()

# Dataset shape
print("\n========== DATASET SHAPE ==========")
print(data.shape)

# Column names
print("\n========== COLUMN NAMES ==========")
print(data.columns)

# Missing values
print("\n========== MISSING VALUES ==========")
print(data.isnull().sum())

# Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(data.describe())

# Convert DateTime column
data["DateTime"] = pd.to_datetime(data["DateTime"])

# Create new features
data["Year"] = data["DateTime"].dt.year
data["Month"] = data["DateTime"].dt.month
data["Day"] = data["DateTime"].dt.day
data["Hour"] = data["DateTime"].dt.hour

# Select input features
X = data[["Junction", "Year", "Month", "Day", "Hour"]]

# Select output
y = data["Vehicles"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create the model
model = RandomForestRegressor(random_state=42)

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Calculate Mean Absolute Error
mae = mean_absolute_error(y_test, predictions)

print("\n========== MODEL RESULT ==========")
print("Mean Absolute Error :", mae)

# Show Actual vs Predicted values
result = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

print("\n========== FIRST 10 PREDICTIONS ==========")
print(result.head(10))

# Plot graph
plt.figure(figsize=(10,5))
plt.plot(result["Actual"].head(50).values, label="Actual")
plt.plot(result["Predicted"].head(50).values, label="Predicted")

plt.title("Actual vs Predicted Traffic Volume")
plt.xlabel("Sample Number")
plt.ylabel("Number of Vehicles")
plt.legend()

plt.show()