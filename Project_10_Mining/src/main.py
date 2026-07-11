import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

file_path = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "MiningProcess_Flotation_Plant_Database.csv"
)

df = pd.read_csv(file_path)
print("First 5 Rows:")
print(df.head())

for col in df.columns:
    if col != "date":
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", ".", regex=False)
            .astype(float)
        )

df = df.dropna()

target = "% Silica Concentrate"

X = df.drop(columns=["date", target])

y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=50, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)

print("\nModel trained successfully!")
print("Mean Absolute Error:", round(mae, 3))
print("\nSample Predictions:")
print(predictions[:10])