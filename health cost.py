import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score

# Sample dataset with numeric health costs
data = {
    'age': [25, 45, 52, 23, 43, 36, 29, 60, 55, 48],
    'bmi': [22.0, 30.1, 27.8, 21.0, 29.5, 25.3, 23.4, 31.2, 28.1, 26.5],
    'smoker': ['no', 'yes', 'no', 'no', 'yes', 'no', 'no', 'yes', 'no', 'yes'],
    'region': ['north', 'south', 'east', 'west', 'north', 'east', 'south', 'west', 'north', 'south'],
    'health_cost': [3200, 15000, 8200, 2900, 14000, 7200, 3100, 16000, 9000, 13500]  # numeric cost
}

df = pd.DataFrame(data)

# Encode categorical features
le_smoker = LabelEncoder()
le_region = LabelEncoder()

df['smoker'] = le_smoker.fit_transform(df['smoker'])  # no=0, yes=1
df['region'] = le_region.fit_transform(df['region'])  # e.g. east=0, north=1, south=2, west=3

# Features and target
X = df[['age', 'bmi', 'smoker', 'region']]
y = df['health_cost']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse:.2f}")
print(f"R-squared: {r2:.2f}")

# Example: Predict health cost for a new person
new_person = pd.DataFrame({
    'age': [40],
    'bmi': [27.5],
    'smoker': le_smoker.transform(['yes']),  # encode smoker yes=1
    'region': le_region.transform(['north'])  # encode region north
})

predicted_cost = model.predict(new_person)[0]
print(f"Predicted health cost for the new person: ${predicted_cost:.2f}")
