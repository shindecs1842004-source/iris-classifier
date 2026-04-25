# ============================================================
# Iris Flower Predictor — with user input
# ============================================================

import joblib
from sklearn.datasets import load_iris

# 1. Load the saved model
model = joblib.load('models/iris_model.pkl')
iris = load_iris()
flower_names = iris.target_names

print("=" * 40)
print("   Welcome to the Iris Flower Predictor!")
print("=" * 40)
print("Enter 4 measurements of your flower.")
print("(Type a number and press Enter each time)\n")

# 2. Ask user for input
try:
    sepal_length = float(input("Sepal length (cm) — e.g. 5.1: "))
    sepal_width  = float(input("Sepal width  (cm) — e.g. 3.5: "))
    petal_length = float(input("Petal length (cm) — e.g. 1.4: "))
    petal_width  = float(input("Petal width  (cm) — e.g. 0.2: "))

    # 3. Make prediction
    measurements = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(measurements)
    flower_name = flower_names[prediction[0]]

    # 4. Show result
    print("\n" + "=" * 40)
    print(f"  Predicted flower: {flower_name.upper()}")
    print("=" * 40)

    # 5. Give a fun description
    descriptions = {
        'setosa':     'Small and delicate flower. Usually found in arctic areas.',
        'versicolor': 'Medium sized flower. Common in North America.',
        'virginica':  'Large flower. Found in eastern North America.'
    }
    print(f"\n{descriptions[flower_name]}")

except ValueError:
    print("\nError: Please enter numbers only! Example: 5.1")