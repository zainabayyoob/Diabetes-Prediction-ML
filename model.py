"""
Diabetes Prediction Using Logistic Regression
Dataset: Pima Indians Diabetes Dataset
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_prepare_data():
    """Loads the dataset from the URL and splits it into features and target."""
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome",
    ]

    df = pd.read_csv(url, names=columns)
    print("===================================")
    print("DATASET LOADED SUCCESSFULLY")
    print("===================================")
    print(f"Dataset Shape: {df.shape}\n")

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def main():
    # 1. Split Data
    X_train, X_test, y_train, y_test = load_and_prepare_data()

    # 2. Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Model Training
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)
    print("Model Training Completed Successfully!")

    # 4. Evaluation
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n===================================")
    print("MODEL PERFORMANCE")
    print("===================================")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # 5. Interactive User Prediction
    print("\n===================================")
    print("ENTER PATIENT DETAILS FOR PREDICTION")
    print("===================================")

    try:
        preg = float(input("Pregnancies: "))
        glucose = float(input("Glucose Level: "))
        bp = float(input("Blood Pressure: "))
        skin = float(input("Skin Thickness: "))
        insulin = float(input("Insulin Level: "))
        bmi = float(input("BMI: "))
        dpf = float(input("Diabetes Pedigree Function: "))
        age = float(input("Age: "))

        patient_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
        patient_scaled = scaler.transform(patient_data)

        prediction = model.predict(patient_scaled)

        print("\n===================================")
        print("PREDICTION RESULT")
        print("===================================")
        if prediction[0] == 1:
            print("⚠ Patient is likely to have DIABETES")
        else:
            print("✅ Patient is NOT likely to have DIABETES")

    except ValueError:
        print("\n❌ Invalid input! Please enter numeric values only.")


if __name__ == "__main__":
    main()