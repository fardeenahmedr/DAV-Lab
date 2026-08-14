# Import Libraries 
import pandas as pd 
import numpy as np 
import seaborn as sns 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression, LogisticRegression 
from sklearn.metrics import r2_score, accuracy_score 
# Load the Datasets 
uci_diabetes = pd.read_csv(r"C:\Users\farde\Desktop\DAV Lab\exp3\uci_diabetes.csv") 
pima_diabetes = pd.read_csv(r"C:\Users\farde\Desktop\DAV Lab\exp3\pima_diabetes.csv") 
# Display first few rows 
print("UCI Diabetes Dataset Sample:\n", uci_diabetes.head()) 
print("\nPima Indians Diabetes Dataset Sample:\n", pima_diabetes.head()) 
# Perform Linear Regression (Glucose vs. BMI) 
def linear_regression_analysis(df, x_column, y_column):
    if x_column not in df.columns or y_column not in df.columns:
        print(f"Skipping regression for {df.shape[0]} rows: missing columns {x_column} and/or {y_column}")
        return

    X = df[[x_column]]  # Independent variable
    Y = df[y_column]  # Dependent variable
    model = LinearRegression()
    model.fit(X, Y)
    Y_pred = model.predict(X)
    r2 = r2_score(Y, Y_pred)
    print(f"\nLinear Regression (Predicting {y_column} using {x_column}):")
    print(f"R² Score: {r2:.4f}")
    # Plot
    plt.scatter(X, Y, color='blue', label='Actual Data')
    plt.plot(X, Y_pred, color='red', linewidth=2, label='Regression Line')
    plt.xlabel(x_column)
    plt.ylabel(y_column)
    plt.title(f"Linear Regression: {x_column} vs. {y_column}")
    plt.legend()
    plt.show()

# Apply Linear Regression on both datasets
linear_regression_analysis(uci_diabetes, "Glucose", "BMI")
linear_regression_analysis(pima_diabetes, "Glucose", "BMI")

# Perform Logistic Regression (Predicting Diabetes)
def logistic_regression_analysis(df, features, target):
    available_features = [col for col in features if col in df.columns]
    if target not in df.columns or not available_features:
        print(f"Skipping logistic regression: missing target {target} and/or features {features}")
        return

    X = df[available_features]
    Y = df[target]
    # Splitting dataset
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)
    accuracy = accuracy_score(Y_test, Y_pred)
    print(f"\nLogistic Regression (Predicting {target} using {available_features}):")
    print(f"Accuracy Score: {accuracy:.4f}")

# Select features and target
features = ["Glucose", "BloodPressure", "BMI", "Age"]
target = "Outcome"  # Assuming 'Outcome' represents diabetes presence

# Apply Logistic Regression on both datasets
logistic_regression_analysis(uci_diabetes, features, target)
logistic_regression_analysis(pima_diabetes, features, target)