import pandas as pd 
import numpy as np 
from scipy import stats
from scipy.stats import skew, kurtosis 
# Import Datasets 
uci_diabetes = pd.read_csv(r"C:\Users\farde\Desktop\DAV Lab\exp3\uci_diabetes.csv") 
pima_diabetes = pd.read_csv(r"C:\Users\farde\Desktop\DAV Lab\exp3\pima_diabetes.csv") 
# Display Dataset Samples 
print("UCI Diabetes Dataset Sample:") 
print(uci_diabetes.head()) 
print("\nPima Indians Diabetes Dataset Sample:") 
print(pima_diabetes.head()) 
# Define Relevant Numerical Columns 
def get_analysis_columns(df):
    preferred_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
                         "DiabetesPedigreeFunction", "Age", "value"]
    available_columns = [col for col in preferred_columns if col in df.columns]
    if available_columns:
        return available_columns
    return [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col]) and col != "Outcome"]

# Univariate Analysis Function 
def univariate_analysis(df, columns=None):
    if columns is None:
        columns = get_analysis_columns(df)

    stats = {}
    for col in columns:
        series = df[col].dropna()
        if series.empty:
            continue

        stats[col] = {
            "Mean": np.mean(series),
            "Median": np.median(series),
            "Mode": series.mode().iloc[0] if not series.mode().empty else np.nan,
            "Variance": np.var(series, ddof=1),
            "Standard Deviation": np.std(series, ddof=1),
            "Skewness": skew(series),
            "Kurtosis": kurtosis(series)
        }
    return pd.DataFrame(stats).T

# Perform Univariate Analysis 
uci_stats = univariate_analysis(uci_diabetes)
pima_stats = univariate_analysis(pima_diabetes)
# Display Results 
print("\nUCI Diabetes Dataset Statistics:") 
print(uci_stats) 
print("\nPima Indians Diabetes Dataset Statistics:") 
print(pima_stats)