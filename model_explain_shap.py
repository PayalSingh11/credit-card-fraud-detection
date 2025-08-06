import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
from sqlalchemy import create_engine

# ✅ Load trained Random Forest model
model = joblib.load("fraud_model_rf.pkl")

# ✅ Connect to PostgreSQL
engine = create_engine("postgresql://postgres:Payal%402511@localhost:5432/credit_fraud")
df = pd.read_sql("SELECT * FROM transactions", engine)

# ✅ Feature engineering (same as training)
df["hour"] = (df["time"] // 3600) % 24
df["normalized_amount"] = (df["amount"] - df["amount"].mean()) / df["amount"].std()
df = df.drop(columns=["time", "amount"])
df = df.rename(columns={"class": "is_fraud"})

# ✅ Split features and target
X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

# ✅ Sample only 100 rows for speed
X_sample = X.sample(n=100, random_state=42)

# ✅ Create SHAP explainer
print("⚡ Creating SHAP explainer...")
# ✅ Create SHAP explainer and calculate values
print("⚡ Creating SHAP explainer...")
explainer = shap.TreeExplainer(model)

print("⚡ Computing SHAP values...")
shap_values = explainer.shap_values(X_sample)

# Check if output is a list (multi-class)
if isinstance(shap_values, list):
    shap_values_to_plot = shap_values[1]  # Fraud class
else:
    shap_values_to_plot = shap_values

# ✅ Plot SHAP summary
print("📊 Plotting SHAP summary plot...")
shap.summary_plot(shap_values_to_plot, X_sample, plot_type="bar")
