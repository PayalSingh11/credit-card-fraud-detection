import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ✅ Load the trained model
model = joblib.load("random_forest_model.pkl")  # Make sure this is the correct filename

# ✅ Load your latest feature-engineered dataset
from sqlalchemy import create_engine

engine = create_engine("postgresql://postgres:Payal%402511@localhost:5432/credit_fraud")
df = pd.read_sql("SELECT * FROM transactions_features", engine)

# ✅ Split features and target
X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

# ✅ Get feature importances
importances = model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

# ✅ Display top features
print("\n📌 Top 10 Important Features:")
print(importance_df.head(10))

# ✅ Plot feature importance
plt.figure(figsize=(10, 6))
sns.barplot(x="Importance", y="Feature", data=importance_df.head(15))
plt.title("Top 15 Important Features for Fraud Detection")
plt.tight_layout()
plt.show()
