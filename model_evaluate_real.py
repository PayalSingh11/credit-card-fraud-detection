import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import joblib
from sqlalchemy import create_engine

# ✅ Load original data (no SMOTE)
engine = create_engine("postgresql://postgres:Payal%402511@localhost:5432/credit_fraud")
df = pd.read_sql("SELECT * FROM transactions_features", engine)

# ✅ Rename if needed
df.rename(columns={"class": "is_fraud"}, inplace=True)

print("✅ Loaded original feature-engineered data:", df.shape)

# ✅ Prepare X and y
X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

# ✅ Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

# ✅ Load trained model
model = joblib.load("fraud_model_rf.pkl")
print("✅ Model loaded")

# ✅ Predict on imbalanced test set
y_pred = model.predict(X_test)

# ✅ Evaluate
print("\n✅ Evaluation on Real Test Set (No SMOTE):\n")
print(classification_report(y_test, y_pred, zero_division=0))
print("\n🧾 Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))
