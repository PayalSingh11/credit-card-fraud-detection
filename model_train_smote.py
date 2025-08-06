import pandas as pd
from sqlalchemy import create_engine
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ✅ Step 1: Connect to PostgreSQL via SQLAlchemy
engine = create_engine("postgresql://postgres:Payal%402511@localhost:5432/credit_fraud")

# ✅ Step 2: Load data from 'transactions' table (not 'transactions_features')
df = pd.read_sql("SELECT * FROM transactions", engine)
print("✅ Data loaded from PostgreSQL:", df.shape)

# ✅ Step 3: Feature Engineering
df["hour"] = (df["time"] // 3600) % 24
df["normalized_amount"] = (df["amount"] - df["amount"].mean()) / df["amount"].std()
df = df.drop(columns=["time", "amount"])  # drop original columns

# ✅ Step 4: Rename 'class' column to 'is_fraud' for clarity
df = df.rename(columns={"class": "is_fraud"})

# ✅ Step 5: Split features and target
X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

# ✅ Step 6: Apply SMOTE for class balancing
print("🔄 Applying SMOTE...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("✅ Class distribution after SMOTE:")
print(y_resampled.value_counts())
print("📦 Resampled shapes:", X_resampled.shape, y_resampled.shape)

# ✅ Step 7: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42
)

# ✅ Step 8: Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ✅ Step 9: Evaluate the model
y_pred = model.predict(X_test)

print("\n✅ Classification Report:\n")
print(classification_report(y_test, y_pred))

print("\n🧾 Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))
import joblib

# Save model to file
joblib.dump(model, "fraud_model_rf.pkl")
print("💾 Model saved as fraud_model_rf.pkl")
import matplotlib.pyplot as plt
import pandas as pd

# Plot top 10 important features
importances = pd.Series(model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 6))
top_features.plot(kind='barh')
plt.gca().invert_yaxis()
plt.title("Top 10 Important Features")
plt.xlabel("Feature Importance Score")
plt.tight_layout()
plt.show()
