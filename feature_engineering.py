from sqlalchemy import create_engine
import pandas as pd

# Connect to PostgreSQL
engine = create_engine("postgresql://postgres:Payal%402511@localhost:5432/credit_fraud")

# Load raw data
df = pd.read_sql("SELECT * FROM transactions", engine)

# --- Feature Engineering ---
# 1. Extract hour of the transaction (assuming 'time' is in seconds)
df["hour"] = (df["time"] // 3600) % 24

# 2. Normalize 'amount'
df["normalized_amount"] = (df["amount"] - df["amount"].mean()) / df["amount"].std()

# 3. Drop original columns if needed
df_features = df.drop(columns=["time", "amount"])

# Save engineered features
df_features.to_sql("transactions_features", engine, if_exists="replace", index=False)

print("✅ Feature engineering completed and saved to PostgreSQL.")
  