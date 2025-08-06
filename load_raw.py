from sqlalchemy import create_engine
import pandas as pd

# PostgreSQL connection details
engine = create_engine("postgresql://postgres:Payal%402511@localhost:5432/credit_fraud")

# Load raw transactions
df_raw = pd.read_sql("SELECT * FROM transactions", engine)

print("✅ Raw data loaded:")
print(df_raw.head())
