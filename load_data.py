import pandas as pd
import psycopg2
from tqdm import tqdm

# Load CSV
df = pd.read_csv("creditcard.csv")  # Ensure this file is in the same directory

# Connect to PostgreSQL
conn = psycopg2.connect(
    host="localhost",
    database="credit_fraud",
    user="postgres",      
    password="Payal@2511" 
)
cur = conn.cursor()

# SQL insert statement
insert_sql = """
INSERT INTO transactions (
    time, v1, v2, v3, v4, v5,
    v6, v7, v8, v9, v10,
    v11, v12, v13, v14, v15,
    v16, v17, v18, v19, v20,
    v21, v22, v23, v24, v25,
    v26, v27, v28, amount, class
) VALUES (%s, %s, %s, %s, %s, %s,
          %s, %s, %s, %s, %s,
          %s, %s, %s, %s, %s,
          %s, %s, %s, %s, %s,
          %s, %s, %s, %s, %s,
          %s, %s, %s, %s, %s)
"""

# Insert each row
print("⏳ Inserting rows, please wait...")
for _, row in tqdm(df.iterrows(), total=len(df)):
    cur.execute(insert_sql, tuple(row))

# Commit and close
conn.commit()
cur.close()
conn.close()

print("✅ All data loaded successfully into PostgreSQL.")
