import pandas as pd
import psycopg2

# Connect to PostgreSQL
conn = psycopg2.connect(
    host="localhost",
    database="credit_fraud",
    user="postgres",  # replace if different
    password="Payal@2511"
)

# Load data
df = pd.read_sql("SELECT * FROM transactions", conn)

# ========== 🔍 BASIC CLEANING ==========

# Check for missing values
print("\n🔎 Missing Values:")
print(df.isnull().sum())

# Check for duplicate rows
print("\n🔁 Duplicate Rows:", df.duplicated().sum())

# Check data types
print("\n📦 Column Data Types:")
print(df.dtypes)

# Descriptive statistics
print("\n📊 Summary Statistics:")
print(df.describe())

# ========== 🔍 CLASS DISTRIBUTION ==========

print("\n⚠️ Fraud Distribution (class column):")
print(df['class'].value_counts(normalize=True) * 100)

# Optional: Bar Plot (if matplotlib is installed)
import matplotlib.pyplot as plt
import seaborn as sns

sns.countplot(x='class', data=df)
plt.title("Fraud vs Non-Fraud Transaction Count")
plt.xlabel("Class (0 = Not Fraud, 1 = Fraud)")
plt.ylabel("Count")
plt.show()

conn.close()
