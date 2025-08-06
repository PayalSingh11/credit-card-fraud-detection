# eda_amount_vs_class.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load CSV data
df = pd.read_csv("creditcard.csv")

# Basic info
print("✅ Dataset Loaded")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# Plot: Amount by Class
print("📊 Plotting Transaction Amounts by Class...")
sns.boxplot(x='Class', y='Amount', data=df)
plt.title('Transaction Amounts by Class')
plt.xlabel('Class (0 = Not Fraud, 1 = Fraud)')
plt.ylabel('Amount')
plt.yscale('log')  # Helps see small amounts clearly
plt.show()
