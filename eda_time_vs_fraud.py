# eda_time_vs_fraud.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("creditcard.csv")

print("✅ Dataset loaded with shape:", df.shape)

# Plot: Time distribution for fraud and non-fraud
print("📊 Plotting Fraud vs Non-Fraud Over Time...")

sns.histplot(data=df[df['Class'] == 1], x='Time', bins=50, color='red', label='Fraud', kde=True)
sns.histplot(data=df[df['Class'] == 0], x='Time', bins=50, color='blue', label='Not Fraud', kde=True)

plt.legend()
plt.title('Time of Transaction - Fraud vs Non-Fraud')
plt.xlabel('Time (seconds since first transaction)')
plt.ylabel('Transaction Count')
plt.show()
