import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# STEP 1: GENERATE RAW MESSY DATA
# ==========================================
np.random.seed(42)
n_rows = 100
raw_data = {
    'Transaction_ID': [f"TXN_{1000 + i}" for i in range(n_rows)],
    'Date': pd.date_range(start='2026-01-01', periods=n_rows).strftime('%Y-%m-%d').tolist(),
    'Customer_Age': np.random.choice([25, 34, 45, np.nan, 22, 50, 110, -5], size=n_rows), 
    'Product_Category': np.random.choice(['Electronics', 'Clothing', 'Home', np.nan], size=n_rows), 
    'Revenue': np.random.uniform(10, 500, size=n_rows).tolist()
}
df = pd.DataFrame(raw_data)

# Inject anomalies (Outliers, Missing Values, and Duplicates)
df.loc[15, 'Revenue'] = 15000.0  
df.loc[30, 'Revenue'] = np.nan   
df['Revenue'] = df['Revenue'].astype(str) 
df = pd.concat([df, df.iloc[0:5]], ignore_index=True) 

print("--- Initial Messy Data Stats ---")
print(f"Total Rows: {len(df)}")
print(f"Duplicate Rows: {df.duplicated().sum()}")
print(f"Missing Values: {df.isna().sum().sum()}\n")

# ==========================================
# STEP 2: CLEANING PIPELINE
# ==========================================
# 1. Remove duplicates
df.drop_duplicates(inplace=True)

# 2. Fix broken string data types to numbers
df['Date'] = pd.to_datetime(df['Date'])
df['Revenue'] = pd.to_numeric(df['Revenue'], errors='coerce')

# 3. Fill missing values using median/mode safely
df['Customer_Age'] = df['Customer_Age'].fillna(df['Customer_Age'].median())
df['Revenue'] = df['Revenue'].fillna(df['Revenue'].median())

# Handle missing categories safely
cat_mode = df['Product_Category'].mode()[0] if not df['Product_Category'].mode().empty else 'Unknown'
df['Product_Category'] = df['Product_Category'].fillna(cat_mode)

# 4. Filter unrealistic age outliers (-5 and 110)
df = df[(df['Customer_Age'] >= 0) & (df['Customer_Age'] <= 100)]

# 5. Cap extreme Revenue outliers using Interquartile Range (IQR)
Q1, Q3 = df['Revenue'].quantile(0.25), df['Revenue'].quantile(0.75)
IQR = Q3 - Q1
upper_limit = Q3 + 1.5 * IQR
df['Revenue'] = np.where(df['Revenue'] > upper_limit, upper_limit, df['Revenue'])

print("--- Cleaned Data Stats ---")
print(f"Total Rows Remaining: {len(df)}")
print(f"Remaining Missing Values: {df.isna().sum().sum()}")
print(f"Max Revenue Value (Capped): ${df['Revenue'].max():.2f}\n")

# ==========================================
# STEP 3: VISUALIZATION (Fixed Subplot Indexing)
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Thiranex Project Portfolio: Performance Metrics Dashboard", fontsize=14, weight='bold')

# Plot 1: Total Revenue by Product Category (Assigned to axes[0])
category_sales = df.groupby('Product_Category')['Revenue'].sum()
category_sales.plot(kind='bar', ax=axes[0], color='#2563eb', edgecolor='black', zorder=2)
axes[0].set_title("Total Revenue Generation by Category", weight='bold', pad=10)
axes[0].set_ylabel("Accumulated Value ($)")
axes[0].set_xlabel("Category")
axes[0].tick_params(axis='x', rotation=0)
axes[0].grid(axis='y', linestyle='--', alpha=0.7)

# Plot 2: Distribution of Sales Values (Assigned to axes[1])
axes[1].hist(df['Revenue'], bins=15, color='#059669', edgecolor='black', alpha=0.85, zorder=2)
axes[1].set_title("Density Distribution Profile", weight='bold', pad=10)
axes[1].set_xlabel("Value Ranges ($)")
axes[1].set_ylabel("Frequency Count")
axes[1].grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig("thiranex_final_dashboard.png", dpi=300)
plt.show()
print("📊 Success: Dashboard exported as 'thiranex_final_dashboard.png'")
