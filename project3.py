import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# STEP 1: GENERATE DATASET FOR ANALYSIS
# ==========================================
np.random.seed(42)
n_records = 200

# Generating variables: Advertising Spend, Foot Traffic, and Total Sales revenue
ad_spend = np.random.uniform(500, 5000, size=n_records)
foot_traffic = 200 + (ad_spend * 0.15) + np.random.normal(0, 50, size=n_records)
sales = 1000 + (foot_traffic * 3.5) + (ad_spend * 0.5) + np.random.normal(0, 200, size=n_records)
store_type = np.random.choice(['Flagship', 'Boutique', 'Outlet'], size=n_records)

# Combine into a structured DataFrame
df = pd.DataFrame({
    'Ad_Spend_USD': ad_spend,
    'Foot_Traffic': foot_traffic,
    'Total_Sales_USD': sales,
    'Store_Type': store_type
})

# ==========================================
# STEP 2: STATISTICAL SUMMARIES & METRICS
# ==========================================
print("--- 1. Descriptive Statistical Summary ---")
print(df.describe().round(2))
print("\n")

print("--- 2. Correlation Matrix Analysis ---")
# Select only numerical columns for matrix correlation calculations
numerical_df = df[['Ad_Spend_USD', 'Foot_Traffic', 'Total_Sales_USD']]
corr_matrix = numerical_df.corr()
print(corr_matrix.round(4))
print("\n")

print("--- 3. Performance Aggregation by Category ---")
category_summary = df.groupby('Store_Type')['Total_Sales_USD'].agg(['mean', 'sum', 'count']).round(2)
print(category_summary)
print("\n")

# ==========================================
# STEP 3: ANALYTICS VISUALIZATION (MATPLOTLIB)
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Retail Operations Exploratory Data Analysis (EDA) Dashboard", fontsize=14, weight='bold')

# Plot 1: Trend Identification (Scatter Plot: Ad Spend vs Sales)
axes[0].scatter(df['Ad_Spend_USD'], df['Total_Sales_USD'], color='#2563eb', alpha=0.7, edgecolors='none')
axes[0].set_title("Marketing Efficiency Analysis", weight='bold', pad=10)
axes[0].set_xlabel("Advertising Spend ($)")
axes[0].set_ylabel("Total Sales revenue ($)")
axes[0].grid(True, linestyle='--', alpha=0.5)

# Plot 2: Relationship Evaluation (Scatter Plot: Foot Traffic vs Sales)
axes[1].scatter(df['Foot_Traffic'], df['Total_Sales_USD'], color='#059669', alpha=0.7, edgecolors='none')
axes[1].set_title("Customer Volume Impact on Revenue", weight='bold', pad=10)
axes[1].set_xlabel("Store Foot Traffic (Visitor Count)")
axes[1].set_ylabel("Total Sales revenue ($)")
axes[1].grid(True, linestyle='--', alpha=0.5)

# Plot 3: Categorical Performance Breakdown (Bar Chart by Store Type)
store_sales = df.groupby('Store_Type')['Total_Sales_USD'].mean()
store_sales.plot(kind='bar', ax=axes[2], color=['#f59e0b', '#dc2626', '#7c3aed'], edgecolor='black', zorder=2)
axes[2].set_title("Average Performance Matrix by Store Class", weight='bold', pad=10)
axes[2].set_xlabel("Store Type Classification")
axes[2].set_ylabel("Mean Sales Value ($)")
axes[2].tick_params(axis='x', rotation=0)
axes[2].grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("eda_insights_dashboard.png", dpi=300)
plt.show()
print("📊 Success: EDA dashboard layout exported as 'eda_insights_dashboard.png'")
