import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# STEP 1: GENERATE REALISTIC STOCK PRICE DATA
# ==========================================
np.random.seed(42)
n_days = 252 # Typical number of trading days in a single year

# Generate simulated stock returns using Geometric Brownian Motion (GBM)
initial_price = 150.0
mu = 0.15      # 15% annualized expected return
sigma = 0.25   # 25% annualized volatility
dt = 1 / 252

daily_returns = np.random.normal(mu * dt, sigma * np.sqrt(dt), n_days)
price_path = initial_price * np.exp(np.cumsum(daily_returns))

# Combine into a clean business-day timeline DataFrame
date_range = pd.date_range(start='2025-01-01', periods=n_days, freq='B')
df = pd.DataFrame({
    'Date': date_range,
    'Close_Price': price_path
})
df.set_index('Date', inplace=True)

# ==========================================
# STEP 2: TECHNICAL ALGORITHMIC TRADING STRATEGY
# ==========================================
# Compute 20-day Short-Term and 50-day Long-Term Simple Moving Averages (SMA)
df['SMA_20'] = df['Close_Price'].rolling(window=20).mean()
df['SMA_50'] = df['Close_Price'].rolling(window=50).mean()

# Drop rows with NaN values resulting from moving average windows
df.dropna(inplace=True)

# Generate buy/sell trade execution signals (1 = Buy/Hold, 0 = Cash/Sell)
# Signal activates when the short-term trend line crosses above the long-term trend line
df['Signal'] = np.where(df['SMA_20'] > df['SMA_50'], 1, 0)
df['Position_Changes'] = df['Signal'].diff()

# ==========================================
# STEP 3: BACKTESTING & PORTFOLIO METRICS
# ==========================================
# Calculate daily asset price percentage changes
df['Market_Returns'] = df['Close_Price'].pct_change()

# Shift strategy signal by 1 day to prevent forward-looking data leakage bias
df['Strategy_Returns'] = df['Market_Returns'] * df['Signal'].shift(1)

# Calculate cumulative performance yields over time
cumulative_market = (1 + df['Market_Returns'].dropna()).cumprod() - 1
cumulative_strategy = (1 + df['Strategy_Returns'].dropna()).cumprod() - 1

# Extract structural final profit margin evaluations
final_market_growth = cumulative_market.iloc[-1] * 100
final_strategy_growth = cumulative_strategy.iloc[-1] * 100

print("--- Portfolio Return Metrics ---")
print(f"Total Market Hold Strategy Yield: {final_market_growth:.2f}%")
print(f"Algorithmic Trend-Following Yield: {final_strategy_growth:.2f}%")
print(f"Outperformance Alpha Generated: {(final_strategy_growth - final_market_growth):.2f}%\n")

# ==========================================
# STEP 4: PORTFOLIO DASHBOARD (MATPLOTLIB ONLY)
# ==========================================
fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
fig.suptitle("Applied Quantitative Finance: Portfolio Backtesting Terminal", fontsize=14, weight='bold')

# Plot 1: Technical Indicators and Execution Triggers
axes[0].plot(df.index, df['Close_Price'], label='Asset Close Price ($)', color='#64748b', alpha=0.5)
axes[0].plot(df.index, df['SMA_20'], label='20-Day Fast SMA', color='#2563eb', linewidth=1.5)
axes[0].plot(df.index, df['SMA_50'], label='50-Day Slow SMA', color='#dc2626', linewidth=1.5)

# Superimpose execution markers onto chart timeline
buy_markers = df[df['Position_Changes'] == 1]
sell_markers = df[df['Position_Changes'] == -1]
axes[0].scatter(buy_markers.index, buy_markers['Close_Price'], marker='^', color='#059669', s=100, label='Buy/Long Trigger', zorder=5)
axes[0].scatter(sell_markers.index, sell_markers['Close_Price'], marker='v', color='#b91c1c', s=100, label='Sell/Cash Trigger', zorder=5)

axes[0].set_title("Asset Trajectory & Technical Trend Boundary Inflections", weight='bold', pad=10)
axes[0].set_ylabel("Price Metrics ($)")
axes[0].legend(loc='upper left')
axes[0].grid(True, linestyle='--', alpha=0.5)

# Plot 2: Cumulative Portfolio Performance Curves
axes[1].plot(cumulative_market.index, cumulative_market * 100, label='Passive Market Benchmark', color='#cbd5e1', linewidth=2)
axes[1].plot(cumulative_strategy.index, cumulative_strategy * 100, label='Algorithmic Trading Account', color='#059669', linewidth=2.5)

axes[1].set_title("Growth of Capital Comparison Profile", weight='bold', pad=10)
axes[1].set_ylabel("Cumulative Value Gains (%)")
axes[1].set_xlabel("Timeline")
axes[1].legend(loc='upper left')
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("quantitative_finance_dashboard.png", dpi=300)
plt.show()
print("📊 Success: Quantitative dashboard exported as 'quantitative_finance_dashboard.png'")
