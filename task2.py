# task2_student_success.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Sample student profile data (replace with pd.read_csv("students.csv")) ---
np.random.seed(0)
n = 300
df = pd.DataFrame({
    "study_hours":    np.random.uniform(1, 10, n),
    "attendance":     np.random.uniform(40, 100, n),
    "prev_score":     np.random.uniform(35, 95, n),
    "sleep_hours":    np.random.uniform(4, 9, n),
})
# Synthetic "success" label (1 = success, 0 = fail)
score = (0.4*df.study_hours + 0.05*df.attendance + 0.04*df.prev_score
         + 0.2*df.sleep_hours + np.random.normal(0, 1, n))
df["success"] = (score > score.mean()).astype(int)

print(df.head(), "\n")
print("Class balance:\n", df["success"].value_counts(), "\n")

# --- Train/test split ---
df = df.sample(frac=1, random_state=1).reset_index(drop=True)
split = int(0.8 * len(df))
features = ["study_hours", "attendance", "prev_score", "sleep_hours"]

X = df[features].values
y = df["success"].values

# Normalize
X = (X - X.mean(axis=0)) / X.std(axis=0)
X = np.hstack([np.ones((len(X), 1)), X])   # bias

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# --- Logistic regression (gradient descent) ---
def sigmoid(z): return 1 / (1 + np.exp(-z))

w = np.zeros(X_train.shape[1])
lr, epochs = 0.1, 2000
losses = []
for i in range(epochs):
    p = sigmoid(X_train @ w)
    grad = X_train.T @ (p - y_train) / len(y_train)
    w -= lr * grad
    loss = -np.mean(y_train*np.log(p+1e-9) + (1-y_train)*np.log(1-p+1e-9))
    losses.append(loss)

# --- Evaluate ---
pred = (sigmoid(X_test @ w) >= 0.5).astype(int)
acc = (pred == y_test).mean()
print(f"Test Accuracy: {acc*100:.2f}%")

# Confusion matrix
tp = int(((pred==1)&(y_test==1)).sum())
tn = int(((pred==0)&(y_test==0)).sum())
fp = int(((pred==1)&(y_test==0)).sum())
fn = int(((pred==0)&(y_test==1)).sum())
print(f"TP={tp}  TN={tn}  FP={fp}  FN={fn}")

# --- Plots ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(losses, color="purple")
axes[0].set_title("Training Loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")

importance = pd.Series(w[1:], index=features).sort_values()
importance.plot(kind="barh", ax=axes[1], color="teal", edgecolor="black")
axes[1].set_title("Feature Influence on Success")
axes[1].axvline(0, color="black", lw=0.8)

plt.tight_layout()
plt.show()
