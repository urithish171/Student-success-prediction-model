import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

# ==========================================
# STEP 1: CREATE SYNTHETIC CLASSIFICATION DATA
# ==========================================
np.random.seed(42)
n_samples = 500

# Generating features: Age, Annual Income ($), and Credit Score
age = np.random.randint(18, 70, size=n_samples)
income = np.random.normal(55000, 15000, size=n_samples)
credit_score = np.random.randint(300, 850, size=n_samples)

# Creating a binary target (1 = Approved for Loan, 0 = Denied) based on an underlying rule + noise
loan_granted = (0.3 * (income / 10000) + 0.5 * (credit_score / 100) - 0.1 * (age / 10) > 3.5).astype(int)

# Combine into a clean DataFrame
df = pd.DataFrame({
    'Age': age,
    'Annual_Income': income,
    'Credit_Score': credit_score,
    'Loan_Approved': loan_granted
})

# Separate features (X) and target label (y)
X = df[['Age', 'Annual_Income', 'Credit_Score']]
y = df['Loan_Approved']

# ==========================================
# STEP 2: TRAIN-TEST SPLIT & MODEL TRAINING
# ==========================================
# Split the dataset: 80% Training data, 20% Testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Instantiate and fit a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Generate predictions and raw probability scores
y_pred = model.predict(X_test)
y_probs = model.predict_proba(X_test)[:, 1]

# ==========================================
# STEP 3: PERFORMANCE EVALUATION METRICS
# ==========================================
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

print("--- Model Accuracy Metrics ---")
print(f"Overall Test Set Accuracy: {accuracy * 100:.2f}%")
print(f"ROC Area Under Curve (AUC): {roc_auc:.4f}\n")
print("--- Detailed Classification Report ---")
print(classification_report(y_test, y_pred))

# ==========================================
# STEP 4: VISUALIZATION (MATPLOTLIB ONLY)
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Supervised Learning Evaluation Dashboard", fontsize=14, weight='bold')

# Plot 1: Custom-Coded Confusion Matrix (No Seaborn)
axes[0].imshow(cm, cmap='Blues', interpolation='nearest')
axes[0].set_title("Model Confusion Matrix", weight='bold', pad=10)
axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])
axes[0].set_xticklabels(['Predicted Denied', 'Predicted Approved'])
axes[0].set_yticklabels(['Actual Denied', 'Actual Approved'])
axes[0].set_ylabel('Ground Truth Label')
axes[0].set_xlabel('Model Output Label')

# Annotate numbers onto the confusion matrix squares manually
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, str(cm[i, j]), ha="center", va="center", 
                     color="white" if cm[i, j] > (cm.max() / 2) else "black", weight='bold', fontsize=12)

# Plot 2: Receiver Operating Characteristic (ROC) Curve
axes[1].plot(fpr, tpr, color='#059669', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
axes[1].plot([0, 1], [0, 1], color='#cbd5e1', lw=2, linestyle='--', label='Baseline Guess')
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel('False Positive Rate (FPR)')
axes[1].set_ylabel('True Positive Rate (TPR)')
axes[1].set_title('Receiver Operating Characteristic (ROC)', weight='bold', pad=10)
axes[1].legend(loc="lower right")
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("predictive_model_dashboard.png", dpi=300)
plt.show()
print("📊 Success: Performance metrics saved as 'predictive_model_dashboard.png'")
