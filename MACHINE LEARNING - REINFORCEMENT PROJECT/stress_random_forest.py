# ============================================
#  📌 Student Stress Level – Random Forest Model
# ============================================

#  Import Required Libraries
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

#  Load Dataset
#  Make sure StressLevelDataset.csv is in the same folder as this script,
#  or change the path accordingly.
df = pd.read_csv("data/StressLevelDataset.csv")

#  Define features (X) and target (y)
X = df.drop("stress_level", axis=1)
y = df["stress_level"]

#  Train–Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =============================
# 🔢 Scale the numeric features
# =============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =============================
# 🌲 Train Random Forest with Hyperparameter Tuning
# =============================

# Define parameter grid for Random Forest
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 5, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}

rf = RandomForestClassifier(random_state=42)

# Apply GridSearchCV
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    scoring='accuracy',
    verbose=1,
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)

# Best parameters and accuracy
print("\n✅ Best Parameters Found:", grid_search.best_params_)
print(f"✅ Best Cross-Validation Accuracy: {grid_search.best_score_:.2f}")

# Evaluate on test set using best model
best_rf = grid_search.best_estimator_
y_pred = best_rf.predict(X_test_scaled)

# =============================
# 📊 Evaluate Performance
# =============================
acc = accuracy_score(y_test, y_pred)
print(f"\n🚀 Final Random Forest Test Accuracy: {acc:.2f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix: Random Forest (Tuned)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()

# -----------------------------
# 💾 Save Model
# -----------------------------
# Save the best Random Forest model + scaler together if you want
joblib.dump(best_rf, 'model/random_forest_stress_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')

print("\n✅ Model saved to 'model/random_forest_stress_model.pkl'")
print("✅ Scaler saved to 'model/scaler.pkl'")
