import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

# ---- SETTINGS ----
DATASET_DIR = "dataset"
SIGNS = ['A', 'B', 'C', 'D', 'E',
         'F', 'G', 'H', 'I', 'J']
# ------------------

# Load all data
X = []
y = []

print("Loading dataset...")
for sign in SIGNS:
    path = os.path.join(DATASET_DIR, f"{sign}.npy")
    if os.path.exists(path):
        data = np.load(path)
        X.extend(data)
        y.extend([sign] * len(data))
        print(f"  ✅ Loaded {len(data)} samples for '{sign}'")
    else:
        print(f"  ❌ No data found for '{sign}'")

X = np.array(X)
y = np.array(y)
print(f"\nTotal samples loaded: {len(X)}")

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# Train Random Forest model
print("\nTraining model... please wait...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# Check accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%")

# Detailed report
print("\nDetailed Report:")
print(classification_report(y_test, y_pred))

# Save the model
os.makedirs("model", exist_ok=True)
with open("model/sign_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save the labels
with open("model/labels.pkl", "wb") as f:
    pickle.dump(SIGNS, f)

print("✅ Model saved to model/sign_model.pkl")
print("✅ Labels saved to model/labels.pkl")
print("\n🎉 Training complete! Ready for real-time prediction.")