
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, classification_report

# 1. Load dataset
df = pd.read_csv("novagen_dataset.csv")

# 2. Separate features and target
X = df.drop("Target", axis=1)
y = df["Target"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Train Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)

model.fit(X_train, y_train)

# 5. Evaluate model
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 6. Save model and feature names
joblib.dump(
    {
        "model": model,
        "feature_names": list(X.columns)
    },
    "model.pkl"
)

print("\nModel saved successfully as model.pkl")
