import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score

data = pd.read_csv("PS_20174392719_1491204439457_log.csv")

print(data.head())
print(data.info())


data = data.dropna()
data = data.drop(
    columns=["nameOrig", "nameDest", "isFlaggedFraud"],
    errors="ignore"
)

data = pd.get_dummies(
    data,
    columns=["type"],
    dtype=int
)

X = data.drop(columns=["isFraud"])
y = data["isFraud"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(),
        tf.keras.metrics.Recall(),
        tf.keras.metrics.AUC()
    ]
)

negative, positive = np.bincount(y_train)

class_weights = {
    0: 1.0,
    1: negative / positive
}

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=2048,
    validation_split=0.2,
    class_weight=class_weights
)

y_probability = model.predict(X_test).ravel()

y_pred = (y_probability >= 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("ROC AUC:", roc_auc_score(y_test, y_probability))

model.save("fraud_detection_model.keras")

joblib.dump(scaler, "fraud_scaler.pkl")

joblib.dump(X.columns.tolist(), "fraud_features.pkl")

print("Fraud detection model saved successfully")
