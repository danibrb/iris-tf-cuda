"""
Iris Classification with TensorFlow/Keras
GPU-accelerated via CUDA on WSL2
"""

import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import numpy as np

# --- Verify GPU ---
gpus = tf.config.list_physical_devices('GPU')
print(f"[INFO] GPUs available: {gpus}")

# --- Data Preparation ---
iris = load_iris()
X, y = iris.data, iris.target.reshape(-1, 1)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

encoder = OneHotEncoder(sparse_output=False)
y_encoded = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# --- Model Architecture ---
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
], name="iris_classifier")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# --- Training ---
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.2,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    ],
    verbose=1
)

# --- Evaluation ---
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n[RESULT] Test Accuracy: {acc:.4f} | Test Loss: {loss:.4f}")

# --- Save model to Windows filesystem ---
save_path = "../saved_model/iris_model.keras"
model.save(save_path)
print(f"[INFO] Model saved to: {save_path}")