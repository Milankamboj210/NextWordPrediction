import numpy as np
import tensorflow as tf
from collections import Counter
data = np.load("models/prepared_data_v3.npz")

X_validation = data["X_validation"]
y_validation = data["y_validation"]
model = tf.keras.models.load_model(
    "models/best_lstm_v3_accuracy.keras"
)

loss, accuracy = model.evaluate(
    X_validation,
    y_validation,
    verbose=1
)

# print("Validation Loss:", loss)
# print("Validation Accuracy:", accuracy * 100)
y_train = data["y_train"]
predictions = model.predict(X_validation)

predicted_words = np.argmax(predictions, axis=1)

print("Unique predicted words:", len(np.unique(predicted_words)))
print("Prediction distribution:", Counter(predicted_words).most_common(10))
top_5_predictions = np.argsort(predictions, axis=1)[:, -5:]

top_5_correct = np.any(
    top_5_predictions == y_validation.reshape(-1, 1),
    axis=1
)

top_5_accuracy = np.mean(top_5_correct)

print("Top-5 Accuracy:", top_5_accuracy * 100)
majority_word = Counter(y_train).most_common(1)[0][0]

majority_correct = np.sum(y_validation == majority_word)

print("Majority baseline:", majority_correct / len(y_validation) * 100)