import numpy as np
from collections import Counter
import pickle

with open("models/tokenizer_v2.pickle", "rb") as file:
    tokenizer = pickle.load(file)
# Load prepared datasets
data = np.load("models/prepared_data_v2.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_validation = data["X_validation"]
y_validation = data["y_validation"]

# Count target word frequencies in training data
word_counts = Counter(y_train)

# Find the most frequent target word
most_common_word, frequency = word_counts.most_common(1)[0]

# Calculate baseline validation accuracy
baseline_correct = np.sum(y_validation == most_common_word)

baseline_accuracy = baseline_correct / len(y_validation)

# print("BASELINE EVALUATION")
# print("-------------------")

# print("Most frequent target ID:", most_common_word)
# print("Training occurrences:", frequency)

# print(
#     "Baseline validation accuracy:",
#     round(baseline_accuracy * 100, 2), "%"
# )

# Display ten most frequent target words
# print("\nTop 10 target word IDs:")

# for word_id, count in word_counts.most_common(10):
#     print(f"Word ID: {word_id}, Frequency: {count}")
from tensorflow.keras.models import load_model

checkpoint_paths = {
    "Loss-selected": "models/best_lstm_v2.keras",
    "Accuracy-selected": "models/best_lstm_v2_accuracy.keras"
}

print("\nCHECKPOINT COMPARISON")
print("---------------------")

model = load_model("models/best_lstm_v2_accuracy.keras")

loss, accuracy = model.evaluate(
    X_validation,
    y_validation,
    verbose=0
)

predictions = model.predict(X_validation, verbose=0)
predicted_words = np.argmax(predictions, axis=1)
print("\nPREDICTION DIFFERENCE ANALYSIS")
print("--------------------------------")

sample_pairs = [
    (100, 1000),
    (500, 2000),
    (1000, 3000)
]

for first, second in sample_pairs:
    first_probs = predictions[first]
    second_probs = predictions[second]

    total_variation = 0.5 * np.sum(
        np.abs(first_probs - second_probs)
    )

    first_top5 = set(np.argsort(first_probs)[-5:])
    second_top5 = set(np.argsort(second_probs)[-5:])

    overlap = len(first_top5.intersection(second_top5))

    print(f"\nSamples {first + 1} and {second + 1}")
    print("Total variation distance:",
          round(float(total_variation), 4))
    print("Top-5 prediction overlap:", overlap, "/ 5")
top_5_predictions = np.argsort(
    predictions, axis=1
)[:, -5:]

top_5_correct = np.any(
    top_5_predictions == y_validation[:, np.newaxis],
    axis=1
)

top_5_accuracy = np.mean(top_5_correct)

print("\nTOP-5 EVALUATION")
print("----------------")
print("Top-1 accuracy:",
      round(np.mean(predicted_words == y_validation) * 100, 2), "%")

print("Top-5 accuracy:",
      round(top_5_accuracy * 100, 2), "%")