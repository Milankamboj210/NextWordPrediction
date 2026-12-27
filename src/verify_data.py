import numpy as np
import pickle

# Load prepared datasets
data = np.load("models/prepared_data_v2.npz")

# Load tokenizer
with open("models/tokenizer_v2.pickle", "rb") as file:
    tokenizer = pickle.load(file)

print("Dataset verification:")
print("X_train:", data["X_train"].shape)
print("y_train:", data["y_train"].shape)
print("X_validation:", data["X_validation"].shape)
print("y_validation:", data["y_validation"].shape)
print("X_test:", data["X_test"].shape)
print("y_test:", data["y_test"].shape)

print("\nVocabulary size:", int(data["total_words"]))
print("Maximum sequence length:", int(data["max_sequence_len"]))
print("Tokenizer vocabulary:", len(tokenizer.word_index))