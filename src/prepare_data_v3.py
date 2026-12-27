import numpy as np
import pickle
import os
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

os.makedirs("models", exist_ok=True)

with open("data/hamlet.txt", "r", encoding="utf-8") as file:
    lines = file.readlines()
lines = [
    line.strip().lower()
    for line in lines
    if line.strip()
]
# print("Total non-empty lines:", len(lines))
train_end = int(len(lines) * 0.70)
validation_end = int(len(lines) * 0.85)

train_lines = lines[:train_end]
validation_lines = lines[train_end:validation_end]
test_lines = lines[validation_end:]

# print("Training lines:", len(train_lines))
# print("Validation lines:", len(validation_lines))
# print("Testing lines:", len(test_lines))

tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(train_lines)

total_words = len(tokenizer.word_index) + 1

# print("Vocabulary size:", total_words)
# print("OOV token ID:", tokenizer.word_index["<OOV>"])

WINDOW_SIZE = 5

def generate_sliding_sequences(lines, tokenizer, window_size):
    X_sequences = []
    y_targets = []

    for line in lines:
        token_ids = tokenizer.texts_to_sequences([line])[0]

        for target_index in range(window_size, len(token_ids)):
            context = token_ids[target_index - window_size:target_index]
            target = token_ids[target_index]

            X_sequences.append(context)
            y_targets.append(target)

    return (
        np.array(X_sequences, dtype=np.int32),
        np.array(y_targets, dtype=np.int32)
    )
X_train, y_train = generate_sliding_sequences(
    train_lines, tokenizer, WINDOW_SIZE
)
X_validation, y_validation = generate_sliding_sequences(
    validation_lines, tokenizer, WINDOW_SIZE
)
X_test, y_test = generate_sliding_sequences(
    test_lines, tokenizer, WINDOW_SIZE
)
# print("Training shapes:", X_train.shape, y_train.shape)
# print("Validation shapes:", X_validation.shape, y_validation.shape)
# print("Testing shapes:", X_test.shape, y_test.shape)
np.savez_compressed(
    "models/prepared_data_v3.npz",
    X_train=X_train,
    y_train=y_train,
    X_validation=X_validation,
    y_validation=y_validation,
    X_test=X_test,
    y_test=y_test,
    total_words=total_words,
    window_size=WINDOW_SIZE
)
with open("models/tokenizer_v3.pickle", "wb") as file:
    pickle.dump(tokenizer, file)

print("V3 dataset and tokenizer saved successfully!")