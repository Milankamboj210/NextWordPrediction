import numpy as np
import pickle
import os

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

with open("data/hamlet.txt", "r", encoding="utf-8") as file:
    lines = file.readlines()

lines = [line.strip().lower() for line in lines if line.strip()]
# Split the original text into training, validation and testing sets

total_lines = len(lines)

train_end = int(total_lines * 0.70)
validation_end = int(total_lines * 0.85)

train_lines = lines[:train_end]
validation_lines = lines[train_end:validation_end]
test_lines = lines[validation_end:]

# print("\nDataset splitting:")
# print("Training lines:", len(train_lines))
# print("Validation lines:", len(validation_lines))
# print("Testing lines:", len(test_lines))
# print("Total lines:", len(train_lines) + len(validation_lines) + len(test_lines))
# print("Total non-empty lines:", len(lines))
# print("First line:", lines[0])
# print("Last line:", lines[-1])
# Create and fit tokenizer using training data only

tokenizer = Tokenizer(oov_token="<OOV>")

tokenizer.fit_on_texts(train_lines)

total_words = len(tokenizer.word_index) + 1

# for word, index in list(tokenizer.word_index.items())[:20]:
#     print(word, ":", index)
def generate_sequences(lines, tokenizer):

    input_sequences = []

    for line in lines:

        token_list = tokenizer.texts_to_sequences([line])[0]

        for i in range(1, len(token_list)):

            n_gram_sequence = token_list[:i + 1]

            input_sequences.append(n_gram_sequence)

    return input_sequences
# Generate n-gram sequences separately

train_sequences = generate_sequences(train_lines, tokenizer)
validation_sequences = generate_sequences(validation_lines, tokenizer)
test_sequences = generate_sequences(test_lines, tokenizer)

# print("\nGenerated sequences:")
# print("Training sequences:", len(train_sequences))
# print("Validation sequences:", len(validation_sequences))
# print("Testing sequences:", len(test_sequences))

# print("\nFirst 5 training sequences:")
# for sequence in train_sequences[:5]:
#     print(sequence)
# Determine sequence length using training data only

max_sequence_len = max(
    len(sequence) for sequence in train_sequences
)

# print("\nMaximum training sequence length:", max_sequence_len)
# Pad all datasets to the same sequence length

train_sequences = pad_sequences(
    train_sequences,
    maxlen=max_sequence_len,
    padding="pre",
    truncating="pre"
)

validation_sequences = pad_sequences(
    validation_sequences,
    maxlen=max_sequence_len,
    padding="pre",
    truncating="pre"
)

test_sequences = pad_sequences(
    test_sequences,
    maxlen=max_sequence_len,
    padding="pre",
    truncating="pre"
)

# print("\nPadded dataset shapes:")
# print("Training:", train_sequences.shape)
# print("Validation:", validation_sequences.shape)
# print("Testing:", test_sequences.shape)

# print("\nFirst padded training sequence:")
# print(train_sequences[0])
# Separate input features and target words

X_train = train_sequences[:, :-1]
y_train = train_sequences[:, -1]

X_validation = validation_sequences[:, :-1]
y_validation = validation_sequences[:, -1]

X_test = test_sequences[:, :-1]
y_test = test_sequences[:, -1]

# print("\nDataset shapes after separating X and y:")

# print("X_train:", X_train.shape)
# print("y_train:", y_train.shape)

# print("X_validation:", X_validation.shape)
# print("y_validation:", y_validation.shape)

# print("X_test:", X_test.shape)
# print("y_test:", y_test.shape)

# print("\nFirst training input:", X_train[0])
# print("First training target:", y_train[0])
# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

# Save prepared datasets
np.savez_compressed(
    "models/prepared_data_v2.npz",
    X_train=X_train,
    y_train=y_train,
    X_validation=X_validation,
    y_validation=y_validation,
    X_test=X_test,
    y_test=y_test,
    total_words=total_words,
    max_sequence_len=max_sequence_len
)

# Save tokenizer
with open("models/tokenizer_v2.pickle", "wb") as file:
    pickle.dump(tokenizer, file)

print("\nImproved datasets and tokenizer saved successfully!")