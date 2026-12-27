
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

with open("data/hamlet.txt", "r", encoding="utf-8") as file:
    text = file.read().lower()

tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1

print("Total unique words:", len(tokenizer.word_index))
print("Total words including reserved index:", total_words)
print("First 20 word mappings:")

for word, index in list(tokenizer.word_index.items())[:20]:
    print(word, ":", index)

input_sequences = []

for line in text.split("\n"):
    token_list = tokenizer.texts_to_sequences([line])[0]

    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

# print("\nTotal input sequences:", len(input_sequences))
# print("\nFirst 10 sequences:")

for sequence in input_sequences[:10]:
    print(sequence)

max_sequence_len = max(len(sequence) for sequence in input_sequences)

input_sequences = np.array(
    pad_sequences(
        input_sequences,
        maxlen=max_sequence_len,
        padding="pre"
    )
)

# print("\nMaximum sequence length:", max_sequence_len)
# print("Padded dataset shape:", input_sequences.shape)
# print("\nFirst 5 padded sequences:")

for sequence in input_sequences[:5]:
    print(sequence)

X = input_sequences[:, :-1]
y = input_sequences[:, -1]

# print("\nInput shape (X):", X.shape)
# print("Target shape (y):", y.shape)

# print("\nFirst input sequence:", X[0])
# print("First target word ID:", y[0])
y = to_categorical(y, num_classes=total_words)

# print("\nOne-hot encoded target shape:", y.shape)
# print("First target vector shape:", y[0].shape)
import pickle
import os

os.makedirs("models", exist_ok=True)

np.savez_compressed(
    "models/prepared_data.npz",
    X=X,
    y=y,
    total_words=total_words,
    max_sequence_len=max_sequence_len
)

with open("models/tokenizer.pickle", "wb") as file:
    pickle.dump(tokenizer, file)

print("\nPrepared data and tokenizer saved successfully!")
