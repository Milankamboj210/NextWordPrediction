import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.layers import Input
from tensorflow.keras.callbacks import EarlyStopping
import pickle

data = np.load("models/prepared_data.npz")

X = data["X"]
y = data["y"]

total_words = int(data["total_words"])
max_sequence_len = int(data["max_sequence_len"])

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Vocabulary size:", total_words)
print("Maximum sequence length:", max_sequence_len)

model = Sequential()
model.add(Input(shape=(max_sequence_len - 1,)))
model.add(Embedding(total_words, 100))
model.add(LSTM(150, return_sequences=True))
model.add(Dropout(0.2))
model.add(LSTM(100))
model.add(Dense(total_words, activation="softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X,
    y,
    epochs=50,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

model.save("models/next_word_lstm.keras")

print("LSTM model saved successfully!")
with open("models/training_history.pkl", "wb") as file:
    pickle.dump(history.history, file)

print("Training history saved successfully!")