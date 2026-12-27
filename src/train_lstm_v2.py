import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

data = np.load("models/prepared_data_v2.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_validation = data["X_validation"]
y_validation = data["y_validation"]

X_test = data["X_test"]
y_test = data["y_test"]

total_words = int(data["total_words"])
max_sequence_len = int(data["max_sequence_len"])

model = Sequential()

model.add(Input(shape=(max_sequence_len - 1,)))

model.add(Embedding(total_words, 100))

model.add(LSTM(150, return_sequences=True))

model.add(Dropout(0.2))

model.add(LSTM(100))

model.add(Dense(total_words, activation="softmax"))

# model.summary()
model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

model_checkpoint = ModelCheckpoint(
    "models/best_lstm_v2.keras",
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)
accuracy_checkpoint = ModelCheckpoint(
    "models/best_lstm_v2_accuracy.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=64,
    validation_data=(X_validation, y_validation),
   callbacks=[
    early_stopping,
    model_checkpoint,
    accuracy_checkpoint
],
    verbose=1
)
# print("Training:", X_train.shape, y_train.shape)
# print("Validation:", X_validation.shape, y_validation.shape)
# print("Testing:", X_test.shape, y_test.shape)
# print("Vocabulary size:", total_words)
# print("Maximum sequence length:", max_sequence_len)