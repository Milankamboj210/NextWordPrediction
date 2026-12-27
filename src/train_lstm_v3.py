import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

data = np.load("models/prepared_data_v3.npz")
X_train = data["X_train"]
y_train = data["y_train"]

X_validation = data["X_validation"]
y_validation = data["y_validation"]

total_words = int(data["total_words"])
window_size = int(data["window_size"])

# print("Training data:", X_train.shape)
# print("Validation data:", X_validation.shape)
# print("Vocabulary size:", total_words)
model = Sequential()
model.add(Input(shape=(window_size,)))
model.add(Embedding(total_words, 100))
model.add(LSTM(150, return_sequences=True))
model.add(Dropout(0.2))
model.add(LSTM(100))
model.add(Dense(total_words, activation="softmax"))
model.summary()
model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
)
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)
loss_checkpoint = ModelCheckpoint(
    "models/best_lstm_v3.keras",
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)
accuracy_checkpoint = ModelCheckpoint(
    "models/best_lstm_v3_accuracy.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)
callbacks = [
    early_stopping,
    loss_checkpoint,
    accuracy_checkpoint
]
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    validation_data=(X_validation, y_validation),
    callbacks=callbacks,
    batch_size=32,
    verbose=1
)