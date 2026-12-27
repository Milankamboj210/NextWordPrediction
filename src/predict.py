
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_lstm_v3_accuracy.keras"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_v3.pickle"
WINDOW_SIZE = 5


class NextWordPredictor:

    def __init__(self):
        with open(TOKENIZER_PATH, "rb") as file:
            self.tokenizer = pickle.load(file)

        self.model = tf.keras.models.load_model(MODEL_PATH)

    def predict(self, text, top_k=5):
        text = text.strip().lower()

        if not text:
            raise ValueError("Please enter some text.")

        token_ids = self.tokenizer.texts_to_sequences([text])[0]

        if not token_ids:
            raise ValueError("No recognizable words found in the input.")

        token_ids = token_ids[-WINDOW_SIZE:]

        padded_sequence = pad_sequences(
            [token_ids],
            maxlen=WINDOW_SIZE,
            padding="pre"
        )

        probabilities = self.model.predict(
            padded_sequence,
            verbose=0
        )[0]

        top_indices = np.argsort(probabilities)[-top_k:][::-1]

        predictions = []

        for index in top_indices:
            word = self.tokenizer.index_word.get(int(index))

            if word and word != "<OOV>":
                predictions.append({
                    "word": word,
                    "probability": float(probabilities[index])
                })

        return predictions
