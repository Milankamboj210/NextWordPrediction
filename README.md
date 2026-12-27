# NextWordPrediction

An educational Natural Language Processing project implementing next-word prediction using Long Short-Term Memory (LSTM) networks.

Built with Python, TensorFlow/Keras and Streamlit, this project explores text preprocessing, tokenization, sequence generation, neural network training, model evaluation and deployment.

## Project Overview

The model is trained on the text of Shakespeare's *Hamlet*.

Given a sequence of words, it generates a ranked list of possible next-word suggestions using a trained LSTM model.

The project includes three iterations of preprocessing and model experimentation, with the final application using the V3 model.

## Technology Stack

- Python 3.11
- TensorFlow / Keras
- NumPy
- Pandas
- Streamlit
- LSTM Neural Networks

## Model Architecture

The final V3 model uses the following architecture:

| Layer | Configuration |
|---|---|
| Input | 5 tokens |
| Embedding | 100 dimensions |
| LSTM | 150 units |
| Dropout | 0.2 |
| LSTM | 100 units |
| Dense | Vocabulary size (3,804) |
| Activation | Softmax |

- Loss function: Sparse Categorical Crossentropy
- Optimizer: Adam
- Total parameters: 1,015,604

## Project Structure

```text
NextWordPrediction/
├── data/
│   └── hamlet.txt
├── models/
│   ├── best_lstm_v3_accuracy.keras
│   └── tokenizer_v3.pickle
├── src/
│   ├── app.py
│   ├── predict.py
│   ├── prepare_data.py
│   ├── prepare_data_v2.py
│   ├── prepare_data_v3.py
│   ├── train_lstm.py
│   ├── train_lstm_v2.py
│   ├── train_lstm_v3.py
│   ├── evaluate_baseline.py
│   ├── evaluate_v3.py
│   ├── verify_data.py
│   └── verify_data_v3.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Milankamboj210/NextWordPrediction.git
cd NextWordPrediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run src/app.py
```

Enter a text sequence, select the number of suggestions and generate next-word predictions.

## Evaluation

The final V3 model achieved approximately **3.70% validation accuracy** using the accuracy-selected checkpoint.

The experiments also explored different preprocessing strategies, including progressively growing input sequences and fixed-size sliding windows.

## Limitations

This project has significant limitations:

- The model was trained on a relatively small and domain-specific text corpus.
- Shakespearean language limits its usefulness for modern English text.
- Prediction accuracy remains low.
- The model's predictions are biased toward a limited set of frequently occurring words.

The application is an educational demonstration of LSTM-based language modelling and is not intended for production use.

## Future Improvements

- Experiment with larger and more diverse text datasets.
- Explore improved language modelling architectures.
- Implement Transformer-based next-word prediction.

## Author

**Milan Kamboj**

GitHub: [Milankamboj210](https://github.com/Milankamboj210)