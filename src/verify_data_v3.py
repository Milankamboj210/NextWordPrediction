import numpy as np
data = np.load("models/prepared_data_v3.npz")
print("Training input:", data["X_train"].shape)
print("Training target:", data["y_train"].shape)
print("Window size:", data["window_size"])
print("First input:", data["X_train"][0])
print("First target:", data["y_train"][0])
