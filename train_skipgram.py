import csv
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD
from utils import one_hot

EMBED_DIM = 10
EPOCHS = 100
LR = 0.05

vocab = {}
with open("outputs/vocab.txt") as f:
    for line in f:
        word, idx, _ = line.strip().split("\t")
        vocab[word] = int(idx)

vocab_size = len(vocab)

X, y = [], []

with open("outputs/skipgram_dataset.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        X.append(one_hot(int(row["input"]), vocab_size))
        y.append(one_hot(int(row["output"]), vocab_size))

X, y = np.array(X), np.array(y)

model = Sequential([
    Dense(EMBED_DIM, input_shape=(vocab_size,), activation="linear"),
    Dense(vocab_size, activation="softmax")
])

model.compile(
    optimizer=SGD(learning_rate=LR),
    loss="categorical_crossentropy"
)

history = model.fit(X, y, epochs=EPOCHS, verbose=0)

np.savetxt("outputs/loss_skipgram.txt", history.history["loss"])
np.savetxt("outputs/embeddings_skipgram.csv", model.layers[0].get_weights()[0], delimiter=",")

print("Skip-gram training completed.")
