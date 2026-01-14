from collections import Counter
from utils import preprocess
import csv
import os

WINDOW = 4
os.makedirs("outputs", exist_ok=True)

with open("corpus.txt") as f:
    tokens = preprocess(f.read())

freq = Counter(tokens)
vocab = {word: i for i, word in enumerate(freq)}

# Save vocabulary
with open("outputs/vocab.txt", "w") as f:
    for word, idx in vocab.items():
        f.write(f"{word}\t{idx}\t{freq[word]}\n")

# Generate datasets
cbow_rows = []
skipgram_rows = []

for i, word in enumerate(tokens):
    target = vocab[word]
    context = []

    for j in range(i-WINDOW, i+WINDOW+1):
        if j != i and 0 <= j < len(tokens):
            context.append(vocab[tokens[j]])

    if context:
        cbow_rows.append([context, target])
        for ctx in context:
            skipgram_rows.append([target, ctx])

# Save CBOW
with open("outputs/cbow_dataset.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["context", "target"])
    for row in cbow_rows:
        writer.writerow(row)

# Save Skip-gram
with open("outputs/skipgram_dataset.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["input", "output"])
    writer.writerows(skipgram_rows)

print("Datasets and vocabulary generated.")
