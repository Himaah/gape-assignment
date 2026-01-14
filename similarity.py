import numpy as np

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

vocab = []
with open("outputs/vocab.txt") as f:
    for line in f:
        vocab.append(line.split("\t")[0])

emb = np.loadtxt("outputs/embeddings_cbow.csv", delimiter=",")

queries = ["data", "space", "telescope", "radiation", "measurements"]

with open("outputs/similarity_results.txt", "w") as f:
    for q in queries:
        if q in vocab:
            idx = vocab.index(q)
            sims = [(vocab[i], cosine(emb[idx], emb[i])) for i in range(len(vocab))]
            sims = sorted(sims, key=lambda x: x[1], reverse=True)[1:6]
            f.write(f"\nQuery: {q}\n")
            for w, s in sims:
                f.write(f"{w}: {s:.4f}\n")

print("Similarity results saved.")
