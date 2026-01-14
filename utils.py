import re
import numpy as np

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text.split()

def one_hot(index, size):
    vec = np.zeros(size)
    vec[index] = 1
    return vec
