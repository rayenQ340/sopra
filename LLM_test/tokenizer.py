import re
from collections import Counter

# --- load your corpus ---
with open("json_article.txt", "r", encoding="utf-8") as f:
    text = f.read()

# simple word tokenizer: keep words and basic punctuation as tokens
def split_words(text):
    return re.findall(r"\w+|[.,!?;:]", text)

words = split_words(text)

# --- build vocabulary ---
counts = Counter(words)
# keep only words that appear at least 2 times (reduces noise)
vocab_words = [w for w, c in counts.most_common() if c >= 1]

# special tokens first
specials = ["<PAD>", "<UNK>", "<EOS>"]
vocab = specials + sorted(vocab_words)

word2id = {w: i for i, w in enumerate(vocab)}
id2word = {i: w for w, i in word2id.items()}
vocab_size = len(vocab)

# --- encode / decode ---
def encode(text):
    tokens = split_words(text.lower())
    return [word2id.get(t, word2id["<UNK>"]) for t in tokens]

def decode(ids):
    return " ".join(id2word.get(i, "<UNK>") for i in ids)

print(f"Vocab size: {vocab_size}")
print(f"Sample encode: {encode('JSON is a lightweight format')}")

__all__ = ['vocab_size', 'encode', 'decode']