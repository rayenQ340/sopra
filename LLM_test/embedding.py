import torch
import torch.nn as nn
from tokenizer import vocab_size, encode

# hyper-parameters for our tiny model
VOCAB_SIZE = vocab_size   # from step 1, ~300
D_MODEL    = 32           # each word gets a 32-dim vector
SEQ_LEN    = 16           # we'll process 16 words at a time

class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)

    def forward(self, token_ids):
        # token_ids : (batch, seq_len)  — integers
        # returns   : (batch, seq_len, d_model) — floats
        return self.embed(token_ids)

# quick sanity check
emb = EmbeddingLayer(VOCAB_SIZE, D_MODEL)
sample_ids = torch.tensor([encode("JSON is a lightweight format")])
out = emb(sample_ids)
print(out.shape)   # → torch.Size([1, 5, 32])

__all__ = ['EmbeddingLayer', 'VOCAB_SIZE', 'D_MODEL', 'SEQ_LEN']