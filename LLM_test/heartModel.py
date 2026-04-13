import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from embedding import D_MODEL

class SelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads  = n_heads
        self.d_head   = d_model // n_heads   # 32 // 4 = 8

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        B, T, C = x.shape                        # batch, seq_len, d_model
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # split into heads → (B, n_heads, T, d_head)
        def split(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        Q, K, V = split(Q), split(K), split(V)

        # scaled dot-product attention
        scale  = math.sqrt(self.d_head)
        scores = (Q @ K.transpose(-2, -1)) / scale   # (B, heads, T, T)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)
        out     = weights @ V                         # (B, heads, T, d_head)

        # merge heads back → (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.W_o(out)


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads)
        self.ln2  = nn.LayerNorm(d_model)
        self.ffn  = FeedForward(d_model)

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)   # attention sub-layer + residual
        x = x + self.ffn(self.ln2(x))           # FFN sub-layer + residual
        return x


# sanity check
block = TransformerBlock(d_model=32, n_heads=4)
dummy = torch.randn(1, 8, 32)   # batch=1, seq=8, d_model=32
print(block(dummy).shape)        # → torch.Size([1, 8, 32])

__all__ = ['SelfAttention', 'FeedForward', 'TransformerBlock']