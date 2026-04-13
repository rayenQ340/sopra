import torch
import torch.nn as nn
import torch.nn.functional as F

from heartModel import TransformerBlock
from embedding import VOCAB_SIZE

class TinyLM(nn.Module):
    def __init__(self, vocab_size, d_model=32, n_heads=4, n_layers=2, seq_len=16):
        super().__init__()
        self.seq_len = seq_len

        # step 2 — embedding
        self.embed = nn.Embedding(vocab_size, d_model)

        # step 3 — transformer blocks (we stack 2)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads) for _ in range(n_layers)
        ])
        self.ln_final = nn.LayerNorm(d_model)

        # step 4 — LM head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # tie embedding weights to LM head (saves params, common trick)
        self.lm_head.weight = self.embed.weight

    def forward(self, token_ids, targets=None):
        # token_ids: (B, T)
        x = self.embed(token_ids)                   # (B, T, d_model)

        # causal mask — each token can only see positions before it
        T = token_ids.size(1)
        mask = torch.tril(torch.ones(T, T, device=token_ids.device))

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_final(x)
        logits = self.lm_head(x)                    # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # flatten for cross-entropy: (B*T, vocab_size) vs (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, token_ids, max_new=20, temperature=1.0):
        for _ in range(max_new):
            # trim to seq_len context window
            ctx = token_ids[:, -self.seq_len:]
            logits, _ = self(ctx)
            # take logits at the last position only
            next_logits = logits[:, -1, :] / temperature
            probs  = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            token_ids = torch.cat([token_ids, next_id], dim=1)
        return token_ids


# instantiate and count parameters
model = TinyLM(vocab_size=VOCAB_SIZE)
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total:,}")   # → ~29 000

__all__ = ['TinyLM', 'VOCAB_SIZE', 'encode', 'decode']