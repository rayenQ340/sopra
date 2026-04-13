import math

# ── Sampling strategies ───────────────────────────────────────────────────────

@torch.no_grad()
def greedy(seed, max_new=20):
    """Always picks the single most probable next word. Deterministic."""
    model.eval()
    ids = torch.tensor([encode(seed)], dtype=torch.long).to(device)
    for _ in range(max_new):
        ctx          = ids[:, -SEQ_LEN:]
        logits, _    = model(ctx)
        next_id      = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids          = torch.cat([ids, next_id], dim=1)
    return decode(ids[0].tolist())


@torch.no_grad()
def top_k_sample(seed, max_new=20, k=10, temperature=0.8):
    """Keeps only the top-k words, samples from them. More varied than greedy."""
    model.eval()
    ids = torch.tensor([encode(seed)], dtype=torch.long).to(device)
    for _ in range(max_new):
        ctx       = ids[:, -SEQ_LEN:]
        logits, _ = model(ctx)
        next_logits = logits[:, -1, :] / temperature

        # zero out everything outside top-k
        values, _ = torch.topk(next_logits, k)
        threshold  = values[:, -1].unsqueeze(-1)
        next_logits[next_logits < threshold] = float('-inf')

        probs   = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids     = torch.cat([ids, next_id], dim=1)
    return decode(ids[0].tolist())


@torch.no_grad()
def nucleus_sample(seed, max_new=20, p=0.9, temperature=0.8):
    """Keeps the smallest set of words whose cumulative prob >= p (top-p)."""
    model.eval()
    ids = torch.tensor([encode(seed)], dtype=torch.long).to(device)
    for _ in range(max_new):
        ctx       = ids[:, -SEQ_LEN:]
        logits, _ = model(ctx)
        next_logits = logits[:, -1, :] / temperature

        sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # remove tokens once cumulative prob exceeds p
        sorted_logits[cum_probs > p] = float('-inf')

        # scatter back to original order
        next_logits = torch.full_like(next_logits, float('-inf'))
        next_logits.scatter_(1, sorted_idx, sorted_logits)

        probs   = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids     = torch.cat([ids, next_id], dim=1)
    return decode(ids[0].tolist())


# ── Perplexity ────────────────────────────────────────────────────────────────

@torch.no_grad()
def perplexity(text):
    """
    Lower = better. A perplexity of N means the model is as confused
    as if it had to pick uniformly among N words at every step.
    Random model on 211 words = perplexity 211. Trained model should
    be well below that.
    """
    model.eval()
    ids  = torch.tensor([encode(text)], dtype=torch.long).to(device)
    x, y = ids[:, :-1], ids[:, 1:]
    logits, _ = model(x)
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        y.view(-1)
    )
    return math.exp(loss.item())


# ── Run everything ────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("GENERATION RESULTS")
print("="*60)

prompts = [
    "JSON is",
    "data is",
    "the format",
]

for prompt in prompts:
    print(f"\nprompt : '{prompt}'")
    print(f"greedy : {greedy(prompt)}")
    print(f"top-k  : {top_k_sample(prompt, k=10)}")
    print(f"nucleus: {nucleus_sample(prompt, p=0.9)}")

print("\n" + "="*60)
print("PERPLEXITY")
print("="*60)
test_sentences = [
    "JSON is a lightweight format",
    "JSON is a programming language",   # should score worse — off-topic
    "data is the new currency",
]
for s in test_sentences:
    print(f"  {perplexity(s):.1f}  ←  '{s}'")

print(f"\n  baseline (random model) = {VOCAB_SIZE:.1f}")