import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from converter import TinyLM, VOCAB_SIZE
from tokenizer import encode, decode




# ── Device setup ──────────────────────────────────────────────────────────────
import torch

print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.device_count())

# if cuda isn't available, this tells you why
print(torch.cuda.get_arch_list())  # empty list = CUDA not compiled in

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():       # Apple Silicon (M1/M2/M3)
    device = torch.device("mps")
    print("Using Apple MPS")
else:
    device = torch.device("cpu")
    print("No GPU found — running on CPU")





# ── Dataset ──────────────────────────────────────────────────────────────────

class TextDataset(Dataset):
    def __init__(self, token_ids, seq_len):
        self.data    = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, i):
        chunk  = self.data[i : i + self.seq_len + 1]
        x      = chunk[:-1]   # input:  tokens 0..seq_len-1
        y      = chunk[1:]    # target: tokens 1..seq_len
        return x, y


# ── Encode the full article ───────────────────────────────────────────────────

with open("json_article.txt", "r") as f:
    raw = f.read()

all_ids = encode(raw)          # reuse encode() from step 1
print(f"Total tokens in corpus: {len(all_ids)}")

SEQ_LEN    = 16
BATCH_SIZE = 16
EPOCHS     = 200
LR         = 3e-3

dataset    = TextDataset(all_ids, SEQ_LEN)
loader     = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model      = TinyLM(vocab_size=VOCAB_SIZE, d_model=32,
                    n_heads=4, n_layers=2, seq_len=SEQ_LEN)
optimizer  = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
                 optimizer, T_max=EPOCHS)


# ── Training loop ─────────────────────────────────────────────────────────────

def train():
    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            _, loss = model(x, targets=y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        if epoch % 20 == 0:
            avg = total_loss / len(loader)
            print(f"epoch {epoch:3d}  loss {avg:.4f}")
            sample(seed="JSON is")

    torch.save(model.state_dict(), "model_weights.pt")
    print("Weights saved to model_weights.pt")

def sample(seed="JSON", max_new=20, temperature=0.8):
    model.eval()
    ids = torch.tensor([encode(seed)], dtype=torch.long)
    out = model.generate(ids, max_new=max_new, temperature=temperature)
    print("  →", decode(out[0].tolist()))
    model.train()


train()