from converter import TinyLM, VOCAB_SIZE
from tokenizer import encode, decode
from training import SEQ_LEN, device
import torch
import torch.nn.functional as F
import math
from flask import Flask, request, jsonify, send_from_directory  
import os
import sys
from flask_cors import CORS
"""
TinyLM inference server — run with: python app.py
Then open http://localhost:5000 in your browser.

Drop this file in the same folder as training.py and run AFTER training.
It imports everything (tokenizer, model class, weights) from training.py.
"""

# ── Import everything from your training script ───────────────────────────────
# Make sure training.py is in the same directory and has been run at least once
# so model_weights.pt exists.
sys.path.insert(0, os.path.dirname(__file__))
from training import (
    TinyLM, encode, decode, VOCAB_SIZE, SEQ_LEN, device
)

# ── Load model ────────────────────────────────────────────────────────────────
model = TinyLM(vocab_size=VOCAB_SIZE, d_model=32,
               n_heads=4, n_layers=2, seq_len=SEQ_LEN).to(device)

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "model_weights.pt")
if os.path.exists(WEIGHTS_PATH):
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    print(f"Loaded weights from {WEIGHTS_PATH}")
else:
    print("WARNING: model_weights.pt not found — using untrained model.")
    print("Add  torch.save(model.state_dict(), 'model_weights.pt')  at the end of train() in training.py")

model.eval()

# ── Sampling helpers ──────────────────────────────────────────────────────────
@torch.no_grad()
def generate(seed, strategy="top_k", max_new=30, temperature=0.8, k=10, p=0.9):
    ids = torch.tensor([encode(seed)], dtype=torch.long).to(device)
    for _ in range(max_new):
        ctx = ids[:, -SEQ_LEN:]
        logits, _ = model(ctx)
        next_logits = logits[:, -1, :] / max(temperature, 1e-6)

        if strategy == "greedy":
            next_id = next_logits.argmax(dim=-1, keepdim=True)
        elif strategy == "top_k":
            values, _ = torch.topk(next_logits, min(k, next_logits.size(-1)))
            next_logits[next_logits < values[:, -1].unsqueeze(-1)] = float('-inf')
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:  # nucleus
            sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_logits[cum_probs > p] = float('-inf')
            next_logits = torch.full_like(next_logits, float('-inf'))
            next_logits.scatter_(1, sorted_idx, sorted_logits)
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        ids = torch.cat([ids, next_id], dim=1)

    return decode(ids[0].tolist())


@torch.no_grad()
def get_perplexity(text):
    try:
        ids = torch.tensor([encode(text)], dtype=torch.long).to(device)
        if ids.size(1) < 2:
            return None
        x, y = ids[:, :-1], ids[:, 1:]
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        return round(math.exp(loss.item()), 2)
    except:
        return None


# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static")
CORS(app)

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/generate", methods=["POST"])
def api_generate():
    data       = request.json
    prompt     = data.get("prompt", "JSON is").strip()
    strategy   = data.get("strategy", "top_k")
    max_new    = int(data.get("max_new", 30))
    temperature= float(data.get("temperature", 0.8))
    k          = int(data.get("k", 10))
    p          = float(data.get("p", 0.9))

    if not prompt:
        return jsonify({"error": "Empty prompt"}), 400

    result = generate(prompt, strategy=strategy, max_new=max_new,
                      temperature=temperature, k=k, p=p)
    ppl    = get_perplexity(result)
    return jsonify({"result": result, "perplexity": ppl,
                    "vocab_size": VOCAB_SIZE, "params": 31968})

@app.route("/info")
def api_info():
    return jsonify({
        "vocab_size": VOCAB_SIZE,
        "params": 31968,
        "device": str(device),
        "weights_loaded": os.path.exists(WEIGHTS_PATH),
    })

if __name__ == "__main__":
    print("\n  TinyLM interface → http://localhost:5000\n")
    app.run(debug=False, port=5000)