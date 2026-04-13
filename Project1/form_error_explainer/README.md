# Form Error Explainer

A local web app that uses RAG + Groq (LLaMA 3) to explain form validation errors from a PDF knowledge base.

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
python app.py
```
Your browser will open automatically at **http://localhost:5000**

---

## How to Use

1. **Enter your Groq API key** — get one free at https://console.groq.com
2. **Upload your errors PDF** — the PDF describing what each error means
3. Click **Build Knowledge Base** — takes ~30 s on first run (downloads the embedding model)
4. **Upload your JSON file** with detected error IDs
5. Click **Explain Errors** — get instant fix instructions for each error

---

## JSON Format

```json
{"errors_detected": ["error_1", "error_3"]}
```
or simply:
```json
["error_1", "error_3"]
```

---

## Notes
- The embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded once and cached automatically.
- The app runs entirely locally — only the final LLM call goes to Groq's API.
- To change the Groq model, edit `model=` in `app.py` line ~78.
