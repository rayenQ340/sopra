"""
Form Error Explainer — RAG + Groq + Chat
Run: python app.py
Open: http://localhost:5000
"""

import re
import json
import threading
import webbrowser
from flask import Flask, request, jsonify, render_template

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from groq import Groq

# ─────────────────────────────────────────
# App
# ─────────────────────────────────────────
app = Flask(__name__)

# ─────────────────────────────────────────
# Global state
# ─────────────────────────────────────────
rag = {
    "chunks": [],
    "index": None,
    "embedder": None,
    "groq_client": None,
    "ready": False,
    "chat_history": [],
    "current_error": None,
    "detected_errors": [],  # NEW: Store errors from the JSON file
}

# ─────────────────────────────────────────
# RAG Helpers
# ─────────────────────────────────────────
def parse_error_chunks(text: str):
    pattern = re.compile(r"(?=\d+\.?\s+[Ee]rreur)", re.MULTILINE)
    parts = pattern.split(text)
    chunks = [p.strip() for p in parts if len(p.strip()) > 10]

    if len(chunks) <= 1:
        chunks = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 10]

    return chunks


def build_index(chunks, embedder):
    embeddings = embedder.encode(chunks, convert_to_numpy=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index


def retrieve_context(query, top_k=3):
    q_emb = rag["embedder"].encode([query], convert_to_numpy=True)
    distances, indices = rag["index"].search(q_emb, top_k)
    return "\n".join(rag["chunks"][i] for i in indices[0] if i < len(rag["chunks"]))


def get_available_errors():
    """Extract all error numbers from the documentation chunks"""
    available_errors = set()
    for chunk in rag["chunks"]:
        matches = re.findall(r'(\d+)\s*[\.\-]?\s*[Ee]rreur', chunk)
        available_errors.update(matches)
    return available_errors


# ─────────────────────────────────────────
# Explain Errors
# ─────────────────────────────────────────
def explain_error(error_id):
    number = re.sub(r"[^0-9]", "", error_id)
    query = f"Erreur {number}"

    context = retrieve_context(query)

    prompt = f"""
You are an assistant that explains form validation errors.

CRITICAL RULE: Only explain error number {number}. Do NOT explain any other errors.

DOCUMENTATION:
{context}

User error: {number}

Follow these rules STRICTLY:
1. Only explain error {number}
2. If you cannot find error {number} in the documentation, say "Je ne trouve pas d'informations sur cette erreur spécifique"
3. Do NOT mention or explain any other error numbers (like 2, 3, 4, 5, etc.)
4. Explain clearly what it means
5. Give steps to fix it
6. Provide one example
7. Keep it short and simple
8. No markdown formatting (no **, ###, tables)
9. Always answer in French

Remember: ONLY error {number}. No other errors.
"""

    response = rag["groq_client"].chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=800,
    )

    return response.choices[0].message.content


# ─────────────────────────────────────────
# Chat with RAG
# ─────────────────────────────────────────
def chat_with_rag(user_message):
    # Extract error number from the message if present
    error_match = re.search(r'(?:erreur|error)[\s_]*(\d+)', user_message, re.IGNORECASE)
    
    # Get context for the specific error being discussed
    context = ""
    if error_match:
        error_num = error_match.group(1)
        context = retrieve_context(f"Erreur {error_num}")
        rag["current_error"] = error_num
    elif rag["current_error"]:
        context = retrieve_context(f"Erreur {rag['current_error']}")
    
    # Get last 6 messages from history
    history = rag["chat_history"][-6:]
    
    # Create list of detected errors for the prompt
    detected_list = ", ".join(rag["detected_errors"]) if rag["detected_errors"] else "aucune"
    
    # Determine which error we're explaining
    target_error = error_match.group(1) if error_match else rag["current_error"]
    target_error_str = target_error if target_error else "unknown"

    messages = [
        {
            "role": "system",
            "content": f"""You are a helpful assistant that helps users fix errors on their form.

CRITICAL RULES:
- The user is filling out a form, NOT a developer or programmer
- The user has NO coding knowledge
- ABSOLUTELY NO code solutions (no JavaScript, HTML, CSS, Python, regex, patterns, etc.)
- NO technical terms like "regex", "pattern attribute", "validation rule", "syntax"
- ONLY give simple, step-by-step instructions that the user can follow on their screen
- Tell the user WHAT to delete, WHAT to type, WHERE to click
- The user ONLY has these errors: {detected_list}
- You are currently helping with error {target_error_str}
- ONLY provide solutions for error {target_error_str}
- Use the documentation below to give SPECIFIC advice about this error
- Keep answers clear and simple
- No markdown formatting
- Answer like a human helping a friend
- Always answer in French

FORBIDDEN WORDS: JavaScript, HTML, CSS, code, regex, pattern, function, variable, script, attribute, rule, syntax, backend, frontend, API

DOCUMENTATION FOR ERROR {target_error_str}:
{context if context else "Use the general error documentation"}

Detected errors in user's form: {detected_list}
Current error being discussed: {target_error_str}
"""
        }
    ]

    messages.extend(history)

    messages.append({
        "role": "user",
        "content": f"User question about their form errors: {user_message}"
    })

    response = rag["groq_client"].chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.2,
        max_tokens=500,
    )

    reply = response.choices[0].message.content
    reply = reply.replace("**", "").replace("###", "").strip()

    return reply
# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/init", methods=["POST"])
def init_rag():
    api_key = request.form.get("api_key", "").strip()

    if not api_key:
        return jsonify({"ok": False, "error": "API key required"})

    if "pdf" not in request.files:
        return jsonify({"ok": False, "error": "PDF required"})

    pdf_file = request.files["pdf"]

    try:
        reader = PdfReader(pdf_file)
        text = "".join(p.extract_text() or "" for p in reader.pages)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

    chunks = parse_error_chunks(text)

    try:
        if rag["embedder"] is None:
            rag["embedder"] = SentenceTransformer("all-MiniLM-L6-v2")

        rag["index"] = build_index(chunks, rag["embedder"])
        rag["chunks"] = chunks
        rag["groq_client"] = Groq(api_key=api_key)
        rag["ready"] = True
        rag["chat_history"] = []
        rag["current_error"] = None
        rag["detected_errors"] = []  # Reset detected errors

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

    return jsonify({"ok": True, "chunks": len(chunks)})


@app.route("/explain", methods=["POST"])
def explain():
    if not rag["ready"]:
        return jsonify({"ok": False, "error": "Not initialized"})

    json_file = request.files.get("json_file")

    try:
        content = json.load(json_file)
        error_ids = content.get("errors_detected", [])
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

    # Store detected errors globally for chat restrictions
    rag["detected_errors"] = [re.sub(r"[^0-9]", "", eid) for eid in error_ids]
    
    results = []
    available_errors = get_available_errors()

    for eid in error_ids:
        number = re.sub(r"[^0-9]", "", eid)
        
        # Check if error exists in documentation
        if number not in available_errors:
            results.append({
                "id": eid, 
                "ok": False, 
                "explanation": f"Erreur {number} n'a pas été trouvée dans la documentation. Veuillez vérifier le numéro."
            })
            continue
            
        try:
            explanation = explain_error(eid)
            results.append({"id": eid, "ok": True, "explanation": explanation})
        except Exception as e:
            results.append({"id": eid, "ok": False, "explanation": str(e)})

    return jsonify({"ok": True, "results": results})


@app.route("/chat", methods=["POST"])
def chat():
    if not rag["ready"]:
        return jsonify({"ok": False, "error": "Not initialized"})

    data = request.get_json()
    msg = data.get("message", "")

    if not msg:
        return jsonify({"ok": False, "error": "Empty message"})

    # Handle "next error" references
    next_keywords = ['suivant', 'next', 'prochaine', 'après', 'following']
    if any(keyword in msg.lower() for keyword in next_keywords):
        if rag["detected_errors"] and rag["current_error"]:
            # Find the current error's position in the list
            current_idx = -1
            for i, err in enumerate(rag["detected_errors"]):
                if err == rag["current_error"]:
                    current_idx = i
                    break
            
            # Get the next error if it exists
            if current_idx >= 0 and current_idx + 1 < len(rag["detected_errors"]):
                next_error = rag["detected_errors"][current_idx + 1]
                rag["current_error"] = next_error
                # Modify the message to explicitly ask about the next error
                msg = f"expliquer l'erreur {next_error}"
            elif current_idx >= 0 and current_idx + 1 >= len(rag["detected_errors"]):
                # No more errors
                return jsonify({
                    "ok": True,
                    "reply": f"C'est la dernière erreur (erreur {rag['current_error']}). Il n'y a pas d'erreur suivante."
                })
        elif rag["detected_errors"] and not rag["current_error"]:
            # No current error, start with the first one
            rag["current_error"] = rag["detected_errors"][0]
            msg = f"expliquer l'erreur {rag['current_error']}"
        else:
            return jsonify({
                "ok": True,
                "reply": "Aucune erreur n'a été détectée dans votre formulaire."
            })

    # Extract error number from current message if present
    error_match = re.search(r'(?:erreur|error)[\s_]*(\d+)', msg, re.IGNORECASE)
    
    if error_match:
        requested_error = error_match.group(1)
        
        # Check if this error was detected in the user's form
        if requested_error not in rag["detected_errors"]:
            detected_list = ", ".join(rag["detected_errors"]) if rag["detected_errors"] else "aucune"
            return jsonify({
                "ok": True, 
                "reply": f"L'erreur {requested_error} n'a pas été détectée dans votre formulaire. Les erreurs que vous devez corriger sont: {detected_list}."
            })
        
        # Set as current error for context
        rag["current_error"] = requested_error
    
    # Handle fix commands
    fix_keywords = ['corrige', 'fixe', 'répare', 'modifie', 'corriger', 'fixer', 'réparer']
    if any(keyword in msg.lower() for keyword in fix_keywords):
        if error_match:
            pass  # Already handled above
        elif rag["current_error"]:
            msg = f"Comment corriger l'erreur {rag['current_error']} ? {msg}"
        elif rag["detected_errors"]:
            first_error = rag["detected_errors"][0]
            rag["current_error"] = first_error
            msg = f"Comment corriger l'erreur {first_error} ? {msg}"
        else:
            return jsonify({
                "ok": True, 
                "reply": "Aucune erreur n'a été détectée dans votre formulaire."
            })
    
    try:
        reply = chat_with_rag(msg)
        
        rag["chat_history"].append({"role": "user", "content": msg})
        rag["chat_history"].append({"role": "assistant", "content": reply})
        
        if len(rag["chat_history"]) > 20:
            rag["chat_history"] = rag["chat_history"][-20:]
        
        return jsonify({"ok": True, "reply": reply})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

@app.route("/clear_chat", methods=["POST"])
def clear_chat():
    """Clear the chat history"""
    rag["chat_history"] = []
    rag["current_error"] = None
    return jsonify({"ok": True})


@app.route("/get_detected_errors", methods=["GET"])
def get_detected_errors():
    """Get list of errors detected in the user's form"""
    return jsonify({"ok": True, "errors": rag["detected_errors"]})

# ─────────────────────────────────────────
# Run
# ─────────────────────────────────────────
if __name__ == "__main__":
    def open_browser():
        webbrowser.open("http://localhost:5000")

    threading.Timer(1.5, open_browser).start()

    print("🚀 Running at http://localhost:5000")
    app.run(port=5000, debug=False)