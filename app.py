from flask import Flask, request, jsonify, render_template
import os
import requests

app = Flask(__name__)

# Ollama model name (change as needed)
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma:2b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True) or {}
    q = data.get("query", "").strip()

    if not q:
        return jsonify({"error": "Missing 'query'"}), 400

    try:
        # Send query to Ollama
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": q,
                "stream": False
            }
        )

        if response.status_code != 200:
            return jsonify({"error": f"Ollama request failed: {response.text}"}), 500

        answer_data = response.json()
        answer = answer_data.get("response", "").strip()

        return jsonify({"query": q, "answer": answer})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
