
# Lawyer AI (Local) — Indian Law CSV RAG

This project answers Indian law questions by searching your uploaded CSVs using a local TF‑IDF index (no external API needed).

> **Important:** This is **general information**, not legal advice. For case-specific guidance, consult a licensed advocate.

---

## 1) Prerequisites

- Python 3.10+
- Your index artifacts created earlier (we already generated them here):
  - `/mnt/data/indian_law_index/tfidf_vectorizer.joblib`
  - `/mnt/data/indian_law_index/tfidf_matrix.npz`
  - `/mnt/data/indian_law_index/metadata.csv`

If you need to rebuild the index from new CSVs, see the "Rebuild the index" note at the bottom.

---

## 2) Set up the project

```bash
# create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
. .venv/Scripts/Activate.ps1

# or on macOS/Linux
python -m venv .venv
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

---

## 3) Run the Streamlit UI (recommended)

```bash
# from the project folder
set INDIAN_LAW_ARTIFACTS=/mnt/data/indian_law_index   # Windows (PowerShell)
# export INDIAN_LAW_ARTIFACTS=/mnt/data/indian_law_index  # macOS/Linux

streamlit run ui_streamlit.py
```

Then open the local URL shown by Streamlit (usually http://localhost:8501). Type your question, click **Get Answer**, and review the **Citations**.

---

## 4) Run the Flask API

```bash
# Windows (PowerShell)
set INDIAN_LAW_ARTIFACTS=/mnt/data/indian_law_index
python app.py

# macOS/Linux
# export INDIAN_LAW_ARTIFACTS=/mnt/data/indian_law_index
# python app.py
```

**Test it:**

```bash
curl -X POST http://localhost:8000/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\": \"What are the fundamental rights under the Constitution of India?\"}"
```

You’ll get JSON with `answer`, `citations`, and a `disclaimer`.

---

## 5) How to use in your own bot

- Call the `/ask` endpoint with the user's question.
- Show the returned `answer` as short bullet points.
- Surface `citations` to build trust (file + row ID and preview).

**Always show a disclaimer** that this is general information, not legal advice.

---

## 6) Rebuild the index (if you add more CSVs)

If you later add or change CSVs, re-run the index builder you already executed earlier, or adapt the provided logic to your paths. Ensure the three artifacts are refreshed and update the `INDIAN_LAW_ARTIFACTS` path if needed.

---

## Notes

- Everything runs **locally** with your CSV index (privacy-friendly).
- You can swap the simple bullet-point composer for an LLM if you choose (e.g., provide your own API key and prompt), but this project intentionally works without any external models.
