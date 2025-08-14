# rag.py
from pathlib import Path
import os
import re
from typing import Dict, Any, List

import joblib
import pandas as pd
import requests
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]

class AnswerEngine:
    """
    TF-IDF retrieval + Ollama local LLM rewrite (fallback to extractive summary).
    """
    def __init__(self, artifacts_dir: str):
        p = Path(artifacts_dir)
        self.vectorizer = joblib.load(p / "tfidf_vectorizer.joblib")
        self.X = sparse.load_npz(p / "tfidf_matrix.npz")
        self.meta = pd.read_csv(p / "metadata.csv", dtype=str).fillna("")

        if "_text" not in self.meta.columns:
            text_cols = [c for c in self.meta.columns
                         if c not in ["_source_file", "_row_id", "_similarity", "_snippet"]]
            self.meta["_text"] = self.meta[text_cols].astype(str).agg(" | ".join, axis=1)

        # Ollama settings (can be overridden by environment variables)
        self.ollama_base = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "gemma:2b")  # default use gemma:2b

    # ---------- Retrieval ----------
    def search(self, query: str, top_k: int = 8) -> pd.DataFrame:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.X).ravel()
        idx = sims.argsort()[::-1][:top_k]
        out = self.meta.iloc[idx].copy()
        out["_similarity"] = sims[idx]
        out["_snippet"] = out["_text"].str.slice(0, 600)
        return out

    # ---------- Ollama call ----------
    def _ask_ollama(self, prompt: str, timeout: int = 60) -> str:
        url = f"{self.ollama_base}/api/generate"
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False
        }
        try:
            r = requests.post(url, json=payload, timeout=timeout)
        except requests.RequestException as e:
            raise RuntimeError(f"Ollama request failed: {e}") from e

        if r.status_code != 200:
            raise RuntimeError(f"Ollama error {r.status_code}: {r.text}")

        data = r.json()
        return (data.get("response") or "").strip()

    # ---------- Compose answer ----------
    def compose_answer(self, query: str, top_k: int = 6, max_sentences: int = 6) -> Dict[str, Any]:
        results = self.search(query, top_k=top_k)
        if results.empty:
            return {"answer": "No relevant information found in the local index.", "citations": []}

        # Build context - keep chunk sizes reasonable for low-memory models
        context_chunks = []
        for _, row in results.iterrows():
            text = row.get("_text", "")
            text = re.sub(r".*\.csv\s*\|\s*\d+\s*", "", text).strip()  # strip CSV labels if present
            if text:
                context_chunks.append(text[:1400])  # limit chunk length
        context = "\n\n---\n\n".join(context_chunks[:5])

        # Build a safe prompt for the model
        prompt = (
            "You are an accurate Indian law assistant. Using ONLY the legal excerpts below, answer the user's question "
            "in clear, plain English suitable for a layperson. Include specific sections or Acts if explicitly present in the text. "
            "Do NOT invent laws or sections. If the excerpts are not definitive, say 'not clear from provided texts'.\n\n"
            f"Question: {query}\n\n"
            f"Excerpts:\n{context}\n\n"
            "Answer now in 4-10 short sentences with a short citation line at the end."
        )

        # Try to get a rewritten answer from Ollama (local LLM)
        try:
            llm_answer = self._ask_ollama(prompt, timeout=90)
            if not llm_answer:
                raise RuntimeError("Empty LLM response")
            final_answer = llm_answer
        except Exception as e:
            # Fallback: extractive summary built from top similar sentences
            candidate_sentences = []
            for _, row in results.iterrows():
                for s in split_sentences(row.get("_text","")):
                    if s:
                        candidate_sentences.append(s)

            if not candidate_sentences:
                return {"answer": "Could not create a readable summary.", "citations": []}

            sent_vecs = self.vectorizer.transform(candidate_sentences)
            q_vec = self.vectorizer.transform([query])
            sim = cosine_similarity(q_vec, sent_vecs).ravel()
            ranked = sim.argsort()[::-1]

            chosen = []
            for i in ranked:
                s = candidate_sentences[i]
                tok = set(s.lower().split())
                if any(len(tok & set(t.lower().split())) / max(1, len(tok)) > 0.75 for t in chosen):
                    continue
                chosen.append(s)
                if len(chosen) >= max_sentences:
                    break

            final_answer = "Here’s a concise summary based on retrieved texts:\n" + "\n".join(f"• {x}" for x in chosen)

        # Prepare citations list
        citations = []
        for _, row in results.iterrows():
            citations.append({
                "source_file": row.get("_source_file", ""),
                "row_id": str(row.get("_row_id", "")),
                "similarity": float(row.get("_similarity", 0.0)),
                "preview": row.get("_snippet","")[:240],
            })

        final_answer += "\n\n*(This is general legal information based on your local index; not legal advice.)*"
        return {"answer": final_answer, "citations": citations}

    def answer(self, query: str) -> str:
        return self.compose_answer(query).get("answer", "No answer available.")
