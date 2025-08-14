
import os
import streamlit as st
from rag import AnswerEngine

st.set_page_config(page_title="Indian Law – Lawyer AI (Local)", layout="centered")
st.title("📜 Indian Law – Lawyer AI (Local)")
st.caption("Answers are generated from your local CSV index. This is general information, not legal advice.")

ARTIFACTS_DIR = os.environ.get("INDIAN_LAW_ARTIFACTS", "/mnt/data/indian_law_index")
engine = AnswerEngine(ARTIFACTS_DIR)

q = st.text_area("Ask a question", placeholder="e.g., What are the remedies under Article 32?")
top_k = st.slider("Documents to search", 3, 15, 8)
max_sents = st.slider("Max bullet points", 3, 12, 8)

if st.button("Get Answer") and q.strip():
    with st.spinner("Searching your local index..."):
        result = engine.compose_answer(q.strip(), top_k=top_k, max_sentences=max_sents)
    st.subheader("Answer")
    st.write(result["answer"])

    st.subheader("Citations")
    for c in result["citations"]:
        st.markdown(f"- **{c['source_file']}** (row {c['row_id']}) — similarity {c['similarity']:.3f}")
        st.code(c["preview"])

    st.info("Disclaimer: This tool provides general legal information and is not legal advice. Consult a licensed advocate for your specific matter.")
