# app.py
import streamlit as st
from local_ollama_rag import answer_with_local_ollama

st.set_page_config(
    page_title="Healthcare RAG - Local Ollama",
    page_icon="🩺",
    layout="wide"
)

# UI Header
st.title("🩺 Local Healthcare RAG (Ollama + FAISS)")
st.caption("Fully offline — using local LLM + your own FAISS index")

# User input
question = st.text_input("🔍 Ask a question about clinical guidelines:")

# Settings
col1, col2 = st.columns(2)
with col1:
    top_k = st.slider("Top K Retrieved Snippets:", 1, 8, 4)
with col2:
    model_name = st.text_input("Ollama Model:", "llama3.2:1b")

st.write("---")

if question:
    st.subheader("🔄 Processing your question...")

    with st.spinner("Retrieving, analyzing, and synthesizing with local LLM..."):
        output = answer_with_local_ollama(
            question,
            top_k=top_k,
            model=model_name
        )

    # SUCCESS RESULT
    if output.get("ok"):
        st.success("### 🧠 Final Answer (Synthesized with Local Ollama)")
        st.write(output["answer"])

        st.caption(f"⏱️ Generated in **{output['time']:.2f}s** | Retrieval avg_dist: **{output['avg_distance']:.3f}**")

        st.write("---")
        st.subheader("📚 Supporting Snippets (Raw Retrieved)")

        for i, s in enumerate(output["snippets"], start=1):
            with st.expander(f"Snippet {i} — idx={s['index']} | score={s['score']:.4f}"):
                st.write(s["chunk"])

    # FAILURE: Low confidence or no snippet
    else:
        reason = output.get("reason", "unknown")
        st.error(f"⚠️ No synthesized answer ({reason}).")

        if reason == "low_confidence":
            st.warning("Retrieval confidence is too low. Showing raw snippets instead.")

        if "snippets" in output:
            st.subheader("📚 Retrieved Snippets (Low Confidence)")
            for i, s in enumerate(output["snippets"], start=1):
                with st.expander(f"Snippet {i} — idx={s['index']} | score={s['score']:.4f}"):
                    st.write(s["chunk"])

    st.write("---")
    st.info("⚕️ This tool is for educational/demo purposes only. Not medical advice.")
