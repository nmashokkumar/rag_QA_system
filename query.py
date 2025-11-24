# query.py
import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np

INDEX_PATH = "index.faiss"
METADATA_PATH = "metadata.pkl"
EMB_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4

def check_files():
    for p in (INDEX_PATH, METADATA_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Required file not found: {p}")

def load_index_and_meta():
    check_files()
    index = faiss.read_index(INDEX_PATH)
    with open(METADATA_PATH, "rb") as f:
        meta = pickle.load(f)
    # meta expected to have "chunks" list
    chunks = meta.get("chunks") if isinstance(meta, dict) else meta
    if not isinstance(chunks, list):
        raise ValueError("Metadata format unexpected. Expecting dict with 'chunks' or a list.")
    return index, chunks

_model = None
def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMB_MODEL_NAME)
    return _model

def retrieve(query: str, top_k: int = TOP_K):
    index, chunks = load_index_and_meta()
    model = get_model()
    q_emb = model.encode([query], convert_to_numpy=True)
    # safeguard: if index dimension mismatch, raise clear error
    if q_emb.shape[1] != index.d:
        raise ValueError(f"Embedding dim ({q_emb.shape[1]}) != index dim ({index.d}). Re-ingest with same model.")
    D, I = index.search(q_emb, top_k)
    results = []
    for idx, dist in zip(I[0].tolist(), D[0].tolist()):
        if idx < 0 or idx >= len(chunks):
            continue
        results.append({"chunk": chunks[idx], "score": float(dist), "index": int(idx)})
    return results

if __name__ == "__main__":
    print("Simple retrieval CLI. Type a question (empty to exit).")
    while True:
        q = input("\nQuestion: ").strip()
        if not q:
            break
        try:
            res = retrieve(q, top_k=4)
        except Exception as e:
            print("Error:", e)
            continue
        if not res:
            print("No results found.")
        else:
            for i, r in enumerate(res, 1):
                print(f"\n--- Result {i} (idx={r['index']} score={r['score']:.4f}) ---")
                print(r["chunk"][:1000] + ("..." if len(r["chunk"])>1000 else ""))
