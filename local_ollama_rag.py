# local_ollama_rag.py
"""
Local RAG fusion using Ollama's local API.

Usage:
    from local_ollama_rag import answer_with_local_ollama
    out = answer_with_local_ollama("What are common symptoms of type 2 diabetes?")
    if out["ok"]:
        print(out["answer"])
        # out["snippets"] contains raw snippets used
    else:
        print("No answer:", out.get("reason"), out.get("text"))

Dependencies:
    pip install requests
Requires:
    - query.py with function retrieve(query: str, top_k: int) -> list[{"chunk","score","index"}]
    - Ollama running locally with a model (check `ollama list`)

Adjust constants below to fit your environment / taste.
"""

import time
import requests
from typing import List, Dict, Tuple

# Config - tune these if needed
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2:1b"        # change if your local model name is different
TOP_K = 4
TRUNCATE_SNIPPET_CHARS = 1200
LOW_CONF_THRESHOLD = 2.5            # FAISS L2 distance threshold (lower = better). Tune empirically.
NUM_PREDICT = 256
TEMPERATURE = 0.0

# import your retrieval function (expects query -> list of {"chunk","score","index"})
try:
    from query import retrieve
except Exception as e:
    # graceful fallback message if user forgets to have query.py
    raise ImportError("Could not import `retrieve` from query.py. Ensure query.py exists and defines retrieve(query, top_k).") from e


def build_context_text(snippets: List[Dict]) -> str:
    """
    Build numbered context text for prompt from retrieved snippets.
    Each snippet is truncated to avoid huge prompts.
    """
    parts = []
    for i, s in enumerate(snippets, start=1):
        text = s.get("chunk", "").replace("\n", " ").strip()
        if len(text) > TRUNCATE_SNIPPET_CHARS:
            text = text[:TRUNCATE_SNIPPET_CHARS] + " ...[truncated]"
        parts.append(f"[Snippet {i}] (idx={s.get('index')} score={s.get('score'):.4f})\n{text}")
    return "\n\n".join(parts)


SYSTEM_INSTRUCTION = (
    "You are a careful clinical assistant. Use ONLY the provided context snippets to answer the question. "
    "Cite snippet numbers in square brackets like [Snippet 1] for any factual claim. "
    "If the context does not contain a reliable answer, respond: "
    "'I cannot find a reliable answer in the provided guidelines — consult a clinician.' "
    "Be concise (1-3 sentences). DO NOT hallucinate or add facts not present in the snippets."
)


def build_prompt(question: str, snippets: List[Dict]) -> str:
    context = build_context_text(snippets)
    prompt = f"""{SYSTEM_INSTRUCTION}

Context:
{context}

Question: {question}

Answer concisely, and include citations like [Snippet 1].
"""
    return prompt


def call_ollama(prompt: str,
                model: str = DEFAULT_MODEL,
                temperature: float = TEMPERATURE,
                num_predict: int = NUM_PREDICT,
                timeout: float = 60.0) -> Tuple[bool, str, dict]:
    """
    Call Ollama local API (non-streaming). Returns (ok, text, raw_json).
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "num_predict": int(num_predict),
            # You can add more options here if needed (num_threads, num_ctx, top_p, repeat_penalty)
        }
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        # Ollama typically returns 'response' but be defensive
        text = data.get("response") or data.get("output") or data.get("text") or ""
        return True, text.strip(), data
    except Exception as e:
        return False, f"Ollama call failed: {e}", {}


def avg_distance(snippets: List[Dict]) -> float:
    if not snippets:
        return float("inf")
    return sum(s.get("score", 0.0) for s in snippets) / len(snippets)


def answer_with_local_ollama(question: str,
                             top_k: int = TOP_K,
                             model: str = DEFAULT_MODEL,
                             low_conf_threshold: float = LOW_CONF_THRESHOLD,
                             num_predict: int = NUM_PREDICT,
                             temperature: float = TEMPERATURE) -> Dict:
    """
    Retrieves top_k snippets using your local retrieval (query.py), builds a safe prompt,
    calls Ollama local API, and returns a structured dict:
    {
        "ok": bool,
        "answer": str (if ok),
        "snippets": list,
        "avg_distance": float,
        "time": float,
        "reason": str (if not ok),
        "text": str (explanatory text if not ok)
    }
    """
    start = time.time()
    snippets = retrieve(question, top_k=top_k)
    if not snippets:
        return {"ok": False, "reason": "no_retrieval", "text": "No relevant snippets found. Try rephrasing."}

    avg_dist = avg_distance(snippets)
    # Quick confidence gating
    if avg_dist > low_conf_threshold:
        return {
            "ok": False,
            "reason": "low_confidence",
            "text": "Low retrieval confidence — no synthesized answer generated. Please consult original guideline.",
            "avg_distance": avg_dist,
            "snippets": snippets
        }

    prompt = build_prompt(question, snippets)
    ok, text, raw = call_ollama(prompt, model=model, temperature=temperature, num_predict=num_predict)
    elapsed = time.time() - start

    if not ok:
        return {"ok": False, "reason": "ollama_error", "text": text, "snippets": snippets, "avg_distance": avg_dist}

    # Return successful structured result
    return {
        "ok": True,
        "answer": text,
        "snippets": snippets,
        "avg_distance": avg_dist,
        "time": elapsed,
        "raw": raw
    }


# Simple CLI test
if __name__ == "__main__":
    print("Local Ollama RAG CLI test. Type empty input to exit.")
    while True:
        q = input("\nQuestion: ").strip()
        if not q:
            break
        out = answer_with_local_ollama(q)
        if not out["ok"]:
            print("No answer:", out.get("reason"), out.get("text"))
            if "snippets" in out:
                print("\n--- Raw snippets ---")
                for i, s in enumerate(out["snippets"], 1):
                    print(f"[Snippet {i}] (idx={s['index']} score={s['score']:.4f})")
                    print(s["chunk"][:400] + ("..." if len(s["chunk"])>400 else ""))
        else:
            print("\n=== FINAL ANSWER ===\n")
            print(out["answer"])
            print(f"\n(synthesized in {out['time']:.2f}s, avg_dist={out['avg_distance']:.3f})")
            print("\n=== SNIPPETS USED ===\n")
            for i, s in enumerate(out["snippets"], 1):
                print(f"[Snippet {i}] (idx={s['index']} score={s['score']:.4f})")
                print(s["chunk"][:400] + ("..." if len(s["chunk"])>400 else ""))
