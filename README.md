# 🩺 Mini Healthcare RAG — Local PDF → Retrieval → Verified LLM Answers

> Upload **any medical guideline PDF**, the app automatically **ingests → indexes → retrieves → verifies → answers** using a **local LLM (Ollama)**.  
> Designed for **accuracy**, **safety**, and **offline use** — perfect for demos & interviews.

---

## 📦 Table of Contents
- [What this project does](#what-this-project-does)
- [Repo structure](#repo-structure)
- [Prerequisites](#prerequisites)
- [Quick start](#quick-start)
- [Uploading PDFs](#uploading-pdfs)
- [Pipeline architecture](#pipeline-architecture)
- [Safety \& verification](#safety--verification)
- [Troubleshooting](#troubleshooting)
- [Useful commands](#useful-commands)
- [Interview-ready resume bullets](#interview-ready-resume-bullets)
- [License](#license)

---

## 🚀 What this project does

This repository provides a **full RAG (Retrieval-Augmented Generation) pipeline** built for healthcare content:

- 📄 Upload any PDF → **automatic ingestion**
- 🔎 Extract **page-level + sentence-level** chunks
- 🔢 Build **FAISS** dense embeddings + **BM25** sparse index
- 🎯 Hybrid retrieval → re-rank → extractive selection
- 🤖 Use **local Ollama LLM** for final answer synthesis
- ✔️ **Verification**: Blocks unsupported numeric clinical claims (SpO₂, dose, etc.)
- 📚 Shows **snippet citations** + page numbers
- 🔐 100% **offline** — no cloud calls

Designed for real-world demos using **NIH/WHO guidelines**, resumes, and interview projects.

---


├─ app.py # Streamlit UI (main entry)
├─ ingest.py # PDF ingestion → chunks → FAISS index
├─ query.py # Dense/sparse retrieval helpers
├─ local_ollama_rag.py # Local LLM fusion + verification logic
├─ index.faiss # Generated after ingest
├─ metadata.pkl # Chunk/page metadata
├─ data/
│ └─ guidelines.pdf # PDF uploaded via Streamlit
└─ README.md # This file



---

## ⚙️ Prerequisites

### 1. Python
Use **Python 3.10** (recommended).

### 2. Install dependencies

python -m venv venv

activate venv:
Windows: venv\Scripts\activate
Mac/Linux: source venv/bin/activate

```bash
pip install -U pip
pip install streamlit pdfplumber sentence-transformers faiss-cpu rank_bm25 nltk requests tqdm
```

Make sure the server is running:
ollama list
ollama pull llama3.2:1b # or your model



Then:

1. Open browser → `http://localhost:8501`
2. Upload **any medical guideline PDF**
3. Click **Ingest**  
4. Ask clinical questions → get verified answers with snippet citations

---

## 📄 Uploading PDFs

You can upload **any** PDF through the UI.

Example used during development:  
✔ NIH COVID-19 Guidelines  
Stored locally at runtime as:


After upload:
- `ingest.py` runs automatically
- Creates `index.faiss` + `metadata.pkl`
- UI loads these into memory for Q&A

---

## 🧠 Pipeline architecture

Below is the full flow your app uses:

### 1. **Ingest**
- Extract PDF page text (`pdfplumber`)
- Normalize whitespace
- Sentence-split (NLTK)
- Chunk (1–3 sentences each)
- Store metadata: `page`, `start_sent`, `end_sent`

### 2. **Embedding**
- Use `sentence-transformers` model:

- Convert chunks → embeddings → numpy matrix

### 3. **Indexing**
- Build FAISS L2 index:

- Save metadata:

### 4. **Hybrid retrieval**
- BM25 for exact matches
- FAISS for semantic matches
- Combine → take top-K

### 5. **Reranking** (optional)
- CrossEncoder (MSMARCO mini)

### 6. **Extractive selection**
- Select top high-overlap sentences from chunks

### 7. **LLM fusion (local Ollama)**
- Compile compact prompt:

### 9. **UI answer**
Displays:
- Final answer  
- Snippet citations  
- Page numbers  
- Confidence meta  

---

## 🛡️ Safety & verification

The pipeline includes strong safeguards:

- ❌ **Disallows** numeric clinical claims unless present in snippets  
- ❌ **Blocks** hallucinated SpO₂ ranges, doses, mg, % levels  
- ✔️ Always shows snippet + page number source  
- ✔️ Transparent “verified: True/False” in metadata  
- ✔️ UI displays disclaimer:  
  “**Not medical advice. Educational use only.**”

---

## 🧩 Troubleshooting

### ❗ `faiss-cpu` install fails
Use platform-specific wheels or try:



