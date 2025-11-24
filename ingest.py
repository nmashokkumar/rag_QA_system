# ingest.py
import os
from pathlib import Path
import pdfplumber
import re
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pickle
from tqdm import tqdm

DATA_DIR = Path("data")
PDF_PATH = DATA_DIR / "Bookshelf_NBK570371.pdf"
EMB_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000       # bigger chunk for large docs (you can lower to 500)
CHUNK_OVERLAP = 200
BATCH_SIZE = 64         # embeddings batch size
INDEX_PATH = Path("index.faiss")
METADATA_PATH = Path("metadata.pkl")
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

def clean_text(s: str) -> str:
    s = s.replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def stream_pdf_pages(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            yield clean_text(text)

def chunk_text_from_pages(page_texts, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    # join pages but keep chunking continuous
    full = " ".join([p for p in page_texts if p])
    chunks = []
    start = 0
    L = len(full)
    while start < L:
        end = min(start + chunk_size, L)
        chunk = full[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def save_metadata(metadata, path=METADATA_PATH):
    with open(path, "wb") as f:
        pickle.dump(metadata, f)

def load_metadata(path=METADATA_PATH):
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return {"chunks": []}

def build_index(embeddings: np.ndarray):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    return index

def main():
    assert PDF_PATH.exists(), f"Place the PDF at {PDF_PATH}"
    print("Streaming PDF pages and preparing text...")
    pages = []
    for page in tqdm(stream_pdf_pages(PDF_PATH), desc="Reading pages"):
        pages.append(page)

    print("Chunking text...")
    chunks = chunk_text_from_pages(pages)
    print(f"Total chunks: {len(chunks)}")

    # load model
    print("Loading embedding model...")
    model = SentenceTransformer(EMB_MODEL_NAME)

    # try to resume existing metadata/index
    metadata = load_metadata(METADATA_PATH)
    existing_chunks = metadata.get("chunks", [])
    start_idx = len(existing_chunks)
    print(f"Resuming from chunk {start_idx}")

    # if fresh start, create index placeholder after first batch encode to get dimension
    new_chunks = chunks[start_idx:]
    if not new_chunks:
        print("No new chunks to add. Exiting.")
        return

    # encode in batches and add to FAISS incrementally
    all_embeddings = []
    index = None
    for i in tqdm(range(0, len(new_chunks), BATCH_SIZE), desc="Encoding batches"):
        batch = new_chunks[i : i + BATCH_SIZE]
        emb = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        # initialize index if needed
        if index is None:
            index = build_index(emb)
        index.add(emb)
        # append metadata
        metadata.setdefault("chunks", []).extend(batch)

        # checkpoint: save index and metadata every few batches
        if (i // BATCH_SIZE) % 2 == 0:
            tmp_index_path = CHECKPOINT_DIR / f"index_chk_{start_idx + i}.faiss"
            try:
                faiss.write_index(index, str(tmp_index_path))
                save_metadata(metadata, CHECKPOINT_DIR / f"metadata_chk_{start_idx + i}.pkl")
                print(f"Checkpoint saved at chunk {start_idx + i}")
            except Exception as e:
                print("Checkpoint save failed:", e)

    # final save (merge with existing index if present)
    if INDEX_PATH.exists():
        print("Merging with existing index...")
        existing_index = faiss.read_index(str(INDEX_PATH))
        existing_index.add(index.reconstruct_n(0, index.ntotal))  # add new vectors
        faiss.write_index(existing_index, str(INDEX_PATH))
        index = existing_index
    else:
        faiss.write_index(index, str(INDEX_PATH))

    print(f"Saved final FAISS index to {INDEX_PATH}")
    save_metadata(metadata, METADATA_PATH)
    print(f"Saved metadata to {METADATA_PATH}")
    print("Ingest finished.")

if __name__ == "__main__":
    main()
