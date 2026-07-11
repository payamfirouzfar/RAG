from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import os

PDF_PATH = "C:/Users/Payam/Desktop/RAG/4-types-of-student-data-analytics.pdf"

def load_pages(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page": i, "text": text})
    return pages


def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = max(end - overlap, end)
        if start >= length:
            break
    return chunks


def build_corpus(pages):
    corpus = []
    metadata = []
    for p in pages:
        chunks = chunk_text(p["text"]) if isinstance(p, dict) else chunk_text(p)
        for c in chunks:
            corpus.append(c)
            metadata.append(p.get("page") if isinstance(p, dict) else None)
    return corpus, metadata


def embed_corpus(corpus, model=None, model_name="sentence-transformers/all-MiniLM-L6-v2"):
    # Accept either a pre-instantiated model or a model name to create one
    if model is None:
        model = SentenceTransformer(model_name)
    embeddings = model.encode(corpus, show_progress_bar=True, convert_to_numpy=True)
    # normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-10)
    return embeddings


def query_top_k(query, model, corpus_embeddings, corpus, k=4):
    q_emb = model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    sims = (corpus_embeddings @ q_emb.T).ravel()
    topk_idx = np.argsort(-sims)[:k]
    return [(idx, float(sims[idx]), corpus[idx]) for idx in topk_idx]


if __name__ == "__main__":
    if not os.path.exists(PDF_PATH):
        print("PDF not found:", PDF_PATH)
        raise SystemExit(1)

    print("Loading pages...")
    pages = load_pages(PDF_PATH)
    print(f"Loaded {len(pages)} pages")

    texts = [p["text"] if isinstance(p, dict) else p for p in pages]
    corpus, metadata = build_corpus(pages)
    print(f"Created {len(corpus)} chunks")

    print("Embedding corpus (this may take a minute)...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    corpus_embeddings = embed_corpus(corpus, model=model)
    print("Embeddings created")

    # sample queries
    queries = [
        "What is this document about?",
        "Summarize the key points",
        "What are the main findings?",
    ]

    for q in queries:
        print("\nQuery:", q)
        results = query_top_k(q, model, corpus_embeddings, corpus, k=4)
        for idx, score, text in results:
            print(f"Score: {score:.4f} | Chunk preview: {text[:200].replace('\n',' ')}...\n")
