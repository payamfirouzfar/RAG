"""
Local RAG retrieval-only mode (TF-IDF) to avoid large model downloads.
This script loads PDFs, adds a small medical QA JSONL, builds a TF-IDF index,
and retrieves top chunks for queries. No heavy `torch`/HuggingFace models needed.
"""
from pypdf import PdfReader
import numpy as np
import os
import json

PDF_PATH = None
CHUNK_SIZE = 600
CHUNK_OVERLAP = 200
TOP_K = 4
MAX_PAGE_CHARS = 200_000


def load_pages(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            print(f"Warning: failed to extract text from {pdf_path} page {i}: {e}")
            continue
        pages.append({"page": i, "text": text, "source": os.path.basename(pdf_path)})
    return pages


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    if not text:
        return []
    # defensive truncation to avoid MemoryError on extremely large pages
    if len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS]
    start = 0
    length = len(text)
    step = max(chunk_size - overlap, 1)
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end]
        try:
            chunks.append(chunk)
        except MemoryError:
            print("Warning: MemoryError while appending chunk; stopping further chunking")
            break
        start += step
    return chunks


def build_corpus(pages):
    corpus = []
    metadatas = []
    for p in pages:
        chunks = chunk_text(p["text"]) if isinstance(p, dict) else chunk_text(p)
        for c in chunks:
            corpus.append(c)
            metadatas.append({"page": p.get("page", None), "source": p.get("source", "unknown")})
    return corpus, metadatas


def load_medical_qa(jsonl_path="medical_qa_small.jsonl"):
    docs = []
    metas = []
    if not os.path.exists(jsonl_path):
        return docs, metas
    with open(jsonl_path, 'r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                import json
                obj = json.loads(line)
                q = obj.get('question', '')
                a = obj.get('answer', '')
                text = f"Q: {q}\nA: {a}"
                docs.append(text)
                metas.append({"page": None, "source": os.path.basename(jsonl_path)})
            except Exception:
                continue
    return docs, metas


def build_tfidf_index(docs, max_features=20000):
    # Simple TF-IDF index implementation (no external deps).
    # Tokenize on whitespace and lowercase.
    tokenized = [d.lower().split() for d in docs]
    vocab = {}
    for tokens in tokenized:
        for t in tokens:
            if t not in vocab:
                vocab[t] = len(vocab)
    V = len(vocab)
    N = len(docs)
    # term-frequency matrix
    tf = np.zeros((N, V), dtype=np.float32)
    df = np.zeros((V,), dtype=np.float32)
    for i, tokens in enumerate(tokenized):
        for t in tokens:
            j = vocab[t]
            tf[i, j] += 1.0
        for t in set(tokens):
            df[vocab[t]] += 1.0
    # compute idf
    idf = np.log((1 + N) / (1 + df)) + 1.0
    # tf-idf
    tf_idf = tf * idf
    # normalize rows
    norms = np.linalg.norm(tf_idf, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    tf_idf = tf_idf / norms
    index = {
        'vocab': vocab,
        'idf': idf,
        'tf_idf': tf_idf,
        'docs': docs,
    }
    return index


def retrieve_tfidf(query, index, k=TOP_K):
    q_tokens = query.lower().split()
    vocab = index['vocab']
    V = len(vocab)
    q_tf = np.zeros((V,), dtype=np.float32)
    for t in q_tokens:
        if t in vocab:
            q_tf[vocab[t]] += 1.0
    if q_tf.sum() == 0:
        return []
    q_tf_idf = q_tf * index['idf']
    q_norm = np.linalg.norm(q_tf_idf)
    if q_norm == 0:
        return []
    q_vec = q_tf_idf / q_norm
    sims = index['tf_idf'] @ q_vec
    topk_idx = np.argsort(-sims)[:k]
    return [(int(idx), float(sims[idx]), index['docs'][idx]) for idx in topk_idx]


def format_context(results, metadatas):
    parts = []
    for idx, score, text in results:
        md = metadatas[idx]
        parts.append(f"(Page {md.get('page', 'unknown')}) {text}")
    return "\n---\n".join(parts)


def main():
    # discover PDFs in the current workspace
    pdfs = [f for f in os.listdir('.') if f.lower().endswith('.pdf')]
    if not pdfs:
        print("No PDF files found in the workspace")
        return

    print("Loading PDF pages...")
    pages = []
    for p in pdfs:
        try:
            pgs = load_pages(p)
            pages.extend(pgs)
            print(f"  Loaded {len(pgs)} pages from {p}")
        except Exception as e:
            print(f"  Failed to load {p}: {e}")

    print(f"Total pages loaded: {len(pages)}")

    corpus, metadatas = build_corpus(pages)
    # add medical QA docs into corpus
    qa_docs, qa_metas = load_medical_qa()
    corpus.extend(qa_docs)
    metadatas.extend(qa_metas)

    print(f"Created {len(corpus)} chunks/documents")
    if len(corpus) == 0:
        print("No chunks to process")
        return

    print("Building TF-IDF index (retrieval-only mode)...")
    index = build_tfidf_index(corpus)

    QUESTIONS = [
        "What causes tuberculosis?",
        "What are common symptoms of influenza?",
        "How is diabetes classified?",
        "What is herd immunity?",
    ]

    for q in QUESTIONS:
        print("\n❓ Question:", q)
        results = retrieve_tfidf(q, index, k=TOP_K)
        if not results:
            print("No relevant documents found.")
            continue
        print("Top retrieved chunks:")
        for idx, score, text in results:
            md = metadatas[idx]
            print(f"- score={score:.3f} source={md.get('source')} page={md.get('page')}: {text[:200].replace('\n',' ')}")

if __name__ == "__main__":
    main()
