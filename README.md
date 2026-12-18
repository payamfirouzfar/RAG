# PDF Question Answering with RAG

<p align="center">
  <img src="https://payamfirouzfar.github.io/assets/RAG.svg" alt="RAG custom 3D project illustration" width="100%" />
</p>


This repository is a hands-on experiment in asking questions about PDF documents. It contains two versions of the retrieval pipeline: one connects retrieved passages to a Groq-hosted language model, while the other performs lightweight local TF-IDF retrieval without downloading a large model.

I used medical and ventilation documents as sample material, but the code can be pointed at other text-based PDFs.

## Two ways to run it

### 1. Local retrieval only

`rag_local.py` finds PDFs in the current directory, extracts their text, splits it into overlapping chunks, and ranks those chunks with a small NumPy TF-IDF implementation.

```bash
pip install -r requirements.txt
python rag_local.py
```

This mode does not call an LLM. It returns relevant passages so you can inspect what retrieval found.

### 2. RAG with Groq

`rag.py` uses:

- `PyPDFLoader` for document loading
- `all-MiniLM-L6-v2` for embeddings
- Chroma for vector search
- maximum marginal relevance retrieval
- a Groq chat model for answers
- page metadata for source display

Set `GROQ_API_KEY` in your environment, update `PDF_FILE_PATH` near the bottom of `rag.py`, and run:

```bash
python rag.py
```

## Other files

- `medical_qa_small.jsonl` — a small set of question-and-answer examples used by the local retriever
- `test_local_rag.py` — tests for the lightweight retrieval functions
- `list_pdfs.py` — helper for listing PDF files
- the included PDFs — sample documents used during development
- `getting_books3` and `raghospital3` — earlier experiment scripts kept for reference

## Important limits

- Scanned PDFs need OCR before either pipeline can retrieve useful text.
- Retrieval can miss relevant passages, and generated answers can still be wrong.
- The default path in `rag.py` is specific to the original Windows setup and must be changed.
- The included health-related material is for technical testing and education, not medical advice.

This is an experimental project rather than a deployed clinical system.
