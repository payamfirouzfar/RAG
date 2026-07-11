#!/usr/bin/env python3
"""
PDF Question-Answering System using Groq and LangChain RAG
"""

import os
import sys
from typing import List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

if sys.stdout.encoding is None or sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Core LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# Minimum average characters per page before we warn that the PDF is likely
# scanned/image-based and won't have usable extractable text.
MIN_CHARS_PER_PAGE = 200


class PDFQuestionAnsweringGroq:
    """
    A complete PDF Question-Answering system using Groq and RAG.
    """

    def __init__(self, groq_api_key: str, model_name: str = "llama-3.3-70b-versatile"):
        """Initialize with Groq API key"""
        os.environ["GROQ_API_KEY"] = groq_api_key

        print("🧠 Loading embedding model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

        self.llm = ChatGroq(
            model_name=model_name,
            temperature=0,
            max_tokens=1024,
            timeout=None,
            max_retries=2
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        self.vectorstore = None
        self.retriever = None
        self.rag_chain = None
        self.loaded_documents = []

        self.system_prompt = (
            "You are an assistant for question-answering tasks over a specific document. "
            "Answer ONLY using the retrieved context below. "
            "If the context does not contain the answer, say clearly that the document "
            "does not cover it — do not use outside knowledge and do not guess. "
            "Be concise (three sentences maximum) and always cite the page number(s) "
            "the information came from, using the 'page' value shown in the context.\n\n"
            "Context:\n{context}"
        )

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("human", "{input}"),
        ])
        print("✅ Groq LLM initialized!")

    def load_pdf(self, file_path: str) -> List[Document]:
        """Load a single PDF file and validate it has usable text"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        if not file_path.lower().endswith('.pdf'):
            raise ValueError(f"File must be a PDF: {file_path}")

        print(f"📄 Loading PDF: {os.path.basename(file_path)}")
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        print(f"✅ Loaded {len(documents)} pages")

        total_chars = sum(len(d.page_content.strip()) for d in documents)
        avg_chars = total_chars / max(len(documents), 1)
        if avg_chars < MIN_CHARS_PER_PAGE:
            print(
                f"⚠️  Warning: only {total_chars} characters extracted across "
                f"{len(documents)} page(s) (avg {avg_chars:.0f} chars/page). "
                "This PDF is likely scanned/image-based and has little or no "
                "extractable text — answers will be unreliable. Consider running "
                "OCR on it first, or pointing PDF_FILE_PATH at a text-based PDF."
            )
        return documents

    def create_vectorstore(self, documents: List[Document]) -> None:
        """Create vector store from documents"""
        print("🔪 Splitting documents into chunks...")
        splits = self.text_splitter.split_documents(documents)
        print(f"📝 Created {len(splits)} document chunks")

        print("🔍 Creating vector store with embeddings...")
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings
        )
        self.loaded_documents = documents
        print("✅ Vector store created!")

    def setup_rag_chain(self) -> None:
        """Set up RAG chain"""
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 6, "fetch_k": 20, "lambda_mult": 0.5}
        )
        question_answer_chain = create_stuff_documents_chain(self.llm, self.prompt)
        self.rag_chain = create_retrieval_chain(self.retriever, question_answer_chain)
        print("🔗 RAG chain setup complete!")

    def ask_question(self, question: str) -> Dict[str, Any]:
        """Ask a question about the PDF"""
        print(f"\n❓ Question: {question}")
        result = self.rag_chain.invoke({"input": question})
        return result

    def print_answer(self, result: Dict[str, Any]) -> None:
        """Print the answer nicely"""
        print("\n" + "=" * 60)
        print("🚀 GROQ ANSWER:")
        print("=" * 60)
        print(result["answer"])

        if result.get("context"):
            print("\n" + "=" * 60)
            print("📄 SOURCES:")
            print("=" * 60)
            for i, doc in enumerate(result["context"], 1):
                page = doc.metadata.get('page')
                page_display = page + 1 if isinstance(page, int) else 'Unknown'
                print(f"\nSource {i}:")
                print(f"📍 Page: {page_display}")
                print(f"📁 File: {os.path.basename(doc.metadata.get('source', 'Unknown'))}")
                print(f"📝 Content Preview: {doc.page_content[:200]}...")
                print("-" * 50)


def main():
    # ===== CONFIGURATION =====
    # Prefer an env var so the key is never committed to source; falls back to
    # the literal string below only if GROQ_API_KEY isn't set in the environment.
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "REPLACE_WITH_YOUR_GROQ_API_KEY")
    PDF_FILE_PATH = "C:/Users/Payam/Desktop/RAG/whoventil.pdf"
    QUESTIONS = [
        "What is this document about?",
        "Summarize the key points",
        "What natural ventilation strategies does it recommend for infection control?",
        "What are the risks of poor ventilation in health-care settings?",
    ]
    # =========================

    if GROQ_API_KEY == "REPLACE_WITH_YOUR_GROQ_API_KEY":
        print("❌ Error: set the GROQ_API_KEY environment variable before running.")
        return

    try:
        print("🔧 Initializing PDF QA System with Groq...")
        pdf_qa = PDFQuestionAnsweringGroq(GROQ_API_KEY)

        documents = pdf_qa.load_pdf(PDF_FILE_PATH)
        pdf_qa.create_vectorstore(documents)
        pdf_qa.setup_rag_chain()

        for question in QUESTIONS:
            result = pdf_qa.ask_question(question)
            pdf_qa.print_answer(result)

    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()
