import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)

from src.models.model import get_embed_model

load_dotenv()


CHROMA_PATH = "./chroma_langchain_db"
COLLECTION_NAME = "rag-chroma"


def create_vectorstore():
    """
    Create or load a Chroma vector store using a HYBRID chunking strategy:
    1. Structure-aware (Markdown headers)
    2. Token-aware recursive fallback
    """

    # ─────────────────────────────────────────────
    # 1️⃣ Load existing vector store if present
    # ─────────────────────────────────────────────
    if os.path.exists(CHROMA_PATH):
        print("Loading existing vector store...")
        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=get_embed_model(),
            collection_name=COLLECTION_NAME,
        )
        return vectorstore.as_retriever()

    print("Creating new vector store with hybrid chunking...")

    # ─────────────────────────────────────────────
    # 2️⃣ Load technical documents
    # ─────────────────────────────────────────────
    urls = [
        "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
        "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
    ]

    raw_docs = []
    for url in urls:
        loader = WebBaseLoader(url)
        raw_docs.extend(loader.load())

    # ─────────────────────────────────────────────
    # 3️⃣ Header-aware semantic splitting
    # ─────────────────────────────────────────────
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ]
    )

    semantic_docs = []
    for doc in raw_docs:
        semantic_docs.extend(
            header_splitter.split_text(doc.page_content)
        )

    # ─────────────────────────────────────────────
    # 4️⃣ Recursive token-based fallback splitting
    # ─────────────────────────────────────────────
    recursive_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500,
        chunk_overlap=75,
    )

    final_chunks = recursive_splitter.split_documents(semantic_docs)

    # ─────────────────────────────────────────────
    # 5️⃣ Create Chroma vector store
    # ─────────────────────────────────────────────
    vectorstore = Chroma.from_documents(
        documents=final_chunks,
        embedding=get_embed_model(),
        persist_directory=CHROMA_PATH,
        collection_name=COLLECTION_NAME,
    )

    print(f"Vector store created with {len(final_chunks)} chunks.")
    return vectorstore.as_retriever()


def get_retriever():
    """
    Lazy retriever loader.
    Ensures vector store is only created/loaded when needed.
    """
    return create_vectorstore()
