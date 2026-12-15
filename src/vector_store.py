"""ChromaDB + LangChain retrieval (RAG) layer for JOBIFY resumes."""

from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_config

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
MIN_CHUNK_WORDS = 8
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
_TOKEN_RE = re.compile(r"[a-z0-9\+\#\.]{2,}", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z0-9\+\#\.]+")
_HEADING_ONLY_RE = re.compile(
    r"^(?:professional\s+|technical\s+|academic\s+|personal\s+|key\s+|work\s+|internship\s+)?"
    r"(?:summary|profile|objective|about\s+me|skills|core\s+competencies|tech\s+stack|technologies|"
    r"experience|internships?|projects?|education|certifications?|licenses?|achievements?|awards?|"
    r"publications?|languages?|interests?|references?|contact(?:\s+details)?)"
    r"(?:\s*[&/,]\s*(?:skills|projects?|achievements?|awards?|certifications?|licenses?|experience|education))*"
    r"\s*:?$",
    re.IGNORECASE,
)


def is_substantive_chunk(text: str) -> bool:
    """Reject empty strings, standalone section headings, and chunks under MIN_CHUNK_WORDS words."""
    clean = (text or "").strip()
    if not clean:
        return False

    non_heading_lines: list[str] = []
    for line in clean.splitlines():
        stripped = line.strip(" -*\t")
        if not stripped:
            continue
        # Reject standalone section headings or all-caps header lines without sentence content.
        is_caps_heading = stripped.upper() == stripped and any(c.isalpha() for c in stripped) and len(stripped.split()) <= 6
        if _HEADING_ONLY_RE.match(stripped) or is_caps_heading:
            continue
        non_heading_lines.append(stripped)

    if not non_heading_lines:
        return False

    content_words = _WORD_RE.findall(" ".join(non_heading_lines))
    return len(content_words) >= MIN_CHUNK_WORDS


class _ChromaDefaultEmbeddings(Embeddings):
    """LangChain Embeddings adapter around Chroma's default local ONNX embedder."""

    def __init__(self, ef: Any) -> None:
        self._ef = ef

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._ef(list(texts))
        return [[float(val) for val in vec] for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vectors = self._ef([text])
        return [float(val) for val in vectors[0]]


class _LocalHashEmbeddings(Embeddings):
    """Deterministic L2-normalized local n-gram embeddings for strict offline fallback."""

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        low = text.lower()
        tokens = _TOKEN_RE.findall(low)
        # Mix word tokens and 3-char trigrams so partial aliases stay close.
        features = list(tokens)
        for token in tokens:
            if len(token) >= 4:
                features.extend(token[i : i + 3] for i in range(len(token) - 2))
        for feat in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


# Cache active index state so retrieve(query, k=3) works seamlessly across modules.
_ACTIVE_STATE: dict[str, Any] = {
    "store": None,
    "info": None,
    "persist_directory": None,
    "collection_name": None,
}


def _resume_hash(resume_text: str) -> str:
    return hashlib.sha256(resume_text.encode("utf-8")).hexdigest()[:16]


def collection_name_for_resume(resume_text: str) -> str:
    """Return a deterministic Chroma collection name derived from the resume text hash."""
    return f"jobify_resume_{_resume_hash(resume_text)}"


def _split_resume_text(resume_text: str) -> list[Document]:
    """Split resume text into overlapping LangChain Documents."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = [chunk.strip() for chunk in splitter.split_text(resume_text) if chunk.strip()]
    digest = _resume_hash(resume_text)
    return [
        Document(
            page_content=chunk,
            metadata={"chunk_index": idx, "resume_hash": digest},
        )
        for idx, chunk in enumerate(chunks)
    ]


_OFFLINE_EMBEDDER_CACHE: tuple[Embeddings, str] | None = None


def _get_offline_embeddings() -> tuple[Embeddings, str]:
    """Return Chroma's default local ONNX embedder, or hashed fallback if offline without weights."""
    global _OFFLINE_EMBEDDER_CACHE
    if _OFFLINE_EMBEDDER_CACHE is not None:
        return _OFFLINE_EMBEDDER_CACHE

    try:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        ef = DefaultEmbeddingFunction()
        # Probe once to verify ONNX weights are available locally before creating the collection.
        ef(["jobify warmup"])
        _OFFLINE_EMBEDDER_CACHE = (_ChromaDefaultEmbeddings(ef), "chroma-default-onnx-minilm")
    except Exception:
        _OFFLINE_EMBEDDER_CACHE = (_LocalHashEmbeddings(), "local-hash-offline")
    return _OFFLINE_EMBEDDER_CACHE


def _resolve_embeddings(
    use_gemini: bool | None = None,
) -> tuple[Embeddings, str, bool]:
    """Choose GoogleGenerativeAIEmbeddings when GEMINI_API_KEY is valid, else offline local."""
    config = get_config()
    raw_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_allowed = config.gemini_configured if use_gemini is None else (use_gemini and config.gemini_configured)

    if gemini_allowed and raw_key and raw_key != "your_gemini_api_key_here":
        embed_model = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL
        try:
            gemini_emb = GoogleGenerativeAIEmbeddings(model=embed_model, api_key=raw_key)
            return gemini_emb, embed_model, True
        except Exception:
            pass

    offline_emb, offline_name = _get_offline_embeddings()
    return offline_emb, offline_name, False


def _create_chroma_store(
    collection_name: str,
    persist_dir: str,
    embeddings: Embeddings,
    metadata: dict[str, Any],
    documents: list[Document],
    rebuild: bool,
) -> Chroma:
    """Create or reuse a persisted LangChain Chroma collection with cosine similarity."""
    client = chromadb.PersistentClient(path=persist_dir)

    if rebuild:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    store = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
        collection_metadata=metadata,
    )

    if rebuild and documents:
        ids = [f"{metadata['resume_hash']}_{doc.metadata['chunk_index']}" for doc in documents]
        store.add_documents(documents=documents, ids=ids)

    return store


def build_index(
    resume_text: str,
    *,
    persist_directory: str | None = None,
    use_gemini: bool | None = None,
) -> dict[str, Any]:
    """Split, embed, and persist resume chunks in ChromaDB, reusing identical resume collections."""
    cleaned = (resume_text or "").strip()
    if not cleaned:
        info = {
            "chunk_count": 0,
            "embedding_model": "none",
            "collection_name": "",
            "reused": False,
        }
        _ACTIVE_STATE.update(
            {"store": None, "info": info, "persist_directory": persist_directory, "collection_name": ""}
        )
        return info

    config = get_config()
    persist_dir = str(Path(persist_directory or config.chroma_persist_dir).resolve())
    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    resume_digest = _resume_hash(cleaned)
    collection_name = collection_name_for_resume(cleaned)
    documents = _split_resume_text(cleaned)
    embeddings, embedding_model, is_gemini = _resolve_embeddings(use_gemini=use_gemini)

    client = chromadb.PersistentClient(path=persist_dir)
    existing_count = 0
    existing_meta: dict[str, Any] = {}
    try:
        existing_col = client.get_collection(name=collection_name)
        existing_count = existing_col.count()
        existing_meta = existing_col.metadata or {}
    except Exception:
        existing_count = 0

    # Reuse the existing collection only if the resume hash and embedding model match.
    can_reuse = (
        existing_count > 0
        and existing_meta.get("resume_hash") == resume_digest
        and existing_meta.get("embedding_model") == embedding_model
    )

    col_metadata = {
        "hnsw:space": "cosine",
        "resume_hash": resume_digest,
        "embedding_model": embedding_model,
    }

    try:
        store = _create_chroma_store(
            collection_name=collection_name,
            persist_dir=persist_dir,
            embeddings=embeddings,
            metadata=col_metadata,
            documents=documents,
            rebuild=not can_reuse,
        )
        chunk_count = existing_count if can_reuse else len(documents)
    except Exception:
        # Never crash on Gemini embedding API errors (network, quota, or model mismatch).
        if not is_gemini:
            raise
        offline_emb, embedding_model = _get_offline_embeddings()
        col_metadata["embedding_model"] = embedding_model
        can_reuse = (
            existing_count > 0
            and existing_meta.get("resume_hash") == resume_digest
            and existing_meta.get("embedding_model") == embedding_model
        )
        store = _create_chroma_store(
            collection_name=collection_name,
            persist_dir=persist_dir,
            embeddings=offline_emb,
            metadata=col_metadata,
            documents=documents,
            rebuild=not can_reuse,
        )
        chunk_count = existing_count if can_reuse else len(documents)

    info = {
        "chunk_count": chunk_count,
        "embedding_model": embedding_model,
        "collection_name": collection_name,
        "reused": can_reuse,
    }
    _ACTIVE_STATE.update(
        {
            "store": store,
            "info": info,
            "persist_directory": persist_dir,
            "collection_name": collection_name,
        }
    )
    return info


def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Retrieve the top-k matching resume chunks with normalized cosine similarity scores."""
    cleaned_query = (query or "").strip()
    store: Chroma | None = _ACTIVE_STATE.get("store")
    if not cleaned_query or store is None or k <= 0:
        return []

    total_docs = store._collection.count() if hasattr(store, "_collection") and store._collection else 0
    if total_docs == 0:
        return []

    # Fetch extra candidates so filtering out short/heading chunks still yields up to k hits.
    effective_k = min(max(k * 3, k + 5), total_docs)
    try:
        results = store.similarity_search_with_score(cleaned_query, k=effective_k)
    except Exception:
        # If live Gemini query embedding fails offline or over quota, rebuild with offline fallback.
        info = _ACTIVE_STATE.get("info") or {}
        if info.get("embedding_model") not in ("chroma-default-onnx-minilm", "local-hash-offline"):
            offline_emb, offline_name = _get_offline_embeddings()
            persist_dir = _ACTIVE_STATE.get("persist_directory")
            collection_name = _ACTIVE_STATE.get("collection_name")
            if persist_dir and collection_name:
                existing = store.get(include=["documents", "metadatas"])
                docs = [
                    Document(page_content=text, metadata=meta or {})
                    for text, meta in zip(existing.get("documents") or [], existing.get("metadatas") or [])
                ]
                col_meta = {
                    "hnsw:space": "cosine",
                    "resume_hash": collection_name.replace("jobify_resume_", ""),
                    "embedding_model": offline_name,
                }
                store = _create_chroma_store(
                    collection_name=collection_name,
                    persist_dir=persist_dir,
                    embeddings=offline_emb,
                    metadata=col_meta,
                    documents=docs,
                    rebuild=True,
                )
                _ACTIVE_STATE["store"] = store
                _ACTIVE_STATE["info"] = {
                    **info,
                    "embedding_model": offline_name,
                    "reused": False,
                }
                results = store.similarity_search_with_score(cleaned_query, k=effective_k)
            else:
                return []
        else:
            return []

    formatted: list[dict[str, Any]] = []
    for doc, distance in results:
        if not is_substantive_chunk(doc.page_content):
            continue
        # With hnsw:space="cosine", distance = 1 - cosine_similarity.
        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
        formatted.append(
            {
                "text": doc.page_content,
                "score": round(similarity, 4),
                "chunk_index": doc.metadata.get("chunk_index", 0),
            }
        )
        if len(formatted) >= k:
            break
    return formatted


def get_active_index_info() -> dict[str, Any] | None:
    """Return metadata for the currently active ChromaDB resume index, if built."""
    info = _ACTIVE_STATE.get("info")
    return dict(info) if isinstance(info, dict) else None


def clear_index_state() -> None:
    """Reset module-level active vector store references."""
    _ACTIVE_STATE.update(
        {"store": None, "info": None, "persist_directory": None, "collection_name": None}
    )


def delete_active_collection(
    collection_name: str | None = None,
    persist_directory: str | None = None,
) -> None:
    """Delete the active resume's ChromaDB collection from disk and reset index state."""
    target_collection = collection_name or _ACTIVE_STATE.get("collection_name")
    target_dir = persist_directory or _ACTIVE_STATE.get("persist_directory") or get_config().chroma_persist_dir
    if target_collection and target_dir:
        try:
            client = chromadb.PersistentClient(path=str(Path(target_dir).resolve()))
            client.delete_collection(name=str(target_collection))
        except Exception:
            pass
    clear_index_state()
