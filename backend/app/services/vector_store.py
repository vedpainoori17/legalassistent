"""
Vector store abstraction.
Set VECTOR_STORE=chroma (default) or VECTOR_STORE=faiss in .env.
"""
from __future__ import annotations
import os
from typing import List, Tuple

from utils.config import settings
from utils.logger import logger


class VectorStoreService:
    """
    Wraps Chroma or FAISS behind a unified interface.
    Methods:
        add_documents(texts, metadatas, ids)
        query(query_text, top_k) -> List[Tuple[metadata_dict, score]]
    """

    def __init__(self):
        self._store_type = settings.VECTOR_STORE.lower()
        self._collection = None
        self._embedding_fn = None
        self._faiss_index = None
        self._faiss_metadata: list[dict] = []
        self._initialised = False

    # ── Initialisation ─────────────────────────────────────────────────────────

    def init(self) -> None:
        """Call once on startup after imports are available."""
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
        self._model = SentenceTransformer(settings.EMBEDDING_MODEL)

        if self._store_type == "chroma":
            self._init_chroma()
        else:
            self._init_faiss()

        self._initialised = True
        logger.info("Vector store (%s) ready.", self._store_type)

    def _init_chroma(self) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = client.get_or_create_collection(
            name="legal_cases",
            metadata={"hnsw:space": "cosine"},
        )

    def _init_faiss(self) -> None:
        import faiss, pickle, numpy as np

        dim = self._model.get_sentence_embedding_dimension()
        index_path = settings.FAISS_INDEX_PATH
        meta_path = index_path + ".meta.pkl"

        if os.path.exists(index_path):
            self._faiss_index = faiss.read_index(index_path)
            with open(meta_path, "rb") as f:
                self._faiss_metadata = pickle.load(f)
            logger.info("FAISS index loaded (%d vectors).", self._faiss_index.ntotal)
        else:
            self._faiss_index = faiss.IndexFlatIP(dim)  # inner product (cosine after normalise)
            self._faiss_metadata = []
            logger.info("New FAISS index created (dim=%d).", dim)

    # ── Public interface ───────────────────────────────────────────────────────

    def add_documents(
        self,
        texts: List[str],
        metadatas: List[dict],
        ids: List[str],
    ) -> None:
        if not self._initialised:
            self.init()
        embeddings = self._embed(texts)
        if self._store_type == "chroma":
            self._collection.upsert(
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
            )
        else:
            self._faiss_add(embeddings, metadatas)

    def query(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> List[Tuple[dict, float]]:
        if not self._initialised:
            self.init()
        q_emb = self._embed([query_text])
        if self._store_type == "chroma":
            return self._chroma_query(q_emb[0], top_k)
        return self._faiss_query(q_emb[0], top_k)

    # ── Internals ──────────────────────────────────────────────────────────────

    def _embed(self, texts: List[str]) -> List[List[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return vecs.tolist()

    def _chroma_query(
        self, embedding: List[float], top_k: int
    ) -> List[Tuple[dict, float]]:
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["metadatas", "distances"],
        )
        out = []
        for meta, dist in zip(
            results["metadatas"][0], results["distances"][0]
        ):
            score = 1.0 - dist  # cosine distance → similarity
            out.append((meta, round(score, 4)))
        return out

    def _faiss_add(self, embeddings: List[List[float]], metadatas: List[dict]) -> None:
        import faiss, numpy as np, pickle

        arr = np.array(embeddings, dtype="float32")
        self._faiss_index.add(arr)
        self._faiss_metadata.extend(metadatas)

        os.makedirs(os.path.dirname(settings.FAISS_INDEX_PATH), exist_ok=True)
        faiss.write_index(self._faiss_index, settings.FAISS_INDEX_PATH)
        with open(settings.FAISS_INDEX_PATH + ".meta.pkl", "wb") as f:
            pickle.dump(self._faiss_metadata, f)

    def _faiss_query(
        self, embedding: List[float], top_k: int
    ) -> List[Tuple[dict, float]]:
        import numpy as np

        arr = np.array([embedding], dtype="float32")
        scores, indices = self._faiss_index.search(arr, top_k)
        out = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            out.append((self._faiss_metadata[idx], round(float(score), 4)))
        return out


vector_store = VectorStoreService()