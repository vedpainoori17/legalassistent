"""
ai/retrieval/retriever.py
==========================
Higher-level retrieval logic built on top of VectorStoreService.
Handles topic-based pre-filtering and score thresholding.
"""
from __future__ import annotations
from typing import List, Tuple, Optional

from services.vector_store import vector_store
from utils.config import settings
from utils.logger import logger

MIN_RELEVANCE_SCORE = 0.25  # discard very low-relevance hits


class LegalRetriever:

    def retrieve(
        self,
        query: str,
        topic: Optional[str] = None,
        top_k: int | None = None,
    ) -> List[Tuple[dict, float]]:
        k = top_k or settings.TOP_K_RESULTS

        # Augment query with topic hint for better semantic matching
        augmented = f"{topic}: {query}" if topic else query

        results = vector_store.query(augmented, top_k=k * 2)  # over-fetch, then filter

        # Filter by minimum score
        filtered = [(meta, score) for meta, score in results if score >= MIN_RELEVANCE_SCORE]

        # If topic is set, boost same-topic results
        if topic:
            same_topic = [
                (m, s) for m, s in filtered
                if topic.lower() in m.get("topic", "").lower()
            ]
            other = [
                (m, s) for m, s in filtered
                if topic.lower() not in m.get("topic", "").lower()
            ]
            filtered = (same_topic + other)[:k]
        else:
            filtered = filtered[:k]

        logger.debug("Retriever: %d results for query (topic=%s)", len(filtered), topic)
        return filtered


retriever = LegalRetriever()