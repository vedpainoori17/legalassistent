from __future__ import annotations
import re
import time
from typing import Optional

from models.schemas import AskResponse, CaseCitation
from services.ollama_service import ollama_service
from services.vector_store import vector_store
from ai.prompts.legal_prompt import build_prompt, DISCLAIMER_TRIGGERS
from utils.config import settings
from utils.logger import logger


class RAGPipeline:

    async def run(
        self,
        question: str,
        topic: Optional[str] = None,
    ) -> AskResponse:
        t0 = time.monotonic()

        # 1. Retrieve relevant cases
        retrieved = vector_store.query(question, top_k=settings.TOP_K_RESULTS)

        # 2. Build prompt with injected context
        prompt = build_prompt(question, retrieved, topic)

        # 3. Generate answer
        raw_answer = await ollama_service.generate(prompt)

        # 4. Parse out any explicit [DISCLAIMER] the model may have added
        answer, disclaimer = self._extract_disclaimer(raw_answer)

        # 5. Check if we should force a disclaimer based on keywords
        if not disclaimer:
            disclaimer = self._check_disclaimer_triggers(question)

        # 6. Map retrieved docs → CaseCitation objects
        citations = [
            CaseCitation(
                case_name=meta.get("case_name", "Unknown Case"),
                topic=meta.get("topic"),
                year=int(meta["year"]) if meta.get("year") else None,
                summary=meta.get("summary", ""),
                relevance_score=score,
            )
            for meta, score in retrieved
        ]

        elapsed_ms = round((time.monotonic() - t0) * 1000)
        logger.info(
            "RAG pipeline: %d citations, %d ms",
            len(citations),
            elapsed_ms,
        )

        return AskResponse(
            answer=answer,
            citations=citations,
            disclaimer=disclaimer,
            topic_detected=topic,
        )

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_disclaimer(text: str) -> tuple[str, Optional[str]]:
        """
        If the model wrapped a disclaimer in [DISCLAIMER]...[/DISCLAIMER],
        extract it; otherwise return the full text with no disclaimer.
        """
        match = re.search(
            r"\[DISCLAIMER\](.*?)\[/DISCLAIMER\]", text, re.DOTALL | re.IGNORECASE
        )
        if match:
            disclaimer = match.group(1).strip()
            clean = re.sub(r"\[DISCLAIMER\].*?\[/DISCLAIMER\]", "", text, flags=re.DOTALL).strip()
            return clean, disclaimer
        return text.strip(), None

    @staticmethod
    def _check_disclaimer_triggers(question: str) -> Optional[str]:
        q_lower = question.lower()
        for trigger in DISCLAIMER_TRIGGERS:
            if trigger in q_lower:
                return (
                    "This topic often requires professional legal advice. "
                    "Please consult a licensed attorney for your specific situation."
                )
        return None


rag_pipeline = RAGPipeline()