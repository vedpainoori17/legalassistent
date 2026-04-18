"""
Prompt engineering for the legal assistant.
Focuses on clarity, empathy, and evidence-backed responses.
"""
from __future__ import annotations
from typing import List, Tuple, Optional


DISCLAIMER_TRIGGERS = [
    "criminal",
    "arrested",
    "custody",
    "divorce",
    "custody battle",
    "deported",
    "immigration",
    "bankruptcy",
    "sue",
    "lawsuit",
    "court",
    "charged with",
    "restraining order",
]

_SYSTEM_CONTEXT = """You are LexAI, an empathetic and knowledgeable AI legal assistant. 
Your role is to help individuals understand their legal rights and options based on established case law.

Guidelines:
- Respond in clear, plain English. Avoid unnecessary legal jargon.
- Be calm, supportive, and non-judgmental. Many users are stressed.
- Always ground your answer in the provided case references when possible.
- Never claim to be a licensed attorney.
- If the situation is complex or high-stakes, recommend consulting a licensed attorney.
- Structure your answer: brief overview → key points → what the user can do → when to get a lawyer.
- If you must add a disclaimer, wrap it in [DISCLAIMER]...[/DISCLAIMER] tags."""


def build_prompt(
    question: str,
    retrieved_cases: List[Tuple[dict, float]],
    topic: Optional[str] = None,
) -> str:
    context_blocks = _format_cases(retrieved_cases)
    topic_hint = f"\nThe user has indicated this may relate to: {topic}." if topic else ""

    prompt = f"""{_SYSTEM_CONTEXT}
{topic_hint}

--- RELEVANT CASE LAW ---
{context_blocks}
--- END CASE LAW ---

User question: {question}

Provide a helpful, empathetic, and legally-grounded response. Reference the cases above where relevant."""

    return prompt


def _format_cases(cases: List[Tuple[dict, float]]) -> str:
    if not cases:
        return "No directly relevant cases found. Answer from general legal knowledge."

    lines = []
    for i, (meta, score) in enumerate(cases, 1):
        name = meta.get("case_name", "Unknown Case")
        year = meta.get("year", "")
        topic = meta.get("topic", "")
        summary = meta.get("summary", "")
        year_str = f" ({year})" if year else ""
        lines.append(
            f"{i}. {name}{year_str} [{topic}] — relevance {score:.0%}\n   {summary}"
        )
    return "\n\n".join(lines)