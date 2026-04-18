from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field, validator


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1200)
    topic: Optional[str] = Field(
        None, description="Optional legal topic filter")
    session_id: Optional[str] = Field(
        None, description="Client-side session ID for context")

    @validator("question")
    def no_empty_question(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()


class CaseCitation(BaseModel):
    case_name: str
    topic: Optional[str] = None
    year: Optional[int] = None
    summary: str
    relevance_score: Optional[float] = None


class AskResponse(BaseModel):
    answer: str
    citations: List[CaseCitation] = []
    disclaimer: Optional[str] = None
    topic_detected: Optional[str] = None


class CaseRecord(BaseModel):
    id: str
    case_name: str
    topic: str
    year: Optional[int] = None
    summary: str
    full_text: Optional[str] = None


class CasesResponse(BaseModel):
    cases: List[CaseRecord]
    total: int


class HealthResponse(BaseModel):
    status: str
    version: str
    ollama_reachable: bool
    db_reachable: bool
