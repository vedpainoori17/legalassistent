from sqlalchemy import Column, Integer, String, Text, Float, DateTime, func
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class LegalCase(Base):
    __tablename__ = "legal_cases"

    id = Column(Integer, primary_key=True, index=True)
    case_name = Column(String(512), nullable=False, index=True)
    topic = Column(String(128), nullable=False, index=True)
    year = Column(Integer, nullable=True)
    summary = Column(Text, nullable=False)
    full_text = Column(Text, nullable=True)
    embedding_id = Column(String(256), nullable=True, unique=True)  # foreign key to vector store
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class QueryLog(Base):
    """
    Stores only sanitised metadata — never raw user text.
    Topic + approximate length only, for debugging.
    """
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, index=True)
    topic_detected = Column(String(128), nullable=True)
    question_length = Column(Integer, nullable=False)  # length only — no content
    response_time_ms = Column(Float, nullable=True)
    num_citations = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())