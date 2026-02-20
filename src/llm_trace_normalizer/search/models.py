
from typing import Any, Dict, List, Optional
from datetime import datetime

from pydantic import BaseModel, Field
import numpy as np


class EmbeddedArtifact(BaseModel):
    """Artifact with corresponding embedding vector."""
    
    artifact_id: str = Field(..., description="ID of the artifact")
    span_id: str = Field(..., description="Span that created this artifact")
    session_id: str = Field(..., description="Session/trace ID")
    embedding: List[float] = Field(..., description="Embedding vector (384-dim for MiniLM)")
    text_preview: str = Field(..., description="Original text that was embedded")
    role: Optional[str] = Field(None, description="Artifact role (user, llm, tool, etc)")
    kind: Optional[str] = Field(None, description="Artifact kind (text, structured, metric, doc_ref)")
    
    class Config:
        json_schema_extra = {
            "description": "Artifact with pre-computed embedding vector"
        }


class SemanticIndex(BaseModel):
    """FAISS-based searchable index of artifact embeddings."""
    
    trace_id: str = Field(..., description="Trace this index was built from")
    session_id: str = Field(..., description="Session this index was built from")
    num_artifacts: int = Field(..., description="Total artifacts indexed")
    embedding_dim: int = Field(..., description="Dimensionality of embeddings (384)")
    model_name: str = Field(..., description="Model used (e.g., all-MiniLM-L6-v2)")
    
    # FAISS index (serialized as bytes when stored)
    index_bytes: bytes = Field(..., description="Serialized FAISS index")
    
    # Metadata mapping
    metadata: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="artifact_id → metadata mappings (position, role, kind, etc)"
    )
    
    # Timing
    built_at: datetime = Field(default_factory=datetime.utcnow)
    build_time_ms: float = Field(..., description="Time to build index in milliseconds")
    
    class Config:
        json_schema_extra = {
            "description": "Complete semantic index ready for similarity search queries"
        }


class SearchResult(BaseModel):
    """Result from semantic similarity search"""
    
    artifact_id: str = Field(..., description="ID of matching artifact")
    span_id: str = Field(..., description="Span that created it")
    session_id: str = Field(..., description="Session/trace ID")
    rank: int = Field(..., description="Rank in results (0=best match)")
    similarity: float = Field(..., description="Similarity score (0-1, higher=better)")
    text_preview: str = Field(..., description="Preview of matched text")
    role: Optional[str] = Field(None, description="Artifact role")
    kind: Optional[str] = Field(None, description="Artifact kind")
    full_artifact: Optional[Dict[str, Any]] = Field(
        None,
        description="Full artifact object if stored in index"
    )
    
    class Config:
        json_schema_extra = {
            "description": "Single result from semantic search query"
        }
