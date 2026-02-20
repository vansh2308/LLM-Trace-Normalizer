from typing import Any, Dict, List, Optional
from datetime import datetime

from pydantic import BaseModel, Field


class Span(BaseModel):
    """Represents a single executed step in the execution tree."""
    
    span_id: str = Field(..., description="Unique identifier for this span")
    session_id: str = Field(..., description="Session/trace this span belongs to")
    parent_span_id: Optional[str] = Field(
        None, 
        description="Parent span ID (null only for root USER span)"
    )
    
    # Classification
    type: str = Field(
        ..., 
        description="Span kind: USER|LLM|TOOL|CONTROL|AGENT|IO|STATE"
    )
    span_type: str = Field(
        "unknown",
        description="Operational mode: planning|retrieval|execution|verification|finalization|unknown"
    )
    
    # Identification & Metadata
    name: str = Field(..., description="Tool/model/step label")
    
    # Timing (Unix milliseconds)
    start_ts: int = Field(..., description="Start timestamp (Unix ms)")
    end_ts: int = Field(..., description="End timestamp (Unix ms)")
    
    # Execution status
    status: str = Field(..., description="ok|error|timeout")
    
    # Stable attributes only
    attributes: Dict[str, Any] = Field(
        default_factory=dict,
        description="model, tool, tokens, latency_ms only (no text)"
    )
    
    # Optional: error information
    error: Optional[Dict[str, Any]] = Field(None, description="Error details if status=error")
    
    class Config:
        json_schema_extra = {
            "example": {
                "span_id": "span_001",
                "session_id": "session_001",
                "parent_span_id": None,
                "type": "USER",
                "span_type": "execution",
                "name": "user_question",
                "start_ts": 1708332600000,
                "end_ts": 1708332600500,
                "status": "ok",
                "attributes": {}
            }
        }
    
    @property
    def duration_ms(self) -> float:
        """Calculate span duration in milliseconds."""
        return float(self.end_ts - self.start_ts)
    
    def dict_json_compatible(self) -> Dict[str, Any]:
        """Convert to JSON-compatible dict."""
        return self.model_dump(exclude_none=True)


class Artifact(BaseModel):
    """Represents a human-meaningful payload (semantic unit)."""
    
    artifact_id: str = Field(..., description="Unique identifier for this artifact")
    session_id: str = Field(..., description="Session this artifact belongs to")
    created_by_span: str = Field(..., description="Span ID that created this artifact")
    
    # Classification
    kind: str = Field(
        ..., 
        description="text|structured|metric|doc_ref"
    )
    role: str = Field(
        ...,
        description="user_input|agent_output|plan|query|retrieved_doc|critique|tool_output"
    )
    
    # Payload storage
    payload_ref: str = Field(
        ...,
        description="Blob storage pointer (don't inline large text). Format: blob://id or direct content"
    )
    preview: str = Field(
        ...,
        description="Short text for UI/debug (<=1KB)"
    )
    
    # Searchable attributes
    attributes: Dict[str, Any] = Field(
        default_factory=dict,
        description="language, asr_confidence, etc."
    )
    
    # Metadata
    created_at: Optional[datetime] = Field(None, description="When artifact was created")
    
    class Config:
        json_schema_extra = {
            "example": {
                "artifact_id": "artifact_001",
                "session_id": "session_001",
                "created_by_span": "span_001",
                "kind": "text",
                "role": "user_input",
                "payload_ref": "blob://abc123",
                "preview": "What is machine learning?",
                "attributes": {"language": "en"}
            }
        }
    
    def dict_json_compatible(self) -> Dict[str, Any]:
        """Convert to JSON-compatible dict."""
        d = self.model_dump(exclude_none=True)
        # Ensure datetime is ISO format string
        if isinstance(d.get("created_at"), datetime):
            d["created_at"] = d["created_at"].isoformat()
        return d


class SpanArtifactMap(BaseModel):
    """Optional linking table between spans and artifacts."""
    
    span_id: str = Field(..., description="Span ID")
    artifact_id: str = Field(..., description="Artifact ID")
    direction: str = Field(..., description="in|out (input to or output from span)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "span_id": "span_001",
                "artifact_id": "artifact_001",
                "direction": "in"
            }
        }


class NormalizedTrace(BaseModel):
    """Complete normalized trace output."""
    
    trace_id: str = Field(..., description="Unique trace identifier")
    session_id: str = Field(..., description="Session identifier")
    spans: List[Span] = Field(default_factory=list, description="All spans in execution tree")
    artifacts: List[Artifact] = Field(default_factory=list, description="All artifacts")
    span_artifact_map: List[SpanArtifactMap] = Field(
        default_factory=list,
        description="Optional mapping (can derive from spans if needed)"
    )
    
    # Semantic index (optional)
    semantic_index: Optional[Any] = Field(
        None,
        description="Optional semantic index for similarity search"
    )
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    version: str = "1.0"
    
    class Config:
        json_schema_extra = {
            "description": "Complete normalized trace ready for search, discovery, and debugging"
        }
    
    def dict_json_compatible(self) -> Dict[str, Any]:
        """Convert to JSON-compatible dict."""
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "version": self.version,
            "created_at": self.created_at.isoformat(),
            "spans": [s.dict_json_compatible() for s in self.spans],
            "artifacts": [a.dict_json_compatible() for a in self.artifacts],
            "span_artifact_map": [m.model_dump() for m in self.span_artifact_map],
        }


class SearchResult(BaseModel):
    """Result from semantic search"""
    
    artifact_id: str = Field(..., description="Artifact ID")
    artifact: Artifact = Field(..., description="Full artifact")
    span: Span = Field(..., description="Span that created it")
    similarity_score: float = Field(..., description="Similarity score (0-1)")
    
    class Config:
        json_schema_extra = {
            "description": "Result of semantic search query"
        }
