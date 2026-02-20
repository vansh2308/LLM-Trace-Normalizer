
from enum import Enum


class SpanType(str, Enum):
    """
    Span types (operational modes).
    """
    PLANNING = "planning"
    RETRIEVAL = "retrieval"
    EXECUTION = "execution"
    VERIFICATION = "verification"
    FINALIZATION = "finalization"
    UNKNOWN = "unknown"


class SpanKind(str, Enum):
    """
    Enumeration of span kinds (structural classification).
    """
    USER = "USER"  # external input boundary
    LLM = "LLM"  # model inference
    TOOL = "TOOL"  # external system call (DB/API/search)
    CONTROL = "CONTROL"  # planner/router/decision logic
    AGENT = "AGENT"  # sub-agent invocation
    IO = "IO"  # modality boundary (ASR/TTS/file)
    STATE = "STATE"  # write to system of record (CRM/db/finalize)


class SpanStatus(str, Enum):
    """Status of span execution."""
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"


class ArtifactKind(str, Enum):
    """Classification of artifact types."""
    TEXT = "text"  # messages, summaries, critiques, tool text
    STRUCTURED = "structured"  # JSON outputs
    METRIC = "metric"  # latency/confidence/etc.
    DOC_REF = "doc_ref"  # retrieved document pointer


class ArtifactRole(str, Enum):
    """Role/purpose of artifact within span execution."""
    USER_INPUT = "user_input"  # user message
    AGENT_OUTPUT = "agent_output"  # assistant output
    PLAN = "plan"  # planner JSON/text
    QUERY = "query"  # generated search query
    RETRIEVED_DOC = "retrieved_doc"  # retrieved document/snippet
    CRITIQUE = "critique"  # critic/eval message
    TOOL_OUTPUT = "tool_output"  # tool textual result


class ToolCategory(str, Enum):
    """Tool categories for span_type derivation."""
    SEARCH = "search"
    RETRIEVAL = "retrieval"
    RAG = "rag"
    VECTOR_DB = "vector_db"
    DATABASE = "database"
    API = "api"
    EVALUATION = "evaluation"
    CRITIC = "critic"
    UNKNOWN = "unknown"
