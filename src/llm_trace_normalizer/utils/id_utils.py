import re
import uuid

def generate_span_id() -> str:
    """Generate a unique span ID."""
    return f"span_{uuid.uuid4().hex[:12]}"


def generate_artifact_id() -> str:
    """Generate a unique artifact ID."""
    return f"artifact_{uuid.uuid4().hex[:12]}"


def generate_trace_id() -> str:
    """Generate a unique trace ID."""
    return f"trace_{uuid.uuid4().hex[:12]}"


def generate_session_id() -> str:
    """Generate a unique session ID."""
    return f"session_{uuid.uuid4().hex[:12]}"


def is_valid_span_id(span_id: str) -> bool:
    """Validate span ID format."""
    return bool(re.match(r"^span_[a-f0-9]{12}$", span_id)) or bool(span_id)


def is_valid_artifact_id(artifact_id: str) -> bool:
    """Validate artifact ID format."""
    return bool(re.match(r"^artifact_[a-f0-9]{12}$", artifact_id)) or bool(artifact_id)


def is_valid_trace_id(trace_id: str) -> bool:
    """Validate trace ID format."""
    return bool(trace_id)


def is_valid_uuid(value: str) -> bool:
    """Check if value is a valid UUID."""
    try:
        uuid.UUID(value)
        return True
    except (ValueError, AttributeError):
        return False
