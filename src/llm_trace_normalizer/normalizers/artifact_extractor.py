
from typing import Any, Dict, List, Optional
import json

from llm_trace_normalizer.core.models import Artifact
from llm_trace_normalizer.core.enums import ArtifactKind, ArtifactRole, SpanKind
from llm_trace_normalizer.extractors.trace_parser import RawSpan
from llm_trace_normalizer.utils.logger import get_logger
from llm_trace_normalizer.utils.id_utils import generate_artifact_id
from llm_trace_normalizer.core.config import storage_config

logger = get_logger("normalizers.artifact_extractor")


class PayloadExtractor:
    """Extract payloads from raw spans."""
    
    def extract_payloads(self, raw_span: RawSpan) -> List[Dict[str, Any]]:
        """Extract all payloads from a span's raw node data."""
        payloads = []
        node = raw_span.raw_node
        
        span_kind = SpanKind(raw_span.type)
        
        # Role-based extraction from different span types
        if span_kind == SpanKind.USER:
            payloads.extend(self._extract_from_user_span(node))
        
        elif span_kind == SpanKind.LLM:
            payloads.extend(self._extract_from_llm_span(node))
        
        elif span_kind == SpanKind.TOOL:
            payloads.extend(self._extract_from_tool_span(node))
        
        elif span_kind == SpanKind.CONTROL:
            payloads.extend(self._extract_from_control_span(node))
        
        elif span_kind == SpanKind.AGENT:
            payloads.extend(self._extract_from_agent_span(node))
        
        elif span_kind == SpanKind.STATE:
            payloads.extend(self._extract_from_state_span(node))
        
        elif span_kind == SpanKind.IO:
            payloads.extend(self._extract_from_io_span(node))
        
        return payloads
    
    def _extract_from_user_span(self, node: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract from USER span (user input)."""
        payloads = []
        
        # User message
        message = (
            node.get("message") or
            node.get("input") or
            node.get("text") or
            node.get("query") or
            node.get("inputs", {}).get("message") or
            node.get("inputs", {}).get("input") or
            node.get("inputs", {}).get("text") or
            node.get("inputs", {}).get("query")
        )
        
        if message:
            payloads.append({
                "role": ArtifactRole.USER_INPUT.value,
                "content": message,
                "content_type": self._detect_content_type(message),
            })
        
        return payloads
    
    def _extract_from_llm_span(self, node: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract from LLM span (all outputs with intelligent role detection)."""
        payloads = []
        outputs = node.get("outputs", {})
        span_name = node.get("name", "").lower()
        
        # Check if outputs has structured data
        if isinstance(outputs, dict) and outputs:
            # Query analysis detection (intent, key_concepts, query_type)
            if "intent" in outputs or "query_type" in outputs or "key_concepts" in outputs:
                payloads.append({
                    "role": "query_analysis",
                    "content": outputs,
                    "content_type": self._detect_content_type(outputs),
                })
            # Evaluation/critique detection (quality_scores, evaluation, feedback)
            elif "quality_score" in outputs or "evaluation" in outputs or "feedback" in outputs or "quality_scores" in outputs or "scores" in outputs:
                payloads.append({
                    "role": "critique",
                    "content": outputs,
                    "content_type": self._detect_content_type(outputs),
                })
            # Analysis output
            elif "analysis" in outputs or "suggestions" in outputs:
                payloads.append({
                    "role": ArtifactRole.AGENT_OUTPUT.value,
                    "content": outputs.get("analysis") or outputs,
                    "content_type": self._detect_content_type(outputs.get("analysis") or outputs),
                })
            # Evaluation span (self_evaluation, verification spans)
            elif "evaluation" in span_name or "verify" in span_name or "check" in span_name:
                payloads.append({
                    "role": "critique",
                    "content": outputs,
                    "content_type": self._detect_content_type(outputs),
                })
            else:
                # Regular response/explanation
                response = (
                    outputs.get("response") or
                    outputs.get("output") or
                    outputs.get("result") or
                    outputs.get("explanation") or
                    outputs.get("message") or
                    outputs.get("text") or
                    (outputs if len(str(outputs)) < 500 else None)
                )
                
                if response:
                    payloads.append({
                        "role": ArtifactRole.AGENT_OUTPUT.value,
                        "content": response,
                        "content_type": self._detect_content_type(response),
                    })
        
        return payloads
    
    def _extract_from_tool_span(self, node: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract from TOOL span (output or error, intelligent role detection)."""
        payloads = []
        outputs = node.get("outputs", {})
        span_name = node.get("name", "").lower()
        tool_name = node.get("tool", "").lower()
        
        # Check for error status
        if isinstance(outputs, dict) and outputs.get("status") == "error":
            # This is an error output
            error_content = {
                "status": "error",
                "error": outputs.get("error") or outputs.get("message") or "Unknown error"
            }
            payloads.append({
                "role": "error_log",
                "content": error_content,
                "content_type": self._detect_content_type(error_content),
            })
            return payloads
        
        # For successful tool execution, extract outputs with intelligent role detection
        if isinstance(outputs, dict) and outputs:
            # Detect if this is a retrieval/document tool
            if "papers" in outputs or "repos" in outputs or "documents" in outputs or "results" in outputs:
                # Retrieval tool output
                role = "retrieved_documents"
                if "code" in span_name or "repos" in outputs or "github" in tool_name:
                    role = "code_examples"
                elif "papers" in outputs or "academic" in span_name:
                    role = "retrieved_documents"
                
                payloads.append({
                    "role": role,
                    "content": outputs,
                    "content_type": ArtifactKind.DOC_REF.value,  # Use doc_ref for retrieval results
                })
            else:
                # Regular tool output
                payloads.append({
                    "role": ArtifactRole.TOOL_OUTPUT.value,
                    "content": outputs,
                    "content_type": self._detect_content_type(outputs),
                })
        
        return payloads
        
        return payloads
    
    def _extract_from_control_span(self, node: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract from CONTROL span (decisions, plans, critiques, orchestration)."""
        payloads = []
        outputs = node.get("outputs", {})
        span_name = node.get("name", "").lower()
        
        # Check if this is a quality check/critique
        if isinstance(outputs, dict) and ("quality_score" in outputs or "evaluation" in outputs or "feedback" in outputs or "quality_scores" in outputs or "scores" in outputs):
            payloads.append({
                "role": ArtifactRole.CRITIQUE.value,
                "content": outputs,
                "content_type": self._detect_content_type(outputs),
            })
        # Orchestration/planning output (subtasks, parallel_groups, adjustments, plan)
        elif isinstance(outputs, dict) and ("subtasks" in outputs or "parallel_groups" in outputs or "adjustments" in outputs or "plan" in outputs):
            payloads.append({
                "role": "plan_generated",
                "content": outputs,
                "content_type": self._detect_content_type(outputs),
            })
        # Generic CONTROL output
        elif isinstance(outputs, dict) and outputs:
            payloads.append({
                "role": "plan_generated",
                "content": outputs,
                "content_type": self._detect_content_type(outputs),
            })
        
        return payloads
    
    def _extract_from_agent_span(self, node: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract from AGENT span (subgraph outputs)."""
        payloads = []
        
        # Agent output - check outputs dict
        outputs = node.get("outputs", {})
        span_name = node.get("name", "").lower()
        
        if isinstance(outputs, dict) and outputs:
            # Detect role based on content type
            if "total" in outputs or "remaining" in outputs or "warnings" in outputs:
                # Budget/financial analysis
                role = "analysis"
            else:
                # Generic tool output
                role = "tool_output"
            
            payloads.append({
                "role": role,
                "content": outputs,
                "content_type": self._detect_content_type(outputs),
            })
        else:
            # Fallback to root-level output/result
            output = node.get("output") or node.get("result")
            if output:
                payloads.append({
                    "role": ArtifactRole.AGENT_OUTPUT.value,
                    "content": output,
                    "content_type": self._detect_content_type(output),
                })
        
        return payloads
    
    def _extract_from_state_span(self, node: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract from STATE span (final outputs, storage)."""
        payloads = []
        outputs = node.get("outputs", {})
        span_name = node.get("name", "").lower()
        
        # Check for storage receipt patterns (saved, store, entry_id, plan_id)
        if isinstance(outputs, dict) and ("saved" in outputs or "stored" in outputs or "entry_id" in outputs or "plan_id" in outputs or "record_id" in outputs):
            payloads.append({
                "role": "storage_receipt",
                "content": outputs,
                "content_type": self._detect_content_type(outputs),
            })
        else:
            # Final output/response
            output = (
                node.get("output") or
                node.get("result") or
                node.get("response") or
                node.get("message") or
                (outputs if isinstance(outputs, dict) and outputs else None)
            )
            
            if output:
                payloads.append({
                    "role": ArtifactRole.AGENT_OUTPUT.value,
                    "content": output,
                    "content_type": self._detect_content_type(output),
                })
        
        return payloads
    
    def _extract_from_io_span(self, node: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract from IO span (ASR/TTS)."""
        payloads = []
        
        # Audio/text content
        content = node.get("content") or node.get("output") or node.get("text")
        
        if content:
            payloads.append({
                "role": ArtifactRole.AGENT_OUTPUT.value,
                "content": content,
                "content_type": self._detect_content_type(content),
            })
        
        # ASR confidence (if present)
        confidence = node.get("confidence")
        if confidence:
            payloads.append({
                "role": ArtifactRole.AGENT_OUTPUT.value,
                "content": confidence,
                "content_type": ArtifactKind.METRIC.value,
                "attributes": {"asr_confidence": confidence},
            })
        
        return payloads
    
    def _detect_content_type(self, content: Any) -> str:
        """Detect artifact kind from content."""
        if isinstance(content, (dict, list)):
            try:
                json.dumps(content)
                return ArtifactKind.STRUCTURED.value
            except (TypeError, ValueError):
                return ArtifactKind.TEXT.value
        
        if isinstance(content, (int, float, bool)):
            return ArtifactKind.METRIC.value
        
        if isinstance(content, str):
            # Check if it's JSON
            if content.strip().startswith(("{", "[")):
                try:
                    json.loads(content)
                    return ArtifactKind.STRUCTURED.value
                except json.JSONDecodeError:
                    pass
            
            # Check if it's a URL/path (doc_ref)
            if content.startswith(("http://", "https://", "s3://", "/")):
                return ArtifactKind.DOC_REF.value
            
            return ArtifactKind.TEXT.value
        
        return ArtifactKind.TEXT.value
    
    def _is_retrieval_tool(self, node: Dict[str, Any]) -> bool:
        """Check if tool is a retrieval/search tool."""
        keywords = ["search", "retrieval", "rag", "vector", "db", "retrieve"]
        tool_name = node.get("tool", "").lower()
        name = node.get("name", "").lower()
        
        return any(kw in tool_name or kw in name for kw in keywords)
    
    def _extract_documents(self, result: Any) -> List[Dict[str, Any]]:
        """Extract documents from retrieval result."""
        docs = []
        
        if isinstance(result, list):
            for item in result:
                if isinstance(item, dict):
                    docs.append(item)
                elif isinstance(item, str):
                    docs.append({"content": item})
        
        elif isinstance(result, dict):
            # Check for common document container fields
            for key in ["documents", "docs", "results", "hits"]:
                if key in result:
                    items = result[key]
                    if isinstance(items, list):
                        for item in items:
                            if isinstance(item, dict):
                                docs.append(item)
        
        return docs


class ArtifactProcessor:
    """Process extracted payloads into Artifact models."""
    
    def __init__(self, config=None):
        """Initialize artifact processor."""
        self.config = config or storage_config
    
    def process_payloads(
        self,
        payloads: List[Dict[str, Any]],
        session_id: str,
        created_by_span: str
    ) -> List[Artifact]:
        """Convert payloads to Artifact models."""
        artifacts = []
        
        for payload in payloads:
            try:
                artifact = self._create_artifact(
                    payload,
                    session_id,
                    created_by_span
                )
                artifacts.append(artifact)
            except Exception as e:
                logger.warning(f"Failed to create artifact: {e}")
                continue
        
        return artifacts
    
    def _create_artifact(
        self,
        payload: Dict[str, Any],
        session_id: str,
        created_by_span: str
    ) -> Artifact:
        """Create Artifact model from payload."""
        content = payload.get("content")
        content_type = payload.get("content_type", ArtifactKind.TEXT.value)
        role = payload.get("role", ArtifactRole.AGENT_OUTPUT.value)
        
        # Handle large content
        payload_ref = self._store_payload(content)
        preview = self._create_preview(content)
        
        # Extract attributes
        attributes = payload.get("attributes", {})
        
        # Create artifact
        artifact = Artifact(
            artifact_id=generate_artifact_id(),
            session_id=session_id,
            created_by_span=created_by_span,
            kind=content_type,
            role=role,
            payload_ref=payload_ref,
            preview=preview,
            attributes=attributes,
        )
        
        return artifact
    
    def _store_payload(self, content: Any) -> str:
        """
        Store payload and return reference.
        For demo, we'll store in memory (mock).
        For production, this would use blob storage (S3, GCS, etc.)
        """
        if isinstance(content, (dict, list)):
            content_str = json.dumps(content)
        else:
            content_str = str(content)
        
        size = len(content_str.encode("utf-8"))
        if size > self.config.artifact_max_size_bytes:
            # mock blob storage
            logger.debug(f"Artifact size {size} > max {self.config.artifact_max_size_bytes}, storing ref")
            return f"blob://large_{generate_artifact_id()}"
        
        return f"blob://{generate_artifact_id()}"
    
    def _create_preview(self, content: Any, max_length: int = 1024) -> str:
        """Create preview string for UI."""
        if isinstance(content, (dict, list)):
            preview = json.dumps(content, indent=2)
        else:
            preview = str(content)
    
        if len(preview) > max_length:
            preview = preview[:max_length-3] + "..."
        
        return preview


class ArtifactExtractor:
    """Main artifact extractor."""
    
    def __init__(self, config=None):
        """Initialize."""
        self.config = config or storage_config
        self.payload_extractor = PayloadExtractor()
        self.artifact_processor = ArtifactProcessor(config)
    
    def extract_artifacts(
        self,
        raw_spans: List[RawSpan],
        session_id: str
    ) -> List[Artifact]:
        """Extract all artifacts from raw spans.
    
        - Extract payloads with roles
        - Determine artifact kinds (text, structured, metric, doc_ref)
        - Store large payloads separately
        """
        logger.info(f"Extracting artifacts from {len(raw_spans)} spans")
        
        all_artifacts = []
        
        for raw_span in raw_spans:
            payloads = self.payload_extractor.extract_payloads(raw_span)
            
            artifacts = self.artifact_processor.process_payloads(
                payloads,
                session_id,
                raw_span.span_id
            )
            
            all_artifacts.extend(artifacts)
            logger.debug(f"Extracted {len(artifacts)} artifacts from span {raw_span.span_id}")
        
        logger.info(f"Extracted total {len(all_artifacts)} artifacts")
        return all_artifacts
