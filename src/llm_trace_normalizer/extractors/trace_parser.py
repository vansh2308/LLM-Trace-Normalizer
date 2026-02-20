"""Deterministic extraction of spans from LangGraph traces.

LangGraph Node Types Handled:
- Regular Nodes: Function calls, LLM calls, Tool invocations, Custom processors
- Conditional Nodes: Branching logic, Conditional outputs
- State Nodes: State mutations, State reads, State aggregations
- Subgraph Nodes: Nested graph executions, Recursion handling, Context preservation
- Special Nodes: Entry/exit nodes, Error handlers, Retry loops
"""

from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass

from llm_trace_normalizer.core.enums import SpanKind, SpanStatus
from llm_trace_normalizer.utils.logger import get_logger
from llm_trace_normalizer.utils.id_utils import generate_span_id
from llm_trace_normalizer.utils.time_utils import parse_timestamp, datetime_to_unix_ms

logger = get_logger("extractors.trace_parser")

@dataclass
class RawSpan:
    """Intermediate representation of a span before normalization."""
    
    span_id: str
    session_id: str
    parent_span_id: Optional[str]
    type: str  
    name: str
    start_ts: int  
    end_ts: int  
    status: str
    raw_node: Dict[str, Any]  
    attributes: Dict[str, Any]  
    

class LangGraphTraceParser:
    """Parser for LangGraph execution traces."""
    
    # Mapping: raw signal → SpanKind
    SPAN_KIND_MAPPING = {
        "llm": SpanKind.LLM,
        "llm_call": SpanKind.LLM,
        "model_call": SpanKind.LLM,
        
        "tool": SpanKind.TOOL,
        "tool_call": SpanKind.TOOL,
        "tool_use": SpanKind.TOOL,
        
        "planner": SpanKind.CONTROL,
        "router": SpanKind.CONTROL,
        "control": SpanKind.CONTROL,
        "decision": SpanKind.CONTROL,
        "conditional": SpanKind.CONTROL,
        "chain": SpanKind.CONTROL,
        
        "agent": SpanKind.AGENT,
        "subgraph": SpanKind.AGENT,
        "sub_graph": SpanKind.AGENT,
        
        "user": SpanKind.USER,
        "input": SpanKind.USER,
        
        "state": SpanKind.STATE,
        "output": SpanKind.STATE,
        "finalize": SpanKind.STATE,
        
        "io": SpanKind.IO,
        "asr": SpanKind.IO,
        "tts": SpanKind.IO,
    }
    
    # Status mappings
    STATUS_MAPPING = {
        "success": SpanStatus.OK,
        "succeeded": SpanStatus.OK,
        "completed": SpanStatus.OK,
        "ok": SpanStatus.OK,
        
        "error": SpanStatus.ERROR,
        "failed": SpanStatus.ERROR,
        "exception": SpanStatus.ERROR,
        
        "timeout": SpanStatus.TIMEOUT,
        "timed_out": SpanStatus.TIMEOUT,
    }
    
    def __init__(self, session_id: str):
        """
        Initialize parser with session ID.
        Args:
            session_id: Session/trace identifier
        """
        self.session_id = session_id
        self.span_count = 0
    
    def parse_trace(
        self,
        trace_data: Dict[str, Any]
    ) -> Tuple[List[RawSpan], Dict[str, Any]]:
        """
            Parse LangGraph trace into raw spans.
            Identify Span Boundaries wihtout text heuristics
        
        Args:
            trace_data: Raw LangGraph trace (JSON or dict)
            
        Returns:
            Tuple of (raw_spans, raw_trace_metadata)
            
        Raises:
            ValueError: If trace structure is invalid
        """
        logger.info(f"Parsing LangGraph trace for session {self.session_id}")
        
        raw_spans = []
        
        # Extract runs/events from various possible LangGraph formats
        runs = self._extract_runs(trace_data)
        logger.debug(f"Extracted {len(runs)} runs from trace")
        
        # Process each run into spans
        for run in runs:
            try:
                spans_from_run = self._process_run(run)
                raw_spans.extend(spans_from_run)
            except Exception as e:
                logger.warning(f"Failed to process run: {e}")
                continue
        
        logger.info(f"Parsed {len(raw_spans)} spans from trace")
        
        # Extract trace-level metadata
        trace_metadata = {
            "source": trace_data.get("source", "unknown"),
            "start_time": trace_data.get("start_time"),
            "end_time": trace_data.get("end_time"),
            "version": trace_data.get("version", "1.0"),
        }
        
        return raw_spans, trace_metadata
    
    def _extract_runs(self, trace_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract runs/events from various trace formats.
        
        LangGraph can store traces in multiple formats:
        - runs[] array
        - events[] array
        - nodes[] with transitions
        """
        runs = []
        
        # Try LangGraph runs format
        if "runs" in trace_data:
            runs.extend(trace_data["runs"])
        
        # Try events format
        if "events" in trace_data:
            runs.extend(trace_data["events"])
        
        # Try nodes format (convert to run-like structure)
        if "nodes" in trace_data:
            nodes = trace_data["nodes"]
            if isinstance(nodes, dict):
                # Dict format: node_id → node_data
                for node_id, node_data in nodes.items():
                    run_like = {
                        "node_id": node_id,
                        "type": node_data.get("type", "unknown"),
                        "data": node_data,
                    }
                    runs.append(run_like)
            elif isinstance(nodes, list):
                # Array format
                for node in nodes:
                    runs.append(node)
        
        # Try steps format
        if "steps" in trace_data:
            runs.extend(trace_data["steps"])
        
        # Try execution format
        if "execution" in trace_data:
            execution = trace_data["execution"]
            if isinstance(execution, dict):
                runs.extend(execution.get("runs", []))
            elif isinstance(execution, list):
                runs.extend(execution)
        
        return runs
    
    def _process_run(self, run: Dict[str, Any]) -> List[RawSpan]:
        """
            Process a single run into spans.
            Create span whenever encounter raw singal
        """
        spans = []
        
        # Determine span type from run/node data
        span_type = self._determine_span_type(run)
        if not span_type:
            logger.debug(f"Skipping run (no span type identified): {run.get('id', 'unknown')}")
            return spans
        
        # Extract basic span info
        span_id = self._extract_span_id(run)
        name = self._extract_name(run)
        start_ts, end_ts = self._extract_timestamps(run)
        status = self._extract_status(run)
        parent_span_id = self._extract_parent_id(run)
        attributes = self._extract_attributes(run, span_type)
        
        # Create raw span
        raw_span = RawSpan(
            span_id=span_id,
            session_id=self.session_id,
            parent_span_id=parent_span_id,
            type=span_type.value,
            name=name,
            start_ts=start_ts,
            end_ts=end_ts,
            status=status,
            raw_node=run,
            attributes=attributes,
        )
        
        spans.append(raw_span)
        
        nested_spans = self._extract_nested_spans(run, span_id)
        spans.extend(nested_spans)
        
        return spans
    
    def _determine_span_type(self, run: Dict[str, Any]) -> Optional[SpanKind]:
        """Determine span type from raw signal deterministically."""

        # Check explicit type field
        node_type = run.get("type", "").lower()
        if node_type in self.SPAN_KIND_MAPPING:
            return self.SPAN_KIND_MAPPING[node_type]
        
        # Check run_type field
        node_type = run.get("run_type", "").lower()
        if node_type in self.SPAN_KIND_MAPPING:
            return self.SPAN_KIND_MAPPING[node_type]
        
        # Check node_type field
        node_type = run.get("node_type", "").lower()
        if node_type in self.SPAN_KIND_MAPPING:
            return self.SPAN_KIND_MAPPING[node_type]
        
        # Check kind field
        kind = run.get("kind", "").lower()
        if kind in self.SPAN_KIND_MAPPING:
            return self.SPAN_KIND_MAPPING[kind]
        
        # Check name for keywords (fallback, last resort)
        name = run.get("name", "").lower()
        for keyword, span_kind in self.SPAN_KIND_MAPPING.items():
            if keyword in name:
                logger.debug(f"Inferred span type {span_kind} from name: {name}")
                return span_kind
        
        return None
    
    def _extract_span_id(self, run: Dict[str, Any]) -> str:
        """Extract span ID from run data."""
        # Try standard ID fields
        span_id = (
            run.get("id") or
            run.get("span_id") or
            run.get("node_id") or
            run.get("run_id")
        )
        
        if span_id:
            return str(span_id)
        
        # Generate unique ID if not provided
        generated_id = generate_span_id()
        logger.debug(f"Generated span ID: {generated_id}")
        return generated_id
    
    def _extract_name(self, run: Dict[str, Any]) -> str:
        """Extract span name from run data."""
        # Try name fields
        name = (
            run.get("name") or
            run.get("node_name") or
            run.get("step_name") or
            run.get("type") or
            "unknown"
        )
        
        return str(name)
    
    def _extract_timestamps(self, run: Dict[str, Any]) -> Tuple[int, int]:
        """Extract timestamps as Unix milliseconds.
        
        Handles various timestamp formats and missing data.
        """
        # Extract start time
        start_ts = run.get("start_time") or run.get("start_ts") or run.get("timestamp")
        start_dt = parse_timestamp(start_ts)
        start_ms = datetime_to_unix_ms(start_dt) if start_dt else 0
        
        # Extract end time
        end_ts = run.get("end_time") or run.get("end_ts")
        if end_ts:
            end_dt = parse_timestamp(end_ts)
            end_ms = datetime_to_unix_ms(end_dt) if end_dt else start_ms
        else:
            # If no end time, use start time (zero duration)
            end_ms = start_ms
        
        return start_ms, end_ms
    
    def _extract_status(self, run: Dict[str, Any]) -> str:
        """Extract status from run data."""
        status = run.get("status") or run.get("error", {}).get("status") or "ok"
        status = str(status).lower()
        
        # Normalize to ok|error|timeout
        normalized_status = self.STATUS_MAPPING.get(status, "ok")
        
        # Check for error presence
        if run.get("error") or run.get("exception"):
            normalized_status = "error"
        
        return normalized_status
    
    def _extract_parent_id(self, run: Dict[str, Any]) -> Optional[str]:
        """Extract parent span ID from run data (Step B basis)."""
        return (
            run.get("parent_id") or
            run.get("parent_span_id") or
            run.get("parent_run_id") or
            None
        )
    
    def _extract_attributes(
        self,
        run: Dict[str, Any],
        span_type: SpanKind
    ) -> Dict[str, Any]:
        """Extract only stable attributes"""
        attributes = {}
        
        # Model name (for LLM spans)
        if span_type == SpanKind.LLM:
            model = (
                run.get("model") or
                run.get("model_name") or
                run.get("attributes", {}).get("model") or
                run.get("config", {}).get("model")
            )
            if model:
                attributes["model"] = str(model)
        
        # Tool name (for TOOL spans)
        if span_type == SpanKind.TOOL:
            tool = (
                run.get("tool") or
                run.get("tool_name") or
                run.get("attributes", {}).get("tool") or
                run.get("config", {}).get("tool")
            )
            if tool:
                attributes["tool"] = str(tool)
        
        # Token count (for LLM spans)
        tokens = (
            run.get("tokens") or
            run.get("token_count") or
            run.get("usage", {}).get("total_tokens")
        )
        if tokens:
            attributes["tokens"] = int(tokens)
        
        # Latency (compute from timestamps if not provided)
        latency = run.get("latency_ms") or run.get("latency")
        if latency:
            attributes["latency_ms"] = float(latency)
                
        return attributes
    
    def _extract_nested_spans(
        self,
        run: Dict[str, Any],
        parent_span_id: str
    ) -> List[RawSpan]:
        """Extract spans from nested structures.
        
        Handles:
        - Subgraph executions (nested runs)
        - Retry loops
        - Error handlers
        """
        nested_spans = []
        
        # Nested runs (subgraph)
        if "nested_runs" in run or "children" in run:
            nested_runs = run.get("nested_runs", run.get("children", []))
            for nested_run in nested_runs:
                nested_run["parent_id"] = parent_span_id
                nested = self._process_run(nested_run)
                nested_spans.extend(nested)
        
        # Retry iterations
        if "retries" in run:
            retries = run.get("retries", [])
            for i, retry in enumerate(retries):
                retry["parent_id"] = parent_span_id
                retry["name"] = f"{run.get('name', 'retry')}_attempt_{i+1}"
                nested = self._process_run(retry)
                nested_spans.extend(nested)
        
        return nested_spans
