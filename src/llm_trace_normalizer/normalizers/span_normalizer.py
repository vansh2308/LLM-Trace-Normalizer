'''Span normalization: parent assignment, attribute extraction, span type derivation.'''

from typing import Dict, List, Optional, Set, Tuple
from collections import defaultdict

from llm_trace_normalizer.core.models import Span
from llm_trace_normalizer.core.enums import (
    SpanKind,
    SpanType,
    SpanStatus,
    ToolCategory,
)
from llm_trace_normalizer.extractors.trace_parser import RawSpan
from llm_trace_normalizer.utils.logger import get_logger
from llm_trace_normalizer.utils.time_utils import (
    is_clock_skew,
    calculate_duration_ms,
    round_timestamp,
)
from llm_trace_normalizer.core.config import normalization_config

logger = get_logger("normalizers.span_normalizer")


class ParentAssigner:
    """Assign parent_span_id deterministically"""
    
    def __init__(self, config=None):
        """Initialize parent assigner."""
        self.config = config or normalization_config
        self.span_order = []  # Track order of spans
        self.branch_stack = defaultdict(list)  # Track active spans per branch
    
    def assign_parents(self, raw_spans: List[RawSpan]) -> List[RawSpan]:
        """Assign parent_span_id to all spans deterministically."""
        logger.info(f"Assigning parents to {len(raw_spans)} spans")
        
        # Use explicit parent IDs where available
        explicit_parents = {}
        for span in raw_spans:
            if span.parent_span_id:
                explicit_parents[span.span_id] = span.parent_span_id
        
        # Resolve any missing parents
        for span in raw_spans:
            if span.parent_span_id:
                continue
            
            if span.type == SpanKind.USER.value:
                # USER spans are root (parent_span_id = None)
                span.parent_span_id = None
            else:
                parent = self._find_parent_from_order(span, raw_spans)
                if parent:
                    span.parent_span_id = parent.span_id
                    logger.debug(f"Assigned parent {parent.span_id} to {span.span_id}")
                else:
                    logger.warning(f"No parent found for span {span.span_id} (type={span.type})")
        
        # Validation: detect cycles
        cycles = self._detect_cycles(raw_spans)
        if cycles:
            logger.error(f"Cycles detected: {cycles}")
            raw_spans = self._break_cycles(raw_spans, cycles)
        
        return raw_spans
    
    def _find_parent_from_order(
        self,
        span: RawSpan,
        all_spans: List[RawSpan]
    ) -> Optional[RawSpan]:
        """
        Find parent by traversing execution order.
        Algorithm: Previous span in execution order that hasn't ended yet
        (i.e., spans with start_ts <= this span's start_ts and end_ts >= this span's end_ts)
        """
        candidates = []
        
        for other_span in all_spans:
            if other_span.span_id == span.span_id:
                continue
            
            if (other_span.start_ts <= span.start_ts and
                other_span.end_ts >= span.end_ts):
                candidates.append(other_span)
        
        if not candidates:
            return None
        return max(candidates, key=lambda s: (s.start_ts, -s.end_ts))
    
    
    def _detect_cycles(self, spans: List[RawSpan]) -> List[Tuple[str, str]]:
        """Detect parent-child cycles."""
        cycles = []
        span_map = {s.span_id: s for s in spans}
        
        for span in spans:
            visited = set()
            current = span.span_id
            
            while current and current not in visited:
                visited.add(current)
                parent_span = span_map.get(current)
                if not parent_span or not parent_span.parent_span_id:
                    break
                
                if parent_span.parent_span_id in visited:
                    cycles.append((current, parent_span.parent_span_id))
                    break
                
                current = parent_span.parent_span_id
        
        return cycles
    
    def _break_cycles(
        self,
        spans: List[RawSpan],
        cycles: List[Tuple[str, str]]
    ) -> List[RawSpan]:
        """Break cycles by removing weakest edges."""
        span_map = {s.span_id: s for s in spans}
        
        for child_id, parent_id in cycles:
            child_span = span_map.get(child_id)
            if child_span:
                logger.warning(f"Breaking cycle: {child_id} -> {parent_id}")
                child_span.parent_span_id = None
        
        return spans


class AttributeExtractor:
    """Extract stable attributes from spans"""
    
    def extract_attributes(self, raw_span: RawSpan) -> Dict[str, any]:
        """Extract stable attributes (already done in trace parser).
        
        This class serves as validation/post-processing.
        """
        # Attributes already extracted in trace_parser.py _extract_attributes()
        # This method can enhance/validate them
        
        attributes = raw_span.attributes.copy()
        
        # Compute latency if not present
        if "latency_ms" not in attributes:
            duration = calculate_duration_ms(raw_span.start_ts, raw_span.end_ts)
            attributes["latency_ms"] = duration
        
        # Ensure no text payloads are present
        forbidden_keys = {"prompt", "message", "tool_args", "args", "input", "output"}
        for key in forbidden_keys:
            if key in attributes:
                logger.warning(
                    f"Removing text payload from attributes (key={key}). "
                    f"Text should go to artifacts, not attributes."
                )
                del attributes[key]
        
        return attributes


class SpanTypeDeriver:
    """Derive span_type from span and context"""
    
    def derive_span_type(self, raw_span: RawSpan) -> str:
        """Derive span_type using rule-based mapping."""
        span_kind = SpanKind(raw_span.type)
        
        # Rule 1: Tool category determines span type
        if span_kind == SpanKind.TOOL:
            tool_category = self._detect_tool_category(raw_span)
            if tool_category in (ToolCategory.SEARCH, ToolCategory.RETRIEVAL, ToolCategory.RAG, ToolCategory.VECTOR_DB):
                return SpanType.RETRIEVAL.value
            else:
                return SpanType.EXECUTION.value
        
        # Rule 2: Planner/router → planning
        if span_kind == SpanKind.CONTROL:
            if self._is_planner_or_router(raw_span):
                return SpanType.PLANNING.value
            else:
                return SpanType.EXECUTION.value
        
        # Rule 3: Evaluation/critic present → verification
        if span_kind == SpanKind.LLM or span_kind == SpanKind.CONTROL:
            if self._has_evaluator(raw_span):
                return SpanType.VERIFICATION.value
        
        # Rule 4: Final response / write → finalization
        if span_kind == SpanKind.STATE:
            return SpanType.FINALIZATION.value
        
        # Rule 5: User input → execution (could be planning, but default)
        if span_kind == SpanKind.USER:
            return SpanType.EXECUTION.value
        
        # Default: execution
        return SpanType.EXECUTION.value
    
    def _detect_tool_category(self, raw_span: RawSpan) -> ToolCategory:
        """Detect tool category from span data."""
        tool_name = raw_span.attributes.get("tool", "").lower()
        raw_name = raw_span.name.lower()
        
        # Search keywords
        if any(kw in tool_name or kw in raw_name for kw in ["search", "retrieval", "rag", "vector", "embedding"]):
            return ToolCategory.SEARCH
        
        # Database keywords
        if any(kw in tool_name or kw in raw_name for kw in ["database", "db", "sql", "query"]):
            return ToolCategory.DATABASE
        
        # API keywords
        if any(kw in tool_name or kw in raw_name for kw in ["api", "http", "request"]):
            return ToolCategory.API
        
        return ToolCategory.UNKNOWN
    
    def _is_planner_or_router(self, raw_span: RawSpan) -> bool:
        """Check if span is a planner or router."""
        keywords = ["planner", "router", "decision", "dispatcher", "selector", "chooser"]
        name_lower = raw_span.name.lower()
        return any(kw in name_lower for kw in keywords)
    
    def _has_evaluator(self, raw_span: RawSpan) -> bool:
        """Check if span involves evaluation/criticism."""
        keywords = ["eval", "critic", "verify", "validate", "check", "assess"]
        name_lower = raw_span.name.lower()
        return any(kw in name_lower for kw in keywords)


class SpanNormalizer:
    """Main span normalizer coordinating all steps."""
    
    def __init__(self, config=None):
        """Initialize normalizer."""
        self.config = config or normalization_config
        self.parent_assigner = ParentAssigner(config)
        self.attribute_extractor = AttributeExtractor()
        self.span_type_deriver = SpanTypeDeriver()
    
    def normalize_spans(self, raw_spans: List[RawSpan]) -> List[Span]:
        """Normalize raw spans to Span model."""
        logger.info(f"Normalizing {len(raw_spans)} raw spans")
        
        # Assign parents
        raw_spans = self.parent_assigner.assign_parents(raw_spans)
        
        # Convert to Span models
        spans = []
        for raw_span in raw_spans:
            try:
                # Extract attributes
                attributes = self.attribute_extractor.extract_attributes(raw_span)
                
                # Derive span type
                span_type = self.span_type_deriver.derive_span_type(raw_span)
                
                # Handle timing issues
                start_ts = raw_span.start_ts
                end_ts = raw_span.end_ts
                
                if is_clock_skew(start_ts, end_ts, self.config.clock_skew_threshold):
                    logger.warning(
                        f"Clock skew detected in span {raw_span.span_id}: "
                        f"start={start_ts}, end={end_ts}"
                    )
                    if not self.config.allow_negative_durations:
                        start_ts, end_ts = end_ts, start_ts
                
                # Round timestamps if configured
                if self.config.round_timestamps:
                    start_ts = round_timestamp(start_ts, self.config.timestamp_precision)
                    end_ts = round_timestamp(end_ts, self.config.timestamp_precision)
                
                # Normalize status
                status = self._normalize_status(raw_span.status)
                
                # Create Span model
                span = Span(
                    span_id=raw_span.span_id,
                    session_id=raw_span.session_id,
                    parent_span_id=raw_span.parent_span_id,
                    type=raw_span.type,
                    span_type=span_type,
                    name=raw_span.name,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    status=status,
                    attributes=attributes,
                )
                
                spans.append(span)
                logger.debug(f"Normalized span: {span.span_id} (type={span.type}, span_type={span_type})")
                
            except Exception as e:
                logger.warning(f"Failed to normalize span {raw_span.span_id}: {e}")
                continue
        
        logger.info(f"Successfully normalized {len(spans)}/{len(raw_spans)} spans")
        return spans
    
    def _normalize_status(self, status: str) -> str:
        """Normalize status value."""
        status_lower = status.lower()
        if status_lower in ("ok", "success", "succeeded", "completed"):
            return SpanStatus.OK.value
        elif status_lower in ("error", "failed", "exception"):
            return SpanStatus.ERROR.value
        elif status_lower in ("timeout", "timed_out"):
            return SpanStatus.TIMEOUT.value
        else:
            return SpanStatus.OK.value
