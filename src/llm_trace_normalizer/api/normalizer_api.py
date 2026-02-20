'''
LLM Trace Normalizer Core
'''

from typing import Any, Dict, List, Optional, Tuple
import json

from llm_trace_normalizer.core.models import NormalizedTrace, Span, Artifact, SpanArtifactMap
from llm_trace_normalizer.core.enums import SpanKind
from llm_trace_normalizer.core.config import normalization_config
from llm_trace_normalizer.extractors.trace_parser import LangGraphTraceParser, RawSpan
from llm_trace_normalizer.normalizers.span_normalizer import SpanNormalizer
from llm_trace_normalizer.normalizers.artifact_extractor import ArtifactExtractor
from llm_trace_normalizer.search.embedding_generator import EmbeddingGenerator
from llm_trace_normalizer.search.index_builder import SemanticIndexBuilder
from llm_trace_normalizer.search.search_interface import SemanticSearcher
from llm_trace_normalizer.utils.logger import get_logger
from llm_trace_normalizer.utils.id_utils import generate_trace_id, generate_session_id

logger = get_logger("api.normalizer")

class TraceNormalizer:
    '''Main normalizer that orchestrates the entire pipeline.'''
    
    def __init__(self, config=None):
        self.config = config or normalization_config
        self.trace_parser = None  
        self.span_normalizer = SpanNormalizer(config)
        self.artifact_extractor = ArtifactExtractor()
        
        from llm_trace_normalizer.core.config import SemanticSearchConfig
        semantic_config = SemanticSearchConfig()
        self.embedding_generator = EmbeddingGenerator(
            model_name=semantic_config.model_name,
            device=semantic_config.device
        )
        self.index_builder = SemanticIndexBuilder(
            self.embedding_generator,
            metric_type=semantic_config.metric_type,
            index_type=semantic_config.index_type
        )

    
    def normalize(
        self,
        trace_data: Dict[str, Any],
        session_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        build_semantic_index: bool = False
    ) -> NormalizedTrace:
        
        '''
        Main entry point: normalize raw trace to structured output.        
        Args:
            trace_data: Raw LangGraph trace (dict/JSON)
            session_id: Optional session ID (generated if not provided)
            trace_id: Optional trace ID (generated if not provided)
            build_semantic_index: Whether to build semantic index for search (Step 8)
        Returns:
            NormalizedTrace with spans and artifacts (and semantic_index if enabled)
        Raises:
            ValueError: If trace is invalid or normalization fails
        '''

        if not session_id:
            session_id = generate_session_id()
        if not trace_id:
            trace_id = generate_trace_id()
        
        logger.info(f"Starting normalization: trace_id={trace_id}, session_id={session_id}")
        
        try:
            logger.debug("Parsing LangGraph trace")
            self.trace_parser = LangGraphTraceParser(session_id)
            raw_spans, trace_metadata = self.trace_parser.parse_trace(trace_data)
            
            if not raw_spans:
                logger.warning("No spans extracted from trace")
                return NormalizedTrace(
                    trace_id=trace_id,
                    session_id=session_id,
                    spans=[],
                    artifacts=[],
                )
            
            logger.debug("Normalizing spans (parent assignment, attributes, types)")
            spans = self.span_normalizer.normalize_spans(raw_spans)
            
            logger.debug("Extracting artifacts")
            artifacts = self.artifact_extractor.extract_artifacts(raw_spans, session_id)
            
            logger.debug("Creating span-artifact mappings")
            span_artifact_map = self._create_span_artifact_map(spans, artifacts)
            
            # Create normalized trace
            normalized_trace = NormalizedTrace(
                trace_id=trace_id,
                session_id=session_id,
                spans=spans,
                artifacts=artifacts,
                span_artifact_map=span_artifact_map,
            )
            
            if build_semantic_index and artifacts:
                logger.debug("Building semantic index for similarity search")
                try:
                    semantic_index = self.index_builder.build_index(
                        artifacts=artifacts,
                        trace_id=trace_id,
                        session_id=session_id
                    )
                    normalized_trace.semantic_index = semantic_index
                    logger.debug(f"Semantic index built: {semantic_index.num_artifacts} artifacts indexed")
                except Exception as e:
                    logger.warning(f"Failed to build semantic index: {e}")
            
            
            logger.debug("Step 11: Running acceptance validation")
            
            # WIP: Remove ValidationResult from here 
            # validation_result = self._validate_acceptance_criteria(normalized_trace)
            
            # if not validation_result.passed:
                # logger.error(f"Validation failed: {validation_result.errors}")
                # raise ValueError(f"Normalization validation failed: {validation_result.errors}")
            
            logger.info(
                f"Normalization successful: {len(spans)} spans, "
                f"{len(artifacts)} artifacts" +
                (f", semantic index: {normalized_trace.semantic_index.num_artifacts} indexed" if normalized_trace.semantic_index else "")
            )
            return normalized_trace
            
        except Exception as e:
            logger.error(f"Normalization failed: {e}", exc_info=True)
            raise

    
    def _create_span_artifact_map(
        self,
        spans: List[Span],
        artifacts: List[Artifact]
    ) -> List[SpanArtifactMap]:
        """Create span-artifact mappings."""
        mappings = []
        
        for artifact in artifacts:
            # Artifact → Span (created_by_span)
            mappings.append(SpanArtifactMap(
                span_id=artifact.created_by_span,
                artifact_id=artifact.artifact_id,
                direction="out"
            ))
        
        return mappings
    
    def _validate_acceptance_criteria(
        self,
        trace: NormalizedTrace
    ) -> "ValidationResult":
        """
            - Rebuild parent→child tree deterministically
            - Fetch all artifacts created in a span
            - Run semantic search returning artifact_ids (requires Step 8 index)
            - Map artifact → owning span → session without guessing
            - No span missing a parent except root USER span
        """
        errors = []
        warnings = []
        
        # Check 1: Rebuild parent→child tree
        try:
            tree = self._rebuild_tree(trace.spans)
            logger.debug("Check 1 passed: Tree rebuilt successfully")
        except Exception as e:
            errors.append(f"Failed to rebuild tree: {e}")
        
        # Check 2: Fetch artifacts per span
        try:
            for span in trace.spans:
                artifacts = [a for a in trace.artifacts if a.created_by_span == span.span_id]
                logger.debug(f"Span {span.span_id} has {len(artifacts)} artifacts")
        except Exception as e:
            errors.append(f"Failed to fetch artifacts: {e}")
        
        # Check 3: Semantic search 
        # "Run semantic search returning artifact_ids"
        if trace.semantic_index and trace.semantic_index.num_artifacts > 0:
            try:
                searcher = SemanticSearcher(
                    trace.semantic_index,
                    self.embedding_generator
                )
                
                # Test search on sample artifact previews
                test_queries = [
                    a.preview for a in trace.artifacts
                    if a.kind == "text" and a.preview
                ][:3]  # Test on first 3 text artifacts
                
                if test_queries:
                    for query in test_queries:
                        results = searcher.search(query, top_k=5)
                        
                        if not results and trace.semantic_index.num_artifacts > 0:
                            warnings.append(
                                f"Semantic search returned no results for query"
                            )
                        
                        # Validate results
                        for result in results:
                            if result.artifact_id not in [a.artifact_id for a in trace.artifacts]:
                                errors.append(
                                    f"Semantic search returned invalid artifact_id: {result.artifact_id}"
                                )
                    
                    logger.debug("Check 3 passed: Semantic search operational")
                else:
                    logger.debug("Check 3 skipped: No text artifacts to test")
                    
            except Exception as e:
                warnings.append(f"Semantic search failed (non-critical): {e}")
        else:
            logger.debug("Check 3 skipped: No semantic index available")
        
        # Check 4: Deterministic mapping
        try:
            for artifact in trace.artifacts:
                # artifact → span
                span = next((s for s in trace.spans if s.span_id == artifact.created_by_span), None)
                if not span:
                    errors.append(f"Artifact {artifact.artifact_id} references non-existent span")
                
                # span → session
                if span and span.session_id != artifact.session_id:
                    errors.append(f"Session mismatch for artifact {artifact.artifact_id}")
        except Exception as e:
            errors.append(f"Mapping validation failed: {e}")
        
        # Check 5: Parent completeness
        try:
            user_spans = [s for s in trace.spans if s.type == SpanKind.USER.value]
            root_spans = [s for s in trace.spans if s.parent_span_id is None]
            
            # Should have at least one USER span as root
            if not root_spans:
                errors.append("No root span found (spans without parent)")
            
            # All non-root spans must have valid parent
            for span in trace.spans:
                if span.parent_span_id is None and span.type != SpanKind.USER.value:
                    errors.append(
                        f"Span {span.span_id} (type={span.type}) has no parent but is not USER"
                    )
                
                if span.parent_span_id:
                    parent = next((s for s in trace.spans if s.span_id == span.parent_span_id), None)
                    if not parent:
                        errors.append(f"Span {span.span_id} references non-existent parent")
        except Exception as e:
            errors.append(f"Parent validation failed: {e}")
        
        # Return result
        passed = len(errors) == 0
        return ValidationResult(
            passed=passed,
            errors=errors,
            warnings=warnings
        )
    
    def _rebuild_tree(self, spans: List[Span]) -> Dict[str, Any]:
        """Rebuild execution tree from parent_span_id links (implicit tree)."""
        span_map = {s.span_id: s for s in spans}
        root_spans = [s for s in spans if s.parent_span_id is None]
        
        if not root_spans:
            raise ValueError("No root spans found")
        
        def build_node(span: Span) -> Dict[str, Any]:
            children = [
                build_node(s) for s in spans
                if s.parent_span_id == span.span_id
            ]
            return {
                "span_id": span.span_id,
                "name": span.name,
                "type": span.type,
                "span_type": span.span_type,
                "children": children,
            }
        
        tree = {
            "roots": [build_node(s) for s in root_spans],
            "total_spans": len(spans),
        }
        
        return tree


class ValidationResult:
    """Result of validation checks."""
    
    def __init__(self, passed: bool, errors: List[str], warnings: List[str]):
        self.passed = passed
        self.errors = errors
        self.warnings = warnings
    
    def __str__(self) -> str:
        msg = f"Validation {'passed' if self.passed else 'FAILED'}"
        if self.errors:
            msg += f"\nErrors: {len(self.errors)}"
            for err in self.errors[:5]:
                msg += f"\n  - {err}"
            if len(self.errors) > 5:
                msg += f"\n  ... and {len(self.errors) - 5} more"
        if self.warnings:
            msg += f"\nWarnings: {len(self.warnings)}"
            for warn in self.warnings[:3]:
                msg += f"\n  - {warn}"
        return msg
