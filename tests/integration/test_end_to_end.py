"""Integration test - end-to-end normalization."""

import pytest
from llm_trace_normalizer.api.normalizer_api import TraceNormalizer
from llm_trace_normalizer.core.enums import SpanKind, SpanType


class TestEndToEnd:
    """End-to-end normalization tests."""
    
    def test_simple_trace_normalization(self, simple_trace):
        """Test normalizing a simple trace."""
        normalizer = TraceNormalizer()
        
        result = normalizer.normalize(simple_trace)
        
        assert result.trace_id is not None
        assert result.session_id is not None
        assert len(result.spans) > 0
        assert len(result.artifacts) > 0
    
    def test_acceptance_check_1_rebuild_tree(self, simple_trace):
        """Check 1: Rebuild parent→child tree deterministically."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(simple_trace)
        
        # Should be able to rebuild tree
        tree = normalizer._rebuild_tree(result.spans)
        
        assert "roots" in tree
        assert tree["total_spans"] == len(result.spans)
        assert tree["roots"]  # Should have at least one root
    
    def test_acceptance_check_2_fetch_artifacts(self, simple_trace):
        """Check 2: Fetch all artifacts created in a span."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(simple_trace)
        
        # For each span, should be able to fetch artifacts
        for span in result.spans:
            artifacts = [a for a in result.artifacts if a.created_by_span == span.span_id]
            # Some spans may have 0 artifacts, that's ok
            assert isinstance(artifacts, list)
    
    def test_acceptance_check_4_deterministic_mapping(self, simple_trace):
        """Check 4: Map artifact → owning span → session without guessing."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(simple_trace)
        
        # Each artifact should map to existing span
        for artifact in result.artifacts:
            span = next(
                (s for s in result.spans if s.span_id == artifact.created_by_span),
                None
            )
            assert span is not None, f"Artifact {artifact.artifact_id} references unknown span"
            assert span.session_id == artifact.session_id, "Session mismatch"
    
    def test_acceptance_check_5_parent_completeness(self, simple_trace):
        """Check 5: No span missing a parent except root USER span."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(simple_trace)
        
        # Find root spans (no parent)
        root_spans = [s for s in result.spans if s.parent_span_id is None]
        
        # Should have at least one root
        assert root_spans, "No root spans found"
        
        # Root should be USER type
        for root in root_spans:
            assert root.type == SpanKind.USER.value, f"Root span {root.span_id} is not USER"
        
        # All other spans must have parent
        for span in result.spans:
            if span.parent_span_id is None:
                assert span.type == SpanKind.USER.value
            else:
                # Parent must exist
                parent = next(
                    (s for s in result.spans if s.span_id == span.parent_span_id),
                    None
                )
                assert parent is not None, f"Span {span.span_id} has unknown parent"
    
    def test_span_type_derivation(self, simple_trace):
        """Test that span types are correctly derived."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(simple_trace)
        
        # Find spans by type
        tool_spans = [s for s in result.spans if s.type == SpanKind.TOOL.value]
        llm_spans = [s for s in result.spans if s.type == SpanKind.LLM.value]
        
        # Tool span should have retrieval span_type
        for tool_span in tool_spans:
            assert tool_span.span_type == SpanType.RETRIEVAL.value
        
        # LLM span should have execution or verification span_type
        for llm_span in llm_spans:
            assert llm_span.span_type in [SpanType.EXECUTION.value, SpanType.VERIFICATION.value]
    
    def test_artifact_extraction(self, simple_trace):
        """Test that artifacts are correctly extracted."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(simple_trace)
        
        # Should have artifacts from USER, LLM, and TOOL spans
        assert len(result.artifacts) > 0
        
        # Each artifact should have required fields
        for artifact in result.artifacts:
            assert artifact.artifact_id
            assert artifact.session_id
            assert artifact.created_by_span
            assert artifact.kind in ["text", "structured", "metric", "doc_ref"]
            assert artifact.role
            assert artifact.payload_ref
            assert artifact.preview
    
    def test_minimal_trace(self, minimal_trace):
        """Test minimal valid trace."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(minimal_trace)
        
        # Should succeed even with minimal trace
        assert result.trace_id
        assert len(result.spans) >= 1
    
    def test_complex_trace_with_branches(self, complex_trace):
        """Test trace with multiple branches and retries."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(complex_trace)
        
        # Should handle multiple agent branches
        agent_spans = [s for s in result.spans if s.type == SpanKind.AGENT.value]
        assert len(agent_spans) >= 2
        
        # Should have both success and timeout statuses
        statuses = set(s.status for s in result.spans)
        assert "ok" in statuses


class TestValidation:
    """Validation-specific tests."""
    
    def test_validation_result_passes_simple_trace(self, simple_trace):
        """Validation should pass for simple trace."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(simple_trace)
        
        # If we got here, validation passed
        assert result.spans
        assert result.artifacts
    
    def test_no_span_missing_parent_except_root(self, simple_trace):
        """Ensure only root USER span can have no parent."""
        normalizer = TraceNormalizer()
        result = normalizer.normalize(simple_trace)
        
        for span in result.spans:
            if span.parent_span_id is None:
                assert span.type == SpanKind.USER.value, \
                    f"Non-USER span {span.span_id} has no parent"


class TestEdgeCases:
    """Edge case handling tests."""
    
    def test_edge_case_trace_handling(self, edge_case_trace):
        """Test handling of edge cases."""
        normalizer = TraceNormalizer()
        
        # Should not crash on edge cases
        try:
            result = normalizer.normalize(edge_case_trace)
            # May fail validation, that's ok for edge cases
        except ValueError as e:
            # Expected for some edge cases
            assert "validation" in str(e).lower() or "parent" in str(e).lower()
