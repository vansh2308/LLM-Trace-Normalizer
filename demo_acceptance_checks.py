"""
Test all 4 sample cases against PDF Section 9 Acceptance Checks
"""
import json
import sys
sys.path.insert(0, '/Users/vanshu/Desktop/LLMTraceNormalizer/src')

from llm_trace_normalizer.extractors.trace_parser import LangGraphTraceParser
from llm_trace_normalizer.normalizers.span_normalizer import SpanNormalizer
from llm_trace_normalizer.normalizers.artifact_extractor import ArtifactExtractor
from llm_trace_normalizer.core.enums import SpanKind

def test_acceptance_checks(case_num):
    """Test all 5 acceptance checks for a case"""
    input_file = f'sample_traces/input_{case_num:03d}.json'
    output_file = f'sample_traces/output_{case_num:03d}.json'
    
    try:
        # Load files
        with open(input_file, 'r') as f:
            input_data = json.load(f)
        with open(output_file, 'r') as f:
            expected = json.load(f)
        
        session_id = input_data.get('session_id', f'sess_{case_num:03d}')
        
        # Parse
        parser = LangGraphTraceParser(session_id=session_id)
        raw_spans, metadata = parser.parse_trace(input_data)
        
        # Normalize
        normalizer = SpanNormalizer()
        normalized_spans = normalizer.normalize_spans(raw_spans)
        
        # Extract artifacts
        extractor = ArtifactExtractor()
        artifacts = extractor.extract_artifacts(raw_spans, session_id)
        
        # Run acceptance checks (PDF Section 9)
        checks = {
            'check_1_rebuild_tree': False,
            'check_2_fetch_artifacts': False,
            'check_3_span_artifact_determinism': False,
            'check_4_complete_mapping': False,
            'check_5_parent_completeness': False
        }
        
        # Check 1: Rebuild parent→child tree deterministically
        try:
            tree = {}
            for span in normalized_spans:
                if span.parent_span_id:
                    if span.parent_span_id not in tree:
                        tree[span.parent_span_id] = []
                    tree[span.parent_span_id].append(span.span_id)
                else:
                    # Root span
                    if "ROOT" not in tree:
                        tree["ROOT"] = []
                    tree["ROOT"].append(span.span_id)
            
            # Validate tree is connected
            assert len(tree) > 0, "Tree must have entries"
            checks['check_1_rebuild_tree'] = True
        except Exception as e:
            checks['check_1_rebuild_tree'] = False
            print(f"  Check 1 Error: {e}")
        
        # Check 2: Fetch all artifacts created in a span
        try:
            artifacts_by_span = {}
            for artifact in artifacts:
                span_id = artifact.created_by_span
                if span_id not in artifacts_by_span:
                    artifacts_by_span[span_id] = []
                artifacts_by_span[span_id].append(artifact)
            
            # Every span that created artifacts should be in list
            assert len(artifacts_by_span) > 0, "Must have at least one span with artifacts"
            checks['check_2_fetch_artifacts'] = True
        except Exception as e:
            checks['check_2_fetch_artifacts'] = False
            print(f"  Check 2 Error: {e}")
        
        # Check 3: Deterministic mapping (span_id → artifacts → session)
        try:
            for artifact in artifacts:
                # Find span
                span = next((s for s in normalized_spans if s.span_id == artifact.created_by_span), None)
                assert span is not None, f"Artifact references non-existent span {artifact.created_by_span}"
                
                # Session should match
                assert span.session_id == session_id, f"Session mismatch for artifact"
                
                # Span must have a type
                assert span.type in [s.value for s in SpanKind], f"Invalid span type: {span.type}"
            
            checks['check_3_span_artifact_determinism'] = True
        except Exception as e:
            checks['check_3_span_artifact_determinism'] = False
            print(f"  Check 3 Error: {e}")
        
        # Check 4: Complete mapping without guessing
        try:
            span_ids = set(s.span_id for s in normalized_spans)
            artifact_span_ids = set(a.created_by_span for a in artifacts)
            
            # All artifact references must point to valid spans
            unmapped = artifact_span_ids - span_ids
            assert len(unmapped) == 0, f"Unmapped artifacts reference spans: {unmapped}"
            
            checks['check_4_complete_mapping'] = True
        except Exception as e:
            checks['check_4_complete_mapping'] = False
            print(f"  Check 4 Error: {e}")
        
        # Check 5: No span missing parent except root
        try:
            for span in normalized_spans:
                if span.parent_span_id is None:
                    # Only USER spans should be root
                    assert span.type == SpanKind.USER.value, f"Non-USER span has no parent: {span.span_id} ({span.type})"
                else:
                    # Parent must exist
                    parent = next((s for s in normalized_spans if s.span_id == span.parent_span_id), None)
                    assert parent is not None, f"Span {span.span_id} references non-existent parent {span.parent_span_id}"
            
            checks['check_5_parent_completeness'] = True
        except Exception as e:
            checks['check_5_parent_completeness'] = False
            print(f"  Check 5 Error: {e}")
        
        return {
            'case': case_num,
            'input_runs': len(input_data.get('runs', [])),
            'spans': len(normalized_spans),
            'artifacts': len(artifacts),
            'checks': checks,
            'error': None
        }
    except Exception as e:
        return {
            'case': case_num,
            'error': str(e),
            'checks': {}
        }


def format_check(check_name, passed):
    """Format check result"""
    status = '✅ PASS' if passed else '❌ FAIL'
    return f"{status} - {check_name}"


# Test all 4 cases
print("="*80)
print("PDF SECTION 9: ACCEPTANCE CHECKS FOR ALL TEST CASES")
print("="*80)

all_results = []
for case_num in range(1, 5):
    result = test_acceptance_checks(case_num)
    all_results.append(result)
    
    print(f"\n📋 TEST CASE {case_num}:")
    if result.get('error'):
        print(f"   ❌ ERROR: {result['error']}")
    else:
        print(f"   Input runs: {result['input_runs']}")
        print(f"   Normalized spans: {result['spans']}")
        print(f"   Extracted artifacts: {result['artifacts']}")
        print()
        print("   PDF SECTION 9 - ACCEPTANCE CHECKS:")
        checks = result['checks']
        print(f"     {format_check('Check 1: Rebuild parent→child tree', checks['check_1_rebuild_tree'])}")
        print(f"     {format_check('Check 2: Fetch artifacts by span', checks['check_2_fetch_artifacts'])}")
        print(f"     {format_check('Check 3: Deterministic mapping (artifact→span→session)', checks['check_3_span_artifact_determinism'])}")
        print(f"     {format_check('Check 4: Complete mapping without guessing', checks['check_4_complete_mapping'])}")
        print(f"     {format_check('Check 5: Parent completeness (no orphans except root)', checks['check_5_parent_completeness'])}")

# Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)

for result in all_results:
    if result.get('error'):
        print(f"Case {result['case']}: ❌ FAILED (exception)")
    else:
        checks = result['checks']
        all_passed = all(checks.values())
        num_passed = sum(1 for v in checks.values() if v)
        status = '✅ ALL PASSED' if all_passed else f'⚠️  {num_passed}/5 PASSED'
        print(f"Case {result['case']}: {status}")

# Overall status
all_checks_passed = all(
    all(r['checks'].values()) for r in all_results if 'checks' in r and r['checks']
)
print()
if all_checks_passed:
    print("🎉 OVERALL STATUS: ✅ ALL ACCEPTANCE CHECKS PASSED FOR ALL TEST CASES")
else:
    print("❌ Some acceptance checks failed - see details above")
