#!/usr/bin/env python3
""" Deatailed run-through for particular test case """

import json
import sys
import argparse

from llm_trace_normalizer.extractors.trace_parser import LangGraphTraceParser
from llm_trace_normalizer.normalizers.span_normalizer import SpanNormalizer
from llm_trace_normalizer.normalizers.artifact_extractor import ArtifactExtractor



def print_tree(all_spans, parent_id=None, indent=0, max_depth=None):
    """Print hierarchical tree with depth limit."""
    if max_depth is not None and indent >= max_depth:
        return
    
    children = sorted([s for s in all_spans if s.parent_span_id == parent_id], key=lambda s: s.start_ts)
    for i, span in enumerate(children):
        is_last = i == len(children) - 1
        prefix = "└─ " if is_last else "├─ "
        status = "✓" if span.status == "ok" else "❌"
        indent_str = "  " * indent
        
        duration = span.end_ts - span.start_ts
        print(f"{indent_str}{prefix}{status} {span.name} ({duration}ms)")
        
        print_tree(all_spans, span.span_id, indent + 1)



def main():
    parser = argparse.ArgumentParser(description="Demo walkthrough for normalized traces")
    parser.add_argument(
        "case",
        type=int,
        nargs='?',
        default=2,
        help="Input case number (1-4). Defaults to 2"
    )
    args = parser.parse_args()

    case_num = args.case
    if case_num < 1 or case_num > 4:
        print("case must be between 1 and 4")
        sys.exit(2)

    input_path = f"sample_traces/input_{case_num:03d}.json"
    output_path = f"sample_traces/output_{case_num:03d}.json"

    # Load input trace
    with open(input_path, 'r') as f:
        input_data = json.load(f)
    
    session_id = input_data.get('session_id', 'sess_default')
    print(f"\n{'='*40} Session ID: {session_id} {'='*40}\n")
    
    # Parse the trace
    parser = LangGraphTraceParser(session_id=session_id)
    raw_spans, metadata = parser.parse_trace(input_data)

    # Normalize spans
    normalizer = SpanNormalizer()
    normalized_spans = normalizer.normalize_spans(raw_spans)

    
    print(f"\n{'='*42} NORMALIZED SPANS {'='*42}\n")
    print(f"Total normalized spans: {len(normalized_spans)}")
    for i, span in enumerate(normalized_spans):
        print(f"{i+1}: {span.span_id}: {span.name if hasattr(span, 'name') else 'N/A'} (type: {span.type if hasattr(span, 'type') else 'N/A'}) (parentId: {span.parent_span_id})")
    print(f"\n{'='*105}\n")
    
    # Extract artifacts
    artifact_extractor = ArtifactExtractor()
    artifacts = artifact_extractor.extract_artifacts(raw_spans, session_id=session_id)
    
    print(f"\n{'='*47} ARTIFACTS {'='*47}\n")
    print(f"Total artifacts: {len(artifacts)}")
    for i, artifact in enumerate(artifacts):
        # Handle both dict and object formats
        role = artifact.get('role') if isinstance(artifact, dict) else getattr(artifact, 'role', 'N/A')
        kind = artifact.get('kind', 'N/A') if isinstance(artifact, dict) else getattr(artifact, 'kind', 'N/A')
        # payloadRef = artifact.get('', 'N/A') if isinstance(artifact, dict) else getattr(artifact, 'kind', 'N/A')
        payloadRef = artifact.payload_ref
        
        print(f"{i+1}. {role} (kind: {kind}),  path: {payloadRef}")


    print(f"\n{'='*47} REBUILT TREE {'='*47}\n")

    print_tree(all_spans=normalized_spans)
    
    # Load expected output
    try:
        with open(output_path, 'r') as f:
            expected = json.load(f)
    except FileNotFoundError:
        expected = {}
        print(f"Warning: expected output file not found: {output_path}")

    
    # Compare
    print(f"\n\n\n{'='*47} COMPARISON {'='*47}\n")
    print(f"Spans match: {len(normalized_spans) == len(expected.get('spans', []))}")
    print(f"  Generated: {len(normalized_spans)}, Expected: {len(expected.get('spans', []))}")
    print(f"Artifacts match: {len(artifacts) == len(expected.get('artifacts', []))}")
    print(f"  Generated: {len(artifacts)}, Expected: {len(expected.get('artifacts', []))}")
    print("\n\n")




if __name__ == '__main__':
    main()
