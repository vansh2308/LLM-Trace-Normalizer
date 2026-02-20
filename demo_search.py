from llm_trace_normalizer.search.embedding_generator import EmbeddingGenerator
from llm_trace_normalizer.search.index_builder import SemanticIndexBuilder
from llm_trace_normalizer.search.search_interface import SemanticSearcher
from llm_trace_normalizer.core.models import Artifact

# 1) Prepare a small corpus of normalized Artifact objects (normally from normalized trace.artifacts)
artifacts = [
    Artifact(
        artifact_id="a1",
        session_id="sess1",
        created_by_span="s1",
        kind="text",
        role="user_input",
        payload_ref="inline://a1",
        preview="Jaipur is a very aesthetic city.",
    ),
    Artifact(
        artifact_id="a2",
        session_id="sess1",
        created_by_span="s2",
        kind="text",
        role="tool_output",
        payload_ref="inline://a2",
        preview="Udaipur is a great wedding destination",
    ),
]

# 2) Create EmbeddingGenerator and SemanticIndexBuilder
gen = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
builder = SemanticIndexBuilder(embedding_generator=gen)

# 3) Build SemanticIndex from normalized artifacts
semantic_index = builder.build_index(artifacts=artifacts, trace_id="trace1", session_id="sess1")

# 4) Initialize SemanticSearcher
searcher = SemanticSearcher(semantic_index, gen)

# 5) Run a query
results = searcher.search("Wedding destination ideas", top_k=1, similarity_threshold=0.0001)
print("=" * 60)
print("SEMANTIC SEARCH RESULTS")
print("=" * 60)
for r in results:
    print(f"\nRank {r.rank}: {r.artifact_id} (similarity: {r.similarity:.4f})")
    print(f"  Role: {r.role}, Kind: {r.kind}")
    print(f"  Text: {r.text_preview}")
    if r.full_artifact:
        print(f"  Full Artifact ID: {r.full_artifact.get('artifact_id')}")
        print(f"  Session: {r.full_artifact.get('session_id')}")

print("\n" + "=" * 60)
print("REVERSE LOOKUP (Vector → Text)")
print("=" * 60)

# 6) Retrieve full artifact by ID (inverse operation)
artifact_id = results[0].artifact_id if results else "a1"
full_artifact = searcher.get_artifact_by_id(artifact_id)
if full_artifact:
    print(f"\nRetrieved artifact: {artifact_id}")
    print(f"  Preview: {full_artifact.get('preview')}")
    print(f"  Role: {full_artifact.get('role')}")
    print(f"  Kind: {full_artifact.get('kind')}")
    print(f"  Payload Ref: {full_artifact.get('payload_ref')}")

print("\n" + "=" * 60)
print("ALTERNATIVE: Access full_artifact from search result")
print("=" * 60)

# 7) Access full_artifact directly from search results
if results and results[0].full_artifact:
    r = results[0]
    artifact = r.full_artifact
    print(f"\nFrom top result {r.artifact_id}:")
    print(f"  Full artifact fields: {list(artifact.keys())}")
    print(f"  Payload reference: {artifact.get('payload_ref')}")
