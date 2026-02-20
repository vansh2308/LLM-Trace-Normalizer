# LLM Trace Normalizer

Deterministic LLM trace normalizer that converts raw LangGraph/LLM execution traces deterministically into:
- **Spans** (execution tree) - What the system did
- **Artifacts** (semantic index) - What it said/used/produced


## Setup

```bash
# Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run tests
pytest tests/

# Basic usage
# 1. Full walkthrough of particular test case 
# python3 demo_walkthrough.py <test-case no (defaults to 2)>
python3 demo_walkthrough.py 4

# 2. Acceptance checks over all test cases
python3 demo_acceptance_checks.py

# 3. Semantic Search Demo
python3 demo_search.py
```

## Features

- ✅ Deterministic span extraction from LangGraph traces
- ✅ Automatic span type derivation (planning, retrieval, execution, verification, finalization)
- ✅ Artifact extraction with payloads (text, structured, metric, doc_ref)
- ✅ Parent-child span relationships (no cycles, deterministic nesting)
- ✅ Semantic search via text artifact embeddings using `FAISS Flat L2` index builder and `sentence-transformers/all-MiniLM-L6-v2` for generating 384-dim embedding vectors

## Architecture
```
src/llm_trace_normalizer/
├── core/              # Data models (Span, Artifact, etc.)
├── extractors/        # LangGraph trace parsing
├── normalizers/       # Span/artifact normalization
├── search/            # Semantic embedding & indexing
├── api/               # Entry Point
└── utils/             # Helpers
```



## 6. Data Flow Pipeline

```
┌──────────────────────────────────────┐
│       Raw LangGraph Trace            │
└────────────┬─────────────────────────┘
             │
             ▼
┌──────────────────────────────────────┐
│  v1: NORMALIZATION PIPELINE          │ 
│  (Steps 1-11)                        │
│  - Parse trace                       │
│  - Assign parents                    │
│  - Extract attributes                │
│  - Derive span types                 │
│  - Extract artifacts                 │
│  - Validate acceptance               │
└────────────┬─────────────────────────┘
             │
             ▼
┌──────────────────────────────────────┐
│  NormalizedTrace {                   │
│    spans: List[Span]                 │
│    artifacts: List[Artifact]         │  
│    span_artifact_map: List[Map]      │    
│  }                                   │
└────────────┬─────────────────────────┘
             │   [IF build_semantic_index=True]
             ▼ 
┌──────────────────────────────────────┐
│  STEP 8: BUILD SEMANTIC INDEX        │  
│  1. Filter: artifacts.kind == "text" │
│  2. Generate: embeddings (batch)     │
│  3. Index: FAISS index creation      │
│  4. Store: artifact_id → embedding   │
└────────────┬─────────────────────────┘
             │
             ▼
┌──────────────────────────────────────┐
│  SemanticIndex {                     │
│    index: FAISSIndex                 │  
│    metadata: [{                      │
│      artifact_id: str                │
│      session_id: str                 │
│      embedding: np.array(384)        │
│    }]                                │
│  }                                   │
└────────────┬─────────────────────────┘
             │
             ▼
┌──────────────────────────────────────┐
│  SEMANTIC SEARCH                     │
│  - Query by text similarity          │
│  - Find related artifacts            │
└──────────────────────────────────────┘
```


## Test Results Overview
| Test Case | Input Runs | Spans | Artifacts | Status |
|-----------|-----------|-------|-----------|--------|
| Case 1 | 8 | 8 | 8 | ✅ PASSED (5/5) |
| Case 2 | 10 | 10 | 10 | ✅ PASSED (5/5) |
| Case 3 | 10 | 10 | 10 | ✅ PASSED (5/5) |
| Case 4 | 18 | 18 | 18 | ✅ PASSED (5/5) |

## Author
- Github - [vansh2308](https://github.com/vansh2308)

