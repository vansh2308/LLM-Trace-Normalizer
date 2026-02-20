from typing import Any, Dict, List


def simple_trace_json() -> Dict[str, Any]:
    """Simple single-path LangGraph trace for testing.
    
    Structure:
    USER (user question)
      └─ CONTROL (planning)
        ├─ TOOL (retrieval)
        │   └─ LLM (summarization)
        └─ STATE (finalize)
    """
    return {
        "version": "1.0",
        "source": "langgraph",
        "runs": [
            # USER span
            {
                "id": "run_001_user",
                "type": "user",
                "name": "user_question",
                "start_time": "2026-02-18T10:00:00Z",
                "end_time": "2026-02-18T10:00:01Z",
                "status": "success",
                "message": "What is machine learning?",
            },
            # CONTROL (planner) span
            {
                "id": "run_002_control",
                "type": "planner",
                "name": "plan_response",
                "parent_id": "run_001_user",
                "start_time": "2026-02-18T10:00:01Z",
                "end_time": "2026-02-18T10:00:02Z",
                "status": "success",
                "output": {
                    "steps": ["retrieve_docs", "summarize", "format_response"]
                },
            },
            # TOOL (retrieval) span
            {
                "id": "run_003_tool",
                "type": "tool",
                "name": "document_search",
                "tool": "vector_search",
                "parent_id": "run_002_control",
                "start_time": "2026-02-18T10:00:02Z",
                "end_time": "2026-02-18T10:00:04Z",
                "status": "success",
                "input": {"query": "machine learning definition"},
                "result": [
                    {
                        "content": "Machine learning is a subset of artificial intelligence...",
                        "score": 0.95,
                    }
                ],
            },
            # LLM (summarization) span
            {
                "id": "run_004_llm",
                "type": "llm",
                "name": "summarize_docs",
                "model": "gpt-4",
                "parent_id": "run_003_tool",
                "start_time": "2026-02-18T10:00:04Z",
                "end_time": "2026-02-18T10:00:06Z",
                "status": "success",
                "prompt": "Summarize the following documents:\n...",
                "output": "Machine learning is a subset of AI that enables systems to learn from data.",
                "tokens": 145,
            },
            # STATE (finalize) span
            {
                "id": "run_005_state",
                "type": "state",
                "name": "finalize_response",
                "parent_id": "run_002_control",
                "start_time": "2026-02-18T10:00:06Z",
                "end_time": "2026-02-18T10:00:07Z",
                "status": "success",
                "output": "Here's what I found: Machine learning is a subset of AI...",
            },
        ]
    }


def complex_trace_with_branches_json() -> Dict[str, Any]:
    """Complex LangGraph trace with multiple branches and retries.
    
    Structure:
    USER
      └─ CONTROL (router)
        ├─ AGENT (subagent_1)
        ├─ AGENT (subagent_2)  [TIMEOUT]
        └─ AGENT (subagent_2_retry) [SUCCESS]
    """
    return {
        "version": "1.0",
        "source": "langgraph",
        "runs": [
            {
                "id": "run_001_user",
                "type": "user",
                "name": "user_input",
                "start_time": "2026-02-18T10:00:00Z",
                "end_time": "2026-02-18T10:00:01Z",
                "status": "success",
                "message": "Process this in parallel",
            },
            {
                "id": "run_002_router",
                "type": "planner",
                "name": "route_to_agents",
                "parent_id": "run_001_user",
                "start_time": "2026-02-18T10:00:01Z",
                "end_time": "2026-02-18T10:00:02Z",
                "status": "success",
                "output": {"route": "parallel_agents"},
            },
            # Branch 1
            {
                "id": "run_003_agent1",
                "type": "agent",
                "name": "subagent_task_1",
                "parent_id": "run_002_router",
                "start_time": "2026-02-18T10:00:02Z",
                "end_time": "2026-02-18T10:00:05Z",
                "status": "success",
                "output": {"result": "task_1_complete"},
            },
            # Branch 2 - times out
            {
                "id": "run_004_agent2",
                "type": "agent",
                "name": "subagent_task_2",
                "parent_id": "run_002_router",
                "start_time": "2026-02-18T10:00:02Z",
                "end_time": "2026-02-18T10:00:32Z",  # 30s timeout
                "status": "timeout",
                "error": {"message": "Execution timeout"},
            },
            # Retry
            {
                "id": "run_004_agent2_retry",
                "type": "agent",
                "name": "subagent_task_2_retry",
                "parent_id": "run_002_router",
                "start_time": "2026-02-18T10:00:32Z",
                "end_time": "2026-02-18T10:00:35Z",
                "status": "success",
                "output": {"result": "task_2_complete"},
            },
        ]
    }


def edge_case_trace_json() -> Dict[str, Any]:
    """Edge case trace with problematic patterns."""
    return {
        "version": "1.0",
        "source": "langgraph",
        "runs": [
            # Missing parent
            {
                "id": "run_001_orphan",
                "type": "tool",
                "name": "orphan_span",
                "start_time": "2026-02-18T10:00:00Z",
                "end_time": "2026-02-18T10:00:01Z",
                "status": "success",
            },
            # Clock skew (end before start)
            {
                "id": "run_002_skew",
                "type": "llm",
                "name": "skewed_span",
                "start_time": "2026-02-18T10:00:05Z",
                "end_time": "2026-02-18T10:00:03Z",  # Earlier than start
                "status": "success",
            },
            # Large artifact
            {
                "id": "run_003_large",
                "type": "tool",
                "name": "large_output",
                "start_time": "2026-02-18T10:00:10Z",
                "end_time": "2026-02-18T10:00:11Z",
                "status": "success",
                "result": "x" * 2_000_000,  # 2MB
            },
        ]
    }


def minimal_trace_json() -> Dict[str, Any]:
    """Minimal valid trace."""
    return {
        "runs": [
            {
                "id": "user_1",
                "type": "user",
                "name": "input",
                "start_time": "2026-02-18T10:00:00Z",
                "end_time": "2026-02-18T10:00:01Z",
                "message": "Hello",
            }
        ]
    }
