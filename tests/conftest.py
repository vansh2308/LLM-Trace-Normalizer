"""Test conftest - pytest fixtures."""

import pytest
from tests.fixtures.sample_traces import (
    simple_trace_json,
    complex_trace_with_branches_json,
    edge_case_trace_json,
    minimal_trace_json,
)


@pytest.fixture
def simple_trace():
    """Simple single-path trace."""
    return simple_trace_json()


@pytest.fixture
def complex_trace():
    """Complex trace with branches."""
    return complex_trace_with_branches_json()


@pytest.fixture
def edge_case_trace():
    """Edge case trace."""
    return edge_case_trace_json()


@pytest.fixture
def minimal_trace():
    """Minimal valid trace."""
    return minimal_trace_json()
