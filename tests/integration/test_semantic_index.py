'''
Test embedding generation, index building, and search functionality.
'''

import pytest
import numpy as np
from typing import List

from llm_trace_normalizer.search.embedding_generator import EmbeddingGenerator
from llm_trace_normalizer.search.index_builder import SemanticIndexBuilder
from llm_trace_normalizer.search.search_interface import SemanticSearcher
from llm_trace_normalizer.core.models import Artifact, NormalizedTrace
from llm_trace_normalizer.api.normalizer_api import TraceNormalizer


class TestEmbeddingGenerator:
    """Test embedding generation from text."""
    
    def test_initialization(self):
        """Test embedding generator initialization."""
        generator = EmbeddingGenerator()
        assert generator.embedding_dim == 384
        assert generator.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    
    def test_embed_text_simple(self):
        """Test embedding single text."""
        generator = EmbeddingGenerator()
        
        text = "Hello world"
        embedding = generator.embed_text(text)
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)
        assert embedding.dtype == np.float32
    
    def test_embed_text_empty(self):
        """Test embedding empty text returns zero vector."""
        generator = EmbeddingGenerator()
        
        embedding = generator.embed_text("")
        assert np.allclose(embedding, np.zeros(384))
    
    def test_embed_text_deterministic(self):
        """Test same text produces same embedding."""
        generator = EmbeddingGenerator()
        
        text = "The quick brown fox"
        emb1 = generator.embed_text(text)
        emb2 = generator.embed_text(text)
        
        assert np.allclose(emb1, emb2)
    
    def test_embed_batch(self):
        """Test batch embedding."""
        generator = EmbeddingGenerator()
        
        texts = [
            "First document",
            "Second document",
            "Third document"
        ]
        embeddings = generator.embed_batch(texts)
        
        assert embeddings.shape == (3, 384)
        assert embeddings.dtype == np.float32
    
    def test_embed_batch_empty(self):
        """Test batch embedding with empty list."""
        generator = EmbeddingGenerator()
        
        embeddings = generator.embed_batch([])
        assert embeddings.shape == (0, 384)
    
    def test_embed_text_truncation(self):
        """Test long text is truncated."""
        generator = EmbeddingGenerator()
        
        # Very long text
        long_text = "word " * 1000
        embedding = generator.embed_text(long_text)
        
        assert embedding.shape == (384,)


class TestSemanticIndexBuilder:
    """Test FAISS index building."""
    
    def test_initialization(self):
        """Test index builder initialization."""
        generator = EmbeddingGenerator()
        builder = SemanticIndexBuilder(generator)
        
        assert builder.embedding_dim == 384
        assert builder.metric_type == "L2"
        assert builder.index_type == "Flat"


class TestSemanticSearcher:
    """Test semantic search queries."""
    
    pass 


class TestSemanticIndexIntegration:
    """Integration tests with full normalization pipeline."""
    
    def test_normalization_with_semantic_index_disabled(self):
        """Test that semantic index can be disabled during normalization."""
        normalizer = TraceNormalizer()
        
        # Minimal trace with text artifacts
        trace_data = {
            "root": [
                {
                    "__type": "dict",
                    "events": [
                        {
                            "type": "on_chain_start",
                            "name": "Agent",
                            "run_id": "run_1",
                            "parent_run_id": None,
                            "input": "What is machine learning?",
                        },
                        {
                            "type": "on_chain_end",
                            "name": "Agent",
                            "run_id": "run_1",
                            "output": "Machine learning is a subset of AI",
                        },
                    ]
                }
            ]
        }
        
        # Normalize WITHOUT semantic index (default behavior)
        normalized = normalizer.normalize(trace_data, build_semantic_index=False)
        
        # Should have basic normalized trace
        assert normalized.trace_id is not None
        assert normalized.session_id is not None
        # Semantic index should be None
        assert normalized.semantic_index is None

