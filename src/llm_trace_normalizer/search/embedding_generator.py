"""
Embedding generation for text artifacts
Generate embeddings for text artifacts to enable similarity search.
"""

from typing import List
import numpy as np

from sentence_transformers import SentenceTransformer

from llm_trace_normalizer.utils.logger import get_logger

logger = get_logger("search.embedding_generator")

class EmbeddingGenerator:
    """Generate embeddings for text artifacts using sentence-transformers."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        """Initialize embedding generator.
        
        Args:
            model_name: HuggingFace model name (default: all-MiniLM-L6-v2)
            device: CPU or CUDA device (default: CPU)
        """
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        logger.info(
            f"Initialized EmbeddingGenerator: {model_name} "
            f"({self.embedding_dim}-dim) on {device}"
        )
    
    def embed_text(self, text: str) -> np.ndarray:
        """Embed single text string.
        Args:
            text: Text to embed
        Returns:
            np.ndarray of shape (embedding_dim,)
        """
        if not text or not text.strip():
            return np.zeros(self.embedding_dim, dtype=np.float32)
        
        truncated = text[:2000] if len(text) > 2000 else text
        embedding = self.model.encode(truncated, convert_to_numpy=True)
        return np.array(embedding, dtype=np.float32)
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed batch of texts efficiently.
        Args:
            texts: List of text strings
            batch_size: Batch size for processing
        Returns:
            np.ndarray of shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        
        truncated = [
            (t[:2000] if len(t) > 2000 else t) if t else ""
            for t in texts
        ]
        embeddings = self.model.encode(
            truncated,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        return np.array(embeddings, dtype=np.float32)
    
    def get_embedding_dim(self) -> int:
        """Get dimensionality of embeddings."""
        return self.embedding_dim
