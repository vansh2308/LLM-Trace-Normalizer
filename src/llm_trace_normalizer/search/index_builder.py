"""FAISS index building for semantic search (Post Normalizatin)"""

import time
from typing import List, Dict, Any, Optional
import numpy as np
import faiss

from llm_trace_normalizer.core.models import Artifact
from llm_trace_normalizer.search.models import SemanticIndex, EmbeddedArtifact
from llm_trace_normalizer.search.embedding_generator import EmbeddingGenerator
from llm_trace_normalizer.utils.logger import get_logger

logger = get_logger("search.index_builder")


class SemanticIndexBuilder:
    """Build FAISS index from embeddings for similarity search."""
    
    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        metric_type: str = "L2",
        index_type: str = "Flat"
    ):
        """Initialize index builder.
        
        Args:
            embedding_generator: EmbeddingGenerator instance
            metric_type: "L2" or "cosine" (L2 is FAISS standard)
            index_type: "Flat" or "IVF64" etc
        """
        self.generator = embedding_generator
        self.metric_type = metric_type
        self.index_type = index_type
        self.embedding_dim = embedding_generator.get_embedding_dim()
    
    def build_index(
        self,
        artifacts: List[Artifact],
        trace_id: str,
        session_id: str,
        batch_size: int = 32
    ) -> SemanticIndex:
        """Build semantic index from artifacts.
        
        - Input: normalized artifacts
        - Filter: kind == "text" only
        - Process: generate embeddings, build FAISS index
        - Output: SemanticIndex with searchable vectors
        
        Args:
            artifacts: All artifacts from normalized trace
            trace_id: Trace identifier
            session_id: Session identifier
            batch_size: Batch size for embedding generation
            
        Returns:
            SemanticIndex ready for search
        """
        start_time = time.time()
        
        # Filter text artifacts only
        text_artifacts = [
            a for a in artifacts
            if a.kind == "text" and a.preview and a.preview.strip()
        ]
        
        if not text_artifacts:
            logger.warning(f"No text artifacts found for trace {trace_id}")
            # Return empty index
            empty_index = faiss.IndexFlatL2(self.embedding_dim)
            raw_bytes = faiss.serialize_index(empty_index)
            # faiss may return a numpy uint8 array; ensure Python bytes
            index_bytes = raw_bytes if isinstance(raw_bytes, (bytes, bytearray)) else raw_bytes.tobytes()
            return SemanticIndex(
                trace_id=trace_id,
                session_id=session_id,
                num_artifacts=0,
                embedding_dim=self.embedding_dim,
                model_name=self.generator.model_name,
                index_bytes=index_bytes,
                metadata=[],
                build_time_ms=0.0
            )
        
        logger.info(
            f"Building semantic index for {len(text_artifacts)} text artifacts "
            f"from {len(artifacts)} total artifacts"
        )
        
        # Extract texts for embedding
        texts = [a.preview for a in text_artifacts]
        
        # Generate embeddings
        embeddings = self.generator.embed_batch(texts, batch_size=batch_size)
        logger.debug(f"Generated embeddings: shape {embeddings.shape}")
        
        # Build FAISS index
        if self.index_type == "Flat":
            index = faiss.IndexFlatL2(self.embedding_dim)
        elif self.index_type == "IVF64":
            quantizer = faiss.IndexFlatL2(self.embedding_dim)
            index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, 64)
            index.train(embeddings)
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")
        
        # Add vectors to index
        index.add(embeddings)
        logger.info(f"Added {index.ntotal} vectors to FAISS index")
        
        # Build metadata (for result mapping)
        metadata = []
        for i, artifact in enumerate(text_artifacts):
            metadata.append({
                "index_position": i,
                "artifact_id": artifact.artifact_id,
                "span_id": artifact.created_by_span,
                "session_id": artifact.session_id,
                "role": artifact.role,
                "kind": artifact.kind,
                "text_length": len(artifact.preview),
                "text_preview": artifact.preview,
                "full_artifact": artifact.model_dump()
            })
        
        # Serialize index to bytes
        raw_bytes = faiss.serialize_index(index)
        index_bytes = raw_bytes if isinstance(raw_bytes, (bytes, bytearray)) else raw_bytes.tobytes()
        
        build_time_ms = (time.time() - start_time) * 1000
        
        return SemanticIndex(
            trace_id=trace_id,
            session_id=session_id,
            num_artifacts=len(text_artifacts),
            embedding_dim=self.embedding_dim,
            model_name=self.generator.model_name,
            index_bytes=index_bytes,
            metadata=metadata,
            build_time_ms=build_time_ms
        )
    
    def load_index_from_bytes(self, index_bytes: bytes) -> faiss.Index:
        """Deserialize FAISS index from bytes.
        Args:
            index_bytes: Serialized FAISS index
        Returns:
            FAISS Index object
        """
        return faiss.deserialize_index(index_bytes)
