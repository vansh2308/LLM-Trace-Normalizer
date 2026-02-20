from typing import List, Dict, Any, Optional
import numpy as np
import faiss

from llm_trace_normalizer.search.models import SemanticIndex, SearchResult
from llm_trace_normalizer.search.embedding_generator import EmbeddingGenerator
from llm_trace_normalizer.utils.logger import get_logger

logger = get_logger("search.search_interface")


class SemanticSearcher:
    """Query semantic index for similar artifacts"""
    
    def __init__(
        self,
        semantic_index: SemanticIndex,
        embedding_generator: EmbeddingGenerator
    ):
        """Initialize searcher.s
        Args:
            semantic_index: Pre-built semantic index
            embedding_generator: Same generator used for building
        """
        self.semantic_index = semantic_index
        self.generator = embedding_generator
        
        # Deserialize FAISS index
        index_bytes = semantic_index.index_bytes
        # faiss.deserialize_index expects a numpy uint8 array; convert if bytes
        if isinstance(index_bytes, (bytes, bytearray)):
            index_bytes = np.frombuffer(index_bytes, dtype=np.uint8)
        self.index = faiss.deserialize_index(index_bytes)
        self.metadata = semantic_index.metadata
        
        logger.debug(
            f"Initialized SemanticSearcher with {self.index.ntotal} indexed artifacts"
        )
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        similarity_threshold: float = 0.5
    ) -> List[SearchResult]:
        """Search index for similar artifacts.
        Query returns list of artifact_ids with similarity scores
        
        Args:
            query: Text query
            top_k: Return top K results
            similarity_threshold: Minimum similarity score (0-1)
            
        Returns:
            List[SearchResult] sorted by similarity (best first)
        """
        if not query or not query.strip():
            return []
        
        if self.index.ntotal == 0:
            logger.debug("Search called on empty index")
            return []
        
        # Embed query using same model as corpus
        query_embedding = self.generator.embed_text(query)
        query_embedding = np.array([query_embedding], dtype=np.float32)
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            # Skip if no match found (-1 means not found)
            if idx == -1:
                continue
            
            # Convert L2 distance to similarity score (0-1)
            # For L2: higher distance = less similar
            # Convert to similarity: similarity = 1 / (1 + distance)
            similarity = 1.0 / (1.0 + float(dist))
            
            if similarity < similarity_threshold:
                continue
            
            meta = self.metadata[int(idx)]
            
            result = SearchResult(
                artifact_id=meta["artifact_id"],
                span_id=meta["span_id"],
                session_id=meta["session_id"],
                rank=rank,
                similarity=similarity,
                text_preview=meta.get("text_preview", f"[{meta['text_length']} chars]"),
                role=meta.get("role"),
                kind=meta.get("kind"),
                full_artifact=meta.get("full_artifact")
            )
            results.append(result)
        
        logger.debug(
            f"Search query returned {len(results)} results "
            f"(top_k={top_k}, threshold={similarity_threshold})"
        )
        
        return results
    
    def get_artifact_by_id(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve full artifact object by ID.
        
        Args:
            artifact_id: Artifact ID to retrieve
            
        Returns:
            Full artifact dict or None if not found
        """
        for meta in self.metadata:
            if meta["artifact_id"] == artifact_id:
                return meta.get("full_artifact")
        return None
    
    def search_by_role(
        self,
        query: str,
        role: str,
        top_k: int = 10
    ) -> List[SearchResult]:
        """Search filtered by artifact role.
        
        Args:
            query: Text query
            role: Artifact role (user, llm, tool, etc)
            top_k: Return top K results
            
        Returns:
            List[SearchResult] filtered by role
        """
        results = self.search(query, top_k=top_k * 2) 
        filtered = [r for r in results if r.role == role]
        return filtered[:top_k]
    
    def search_by_session(
        self,
        query: str,
        session_id: str,
        top_k: int = 10
    ) -> List[SearchResult]:
        """Search filtered by session.
        Args:
            query: Text query
            session_id: Session to filter
            top_k: Return top K results
            
        Returns:
            List[SearchResult] from specific session
        """
        results = self.search(query, top_k=top_k * 2) 
        filtered = [r for r in results if r.session_id == session_id]
        return filtered[:top_k]
