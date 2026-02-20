"""Configuration management"""

from typing import Optional
from pydantic_settings import BaseSettings


class NormalizationConfig(BaseSettings):
    """
    Configuration for normalization pipeline.
    """
    
    # Timing configuration
    clock_skew_threshold: float = 0.01  
    allow_negative_durations: bool = False
    round_timestamps: bool = True
    timestamp_precision: str = "milliseconds"  
    
    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = None
    
    class Config:
        env_prefix = "LLM_TRACE_NORMALIZER_"
        case_sensitive = False


class SemanticSearchConfig(BaseSettings):
    """Configuration for semantic search and embeddings."""
    
    # Embeddings
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    device: str = "cpu"  # or "cuda"
    
    # FAISS Index
    metric_type: str = "L2"  # or "cosine"
    index_type: str = "Flat"  # or "IVF64" for large datasets
    nprobe: int = 8
    use_gpu: bool = False
    
    # Search
    top_k: int = 10
    similarity_threshold: float = 0.7
    batch_size: int = 32
    
    # Content Selection for Embedding
    embed_span_names: bool = True
    embed_descriptions: bool = True
    embed_artifact_content: bool = True
    embed_error_messages: bool = True
    max_text_length: int = 512  # Truncate before embedding
    
    # Persistence
    persist_index: bool = True
    index_path: str = "./indices/traces.faiss"
    metadata_path: str = "./indices/metadata.pkl"
    
    class Config:
        env_prefix = "LLM_TRACE_SEARCH_"
        case_sensitive = False


class StorageConfig(BaseSettings):
    """Configuration for blob storage and persistence."""
    
    blob_storage_path: str = "./data/blobs"
    trace_db_path: str = "./data/traces"
    artifact_max_size_bytes: int = 1_000_000
    
    class Config:
        env_prefix = "LLM_TRACE_STORAGE_"
        case_sensitive = False


normalization_config = NormalizationConfig()
search_config = SemanticSearchConfig()
storage_config = StorageConfig()
