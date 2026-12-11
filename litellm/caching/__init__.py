from litellm._lazy_exports import lazy_exports

__getattr__ = lazy_exports(
    __name__,
    {
        "AzureBlobCache": ".azure_blob_cache",
        "Cache": ".caching",
        "LiteLLMCacheType": ".caching",
        "DualCache": ".dual_cache",
        "GCSCache": ".gcs_cache",
        "InMemoryCache": ".in_memory_cache",
        "QdrantSemanticCache": ".qdrant_semantic_cache",
        "RedisCache": ".redis_cache",
        "RedisClusterCache": ".redis_cluster_cache",
        "RedisSemanticCache": ".redis_semantic_cache",
        "S3Cache": ".s3_cache",
    },
)
