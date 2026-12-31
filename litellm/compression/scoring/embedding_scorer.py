"""
Semantic scoring via litellm.embedding().

Computes cosine similarity between the query embedding and each message embedding.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Final

from litellm.caching.dual_cache import DualCache


def _extract_content(message: Mapping[str, object]) -> str:
    """Extract text content from a message dict."""
    content: Final = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: Final[list[str]] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        return " ".join(parts)
    return ""


def _truncate_text(text: str, max_chars: int = 30000) -> str:
    """Truncate long text, keeping first and last portions."""
    if len(text) <= max_chars:
        return text
    half: Final = max_chars // 2
    return text[:half] + "\n...\n" + text[-half:]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    from litellm.litellm_core_utils.nytro_accel import cosine_similarity_f64

    if len(a) == len(b):
        nytro_val = cosine_similarity_f64(a, b)
        if nytro_val is not None:
            return nytro_val
    dot: Final = sum(x * y for x, y in zip(a, b))
    norm_a: Final = math.sqrt(sum(x * x for x in a))
    norm_b: Final = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def embedding_score_messages(
    query: str,
    messages: Sequence[Mapping[str, object]],
    model: str,
    cache: DualCache | None = None,
    embedding_model_params: Mapping[str, object] | None = None,
) -> list[float]:
    """
    Score each message's semantic similarity to the query using embeddings.

    Parameters:
        query: The reference text to score against.
        messages: List of message dicts with "content" fields.
        model: The embedding model to use (e.g., "text-embedding-3-small").
        cache: Optional DualCache for cross-turn embedding caching.
        embedding_model_params: Optional additional kwargs forwarded to
            ``litellm.embedding()``.

    Returns:
        List of float scores (cosine similarity), one per message.
    """
    import litellm

    texts: Final = [_truncate_text(query)]
    for msg in messages:
        texts.append(_truncate_text(_extract_content(msg)))

    # Filter out empty texts — replace with a placeholder to maintain indexing
    processed_texts: Final = [t if t.strip() else "empty" for t in texts]

    kwargs: dict[str, object] = {
        "model": model,
        "input": processed_texts,
        "caching": cache is not None,
    }
    if embedding_model_params:
        kwargs = {**kwargs, **embedding_model_params}

    response: Final = litellm.embedding(**kwargs)

    # Extract embedding vectors
    embeddings: Final = [item["embedding"] for item in response.data]

    query_embedding: Final = embeddings[0]
    candidates: Final = embeddings[1:]
    from litellm.litellm_core_utils.nytro_accel import batch_cosine_similarity_f64

    batch_scores = batch_cosine_similarity_f64(query_embedding, candidates)
    if batch_scores is not None:
        return batch_scores
    scores: Final[list[float]] = []
    for cand in candidates:
        scores.append(_cosine_similarity(query_embedding, cand))

    return scores
