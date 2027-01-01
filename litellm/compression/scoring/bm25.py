"""
Pure Python BM25 (Okapi BM25) relevance scorer.

No external dependencies — uses only stdlib.
"""

import math
import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import takewhile
from typing import Final


def _tokenize(text: str) -> list[str]:
    """Split text into lowercase tokens on word boundaries."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def _extract_content(message: Mapping[str, object]) -> str:
    """Extract text content from a message dict."""
    content: Final = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: Final = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        return " ".join(parts)
    return ""


def bm25_score_messages(
    query: str,
    messages: Sequence[Mapping[str, object]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """
    Score each message's relevance to the query using BM25 (Okapi BM25).

    Parameters:
        query: The reference text to score against (typically the last user message).
        messages: List of message dicts with "content" fields.
        k1: Term frequency saturation parameter.
        b: Length normalization parameter.

    Returns:
        List of float scores, one per message. Higher = more relevant.
    """
    query_terms: Final = _tokenize(query)
    if not query_terms:
        return [0.0] * len(messages)

    # Tokenize all documents
    doc_tokens: Final[list[list[str]]] = []
    for msg in messages:
        doc_tokens.append(_tokenize(_extract_content(msg)))

    n: Final = len(doc_tokens)
    if n == 0:
        return []

    # Average document length
    doc_lengths: Final = [len(dt) for dt in doc_tokens]
    avgdl: Final = sum(doc_lengths) / n if n > 0 else 1.0

    # Document frequency for each term
    df: Final[dict[str, int]] = {}
    for dt in doc_tokens:
        seen = set(dt)
        for term in seen:
            df[term] = df.get(term, 0) + 1

    # IDF for query terms
    idf: Final[dict[str, float]] = {}
    for term in set(query_terms):
        term_df = df.get(term, 0)
        # Standard BM25 IDF: log((N - df + 0.5) / (df + 0.5) + 1)
        idf[term] = math.log((n - term_df + 0.5) / (term_df + 0.5) + 1.0)

    # A query term with no exact match in a document also counts the document's tokens that start with it (min 4
    # chars), so "cook" matches "cooking" and "auth" matches "authentication" without a stemmer dependency. A pasted
    # log as the query has thousands of distinct terms, so each is looked up once per document, in a sorted
    # vocabulary rather than by a scan of it.
    query_term_counts: Final = Counter(term for term in query_terms if term in idf)

    def _expand_tf(query_term: str, tf_counts: Counter[str], vocabulary: Sequence[str]) -> int:
        """Sum TF across all doc tokens that are prefixed by query_term."""
        exact: Final = tf_counts.get(query_term, 0)
        if exact:
            return exact
        if len(query_term) < 4:
            return 0
        from_first_candidate: Final = (
            vocabulary[position] for position in range(bisect_left(vocabulary, query_term), len(vocabulary))
        )
        prefixed: Final = takewhile(lambda token: token.startswith(query_term), from_first_candidate)
        return sum(tf_counts[token] for token in prefixed)

    # Score each document
    scores: Final[list[float]] = []
    for i, dt in enumerate(doc_tokens):
        if not dt:
            scores.append(0.0)
            continue

        tf_counts = Counter(dt)
        vocabulary = sorted(tf_counts)
        dl = doc_lengths[i]
        score = 0.0

        for term, times_in_query in query_term_counts.items():
            tf = _expand_tf(term, tf_counts, vocabulary)
            if tf == 0:
                continue
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * dl / avgdl)
            score += times_in_query * idf[term] * numerator / denominator

        scores.append(score)

    return scores
