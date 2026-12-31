"""Optional Nytro-accelerated primitives for LiteLLM hot paths.

All helpers honor ``LITELLM_DISABLE_NYTRO=1`` and fall back cleanly to pure
Python when ``nytro`` is not installed.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

_DISABLED = os.environ.get("LITELLM_DISABLE_NYTRO", "").strip().lower() in {
    "1",
    "true",
    "yes",
}
_NYTRO_CHECKED = False
_NYTRO_MODS: dict[str, Any] = {}
_KERNELS: dict[str, Any] = {}


def _load_nytro() -> dict[str, Any] | None:
    global _NYTRO_CHECKED
    if _DISABLED:
        return None
    if _NYTRO_CHECKED:
        return _NYTRO_MODS or None
    _NYTRO_CHECKED = True
    try:
        from nytro.stdlib import audio, codecs, reduce, stats

        _NYTRO_MODS["audio"] = audio
        _NYTRO_MODS["codecs"] = codecs
        _NYTRO_MODS["reduce"] = reduce
        _NYTRO_MODS["stats"] = stats
    except Exception:
        _NYTRO_MODS.clear()
        return None
    return _NYTRO_MODS


def is_available() -> bool:
    """Return True when Nytro stdlib acceleration is active."""
    return _load_nytro() is not None


def _get_batch_cosine_f64() -> Any | None:
    if "batch_cosine_f64" in _KERNELS:
        return _KERNELS["batch_cosine_f64"]
    if _load_nytro() is None:
        return None
    from nytro import MutSlice, Slice, f64, i32, requires, sqrt, verified

    @verified
    def _batch_cosine_f64(
        query: Slice[f64],
        matrix: Slice[f64],
        out: MutSlice[f64],
        m: i32,
        d: i32,
    ):
        requires(m >= 0)
        requires(d > 0)
        requires(len(query) >= d)
        requires(len(out) >= m)
        requires(len(matrix) >= m * d)
        nq = 0.0
        for j in range(d):
            qv = query[j]
            nq = nq + qv * qv
        norm_q = sqrt(nq)
        if norm_q <= 0.0:
            for r in range(m):
                out[r] = 0.0
        else:
            for r in range(m):
                base = r * d
                dot = 0.0
                nv = 0.0
                for j in range(d):
                    qv = query[j]
                    vv = matrix[base + j]
                    dot = dot + qv * vv
                    nv = nv + vv * vv
                norm_v = sqrt(nv)
                denom = norm_q * norm_v
                if denom > 0.0:
                    val = dot / denom
                    if val > 1.0:
                        val = 1.0
                    if val < -1.0:
                        val = -1.0
                    out[r] = val
                else:
                    out[r] = 0.0

    _KERNELS["batch_cosine_f64"] = _batch_cosine_f64
    return _batch_cosine_f64


def cosine_similarity_f64(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Compute scaled cosine similarity via Nytro when vector size clears crossover."""
    if len(left) < 64:
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    return float(mods["reduce"].cosine_similarity_scaled_f64(left, right))


def batch_cosine_similarity_f64(
    query: Sequence[float], vectors: Sequence[Sequence[float]]
) -> list[float] | None:
    """Compute cosine similarity between one query and M vectors in a single Nytro pass."""
    m = len(vectors)
    d = len(query)
    if m < 4 or d < 64:
        return None
    fn = _get_batch_cosine_f64()
    if fn is None:
        return None
    from itertools import chain
    import numpy as np

    q_arr = np.ascontiguousarray(query, dtype=np.float64)
    if isinstance(vectors, np.ndarray):
        if vectors.ndim != 2 or vectors.shape != (m, d):
            return None
        mat_flat = np.ascontiguousarray(vectors, dtype=np.float64).ravel()
    else:
        if any(len(v) != d for v in vectors):
            return None
        mat_flat = np.fromiter(
            chain.from_iterable(vectors), dtype=np.float64, count=m * d
        )
    out = np.empty(m, dtype=np.float64)
    fn(q_arr, mat_flat, out, int(m), int(d))
    return out.tolist()


def sliding_window_rate_check(
    timestamps_ms: Any,
    token_counts: Any,
    window_ms: int,
    max_rpm: int,
    max_tpm: int,
) -> Any | None:
    """Run Z3-verified monotonic sliding-window RPM/TPM admission when available."""
    mods = _load_nytro()
    if mods is None:
        return None
    try:
        from nytro.stdlib import serving

        fn = getattr(serving, "sliding_window_rate_check_i64", None)
    except Exception:
        fn = None
    if fn is None:
        return None
    return fn(timestamps_ms, token_counts, int(window_ms), int(max_rpm), int(max_tpm))


def nearest_rank_percentile_f64(
    samples: Sequence[float], percentile: float
) -> float | None:
    """Compute nearest-rank percentile via Nytro when sample count clears crossover."""
    if len(samples) < 128:
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    res = mods["stats"].percentiles_f64(
        samples, [percentile], method="nearest_rank"
    )
    return float(res[0])


def all_finite_f64(samples: Sequence[float]) -> bool | None:
    """Return True/False if all elements are finite via Nytro, or None on fallback."""
    if len(samples) < 128:
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    return bool(mods["stats"].all_finite_f64(samples) == 1)


def bm25_score_csr(
    term_idf: Any,
    term_ptr: Any,
    doc_ids: Any,
    tfs: Any,
    doc_lens: Any,
    avg_dl: float,
    k1: float,
    b: float,
    out_scores: Any,
) -> Any | None:
    """Score CSR BM25 matrix via Nytro when document count clears crossover."""
    if len(doc_lens) < 8:
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    return mods["stats"].bm25_score_csr_f64(
        term_idf,
        term_ptr,
        doc_ids,
        tfs,
        doc_lens,
        float(avg_dl),
        k1=float(k1),
        b=float(b),
        out_scores=out_scores,
    )


def pcm16_stream_resample(
    pcm: bytes | bytearray | memoryview,
    carry: bytes,
    src_rate: int,
    dst_rate: int,
    pos: float = 0.0,
) -> tuple[bytes, bytes, float] | None:
    """Stateful streaming PCM16 resampler via Nytro (sheds audioop-lts)."""
    mods = _load_nytro()
    if mods is None:
        return None
    out, next_carry, next_pos = mods["audio"].pcm16_stream_resample_u8(
        pcm, carry, src_rate, dst_rate, pos
    )
    return bytes(out), bytes(next_carry), float(next_pos)


def validate_utf8_bytes(data: bytes) -> bool | None:
    """Validate UTF-8 byte buffer via Nytro SIMD for large buffers."""
    if len(data) < 4096:
        return None
    mods = _load_nytro()
    if mods is None:
        return None
    status, _ = mods["codecs"].validate_utf8(data)
    return bool(status >= 0)
