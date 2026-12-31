"""Unit and parity tests for optional Nytro acceleration in LiteLLM."""

from __future__ import annotations

import math

from litellm.litellm_core_utils import nytro_accel
from litellm.llms.gnani.realtime.audio import GnaniAudioStream
from litellm.proxy.common_utils.semantic_text_index import cosine_similarity
from litellm.router_strategy.lowest_latency import _percentile_latency


def test_cosine_similarity_parity():
    a = [float((i % 17) - 8) * 0.1 for i in range(256)]
    b = [float(((i * 3) % 19) - 9) * 0.1 for i in range(256)]
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    expected = dot / (na * nb)
    got = cosine_similarity(a, b)
    assert math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12)
    assert cosine_similarity([0.0] * 128, b[:128]) == 0.0


def test_batch_cosine_fallback_or_nytro():
    q = [float(i % 11) * 0.1 for i in range(128)]
    vecs = [[float((i + r) % 13) * 0.1 for i in range(128)] for r in range(6)]
    res = nytro_accel.batch_cosine_similarity_f64(q, vecs)
    if res is not None:
        assert len(res) == 6
        for r_val, vec in zip(res, vecs):
            assert math.isclose(r_val, cosine_similarity(q, vec), rel_tol=1e-12, abs_tol=1e-12)


def test_nearest_rank_percentile_parity():
    samples = [float((i * 37) % 251) for i in range(300)]
    for q in (0.5, 0.9, 0.95, 0.99, 1.0):
        expected = sorted(samples)[math.ceil(len(samples) * q) - 1]
        assert _percentile_latency(samples, q) == expected


def test_gnani_audio_stream_resample_and_commit():
    stream = GnaniAudioStream()
    pcm = bytes(9600)
    frames = stream.append(pcm)
    assert isinstance(frames, tuple)
    assert all(len(f) == 1024 for f in frames)
    committed = stream.commit()
    assert committed[-1] == '{"type":"commit"}'
