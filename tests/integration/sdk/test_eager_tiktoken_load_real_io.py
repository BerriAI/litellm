"""
Lazy loading of `litellm.encoding` and the tiktoken cache directory it sets.

Each test runs in a subprocess, because clearing sys.modules and re-importing litellm in the test process
breaks mock.patch for every later test on the same xdist worker.
"""

import subprocess
import sys
import textwrap


def _run_python(script: str) -> subprocess.CompletedProcess:
    """Run a Python script in a subprocess and return the result."""
    import os

    env = os.environ.copy()
    env.pop("LITELLM_DISABLE_LAZY_LOADING", None)
    env.pop("TIKTOKEN_CACHE_DIR", None)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        env=env,
        # Importing litellm can cold-load tiktoken/tokenizer assets and is
        # occasionally slow on CI runners; these tests validate behavior, not speed.
        timeout=180,
    )


def test_tiktoken_cache_dir_set_on_lazy_load():
    """Test that TIKTOKEN_CACHE_DIR is set when encoding is lazy loaded.

    This ensures the local tiktoken cache is used instead of downloading
    from the internet. Regression test for issue #19768.
    """
    result = _run_python(
        """
        import os
        import litellm
        # Access encoding (triggers lazy load)
        _ = litellm.encoding
        assert "TIKTOKEN_CACHE_DIR" in os.environ, "TIKTOKEN_CACHE_DIR should be set after lazy loading encoding"
        cache_dir = os.environ["TIKTOKEN_CACHE_DIR"]
        assert "tokenizers" in cache_dir, f"TIKTOKEN_CACHE_DIR should point to tokenizers directory, got: {cache_dir}"
        """,
    )
    assert (
        result.returncode == 0
    ), f"Subprocess failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
