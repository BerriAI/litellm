"""The proxy extra must exact-pin the OpenTelemetry trio.

FastAPI >= 0.159 installs native telemetry middleware that calls the
module-level ``opentelemetry._logs.get_logger`` with three positional
arguments. opentelemetry-api 1.46.0 made everything after the logger name
keyword-only, so resolving that version 500s every proxied request
(see https://github.com/BerriAI/litellm/issues/56459). Exact pins keep
that combination unresolvable; this test fails if anyone relaxes them.
"""

import re
from itertools import takewhile
from pathlib import Path
from typing import Final

_PINNED: Final = (
    "opentelemetry-api",
    "opentelemetry-sdk",
    "opentelemetry-exporter-otlp",
)


def test_proxy_extra_exact_pins_the_opentelemetry_trio() -> None:
    root: Final = Path(__file__).resolve().parents[4]
    text: Final = (root / "pyproject.toml").read_text(encoding="utf-8")
    lines: Final = text.splitlines()
    starts: Final = tuple(i for i, line in enumerate(lines) if line == "proxy = [")
    assert starts, "proxy extra not found in pyproject.toml"
    section: Final = tuple(takewhile(lambda line: line != "]", lines[starts[0] + 1 :]))
    assert section, "proxy extra is empty in pyproject.toml"
    pinned: Final = frozenset(
        name for name in _PINNED if any(re.fullmatch(rf'"{name}==[^",\s;]+",?', line.strip()) for line in section)
    )
    assert pinned == frozenset(_PINNED), "proxy extra must exact-pin the OpenTelemetry trio, found: " + ", ".join(
        sorted(line.strip() for line in section if "opentelemetry" in line)
    )
