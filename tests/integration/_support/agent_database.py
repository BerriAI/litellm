"""A scratch database with every migration applied, for tests that drive agent history without a proxy."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

from litellm_proxy_extras.prisma_toolchain import prisma_migrate_deploy_timeout, run_prisma

from tests.integration._support.database import scratch_database


@contextmanager
def migrated_database() -> Iterator[str]:
    schema: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/schema.prisma"
    with scratch_database() as url:
        env: Final = {k: v for k, v in os.environ.items() if k != "DIRECT_URL"}
        run_prisma(
            (sys.executable, "-I", "-m", "prisma", "migrate", "deploy", "--schema", str(schema)),
            env={**env, "DATABASE_URL": url},
            timeout=prisma_migrate_deploy_timeout(),
        )
        yield url
