"""Time budgets for migration runs and the Prisma CLI command routing the proxy still uses for `prisma generate`.

SQL migrations retain LITELLM_PRISMA_MIGRATE_DEPLOY_TIMEOUT and the historical
fallback to a larger LITELLM_PRISMA_COMMAND_TIMEOUT.
"""

import math
import os
import shutil
import sys
from collections.abc import Sequence

from litellm_proxy_extras._logging import logger

PRISMA_COMMAND_TIMEOUT_ENV_VAR = "LITELLM_PRISMA_COMMAND_TIMEOUT"
PRISMA_MIGRATE_DEPLOY_TIMEOUT_ENV_VAR = "LITELLM_PRISMA_MIGRATE_DEPLOY_TIMEOUT"
MIGRATION_LOCK_TIMEOUT_ENV_VAR = "LITELLM_MIGRATION_LOCK_TIMEOUT"
MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR = "LITELLM_MIGRATION_DATA_CHECK_TIMEOUT"

DEFAULT_PRISMA_COMMAND_TIMEOUT = 60.0
DEFAULT_PRISMA_MIGRATE_DEPLOY_TIMEOUT = 600.0

PRISMA_CONSOLE_SCRIPT = "prisma"


def _timeout_from_env(env_var: str, default: float) -> float:
    raw = os.getenv(env_var)
    if raw is None:
        return default
    try:
        seconds = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number, falling back to %ss", env_var, raw, default)
        return default
    if not math.isfinite(seconds) or seconds <= 0:
        logger.warning(
            "%s=%r is not a finite positive number, falling back to %ss",
            env_var,
            raw,
            default,
        )
        return default
    return seconds


def prisma_command_timeout() -> float:
    """Seconds any single Prisma command may run for."""
    return _timeout_from_env(PRISMA_COMMAND_TIMEOUT_ENV_VAR, DEFAULT_PRISMA_COMMAND_TIMEOUT)


def migration_lock_timeout() -> float:
    return _timeout_from_env(MIGRATION_LOCK_TIMEOUT_ENV_VAR, 600.0)


def migration_data_check_timeout() -> float:
    """Seconds one existing-data scan may run before the check refuses rather than guess."""
    return _timeout_from_env(MIGRATION_DATA_CHECK_TIMEOUT_ENV_VAR, 600.0)


def prisma_migrate_deploy_timeout() -> float:
    """Time budget for one SQL migration run, however many migrations are pending."""
    if os.getenv(PRISMA_MIGRATE_DEPLOY_TIMEOUT_ENV_VAR) is not None:
        return _timeout_from_env(PRISMA_MIGRATE_DEPLOY_TIMEOUT_ENV_VAR, DEFAULT_PRISMA_MIGRATE_DEPLOY_TIMEOUT)
    return max(DEFAULT_PRISMA_MIGRATE_DEPLOY_TIMEOUT, prisma_command_timeout())


def resolve_prisma_argv(argv: Sequence[str]) -> tuple[str, ...]:
    """Route a bare ``prisma`` command through ``python -m prisma`` when the console script is not on PATH.

    The console script and ``python -m prisma`` are the same entry point, but
    only the module form survives an interpreter whose ``bin`` directory is
    missing from PATH, which is how the proxy gets started under launchers and
    init systems. Any other executable name is left untouched.
    """
    if not argv or argv[0] != PRISMA_CONSOLE_SCRIPT:
        return tuple(argv)
    if shutil.which(PRISMA_CONSOLE_SCRIPT) is not None:
        return tuple(argv)
    return (sys.executable, "-m", PRISMA_CONSOLE_SCRIPT, *argv[1:])
