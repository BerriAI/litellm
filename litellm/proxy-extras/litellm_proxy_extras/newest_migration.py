"""The newest migration this build ships, which is what a proxy worker reports about its schema.

A migration is named ``<timestamp>_<name>``, a folder under ``migrations`` or a ``.sql`` file under
``destructive_migrations``. The newest one has the latest timestamp across both, and migrations that share a
timestamp are ordered by name. Workers only check that every live worker reports the same name. A release that
ships a destructive migration must therefore date it later than every migration the previous release ships, or
both releases report the same name.
"""

from __future__ import annotations

import re
from itertools import chain
from pathlib import Path
from typing import Final

_PACKAGE_DIR: Final = Path(__file__).parent
_TIMESTAMP: Final = re.compile(r"\d+")
_TIMESTAMP_DIGITS: Final = 14


def migration_timestamp(name: str) -> int:
    """The migration's leading date as a 14 digit number, so ``20260108_x`` sorts as ``20260108000000``."""
    digits: Final = _TIMESTAMP.match(name)
    return int(digits.group().ljust(_TIMESTAMP_DIGITS, "0")) if digits else 0


def _by_timestamp_then_name(name: str) -> tuple[int, str]:
    return migration_timestamp(name), name


def newest_migration_name(
    migrations_dir: Path = _PACKAGE_DIR / "migrations",
    destructive_dir: Path = _PACKAGE_DIR / "destructive_migrations",
) -> str | None:
    names: Final = chain(
        (path.parent.name for path in migrations_dir.glob("*/migration.sql")),
        (path.stem for path in destructive_dir.glob("*.sql")),
    )
    return max(names, key=_by_timestamp_then_name, default=None)
