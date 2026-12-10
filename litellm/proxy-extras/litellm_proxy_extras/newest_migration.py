"""The newest migration this build ships, which is what a proxy worker reports about its schema.

Migration folders are named ``<timestamp>_<name>``. The newest one is the folder with the latest timestamp
across ``migrations`` and ``destructive_migrations``, and folders that share a timestamp are ordered by name.
Workers only check that every live worker reports the same folder name. A release that ships a destructive
migration must therefore date it later than every folder the previous release ships, or both releases report
the same name.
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
    """The folder's leading date as a 14 digit number, so ``20260108_x`` sorts as ``20260108000000``."""
    digits: Final = _TIMESTAMP.match(name)
    return int(digits.group().ljust(_TIMESTAMP_DIGITS, "0")) if digits else 0


def _by_timestamp_then_name(name: str) -> tuple[int, str]:
    return migration_timestamp(name), name


def newest_migration_name(
    migrations_dir: Path = _PACKAGE_DIR / "migrations",
    destructive_dir: Path = _PACKAGE_DIR / "destructive_migrations",
) -> str | None:
    names: Final = (
        path.parent.name
        for path in chain(migrations_dir.glob("*/migration.sql"), destructive_dir.glob("*/migration.sql"))
    )
    return max(names, key=_by_timestamp_then_name, default=None)
