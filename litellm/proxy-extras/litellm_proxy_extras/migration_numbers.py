"""The number of the newest migration this build ships, read from ``migration_numbers.txt``.

Every migration has one line in that file, ``<number> <migration directory name>``, and a new
migration appends a line with the next number. Two branches that each add a migration both append
at the end of the file, so the second one to merge gets a git conflict and takes the next number.
A build whose migration is missing from the file has no number, which never matches another build.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

_PACKAGE_DIR: Final = Path(__file__).parent


def unnumbered_migrations(migrations_dir: Path, manifest: Path) -> frozenset[str]:
    numbered: Final = frozenset(
        line.split(maxsplit=1)[1].strip() for line in manifest.read_text().splitlines() if line.strip()
    )
    shipped: Final = frozenset(path.name for path in migrations_dir.iterdir() if (path / "migration.sql").is_file())
    return shipped - numbered


def newest_migration_number(
    migrations_dir: Path = _PACKAGE_DIR / "migrations", manifest: Path = _PACKAGE_DIR / "migration_numbers.txt"
) -> int | None:
    if unnumbered_migrations(migrations_dir, manifest):
        return None
    return max((int(line.split()[0]) for line in manifest.read_text().splitlines() if line.strip()), default=None)
