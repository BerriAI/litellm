"""Check the committed Prisma migrations against the schema on a disposable database."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Final

from litellm_proxy_extras.request_log_indexes import filter_request_log_index_diff


def main() -> int:
    database_url: Final = os.environ.get("DATABASE_URL")
    if not database_url:
        sys.stderr.write("DATABASE_URL must point to a disposable PostgreSQL database.\n")
        return 1

    with tempfile.TemporaryDirectory(prefix="litellm_schema_migration_") as directory:
        schema: Final = Path(directory) / "schema.prisma"
        migrations: Final = schema.parent / "migrations"
        shutil.copyfile("litellm/schema.prisma", schema)
        shutil.copytree("litellm/proxy-extras/litellm_proxy_extras/migrations", migrations)
        if not any(migrations.iterdir()):
            sys.stderr.write("No committed Prisma migrations found.\n")
            return 1

        subprocess.run(("prisma", "migrate", "deploy", "--schema", str(schema)), check=True)
        diff: Final = subprocess.run(
            (
                "prisma",
                "migrate",
                "diff",
                "--from-url",
                database_url,
                "--to-schema-datamodel",
                str(schema),
                "--script",
                "--exit-code",
            ),
            capture_output=True,
            text=True,
            check=False,
        )

    if diff.returncode != 2:
        if diff.returncode != 0:
            sys.stderr.write(f"Prisma could not compare the migrated database.\n{diff.stderr}\n")
        return diff.returncode

    drift: Final = filter_request_log_index_diff(diff.stdout)
    if not drift.strip():
        return 0
    sys.stderr.write(
        "Schema changes detected that no migration captures. Run "
        "`python litellm/scripts/ci_cd/run_migration.py <migration_name>`.\n\n" + drift + "\n"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
