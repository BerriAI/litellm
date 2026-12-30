import os
import subprocess
import sys
import uuid
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Final, LiteralString
from urllib.parse import urlsplit, urlunsplit

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from pydantic import JsonValue, TypeAdapter

SCHEMA_TEMPLATE_VARIABLE: Final = "INTEGRATION_SCHEMA_TEMPLATE"
PUSH_SCHEMA: Final = (
    "from litellm.proxy.db.prisma_client import PrismaManager; raise SystemExit(not PrismaManager.setup_database())"
)
ROWS: Final = TypeAdapter(list[dict[str, JsonValue]])


def read_rows(
    query: str, parameters: tuple[str, ...], *, database_url: str | None = None
) -> list[dict[str, JsonValue]]:
    with psycopg.connect(database_url or os.environ["DATABASE_URL"], row_factory=dict_row) as connection:
        connection.execute("SET TRANSACTION READ ONLY")
        return ROWS.validate_python(connection.execute(query, parameters).fetchall())


def write_rows(query: LiteralString, parameters: tuple[str, ...], *, database_url: str | None = None) -> None:
    with psycopg.connect(database_url or os.environ["DATABASE_URL"]) as connection:
        connection.execute(query, parameters)


@contextmanager
def scratch_database(prefix: str = "integration", *, template: str | None = None) -> Generator[str]:
    name: Final = f"{prefix}_{uuid.uuid4().hex}"
    create: Final = (
        sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name))
        if template is None
        else sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(sql.Identifier(name), sql.Identifier(template))
    )
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(create)
        try:
            yield urlunsplit(urlsplit(os.environ["DATABASE_URL"])._replace(path=f"/{name}"))
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


@contextmanager
def schema_template(root: Path, environment: Mapping[str, str]) -> Generator[str]:
    with scratch_database("template") as url:
        subprocess.run(
            (sys.executable, "-P", "-c", PUSH_SCHEMA),
            cwd=root,
            env={**environment, "DATABASE_URL": url},
            check=True,
            timeout=600,
        )
        yield urlsplit(url).path.removeprefix("/")
