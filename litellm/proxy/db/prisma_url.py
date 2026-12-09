"""The database URLs handed to Prisma, in Prisma's spelling.

Operators write a URL's TLS settings in libpq's spelling or in Prisma's. Prisma's query engine and CLI
read only their own, and silently skip the certificate check on a libpq-spelled URL. Every place that
hands Prisma a URL goes through this module, so nothing else has to keep the environment in Prisma's
spelling. litellm-proxy-extras runs the Prisma CLI on the URLs it finds in ``os.environ`` and is released
on its own schedule, so litellm rewrites them on its side of each call into it. It is deleted with Prisma.
"""

import json
import os
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from types import MappingProxyType
from typing import Final, TypedDict

from typing_extensions import ReadOnly

from litellm.proxy.db.db_url_settings import translate_libpq_ssl_params

PRISMA_ENGINE_URL_ENV_VAR: Final = "DATABASE_URL"
PRISMA_ENGINE_DATASOURCES_ENV_VAR: Final = "OVERWRITE_DATASOURCES"
PRISMA_CLI_URL_ENV_VARS: Final = ("DATABASE_URL", "DIRECT_URL")


def prisma_cli_environment(environ: Mapping[str, str]) -> Mapping[str, str]:
    """``environ`` for a Prisma CLI command, whose schema reads only ``DATABASE_URL``. A URL a command takes as
    an argument goes through ``prisma_cli_url`` at that call, so no other URL's server is probed for its CA."""
    url: Final = environ.get(PRISMA_ENGINE_URL_ENV_VAR)
    return MappingProxyType({**environ, **({PRISMA_ENGINE_URL_ENV_VAR: prisma_cli_url(url)} if url else {})})


def prisma_cli_url(url: str) -> str:
    """``url`` in Prisma's spelling, for a CLI argument such as ``migrate diff --from-url``."""
    return translate_libpq_ssl_params(url)


@contextmanager
def prisma_spelled_environment() -> Generator[None]:
    """``DATABASE_URL`` and ``DIRECT_URL`` in Prisma's spelling inside the block, and as written after it."""
    written: Final = MappingProxyType({name: url for name in PRISMA_CLI_URL_ENV_VARS if (url := os.environ.get(name))})
    os.environ.update({name: prisma_cli_url(url) for name, url in written.items()})
    try:
        yield
    finally:
        os.environ.update(written)


class EngineDatasource(TypedDict):
    """The part of Prisma's ``DatasourceOverride`` this module reads. Its other keys pass through untouched."""

    url: ReadOnly[str]


def prisma_engine_urls(environ: Mapping[str, str], datasources: Sequence[EngineDatasource] | None) -> Mapping[str, str]:
    """The variables a query engine takes its URL from: the overrides when the client passes any, else the schema's."""
    if datasources is not None:
        overrides: Final = tuple(
            {**datasource, "url": translate_libpq_ssl_params(datasource["url"])} for datasource in datasources
        )
        return MappingProxyType({PRISMA_ENGINE_DATASOURCES_ENV_VAR: json.dumps(overrides, ensure_ascii=False)})
    url: Final = environ.get(PRISMA_ENGINE_URL_ENV_VAR)
    if not url:
        return MappingProxyType({})
    return MappingProxyType({PRISMA_ENGINE_URL_ENV_VAR: translate_libpq_ssl_params(url)})
