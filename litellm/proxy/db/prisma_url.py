"""The database URLs handed to Prisma, in Prisma's spelling.

Prisma reads only its own spelling of a URL's TLS settings and silently skips the certificate check on libpq's.
litellm-proxy-extras runs the Prisma CLI on the URLs it finds in ``os.environ`` and is released on its own
schedule, so litellm rewrites them on its side of each call rather than relying on the installed proxy-extras.
"""

import os
from collections.abc import Generator
from contextlib import contextmanager
from types import MappingProxyType
from typing import Final

from litellm.proxy.db.db_url_settings import translate_libpq_ssl_params

PRISMA_CLI_URL_ENV_VARS: Final = ("DATABASE_URL", "DIRECT_URL")


@contextmanager
def prisma_spelled_environment() -> Generator[None]:
    """``DATABASE_URL`` and ``DIRECT_URL`` in Prisma's spelling inside the block, and as written after it."""
    written: Final = MappingProxyType({name: url for name in PRISMA_CLI_URL_ENV_VARS if (url := os.environ.get(name))})
    os.environ.update({name: translate_libpq_ssl_params(url) for name, url in written.items()})
    try:
        yield
    finally:
        os.environ.update(written)
