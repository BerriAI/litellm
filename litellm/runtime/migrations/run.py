"""Entrypoint for the migrations Job container.

Applies the bundled SQL migrations to the LiteLLM writer database using the
recovery logic in `ProxyExtrasDBManager.setup_database`, then
builds the request-log indexes the migrations leave out
(`REQUEST_LOG_INDEXES` in the Rust migration engine), waiting for them. The job exits
non-zero when an index could not be built so that it is rerun. A serving proxy
that runs the migrations itself builds the same indexes in the background once
it serves.

Env vars:
  DATABASE_URL                  required unless it can be assembled at
                                startup from the discrete DATABASE_* vars
                                (password auth) or minted from an IAM token
                                (`IAM_TOKEN_DB_AUTH=true`)
  DIRECT_URL                    optional direct connection when the
                                primary URL is a pooler (e.g. Neon -pooler)
  USE_V2_MIGRATION_RESOLVER     "false" and USE_PRISMA_DB_PUSH "true" select
  USE_PRISMA_DB_PUSH            removed paths, so the job refuses to run and
                                says what to do instead.
"""

import os
import sys
from typing import Final

from litellm_proxy_extras._logging import logger
from litellm_proxy_extras.utils import (
    ProxyExtrasDBManager,
    legacy_resolver_requested,
    removed_migration_setting,
    str_to_bool,
)

from litellm.proxy.db.db_url_settings import DatabaseURLSettings


def main() -> int:
    # Assemble DATABASE_URL from the discrete DATABASE_* env vars, matching
    # the gateway/backend startup path (IAM mint or password auth). Leaves an
    # operator-pinned DATABASE_URL untouched.
    DatabaseURLSettings.from_env().apply_to_env()

    if not os.getenv("DATABASE_URL"):
        logger.error(
            "DATABASE_URL is not set and could not be assembled from the DATABASE_* env vars — cannot run migrations."
        )
        return 1

    removed: Final = removed_migration_setting(
        db_push=str_to_bool(os.getenv("USE_PRISMA_DB_PUSH")),
        legacy_resolver=legacy_resolver_requested(os.getenv("USE_V2_MIGRATION_RESOLVER")),
    )
    if removed is not None:
        logger.error(removed)
        return 1

    logger.info("Starting database migration job")
    ok = ProxyExtrasDBManager.run_migration_job()
    if not ok:
        logger.error("Migration job failed after retries.")
        return 1
    logger.info("Migration job completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
