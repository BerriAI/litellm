"""Optional post-migration step that raises Postgres REPLICA IDENTITY to FULL.

Logical-replication consumers (Neon / lakehouse sync and similar) need FULL
replica identity to reconstruct the old row of an UPDATE or DELETE. Prisma
leaves every table it creates at the Postgres default, so the setting has to be
re-applied by hand after each migration run. Setting
``LITELLM_SET_REPLICA_IDENTITY_FULL`` makes every migration run re-assert it.

"""

from collections.abc import Callable

from litellm_proxy_extras._logging import logger
from litellm_proxy_extras._redaction import _redact_credentials

REPLICA_IDENTITY_FULL_ENV_VAR = "LITELLM_SET_REPLICA_IDENTITY_FULL"

REPLICA_IDENTITY_FULL_SQL = r"""
DO $$
DECLARE
    target regclass;
BEGIN
    SET LOCAL lock_timeout = '5s';
    FOR target IN
        SELECT c.oid::regclass
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind = 'r'
          AND c.relreplident <> 'f'
          AND n.nspname = ANY (current_schemas(false))
          AND c.relname LIKE 'LiteLLM\_%'
    LOOP
        BEGIN
            EXECUTE format('ALTER TABLE %s REPLICA IDENTITY FULL', target);
        EXCEPTION WHEN lock_not_available THEN
            RAISE WARNING 'REPLICA IDENTITY FULL skipped for %: table busy, retrying next run', target;
        END;
    END LOOP;
END
$$;
"""


def apply_replica_identity_full(execute: Callable[[str], None]) -> bool:
    try:
        import psycopg
    except ImportError as exc:
        logger.error("Could not load psycopg for REPLICA IDENTITY FULL: %s", exc)
        return False
    try:
        execute(REPLICA_IDENTITY_FULL_SQL)
    except (psycopg.Error, RuntimeError, ValueError) as exc:
        logger.error(
            "Failed to set REPLICA IDENTITY FULL. Check the migration user's table ownership and database connection. %s",
            _redact_credentials(str(exc)),
        )
        return False
    logger.info("REPLICA IDENTITY FULL applied to LiteLLM tables")
    return True
