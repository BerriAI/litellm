SET LOCAL lock_timeout = '10s';

CREATE OR REPLACE FUNCTION litellm_restart_quiet_window_on_worker_registration() RETURNS TRIGGER AS $$
BEGIN
  PERFORM pg_advisory_xact_lock(hashtext('litellm_proxy_worker_registration'));
  -- data-migration-ok: runs once per worker registration, over a table holding one row per worker
  UPDATE "LiteLLM_ProxyWorkerHeartbeat"
  SET "newest_migration_stable_since" = NOW()
  WHERE "newest_migration" IS DISTINCT FROM NEW."newest_migration";
  -- data-migration-ok: runs once per worker registration, on the registering worker's own row
  UPDATE "LiteLLM_ProxyWorkerHeartbeat" AS mine
  SET "newest_migration_stable_since" = GREATEST(mine."newest_migration_stable_since", (
    SELECT MAX(peer."newest_migration_stable_since") FROM "LiteLLM_ProxyWorkerHeartbeat" AS peer
    WHERE peer."newest_migration" IS NOT DISTINCT FROM NEW."newest_migration"
  ))
  WHERE mine."worker_id" = NEW."worker_id" AND mine."newest_migration" IS NOT NULL;
  RETURN NULL;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS "litellm_restart_quiet_window_on_worker_registration" ON "LiteLLM_ProxyWorkerHeartbeat";
CREATE TRIGGER "litellm_restart_quiet_window_on_worker_registration"
AFTER INSERT ON "LiteLLM_ProxyWorkerHeartbeat"
FOR EACH ROW EXECUTE PROCEDURE litellm_restart_quiet_window_on_worker_registration();
