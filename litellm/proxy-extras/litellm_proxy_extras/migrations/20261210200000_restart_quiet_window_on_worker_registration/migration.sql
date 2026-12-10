CREATE OR REPLACE FUNCTION litellm_restart_quiet_window_on_worker_registration() RETURNS TRIGGER AS $$
BEGIN
  PERFORM 1 FROM "LiteLLM_ProxyWorkerHeartbeat"
  WHERE "newest_migration" IS DISTINCT FROM NEW."newest_migration"
  ORDER BY "worker_id"
  FOR UPDATE;
  UPDATE "LiteLLM_ProxyWorkerHeartbeat"
  SET "newest_migration_stable_since" = NOW()
  WHERE "newest_migration" IS DISTINCT FROM NEW."newest_migration";
  RETURN NULL;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS "litellm_restart_quiet_window_on_worker_registration" ON "LiteLLM_ProxyWorkerHeartbeat";
CREATE TRIGGER "litellm_restart_quiet_window_on_worker_registration"
AFTER INSERT ON "LiteLLM_ProxyWorkerHeartbeat"
FOR EACH ROW EXECUTE PROCEDURE litellm_restart_quiet_window_on_worker_registration();
