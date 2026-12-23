SET LOCAL lock_timeout = '10s';

CREATE OR REPLACE FUNCTION litellm_delete_owned_memory() RETURNS TRIGGER AS $$
DECLARE
    owner_id TEXT;
BEGIN
    IF TG_ARGV[0] = 'personal' THEN
        owner_id := OLD.user_id;
    ELSIF TG_ARGV[0] = 'team' THEN
        owner_id := OLD.team_id;
    ELSE
        owner_id := OLD.organization_id;
    END IF;

    -- data-migration-ok: Only runs after an owner deletion, never during migration. Indexed by scope and scope_id.
    DELETE FROM "LiteLLM_MemoryTable" WHERE scope = TG_ARGV[0] AND scope_id = owner_id;
    RETURN NULL;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS litellm_delete_owned_memory ON "LiteLLM_UserTable";
CREATE TRIGGER litellm_delete_owned_memory AFTER DELETE ON "LiteLLM_UserTable"
FOR EACH ROW EXECUTE PROCEDURE litellm_delete_owned_memory('personal');

DROP TRIGGER IF EXISTS litellm_delete_owned_memory ON "LiteLLM_TeamTable";
CREATE TRIGGER litellm_delete_owned_memory AFTER DELETE ON "LiteLLM_TeamTable"
FOR EACH ROW EXECUTE PROCEDURE litellm_delete_owned_memory('team');

DROP TRIGGER IF EXISTS litellm_delete_owned_memory ON "LiteLLM_OrganizationTable";
CREATE TRIGGER litellm_delete_owned_memory AFTER DELETE ON "LiteLLM_OrganizationTable"
FOR EACH ROW EXECUTE PROCEDURE litellm_delete_owned_memory('org');
