SET LOCAL lock_timeout = '10s';

INSERT INTO "LiteLLM_Config" ("param_name", "reload_revision")
    VALUES ('connected_app_registry', 1)
    ON CONFLICT ("param_name") DO NOTHING;

CREATE OR REPLACE FUNCTION connected_app_registry_changed() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
BEGIN
    IF TG_LEVEL = 'ROW' THEN
        IF NOT (
            (TG_OP <> 'INSERT' AND OLD."param_name" IN
                ('model_list', 'router_settings', 'environment_variables', 'general_settings', 'litellm_settings'))
            OR (TG_OP <> 'DELETE' AND NEW."param_name" IN
                ('model_list', 'router_settings', 'environment_variables', 'general_settings', 'litellm_settings'))
        ) THEN
            RETURN NULL;
        END IF;
        IF TG_OP = 'UPDATE' AND OLD."param_name" = NEW."param_name"
            AND OLD."param_value" IS NOT DISTINCT FROM NEW."param_value" THEN
            RETURN NULL;
        END IF;
    END IF;
    -- data-migration-ok: Runtime trigger updates a single indexed revision row.
    UPDATE "LiteLLM_Config" SET "reload_revision" = "reload_revision" + 1
        WHERE "param_name" = 'connected_app_registry';
    RETURN NULL;
END;
$$;

CREATE OR REPLACE TRIGGER connected_app_registry_models_changed
    AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON "LiteLLM_ProxyModelTable"
    FOR EACH STATEMENT EXECUTE FUNCTION connected_app_registry_changed();
CREATE OR REPLACE TRIGGER connected_app_registry_credentials_changed
    AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON "LiteLLM_CredentialsTable"
    FOR EACH STATEMENT EXECUTE FUNCTION connected_app_registry_changed();
CREATE OR REPLACE TRIGGER connected_app_registry_overrides_changed
    AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON "LiteLLM_ConfigOverrides"
    FOR EACH STATEMENT EXECUTE FUNCTION connected_app_registry_changed();
CREATE OR REPLACE TRIGGER connected_app_registry_config_changed
    AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_Config"
    FOR EACH ROW EXECUTE FUNCTION connected_app_registry_changed();

DROP TRIGGER IF EXISTS connected_app_model_registry_changed ON "LiteLLM_ProxyModelTable";
DROP TRIGGER IF EXISTS connected_app_model_credentials_changed ON "LiteLLM_CredentialsTable";
DROP TRIGGER IF EXISTS connected_app_config_policy_changed ON "LiteLLM_Config";

CREATE OR REPLACE TRIGGER connected_app_config_policy_insert
    AFTER INSERT ON "LiteLLM_Config" FOR EACH ROW
    WHEN (NEW."param_name" IN ('general_settings', 'litellm_settings', 'environment_variables'))
    EXECUTE FUNCTION connected_app_policy_row_changed('last_run_at', 'reload_revision');
CREATE OR REPLACE TRIGGER connected_app_config_policy_update
    AFTER UPDATE ON "LiteLLM_Config" FOR EACH ROW
    WHEN (OLD."param_name" IN ('general_settings', 'litellm_settings', 'environment_variables')
       OR NEW."param_name" IN ('general_settings', 'litellm_settings', 'environment_variables'))
    EXECUTE FUNCTION connected_app_policy_row_changed('last_run_at', 'reload_revision');
CREATE OR REPLACE TRIGGER connected_app_config_policy_delete
    AFTER DELETE ON "LiteLLM_Config" FOR EACH ROW
    WHEN (OLD."param_name" IN ('general_settings', 'litellm_settings', 'environment_variables'))
    EXECUTE FUNCTION connected_app_policy_row_changed('last_run_at', 'reload_revision');
