SET LOCAL lock_timeout = '10s';

CREATE OR REPLACE FUNCTION connected_app_policy_row_changed() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
DECLARE
    ignored_columns text[] := COALESCE(TG_ARGV, ARRAY[]::text[]);
BEGIN
    IF TG_OP = 'UPDATE' THEN
        IF (to_jsonb(OLD) - ignored_columns) IS NOT DISTINCT FROM (to_jsonb(NEW) - ignored_columns) THEN
            RETURN NULL;
        END IF;
    END IF;
    PERFORM connected_app_bump_revision();
    RETURN NULL;
END;
$$;

CREATE OR REPLACE TRIGGER connected_app_user_policy_changed AFTER INSERT OR UPDATE ON "LiteLLM_UserTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed(
        'teams', 'spend', 'model_spend', 'rollover_credit', 'metadata', 'updated_at', 'last_breach_check_at', 'password'
    );
CREATE OR REPLACE TRIGGER connected_app_user_metadata_changed AFTER UPDATE OF metadata ON "LiteLLM_UserTable"
    FOR EACH ROW WHEN ((OLD.metadata - 'scim_active') IS DISTINCT FROM (NEW.metadata - 'scim_active'))
    EXECUTE FUNCTION connected_app_policy_row_changed();
CREATE OR REPLACE TRIGGER connected_app_team_policy_changed AFTER INSERT OR UPDATE ON "LiteLLM_TeamTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('members_with_roles', 'spend', 'model_spend', 'updated_at');
CREATE OR REPLACE TRIGGER connected_app_organization_policy_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_OrganizationTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('spend', 'model_spend', 'updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_budget_policy_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_BudgetTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_model_group_budget_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_ModelAccessGroupBudgetTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('spend', 'updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_object_permissions_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_ObjectPermissionTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed();
CREATE OR REPLACE TRIGGER connected_app_access_group_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_AccessGroupTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_model_aliases_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_ModelTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_model_registry_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_ProxyModelTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_model_credentials_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_CredentialsTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_policy_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_PolicyTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_policy_attachment_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_PolicyAttachmentTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_config_policy_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_Config"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('last_run_at', 'reload_revision');
CREATE OR REPLACE TRIGGER connected_app_config_override_policy_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_ConfigOverrides"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at');
