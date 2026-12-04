SET LOCAL lock_timeout = '10s';

CREATE OR REPLACE TRIGGER connected_app_mcp_toolset_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_MCPToolsetTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_agent_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_AgentsTable"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('spend', 'updated_at', 'updated_by');
CREATE OR REPLACE TRIGGER connected_app_agent_identity_changed AFTER INSERT OR UPDATE OR DELETE ON "LiteLLM_AgentIdentity"
    FOR EACH ROW EXECUTE FUNCTION connected_app_policy_row_changed('updated_at');
