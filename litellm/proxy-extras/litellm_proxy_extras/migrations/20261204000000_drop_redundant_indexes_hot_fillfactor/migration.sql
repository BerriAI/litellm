SET LOCAL lock_timeout = '10s';

-- The 23 redundant indexes follow the concurrent request-log index pattern after prisma migrate deploy.
-- litellm_proxy_extras/request_log_indexes.py (drop_redundant_indexes) checks pg_index for valid coverage first.

ALTER TABLE "LiteLLM_DailyUserSpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyTeamSpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyOrganizationSpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyEndUserSpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyAgentSpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyTagSpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyCustomerMemberSpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyModelUsage" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyToolSpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyGatewayRequests" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyGatewayFailedRequests" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyRequestErrors" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyGuardrailMetrics" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_DailyGuardrailUsageUnits" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_BudgetWindowSpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_AutoRouterDailySpend" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_ToolTable" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_ProxyWorkerHeartbeat" SET (fillfactor = 70);
ALTER TABLE "LiteLLM_TeamMembership" SET (fillfactor = 70);
