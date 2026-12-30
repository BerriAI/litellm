-- Rolls the daily spend tables back for a release older than the destructive migration
-- 20261229211500_drop_daily_spend_dimension_keys.
--
-- Those releases upsert daily spend on a unique key without "model_group", which that migration drops. They
-- cannot record daily spend until the key is back, and the key cannot be built while two model groups have a
-- row each for what the key calls one row. This merges those rows, summing every counter, and rebuilds the keys.
--
-- Run it once every proxy of the newer release has stopped:
--
--     prisma db execute --schema litellm/schema.prisma --file litellm/scripts/db/restore_daily_spend_dimension_keys.sql
--
-- psql works too, with --single-transaction and a URL without Prisma's own parameters such as "schema".
--
-- Each table is locked while it is repaired. Totals do not change, but merged rows keep only one model group, so
-- the split between direct and auto-routed requests is lost for them. Running it twice changes nothing.

DO $$
DECLARE
    target RECORD;
    key_columns TEXT;
    summed TEXT;
    assigned TEXT;
BEGIN
    FOR target IN
        SELECT * FROM (VALUES
            ('LiteLLM_DailyAgentSpend', 'agent_id', 'LiteLLM_DailyAgentSpend_agent_id_date_api_key_model_custom__key'),
            ('LiteLLM_DailyEndUserSpend', 'end_user_id', 'LiteLLM_DailyEndUserSpend_end_user_id_date_api_key_model_cu_key'),
            ('LiteLLM_DailyOrganizationSpend', 'organization_id', 'LiteLLM_DailyOrganizationSpend_organization_id_date_api_key_key'),
            ('LiteLLM_DailyTagSpend', 'tag', 'LiteLLM_DailyTagSpend_tag_date_api_key_model_custom_llm_pro_key'),
            ('LiteLLM_DailyTeamSpend', 'team_id', 'LiteLLM_DailyTeamSpend_team_id_date_api_key_model_custom_ll_key'),
            ('LiteLLM_DailyUserSpend', 'user_id', 'LiteLLM_DailyUserSpend_user_id_date_api_key_model_custom_ll_key')
        ) AS tables(table_name, entity_column, index_name)
    LOOP
        EXECUTE format('LOCK TABLE %I IN ACCESS EXCLUSIVE MODE', target.table_name);
        key_columns := format(
            '%I, "date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint"',
            target.entity_column
        );
        SELECT
            string_agg(format('SUM(%1$I) AS %1$I', column_name), ', '),
            string_agg(format('%1$I = merged.%1$I', column_name), ', ')
        INTO summed, assigned
        FROM information_schema.columns
        WHERE table_schema = current_schema() AND table_name = target.table_name
            AND data_type IN ('bigint', 'integer', 'double precision');

        EXECUTE format(
            'CREATE TEMP TABLE "_litellm_merged_daily_spend" ON COMMIT DROP AS
             SELECT (array_agg("id" ORDER BY "created_at", "id"))[1] AS "kept_id", array_agg("id") AS "ids",
                MAX("updated_at") AS "updated_at", %s
             FROM %I GROUP BY %s HAVING COUNT(*) > 1',
            summed, target.table_name, key_columns
        );
        EXECUTE format(
            'DELETE FROM %I AS daily USING "_litellm_merged_daily_spend" AS merged
             WHERE daily."id" = ANY(merged."ids") AND daily."id" <> merged."kept_id"',
            target.table_name
        );
        EXECUTE format(
            'UPDATE %I AS daily SET "updated_at" = merged."updated_at", %s
             FROM "_litellm_merged_daily_spend" AS merged WHERE daily."id" = merged."kept_id"',
            target.table_name, assigned
        );
        DROP TABLE "_litellm_merged_daily_spend";
        EXECUTE format('CREATE UNIQUE INDEX IF NOT EXISTS %I ON %I (%s)', target.index_name, target.table_name, key_columns);
    END LOOP;
END
$$;

-- The next upgrade has to drop the keys again.
DELETE FROM "LiteLLM_DestructiveMigration" WHERE "migration_name" = '20261229211500_drop_daily_spend_dimension_keys';
