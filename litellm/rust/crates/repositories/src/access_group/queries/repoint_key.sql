WITH result AS (
WITH locked AS (SELECT "access_group_id" FROM "LiteLLM_AccessGroupTable" WHERE $1 = ANY("assigned_key_ids") ORDER BY "access_group_id" COLLATE "C" FOR UPDATE) UPDATE "LiteLLM_AccessGroupTable" SET "assigned_key_ids" = array_append(array_remove(array_remove("assigned_key_ids", $1), $2), $2) WHERE $1 = ANY("assigned_key_ids") AND "access_group_id" IN (SELECT "access_group_id" FROM locked) RETURNING "access_group_id"
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
