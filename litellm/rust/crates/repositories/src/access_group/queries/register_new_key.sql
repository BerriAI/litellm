WITH result AS (
WITH locked AS (SELECT "access_group_id" FROM "LiteLLM_AccessGroupTable" WHERE "access_group_id" = ANY($2::text[]) ORDER BY "access_group_id" COLLATE "C" FOR UPDATE) UPDATE "LiteLLM_AccessGroupTable" SET "assigned_key_ids" = array_append(array_remove("assigned_key_ids", $1), $1) WHERE "access_group_id" IN (SELECT "access_group_id" FROM locked) RETURNING "access_group_id"
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
