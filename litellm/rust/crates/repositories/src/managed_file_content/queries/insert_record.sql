INSERT INTO "LiteLLM_ManagedFileContentTable" ("content", "id")
VALUES ($1, gen_random_uuid()::text)
RETURNING "id"
