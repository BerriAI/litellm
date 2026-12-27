SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT id, window_start, window_end, report FROM "LiteLLM_TelemetryReport"
    WHERE (window_end, id) > ($1, $2) ORDER BY window_end, id LIMIT $3
) AS result
