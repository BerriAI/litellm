INSERT INTO "LiteLLM_AdaptiveRouterState" AS r (router_name, request_type, model_name, alpha, beta, total_samples)
VALUES ($1, $2, $3, $4, $5, $6)
ON CONFLICT (router_name, request_type, model_name) DO UPDATE SET
    alpha = r.alpha + EXCLUDED.alpha,
    beta = r.beta + EXCLUDED.beta,
    total_samples = r.total_samples + EXCLUDED.total_samples,
    last_updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
