INSERT INTO "LiteLLM_ShadowEvalFunnel" AS f (job_id, not_sampled, same_model, unjudgeable, shed, withheld)
VALUES ($1, $2, $3, $4, $5, $6)
ON CONFLICT (job_id) DO UPDATE SET
    not_sampled = f.not_sampled + EXCLUDED.not_sampled,
    same_model = f.same_model + EXCLUDED.same_model,
    unjudgeable = f.unjudgeable + EXCLUDED.unjudgeable,
    shed = f.shed + EXCLUDED.shed,
    withheld = f.withheld + EXCLUDED.withheld
