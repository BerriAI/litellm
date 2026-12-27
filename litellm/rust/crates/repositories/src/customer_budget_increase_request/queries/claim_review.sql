UPDATE "LiteLLM_CustomerBudgetIncreaseRequest"
SET status = $2, reviewed_by = $3, reviewed_at = ($4::timestamptz AT TIME ZONE 'UTC'), review_notes = $5
WHERE request_id = $1 AND status = 'pending_review'
