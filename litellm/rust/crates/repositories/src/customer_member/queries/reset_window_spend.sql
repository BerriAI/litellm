UPDATE "LiteLLM_CustomerMemberTable" AS r
SET spend = CASE WHEN due.cap IS NULL OR r.spend <= due.cap THEN 0 ELSE r.spend - due.cap END,
    spend_reset_window = COALESCE(due.closed_window, r.spend_reset_window),
    updated_at = date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC'
FROM jsonb_to_recordset($1::jsonb) AS due(row_id text, cap double precision, closed_window text)
WHERE r.customer_member_id = due.row_id AND r.spend > 0
    AND (due.closed_window IS NULL OR due.closed_window IS DISTINCT FROM r.spend_reset_window)
