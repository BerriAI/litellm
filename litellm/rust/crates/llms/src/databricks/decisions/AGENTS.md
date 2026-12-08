# rules

- Speaks the System One wire to a serving endpoint's `/invocations`, or, for `ai_decide`, to the workspace's ai_decide AI Function without `model`, whose answers come back inside `response` with a noul's `probability` as its `noul`
- A call without a key gets an OAuth M2M token from `DATABRICKS_CLIENT_ID` and `DATABRICKS_CLIENT_SECRET` only Python mints, so the route declines it

# references

- `litellm/llms/databricks/decisions/transformation.py` (`DatabricksDecisionsConfig`)
- https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_decide
