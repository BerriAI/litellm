# Agent change requests

A team member can propose an agent from the Agents page. The receiving team and the proposed settings appear together for review. A new agent cannot serve requests until someone else deploys it. An existing agent keeps serving its current configuration while an edit or deletion is pending.

## Review an agent

Select the receiving team, enter the agent settings, and submit the proposal. Use the author view to check its status or withdraw a pending proposal. A reviewer compares the proposal with the current agent, checks the receiving team and any hidden changes, then deploys or rejects it. Reviewers cannot decide their own requests.

A rejected proposal stays in history. Start a new revision and verify its destination. A hidden upstream URL may need to be entered again. If the live agent has changed, reapply the intended fields to the latest settings. Leaving a price untouched keeps it. Clearing it removes the override.

A proxy admin can review all agent changes by other people. With team delegation enabled, a team admin can also decide creates for their own team. Edits, deletions, and restoration stay with proxy admins. An agent granted to a team remains subject to narrower key restrictions.

With `agent_access_default_deny` enabled, deploying a create gives the receiving team its first agent grant if it has none. If existing keys already have individual agent or group grants, setting the first team limit could remove their access. Deployment then returns 409 and leaves the request pending. If personal keys inherit grants through `personal_key_model_access_from_teams`, deployment also requires an explicit team scope under default deny. Personal keys have no team ID and can inherit from several teams. Configure the team to include the agents those keys need and retry. With default deny disabled, a team without agent restrictions remains unrestricted.

Price edits keep the current upstream credentials. Changing the model can change the destination. If the agent has stored credentials or headers, resubmit them with the model change through the API.

## Use the API

Use a direct proxy for single-proposal reads and restoration. Use a team-bound key for programmatic submissions. Dashboard sessions and users forwarded through control-plane service-token impersonation must name the receiving team in `team_id`. The proxy checks the user’s membership in that team before storing the proposal. A personal key without a team cannot select one.

| Request | Result |
|---|---|
| `POST /v1/change_requests` | Submit settings for review. The response includes the proposal ID and resource ID. |
| `GET /v1/change_requests?mine=true` | View the newest 100 matching proposals you submitted. |
| `GET /v1/change_requests?status=proposed` | List up to 100 pending proposals visible to you. |
| `GET /v1/change_requests/{id}` | Inspect one proposal. Use its ID if it has fallen outside the list window. |
| `POST /v1/change_requests/{id}/withdraw` | Withdraw your pending proposal. Omit the body or send `{}`. |
| `POST /v1/change_requests/{id}/decide` | Send `{"deploy":true}` to deploy or `{"deploy":false,"note":"Please revise the limit"}` to reject. |
| `GET /v1/change_requests?resource_id={resource_id}` | Read deployed history as a proxy admin. For earlier pages, set `before_version` to the smallest version returned. The bound is exclusive. |
| `POST /v1/change_requests/rollback` | Restore an earlier version of a live agent. Use the resource ID and an integer version. |

An example create request follows. Replace the example address with the upstream agent that will receive calls.

```json
{
  "resource_type": "agent",
  "team_id": "finance",
  "change": {
    "agent_name": "invoice",
    "agent_card_params": {
      "name": "Invoice",
      "url": "https://agents.example.org/invoice",
      "protocolVersion": "1.0"
    }
  }
}
```

With change requests enabled, `GET /v1/agents/{agent_id}` returns the database agent and its version from the same writer read. Preserve the `x-litellm-agent-version` response header through any intermediary. The dashboard uses it as `expected_version` when submitting edits. Without a known version, it refuses to replace the skills list. If a proposal returns 409, reload the agent and reapply the intended changes.

Send the complete card when replacing card settings. For an edit, specify the agent ID and only the fields that changed. To bind an edit or deletion to the version you read, supply the optional `expected_version`. Zero is valid for an existing agent that predates versioning. Omit it for creation.

```json
{"resource_type":"agent","resource_id":"<resource_id>","expected_version":5,"change":{"agent_name":"invoice-v2"}}
```

The `change` field is required. Omitting it returns 422. An empty object is an edit and cannot delete the agent. To propose deletion, use the API and explicitly send null.

```json
{"resource_type":"agent","resource_id":"<resource_id>","change":null}
```

A conflict returns 409. Reload the live settings and the proposal before retrying. If a response was lost, read back the decision before submitting anything again. The server stores a snapshot when you submit, so a reviewer cannot silently apply it over a newer version.

## Restore a live agent

For example, send the following to the rollback endpoint while version 3 is active.

```json
{"resource_type":"agent","resource_id":"<resource_id>","version":1}
```

A successful restore writes version 4, based on version 3 and restored from version 1. Prior snapshots and spend remain intact. A removed group, unsupported snapshot format, or field that cannot be restored exactly can cause a conflict. Inspect the stored history and the current configuration before retrying. Deleted agents cannot be restored through this endpoint.

## Worker consistency

With change requests enabled and database-backed agents loaded, each lookup of a database agent for invocation reads the writer. This covers a peer that recently cached a miss or still has an older agent in memory. An ID lookup uses one query. A name lookup first checks for a matching ID and then checks the name. A single invocation can perform several lookups. Configuration-only agents continue to use the registry.

Measure writer query volume, pool saturation, and tail latency during the pilot. The writer must be available to serve these lookups. A completed deployment cannot change the configuration already being used by an in-flight invocation.

## Roll out and recover

1. Back up the database and rehearse migration and recovery on the target PostgreSQL version with production-sized data. Check that the matching proxy extras package is available. PostgreSQL 10 rewrites the agents table when adding the version column. Schedule a maintenance window. Newer versions still require an exclusive schema lock.
2. Keep change requests disabled. Pause all agent writes, including direct admin edits and group removals. Drain queued writes and old workers. An older writer can modify a row without advancing its version. Turning off proposals alone cannot prevent that.
3. Apply the packaged migrations. Check the version column, resource history, constraints, storage guard, and concurrent index job. Compare existing agent counts, settings, and spend. Upgrade every proxy and background writer before resuming edits. Keep the dashboard on its previous version until the proxy fleet is ready.
4. Test a direct write and its history. Upgrade the dashboard, then enable the feature for a controlled pilot. Verify creation, rejection, withdrawal, two competing edits, and recovery. Check the first real invocation on each worker, including a worker that previously looked up the agent. Compare the upstream response with the approved configuration. Test restricted team saves and unrelated Slack destinations.
5. Monitor deployment conflicts, queue latency, database load, history growth, failed worker refreshes, and failed invocations by worker. Stop expansion if any worker serves a previous configuration or if live state and history diverge.

```yaml
general_settings:
  enable_change_requests: true
```

### Optional team delegation

Leave delegation off while preparing the database. The reviewer queue searches the membership JSON on each team. A limit of 100 proposals bounds the response size but does not bound the number of teams scanned.

Before enabling delegation on a large installation, have the database operator check for an equivalent valid GIN index in the proxy schema. If none exists, rehearse this build on a production-sized copy. Run it outside a transaction with the proxy schema on the search path. Allow for extra disk, WAL, replication lag, and team update cost. This optional index is operator-managed. The standard migration does not create it.

```sql
CREATE INDEX CONCURRENTLY "LiteLLM_TeamTable_review_members_gin"
ON "LiteLLM_TeamTable" USING gin (members_with_roles jsonb_path_ops);
ANALYZE "LiteLLM_TeamTable";
```

Check the definition and `indisvalid` in the PostgreSQL catalog after the build and after any schema push. An interrupted build can leave an invalid index. Resolve that with the database operator before retrying. Verify the list and detail plans with `EXPLAIN (ANALYZE, BUFFERS)`, including prepared statements and a reviewer who manages many teams. On PostgreSQL 12 and later, compare custom and generic plans. Confirm acceptable query latency and write cost before adding `change_request_approvers: [team_admin]` under `general_settings`. If the lookup becomes expensive, turn off delegation first. Leave the index in place until the operator confirms it is safe to remove.

Before enabling review, test the proxy with the writer unavailable. Ordinary team lookups with a configured replica can use it on a lost connection while review is off. These fallback results do not populate the team cache. Explicit writer reads, strict cache refills and review-enabled lookups with a configured replica still require the writer.

To stop accepting proposals, disable the flag across the fleet. This does not undo deployed versions or stop direct writes. Freeze writes if consistency is in doubt. Preserve the history table and storage guard. Do not run an older schema push or resume mixed-version writes. Reconcile the live configuration with the last deployment and verify worker refresh before reopening writes.

### Mixed-version safeguards

Before applying the new schema, stop old migration jobs. Set `general_settings.disable_prisma_schema_update: true` on old workers or set `DISABLE_SCHEMA_UPDATE=true` if the explicit setting is absent. Check the effective configuration on each worker. Keep one designated, upgraded migration runner.

An old schema push can remove a foreign key before the storage guard stops it. If this happens, stop writers and schema jobs, preserve a backup, and compare the catalog with the packaged migration. Check the foreign key from `LiteLLM_ResourceVersion.review_team_id` to `LiteLLM_TeamTable.team_id` and both of its set-null actions. Check for orphaned references and reconcile any team deletions or identifier reuse during the gap. A clean orphan check alone cannot prove that the receiving teams are unchanged.

If the foreign key is the only difference and the history is intact, have the database operator reinstate the exact constraint from the migration in a transaction. Run migration preflight, compare the normalized schema with a known good instance, and check agent and history counts again. If any other differences remain, keep writes paused and use the reviewed database recovery plan.
