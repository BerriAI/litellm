# Cloud agent inventory

A proxy administrator can open **Agents > Discovered** to compare cloud listings with LiteLLM registrations. Each source covers one scope visible to one cloud identity. An exact registration match shows its LiteLLM names. An unresolved registration or incomplete scan can produce **Unknown**. Scans read provider metadata only. They never invoke agents or create registrations.

## Set up the proxy

Install the matching `litellm-proxy-extras` wheel from the proxy's pinned dependencies. Version 0.4.127 lacks the discovery migrations. Before upgrading a cluster that uses `--use_prisma_db_push`, set `DISABLE_SCHEMA_UPDATE=true` on all older workers and disable their schema jobs. If you set `general_settings.disable_prisma_schema_update` in your config, set it to `true` too. It overrides the environment variable. An older schema push can drop both discovery tables, including provider waits. Run migrations from the new image only.

1. Drain any earlier discovery workers that share these cloud quotas. Apply the normal LiteLLM migrations with discovery disabled. Verify that the primary Postgres database contains both resource discovery tables and the unique indexes `discovery_claim`, `discovery_scope` and `discovery_name`. If a lock prevents LiteLLM from adding these indexes after Prisma schema push, discovery returns 503. Rerun database setup after the lock clears.
2. Deploy the same proxy version to all replicas. Use Linux with process limits and readable process memory counters under /proc. Budget up to two additional Postgres connections per proxy process. Allow for one scan child per installation, with a 30 CPU-second limit and a 256 MiB resident memory threshold sampled every 250 ms. A child can briefly exceed that threshold.
3. Generate one UUID with `python -c 'import uuid; print(uuid.uuid4())'`. Replace the example UUID below with that value. Keep it stable across restarts. Give each installation its own UUID.
4. Add these settings to your existing proxy configuration. Both flags default to false. Set only the second flag to false to hide the tab while keeping the API available.

```yaml
general_settings:
  enable_resource_discovery: true
  show_discovery_tab: true
  discovery_installation_id: "00000000-0000-4000-8000-000000000001"
  discovery_identities:
    finance: aws_agentcore
    sales: azure_foundry
    support: vertex_ai
```

5. Keep only the identities you use. Mount the read-only credentials on every replica through your Docker or Kubernetes secret configuration. Each reference selects environment variables that start with `LITELLM_DISCOVERY_` and the uppercase reference.

   - For `finance`, set `LITELLM_DISCOVERY_FINANCE_AWS_ACCESS_KEY_ID`, `LITELLM_DISCOVERY_FINANCE_AWS_SECRET_ACCESS_KEY` and, for temporary credentials, `LITELLM_DISCOVERY_FINANCE_AWS_SESSION_TOKEN`. Allow identity verification and AgentCore runtime list and detail reads. AgentCore inventory includes runtimes in transitional and failed states. Check readiness in AWS before using a runtime.
   - For `sales`, set `LITELLM_DISCOVERY_SALES_AZURE_TENANT_ID`, `LITELLM_DISCOVERY_SALES_AZURE_CLIENT_ID` and `LITELLM_DISCOVERY_SALES_AZURE_CLIENT_SECRET`. Allow agent listing in the project.
   - For `support`, set `LITELLM_DISCOVERY_SUPPORT_GOOGLE_APPLICATION_CREDENTIALS` to the mounted service account file path. Allow project lookup and reasoning engine listing.

6. Restart the proxy. Set `PROXY_URL` to its base URL and supply a full administrator key through `ADMIN_KEY`. Create a source with your actual account and region.

```sh
curl --fail-with-body -X POST "$PROXY_URL/v1/agents/discovery/sources" \
  -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"name":"Finance","provider":"aws_agentcore","identity_ref":"finance","account":"123456789012","region":"us-east-1"}'
```

For Foundry use `azure_foundry`, the account subdomain and the exact project name in `account` and `project`. For Vertex use `vertex_ai` with `project`, `project_number` (a string) and `region`. Supply the matching identity reference. The optional `interval_seconds` accepts 60 to 604800 and defaults to 300.

The first scan is due immediately. Check the source scope, last success, retry time and proxy latency before adding more sources. The dashboard shows 25 agents per page. **Refresh** restarts pagination after inventory changes. **Sync** queues one attempt and respects provider waits. Read-only administrators can view inventory.

## Recover a scan

All paths below start at `/v1/agents/discovery`. Send the same administrator header as above. Use `GET /sources` to read the source ID, revision and last result. A failed scan preserves the last inventory. A successful scan moves absent agents to **No longer listed**. Cleanup removes confirmed absences after 30 days.

- For access or scope errors, verify the identity and scope. To pause a source send `PATCH /sources/{source_id}` with its current revision and state, for example `{"revision":1,"state":"paused"}`. Set the state to `active` to resume. To replace a scope, retire the old source and create another.
- A page has eight seconds and the scan has five minutes. Each scan can read up to 1,000 pages, 100,000 rows and 32 MiB of normalized data. A resource limit or three consecutive child crashes pauses the source. Check capacity and the source size before reactivation.
- For **Provider wait unknown**, find the source with the pending scan ID, including retired sources. Verify that the old child has exited and the provider permits a retry. Then send `POST /sources/{source_id}/resolve-wait` with `{"pending":"<pending UUID>","child_stopped":true,"retry_permitted":true}`. A known retry deadline still applies. Other sources sharing this quota wait for settlement.

## Roll out or roll back

Send `POST /stop` before changing replica configuration. Verify `stopped` with `GET /sources` and confirm that children have exited on every replica. Stop persists across restarts and leaves the inventory readable. Once all replicas agree on the installation, registrations, credentials and schema, send `POST /resume`. Treat results as stale until each source succeeds.

For database restoration, disable discovery on all replicas first and drain the children. Keep discovery disabled while you reconcile provider deadlines and cancel restored claims. Verify the restored stop flag before reactivation and restart browsing from the first page.

To roll back, stop discovery and verify child exit. Disable both flags. Back up the database. Set `general_settings.disable_prisma_schema_update: true` or `DISABLE_SCHEMA_UPDATE=true` with no config override on every rollback worker. Disable schema jobs before starting the older image. Verify the source count, retry deadlines and inventory count after rollback. Keep the additive tables, the installation setting and its `:initialized` marker together. The marker lets an empty installation detect a lost Stop setting. If the setting goes missing, restore it from a trusted backup before resuming.
