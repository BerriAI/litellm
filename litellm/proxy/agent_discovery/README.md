# Cloud agent discovery

This branch adds an opt-in, admin-only inventory. Finding an agent does not create a callable route, store a prompt, grant access or invoke an agent. Cloud listing responses can include additional fields such as version definitions. The inventory retains only the ID, name, version and source metadata. The proxy does not import the discovery worker.

## Run locally

Use a non-root Linux shell with Git, Bash, curl, uv and Node.js. Install Helm 3 and AWS Emulator on PATH to run the suite. The integration tests start private loopback emulators. Missing the binary fails those tests. The launcher builds the current checkout and its native extension in a disposable uv environment. Install the repository Rust toolchain first. It creates a temporary PostgreSQL cluster, binds only to loopback and removes the cluster when the command exits. Use a private workstation since the temporary database trusts local connections. No cloud account or model key is needed.

```bash
bash tests/integration/agent_discovery/run.sh --hold
```

The demo runs a real LiteLLM proxy on port 4872, an HTTP fixture on 4873, the scheduled discovery service on 4874 and Postgres on 56347. It lists 100 scripted Vertex resources, checks the callable registry, and sends requests through the proxy to a fixture that returns `pong`. For --hold, set DISCOVERY_ADMIN_TOKEN to a fresh disposable value of at least 32 ASCII characters before running the launcher. Leave that terminal open and use a second one.

```bash
read -rs TOKEN
base=http://127.0.0.1:4874/v1/discovery
auth="Authorization: Bearer $TOKEN"
curl -fsS -H "$auth" "$base/resources?limit=3"
curl -fsS -H "$auth" -X POST "$base/sources/support/sync"
curl -fsS -H "$auth" "$base/sources/support/runs"
```

Watch the scan ID change after the next scheduler tick. Press Ctrl+C in the first terminal to stop. Running without `--hold` exits after the smoke check. Use separate invocations for tests and the benchmark. The local pilot uses scripted nonstreaming responses. It reports two marginal intervals and exits 2 because it cannot establish the simultaneous release bounds.

```bash
bash tests/integration/agent_discovery/run.sh --suite
bash tests/integration/agent_discovery/run.sh --pairs 10
```

## Deploy from Git

The feature is off by default. A rolling update needs capacity for one extra worker and its database sessions. Keep the installation UUID stable and set a higher revision on each upgrade, even when omitting the source map. An omitted map is reconciled as empty and retains existing sources. Build the branch image before enabling the worker. Set `discovery.image` to a fully qualified worker image to update it independently of the gateway. Include the proxy dependencies, `google-auth[requests]`, the discovery package and its `schema.sql`. The stock 1.113.3 image does not contain this feature.

1. Create a dedicated Postgres database and role. Give this role access only to its own database. The worker installs the packaged [scheduler migration](../../proxy-extras/litellm_proxy_extras/migrations/20261105000000_scheduled_job_runs/migration.sql) and initializes its own schema on startup. Read [installation and rollback](MIGRATION.md) before an upgrade. A separate database server gives stronger isolation than two databases on the same host.
2. Provide a Kubernetes Secret with keys `databaseUrl` and `adminToken`. Use a standard Postgres URL compatible with psycopg and Prisma, and an independent random token of at least 32 ASCII characters. Keep these values out of Git and Terraform state. The existing gateway master key is not used.
3. Give the new service account read-only listing permissions for the selected scopes. For AWS, also permit GetAgentRuntime and, if configured, AssumeRole only for the specified discovery role. Use workload identity and restrict egress. Keep the admin Service private, limit access with network policy and use TLS or a port forward.
4. Add these values to the existing LiteLLM Helm release. In Terraform, pass the same map through `helm_release.values` with `yamlencode`. Replace example scopes and the dedicated node selector. Configure the corresponding service account annotations for your cluster. The default CPU and memory limits are starting values to test on the target cluster.

```yaml
discovery:
  enabled: true
  image: registry.example.org/litellm-discovery:v1
  secretName: litellm-discovery
  nodeSelector:
    pool: background
  installation: 71482c9a-46e5-4dec-be37-e1e9f41ea73f
  sources:
    support:
      provider: aws_agentcore
      region: us-east-1
      role_arn: arn:aws:iam::123456789012:role/discovery
    coding:
      provider: azure_foundry
      account: engineering-ai
      project: engineering
    release:
      provider: vertex_ai
      project: demo-project
      region: us-central1
      interval_seconds: 3600
```

The chart adds one Deployment, one ServiceAccount and one internal Service. Set `discovery.serviceAccountAnnotations` for your workload identity. Set `discovery.azureWorkloadIdentity` for the Azure pod label. A single pod uses its configured identities to read all selected sources. Restrict this demo to one trust boundary per database.

## Manage sources

The new Service handles every route below under `/v1/discovery`. Use the bearer token from the discovery Secret. Route it through a protected internal control plane if you want one hostname. The existing gateway management routes do not forward to it.

| Method | Path | Effect |
|---|---|---|
| GET | /sources?limit=100&offset=0 | List scopes, last successful scan and errors |
| GET | /sources/{name} | Read a source |
| PUT | /sources/{name} | Create or replace a full API-managed definition |
| DELETE | /sources/{name}?expected_revision=R | Remove a manual source and its inventory at revision R |
| POST | /sources/{name}/sync | Request a run while idle and outside cooldown |
| GET | /sources/{name}/runs | Show the latest 20 runs |
| GET | /resources?limit=100&offset=0 | Read the published inventory |

Helm releases use the release revision by default. When rendering standalone manifests, set `discovery.revision` to a durable integer from 1 to 9007199254740991 and advance it for each desired change. Leave service account token automount off unless the cluster identity integration requires it. In that case, set `discovery.automountServiceAccountToken` to true and grant only the necessary permissions.

Pass the generation returned by /resources or /sources on every subsequent page of that collection. The viewer uses the first page's active_scan as generation. Restart at offset zero on HTTP 409. Scheduling changes can invalidate source traversal. Published resource traversal survives scheduling alone. Time-based freshness is computed at read time. Use a new name to change provider or scope. The minimum interval is 60 seconds. A disabled source keeps its last successful inventory. Omitting a source leaves its schedule, history and inventory intact, including with an empty configuration. Set DISCOVERY_INSTALLATION to a unique stable UUID and DISCOVERY_REVISION to an increasing positive integer for managed definitions. Never share an installation ID between releases. A worker can claim a managed source only when its installation matches. Use separate databases for administrative isolation. Replaying an older manifest leaves newer stored revisions intact. Retired names remain retired even if present in a newer manifest. To roll back a definition, apply the desired settings with a fresh, higher revision.

To delete a manual source, read its current revision and supply it as `expected_revision`. Missing revisions return HTTP 422. Stale revisions return HTTP 409, including after deletion and recreation. To replace a manual definition, read its current revision and pass `expected_revision` on the PUT. A concurrent edit or delete and recreate returns HTTP 409. Omit it only for initial creation or an identical replay. Manual sources belong to the installation that created them. Keep its UUID stable. Unassigned manual sources require an unassigned worker. Manual deletion can hold the source lock across multiple cleanup batches.

To retire a managed source, remove it from configuration and use the worker admin token to PUT /v1/discovery/sources/{name}/retirement?retired=true&expected_revision=N with the current source revision. This cancels outstanding scans, suspends polling and keeps the last snapshot and run records. Inspect discovery.lifecycle for transitions. To restore, repeat with retired=false and the new revision. Polling resumes under the previous schedule. Lifecycle actions advance the admin revision independently of the Helm release number. Read the current admin revision before each action. Keep increasing the release number for configuration changes. Normal seven-day run collection resumes on recovery. Removing the Deployment stops polling and leaves the database intact. Helm reconciliation cannot overwrite API sources. The API cannot edit Helm sources.

For the live cloud check, configure three sources and supply a known ID for each. Set `DISCOVERY_BASE_URL`, `DISCOVERY_ADMIN_TOKEN`, and the pairs `AWS_AGENTCORE_SOURCE` / `AWS_AGENTCORE_EXPECTED_ID`, `AZURE_FOUNDRY_SOURCE` / `AZURE_FOUNDRY_EXPECTED_ID` and `VERTEX_AI_SOURCE` / `VERTEX_AI_EXPECTED_ID`. With Python 3.12 and the end-to-end test dependencies, run `PYTHONPATH=tests/e2e python tests/e2e/management/check_agent_discovery.py`. It requests fresh scans of these pre-existing sources. It fails if a provider or expected agent is missing.

## Isolation and failure behavior

The scheduler uses a 45-second job lease and checks for work every ten seconds. One batch starts at most ten page reads, stops starting pages after 12 seconds and uses one blocking reader at a time. Each page gets a separate 30-second lease and a fencing token. The Linux worker runs the native reader in a separate process group with an eight-second page budget and one second to reap a killed process. This assumes prompt OS process creation and signal delivery. An unreaped reader blocks new launches. The child cannot commit inventory. The /ready probe checks for a completed batch in this installation’s worker group within 60 seconds, including idle batches. It also checks the local scheduler heartbeat once started. Neither check certifies provider health. SDK retries, credential refresh, DNS and response parsing can add time and traffic. A page is not necessarily one HTTP call. AgentCore lists up to four runtimes per page and reads protocol metadata to exclude MCP.

Before enabling these lease, project and cooldown checks, pause discovery and drain old writers across every installation sharing the database. An older claimant can miss a concurrent cooldown write. An older worker that finishes a scan can still publish mixed Vertex projects. Start only upgraded workers and verify a new successful generation for every source before trusting the results. Use a verified numeric project when possible. If pages switch between a project name and a number, the worker rejects the scan because it cannot confirm the two identities are equivalent.

Retryable provider responses share a deadline across every alias with the same configured scope key. Local failures without a provider response back off only that source. Use consistent credentials and project identifiers because different configured keys can still refer to one account. A current claim records the deadline in a separate transaction under the source lock before reporting the failure. An expired, replaced or foreign claim cannot start that write. Once accepted under the source lock, the response keeps its original deadline across a scope lock wait. Consuming the scan still requires a live lease. A crash or lease expiry after the deadline is recorded can leave the previous scan visible with no new error until retry. An advisory lock serializes new claims with the deadline write. Claim selection and failure recording use READ COMMITTED for fresh snapshots independent of the session default. Publication and deferral keep the configured isolation level. After locking the source, a deadline writer allows up to two seconds per lock acquisition within the 2.5-second statement limit. A claim skips an entire busy scope, up to ten scopes per call. After the last retry the next automatic scan waits for both the polling interval from this failure and the longest saved scope deadline. A database timeout before the first commit can still prevent saving the deadline. An already running request on another alias can finish. Expired refreshes mark the previous inventory stale until a complete scan succeeds. After the fifth lost lease the polling interval starts at lease expiry, even if the worker recovers later.

The service permits two concurrent psycopg connections and caps its separate Prisma scheduler pool at two. It fetches cloud metadata outside database transactions. A terminal page swaps the active scan inside one transaction. The source, run and publication locks protect the claim. The worker checks the database clock again after staging each outcome, including failures, and before committing. Expiry at that check rolls back the whole page, including the claim update. Commit visibility can follow the final clock check. Each populated Vertex continuation must agree with the first stored project in that scan. Before publication, the worker checks every staged project once to reject mixed pages left by an older worker. This comparison does not independently resolve a project name to its numeric ID. A continuing page 1,000 ends the run with page_limit and preserves the previous generation. At full pages this supports 4,000 AgentCore runtimes before protocol filtering or 100,000 Foundry or Vertex entries per scan. Smaller provider pages reduce those capacities. An interrupted scan resumes from its cursor after lease expiry. Invalid payloads, cycles, duplicate IDs, rate limits and permission failures preserve the last published scan. Individual source deletes can cascade over a full inventory. A bound on per-page writes is not a bound on total database load.

The optional dashboard reader requires a separate viewToken key on the same Secret and discovery.viewerEnabled set to true. Only the worker admin can change sources.

The isolated database checks in tests/integration/agent_discovery/check_db.sh require the proxy and test dependencies, pgserver and z3-solver. The local nonstreaming pilot always exits 2 because it cannot establish simultaneous release bounds. The local fixture measures a constrained workload. Use a dedicated cluster and representative inference traffic for a release decision.

## Open the discovery dashboard

Build the dashboard from this branch. Its public assets include the discovery page. Configure these proxy environment variables via gateway.extraEnv for a monolith or backend.extraEnv for split deployments.

| Variable | Value |
|---|---|
| DISCOVERY_SERVICE_URL | Internal worker service origin including its port |
| DISCOVERY_UI_SOURCE | One source name from the worker |
| DISCOVERY_VIEW_TOKEN | Reference the worker Secret's independent viewToken key |

After enabling discovery.viewerEnabled on the worker, configure the proxy reader. Proxy administrators and read-only administrators can open Agent discovery from the Agents page. Use HTTPS or a local port forward. Keep DISABLE_ADMIN_UI off to use this view. For HTTPS, the proxy verifies the worker using the configured SSL_CERT_FILE or SSL_CERT_DIR. Without either override it trusts the bundled and system roots. Restart the proxy to pick up a changed trust store. Open /ui/agents/discovery/ and verify the displayed backend before entering a proxy admin or read-only admin key. For separate UI hosting, configure the dashboard runtime backend URL over HTTPS and allow your UI origin on the gateway. The page refreshes while visible every ten seconds and shows 25 agents per page. Publication of a new scan returns the viewer to page one. Lock the page to clear the key.

The page compares one cloud inventory with the local registered count. The last snapshot is stale when the scheduled interval has elapsed, the definition changed, the source was paused or retired, or a scan failed. Only a completed scan clears the refresh requirement. A non-stale completed inventory shows Ungoverned in this database only when the local registry is empty and a fresh read from the primary gateway database confirms zero registrations. With unavailable or incomplete evidence, including any unrelated registration, governance stays unknown. Confirm the resource ID manually. A cloud display name alone cannot establish identity. Discovery grants no access and cannot determine whether another gateway governs the same agent.

To check an existing deployment, install Python Playwright and Chromium. Set DISCOVERY_UI_URL to the dashboard origin including any path prefix, DISCOVERY_EXPECTED_BACKEND to the expected proxy base URL, DISCOVERY_EXPECTED_ID to a known first-page resource ID and LITELLM_MASTER_KEY in the environment. Run `python tests/e2e/management/check_discovery_dashboard.py`. The test opens the page, checks the ID and route status, then locks the page.

### AgentCore integration with AWS Emulator

Install AWS Emulator (tested with 1.0.1224) on PATH and use the proxy test
environment with boto3 and pytest-asyncio. From the repository root, run

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True python -m pytest --noconftest -q -rs tests/integration/agent_discovery/test_aws_emulator_real_io.py
```

The test starts a fresh loopback emulator with a temporary home, checks the
emulated account, then uses the worker page reader to compare IDs and versions
across creation, pagination, update and deletion. It verifies MCP exclusion
and checks cleanup independently through the SDK. A missing executable fails
this integration case. No cloud
account is needed. The contract unit suite uses in-memory inputs only.
