# Local connected-app qualification

Use a disposable primary PostgreSQL database. The client writes a named login and enrolls one installation through the admin API. Delete the database after qualification. Do not point the harness at a shared database. The local fixture enables the protocol. The explicit local mode below also advertises a capability marked `"qualification": true`; it leaves the production release gate off. Bind only to loopback. The proxy rejects local mode at startup for non-loopback issuers when the feature flag is on. Local mode pins the issuer and startup configuration fingerprint to the disposable database. Use a fresh database if either changes.

From the repository root, use the proxy development environment with its Prisma client and Rust extension built. The client also needs `psycopg`, `playwright` and Chromium (`python -m playwright install chromium`). Set `DATABASE_URL` to your disposable database, `LITELLM_MASTER_KEY` to a randomly generated local admin key, and `OPENAI_API_KEY` to your provider key. Keep those values outside the checkout. The CLI applies migrations on startup.

The source dashboard can be used if built. To use the tested packaged dashboard from the published LiteLLM 1.112.0 wheel instead, extract only its UI assets; do not replace the branch's proxy code:

```bash
export QUAL_DIR="$HOME/litellm-connected-qualification"
mkdir -p "$QUAL_DIR/wheel" "$QUAL_DIR/evidence"
uvx --from pip pip download --only-binary=:all: --no-deps litellm==1.112.0 -d "$QUAL_DIR/wheel"
unzip -o "$QUAL_DIR"/wheel/litellm-1.112.0-*.whl 'litellm/proxy/_experimental/out/*' -d "$QUAL_DIR"
export LITELLM_UI_PATH="$QUAL_DIR/litellm/proxy/_experimental/out"
export PROXY_BASE_URL=https://localhost:45443
export LITELLM_CONNECTED_APPS_QUALIFICATION_MODE=local
export PYTHONPATH="$PWD:$PWD/litellm/proxy-extras"
openssl req -x509 -nodes -newkey rsa:2048 -days 2 -subj /CN=localhost \
  -addext subjectAltName=DNS:localhost,IP:127.0.0.1 \
  -keyout "$QUAL_DIR/localhost.key" -out "$QUAL_DIR/localhost.crt"
```

Launch the proxy from the checkout:

```bash
litellm --config tests/e2e/gateway/connected_apps_local.yaml \
  --host 127.0.0.1 --port 45443 \
  --ssl_certfile_path "$QUAL_DIR/localhost.crt" --ssl_keyfile_path "$QUAL_DIR/localhost.key"
```

From a second shell with the same environment, run:

```bash
python tests/integration/authorization/connected_apps_client.py \
  --certificate "$QUAL_DIR/localhost.crt" --screenshots "$QUAL_DIR/evidence"
```

The client checks admin approval, pairing, browser DB login and resume, personal context, the issuer and state in the callback, code exchange, bearer downgrade, proof replay, refresh, and revocation. Chromium ignores the self-signed certificate only in its isolated local context; the HTTP client validates it against the provided certificate. Chromium intercepts only the registered callback, so this does not qualify the Moyai callback handler or live IdP SSO. To run against the real Moyai application, trust the local certificate in the browser and Moyai broker, and use Moyai's registered callback instead of this client.

Add `--model qualification-openai` to require real list, chat, Responses and compact results. This mode performs paid provider calls. Add `--team` to grant access in a named team, warm model discovery, remove membership directly in PostgreSQL without sending a cache invalidation, and require the next model request to be denied. Run once without `--team` to isolate explicit revocation from membership-triggered revocation.

For stale-registry qualification, start a second proxy from the same checkout and with the same environment, database, issuer, configuration and certificate, changing only the listening port to `45444`. Pass `--peer https://localhost:45444` along with `--model qualification-openai`. The client changes a router setting in the disposable database and requires each stale process to return an admission-marked 503 before reloading.

### Official filesystem MCP server

In a copy of the local YAML, add the following native server registration. Replace the last argument
with an existing absolute directory created exclusively for this run. Do not use your home directory,
checkout, or any path holding credentials. Start with a fresh qualification database for this config.

```yaml
mcp_servers:
  qualification_filesystem:
    server_id: qualification-filesystem
    transport: stdio
    command: npx
    args:
      - --yes
      - "@modelcontextprotocol/server-filesystem@2.4.1"
      - /absolute/path/to/isolated-files
```

The proxy needs Node.js and `npx` on its PATH and `LITELLM_ENABLE_MCP_STDIO=true`. No upstream credential environment variables are
needed. Launch the proxy with the copied YAML and run the same client command with
`--filesystem /absolute/path/to/isolated-files`. The client binds the grant to an explicit team,
lists the tools, writes and reads a unique file, verifies the bytes on disk, removes the team's
server grant without sending an invalidation, and checks that the next write is denied and creates
no file. It does not retry the write or qualify remote Datadog.

### Skills Hub and model-backed A2A

Add `--skills` to upload a disposable skill through the native admin API and check its connected
list, detail, and ZIP download. Replaying the archive proof must return a Gateway
`invalid_dpop_proof` challenge with the admission marker. This does not exercise a nonce challenge.
Add `--agent` to register a disposable OpenAI-backed agent through the native admin API, grant it
to the selected context, and check its connected list entry, both card aliases, and a real
`message/send`. This performs a paid call and needs server-side `OPENAI_API_KEY`. The agent is a
database registration and needs no additional YAML. Keep the same master key when restarting
against a qualification database because startup pins its configuration fingerprint.

For a Moyai-managed login, seed the resources separately so the browser uses your own qualification
team. Run the following against the disposable database and loopback proxy only. Set `QUAL_TEAM_ID`
to the ID of the existing team you will select during login. Run this once per fixture name.

```bash
export QUAL_SKILL=qualification-sample
python - "$QUAL_DIR/skill.zip" "$QUAL_SKILL" <<'PY'
import sys
from zipfile import ZipFile

with ZipFile(sys.argv[1], "w") as archive:
    archive.writestr(
        "SKILL.md",
        f"---\nname: {sys.argv[2]}\ndescription: Connected qualification\n---\n# Local qualification\n",
    )
PY
curl --fail-with-body --silent --show-error --cacert "$QUAL_DIR/localhost.crt" \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -F "file=@$QUAL_DIR/skill.zip;type=application/zip" \
  "$PROXY_BASE_URL/skill-hub/skills/upload"

QUAL_AGENT_ID="$(
  curl --fail-with-body --silent --show-error --cacert "$QUAL_DIR/localhost.crt" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' \
    "$PROXY_BASE_URL/v1/agents" --data-binary @- <<'JSON' |
{"agent_name":"qualification-sample","agent_card_params":{"protocolVersion":"0.3","name":"Qualification agent","description":"Real model-backed agent","version":"1.0.0","skills":[{"id":"chat","name":"Chat","description":"Reply with text","tags":["chat"]}]},"litellm_params":{"custom_llm_provider":"openai","model":"gpt-4.1-mini"}}
JSON
  python -c 'import json, sys; print(json.load(sys.stdin)["agent_id"])'
)"
test -n "$QUAL_AGENT_ID"
```

The native A2A completion bridge takes the provider model ID directly. Use `gpt-4.1-mini`, the
same OpenAI backend configured under the Gateway router alias `qualification-openai`, rather
than passing the alias to the provider. Only the proxy needs `OPENAI_API_KEY`.

The upload starts enabled. To test a private skill and grant it alongside the agent, run the
following on the disposable primary. It preserves existing team permissions, including an MCP
filesystem grant, and aborts if the selected team or either fixture is missing.

```bash
export QUAL_AGENT_ID
python - <<'PY'
import os
from uuid import uuid4

import psycopg

team, skill, agent = (os.environ[key] for key in ("QUAL_TEAM_ID", "QUAL_SKILL", "QUAL_AGENT_ID"))
with psycopg.connect(os.environ["DATABASE_URL"]) as db:
    row = db.execute(
        'SELECT object_permission_id FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE',
        (team,),
    ).fetchone()
    if row is None or db.execute(
        'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent,)
    ).fetchone() is None:
        raise SystemExit("Qualification team or agent not found")
    if db.execute(
        'UPDATE "LiteLLM_ClaudeCodePluginTable" SET enabled = false WHERE name = %s', (skill,)
    ).rowcount != 1:
        raise SystemExit("Qualification skill not found")
    permission_id = row[0] or str(uuid4())
    db.execute(
        '''INSERT INTO "LiteLLM_ObjectPermissionTable" AS current
               (object_permission_id, skills, agents) VALUES (%s, ARRAY[%s], ARRAY[%s])
           ON CONFLICT (object_permission_id) DO UPDATE SET
               skills = ARRAY(SELECT DISTINCT unnest(current.skills || excluded.skills)),
               agents = ARRAY(SELECT DISTINCT unnest(current.agents || excluded.agents))''',
        (permission_id, skill, agent),
    )
    db.execute(
        'UPDATE "LiteLLM_TeamTable" SET object_permission_id = %s WHERE team_id = %s',
        (permission_id, team),
    )
PY
```

Select that team in Moyai, with `skills:read`, `agents:read`, and `agents:invoke`. Use the returned
`QUAL_AGENT_ID` to recognize the agent in `GET /v1/agents` and in its card path.
