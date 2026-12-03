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
python tests/e2e/access_control/connected_apps_client.py \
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
no file. It does not retry the write. This does not qualify remote Datadog, Skills Hub, or A2A.
