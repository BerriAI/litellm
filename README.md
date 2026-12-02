# LiteLLM PR 55811 email QA

These are sanitized screenshots and a captioned demo of the same three emails on [PR #55811](https://github.com/BerriAI/litellm/pull/55811). The base is `043fc9603023e6dd57b777f68fba8fed92322f09` and the head is `7db4f975b0b840820a12518be5f4b5ade9f12559`. A real local proxy with an enterprise test license sent mail to local Mailpit using fake example.com recipients. Disposable keys were torn down. Mailpit's local message IDs in the video are not invitation tokens.

Base default rendered the built-in copy. Head default and head blank matched the base HTML after normalizing the recipient, port, invitation ID and whitespace. Head custom rendered the six overrides, preserving literal braces and line breaks, and displayed the example internal docs URL. Creation and rotation emails hid the raw keys and rotation kept the deactivation warning. The harness used the exact invitation href to open onboarding, claim the invitation, then verify it could not be reused. The example docs URL was checked as rendered text, not opened. No provider requests or external email deliveries were needed.

## Reproduce locally

Use a fresh evidence checkout, an approved enterprise test license and disposable local services. The PostgreSQL commands below assume an isolated loopback-only instance at port 5432 with the harness's test login `postgres/postgres`. Do not use a shared database. Use a compatible Node version from the head dashboard's `.nvmrc`, plus Python, uv, PostgreSQL client tools, Redis and Mailpit.

```bash
git clone --branch litellm_55811_email_evidence --single-branch https://github.com/BerriAI/litellm.git email-evidence
cd email-evidence/repro
qa_root="$PWD"
git clone --bare https://github.com/BerriAI/litellm.git source.git
git --git-dir=source.git fetch origin refs/pull/55811/head
git --git-dir=source.git worktree add --detach "$qa_root/base" 043fc9603023e6dd57b777f68fba8fed92322f09
git --git-dir=source.git worktree add --detach "$qa_root/head" 7db4f975b0b840820a12518be5f4b5ade9f12559

(
  cd head
  uv sync --frozen --group proxy-dev --extra proxy
  uv run --no-sync prisma generate --schema litellm/proxy/schema.prisma
  cd litellm/ui/litellm-dashboard
  npm ci
  npm run build
)
export QA_VENV="$qa_root/head/.venv"
for leg in base-default head-default head-custom head-blank; do
  cp -a head/litellm/ui/litellm-dashboard/out "ui-$leg"
  db="qa55811_${leg/-/_}"
  tree=head
  if [[ $leg == base-default ]]; then tree=base; fi
  PGPASSWORD=postgres createdb -h 127.0.0.1 -p 5432 -U postgres "$db"
  DATABASE_URL="postgresql://postgres:postgres@127.0.0.1:5432/$db" \
    "$QA_VENV/bin/prisma" db push --schema "$tree/litellm/proxy/schema.prisma" --skip-generate
done

redis-server --bind 127.0.0.1 --port 16389 --save "" --appendonly no &
redis_pid=$!
mailpit --listen 127.0.0.1:18025 --smtp 127.0.0.1:11025 \
  --smtp-allowed-recipients '^[^@]+@example\.com$' --disable-version-check &
mailpit_pid=$!
read -rs -p 'Enterprise QA license: ' LITELLM_LICENSE; printf '\n'
export LITELLM_LICENSE
python3 -u qa.py base-default head-default head-custom head-blank
python3 compare-defaults.py
```

Open `http://127.0.0.1:18025` to compare the HTML view for each event and recipient. Do not share the Mailpit dump, private proxy logs or an invitation target URL. When finished, stop Mailpit and Redis with `kill "$mailpit_pid" "$redis_pid"`, drop the four disposable databases with `dropdb -h 127.0.0.1 -p 5432 -U postgres` and their respective database names, then remove the private proxy logs. Run `unset LITELLM_LICENSE` after the run.

The harness starts the proxy from the selected worktree with `python litellm/proxy/proxy_cli.py --config /absolute/path/to/repro/qa-proxy.yaml --host 127.0.0.1 --port <port> --num_workers 2 --detailed_debug --reload --use_v2_migration_resolver`. It calls `POST /user/new` with `send_invite_email=true` and `auto_create_key=false`, `POST /key/generate` with `send_invite_email=true`, then `POST /key/{key}/regenerate`. It generates a fresh disposable master key per leg and leaves the values below as placeholders in the demo.

```bash
LITELLM_LICENSE='<TEST_LICENSE>'
LITELLM_MASTER_KEY='<DISPOSABLE_KEY>'
SMTP_HOST=127.0.0.1
SMTP_PORT=11025
SMTP_TLS=False
SMTP_SENDER_EMAIL=qa-proxy@example.com
EMAIL_INCLUDE_API_KEY=False
EMAIL_MESSAGE_INVITATION=$'Welcome to the Sandbox {invite}.\nYour access is ready.'
EMAIL_INSTRUCTIONS_INVITATION=$'Accept your invitation below.\nInternal docs: https://docs.internal.example.com/litellm-keys'
EMAIL_MESSAGE_KEY_CREATED=$'Your Sandbox key is ready {created}.\nKeep it out of logs.'
EMAIL_INSTRUCTIONS_KEY_CREATED=$'Retrieve the key from the dashboard.\nInternal docs: https://docs.internal.example.com/litellm-keys'
EMAIL_MESSAGE_KEY_ROTATED=$'Your Sandbox key was rotated {rotated}.\nUpdate your local configuration.'
EMAIL_INSTRUCTIONS_KEY_ROTATED=$'Reload applications after replacing the key.\nInternal docs: https://docs.internal.example.com/litellm-keys'
```

Only head custom sets those six values, from [custom-copy.env](repro/custom-copy.env). Head blank sets the messages to whitespace and instructions to empty strings. Both default legs leave the six values unset.
