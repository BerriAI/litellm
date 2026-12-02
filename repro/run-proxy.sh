#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
leg=$1
case "$leg" in
  base-default) tree=base; port=14510 ;;
  head-default) tree=${QA_HEAD_TREE:-head}; port=14511 ;;
  head-custom) tree=${QA_HEAD_TREE:-head}; port=14512 ;;
  head-blank) tree=${QA_HEAD_TREE:-head}; port=14513 ;;
  *) exit 2 ;;
esac
: "${LITELLM_LICENSE:?Load an enterprise QA license in the environment}"
: "${LITELLM_MASTER_KEY:?Generate a disposable master key in the environment}"
unset SENDGRID_API_KEY RESEND_API_KEY EMAIL_LOGO_URL EMAIL_SUPPORT_CONTACT EMAIL_SIGNATURE
unset EMAIL_SUBJECT_INVITATION EMAIL_SUBJECT_KEY_CREATED EMAIL_SUBJECT_KEY_ROTATED
unset SMTP_USERNAME SMTP_PASSWORD LITELLM_RUST_FIRST
for suffix in INVITATION KEY_CREATED KEY_ROTATED; do
  unset "EMAIL_MESSAGE_$suffix" "EMAIL_INSTRUCTIONS_$suffix"
  if [[ $leg == head-blank ]]; then
    export "EMAIL_MESSAGE_$suffix=   " "EMAIL_INSTRUCTIONS_$suffix="
  fi
done
if [[ $leg == head-custom ]]; then
  source "$root/custom-copy.env"
fi
export SMTP_HOST=127.0.0.1 SMTP_PORT=11025 SMTP_TLS=False SMTP_USE_SSL=False
export SMTP_SENDER_EMAIL=qa-proxy@example.com EMAIL_INCLUDE_API_KEY=False
export PROXY_BASE_URL="http://127.0.0.1:$port"
export DATABASE_URL="postgresql://postgres:postgres@127.0.0.1:5432/qa55811_${leg/-/_}"
export STORE_MODEL_IN_DB=False
export LITELLM_UI_PATH="$root/ui-$leg"
export PATH="${QA_VENV:-/home/ubuntu/repos/litellm/.venv}/bin:$PATH"
export PYTHONPATH="$root/$tree:$root/$tree/litellm/enterprise:$root/$tree/litellm/proxy-extras"
cd "$root/$tree"
printf '%s: %s (%s)\n' "$leg" "$(git rev-parse HEAD)" "$PROXY_BASE_URL"
python -c 'import litellm, litellm_enterprise; print(litellm.__file__, litellm_enterprise.__file__)'
exec python litellm/proxy/proxy_cli.py --config "$root/qa-proxy.yaml" --host 127.0.0.1 --port "$port" --num_workers 2 --detailed_debug --reload --use_v2_migration_resolver
