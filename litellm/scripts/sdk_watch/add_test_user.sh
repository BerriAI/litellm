#!/usr/bin/env bash
set -euo pipefail

test_user="$1"
sudo useradd --system --create-home --shell /bin/sh "${test_user}"
echo "${USER} ALL=(${test_user}) NOPASSWD: ALL" | sudo tee "/etc/sudoers.d/${test_user}" > /dev/null
sudo chmod 440 "/etc/sudoers.d/${test_user}"
sudo visudo -cf "/etc/sudoers.d/${test_user}"
sudo setfacl -m "u:${test_user}:x" "${HOME}"
chmod 700 "${RUNNER_TEMP}"
