#!/usr/bin/env bash
set -euo pipefail

commit="${1:?usage: check-on-main.sh <commit>}"
committed="$(git show -s --format=%ct "$commit")"
git fetch --quiet --no-tags --shallow-since="$((committed - 7 * 24 * 60 * 60)) +0000" origin "+refs/heads/main:refs/remotes/origin/main"
if ! git merge-base --is-ancestor "$commit" refs/remotes/origin/main; then
  echo "::error::$commit is not on main. Publish only a commit that merged to main through a reviewed pull request"
  exit 1
fi
echo "$commit is on main"
