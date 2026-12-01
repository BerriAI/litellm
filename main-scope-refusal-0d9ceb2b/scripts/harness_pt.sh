#!/bin/bash
# usage: pt.sh <out log> <pytest args...>  pytest inside the main-only container, worktree read-only, coverage data under /home/t
O=$1; shift
ENVFILE=/dev/null exec "$(dirname "$0")/run.sh" env COVERAGE_FILE=/home/t/tmp/.coverage TMPDIR=/home/t/tmp python -m pytest -p no:cacheprovider -q "$@" > "$O" 2>&1
