#!/bin/bash
# usage: run.sh <command...>   runs inside the main-only container env (worktree read-only)
exec docker run --rm --network host -e HOME=/home/t -v ~/task-scratch/main_home:/home/t -v ~/task-scratch/venv/main:/venv -v ~/task-scratch/main_artifact:/art:ro -v ~/task-scratch/wt/lts_oauth:/src:ro -v ~/evidence:/ev -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/src:/src/litellm/enterprise:/src/litellm/proxy-extras:/art/shim -e LD_LIBRARY_PATH=/art/lib -e PATH=/venv/bin:/usr/local/bin:/usr/bin:/bin --env-file ${ENVFILE:-/dev/null} ${EXTRA:-} -w /src python:3.12-slim "$@"
