#!/bin/bash
# runs inside the main-only container; cwd = candidate worktree (same absolute path as host so git worktree metadata resolves)
BASE=f8d7ea422d124b5b25f1d6eba3c19578c5738ac8; OUT=/out; SD=litellm/scripts; export PATH=/venv/bin:/hostgit:$PATH GIT_EXEC_PATH=/hostgit-core RUFF_NO_CACHE=true HOME=/tmp
git config --global --add safe.directory '*'
{ ruff --version; basedpyright --version; python --version; git --version; git rev-parse HEAD; echo "base $BASE"; git merge-base HEAD $BASE; } > $OUT/gate_versions.txt 2>&1
g(){ n=$1; shift; echo "### $n: $*" > $OUT/gate_$n.log; ( "$@" ) >> $OUT/gate_$n.log 2>&1; echo "$n EXIT $?" | tee -a $OUT/gate_$n.log >> $OUT/gates.summary; }
: > $OUT/gates.summary
g ruff_format bash -c "git diff --name-only --diff-filter=ACMR $BASE HEAD -- ':(glob)litellm/**/*.py' | tee /dev/stderr | xargs ruff format --check --exclude '/enterprise/'"
g mcp_boundary python $SD/check_mcp_operation_boundary.py
g ruff_litellm bash -c 'cd litellm && ruff check .'
g ruff_tests bash -c 'ruff check --config "$(ls ruff-tests.toml litellm/ruff-tests.toml 2>/dev/null | head -1)" tests'
g ruff_strict python $SD/ruff_strict_gate.py --base $BASE
g type_discipline python $SD/type_discipline_gate.py --base $BASE
g test_quality python $SD/test_quality_gate.py --base $BASE
g circular bash -c 'cd litellm && python ../tests/documentation_tests/test_circular_imports.py'
g migrations_no_rewrites python ./tests/code_coverage_tests/check_migrations_no_data_rewrites.py
g migrations_lock_timeout python ./tests/code_coverage_tests/check_migrations_lock_timeout.py
git status --porcelain > $OUT/gates_dirty_after.txt
echo ALLDONE >> $OUT/gates.summary
