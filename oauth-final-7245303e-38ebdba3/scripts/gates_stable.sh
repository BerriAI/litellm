#!/bin/bash
# usage: gates_stable.sh <candidate_worktree> <venv> <target_base_sha> <out_dir> <changed_prod_file>
WT=$1; V=$2; BASE=$3; OUT=$4; PROD=$5; mkdir -p $OUT
cd $WT; export PATH=$V/bin:$PATH VIRTUAL_ENV=$V SQLX_OFFLINE=true CARGO_TARGET_DIR=$HOME/task-scratch/mcp-backports/cargo/gates CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0; unset DATABASE_URL  # sqlx must not validate against a live DB during the gates' own native build
{ ruff --version; basedpyright --version; python --version; git rev-parse HEAD; echo "base $BASE"; } > $OUT/gate_versions.txt 2>&1
g(){ n=$1; shift; echo "### $n: $*" > $OUT/gate_$n.log; ( "$@" ) >> $OUT/gate_$n.log 2>&1; echo "$n EXIT $?" | tee -a $OUT/gate_$n.log >> $OUT/gates.summary; }
: > $OUT/gates.summary
g ruff_format ruff format --check --exclude '/enterprise/' $PROD
g mcp_boundary python litellm/scripts/check_mcp_operation_boundary.py
g ruff_litellm bash -c 'cd litellm && ruff check .'
g ruff_tests ruff check --config .github/linters/ruff-tests.toml tests
g ruff_strict python litellm/scripts/ruff_strict_gate.py --base $BASE
g type_discipline python litellm/scripts/type_discipline_gate.py --base $BASE
g test_quality python litellm/scripts/test_quality_gate.py --base $BASE
g circular bash -c 'cd litellm && python ../tests/documentation_tests/test_circular_imports.py'
g openapi python litellm/scripts/openapi_docs_gate.py --base $BASE
g type_check python litellm/scripts/type_check_gate.py --base $BASE
git status --porcelain | wc -l > $OUT/gates_dirty_after.txt
echo ALLDONE >> $OUT/gates.summary
