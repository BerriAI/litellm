#!/bin/bash
# usage: gates_rerun2.sh <candidate_worktree> <venv> <target_base_sha> <out_dir>   (openapi + basedpyright gates, shared cargo target, sqlx offline)
WT=$1; V=$2; BASE=$3; OUT=$4; cd $WT
export PATH=$V/bin:$PATH VIRTUAL_ENV=$V SQLX_OFFLINE=true CARGO_TARGET_DIR=$HOME/task-scratch/mcp-backports/cargo/gates CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0; unset DATABASE_URL
g(){ n=$1; shift; echo "### $n: $*" > $OUT/gate_$n.log; ( "$@" ) >> $OUT/gate_$n.log 2>&1; echo "$n EXIT $?" | tee -a $OUT/gate_$n.log >> $OUT/gates.rerun.summary; }
: > $OUT/gates.rerun.summary
g openapi python litellm/scripts/openapi_docs_gate.py --base $BASE
g type_check python litellm/scripts/type_check_gate.py --base $BASE
git status --porcelain | wc -l > $OUT/gates_dirty_after.txt
echo ALLDONE >> $OUT/gates.rerun.summary
