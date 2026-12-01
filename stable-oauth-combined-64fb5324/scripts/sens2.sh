#!/bin/bash
# supplementary sensitivity: same overlay as combined_run.sh but collection errors do not stop the run
# usage: sens2.sh <case> <venv> <base_wt> <head_sha> <base_sha> <testdir>
R=~/task-scratch/mcp-backports; E=~/evidence/mcp-backports; OUT=$E/$1; PY=$R/venv/$2/bin/python; B=$R/wt/$3; HS=$4; BASE=$5; TD=$6; unset DATABASE_URL
TESTS="$TD/test_db_credentials.py $TD/test_discoverable_endpoints.py $TD/test_gateway_dcr_flow.py $TD/test_mcp_server_manager.py"
cd $B; F=$(git diff --name-only $BASE $HS -- $TD); git restore --source=$HS --worktree -- $F
echo "\$ cd <base checkout with head test files> && pytest $TESTS -q -n 0 --continue-on-collection-errors -rf" > $OUT/sensitivity2.pytest.log
PYTHONPATH=$B $PY -m pytest $TESTS -q -n 0 -p no:cacheprovider --timeout=300 --continue-on-collection-errors -rfE 2>&1 | grep -E "^(FAILED|ERROR)|passed|failed" | cut -c1-230 >> $OUT/sensitivity2.pytest.log
for f in $F; do git cat-file -e HEAD:$f 2>/dev/null && git restore --worktree -- $f || rm -f $f; done; echo "base dirty after: $(git status --short | wc -l)" >> $OUT/sensitivity2.pytest.log
