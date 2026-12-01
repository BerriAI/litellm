#!/bin/bash
# final candidates (#51788 + #55123 + #52809 + #53200 + resource/prompt refusal notes): tests, coverage, sensitivity on the release base and on the old tip, gates, import safety
R=~/task-scratch/mcp-backports; E=~/evidence/mcp-backports
leg(){ # name venv base_wt old_wt head_wt base_sha srcdir testdir gates_script
  local OUT=$E/$1 V=$R/venv/$2 B=$R/wt/$3 O=$R/wt/$4 H=$R/wt/$5 BASE=$6 SD=$7 TD=$8 G=$9
  local PRODS="$SD/db.py $SD/discoverable_endpoints.py $SD/gateway_dcr_flow.py $SD/mcp_server_manager.py $SD/oauth_utils.py $SD/outbound_credentials/authz_code_refresher.py $SD/outbound_credentials/oauth_token_store.py $SD/outbound_credentials/per_user_oauth_store.py"
  local OC="$TD/outbound_credentials/test_authz_code_refresher.py $TD/outbound_credentials/test_oauth_token_store.py $TD/outbound_credentials/test_per_user_oauth_store.py"
  local TESTS="$TD/test_db_credentials.py $TD/test_discoverable_endpoints.py $TD/test_gateway_dcr_flow.py $TD/test_mcp_server_manager.py $OC"
  mkdir -p $OUT; PY=$V/bin/python; unset DATABASE_URL
  printf '[run]\nbranch = True\nrelative_files = True\ninclude = %s\n' "$(echo $PRODS | tr ' ' ',')" > $OUT/coveragerc
  run(){ local label=$1 dir=$2; shift 2
    ( cd $dir; export PYTHONPATH=$dir; git rev-parse HEAD > $OUT/$label.sha
      echo "\$ cd <$label checkout> && $*" > $OUT/$label.pytest.log
      "$@" 2>&1 | tail -n 120 >> $OUT/$label.pytest.log; echo "EXIT ${PIPESTATUS[0]}" >> $OUT/$label.pytest.log ); }
  overlay(){ local label=$1 dir=$2 from=$3 HS=$(git -C $H rev-parse HEAD)
    ( cd $dir; git diff --name-only $from $HS -- $TD > $OUT/${label}_overlaid_files.txt; git restore --source=$HS --worktree -- $(cat $OUT/${label}_overlaid_files.txt) )
    run $label $dir $PY -m pytest $TESTS -q -n 0 -p no:cacheprovider --timeout=300 -rf
    ( cd $dir; for f in $(cat $OUT/${label}_overlaid_files.txt); do git cat-file -e HEAD:$f 2>/dev/null && git restore --worktree -- $f || rm -f $f; done; git status --short | wc -l > $OUT/${label}_dirty_after.txt ); }
  COVERAGE_FILE=$OUT/head.coverage run head $H $PY -m coverage run --rcfile=$OUT/coveragerc -m pytest $TESTS -q -n 0 -p no:cacheprovider --timeout=300
  ( cd $H; export COVERAGE_FILE=$OUT/head.coverage
    $PY -m coverage json --rcfile=$OUT/coveragerc -o $OUT/head.json >/dev/null 2>&1
    $PY -m coverage report --rcfile=$OUT/coveragerc > $OUT/head.report.txt 2>&1
    $PY $E/scripts/changed_line_cov.py $H $BASE $OUT/head.json $PRODS > $OUT/changed_line_cov_vs_base.txt 2>&1
    $PY $E/scripts/changed_line_cov.py $H $(git -C $O rev-parse HEAD) $OUT/head.json $PRODS > $OUT/changed_line_cov_vs_old_tip.txt 2>&1 )
  run base_outbound $B $PY -m pytest $OC -q -n 0 -p no:cacheprovider --timeout=300
  overlay sens_old_tip $O $(git -C $O rev-parse HEAD)
  overlay sens_base $B $BASE
  echo DONE > $OUT/tests.done
  $E/scripts/$G $H $V $BASE $OUT/gates "$PRODS"
  ( cd $H; (env -u DATABASE_URL PYTHONPATH=$H $PY -c "import litellm; from litellm import *; print('[from litellm import *] OK! no issues!')"; echo "EXIT $?") > $OUT/gates/gate_import_safety.log 2>&1
    echo "import_safety $(tail -1 $OUT/gates/gate_import_safety.log)" >> $OUT/gates/gates.summary; git status --short | wc -l > $OUT/gates/gates_dirty_after.txt )
  rm -rf $H/.venv-typecheck; echo LEGDONE >> $OUT/gates/gates.summary
}
leg case6/lts lts lts_base lts_old lts_oauth 3961ecf4edb94aebe06069afb3422c1d922ce155 litellm/proxy/_experimental/mcp_server tests/unit/proxy/_experimental/mcp_server gates_lts.sh
leg case6/stable stable stable_base stable_old stable_oauth 5da7b2353e560e137bfff716fa7247692fed7883 litellm/proxy/mcp_server tests/unit/proxy/mcp_server gates_stable.sh
rm -rf $R/cargo/gates; echo FINALDONE
