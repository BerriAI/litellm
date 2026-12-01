#!/bin/bash
# test-only heads (production identical to case6 tips): the two new tests alone, head tests + coverage, changed-line coverage
# (unit only, and unit + the case6 barrier supplement, valid because production files are byte-identical), gates, import safety
R=~/task-scratch/mcp-backports; E=~/evidence/mcp-backports
leg(){ # name venv head_wt base_sha srcdir testdir gates_script prev_sha
  local OUT=$E/$1 V=$R/venv/$2 H=$R/wt/$3 BASE=$4 SD=$5 TD=$6 G=$7 PREV=$8 C6=$E/${1/case7/case6}
  local PRODS="$SD/db.py $SD/discoverable_endpoints.py $SD/gateway_dcr_flow.py $SD/mcp_server_manager.py $SD/oauth_utils.py $SD/outbound_credentials/authz_code_refresher.py $SD/outbound_credentials/oauth_token_store.py $SD/outbound_credentials/per_user_oauth_store.py"
  local OC="$TD/outbound_credentials/test_authz_code_refresher.py $TD/outbound_credentials/test_oauth_token_store.py $TD/outbound_credentials/test_per_user_oauth_store.py"
  local TESTS="$TD/test_db_credentials.py $TD/test_discoverable_endpoints.py $TD/test_gateway_dcr_flow.py $TD/test_mcp_server_manager.py $OC"
  mkdir -p $OUT; PY=$V/bin/python; unset DATABASE_URL; cp $C6/coveragerc $OUT/coveragerc
  cd $H; export PYTHONPATH=$H; git rev-parse HEAD > $OUT/head.sha
  { echo "production diff vs $PREV (lines): $(git diff $PREV HEAD -- litellm enterprise | wc -l)"; git diff --stat $PREV HEAD; } > $OUT/production_identity.txt
  NEW=$(git diff -U0 $PREV HEAD -- $TD | grep -oE "^\+(async )?def test_[a-z0-9_]+" | sed -E 's/.*def //' | paste -sd'|' | sed 's/|/ or /g')
  { echo "\$ pytest -k \"$NEW\""; $PY -m pytest $TD/test_db_credentials.py $TD/test_discoverable_endpoints.py $TD/outbound_credentials/test_authz_code_refresher.py -q -n 0 -p no:cacheprovider --timeout=300 -k "$NEW" -rA 2>&1 | grep -E "^(PASSED|FAILED|ERROR)|passed|failed" | cut -c1-220; } > $OUT/new_tests.txt
  { echo "\$ coverage run -m pytest <7 mapped files> -q -n 0"; COVERAGE_FILE=$OUT/head.coverage $PY -m coverage run --rcfile=$OUT/coveragerc -m pytest $TESTS -q -n 0 -p no:cacheprovider --timeout=300 2>&1 | tail -n 40; echo "EXIT ${PIPESTATUS[0]}"; } > $OUT/head.pytest.log
  export COVERAGE_FILE=$OUT/head.coverage
  $PY -m coverage json --rcfile=$OUT/coveragerc -o $OUT/head.json >/dev/null 2>&1
  $PY -m coverage report --rcfile=$OUT/coveragerc > $OUT/head.report.txt 2>&1
  $PY $E/scripts/changed_line_cov.py $H $BASE $OUT/head.json $PRODS > $OUT/changed_line_cov_vs_base.txt 2>&1
  cp $OUT/head.coverage $OUT/c1.coverage; cp $C6/supp.coverage $OUT/c2.coverage
  COVERAGE_FILE=$OUT/combined.coverage $PY -m coverage combine --rcfile=$OUT/coveragerc $OUT/c1.coverage $OUT/c2.coverage >/dev/null 2>&1
  COVERAGE_FILE=$OUT/combined.coverage $PY -m coverage json --rcfile=$OUT/coveragerc -o $OUT/combined.json >/dev/null 2>&1
  $PY $E/scripts/changed_line_cov.py $H $BASE $OUT/combined.json $PRODS > $OUT/changed_line_cov_unit_plus_supp.txt 2>&1
  unset COVERAGE_FILE; echo DONE > $OUT/tests.done
  $E/scripts/$G $H $V $BASE $OUT/gates "$PRODS"
  ( cd $H; (env -u DATABASE_URL PYTHONPATH=$H $PY -c "import litellm; from litellm import *; print('[from litellm import *] OK! no issues!')"; echo "EXIT $?") > $OUT/gates/gate_import_safety.log 2>&1
    echo "import_safety $(tail -1 $OUT/gates/gate_import_safety.log)" >> $OUT/gates/gates.summary; git status --short | wc -l > $OUT/gates/gates_dirty_after.txt )
  rm -rf $H/.venv-typecheck; echo LEGDONE >> $OUT/gates/gates.summary
}
leg case7/lts lts lts_old 3961ecf4edb94aebe06069afb3422c1d922ce155 litellm/proxy/_experimental/mcp_server tests/unit/proxy/_experimental/mcp_server gates_lts.sh f8f59c609dc16d8a2ee584d7c9011f7ddd4bf443
leg case7/stable stable stable_old 5da7b2353e560e137bfff716fa7247692fed7883 litellm/proxy/mcp_server tests/unit/proxy/mcp_server gates_stable.sh 045a2617f4743c7422bf1e4bbe71c160535b29a5
rm -rf $R/cargo/gates; echo FINAL7DONE
