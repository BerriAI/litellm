#!/bin/bash
# usage: supp_cov.sh <line> <venv> <db> <module> <base_sha> <srcdir>
# Supplement, separately labelled: the database barrier scenarios run under branch coverage against the same production files,
# then reported alone and combined with the unit-test data. Unit-test data file is left untouched.
R=$HOME/task-scratch/mcp-backports; E=$HOME/evidence/mcp-backports; OUT=$E/case6/$1; H=$R/wt/${1}_oauth; PY=$R/venv/$2/bin/python; SD=$6
PRODS="$SD/db.py $SD/discoverable_endpoints.py $SD/gateway_dcr_flow.py $SD/mcp_server_manager.py $SD/oauth_utils.py $SD/outbound_credentials/authz_code_refresher.py $SD/outbound_credentials/oauth_token_store.py $SD/outbound_credentials/per_user_oauth_store.py"
set -a; . $R/rig/oauth/gw.env; set +a; export DATABASE_URL=${DATABASE_URL/DBNAME/$3} PYTHONPATH="$H:$H/enterprise"; cd $H
git rev-parse HEAD > $OUT/supp.sha; rm -f $OUT/supp.coverage* $OUT/combined.coverage
for s in review_boundary_checks review_legacy_grant_checks; do
  COVERAGE_FILE=$OUT/supp.coverage timeout 280 $PY -m coverage run -a --rcfile=$OUT/coveragerc $E/scripts/$s.py $4 2>&1 | grep -E "^(source_sha|==|[A-H][0-9]? |cleanup|Traceback|[A-Za-z.]+Error)" | cut -c1-330 > $OUT/supp_$s.txt
done
COVERAGE_FILE=$OUT/supp.coverage $PY -m coverage json --rcfile=$OUT/coveragerc -o $OUT/supp.json >/dev/null 2>&1
cp $OUT/head.coverage $OUT/combined_in1.coverage; cp $OUT/supp.coverage $OUT/combined_in2.coverage
COVERAGE_FILE=$OUT/combined.coverage $PY -m coverage combine --rcfile=$OUT/coveragerc $OUT/combined_in1.coverage $OUT/combined_in2.coverage >/dev/null 2>&1
COVERAGE_FILE=$OUT/combined.coverage $PY -m coverage json --rcfile=$OUT/coveragerc -o $OUT/combined.json >/dev/null 2>&1
$PY $E/scripts/changed_line_cov.py $H $5 $OUT/supp.json $PRODS > $OUT/changed_line_cov_supp_only.txt 2>&1
$PY $E/scripts/changed_line_cov.py $H $5 $OUT/combined.json $PRODS > $OUT/changed_line_cov_unit_plus_supp.txt 2>&1
git status --short | wc -l > $OUT/supp_dirty_after.txt; echo SUPPDONE >> $OUT/supp_review_legacy_grant_checks.txt
