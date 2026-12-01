#!/bin/bash
# usage: run_tests.sh <venv> <base_wt> <head_wt> <out_dir> <prod_file[,prod_file2]> <test_file> [extra_test_file ...]
# 1) base mapped tests  2) head mapped tests with branch coverage limited to prod files
# 3) regression sensitivity: head's first test file copied (untracked) into the base worktree and run against base source
V=$1; BASE=$2; HEAD=$3; OUT=$4; PROD=$5; shift 5; T1=$1; TESTS="$*"
mkdir -p $OUT; PY=$V/bin/python
unset DATABASE_URL
printf '[run]\nbranch = True\nrelative_files = True\ninclude = %s\n' "$PROD" > $OUT/coveragerc
run(){ # label dir extra-args...
  local label=$1 dir=$2; shift 2
  ( cd $dir; export PYTHONPATH=$dir; git rev-parse HEAD > $OUT/$label.sha
    echo "\$ cd <$label checkout> && $*" > $OUT/$label.pytest.log
    "$@" 2>&1 | tail -n 60 >> $OUT/$label.pytest.log; echo "EXIT ${PIPESTATUS[0]}" >> $OUT/$label.pytest.log )
}
run base $BASE $PY -m pytest $TESTS -q -n 0 -p no:cacheprovider --timeout=300
COVERAGE_FILE=$OUT/head.coverage run head $HEAD $PY -m coverage run --rcfile=$OUT/coveragerc -m pytest $TESTS -q -n 0 -p no:cacheprovider --timeout=300
( cd $HEAD; export COVERAGE_FILE=$OUT/head.coverage
  $PY -m coverage xml --rcfile=$OUT/coveragerc -o $OUT/head.xml >/dev/null 2>&1
  $PY -m coverage json --rcfile=$OUT/coveragerc -o $OUT/head.json >/dev/null 2>&1
  $PY -m coverage report --rcfile=$OUT/coveragerc > $OUT/head.report.txt 2>&1 )
COPY=$(dirname $T1)/test_headcopy_$(basename $T1 | sed 's/^test_//')
( cd $HEAD && git show HEAD:$T1 ) > $BASE/$COPY
run sensitivity $BASE $PY -m pytest $COPY -q -n 0 -p no:cacheprovider --timeout=300 -rf
rm -f $BASE/$COPY; ( cd $BASE; git status --short | wc -l > $OUT/base_dirty_after.txt )
echo DONE > $OUT/tests.done
