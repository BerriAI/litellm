#!/bin/bash
# usage: q-runmac.sh <label> <port> [with_extra]   On one Mac QA proxy: fg_cases (and extra_cases), then the OCR and Gemini
# repros, each under a time limit, output to the proxy's own dir.
R=$HOME/rigs/lit11195/qa/r7/mac; L=$1; P=$2; D=$R/q-$L
if [ "${3:-}" = with_extra ]; then bash $R/q-run.sh $L $P fg_cases extra_cases; else bash $R/q-run.sh $L $P fg_cases; fi
perl -e 'alarm 1500; exec @ARGV' bash $R/q-ocr_repros.sh $P $L $D/ocr_repro.out; echo "##### ocr_repros exit=$? $(date -u +%T)"
perl -e 'alarm 900; exec @ARGV' bash $R/q-gem_repros.sh $P $L $D/gem_repro.out; echo "##### gem_repros exit=$? $(date -u +%T)"
