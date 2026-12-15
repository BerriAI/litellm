#!/bin/bash
timeout() { perl -e '$t = shift @ARGV; alarm $t; exec @ARGV or die' "$@"; }
# usage: ocr_repros.sh <port> <label> <out>   The OCR repro requests on one leg's redact-mode OCR proxy, in order: six that
# succeed, then three the upstream fails with a 400.
PORT=$1; LABEL=$2; OUT=$3; : > $OUT
for spec in "native url nolog" "default url nolog" "native datauri nolog" "default datauri nolog" "default url plain" "default url header" "default failurl nolog" "default failurl plain" "default failurl header"; do
  echo "######## $spec" >> $OUT
  timeout 120 bash $HOME/rigs/lit11195/qa/r7/mac/q-ocr_repro.sh $PORT $LABEL $spec >> $OUT 2>&1
done
echo "######## done" >> $OUT
