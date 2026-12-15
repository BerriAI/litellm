#!/bin/bash
timeout() { perl -e '$t = shift @ARGV; alarm $t; exec @ARGV or die' "$@"; }
# usage: gem_repros.sh <port> <label> <out>   The Gemini-format repro requests on one leg's redact-mode proxy, in order: three that succeed, then three that Google rejects (invalid key).
PORT=$1; LABEL=$2; OUT=$3; : > $OUT
for spec in "gem-flash nolog" "gem-flash plain" "gem-flash header" "gem-badkey-nolog nolog" "gem-badkey-plain plain" "gem-badkey-header header"; do
  echo "######## $spec" >> $OUT
  timeout 120 bash $HOME/rigs/lit11195/qa/r7/mac/q-gem_repro.sh $PORT $LABEL $spec >> $OUT 2>&1
done
echo "######## done" >> $OUT
