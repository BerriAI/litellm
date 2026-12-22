#!/usr/bin/env bash
set -u
R=~/rig-qa93b
for mode in set unset; do
  bash $R/boot.sh base $mode 24630 a & bash $R/boot.sh head $mode 24640 a & wait
  bash $R/native.sh base 24630 $mode > $R/native-base-$mode.log 2>&1 & bash $R/native.sh head 24640 $mode > $R/native-head-$mode.log 2>&1 & wait
  bash $R/stop.sh base $mode a; bash $R/stop.sh head $mode a
done
echo mini2-done
