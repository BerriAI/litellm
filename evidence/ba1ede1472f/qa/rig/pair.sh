#!/bin/bash
# usage: pair.sh <base leg> <base port> <head leg> <head port> <flag source> <callbacks> <missing_session_id> <cases> [v1] [keep]
# Boots the base and head proxies for one mode at once, drives both concurrently, collects, then stops them (unless keep).
# Secrets arrive exported on stdin; nothing is written to disk.
BL=$1; BP=$2; HL=$3; HP=$4; SRC=$5; CBS=$6; MISS=$7; CASES=$8; V1=${9:-}; KEEP=${10:-}
R=~/rig-qa87
bash $R/start_proxy.sh $BL base $BP $SRC "$CBS" "$MISS" "" "$V1" > $R/logs/start-$BL.out 2>&1 &
bash $R/start_proxy.sh $HL head $HP $SRC "$CBS" "$MISS" "" "$V1" > $R/logs/start-$HL.out 2>&1 &
wait
head -n 3 $R/logs/start-$BL.out $R/logs/start-$HL.out
grep -q " up pid=" $R/logs/start-$BL.out && grep -q " up pid=" $R/logs/start-$HL.out || { echo "BOOT FAILED"; bash $R/stop_proxy.sh $BL $HL; exit 1; }
sleep 15
bash $R/run_leg.sh $BL $BP base $BL "$CASES" 60 > $R/logs/leg-$BL.out 2>&1 &
bash $R/run_leg.sh $HL $HP head $HL "$CASES" 60 > $R/logs/leg-$HL.out 2>&1 &
wait
cat $R/logs/leg-$BL.out $R/logs/leg-$HL.out
echo "-- non-2xx or retried in drive logs:"; grep -h -v -E ": \[\(.*(200|101), None\)\]" $R/logs/drive-$BL.log $R/logs/drive-$HL.log
python3 $R/deaths.py $R/logs/$BL.log $R/logs/$HL.log
[ -n "$KEEP" ] || bash $R/stop_proxy.sh $BL $HL
