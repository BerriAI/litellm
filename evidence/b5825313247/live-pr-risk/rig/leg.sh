#!/usr/bin/env bash
# leg.sh <variant> <workers> <scenario-set> <legname> [mode unset|set] [KEY=VAL ...]  (secrets come from the caller's env)
set -u
cd ~/rig-lpr93b || exit 1
variant=$1; workers=$2; set=$3; leg=$4; mode=${5:-set}; shift 5 || shift $#
out=~/rig-lpr93b/out/$leg
rm -rf $out; mkdir -p $out
rm -f logs/probe-$variant-a.jsonl logs/probe-$variant-b.jsonl
for s in a b; do bash proxy.sh start $s $variant $workers "$@" 2>&1 | tail -1 | tee -a $out/launch.txt; done
for s in a b; do
  port=$([ $s = a ] && echo 24720 || echo 24721)
  master=$(cat proxy-$s.pid)
  echo "side=$s master=$master workers=$(pgrep -P $master | wc -l) children=$(pgrep -P $master | tr '\n' ' ')" | tee -a $out/launch.txt
done
timeout 1500 ~/w/st93f/.venv/bin/python drive.py $leg $out $set > $out/drive.log 2>&1
echo "drive exit=$?" >> $out/launch.txt
sleep 12
python3 collect.py $out $variant > $out/collect.log 2>&1
python3 compare.py $out $mode > /dev/null 2>&1
for s in a b; do echo "side=$s boot-log server_span_metadata_keys lines: $(grep -c server_span_metadata_keys logs/proxy-$variant-$s.log)"; grep server_span_metadata_keys logs/proxy-$variant-$s.log | head -3 | cut -c1-300; done >> $out/launch.txt
echo LEG_DONE >> $out/launch.txt
