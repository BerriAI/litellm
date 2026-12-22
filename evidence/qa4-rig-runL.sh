#!/bin/bash
# Legacy OTel phase: shadow matrix and shadow headlines on base, h3, head, then the previous L chat cases on base/head.
cd $HOME/rigs/lit11195/stamp/qa4/rig || exit 1
PYC=$SCRATCH/qa3r/clientvenv/bin/python
bash runlegs.sh a shadow.py 900 "l-base 25320" "l-head 25321" "l-h3 25322"
pids=()
for n in "25320 l-base" "25321 l-head" "25322 l-h3"; do
  read -r port name <<< "$n"
  ( perl -e 'alarm 300; exec @ARGV' bash shadowcurl.sh $port $name responses > out/shadowcurl-responses-$name.txt 2>&1; perl -e 'alarm 300; exec @ARGV' bash shadowcurl.sh $port $name messages > out/shadowcurl-messages-$name.txt 2>&1 ) &
  pids+=($!)
done
for n in "25320 l-base" "25321 l-head"; do
  read -r port name <<< "$n"
  QA_TAG=4 perl -e 'alarm 900; exec @ARGV' $PYC -I cases.py $name $port L > out/cases-$name-L.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
echo done
