#!/bin/bash
# s3_v2 and unset-mode phases: shadow cases on the V proxies (base, h3, head) and the U proxies (base, head), then the
# previous U chat cases on the U proxies.
cd $HOME/rigs/lit11195/stamp/qa4/rig || exit 1
PYC=$SCRATCH/qa3r/clientvenv/bin/python
pids=()
bash runlegs.sh a shadow.py 900 "v-base 25330 resp-nolog msg-nolog resp-plain" "v-head 25331 resp-nolog msg-nolog resp-plain" "v-h3 25332 resp-nolog msg-nolog resp-plain" &
pids+=($!)
bash runlegs.sh a shadow.py 900 "u-base 25340 resp-nolog msg-nolog resp-plain msg-stream-nolog" "u-head 25341 resp-nolog msg-nolog resp-plain msg-stream-nolog" &
pids+=($!)
wait "${pids[@]}"
pids=()
for n in "25340 u-base" "25341 u-head"; do
  read -r port name <<< "$n"
  QA_TAG=4 perl -e 'alarm 900; exec @ARGV' $PYC -I cases.py $name $port U > out/cases-$name-U.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
echo done
