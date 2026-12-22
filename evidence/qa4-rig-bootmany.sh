#!/bin/bash
# Boot several proxies at once: bootmany.sh "name leg mode port redis db" ...
cd $HOME/rigs/lit11195/stamp/qa4/rig || exit 1
for spec in "$@"; do
  read -r name rest <<< "$spec"
  python3 boot.py $spec > boot-$name.log 2>&1 &
done
wait
for spec in "$@"; do read -r name rest <<< "$spec"; grep -v WARNING boot-$name.log; done
