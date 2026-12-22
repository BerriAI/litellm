#!/bin/bash
# Boot several proxies at once: bootmany.sh "name leg port redis db [workers]" ...
cd /Users/yucheng/rigs/lit11195/stamp/qa5/rig || exit 1
PY=/Users/yucheng/wt/lit11195/.venv/bin/python
for spec in "$@"; do
  read -r name rest <<< "$spec"
  perl -e 'alarm 600; exec @ARGV' $PY -I boot.py $spec > boot-$name.log 2>&1 &
done
wait
for spec in "$@"; do read -r name rest <<< "$spec"; grep -v WARNING boot-$name.log; done
