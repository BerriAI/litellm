#!/bin/bash
# Boot one phase of proxies after flushing the legs' Redis, so no two running proxies share a Redis or a database.
# Usage: phase.sh <mode L|V|U> <leg>... (legs: base head h3). Ports: L 2532x, V 2533x, U 2534x (x = 0 base, 1 head, 2 h3).
cd $HOME/rigs/lit11195/stamp/qa4/rig || exit 1
mode=$1; shift
case $mode in L) m=l; p=2532;; V) m=v; p=2533;; U) m=u; p=2534;; *) echo "bad mode"; exit 2;; esac
specs=()
for leg in "$@"; do
  case $leg in
    base) port=${p}0; redis=25201; rc=qa4x58679-redis-base;;
    head) port=${p}1; redis=25202; rc=qa4x58679-redis-head;;
    h3)   port=${p}2; redis=25208; rc=qa4x58679-redis-h3;;
  esac
  if [ "$mode" = U ]; then
    case $leg in base) redis=25211; rc=qa4x58679-redis-u-base;; head) redis=25212; rc=qa4x58679-redis-u-head;; esac
  fi
  docker exec $rc redis-cli FLUSHALL >/dev/null
  specs+=("$m-$leg $leg $mode $port $redis ${leg}_$m")
done
bash bootmany.sh "${specs[@]}" 2>&1 | grep -E "ready on|exited|not ready|INCOMPLETE|litellm.__file__"
