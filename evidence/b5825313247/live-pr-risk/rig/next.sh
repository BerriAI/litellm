#!/usr/bin/env bash
# next.sh: served_output_texts repeat cells, extra cells (set and unset), merged-tree leg
cd ~/rig-lpr93b || exit 1
PY=~/w/st93f/.venv/bin/python
for v in noguard noguard-unset; do
  rm -f logs/probe-$v-a.jsonl logs/probe-$v-b.jsonl
  for s in a b; do bash proxy.sh start $s $v 4 2>&1 | tail -1; done
  timeout 900 $PY repeat.py $v 20 stream
  timeout 900 $PY repeat.py $v 10 sync
done
for s in a b; do docker exec lpr93b-pg-$s psql -U llmproxy -d litellm -At -c "delete from \"LiteLLM_SpendLogs\" where request_id='None'"; done
bash leg.sh set 4 extra L6-extra-set set > logs/leg-L6s.out 2>&1; echo "L6-extra-set done"
for s in a b; do docker exec lpr93b-pg-$s psql -U llmproxy -d litellm -At -c "delete from \"LiteLLM_SpendLogs\" where request_id='None'"; done
bash leg.sh unset 4 extra L6-extra-unset unset > logs/leg-L6u.out 2>&1; echo "L6-extra-unset done"
PGPW=$(cat pgpw)
docker run -d --name lpr93b-pg-m -p 127.0.0.1:24742:5432 -e POSTGRES_DB=litellm -e POSTGRES_USER=llmproxy -e POSTGRES_PASSWORD=$PGPW postgres:16 >/dev/null
sleep 6
(cd $HOME/w/lpr93b-merge-d38eba2e && PATH=$PWD/.venv/bin:$PATH DATABASE_URL="postgresql://llmproxy:$PGPW@127.0.0.1:24742/litellm" timeout 300 .venv/bin/prisma db push --schema litellm/proxy/schema.prisma --skip-generate --accept-data-loss > ~/rig-lpr93b/logs/dbpush-m.log 2>&1; echo "dbpush merged exit=$?")
RIG_TREE_a=$HOME/w/st93f RIG_TREE_b=$HOME/w/lpr93b-merge-d38eba2e RIG_PGPORT_b=24742 RIG_PG_b=lpr93b-pg-m bash leg.sh set 4 main L7-merged-set set > logs/leg-L7.out 2>&1; echo "L7-merged-set done"
echo NEXT_DONE
