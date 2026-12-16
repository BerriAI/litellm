#!/bin/bash
# setup9.sh: rig Postgres + Jaeger containers (lit11969-qa9-*), one database per leg, and the rig venv. Runs on the VM.
set -u
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
RIG=$HOME/rigs/lit11969-qa9
docker inspect lit11969-qa9-pg >/dev/null 2>&1 || docker run -d --name lit11969-qa9-pg -e POSTGRES_USER=qa -e POSTGRES_PASSWORD="${QA_PG_PASSWORD:?set QA_PG_PASSWORD}" -p 127.0.0.1:17380:5432 public.ecr.aws/docker/library/postgres:16 >/dev/null
docker inspect lit11969-qa9-jaeger >/dev/null 2>&1 || docker run -d --name lit11969-qa9-jaeger -e COLLECTOR_OTLP_ENABLED=true -e MEMORY_MAX_TRACES=20000 -p 127.0.0.1:17381:4318 -p 127.0.0.1:17382:16686 quay.io/jaegertracing/all-in-one:1.62.0 >/dev/null
for i in $(seq 1 60); do docker exec lit11969-qa9-pg pg_isready -U qa >/dev/null 2>&1 && break; sleep 1; done
for leg in b-env b-cfg b-unset a-env a-cfg a-unset; do
  db=qa9_${leg//-/_}
  docker exec lit11969-qa9-pg psql -U qa -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='$db'" | grep -q 1 || docker exec lit11969-qa9-pg psql -U qa -d postgres -qc "CREATE DATABASE $db" 
done
docker exec lit11969-qa9-pg psql -U qa -d postgres -tAc "SELECT string_agg(datname, ' ') FROM pg_database WHERE datname LIKE 'qa9_%'"
if [ ! -x "$RIG/rvenv/bin/python" ]; then
  uv venv -q "$RIG/rvenv" --python 3.12 && uv pip install -q --python "$RIG/rvenv/bin/python" "mcp==2.3.0" httpx uvicorn starlette
fi
"$RIG/rvenv/bin/python" -c "import mcp.server.mcpserver, httpx, uvicorn, starlette; print('rvenv ok')"
curl -s -o /dev/null -w "jaeger ui %{http_code}\n" http://127.0.0.1:17382/
