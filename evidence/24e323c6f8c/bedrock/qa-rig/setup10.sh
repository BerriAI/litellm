#!/bin/bash
# setup10.sh: rig Postgres + Jaeger containers (lit11969-qa10-*), one database per leg, the rig venv (rvenv: recorders,
# cells), a separate mitmproxy venv (mvenv), the mitm CA in $RIG/mitm (never ~/.mitmproxy), and a CA bundle of certifi's
# roots plus that CA for the proxies. Runs on the VM. Needs QA_PG_PASSWORD (the rig Postgres container's) in the env.
set -u
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
RIG=$HOME/rigs/lit11969-qa10
docker inspect lit11969-qa10-pg >/dev/null 2>&1 || docker run -d --name lit11969-qa10-pg -e POSTGRES_USER=qa -e POSTGRES_PASSWORD="${QA_PG_PASSWORD:?set QA_PG_PASSWORD}" -p 127.0.0.1:17580:5432 public.ecr.aws/docker/library/postgres:16 >/dev/null
docker inspect lit11969-qa10-jaeger >/dev/null 2>&1 || docker run -d --name lit11969-qa10-jaeger -e COLLECTOR_OTLP_ENABLED=true -e MEMORY_MAX_TRACES=20000 -p 127.0.0.1:17581:4318 -p 127.0.0.1:17582:16686 quay.io/jaegertracing/all-in-one:1.62.0 >/dev/null
for i in $(seq 1 60); do docker exec lit11969-qa10-pg pg_isready -U qa >/dev/null 2>&1 && break; sleep 1; done
for leg in b-env b-cfg b-unset a-env a-cfg a-unset; do
  db=qa10_${leg//-/_}
  docker exec lit11969-qa10-pg psql -U qa -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='$db'" | grep -q 1 || docker exec lit11969-qa10-pg psql -U qa -d postgres -qc "CREATE DATABASE $db"
done
docker exec lit11969-qa10-pg psql -U qa -d postgres -tAc "SELECT string_agg(datname, ' ') FROM pg_database WHERE datname LIKE 'qa10_%'"
if [ ! -x "$RIG/rvenv/bin/python" ]; then
  uv venv -q "$RIG/rvenv" --python 3.12 && uv pip install -q --python "$RIG/rvenv/bin/python" httpx uvicorn starlette certifi opentelemetry-proto protobuf
fi
"$RIG/rvenv/bin/python" -c "import httpx, uvicorn, starlette, certifi, opentelemetry.proto.collector.trace.v1.trace_service_pb2; print('rvenv ok')"
if [ ! -x "$RIG/mvenv/bin/mitmdump" ]; then
  uv venv -q "$RIG/mvenv" --python 3.12 && uv pip install -q --python "$RIG/mvenv/bin/python" mitmproxy
fi
"$RIG/mvenv/bin/mitmdump" --version | head -1
mkdir -p "$RIG/mitm"
if [ ! -f "$RIG/mitm/mitmproxy-ca-cert.pem" ]; then
  timeout 15 "$RIG/mvenv/bin/mitmdump" --listen-host 127.0.0.1 -p 17599 --set confdir="$RIG/mitm" -q > /dev/null 2>&1
fi
ls "$RIG/mitm"
cat "$("$RIG/rvenv/bin/python" -c 'import certifi; print(certifi.where())')" "$RIG/mitm/mitmproxy-ca-cert.pem" > "$RIG/ca-bundle.pem"
grep -c "BEGIN CERTIFICATE" "$RIG/ca-bundle.pem"
curl -s -o /dev/null -w "jaeger ui %{http_code}\n" http://127.0.0.1:17582/
ls -d "$HOME/.mitmproxy" 2>/dev/null && echo "WARNING: ~/.mitmproxy exists" || echo "no ~/.mitmproxy"
