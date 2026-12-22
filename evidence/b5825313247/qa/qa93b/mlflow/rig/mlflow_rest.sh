#!/usr/bin/env bash
# mlflow_rest.sh MLFLOW_PORT TRACE_ID... -- read each trace's server span through MLflow's REST trace API
M=http://127.0.0.1:$1; shift
run() { printf '$ %s\n' "$1"; eval "$1"; }
J='.spans[] | select(.kind=="SPAN_KIND_SERVER") | {name, status: .status.code, attributes: (.attributes | with_entries(select(.key|startswith("litellm.metadata.spend_logs_metadata."))))}'
for TID in "$@"; do
  run "curl -s '$M/api/3.0/mlflow/traces/$TID' | jq -c '.trace.trace_info | {trace_id, state, experiment: .trace_location.mlflow_experiment.experiment_id}'"
  run "curl -s '$M/ajax-api/3.0/mlflow/get-trace-artifact?request_id=$TID' | jq -c '$J'"
done
