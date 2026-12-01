#!/usr/bin/env bash
# usage: register.sh <gateway-base> <rig-dir> <tag>   (once per database, with the master key; the #55121 registration block)
G=$1; R=$2; TAG=$3; MK=$(cat $R/master_key)
post(){ curl -s "$G$1" -H "Authorization: Bearer $MK" -H 'content-type: application/json' -d "$2"; }
PUB=$(post /v1/mcp/server '{"server_name":"syn_pub","alias":"syn_pub","url":"http://127.0.0.1:4195/pub/mcp","transport":"http","auth_type":"none","available_on_public_internet":true}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["server_id"])')
INT=$(post /v1/mcp/server '{"server_name":"syn_int","alias":"syn_int","url":"http://127.0.0.1:4195/int/mcp","transport":"http","auth_type":"none","available_on_public_internet":false}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["server_id"])')
umask 077
for who in caller other-caller; do
  post /key/generate "{\"key_alias\":\"mcpbp-$TAG-$who\",\"object_permission\":{\"mcp_servers\":[\"$PUB\",\"$INT\"]}}" | python3 -c 'import sys,json;print(json.load(sys.stdin)["key"])' > $R/${TAG}_${who}_key
done
echo "servers registered: pub=${PUB:+yes} int=${INT:+yes}; keys: $(ls $R | grep -c "^${TAG}_.*_key$")"
