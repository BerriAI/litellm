# Commands and output for the other table rows

Before is `aeea6131f80dd918cbcd5730df002fb77efc5221`, after is `e5be1731c8f5fc9afcd267c712d1b30ce40b9527`, same rig as above. `$UK` is the organization admin's key and `$KEY` a key on the team. `members` and `teamorg` read what an admin sees

```
members(){ curl -s "$B/organization/info?organization_id=$1" -H "$H" | jq -r '"org members: " + ([.members[]?.user_id] | sort | tostring)'; }
teamorg(){ curl -s "$B/team/info?team_id=$1" -H "$H" | jq -r '"team: org=\(.team_info.organization_id) models=\(.team_info.models) tpm_limit=\(.team_info.tpm_limit)"'; }
```

#### SCIM burst, 200 groups, 40 at a time

```
$ seq 200 | xargs -P 40 -I{} curl -s -o /dev/null -m 60 -w "%{http_code}\n" -X POST $B/scim/v2/Groups -H "$H" -H "$J" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"burst-{}","displayName":"Burst {}"}' | sort | uniq -c
before:
   200 400
after:
   200 201
```

#### Move a No Default Models team and set its models in the same call

```
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m2","organization_id":"o-m2","models":["allowed-model"]}'
before:
  {"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
  HTTP 403
  $ members o-m2
  org members: []
  $ teamorg t-m2
  team: org=null models=["no-default-models"] tpm_limit=null
after:
  {"team_id":"t-m2","data":{...,"organization_id":"o-m2",...,"models":["allowed-model"],...}}
  HTTP 200
  $ members o-m2
  org members: ["u-m2"]
  $ teamorg t-m2
  team: org=o-m2 models=["allowed-model"] tpm_limit=null

$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m3","organization_id":"o-m3","models":["forbidden-model"]}'
before:
  {"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
  HTTP 403
  $ members o-m3
  org members: []
  $ teamorg t-m3
  team: org=null models=["no-default-models"] tpm_limit=null
after:
  {"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-m3\"}",...,"code":"400"}}
  HTTP 400
  $ members o-m3
  org members: []
  $ teamorg t-m3
  team: org=null models=["no-default-models"] tpm_limit=null
```

#### Move an `allowed-model` team

```
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m5","organization_id":"o-m5"}'
{"team_id":"t-m5","data":{...,"organization_id":"o-m5",...,"models":["allowed-model"],...}}
HTTP 200
$ members o-m5
org members: ["u-m5"]
$ teamorg t-m5
team: org=o-m5 models=["allowed-model"] tpm_limit=null
(same output before and after)
```

#### Move refused for budget, TPM limit, RPM limit or logging metadata

```
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m7","organization_id":"o-m7","max_budget":50}'
before:
  {"error":{"message":"{'error': \"Team max_budget (50.0) exceeds organization's max_budget (10.0). Organization: o-m7\"}",...,"code":"400"}}
  HTTP 400
  $ members o-m7
  org members: ["u-m7"]
after:
  {"error":{"message":"{'error': \"Team max_budget (50.0) exceeds organization's max_budget (10.0). Organization: o-m7\"}",...,"code":"400"}}
  HTTP 400
  $ members o-m7
  org members: []

$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m11","organization_id":"o-m11","tpm_limit":5000}'
before:
  {"error":{"message":"{'error': \"Team tpm_limit (5000) exceeds organization's tpm_limit (100). Organization: o-m11\"}",...,"code":"400"}}
  HTTP 400
  $ members o-m11
  org members: ["u-m11"]
after:
  {"error":{"message":"{'error': \"Team tpm_limit (5000) exceeds organization's tpm_limit (100). Organization: o-m11\"}",...,"code":"400"}}
  HTTP 400
  $ members o-m11
  org members: []

$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m12","organization_id":"o-m12","rpm_limit":5000}'
before:
  {"error":{"message":"{'error': \"Team rpm_limit (5000) exceeds organization's rpm_limit (100). Organization: o-m12\"}",...,"code":"400"}}
  HTTP 400
  $ members o-m12
  org members: ["u-m12"]
after:
  {"error":{"message":"{'error': \"Team rpm_limit (5000) exceeds organization's rpm_limit (100). Organization: o-m12\"}",...,"code":"400"}}
  HTTP 400
  $ members o-m12
  org members: []

$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m8","organization_id":"o-m8","metadata":{"logging":"not-a-list"}}'
before:
  {"error":{"message":"{'error': 'metadata.logging must be a list of objects or a JSON string encoding a list of objects'}",...,"code":"400"}}
  HTTP 400
  $ members o-m8
  org members: ["u-m8"]
after:
  {"error":{"message":"{'error': 'metadata.logging must be a list of objects or a JSON string encoding a list of objects'}",...,"code":"400"}}
  HTTP 400
  $ members o-m8
  org members: []
```

#### Move whose database write fails

A NUL byte in `team_alias` makes Postgres refuse the write

```
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-w1","organization_id":"o-w1","team_alias":"a\u0000b"}'
before:
  {"error":{"message":"Error occurred during query execution:\nConnectorError(ConnectorError { user_facing_error: None, kind: QueryError(PostgresError { code: \"22021\", message: \"invalid byte sequence for encoding \\\"UTF8\\\": 0x00\", severity: \"ERROR\", detail: None, column: None, hint: None }), transient: false })",...,"code":"500"}}
  HTTP 500
  $ members o-w1
  org members: ["u-w1"]
  $ teamorg t-w1
  team: org=org-r models=["allowed-model"] tpm_limit=null
after:
  {"error":{"message":"Error occurred during query execution:\nConnectorError(ConnectorError { user_facing_error: None, kind: QueryError(PostgresError { code: \"22021\", message: \"invalid byte sequence for encoding \\\"UTF8\\\": 0x00\", severity: \"ERROR\", detail: None, column: None, hint: None }), transient: false })",...,"code":"500"}}
  HTTP 500
  $ members o-w1
  org members: []
  $ teamorg t-w1
  team: org=org-r models=["allowed-model"] tpm_limit=null
```

#### Move whose access-group sync fails after the write

A second database session locks the access group's row for about 20 seconds, so the sync runs out of time after the team is already stored. The same request is sent again once the row is free

```
before, `allowed-model` team
another database session holds the access group's row
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-s1\",\"organization_id\":\"o-s1\",\"access_group_ids\":[\"$GID\"]}"
{"error":{"message":"Transaction already closed: A query cannot be executed on an expired transaction. The timeout for this transaction was 5000 ms, however 18025 ms passed since the start of the transaction. Consider increasing the interactive transaction timeout or doing less work in the transaction.",...,"code":"500"}}
HTTP 500
took 18 s
$ members o-s1
org members: ["u-s1"]
$ teamorg t-s1
team: org=o-s1 models=["allowed-model"] tpm_limit=null
the row is free again
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-s1\",\"organization_id\":\"o-s1\",\"access_group_ids\":[\"$GID\"]}"
{"team_id":"t-s1","data":{...,"organization_id":"o-s1",...,"models":["allowed-model"],...}}
HTTP 200
$ members o-s1
org members: ["u-s1"]
$ teamorg t-s1
team: org=o-s1 models=["allowed-model"] tpm_limit=null

after, `allowed-model` team
another database session holds the access group's row
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-s1\",\"organization_id\":\"o-s1\",\"access_group_ids\":[\"$GID\"]}"
{"error":{"message":"Transaction already closed: A query cannot be executed on an expired transaction. The timeout for this transaction was 5000 ms, however 17989 ms passed since the start of the transaction. Consider increasing the interactive transaction timeout or doing less work in the transaction.",...,"code":"500"}}
HTTP 500
took 18 s
$ members o-s1
org members: ["u-s1"]
$ teamorg t-s1
team: org=o-s1 models=["allowed-model"] tpm_limit=null
the row is free again
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-s1\",\"organization_id\":\"o-s1\",\"access_group_ids\":[\"$GID\"]}"
{"team_id":"t-s1","data":{...,"organization_id":"o-s1",...,"models":["allowed-model"],...}}
HTTP 200
$ members o-s1
org members: ["u-s1"]
$ teamorg t-s1
team: org=o-s1 models=["allowed-model"] tpm_limit=null

before, No Default Models team
another database session holds the access group's row
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-s2\",\"organization_id\":\"o-s2\",\"access_group_ids\":[\"$GID\"]}"
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
HTTP 403
took 0 s
$ members o-s2
org members: []
$ teamorg t-s2
team: org=null models=["no-default-models"] tpm_limit=null
the row is free again
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-s2\",\"organization_id\":\"o-s2\",\"access_group_ids\":[\"$GID\"]}"
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
HTTP 403
$ members o-s2
org members: []
$ teamorg t-s2
team: org=null models=["no-default-models"] tpm_limit=null

after, No Default Models team
another database session holds the access group's row
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-s2\",\"organization_id\":\"o-s2\",\"access_group_ids\":[\"$GID\"]}"
{"error":{"message":"Transaction already closed: A query cannot be executed on an expired transaction. The timeout for this transaction was 5000 ms, however 18064 ms passed since the start of the transaction. Consider increasing the interactive transaction timeout or doing less work in the transaction.",...,"code":"500"}}
HTTP 500
took 18 s
$ members o-s2
org members: ["u-s2"]
$ teamorg t-s2
team: org=o-s2 models=["no-default-models"] tpm_limit=null
the row is free again
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-s2\",\"organization_id\":\"o-s2\",\"access_group_ids\":[\"$GID\"]}"
{"team_id":"t-s2","data":{...,"organization_id":"o-s2",...,"models":["no-default-models"],...}}
HTTP 200
$ members o-s2
org members: ["u-s2"]
$ teamorg t-s2
team: org=o-s2 models=["no-default-models"] tpm_limit=null
```

#### Audit log after a move

Both proxies ran with `store_audit_logs: true`. Every team starts in the organization `aud-src`. `audit` waits 4 seconds, calls `GET /audit?object_id=<team>&action=updated` and prints the total and each entry

```
before, accepted, `allowed-model` team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au1","organization_id":"o-au1"}'
{"team_id":"t-au1","data":{...,"organization_id":"o-au1",...,"models":["allowed-model"],...}}
HTTP 200
$ audit t-au1
audit entries: 1
  updated LiteLLM_TeamTable t-au1 by default_user_id, before org=aud-src, new values {"organization_id":"o-au1"}
$ members o-au1
org members: ["u-au1"]

after, accepted, `allowed-model` team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au1","organization_id":"o-au1"}'
{"team_id":"t-au1","data":{...,"organization_id":"o-au1",...,"models":["allowed-model"],...}}
HTTP 200
$ audit t-au1
audit entries: 1
  updated LiteLLM_TeamTable t-au1 by default_user_id, before org=aud-src, new values {"organization_id":"o-au1"}
$ members o-au1
org members: ["u-au1"]

before, No Default Models team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au2","organization_id":"o-au2"}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
HTTP 403
$ audit t-au2
audit entries: 0
$ members o-au2
org members: []

after, No Default Models team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au2","organization_id":"o-au2"}'
{"team_id":"t-au2","data":{...,"organization_id":"o-au2",...,"models":["no-default-models"],...}}
HTTP 200
$ audit t-au2
audit entries: 1
  updated LiteLLM_TeamTable t-au2 by default_user_id, before org=aud-src, new values {"organization_id":"o-au2"}
$ members o-au2
org members: ["u-au2"]

before, refused for its model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au3","organization_id":"o-au3","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-au3\"}",...,"code":"400"}}
HTTP 400
$ audit t-au3
audit entries: 0
$ members o-au3
org members: ["u-au3"]

after, refused for its model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au3","organization_id":"o-au3","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-au3\"}",...,"code":"400"}}
HTTP 400
$ audit t-au3
audit entries: 0
$ members o-au3
org members: []

before, No Default Models team, refused for its model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au4","organization_id":"o-au4","models":["forbidden-model"]}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
HTTP 403
$ audit t-au4
audit entries: 0
$ members o-au4
org members: []

after, No Default Models team, refused for its model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au4","organization_id":"o-au4","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-au4\"}",...,"code":"400"}}
HTTP 400
$ audit t-au4
audit entries: 0
$ members o-au4
org members: []

before, refused over the TPM limit
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au5","organization_id":"o-au5","tpm_limit":5000,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"error":{"message":"{'error': \"Team tpm_limit (5000) exceeds organization's tpm_limit (1000). Organization: o-au5\"}",...,"code":"400"}}
HTTP 400
$ audit t-au5
audit entries: 0
$ members o-au5
org members: ["u-au5"]

after, refused over the TPM limit
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au5","organization_id":"o-au5","tpm_limit":5000,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"error":{"message":"{'error': \"Team tpm_limit (5000) exceeds organization's tpm_limit (1000). Organization: o-au5\"}",...,"code":"400"}}
HTTP 400
$ audit t-au5
audit entries: 0
$ members o-au5
org members: []

before, database write fails
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au6","organization_id":"o-au6","team_alias":"a\u0000b"}'
{"error":{"message":"Error occurred during query execution:\nConnectorError(ConnectorError { user_facing_error: None, kind: QueryError(PostgresError { code: \"22021\", message: \"invalid byte sequence for encoding \\\"UTF8\\\": 0x00\", severity: \"ERROR\", detail: None, column: None, hint: None }), transient: false })",...,"code":"500"}}
HTTP 500
$ audit t-au6
audit entries: 0
$ members o-au6
org members: ["u-au6"]

after, database write fails
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-au6","organization_id":"o-au6","team_alias":"a\u0000b"}'
{"error":{"message":"Error occurred during query execution:\nConnectorError(ConnectorError { user_facing_error: None, kind: QueryError(PostgresError { code: \"22021\", message: \"invalid byte sequence for encoding \\\"UTF8\\\": 0x00\", severity: \"ERROR\", detail: None, column: None, hint: None }), transient: false })",...,"code":"500"}}
HTTP 500
$ audit t-au6
audit entries: 0
$ members o-au6
org members: []

before, two overlapping guaranteed moves, one fits
$ for x in x y; do (r=$(C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-au7$x\",\"organization_id\":\"o-au7\",\"tpm_limit\":600,\"metadata\":{\"tpm_limit_type\":\"guaranteed_throughput\"}}"); echo "t-au7$x $(tail -1 <<<"$r")") & done; wait
t-au7y HTTP 400
t-au7x HTTP 200
$ audit t-au7x
audit entries: 1
  updated LiteLLM_TeamTable t-au7x by default_user_id, before org=aud-src, new values {"organization_id":"o-au7","tpm_limit":600}
$ audit t-au7y
audit entries: 0
$ members o-au7
org members: ["u-au7x","u-au7y"]

after, two overlapping guaranteed moves, one fits
$ for x in x y; do (r=$(C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-au7$x\",\"organization_id\":\"o-au7\",\"tpm_limit\":600,\"metadata\":{\"tpm_limit_type\":\"guaranteed_throughput\"}}"); echo "t-au7$x $(tail -1 <<<"$r")") & done; wait
t-au7y HTTP 400
t-au7x HTTP 200
$ audit t-au7x
audit entries: 1
  updated LiteLLM_TeamTable t-au7x by default_user_id, before org=aud-src, new values {"organization_id":"o-au7","tpm_limit":600}
$ audit t-au7y
audit entries: 0
$ members o-au7
org members: ["u-au7x"]

before, access-group sync fails after the write
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-au8\",\"organization_id\":\"o-au8\",\"access_group_ids\":[\"$GID\"]}"
{"error":{"message":"Transaction already closed: A query cannot be executed on an expired transaction. The timeout for this transaction was 5000 ms, however 18027 ms passed since the start of the transaction. Consider increasing the interactive transaction timeout or doing less work in the transaction.",...,"code":"500"}}
HTTP 500
$ audit t-au8
audit entries: 0
$ members o-au8
org members: ["u-au8"]
$ teamorg t-au8
team: org=o-au8 models=["allowed-model"] tpm_limit=null

after, access-group sync fails after the write
$ C -X POST $B/team/update -H "$H" -d "{\"team_id\":\"t-au8\",\"organization_id\":\"o-au8\",\"access_group_ids\":[\"$GID\"]}"
{"error":{"message":"Transaction already closed: A query cannot be executed on an expired transaction. The timeout for this transaction was 5000 ms, however 18044 ms passed since the start of the transaction. Consider increasing the interactive transaction timeout or doing less work in the transaction.",...,"code":"500"}}
HTTP 500
$ audit t-au8
audit entries: 1
  updated LiteLLM_TeamTable t-au8 by default_user_id, before org=aud-src, new values {"organization_id":"o-au8"}
$ members o-au8
org members: ["u-au8"]
$ teamorg t-au8
team: org=o-au8 models=["allowed-model"] tpm_limit=null
```

#### Guaranteed TPM moves

Each organization has `tpm_limit` 1000 and a team that already holds a guaranteed 600

```
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-n1","organization_id":"gg-n1","tpm_limit":300,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
before:
  {"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
  HTTP 403
  $ members gg-n1
  org members: []
  $ teamorg ggt-n1
  team: org=null models=["no-default-models"] tpm_limit=null
after:
  {"team_id":"ggt-n1","data":{...,"organization_id":"gg-n1",...,"models":["no-default-models"],...}}
  HTTP 200
  $ members gg-n1
  org members: ["ggu-n1"]
  $ teamorg ggt-n1
  team: org=gg-n1 models=["no-default-models"] tpm_limit=300

$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-n2","organization_id":"gg-n2","tpm_limit":500,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
before:
  {"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
  HTTP 403
  $ members gg-n2
  org members: []
  $ teamorg ggt-n2
  team: org=null models=["no-default-models"] tpm_limit=null
after:
  {"error":{"message":"Allocated TPM limit=600 + Team TPM limit=500 is greater than organization TPM limit=1000",...,"code":"400"}}
  HTTP 400
  $ members gg-n2
  org members: []
  $ teamorg ggt-n2
  team: org=null models=["no-default-models"] tpm_limit=null

$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-a1","organization_id":"gg-a1","tpm_limit":300,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"team_id":"ggt-a1","data":{...,"organization_id":"gg-a1",...,"models":["allowed-model"],...}}
HTTP 200
$ members gg-a1
org members: ["ggu-a1"]
$ teamorg ggt-a1
team: org=gg-a1 models=["allowed-model"] tpm_limit=300
(same output before and after)

$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-a2","organization_id":"gg-a2","tpm_limit":500,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
before:
  {"error":{"message":"Allocated TPM limit=600 + Team TPM limit=500 is greater than organization TPM limit=1000",...,"code":"400"}}
  HTTP 400
  $ members gg-a2
  org members: ["ggu-a2"]
  $ teamorg ggt-a2
  team: org=null models=["allowed-model"] tpm_limit=null
after:
  {"error":{"message":"Allocated TPM limit=600 + Team TPM limit=500 is greater than organization TPM limit=1000",...,"code":"400"}}
  HTTP 400
  $ members gg-a2
  org members: []
  $ teamorg ggt-a2
  team: org=null models=["allowed-model"] tpm_limit=null
```

#### Two overlapping guaranteed moves

A small script sends both requests at the same moment. Each team asks for 600 of the organization's 1000 and has one member of its own. It repeats this 10 times on fresh organizations and prints one round

```
before

two overlapping moves, allowed-model teams, each asks 600 of 1000
10 of 10 rounds: statuses [200, 400], guaranteed total in org 600 of 1000, accepted team's member ['joined'], refused team's member ['joined']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1almoves0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1almoves0"}
   HTTP 200 
 POST /team/update {"team_id": "ov-r1almoves0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1almoves0"}
   HTTP 400 Allocated TPM limit=600 + Team TPM limit=600 is greater than organization TPM limit=1000
 org members after:  ['ov-r1almoves0-ux', 'ov-r1almoves0-uy']

two overlapping moves, No Default Models teams, each asks 600 of 1000
10 of 10 rounds: statuses [403, 403], guaranteed total in org 0 of 1000, accepted team's member [], refused team's member ['not in', 'not in']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1nomoves0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1nomoves0"}
   HTTP 403 The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.
 POST /team/update {"team_id": "ov-r1nomoves0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1nomoves0"}
   HTTP 403 The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.
 org members after:  []

after

two overlapping moves, allowed-model teams, each asks 600 of 1000
10 of 10 rounds: statuses [200, 400], guaranteed total in org 600 of 1000, accepted team's member ['joined'], refused team's member ['not in']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1almoves0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1almoves0"}
   HTTP 200 
 POST /team/update {"team_id": "ov-r1almoves0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1almoves0"}
   HTTP 400 Allocated TPM limit=600 + Team TPM limit=600 is greater than organization TPM limit=1000
 org members after:  ['ov-r1almoves0-ux']

two overlapping moves, No Default Models teams, each asks 600 of 1000
10 of 10 rounds: statuses [200, 400], guaranteed total in org 600 of 1000, accepted team's member ['joined'], refused team's member ['not in']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1nomoves0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1nomoves0"}
   HTTP 400 Allocated TPM limit=600 + Team TPM limit=600 is greater than organization TPM limit=1000
 POST /team/update {"team_id": "ov-r1nomoves0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1nomoves0"}
   HTTP 200 
 org members after:  ['ov-r1nomoves0-uy']
```

#### Two overlapping guaranteed updates inside the organization

No Default Models teams can't be created in this organization before the fix, so only the `allowed-model` pair has a before

```
before

two overlapping updates inside the organization, allowed-model teams, each asks 600 of 1000
10 of 10 rounds: statuses [200, 400], guaranteed total in org 700 of 1000, accepted team's member ['not in'], refused team's member ['not in']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1alupdatesiinsi0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}}
   HTTP 400 Allocated TPM limit=600 + Team TPM limit=600 is greater than organization TPM limit=1000
 POST /team/update {"team_id": "ov-r1alupdatesiinsi0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}}
   HTTP 200 
 org members after:  []

after

two overlapping updates inside the organization, allowed-model teams, each asks 600 of 1000
10 of 10 rounds: statuses [200, 400], guaranteed total in org 700 of 1000, accepted team's member ['not in'], refused team's member ['not in']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1alupdatesiinsi0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}}
   HTTP 400 Allocated TPM limit=600 + Team TPM limit=600 is greater than organization TPM limit=1000
 POST /team/update {"team_id": "ov-r1alupdatesiinsi0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}}
   HTTP 200 
 org members after:  []

two overlapping updates inside the organization, No Default Models teams, each asks 600 of 1000
10 of 10 rounds: statuses [200, 400], guaranteed total in org 700 of 1000, accepted team's member ['not in'], refused team's member ['not in']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1noupdatesiinsi0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}}
   HTTP 400 Allocated TPM limit=600 + Team TPM limit=600 is greater than organization TPM limit=1000
 POST /team/update {"team_id": "ov-r1noupdatesiinsi0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}}
   HTTP 200 
 org members after:  []
```

#### Two overlapping guaranteed updates that resend the organization

No Default Models teams can't be created in this organization before the fix, so only the `allowed-model` pair has a before

```
before

two overlapping updates that resend the organization, allowed-model teams, each asks 600 of 1000
10 of 10 rounds: statuses [200, 400], guaranteed total in org 700 of 1000, accepted team's member ['joined'], refused team's member ['joined']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1alupdatestthat0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1alupdatestthat0"}
   HTTP 400 Allocated TPM limit=600 + Team TPM limit=600 is greater than organization TPM limit=1000
 POST /team/update {"team_id": "ov-r1alupdatestthat0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1alupdatestthat0"}
   HTTP 200 
 org members after:  ['ov-r1alupdatestthat0-ux', 'ov-r1alupdatestthat0-uy']

after

two overlapping updates that resend the organization, allowed-model teams, each asks 600 of 1000
10 of 10 rounds: statuses [200, 400], guaranteed total in org 700 of 1000, accepted team's member ['joined'], refused team's member ['not in']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1alupdatestthat0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1alupdatestthat0"}
   HTTP 400 Allocated TPM limit=600 + Team TPM limit=600 is greater than organization TPM limit=1000
 POST /team/update {"team_id": "ov-r1alupdatestthat0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1alupdatestthat0"}
   HTTP 200 
 org members after:  ['ov-r1alupdatestthat0-uy']

two overlapping updates that resend the organization, No Default Models teams, each asks 600 of 1000
10 of 10 rounds: statuses [200, 400], guaranteed total in org 700 of 1000, accepted team's member ['joined'], refused team's member ['not in']
example round
 org members before: []
 POST /team/update {"team_id": "ov-r1noupdatestthat0-tx", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1noupdatestthat0"}
   HTTP 200 
 POST /team/update {"team_id": "ov-r1noupdatestthat0-ty", "tpm_limit": 600, "metadata": {"tpm_limit_type": "guaranteed_throughput"}, "organization_id": "ov-r1noupdatestthat0"}
   HTTP 400 Allocated TPM limit=600 + Team TPM limit=600 is greater than organization TPM limit=1000
 org members after:  ['ov-r1noupdatestthat0-ux']
```

#### Accepted move of a team with 12 members

```
before

accepted move with 12 members, allowed-model team, plain
10 rounds, statuses [200], all 12 members listed on the first read after the response in 10 of 10
POST /team/update {"team_id": "mm-al0-9-t", "organization_id": "mm-al0-9"} -> HTTP 200
org members: ["mm-u00", "mm-u01", "mm-u02", "mm-u03", "mm-u04", "mm-u05", "mm-u06", "mm-u07", "mm-u08", "mm-u09", "mm-u10", "mm-u11"]

accepted move with 12 members, allowed-model team, guaranteed 300 of 1000
10 rounds, statuses [200], all 12 members listed on the first read after the response in 10 of 10
POST /team/update {"team_id": "mm-al2-9-t", "organization_id": "mm-al2-9", "tpm_limit": 300, "metadata": {"tpm_limit_type": "guaranteed_throughput"}} -> HTTP 200
org members: ["mm-u00", "mm-u01", "mm-u02", "mm-u03", "mm-u04", "mm-u05", "mm-u06", "mm-u07", "mm-u08", "mm-u09", "mm-u10", "mm-u11"]

after

accepted move with 12 members, allowed-model team, plain
10 rounds, statuses [200], all 12 members listed on the first read after the response in 10 of 10
POST /team/update {"team_id": "mm-al0-9-t", "organization_id": "mm-al0-9"} -> HTTP 200
org members: ["mm-u00", "mm-u01", "mm-u02", "mm-u03", "mm-u04", "mm-u05", "mm-u06", "mm-u07", "mm-u08", "mm-u09", "mm-u10", "mm-u11"]

accepted move with 12 members, allowed-model team, guaranteed 300 of 1000
10 rounds, statuses [200], all 12 members listed on the first read after the response in 10 of 10
POST /team/update {"team_id": "mm-al2-9-t", "organization_id": "mm-al2-9", "tpm_limit": 300, "metadata": {"tpm_limit_type": "guaranteed_throughput"}} -> HTTP 200
org members: ["mm-u00", "mm-u01", "mm-u02", "mm-u03", "mm-u04", "mm-u05", "mm-u06", "mm-u07", "mm-u08", "mm-u09", "mm-u10", "mm-u11"]

accepted move with 12 members, No Default Models team, plain
10 rounds, statuses [200], all 12 members listed on the first read after the response in 10 of 10
POST /team/update {"team_id": "mm-no0-9-t", "organization_id": "mm-no0-9"} -> HTTP 200
org members: ["mm-u00", "mm-u01", "mm-u02", "mm-u03", "mm-u04", "mm-u05", "mm-u06", "mm-u07", "mm-u08", "mm-u09", "mm-u10", "mm-u11"]

accepted move with 12 members, No Default Models team, guaranteed 300 of 1000
10 rounds, statuses [200], all 12 members listed on the first read after the response in 10 of 10
POST /team/update {"team_id": "mm-no2-9-t", "organization_id": "mm-no2-9", "tpm_limit": 300, "metadata": {"tpm_limit_type": "guaranteed_throughput"}} -> HTTP 200
org members: ["mm-u00", "mm-u01", "mm-u02", "mm-u03", "mm-u04", "mm-u05", "mm-u06", "mm-u07", "mm-u08", "mm-u09", "mm-u10", "mm-u11"]
```

#### Re-send the current organization with a refused model

`u-r5` had just joined the team and was not in the organization

```
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m5","organization_id":"o-m5","models":["forbidden-model"]}'
before:
  {"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-m5\"}",...,"code":"400"}}
  HTTP 400
  $ members o-m5
  org members: ["u-m5","u-r5"]
after:
  {"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-m5\"}",...,"code":"400"}}
  HTTP 400
  $ members o-m5
  org members: ["u-m5"]
```

#### Unset the organization

```
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m5","organization_id":""}'
{"team_id":"t-m5","data":{...,"organization_id":null,...,"models":["allowed-model"],...}}
HTTP 200
$ teamorg t-m5
team: org=null models=["allowed-model"] tpm_limit=null
(same output before and after)
```

#### Organization admin

The organization already has `u-in`, the member of the first moved team, and does not have `u-out`

```
$ C -X POST $B/team/new -H "Authorization: Bearer $UK" -d '{"team_id":"d1","organization_id":"org-r","models":["no-default-models"]}'
before:
  {"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
  HTTP 400
after:
  {...,"team_id":"d1","organization_id":"org-r",...,"models":["no-default-models"],...}
  HTTP 200

$ C -X POST $B/team/update -H "Authorization: Bearer $UK" -d '{"team_id":"t-in","organization_id":"dst"}'
before:
  {"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
  HTTP 403
  $ members dst
  org members: ["oa","u-in"]
after:
  {"team_id":"t-in","data":{...,"organization_id":"dst",...,"models":["no-default-models"],...}}
  HTTP 200
  $ members dst
  org members: ["oa","u-in"]

$ C -X POST $B/team/update -H "Authorization: Bearer $UK" -d '{"team_id":"t-out","organization_id":"dst"}'
before:
  {"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
  HTTP 403
  $ members dst
  org members: ["oa","u-in"]
after:
  {"error":{"message":"{'error': \"Cannot move team to organization. Team has user_id ['u-out'] that is not a member of the organization.\"}",...,"code":"403"}}
  HTTP 403
  $ members dst
  org members: ["oa","u-in"]
```

#### Organization whose list is an access group

```
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"e1","organization_id":"org-g","models":["no-default-models"]}'
before:
  {"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['org-group']. Organization: org-g\"}",...,"code":"400"}}
  HTTP 400
after:
  {...,"team_id":"e1","organization_id":"org-g",...,"models":["no-default-models"],...}
  HTTP 200

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"e2","organization_id":"org-g","models":["group-model"]}'
{...,"team_id":"e2","organization_id":"org-g",...,"models":["group-model"],...}
HTTP 200
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"e3","organization_id":"org-g","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['org-group']. Organization: org-g\"}",...,"code":"400"}}
HTTP 400
(same output before and after)
```

#### Refused names

```
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b1","organization_id":"org-r","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b2","organization_id":"org-r","models":["no-default-models","forbidden-model"]}'
before:
  {"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
  HTTP 400
after:
  {"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
  HTTP 400

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b3","organization_id":"org-r","models":["forbidden-model","no-default-models"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b4","organization_id":"org-r","models":["all-proxy-models"]}'
{"error":{"message":"{'error': \"Model 'all-proxy-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b5","organization_id":"org-r","models":["all-team-models"]}'
{"error":{"message":"{'error': \"Model 'all-team-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b6","organization_id":"org-r","models":["*"]}'
{"error":{"message":"{'error': \"Model '*' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b7","organization_id":"org-r","models":["No-Default-Models"]}'
{"error":{"message":"{'error': \"Model 'No-Default-Models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b8","organization_id":"org-r","models":["no-default-models "]}'
{"error":{"message":"{'error': \"Model 'no-default-models ' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b9","organization_id":"org-r","models":["no_default_models"]}'
{"error":{"message":"{'error': \"Model 'no_default_models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b10","organization_id":"org-r","models":["no-default-model"]}'
{"error":{"message":"{'error': \"Model 'no-default-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b11","organization_id":"org-r","models":["openai/*"]}'
{"error":{"message":"{'error': \"Model 'openai/*' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
HTTP 400
(same output before and after)

$ C -X POST $B/team/update -H "$H" -d '{"team_id":"a2","models":["no-default-models","forbidden-model"]}'
before:
  {"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
  HTTP 400
after:
  {"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}",...,"code":"400"}}
  HTTP 400
```

#### Model call after `allowed-model` is granted

After the fix. Before it, the team does not exist and the grant answers 404

```
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"a1","models":["allowed-model"]}'
{"team_id":"a1","data":{...,"organization_id":"org-r",...,"models":["allowed-model"],...}}
HTTP 200

$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"id":"chatcmpl-EyK36MQFWxPc7oY5AWMYvm4DDgyW1","created":1798045456,"model":"allowed-model","object":"chat.completion","choices":[{"finish_reason":"stop","index":0,"message":{"content":"ok","role":"assistant",...}}],"usage":{"completion_tokens":15,"prompt_tokens":11,"total_tokens":26,...}}
HTTP 200

$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"forbidden-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"The requested model 'forbidden-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.",...,"code":"403"}}
HTTP 403
```

