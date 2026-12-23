Raw output for the other table rows. `$B`, `$H`, `$K`, `$KEY` and `C` are as in the main section, `$UK` is an organization admin's key. In the second group of each commit the JSON responses are reduced to their main fields, `call $K <model>` is the chat completions command with the text Reply with the word ok, and a line such as `6 HTTP 403` counts the answers of six calls

### Before (d9c36b6f318845b044df85441e602e496d26c0ea)

<details><summary>API cases, refused names, moves, organization admin, access group organization, model calls</summary>

```
#### Create, update
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"a1","team_alias":"a1","organization_id":"org-r","models":["no-default-models"]}'
{"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"a2","models":["no-default-models"]}'
{"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ teamorg a2
team: org=org-r models=["allowed-model"] tpm_limit=null

#### Refused names
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b1","organization_id":"org-r","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b2","organization_id":"org-r","models":["no-default-models","forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b3","organization_id":"org-r","models":["forbidden-model","no-default-models"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b4","organization_id":"org-r","models":["all-proxy-models"]}'
{"error":{"message":"{'error': \"Model 'all-proxy-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b5","organization_id":"org-r","models":["all-team-models"]}'
{"error":{"message":"{'error': \"Model 'all-team-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b6","organization_id":"org-r","models":["*"]}'
{"error":{"message":"{'error': \"Model '*' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b7","organization_id":"org-r","models":["No-Default-Models"]}'
{"error":{"message":"{'error': \"Model 'No-Default-Models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b8","organization_id":"org-r","models":["no-default-models "]}'
{"error":{"message":"{'error': \"Model 'no-default-models ' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b9","organization_id":"org-r","models":["no_default_models"]}'
{"error":{"message":"{'error': \"Model 'no_default_models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b10","organization_id":"org-r","models":["no-default-model"]}'
{"error":{"message":"{'error': \"Model 'no-default-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b11","organization_id":"org-r","models":["openai/*"]}'
{"error":{"message":"{'error': \"Model 'openai/*' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"a2","models":["no-default-models","forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400

#### Moves

#### move m1: No Default Models team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m1","organization_id":"o-m1"}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members o-m1
org members: []
$ teamorg t-m1
team: org=null models=["no-default-models"] tpm_limit=null

#### move m2: No Default Models team, sets allowed-model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m2","organization_id":"o-m2","models":["allowed-model"]}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members o-m2
org members: []
$ teamorg t-m2
team: org=null models=["no-default-models"] tpm_limit=null

#### move m3: No Default Models team, sets forbidden-model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m3","organization_id":"o-m3","models":["forbidden-model"]}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members o-m3
org members: []
$ teamorg t-m3
team: org=null models=["no-default-models"] tpm_limit=null

#### move m5: allowed-model team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m5","organization_id":"o-m5"}'
{"team_id":"t-m5","data":{"team_id":"t-m5","team_alias":"t-m5","organization_id":"o-m5","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-m5","user ... "models":["allowed-model"] ...}
HTTP 200
$ members o-m5
org members: ["u-m5"]
$ teamorg t-m5
team: org=o-m5 models=["allowed-model"] tpm_limit=null

#### move m4: allowed-model team, sets forbidden-model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m4","organization_id":"o-m4","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-m4\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m4
org members: ["u-m4"]
$ teamorg t-m4
team: org=null models=["allowed-model"] tpm_limit=null

#### move m7: budget
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m7","organization_id":"o-m7","max_budget":50}'
{"error":{"message":"{'error': \"Team max_budget (50.0) exceeds organization's max_budget (10.0). Organization: o-m7\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m7
org members: ["u-m7"]
$ teamorg t-m7
team: org=null models=["allowed-model"] tpm_limit=null

#### move m11: tpm
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m11","organization_id":"o-m11","tpm_limit":5000}'
{"error":{"message":"{'error': \"Team tpm_limit (5000) exceeds organization's tpm_limit (100). Organization: o-m11\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m11
org members: ["u-m11"]
$ teamorg t-m11
team: org=null models=["allowed-model"] tpm_limit=null

#### move m12: rpm
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m12","organization_id":"o-m12","rpm_limit":5000}'
{"error":{"message":"{'error': \"Team rpm_limit (5000) exceeds organization's rpm_limit (100). Organization: o-m12\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m12
org members: ["u-m12"]
$ teamorg t-m12
team: org=null models=["allowed-model"] tpm_limit=null

#### move m8: logging metadata
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m8","organization_id":"o-m8","metadata":{"logging":"not-a-list"}}'
{"error":{"message":"{'error': 'metadata.logging must be a list of objects or a JSON string encoding a list of objects'}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m8
org members: ["u-m8"]
$ teamorg t-m8
team: org=null models=["allowed-model"] tpm_limit=null

#### move m9: forbidden-model team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m9","organization_id":"o-m9"}'
{"error":{"message":"The requested model 'forbidden-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members o-m9
org members: []
$ teamorg t-m9
team: org=null models=["forbidden-model"] tpm_limit=null

#### Move workaround
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-w1","models":["allowed-model"]}'
{"team_id":"t-w1","data":{"team_id":"t-w1","team_alias":"t-w1","organization_id":null,"object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-w1","user_e ... "models":["allowed-model"] ...}
HTTP 200
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-w1","organization_id":"o-w1"}'
{"team_id":"t-w1","data":{"team_id":"t-w1","team_alias":"t-w1","organization_id":"o-w1","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-w1","user ... "models":["allowed-model"] ...}
HTTP 200
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-w1","models":["no-default-models"]}'
{"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-w1\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ teamorg t-w1
team: org=o-w1 models=["allowed-model"] tpm_limit=null

#### move w2: allowed-model team, sets No Default Models
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-w2","organization_id":"o-w2","models":["no-default-models"]}'
{"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-w2\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-w2
org members: ["u-w2"]
$ teamorg t-w2
team: org=null models=["allowed-model"] tpm_limit=null

#### Resend current org with refused model
$ members o-m5
org members: ["u-m5"]
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m5","organization_id":"o-m5","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-m5\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m5
org members: ["u-m5","u-r5"]

#### Unset
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m5","organization_id":""}'
{"team_id":"t-m5","data":{"team_id":"t-m5","team_alias":"t-m5","organization_id":null,"object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-m5","user_e ... "models":["allowed-model"] ...}
HTTP 200
$ teamorg t-m5
team: org=null models=["allowed-model"] tpm_limit=null

#### Organization admin
$ C -X POST $B/team/new -H "Authorization: Bearer $UK" -d '{"team_id":"d1","organization_id":"org-r","models":["no-default-models"]}'
{"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/update -H "Authorization: Bearer $UK" -d '{"team_id":"t-in","organization_id":"dst"}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members dst
org members: ["oa","u-in"]
$ C -X POST $B/team/update -H "Authorization: Bearer $UK" -d '{"team_id":"t-out","organization_id":"dst"}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members dst
org members: ["oa","u-in"]

#### Access group organization
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"e1","organization_id":"org-g","models":["no-default-models"]}'
{"error":{"message":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['org-group']. Organization: org-g\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"e2","organization_id":"org-g","models":["group-model"]}'
{"team_alias":null,"team_id":"e2","organization_id":"org-g","admins":[],"members":[],"members_with_roles":[{"user_id":"default_user_id","user_email":null,"role":"admin"}],"team_member_permissions":[], ... "models":["group-model"] ...}
HTTP 200
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"e3","organization_id":"org-g","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['org-group']. Organization: org-g\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400

#### Model calls
key on k1, a No Default Models team outside any organization
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
key on a1, a No Default Models team in org-r
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"{'error': \"Team doesn't exist in db. Team=a1. Create team via `/team/new` call.\"}","type":"auth_error","param":null,"code":"404"}}
HTTP 404
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"{'error': \"Team doesn't exist in db. Team=a1. Create team via `/team/new` call.\"}","type":"auth_error","param":null,"code":"404"}}
HTTP 404
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"{'error': \"Team doesn't exist in db. Team=a1. Create team via `/team/new` call.\"}","type":"auth_error","param":null,"code":"404"}}
HTTP 404
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"{'error': \"Team doesn't exist in db. Team=a1. Create team via `/team/new` call.\"}","type":"auth_error","param":null,"code":"404"}}
HTTP 404
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"a1","models":["allowed-model"]}'
{"error":{"message":"{'error': 'Team not found, passed team_id=a1'}","type":"invalid_request_error","param":null,"code":"404"}}
HTTP 404
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"{'error': \"Team doesn't exist in db. Team=a1. Create team via `/team/new` call.\"}","type":"auth_error","param":null,"code":"404"}}
HTTP 404
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"{'error': \"Team doesn't exist in db. Team=a1. Create team via `/team/new` call.\"}","type":"auth_error","param":null,"code":"404"}}
HTTP 404
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"forbidden-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"{'error': \"Team doesn't exist in db. Team=a1. Create team via `/team/new` call.\"}","type":"auth_error","param":null,"code":"404"}}
HTTP 404
```

</details>

<details><summary>SCIM groups and the burst of 200</summary>

```
#### SCIM group creation
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-1","displayName":"Entra Group 1","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:api:messages:2.0:Error"],"status":"400","detail":"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r"}
HTTP 400
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-2","displayName":"Entra Group 2","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:api:messages:2.0:Error"],"status":"400","detail":"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r"}
HTTP 400
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-3","displayName":"Entra Group 3","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:api:messages:2.0:Error"],"status":"400","detail":"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r"}
HTTP 400
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-4","displayName":"Entra Group 4","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:api:messages:2.0:Error"],"status":"400","detail":"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r"}
HTTP 400
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-5","displayName":"Entra Group 5","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:api:messages:2.0:Error"],"status":"400","detail":"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r"}
HTTP 400
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-6","displayName":"Entra Group 6","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:api:messages:2.0:Error"],"status":"400","detail":"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r"}
HTTP 400
$ C "$B/team/info?team_id=grp-1" -H "$H" | head -c 700
{"error":{"message":"{'message': 'Team not found, passed team id: grp-1.'}","type":"invalid_request_error","param":null,"code":"404"}}
HTTP 404


#### SCIM burst
$ seq 200 | xargs -P 40 -I{} curl -s -o /dev/null -m 60 -w "%{http_code}\n" -X POST $B/scim/v2/Groups -H "$H" -H "$J" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"burst-{}","displayName":"Burst {}"}' | sort | uniq -c
    200 400
```

</details>

<details><summary>Guaranteed throughput moves</summary>

```
#### guaranteed move, No Default Models team, 300 fits
$ members gg-n1
org members: []
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-n1","organization_id":"gg-n1","tpm_limit":300,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members gg-n1
org members: []
$ teamorg ggt-n1
team: org=null models=["no-default-models"] tpm_limit=null

#### guaranteed move, No Default Models team, 500 over
$ members gg-n2
org members: []
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-n2","organization_id":"gg-n2","tpm_limit":500,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members gg-n2
org members: []
$ teamorg ggt-n2
team: org=null models=["no-default-models"] tpm_limit=null

#### guaranteed move, allowed-model team, 300 fits
$ members gg-a1
org members: []
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-a1","organization_id":"gg-a1","tpm_limit":300,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"team_id":"ggt-a1","data":{"team_id":"ggt-a1","team_alias":"ggt-a1","organization_id":"gg-a1","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"ggu- ... "models":["allowed-model"] ...}
HTTP 200
$ members gg-a1
org members: ["ggu-a1"]
$ teamorg ggt-a1
team: org=gg-a1 models=["allowed-model"] tpm_limit=300

#### guaranteed move, allowed-model team, 500 over
$ members gg-a2
org members: []
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-a2","organization_id":"gg-a2","tpm_limit":500,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"error":{"message":"Allocated TPM limit=600 + Team TPM limit=500 is greater than organization TPM limit=1000","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members gg-a2
org members: ["ggu-a2"]
$ teamorg ggt-a2
team: org=null models=["allowed-model"] tpm_limit=null
```

</details>

<details><summary>SCIM team key on every API, mixed lists, other organizations, grant and clear timing</summary>

```
#### 1 SCIM group, then its key
$ C -X PATCH $B/update/default_team_settings -H "$H" -d '{"models":["no-default-models"],"organization_id":"org-r"}'
{"message":"Default team settings updated successfully","status":"success","settings":{"models":["no-default-models"],"organization_id":"org-r"}}
HTTP 200
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"g1","displayName":"Group One","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:api:messages:2.0:Error"],"status":"400","detail":"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r"}
HTTP 400
group g1 was not created, no team to make a key for
#### 2 SCIM default that also names a model outside the organization
$ C -X PATCH $B/update/default_team_settings -H "$H" -d '{"models":["no-default-models","forbidden-model"],"organization_id":"org-r"}'
{}
HTTP 200
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"g2","displayName":"Group Two"}'
{"schemas":["urn:ietf:params:scim:api:messages:2.0:Error"],"status":"400","detail":"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r"}
HTTP 400

#### 3 organization without a list, and with all-proxy-models
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"t-o-empty","organization_id":"o-empty","models":["no-default-models"]}'
{"id":"t-o-empty","models":["no-default-models"],"org":"o-empty","access_group_ids":[]}
HTTP 200
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"t-o-all","organization_id":"o-all","models":["no-default-models"]}'
{"id":"t-o-all","models":["no-default-models"],"org":"o-all","access_group_ids":[]}
HTTP 200

#### 4 mixed lists
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"mix","organization_id":"org-r","models":["no-default-models","allowed-model"]}'
{"error":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}"}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"mix2","organization_id":"org-r","models":["no-default-models","all-proxy-models"]}'
{"error":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}"}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"mixs","models":["no-default-models","allowed-model"]}'
{"id":"mixs","models":["no-default-models","allowed-model"],"access_group_ids":[]}
HTTP 200
key on mix: allowed-model       3 HTTP 404  forbidden-model       3 HTTP 404 
key on mixs: allowed-model       3 HTTP 200  forbidden-model       3 HTTP 403 

#### 5 grant and clear on two workers, team outside any organization
before the grant:       6 HTTP 403 
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"solo","models":["allowed-model"]}'
{"id":"solo","models":["allowed-model"],"access_group_ids":[]}
HTTP 200
right after the grant:       8 HTTP 403 
after the grant: every call answers 200 from 60s on (12 in a row)
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"solo","models":["no-default-models"]}'
{"id":"solo","models":["no-default-models"],"access_group_ids":[]}
HTTP 200
right after the clear:       2 HTTP 200       6 HTTP 403 
after the clear: every call answers 403 from 43s on (12 in a row)

#### 6 clear on a team inside the organization
before the clear:       6 HTTP 200 
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"inorg","models":["no-default-models"]}'
{"error":"{'error': \"Model 'no-default-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}"}
HTTP 400
right after the clear:       8 HTTP 200
```

</details>

### After (7255a441779eaf7fc24275de0bbbf248801abca2)

<details><summary>API cases, refused names, moves, organization admin, access group organization, model calls</summary>

```
#### Create, update
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"a1","team_alias":"a1","organization_id":"org-r","models":["no-default-models"]}'
{"team_alias":"a1","team_id":"a1","organization_id":"org-r","admins":[],"members":[],"members_with_roles":[{"user_id":"default_user_id","user_email":null,"role":"admin"}],"team_member_permissions":[], ... "models":["no-default-models"] ...}
HTTP 200
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"a2","models":["no-default-models"]}'
{"team_id":"a2","data":{"team_id":"a2","team_alias":"a2","organization_id":"org-r","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-a2","user_emai ... "models":["no-default-models"] ...}
HTTP 200
$ teamorg a2
team: org=org-r models=["no-default-models"] tpm_limit=null

#### Refused names
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b1","organization_id":"org-r","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b2","organization_id":"org-r","models":["no-default-models","forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b3","organization_id":"org-r","models":["forbidden-model","no-default-models"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b4","organization_id":"org-r","models":["all-proxy-models"]}'
{"error":{"message":"{'error': \"Model 'all-proxy-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b5","organization_id":"org-r","models":["all-team-models"]}'
{"error":{"message":"{'error': \"Model 'all-team-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b6","organization_id":"org-r","models":["*"]}'
{"error":{"message":"{'error': \"Model '*' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b7","organization_id":"org-r","models":["No-Default-Models"]}'
{"error":{"message":"{'error': \"Model 'No-Default-Models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b8","organization_id":"org-r","models":["no-default-models "]}'
{"error":{"message":"{'error': \"Model 'no-default-models ' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b9","organization_id":"org-r","models":["no_default_models"]}'
{"error":{"message":"{'error': \"Model 'no_default_models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b10","organization_id":"org-r","models":["no-default-model"]}'
{"error":{"message":"{'error': \"Model 'no-default-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"b11","organization_id":"org-r","models":["openai/*"]}'
{"error":{"message":"{'error': \"Model 'openai/*' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"a2","models":["no-default-models","forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400

#### Moves

#### move m1: No Default Models team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m1","organization_id":"o-m1"}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members o-m1
org members: []
$ teamorg t-m1
team: org=null models=["no-default-models"] tpm_limit=null

#### move m2: No Default Models team, sets allowed-model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m2","organization_id":"o-m2","models":["allowed-model"]}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members o-m2
org members: []
$ teamorg t-m2
team: org=null models=["no-default-models"] tpm_limit=null

#### move m3: No Default Models team, sets forbidden-model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m3","organization_id":"o-m3","models":["forbidden-model"]}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members o-m3
org members: []
$ teamorg t-m3
team: org=null models=["no-default-models"] tpm_limit=null

#### move m5: allowed-model team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m5","organization_id":"o-m5"}'
{"team_id":"t-m5","data":{"team_id":"t-m5","team_alias":"t-m5","organization_id":"o-m5","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-m5","user ... "models":["allowed-model"] ...}
HTTP 200
$ members o-m5
org members: ["u-m5"]
$ teamorg t-m5
team: org=o-m5 models=["allowed-model"] tpm_limit=null

#### move m4: allowed-model team, sets forbidden-model
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m4","organization_id":"o-m4","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-m4\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m4
org members: ["u-m4"]
$ teamorg t-m4
team: org=null models=["allowed-model"] tpm_limit=null

#### move m7: budget
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m7","organization_id":"o-m7","max_budget":50}'
{"error":{"message":"{'error': \"Team max_budget (50.0) exceeds organization's max_budget (10.0). Organization: o-m7\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m7
org members: ["u-m7"]
$ teamorg t-m7
team: org=null models=["allowed-model"] tpm_limit=null

#### move m11: tpm
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m11","organization_id":"o-m11","tpm_limit":5000}'
{"error":{"message":"{'error': \"Team tpm_limit (5000) exceeds organization's tpm_limit (100). Organization: o-m11\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m11
org members: ["u-m11"]
$ teamorg t-m11
team: org=null models=["allowed-model"] tpm_limit=null

#### move m12: rpm
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m12","organization_id":"o-m12","rpm_limit":5000}'
{"error":{"message":"{'error': \"Team rpm_limit (5000) exceeds organization's rpm_limit (100). Organization: o-m12\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m12
org members: ["u-m12"]
$ teamorg t-m12
team: org=null models=["allowed-model"] tpm_limit=null

#### move m8: logging metadata
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m8","organization_id":"o-m8","metadata":{"logging":"not-a-list"}}'
{"error":{"message":"{'error': 'metadata.logging must be a list of objects or a JSON string encoding a list of objects'}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m8
org members: ["u-m8"]
$ teamorg t-m8
team: org=null models=["allowed-model"] tpm_limit=null

#### move m9: forbidden-model team
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m9","organization_id":"o-m9"}'
{"error":{"message":"The requested model 'forbidden-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members o-m9
org members: []
$ teamorg t-m9
team: org=null models=["forbidden-model"] tpm_limit=null

#### Move workaround
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-w1","models":["allowed-model"]}'
{"team_id":"t-w1","data":{"team_id":"t-w1","team_alias":"t-w1","organization_id":null,"object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-w1","user_e ... "models":["allowed-model"] ...}
HTTP 200
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-w1","organization_id":"o-w1"}'
{"team_id":"t-w1","data":{"team_id":"t-w1","team_alias":"t-w1","organization_id":"o-w1","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-w1","user ... "models":["allowed-model"] ...}
HTTP 200
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-w1","models":["no-default-models"]}'
{"team_id":"t-w1","data":{"team_id":"t-w1","team_alias":"t-w1","organization_id":"o-w1","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-w1","user ... "models":["no-default-models"] ...}
HTTP 200
$ teamorg t-w1
team: org=o-w1 models=["no-default-models"] tpm_limit=null

#### move w2: allowed-model team, sets No Default Models
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-w2","organization_id":"o-w2","models":["no-default-models"]}'
{"team_id":"t-w2","data":{"team_id":"t-w2","team_alias":"t-w2","organization_id":"o-w2","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-w2","user ... "models":["no-default-models"] ...}
HTTP 200
$ members o-w2
org members: ["u-w2"]
$ teamorg t-w2
team: org=o-w2 models=["no-default-models"] tpm_limit=null

#### Resend current org with refused model
$ members o-m5
org members: ["u-m5"]
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m5","organization_id":"o-m5","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: o-m5\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members o-m5
org members: ["u-m5","u-r5"]

#### Unset
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"t-m5","organization_id":""}'
{"team_id":"t-m5","data":{"team_id":"t-m5","team_alias":"t-m5","organization_id":null,"object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"u-m5","user_e ... "models":["allowed-model"] ...}
HTTP 200
$ teamorg t-m5
team: org=null models=["allowed-model"] tpm_limit=null

#### Organization admin
$ C -X POST $B/team/new -H "Authorization: Bearer $UK" -d '{"team_id":"d1","organization_id":"org-r","models":["no-default-models"]}'
{"team_alias":null,"team_id":"d1","organization_id":"org-r","admins":[],"members":[],"members_with_roles":[{"user_id":"oa","user_email":null,"role":"admin"}],"team_member_permissions":[],"metadata":{} ... "models":["no-default-models"] ...}
HTTP 200
$ C -X POST $B/team/update -H "Authorization: Bearer $UK" -d '{"team_id":"t-in","organization_id":"dst"}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members dst
org members: ["oa","u-in"]
$ C -X POST $B/team/update -H "Authorization: Bearer $UK" -d '{"team_id":"t-out","organization_id":"dst"}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members dst
org members: ["oa","u-in"]

#### Access group organization
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"e1","organization_id":"org-g","models":["no-default-models"]}'
{"team_alias":null,"team_id":"e1","organization_id":"org-g","admins":[],"members":[],"members_with_roles":[{"user_id":"default_user_id","user_email":null,"role":"admin"}],"team_member_permissions":[], ... "models":["no-default-models"] ...}
HTTP 200
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"e2","organization_id":"org-g","models":["group-model"]}'
{"team_alias":null,"team_id":"e2","organization_id":"org-g","admins":[],"members":[],"members_with_roles":[{"user_id":"default_user_id","user_email":null,"role":"admin"}],"team_member_permissions":[], ... "models":["group-model"] ...}
HTTP 200
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"e3","organization_id":"org-g","models":["forbidden-model"]}'
{"error":{"message":"{'error': \"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['org-group']. Organization: org-g\"}","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400

#### Model calls
key on k1, a No Default Models team outside any organization
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
key on a1, a No Default Models team in org-r
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"a1","models":["allowed-model"]}'
{"team_id":"a1","data":{"team_id":"a1","team_alias":"a1","organization_id":"org-r","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"admin","user_id":"default_user_id ... "models":["allowed-model"] ...}
HTTP 200
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"id":"chatcmpl-EyNi8FQgiCMiqbyP1Q00zmSZS8XFi","created":1798059532,"model":"allowed-model","object":"chat.completion","choices":[{"finish_reason":"stop","index":0,"message":{"content":"ok","role":"assistant",... "usage":{"complet ...}
HTTP 200
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"allowed-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ C $B/v1/chat/completions -H "Authorization: Bearer $KEY" -d '{"model":"forbidden-model","messages":[{"role":"user","content":"Reply with the word ok"}]}'
{"error":{"message":"The requested model 'forbidden-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
```

</details>

<details><summary>SCIM groups and the burst of 200</summary>

```
#### SCIM group creation
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-1","displayName":"Entra Group 1","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"id":"grp-1","externalId":null,"meta":{"resourceType":"Group","created":"2026-12-23T20:59:35.025000+00:00","lastModified":"2026-12-23T20:59:35.059000+00:00"},"displayName":"Entra Group 1","members":[{"value":"scim-user","display":"scim-user","type":"User"}]}
HTTP 201
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-2","displayName":"Entra Group 2","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"id":"grp-2","externalId":null,"meta":{"resourceType":"Group","created":"2026-12-23T20:59:35.117000+00:00","lastModified":"2026-12-23T20:59:35.144000+00:00"},"displayName":"Entra Group 2","members":[{"value":"scim-user","display":"scim-user","type":"User"}]}
HTTP 201
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-3","displayName":"Entra Group 3","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"id":"grp-3","externalId":null,"meta":{"resourceType":"Group","created":"2026-12-23T20:59:35.200000+00:00","lastModified":"2026-12-23T20:59:35.226000+00:00"},"displayName":"Entra Group 3","members":[{"value":"scim-user","display":"scim-user","type":"User"}]}
HTTP 201
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-4","displayName":"Entra Group 4","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"id":"grp-4","externalId":null,"meta":{"resourceType":"Group","created":"2026-12-23T20:59:35.287000+00:00","lastModified":"2026-12-23T20:59:35.320000+00:00"},"displayName":"Entra Group 4","members":[{"value":"scim-user","display":"scim-user","type":"User"}]}
HTTP 201
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-5","displayName":"Entra Group 5","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"id":"grp-5","externalId":null,"meta":{"resourceType":"Group","created":"2026-12-23T20:59:35.375000+00:00","lastModified":"2026-12-23T20:59:35.402000+00:00"},"displayName":"Entra Group 5","members":[{"value":"scim-user","display":"scim-user","type":"User"}]}
HTTP 201
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"grp-6","displayName":"Entra Group 6","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"id":"grp-6","externalId":null,"meta":{"resourceType":"Group","created":"2026-12-23T20:59:35.456000+00:00","lastModified":"2026-12-23T20:59:35.484000+00:00"},"displayName":"Entra Group 6","members":[{"value":"scim-user","display":"scim-user","type":"User"}]}
HTTP 201
$ C "$B/team/info?team_id=grp-1" -H "$H" | head -c 700
{"team_id":"grp-1","team_info":{"team_alias":"Entra Group 1","team_id":"grp-1","organization_id":"org-r","admins":[],"members":[],"members_with_roles":[{"user_id":"scim-user","user_email":"scim-user", ... "models":["no-default-models"] ...}

#### SCIM burst
$ seq 200 | xargs -P 40 -I{} curl -s -o /dev/null -m 60 -w "%{http_code}\n" -X POST $B/scim/v2/Groups -H "$H" -H "$J" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"burst-{}","displayName":"Burst {}"}' | sort | uniq -c
    200 201
```

</details>

<details><summary>Guaranteed throughput moves</summary>

```
#### guaranteed move, No Default Models team, 300 fits
$ members gg-n1
org members: []
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-n1","organization_id":"gg-n1","tpm_limit":300,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members gg-n1
org members: []
$ teamorg ggt-n1
team: org=null models=["no-default-models"] tpm_limit=null

#### guaranteed move, No Default Models team, 500 over
$ members gg-n2
org members: []
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-n2","organization_id":"gg-n2","tpm_limit":500,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"error":{"message":"The requested model 'no-default-models' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"org_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ members gg-n2
org members: []
$ teamorg ggt-n2
team: org=null models=["no-default-models"] tpm_limit=null

#### guaranteed move, allowed-model team, 300 fits
$ members gg-a1
org members: []
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-a1","organization_id":"gg-a1","tpm_limit":300,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"team_id":"ggt-a1","data":{"team_id":"ggt-a1","team_alias":"ggt-a1","organization_id":"gg-a1","object_permission_id":null,"admins":[],"members":[],"members_with_roles":[{"role":"user","user_id":"ggu- ... "models":["allowed-model"] ...}
HTTP 200
$ members gg-a1
org members: ["ggu-a1"]
$ teamorg ggt-a1
team: org=gg-a1 models=["allowed-model"] tpm_limit=300

#### guaranteed move, allowed-model team, 500 over
$ members gg-a2
org members: []
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"ggt-a2","organization_id":"gg-a2","tpm_limit":500,"metadata":{"tpm_limit_type":"guaranteed_throughput"}}'
{"error":{"message":"Allocated TPM limit=600 + Team TPM limit=500 is greater than organization TPM limit=1000","type":"invalid_request_error","param":null,"code":"400"}}
HTTP 400
$ members gg-a2
org members: ["ggu-a2"]
$ teamorg ggt-a2
team: org=null models=["allowed-model"] tpm_limit=null
```

</details>

<details><summary>SCIM team key on every API, mixed lists, other organizations, grant and clear timing</summary>

```
#### 1 SCIM group, then its key
$ C -X PATCH $B/update/default_team_settings -H "$H" -d '{"models":["no-default-models"],"organization_id":"org-r"}'
{"message":"Default team settings updated successfully","status":"success","settings":{"models":["no-default-models"],"organization_id":"org-r"}}
HTTP 200
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"g1","displayName":"Group One","members":[{"value":"scim-user"}]}'
{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"id":"g1","externalId":null,"meta":{"resourceType":"Group","created":"2026-12-23T21:34:51.301000+00:00","lastModified":"2026-12-23T21:34:51.354000+00:00"},"displayName":"Group One","members":[{"value":"scim-user","display":"scim-user","type":"User"}]}
HTTP 201
$ C $B/v1/chat/completions -H "Authorization: Bearer $K" -d '{"model":"allowed-model","messages":[{"role":"user","content":"hi"}]}'
{"error":{"message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ C $B/v1/messages -H "Authorization: Bearer $K" -d '{"model":"allowed-model","max_tokens":50,"messages":[{"role":"user","content":"hi"}]}'
{"type":"error","error":{"type":"not_found_error","message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","litellm_error_type":"team_model_access_denied"}}
HTTP 404
$ C $B/v1/responses -H "Authorization: Bearer $K" -d '{"model":"allowed-model","input":"hi"}'
{"error":{"message":"The requested model 'allowed-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ C $B/v1/chat/completions -H "Authorization: Bearer $K" -d '{"model":"forbidden-model","messages":[{"role":"user","content":"hi"}]}'
{"error":{"message":"The requested model 'forbidden-model' is not available for this API key, or the model name is invalid. Check the models available to you and try again.","type":"team_model_access_denied","param":"model","code":"403"}}
HTTP 403
$ C $B/v1/models -H "Authorization: Bearer $K"
{"data":[],"object":"list"}
HTTP 200
$ C -X PATCH $B/scim/v2/Groups/g1 -H "$H" -d '{"schemas":["urn:ietf:params:scim:api:messages:2.0:PatchOp"],"Operations":[{"op":"add","path":"members","value":[{"value":"scim-user-2"}]}]}'
{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"id":"g1","externalId":null,"meta":{"resourceType":"Group","created":"2026-12-23T21:34:51.301000+00:00","lastModified":"2026-12-23T21:34:53.173000+00:00"},"displayName":"Group One","members":[{"value":"scim-user","display":"scim-user","type":"User"},{"value":"scim-user-2","display":"scim-user-2","type":"User"}]}
HTTP 200
$ teamorg g1
team: org=org-r models=["no-default-models"] tpm_limit=null
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"g1","models":["allowed-model"]}'
{"id":"g1","models":["allowed-model"],"org":"org-r","access_group_ids":[]}
HTTP 200
after the grant: every call answers 200 from 60s on (12 in a row)
$ call $K allowed-model
{"id":"chatcmpl-EyOIIBI7oluZSIMshfC4W2N7UVxtE","created":1798061774,"model":"allowed-model","object":"chat.completion","choices":[{"finish_reason":"stop","index":0,"message":{"content":"ok","role":"assistant",... "usage":{"complet ...}
HTTP 200
forbidden-model x6:       6 HTTP 403
#### 2 SCIM default that also names a model outside the organization
$ C -X PATCH $B/update/default_team_settings -H "$H" -d '{"models":["no-default-models","forbidden-model"],"organization_id":"org-r"}'
{}
HTTP 200
$ C -X POST $B/scim/v2/Groups -H "$H" -d '{"schemas":["urn:ietf:params:scim:schemas:core:2.0:Group"],"externalId":"g2","displayName":"Group Two"}'
{"schemas":["urn:ietf:params:scim:api:messages:2.0:Error"],"status":"400","detail":"Model 'forbidden-model' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r"}
HTTP 400

#### 3 organization without a list, and with all-proxy-models
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"t-o-empty","organization_id":"o-empty","models":["no-default-models"]}'
{"id":"t-o-empty","models":["no-default-models"],"org":"o-empty","access_group_ids":[]}
HTTP 200
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"t-o-all","organization_id":"o-all","models":["no-default-models"]}'
{"id":"t-o-all","models":["no-default-models"],"org":"o-all","access_group_ids":[]}
HTTP 200

#### 4 mixed lists
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"mix","organization_id":"org-r","models":["no-default-models","allowed-model"]}'
{"id":"mix","models":["no-default-models","allowed-model"],"org":"org-r","access_group_ids":[]}
HTTP 200
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"mix2","organization_id":"org-r","models":["no-default-models","all-proxy-models"]}'
{"error":"{'error': \"Model 'all-proxy-models' not in organization's allowed models. Organization allowed models=['allowed-model']. Organization: org-r\"}"}
HTTP 400
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"mixs","models":["no-default-models","allowed-model"]}'
{"id":"mixs","models":["no-default-models","allowed-model"],"access_group_ids":[]}
HTTP 200
key on mix: allowed-model       3 HTTP 200  forbidden-model       3 HTTP 403 
key on mixs: allowed-model       3 HTTP 200  forbidden-model       3 HTTP 403 

#### 5 grant and clear on two workers, team outside any organization
before the grant:       6 HTTP 403 
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"solo","models":["allowed-model"]}'
{"id":"solo","models":["allowed-model"],"access_group_ids":[]}
HTTP 200
right after the grant:       2 HTTP 200       6 HTTP 403 
after the grant: every call answers 200 from 58s on (12 in a row)
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"solo","models":["no-default-models"]}'
{"id":"solo","models":["no-default-models"],"access_group_ids":[]}
HTTP 200
right after the clear:       3 HTTP 200       5 HTTP 403 
after the clear: every call answers 403 from 38s on (12 in a row)

#### 6 clear on a team inside the organization
before the clear:       6 HTTP 200 
$ C -X POST $B/team/update -H "$H" -d '{"team_id":"inorg","models":["no-default-models"]}'
{"id":"inorg","models":["no-default-models"],"org":"org-r","access_group_ids":[]}
HTTP 200
right after the clear:       2 HTTP 200       6 HTTP 403 
after the clear: every call answers 403 from 24s on (12 in a row)

#### 7 access group only team, group grants the organization's own model
access group 8330...
$ C -X POST $B/team/new -H "$H" -d '{"team_id":"agt","organization_id":"org-r","models":["no-default-models"],"access_group_ids":["833044ed-b41d-46cc-aeba-1c5fe8597e25"]}'
{"id":"agt","models":["no-default-models"],"org":"org-r","access_group_ids":["833044ed-b41d-46cc-aeba-1c5fe8597e25"]}
HTTP 200
allowed-model       6 HTTP 200  forbidden-model       6 HTTP 403
```

</details>
