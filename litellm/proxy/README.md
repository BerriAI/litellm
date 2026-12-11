# litellm-proxy

A local, fast, and lightweight **OpenAI-compatible server** to call 100+ LLM APIs.

## usage 

```shell 
$ uv tool install litellm
```
```shell
$ litellm --model ollama/codellama 

#INFO: Ollama running on http://0.0.0.0:8000
```

## replace openai base
```python 
import openai # openai v1.0.0+
client = openai.OpenAI(api_key="anything",base_url="http://0.0.0.0:8000") # set proxy to base_url
# request sent to model set on litellm proxy, `litellm --model`
response = client.chat.completions.create(model="gpt-3.5-turbo", messages = [
    {
        "role": "user",
        "content": "this is a test request, write a short poem"
    }
])

print(response)
``` 

[**See how to call Huggingface,Bedrock,TogetherAI,Anthropic, etc.**](https://docs.litellm.ai/docs/simple_proxy)


---

## Microsoft Entra federated sign-in for the Admin UI

Keep the web app's existing redirect URI, `MICROSOFT_TENANT` and `MICROSOFT_CLIENT_ID`.
Configure a federated credential on that app registration and select its source in the proxy environment.
You can then remove `MICROSOFT_CLIENT_SECRET`. Existing installations use client-secret authentication by default.

| Proxy environment | `MICROSOFT_CLIENT_AUTH_METHOD` | Assertion source and Entra trust |
| --- | --- | --- |
| Kubernetes pod | `projected_token` | Set `AZURE_FEDERATED_TOKEN_FILE` to the mounted service-account JWT. Match the cluster's OIDC issuer and the subject `system:serviceaccount:<namespace>:<service-account>`. Project the token with the same audience as the federated credential, typically `api://AzureADTokenExchange`. |
| Azure host with a user-assigned managed identity, public cloud | `managed_identity` | Attach the identity to the host. It must belong to the same tenant as the app registration. Set `MICROSOFT_MANAGED_IDENTITY_CLIENT_ID` to its client ID. Configure the issuer as `https://login.microsoftonline.com/<tenant-id>/v2.0`, the subject as the identity's principal (object) ID and the audience as `api://AzureADTokenExchange`. |

The proxy reads the projected file on each code exchange. For managed identity it obtains a current token through Azure Identity.
Both sources send the assertion to the configured HTTPS token endpoint. Employee roles and teams still come from the employee's sign-in.
When Entra rejects the assertion, the browser gets a generic error and the proxy log has the HTTP status and the AADSTS error codes.
Delegated MCP refresh currently requires secret-based Microsoft SSO. Keep that configuration if you depend on background renewal for MCP.

[Microsoft Kubernetes federation guide](https://learn.microsoft.com/en-us/azure/aks/workload-identity-overview) · [Microsoft managed identity federation guide](https://learn.microsoft.com/en-us/entra/workload-id/workload-identity-federation-config-app-trust-managed-identity)

### Folder Structure

**Routes**
- `proxy_server.py` - all openai-compatible routes - `/v1/chat/completion`, `/v1/embedding` + model info routes - `/v1/models`, `/v1/model/info`, `/v1/model_group_info` routes.
- `health_endpoints/` - `/health`, `/health/liveliness`, `/health/readiness`
- `management_endpoints/key_management_endpoints.py` - all `/key/*` routes
- `management_endpoints/team_endpoints.py` - all `/team/*` routes
- `management_endpoints/internal_user_endpoints.py` - all `/user/*` routes
- `management_endpoints/ui_sso.py` - all `/sso/*` routes
