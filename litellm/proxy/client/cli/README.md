# LiteLLM Proxy CLI

The LiteLLM Proxy CLI is a command-line tool for managing your LiteLLM proxy server. It provides commands for managing models, viewing server status, and interacting with the proxy server.

## Installation

```bash
uv tool install 'litellm[proxy]'
```

## Configuration

The CLI can be configured using environment variables, command-line options, or a persistent config file:

- `LITELLM_PROXY_URL`: Base URL of the LiteLLM proxy server (default: http://localhost:4000)
- `LITELLM_PROXY_API_KEY`: API key for authentication

To stop exporting `LITELLM_PROXY_URL` in every shell session, store the proxy URL once in `~/.litellm/config.json`:

```bash
lite config set base_url https://your-proxy.example.com
```

Manage the stored config with:

```bash
lite config get base_url    # print the stored value
lite config get             # print all stored config
lite config unset base_url  # remove the stored value
```

The base URL is resolved in this order of precedence:

1. `--base-url` command-line option
2. `LITELLM_PROXY_URL` environment variable
3. `base_url` from `~/.litellm/config.json`
4. `http://localhost:4000`

The interactive shell you get from a bare `lite` puts one more step before `http://localhost:4000`: the server you last signed in to with `lite login`, unless you pass `--api-key` or set `LITELLM_PROXY_API_KEY`, since that key was not issued for it. One-shot commands such as `lite keys delete` never pick up that server on their own. Inside the shell, a `lite ...` line runs on the shell's server, with any key it names, unless it also names `--base-url`.

### Hiding commands from the listings

Deployments that hand `lite` to end users often want to advertise only part of it. Store the commands to keep out of the listings, comma separated:

```bash
lite config set hidden_commands codex,opencode
lite config unset hidden_commands   # list everything again
```

Hidden commands drop out of both `lite --help` and the interactive shell's "Available commands" block, and stay runnable so existing scripts keep working

## Global Options

- `--version`, `-v`: Print the LiteLLM Proxy client and server version and exit.

Example:

```bash
lite version
# or
lite --version
# or
lite -v
```

## Commands

### Models Management

The CLI provides several commands for managing models on your LiteLLM proxy server:

#### List Models

View all available models:

```bash
lite models list [--format table|json] [--sort|--no-sort]
```

Options:

- `--format`: Output format (table or json, default: table)
- `--sort/--no-sort`: Sort by model ID alphabetically, ignoring case (enabled by default).
  Use `--no-sort` to preserve the proxy's original order in either output format.

#### Model Information

Get detailed information about all models:

```bash
lite models info [options]
```

Options:

- `--format`: Output format (table or json, default: table)
- `--columns`: Comma-separated list of columns to display. Valid columns:
  - `public_model`
  - `upstream_model`
  - `credential_name`
  - `created_at`
  - `updated_at`
  - `id`
  - `input_cost`
  - `output_cost`

Default columns: `public_model`, `upstream_model`, `updated_at`

#### Add Model

Add a new model to the proxy:

```bash
lite models add <model-name> [options]
```

Options:

- `--param`, `-p`: Model parameters in key=value format (can be specified multiple times). `-p model=<provider>/<model>`, the upstream model the name routes to, is required. Values are typed the same way as on `lite models update`, so `-p max_tokens=2048` stores a number
- `--info`, `-i`: Model info in key=value format (can be specified multiple times)

Example:

```bash
lite models add gpt-6.3-astra -p model=openai/gpt-6.3-astra -p api_key="$OPENAI_API_KEY" -i description="GPT-6.3 Astra model"
```

#### Get Model Info

Get information about a specific model:

```bash
lite models get [--id MODEL_ID] [--name MODEL_NAME]
```

Options:

- `--id`: ID of the model to retrieve
- `--name`: Name of the model to retrieve

#### Delete Model

Delete a model from the proxy:

```bash
lite models delete <model-id>
```

#### Update Model

Update an existing model's configuration:

```bash
lite models update <model-id> [options]
```

Options:

- `--param`, `-p`: Model parameters in key=value format (can be specified multiple times). A value that reads as a number, as `true` or `false`, or as a JSON list or object is sent as that type, so `-p temperature=0.7` and `-p top_k=40` store numbers and `-p tags='["prod"]'` stores a list. A parameter litellm declares as taking text, such as `user`, `stop`, or `vertex_ai_project`, keeps a number or `true` you typed as text. Digits with a leading zero, such as `-p aws_account_id=012345678901`, stay text too unless the parameter takes only a number, like `max_tokens` or `rpm`. A provider parameter litellm does not declare gets the parsed value, so `-p seconds=8` sends the number 8, unless its name reads as a secret, like `token`, which keeps the text, JSON included, so the proxy encrypts it. Only `true` and `false` go out as booleans there, which the proxy stores unencrypted. A chat parameter that takes only `true` or `false`, like `store`, also takes an environment reference, so `-p store=os.environ/MY_STORE` stores that text and the proxy reads the variable when it loads the model. A bare `null` is refused for every parameter. A JSON list or object stays text only for a parameter that takes nothing else, like `user`, or for a router setting that also takes text, like `vertex_credentials` or `api_key`, since the proxy encrypts only text values. So `-p stop='["END"]'` and `-p tool_choice='{"type": "function", "function": {"name": "get_weather"}}'` go out parsed. To send text that looks like a number for any other parameter, wrap the value in double quotes, which are removed with the rest kept as typed, like `-p guardrailVersion='"1"'`
- `--info`, `-i`: Model info in key=value format (can be specified multiple times). An `id` here has to match `<model-id>`

#### Import Models

Import models from a YAML file:

```bash
lite models import models.yaml
```

Options:

- `--dry-run`: Show what would be imported without making any changes.
- `--only-models-matching-regex <regex>`: Only import models where `litellm_params.model` matches the given regex.
- `--only-access-groups-matching-regex <regex>`: Only import models where at least one item in `model_info.access_groups` matches the given regex.

Examples:

1. Import all models from a YAML file:

```bash
lite models import models.yaml
```

2. Dry run (show what would be imported):

```bash
lite models import models.yaml --dry-run
```

3. Only import models where the model name contains 'gpt':

```bash
lite models import models.yaml --only-models-matching-regex gpt
```

4. Only import models with access group containing 'beta':

```bash
lite models import models.yaml --only-access-groups-matching-regex beta
```

5. Combine both filters:

```bash
lite models import models.yaml --only-models-matching-regex gpt --only-access-groups-matching-regex beta
```

### Credentials Management

The CLI provides commands for managing credentials on your LiteLLM proxy server:

#### List Credentials

View all available credentials:

```bash
lite credentials list [--format table|json]
```

Options:

- `--format`: Output format (table or json, default: table)

The table format displays:
- Credential Name
- Custom LLM Provider

#### Create Credential

Create a new credential:

```bash
lite credentials create <credential-name> --info <json-string> --values <json-string>
```

Options:

- `--info`: JSON string containing credential info (e.g., custom_llm_provider)
- `--values`: JSON string containing credential values (e.g., api_key)

Example:

```bash
lite credentials create azure-cred \
  --info '{"custom_llm_provider": "azure"}' \
  --values '{"api_key": "sk-123", "api_base": "https://example.azure.openai.com"}'
```

#### Get Credential

Get information about a specific credential:

```bash
lite credentials get <credential-name>
```

#### Delete Credential

Delete a credential:

```bash
lite credentials delete <credential-name>
```

#### Connect a GitHub Copilot Credential

Connect your own GitHub Copilot account to a per-user GitHub Copilot credential, the same as the Connect button in the UI. Run it with your own virtual key, since the connection belongs to the user that key resolves to:

```bash
lite --api-key sk-your-key credentials connect <credential-name>
```

It prints a code and a GitHub link, then waits. Open the link, enter the code, and approve. The command exits 0 once GitHub confirms the login, and exits 1 if the code expires, the login is denied, or the GitHub account has no Copilot seat.

### Keys Management

The CLI provides commands for managing API keys on your LiteLLM proxy server:

#### List Keys

View all API keys:

```bash
lite keys list [--format table|json] [options]
```

Options:

- `--format`: Output format (table or json, default: table)
- `--page`: Page number for pagination
- `--size`: Number of items per page
- `--user-id`: Filter keys by user ID
- `--team-id`: Filter keys by team ID
- `--organization-id`: Filter keys by organization ID
- `--key-hash`: Filter by specific key hash
- `--key-alias`: Filter by key alias
- `--return-full-object`: Return the full key object
- `--include-team-keys`: Include team keys in the response

#### Generate Key

Generate a new API key:

```bash
lite keys generate [options]
```

Options:

- `--models`: Comma-separated list of allowed models
- `--aliases`: JSON string of model alias mappings
- `--spend`: Maximum spend limit for this key
- `--duration`: Duration for which the key is valid (e.g. '24h', '7d')
- `--key-alias`: Alias/name for the key
- `--team-id`: Team ID to associate the key with
- `--user-id`: User ID to associate the key with
- `--budget-id`: Budget ID to associate the key with
- `--config`: JSON string of additional configuration parameters

Example:

```bash
lite keys generate --models gpt-4,gpt-3.5-turbo --spend 100 --duration 24h --key-alias my-key --team-id team123
```

#### Delete Keys

Delete API keys by key or alias:

```bash
lite keys delete [--keys <comma-separated-keys>] [--key-aliases <comma-separated-aliases>]
```

Options:

- `--keys`: Comma-separated list of API keys to delete
- `--key-aliases`: Comma-separated list of key aliases to delete

Example:

```bash
lite keys delete --keys sk-key1,sk-key2 --key-aliases alias1,alias2
```

#### Get Key Info

Get information about a specific API key:

```bash
lite keys info --key <key-hash>
```

Options:

- `--key`: The key hash to get information about

Example:

```bash
lite keys info --key sk-key1
```

### User Management

The CLI provides commands for managing users on your LiteLLM proxy server:

#### List Users

View all users:

```bash
lite users list
```

#### Get User Info

Get information about a specific user:

```bash
lite users get --id <user-id>
```

#### Create User

Create a new user:

```bash
lite users create --email user@example.com --role internal_user --alias "Alice" --team team1 --max-budget 100.0
```

#### Delete User

Delete one or more users by user_id:

```bash
lite users delete <user-id-1> <user-id-2>
```

### Chat Commands

The CLI provides commands for interacting with chat models through your LiteLLM proxy server:

#### Chat Completions

Create a chat completion:

```bash
lite chat completions <model> [options]
```

Arguments:
- `model`: The model to use (e.g., gpt-4, claude-2)

Options:
- `--message`, `-m`: Messages in 'role:content' format. Can be specified multiple times to create a conversation.
- `--temperature`, `-t`: Sampling temperature between 0 and 2
- `--top-p`: Nucleus sampling parameter between 0 and 1
- `--n`: Number of completions to generate
- `--max-tokens`: Maximum number of tokens to generate
- `--presence-penalty`: Presence penalty between -2.0 and 2.0
- `--frequency-penalty`: Frequency penalty between -2.0 and 2.0
- `--user`: Unique identifier for the end user

Examples:

1. Simple completion:
```bash
lite chat completions gpt-4 -m "user:Hello, how are you?"
```

2. Multi-message conversation:
```bash
lite chat completions gpt-4 \
  -m "system:You are a helpful assistant" \
  -m "user:What's the capital of France?" \
  -m "assistant:The capital of France is Paris." \
  -m "user:What's its population?"
```

3. With generation parameters:
```bash
lite chat completions gpt-4 \
  -m "user:Write a story" \
  --temperature 0.7 \
  --max-tokens 500 \
  --top-p 0.9
```

### HTTP Commands

The CLI provides commands for making direct HTTP requests to your LiteLLM proxy server:

#### Make HTTP Request

Make an HTTP request to any endpoint:

```bash
lite http request <method> <uri> [options]
```

Arguments:
- `method`: HTTP method (GET, POST, PUT, DELETE, etc.)
- `uri`: URI path (will be appended to base_url)

Options:
- `--data`, `-d`: Data to send in the request body (as JSON string)
- `--json`, `-j`: JSON data to send in the request body (as JSON string)
- `--header`, `-H`: HTTP headers in 'key:value' format. Can be specified multiple times.

Examples:

1. List models:
```bash
lite http request GET /models
```

2. Create a chat completion:
```bash
lite http request POST /chat/completions -j '{"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]}'
```

3. Test connection with custom headers:
```bash
lite http request GET /health/test_connection -H "X-Custom-Header:value"
```

### Run a Coding Agent

Launch a coding agent with all of its LLM traffic routed through your LiteLLM proxy. Each supported agent is its own command, so there is nothing to remember beyond the agent's name:

```bash
lite claude
lite codex
lite opencode
lite copilot
lite pi
```

Anything you type after the agent name is forwarded to it untouched, so the usual flags keep working:

```bash
lite claude --resume
lite codex exec "summarize the repo"
```

Each command resolves your LiteLLM key (logging in via SSO when none is stored and you are at a terminal; otherwise it expects `LITELLM_PROXY_API_KEY` or `--api-key`), checks the key against the proxy so bad credentials fail immediately instead of deep inside the agent, exports the environment variables the agent reads, then replaces itself with the agent process.

The right variables are picked per agent. Claude Code gets `ANTHROPIC_BASE_URL` (the proxy root, so it appends `/v1/messages`) and `ANTHROPIC_AUTH_TOKEN`, with any stray `ANTHROPIC_API_KEY` cleared so the proxy token wins (when the `apiKeyHelper` Claude Code would load is the one `lite login --pkce --config-claude` wrote for this proxy, `ANTHROPIC_AUTH_TOKEN` is left out instead, so that helper keeps renewing the key for as long as the session runs, and when that helper, or the empty `ANTHROPIC_AUTH_TOKEN` the login writes beside it, would keep the launch's key from Claude Code, such as a key from `--api-key` or a repo whose project settings set their own `apiKeyHelper`, the key goes to Claude Code through a private `--settings` file named after its contents, so parallel launches never share one, that also turns the helper off and points Claude Code at this proxy, merged with any `--settings` you passed, and that `lite logout` and `lite unconfigure claude` delete), and `ENABLE_TOOL_SEARCH=true` (unless you already set it) so Claude Code keeps tool search on even though the base URL is a proxy rather than a first-party Anthropic host. It also gets `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1` (again unless you already set it) so Claude Code v2.1.129+ fills its `/model` picker from the proxy's `/v1/models`; Claude Code only lists entries whose id contains `claude` or `anthropic`, so the proxy lists every other group to Claude Code as `claude-router-<UTF-8 hex of the group name>` and marks a group whose input window reaches 1M with `[1m]`, and a request on such an id is served by the group. Older Claude Code versions ignore the variable. Export it as `0` to turn discovery off. Codex and OpenCode get `OPENAI_BASE_URL` (the proxy plus `/v1`) and `OPENAI_API_KEY`. Codex ignores `OPENAI_BASE_URL`, so it is additionally pointed at the proxy through a custom provider passed as `-c` config overrides (HTTP/SSE Responses transport, since the proxy does not speak the Responses WebSocket protocol). OpenCode additionally gets `OPENCODE_CONFIG_CONTENT` holding a generated `litellm` provider (`@ai-sdk/openai-compatible`, the proxy `/v1` URL, `{env:OPENAI_API_KEY}`) with one model entry per chat model your key can see on `/v1/models`, so its model picker mirrors the proxy without a hand-maintained `opencode.json`; OpenCode merges that over your own config files, and if you already export `OPENCODE_CONFIG_CONTENT` its settings and other providers are kept and the `litellm` provider is added to them. A value that defines a `litellm` provider itself, that turns the `litellm` provider off through `enabled_providers` or `disabled_providers`, that is empty, or that is not plain JSON `lite opencode` can write back unchanged (comments or trailing commas, an escaped `{env:...}` or `{file:...}` reference, or a number too large for a float, say), is left alone, and so is any value when your own OpenCode config files already define a `litellm` provider, which `lite opencode` checks by running `opencode debug config` (with `--standalone` on OpenCode 2, so the check does not start the background service your session then uses). In each case `lite opencode` says so on stderr. When the list cannot be fetched, `lite opencode` says so on stderr and launches anyway. Codex gets the same list as a catalog file, `$CODEX_HOME/litellm-models.json` (default `~/.codex/`), passed as `-c model_catalog_json=<path>` so `/model` lists exactly the proxy's chat models; a proxy model the installed Codex already knows (`gpt-5.5`, say) keeps that Codex's own entry, reasoning levels and prompt included, and only its place in the picker comes from the proxy, while a model Codex does not know gets the plain entry Codex uses for an unknown `-m` slug, plus whichever reasoning levels its model group lists on `/model_group/info` the installed Codex can parse. Before launching, `lite codex` asks the installed Codex for its own list and then has it read the written file back (both through `codex debug models`), and when the fetch, either of those or the write fails (Codex releases older than 0.130 have no such command) it says so on stderr and launches with Codex's built-in catalog, leaving a rejected file in place.

Copilot CLI gets the proxy as its custom model provider, so `lite copilot` needs no GitHub login. Before handoff it fetches the chat models your key can use from the proxy's `/v1/models` and writes up to 50 of them, with the context window and output cap the listing gives, to a `litellm-providers-<hash>.json` file, named from its contents, in Copilot CLI's home (`~/.copilot`, or `COPILOT_HOME`), then points `COPILOT_PROVIDERS_CONFIG` at that file. Copilot CLI's `/model` picker then lists them as `litellm/<model>`, and you can switch between them without leaving the session. The file stops at 50 models because Copilot CLI repeats the whole list in every request it sends. When your key can use more, `lite copilot` says so, and `--model` still starts on any of them. Models past the 50 are added when a saved Copilot CLI session runs on one, so `/resume` keeps working, or when a custom agent (in Copilot CLI's home, or `.github/agents` or `.claude/agents` in your repo) or Copilot CLI's `settings.json` names one as `litellm/<model>`. A session another terminal starts on such a model after your launch needs a relaunch before you can resume it. The output cap only tells Copilot CLI when to summarize a long session, and is not sent as `max_tokens`. Beside it the file gives a context window of the prompt limit plus the output cap, so a model whose output cap is as large as its prompt limit still has room for the prompt. A model with no prompt limit in the listing gets no output cap. Generated files older than a week are removed on the next launch. The file holds no key. Copilot CLI reads the key through `printenv COPILOT_PROVIDER_API_KEY`, and the wrapper exports that variable for the session only. Copilot CLI will not start on a custom provider without a model, so when you name none `lite copilot` starts it on the first chat model in the listing. Pick another with `lite copilot --model my-proxy-model` or by exporting `COPILOT_MODEL`. You can write the proxy's own model name there, and the wrapper turns it into `litellm/my-proxy-model` for you, adding it to the file when the listing lacks it, as a model behind a wildcard route does. Requests land on the proxy's `/v1/chat/completions`. Copilot CLI ignores every `COPILOT_PROVIDER_*` variable once a providers file is named, so when you export one of them yourself (other than `COPILOT_PROVIDER_API_KEY_COMMAND`), for example `COPILOT_PROVIDER_TYPE=anthropic` to send `/v1/messages`, `COPILOT_PROVIDER_WIRE_API=responses` for `/v1/responses`, or `COPILOT_PROVIDER_MODEL_ID` to tell Copilot CLI which well-known model yours is, `lite copilot` writes no file and keeps Copilot CLI on the environment provider those variables tune. There it exports `COPILOT_PROVIDER_BASE_URL`, `COPILOT_PROVIDER_TYPE`, and your key as both `COPILOT_PROVIDER_API_KEY` and `COPILOT_PROVIDER_BEARER_TOKEN`, the `/model` picker lists no proxy models, and `COPILOT_MODEL` and `--model` take the proxy's own model name as is. Launches on Windows stay on the environment provider too, since Windows has no `printenv`, and so do launches of a Copilot CLI older than 1.0.113 or one whose `copilot --version` cannot be read, since those send no key for a providers file. `--model auto` or `COPILOT_MODEL=auto` starts on the first listed chat model unless the proxy lists a model named `auto`. If the proxy serves an `auto` it does not list, such as a hidden alias, start on it with `--model litellm/auto`. On the environment provider Copilot CLI refuses `auto` as a model name, so there a proxy model named `auto` needs another name. A `COPILOT_PROVIDER_API_KEY_COMMAND` or `COPILOT_PROVIDERS_CONFIG` you already export is left out of the launch, since Copilot CLI would use either one in place of the proxy and its key. When the list cannot be fetched, or with `--skip-verify`, export `COPILOT_MODEL` or pass `--model` yourself.

pi ignores base-URL environment variables entirely, so `lite pi` (kept out of the `lite --help` command listing for now, but fully functional) wires it up differently: before handoff it fetches the models your key can use from the proxy's `/v1/models` (plus each model's context window and output cap from `/model_group/info`, when available) and syncs them into a `litellm` provider entry in pi's `~/.pi/agent/models.json` (honoring `PI_CODING_AGENT_DIR`), then starts pi on that provider's first model via an injected `--model litellm/<id>`. Only that one provider entry is rewritten; the rest of the file, including any other custom providers, is left alone. The entry references the key as `$LITELLM_PROXY_API_KEY`, which the wrapper exports for the session, so the token itself never lands on disk and plain `pi` outside the wrapper simply shows the litellm models as unavailable. The entry also turns on pi's session header (`x-session-id`, sent by pi 0.80.7 and later), so every chat turn of one pi session shares one session id in the logs and sticks to one deployment when session affinity is on. A custom `pi --session-id` must be at least 8 letters, digits, `_`, or `-` for the proxy to read it. Your own flags come after the injected pin, so `lite pi --model litellm/<other-id>` wins, and inside the TUI the `/model` picker lists every synced litellm model.

Options (these belong to the wrapper, so put them before the agent's own flags):

- `--skip-verify`: Skip the pre-launch key check (useful offline or with non-standard auth).

To pin the model, pass the agent's own model flag (for example `lite claude --model my-proxy-model`, `lite codex -m my-proxy-model`, `lite copilot --model my-proxy-model`, or `lite pi --model my-proxy-model`), or export the variable the agent reads (`ANTHROPIC_MODEL` / `ANTHROPIC_SMALL_FAST_MODEL` for Claude Code, `COPILOT_MODEL` for Copilot CLI); the wrapper preserves anything you already have set. Whatever model the agent ends up requesting must exist on the proxy, since requests land on the proxy's `/v1/messages` (Anthropic) or `/v1/chat/completions` and `/v1/responses` (OpenAI) endpoints.

#### About the `lite login` credential

The token minted by `lite login` is a short-lived, per-session agent credential, not a managed virtual key. It is scoped to the user and team you authenticated as, inherits that user's and team's models and budgets, and is enforced on the proxy exactly like a virtual key on the same team (guardrails, routing, logging, spend). Spend is tracked against the shared team and user budgets, so running several agents (or logging in more than once) does not hand each session its own separate budget; they all draw down the same team/user allowance. There is no separate per-session cap, so sustained agent use is not capped at a small chat-session limit.

The credential is short-lived by design (default 24h, configurable via `LITELLM_CLI_JWT_EXPIRATION_HOURS`); run `lite login` again to refresh it, which also re-reads your latest team and user settings. It does not appear in the Keys UI and cannot be rotated or revoked mid-session. `lite auth print-token` (usable as Claude Code's `apiKeyHelper`) prints it without asking the proxy for its first 24 hours, or `LITELLM_CLI_JWT_EXPIRATION_HOURS` if you set it on the client. After that, `print-token` and `lite whoami` ask the proxy whether it still accepts the token, and `print-token` fails once the proxy rejects it. There is no silent renewal, so a long-running session needs a fresh `lite login` each time the proxy's token lifetime runs out. If the proxy's tokens last less than 24 hours, set the same `LITELLM_CLI_JWT_EXPIRATION_HOURS` on the client so `print-token` stops printing the token once it runs out. `lite up` still starts a new login once the token is older than that same client window. It copies the token into Claude Code's settings as a static key that it never renews, so a fresh login gives Claude Code the proxy's full token lifetime instead of whatever an old token has left. `lite claude`, `lite codex`, `lite opencode`, `lite copilot`, and `lite pi` work with it on a default deployment; `EXPERIMENTAL_UI_LOGIN` is not required. `lite login --pkce` is the exception to the re-login: it signs in through your system browser with OAuth authorization code and PKCE and stores a refresh token next to the key, so every `lite` command and `lite auth print-token` renew the key on their own shortly before it expires (with `--config-claude`, Claude Code runs `lite auth print-token` itself, so its key renews too), `lite whoami` shows when the current key expires, and `lite logout` revokes the refresh token on the proxy (it needs a proxy that serves `/.well-known/litellm-cli-auth`; see [Browser sign-in with PKCE](https://docs.litellm.ai/docs/proxy/cli_sso#browser-sign-in-with-pkce)). When a renewal is refused, for example after a `lite logout` run from another copy of the credential, the command prints why on stderr and, once the key has run out, tells you to run `lite login --pkce` again. Only the holder can end a `--pkce` session early, with `lite logout`; an admin has no button for it, but every renewal re-reads the user on the proxy, so deactivating the user or removing them from the team makes the next renewal fail and the key runs out within `LITELLM_CLI_JWT_EXPIRATION_HOURS`. On a proxy with more than one worker or replica, configure Redis (`litellm_settings.cache` with Redis `cache_params`, or `general_settings.coordination_redis`) so a refresh token stays single-use and `lite logout` holds on every worker; without Redis each worker keeps its own record. If you need a long-lived, rotatable key that shows up in the Keys UI, create a dedicated virtual key in the dashboard and pass it via `--api-key` or `LITELLM_PROXY_API_KEY` instead.

#### Choosing the team at login

When you belong to more than one team, `lite login` asks which team the credential is for, in the terminal for the default flow and on the browser consent page for `--pkce`. Name the team up front to skip the question:

```bash
lite login --team my-team-id-or-alias
# or once in your shell profile
export LITELLM_PROXY_TEAM=my-team-id-or-alias
export LITELLM_PROXY_LOGIN_PKCE=true
lite login
```

The value is compared exactly, including case, first against your team ids and then against your team aliases. An alias only counts when exactly one of your teams has it. With a match, the default flow signs in to that team without prompting, and the `--pkce` consent page opens with that team already chosen, so you still review it and click Approve. Without a match, including a team you are not a member of, you pick the team the same way as without the option. The default flow says the team was not found. The `--pkce` consent page gives no such sign, so the CLI prints the team you requested before it opens the browser and you should check the team on the page before you click Approve. After the sign-in it prints the team ID the login is for next to the team you requested. `--team` overrides `LITELLM_PROXY_TEAM`. For PKCE, `--pkce` / `--no-pkce` overrides `LITELLM_PROXY_LOGIN_PKCE`, which overrides `lite config set pkce`. When `lite up` or an agent command such as `lite claude` starts the login for you, a set `LITELLM_PROXY_LOGIN_PKCE` (`true` or `false`) also overrides the flow remembered from your previous login.

### Connect a Claude Subscription

A proxy admin can add a Claude subscription to LiteLLM with one command. Claude Code must be installed on the computer you run it from.

```bash
lite claude connect
```

It runs the official `claude setup-token`, which signs you in through your browser. LiteLLM reads the token Claude Code prints, stores it encrypted on the proxy as a `claude_subscription` credential, and adds three ordinary models on it: `claude-subscription-haiku` (Haiku 5.5), `claude-subscription-sonnet` (Sonnet 5.6) and `claude-subscription-opus` (Opus 5.6). If it cannot read the token, it asks you to paste it and hides what you type. Use `--paste` to skip the sign-in and paste a token made on another computer. The token is starred out in your terminal.

Because the token works like a password, `connect` and `reconnect` need an `https://` LiteLLM URL. Plain `http://` works only for a proxy on the same computer.

```bash
lite claude connect work --model claude-sonnet-5-6   # choose the name, and add a model under its own name instead
lite claude status                                   # list subscriptions, models and expiry
lite claude reconnect work                           # replace the token, keep the models
lite claude disconnect work                          # remove the credential and its models
```

- The `claude-subscription-*` names keep subscription traffic apart from Anthropic models the proxy already bills another way. Point a client at one of them, for example `lite claude --model claude-subscription-sonnet`
- Connect a second account under another name to share the same model names. The router then balances and fails over between them like any other deployments
- `--model NAME` serves the Claude model called NAME under that name, and a leading `anthropic/` stays in the name only. `--model NAME=CLAUDE_MODEL` serves another Claude model under NAME, as in `--model fast=claude-haiku-5-5`
- A name with its own model group beats a wildcard group such as `anthropic/*`. When `--model` takes a name that only a wildcard on other billing served, `connect` says that requests for it now go only to the subscription
- `connect` stops when one of its default names already uses another credential, so a subscription never joins an API key, Bedrock or Vertex group by accident. Pass `--model` to share a name on purpose
- A later LiteLLM version can point the default names at newer Claude models. Accounts already connected keep the model they were added with, and `status` shows it next to each name
- The token lasts one year and Claude Code offers no way to refresh it, so run `reconnect` before it expires. The date shown counts from when you connected, so a token pasted later can expire sooner
- `disconnect` does not revoke the token at Anthropic. Do that in your Claude account

LiteLLM sends the token as a plain Bearer token and does not present itself as Claude Code. Each request says it comes from LiteLLM. Haiku 5.5, Sonnet 5.6, Opus 5.6 and `claude-fable-5` all answered this way on a Claude subscription when this was written. Anthropic decides what a plan covers, so a model outside yours returns its error as is. Its terms also limit using or sharing a subscription outside its own apps, so check them before you connect one. For shared or production traffic use an Anthropic API key, Bedrock, Vertex AI or Microsoft Foundry.

To run Claude Code on your own subscription without storing a token, use `lite claude --subscription`. To pass one of the words above to Claude Code as a prompt, put `--` first, as in `lite claude -- status`.

### Route Every Claude Code Session Through the Proxy

`lite claude` wraps a single invocation, but `lite up` goes further: it patches `~/.claude/settings.json`, Claude Code's own config file, so that every Claude Code session started afterward -- from any terminal, launched normally with just `claude`, no wrapper needed -- routes through your LiteLLM proxy. It sets `env.ANTHROPIC_BASE_URL` to the proxy URL, `env.ENABLE_TOOL_SEARCH` to `true` and `env.CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY` to `1` when those keys are missing, writes the key it resolved (your fresh `lite login`, or an explicit `--api-key`) into `env.ANTHROPIC_AUTH_TOKEN` as a static token, drops any stray `ANTHROPIC_API_KEY` or `apiKeyHelper` so nothing fights that token, and leaves every other setting in the file untouched. It backs up the original file before patching it. Nothing here writes an `apiKeyHelper`: Claude Code would spawn `lite` (and its keychain check) on every credential refresh, so the key is copied in instead and `lite up` restores the file when it stops.

Two things need to already be true: you've run `lite login` (or passed a key), and the proxy is already reachable, since `lite up` does not start one for you.

```bash
lite login
litellm --config litellm/proxy/dev_config.yaml &
lite up
```

`lite up` runs in the foreground and blocks. Press Ctrl-C to stop it, which restores the original settings file and exits. If the process is ever killed uncleanly instead -- `kill -9`, a crash -- the settings file is left patched, and `lite down` is the manual recovery path: run it at any later point to restore from the same backup.

This is a one-time file patch and restore, not a live traffic interceptor. A Claude Code session already running before `lite up` started keeps whatever `ANTHROPIC_BASE_URL` and token it loaded at its own startup, and a session still running when `lite up` stops keeps routing through the proxy until it exits; only sessions *started* while the patch is in effect are affected, and only *new* sessions after a restore go back to Anthropic directly.

Cursor is not supported: it has no equivalent file-based config to hot-patch this way, since its model routing lives in its own app storage and is configured through its GUI.

#### Making It Permanent at Login

`lite up` holds its patch only for as long as it runs. To wire Claude Code up at login and leave it that way, pass `--config-claude` to `lite login`:

```bash
lite --base-url https://your-proxy.example.com login --config-claude
```

It writes the same settings `lite up` does, `env.ANTHROPIC_BASE_URL`, `env.ENABLE_TOOL_SEARCH`, `env.CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY`, and the key this login minted as `env.ANTHROPIC_AUTH_TOKEN`, but persistently: no foreground process to keep alive, and `lite unconfigure claude` restores what it changed (see below). Every other key in `~/.claude/settings.json` is preserved, the file is created if it does not exist, and it is written atomically with owner-only permissions. Plain `lite login` is unchanged; nothing happens to your Claude Code config unless you pass the flag

After a plain `lite login`, the key in the file is the login's own, so it expires with it (24h by default): run `lite login --config-claude` again after that, which rewrites the key in place. A `lite login --pkce --config-claude` writes an `apiKeyHelper` that runs `lite auth print-token` instead of the key. Claude Code runs it at startup and again once the key it got is five minutes old, and `print-token` renews the key from the stored refresh token before it expires, so Claude Code keeps working across days and asks for a browser sign-in only once the refresh token goes unused for 14 days. Each run is a full `lite` start, which takes a few seconds. The helper names `lite` by its absolute path, the one installed beside the Python running the login first, else the one found on your `PATH`, so when neither exists, or the login could not be saved for later commands, the key is written as for a plain login and the command says why. It also sets `env.ANTHROPIC_AUTH_TOKEN` to an empty string, which Claude Code reads as unset, so a token exported in your shell cannot win over the helper. The status line cannot run the helper, so in this mode it shows the routed model from the transcript but not the session's cost bars. A later plain `--config-claude` or `configure claude` replaces the helper with a static key. Like `lite up`, the flag refuses to run while a `lite up` session holds a backup, and tells you to run `lite down` first

#### Configuring Claude Code or Codex Once, With a Virtual Key

Run the setup wizard with your gateway URL and a long-lived virtual key:

```bash
lite configure --api-key sk-... --gateway-url https://your-proxy.example.com
```

Select Claude Code, Codex, or both, then choose a gateway model for each selected agent. The wizard validates the key and reads the models your key can access before changing settings. Start either configured agent normally with `claude` or `codex`; the gateway connection persists across terminals without a wrapper or exported API key

Your gateway, virtual key and model choice are saved separately from each agent's undo record. The command saves validated choices before applying them; if applying fails, `lite configure` retries those saved choices. Disconnecting keeps that setup so you can reconnect without repeating the wizard:

```bash
lite unconfigure
lite configure
```

`lite configure` reuses all saved setups for the current agent homes. Name an agent to reconnect only that one, such as `lite configure claude` or `lite configure codex`. Saved setup works without a terminal when the key and model are still valid

Run `lite reconfigure` to edit your choices with the saved values prefilled, or `lite reconfigure codex` to edit one agent. The agent picker selects which setups to edit; unchecked agents keep their settings. For Claude Code, choose its own default in the wizard or use `lite configure claude --default-model` to remove LiteLLM's model pin. Omitting `--model` keeps your saved choice

`lite unconfigure --forget` undoes settings it still owns and deletes the saved setups, including their saved keys. `lite unconfigure claude --forget` forgets only Claude Code. Both work after an earlier disconnect. Saved setup files have owner-only permissions and follow the same resolved config-file scope as the undo records, including `CLAUDE_CONFIG_DIR` and `CODEX_HOME`. A pending undo record remains available if an original credential could not safely be restored. If the undo record is missing, agent settings are left unchanged and the command asks you to remove any remaining gateway connection and key manually; forgetting the saved profile does not erase unowned agent settings

`--gateway-url` also accepts a deployment path prefix and a trailing `/v1`. `--base-url` is an alias. Current command-line or environment options override saved setup values. Otherwise an existing setup supplies its own gateway; first setup falls back to the saved CLI URL or prompts for one. Changing the gateway requires a key for that gateway, so an old saved key is never reused for a different destination

For a scripted setup, name the agent and model:

```bash
lite configure --gateway-url https://your-proxy.example.com codex --api-key sk-... --model my-coding-model
lite unconfigure codex
```

Codex setup requires an installed stable Codex version of [0.129.0 or newer](https://github.com/openai/codex/releases/tag/rust-v0.129.0), which prevents repository settings from redirecting requests carrying your saved key. Setup checks `codex --version` before fetching models or changing either selected agent's settings. Undo remains available without Codex installed

Codex setup updates `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`) with the selected model and a LiteLLM Responses provider. The gateway key lives in that provider's static Authorization header, in a file written atomically with owner-only permissions. Other providers, hooks, MCP servers and comments are preserved. A default profile selection is removed so it cannot override the gateway settings; its contents are preserved, and undo restores the selection. Explicit Codex flags and supported project settings still follow Codex's normal precedence

The Codex undo receipt is kept in a private `.litellm` directory beside the resolved config file. `lite unconfigure codex` restores only values still holding what configure wrote, preserving later edits. The provider URL and credential are restored together. Symlinks are followed and their targets become owner-only; keep these credential-bearing files out of version control

`lite configure claude` wires Claude Code up persistently with a long-lived virtual key, a pinned model and an undo, and `lite unconfigure claude` puts things back:

```bash
curl -fsSL https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/scripts/install.sh | sh
lite --base-url https://your-proxy.example.com configure claude --api-key sk-... --model claude-auto
claude
```

The key comes from `--api-key` (or `lite --api-key` / `LITELLM_PROXY_API_KEY`), or from this agent's saved setup, and is written into `env.ANTHROPIC_AUTH_TOKEN`; without one the command refuses, since a `lite login` credential expires within a day and keeping it fresh would mean Claude Code running `lite` through `apiKeyHelper` on every credential refresh. The command checks the key against `GET /v1/models`, then patches `~/.claude/settings.json`: `env.ANTHROPIC_BASE_URL`, the credential, and `env.ENABLE_TOOL_SEARCH` and `env.CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY` when those are missing, so Claude Code's `/model` picker lists the proxy's models (under `claude-router-<UTF-8 hex of the group name>` for a group whose id contains neither `claude` nor `anthropic`, since Claude Code lists only those) and you pick between them as usual. On first setup without a model choice, Claude Code keeps its own default model until you switch, so that id has to exist on the proxy for the first message to go through; `--model` (or the interactive prompt below) sets the model Claude Code starts on instead, as the top-level `model` key and as `env.ANTHROPIC_MODEL`, both of which have to be on `/v1/models` for the key. The second one matters for `claude -c` and `claude --resume`: a resumed session otherwise re-sends the model its transcript recorded, which behind an auto-router with `return_raw_model_name: true` is the tier model that answered, and a key scoped to the router alias gets a 403 for it; `ANTHROPIC_MODEL` outranks the transcript on resume. Nothing forces Claude Code's sub-agent or background tiers onto a proxy model, so those built-in ids need to exist on the proxy too; `lite autoroute start` is the mode that pins every tier to one group. Claude Code treats a name it does not know as an unknown model: it prints a one-line `unrecognized_model` note, assumes a 200k context window (the proxy appends `[1m]` for a group whose configured or known input window reaches 1M) and sends no thinking parameters for it, so name the group like a Claude model id to change that. The other credential slots (`env.ANTHROPIC_API_KEY`, a stale `env.ANTHROPIC_AUTH_TOKEN` or `apiKeyHelper`) are removed so they cannot fight the one written. Every other setting is preserved and the file is written atomically with owner-only permissions; if `settings.json` is a symlink into a dotfiles repository, the key is written through to that target and the command says so, so keep it out of version control

On first use, plain `lite configure` asks which agents to wire and which gateway model each starts on, picked from `/v1/models` with a type-to-filter prompt. Later runs validate and reapply the saved setups. All choices and selected config files are checked before the first settings write. If a later filesystem write fails, the output identifies each agent already configured and its undo command

What the command changed is recorded in `~/.litellm/claude_configure_state.json` (previous values plus fingerprints of what was written, never a second copy of the key). `lite unconfigure claude` restores each of those keys only if it still holds what `configure` wrote, so anything you changed since is left alone and named in the output; a `settings.json` or `env` object that only existed because of `configure` is removed again. Ownership moves only by a write: running `configure` again (a re-login is one) refreshes the record only for the keys its merge changed, keeps the original snapshot of a key that still holds what it wrote, and snapshots afresh a key you changed in between, so `unconfigure` brings back whatever the repeat displaced and never adopts your edit as its own. A credential (`env.ANTHROPIC_API_KEY`, `env.ANTHROPIC_AUTH_TOKEN`, `apiKeyHelper`) is put back only when the restored file points at the `ANTHROPIC_BASE_URL` it was captured next to; otherwise it stays removed, the output says which server it belonged to, and the receipt is kept so pointing the URL back and running `unconfigure` again finishes the job. It also undoes `lite login --config-claude`, which writes through the same path. Both refuse to run while a `lite up` or `lite autoroute start` session holds a backup, and that check comes before any request

#### Adding the Gateway's MCP Servers to Claude Code and Codex

`lite configure mcp` asks the gateway which MCP servers you can reach and writes one entry per server into Claude Code and Codex, so you do not register each one by hand:

```bash
lite --base-url https://your-proxy.example.com login
lite configure mcp
```

It only runs when you ask for it. Plain `lite configure` and `lite login` never touch MCP settings. The list comes from `GET /v1/mcp/server`, which returns the servers your key, team, or access groups grant plus any the gateway opens to every key (every server when the gateway sets `user_mcp_management_mode: view_all`), and each entry points at `<gateway>/<server alias, name, or id>/mcp`. A server whose name has a `/` is skipped with a note, since the gateway rejects non-admin keys on those names, as is one named `.`, `..`, or `sse`, or with a `,`, `?`, or `#` in it, whose URL the gateway would route beyond that one server. A server named after another API the gateway serves at that path, such as `openai`, `anthropic`, `gemini`, `cursor`, or `search`, is skipped too, since the gateway answers `<gateway>/<that name>/mcp` with that API and never reaches the MCP server. One named `scalar`, `swagger`, `ui`, or `_next` is skipped only while the gateway serves its own docs or dashboard page at that URL, which the command checks with one request that carries no key. Codex also skips names outside the ones it loads, which are letters, digits, `_`, and `-`, plus `.`, `:`, and `@` from [Codex 0.152.0](https://github.com/openai/codex/releases/tag/rust-v0.152.0). Claude Code entries go into the top-level `mcpServers` of `~/.claude.json` (`$CLAUDE_CONFIG_DIR/.claude.json` when that variable is set), which is its user scope, and Codex entries go into `[mcp_servers.<name>]` in `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`). Everything else in both files is kept, including comments in the TOML, and each file is replaced in one step with owner-only permissions. A file that cannot be parsed, or whose `mcpServers` / `mcp_servers` is not a table or is written inline or with dotted keys in the TOML, stops the command before either file is written. So does a `config.toml` that is not UTF-8, which `lite configure codex` and `lite unconfigure codex` refuse the same way, or one where a `[mcp_servers.<name>]` entry and its own sub-tables, such as `[mcp_servers.<name>.tools.<tool>]`, are split around other tables in a way the merge would lose an entry from. Keep each entry's sub-tables right below it. So does a `~/.claude.json` holding a number JSON cannot write back, such as `NaN`, `Infinity`, or `1e400`, when the run has an entry to write there

The credential follows what the command resolved. After `lite login` and without a key, no secret is written. Each entry gets a headers helper instead (`headersHelper` for Claude Code, `http_headers_helper` for Codex) that runs `lite auth print-token --mcp-headers` by its absolute path and prints `{"x-litellm-api-key": "Bearer <key>"}` each time the tool connects. The stored login is used only for the gateway it was issued for, which is `--gateway-url` / `--base-url` or `LITELLM_PROXY_URL` when given, else the `base_url` saved with `lite config`, else the login's own server. A plain `lite login` lapses after its lifetime (24h by default), and the entries then show as needing authentication until you run `lite login` again. Codex starts that command with a cleared environment, so on Linux it cannot reach a login kept in the desktop keyring, and on macOS and Windows it would not see `LITELLM_CLI_DISABLE_KEYRING`. In those two cases Codex is skipped with a note, and `--api-key` on Codex 0.149.0 or newer (or, on Linux, `lite login` with `LITELLM_CLI_DISABLE_KEYRING=1`) writes it. `lite login --pkce` renews itself, so its entries keep working. With an explicit long-lived virtual key the entries carry it as a static `x-litellm-api-key` header, and a Codex entry that read that header from an environment variable through `env_http_headers` loses that one mapping, since Codex applies it last and it would override the key just written:

```bash
lite configure mcp --api-key <key> --gateway-url https://your-proxy.example.com
```

`lite --api-key` and `LITELLM_PROXY_API_KEY` count as explicit too. The key is sent as `x-litellm-api-key`, never as `Authorization`, so a server that signs each user in with OAuth can still run its own sign-in

Run the command again whenever servers are added on the gateway. A rerun adds entries for names that are missing and refreshes an entry only when its `url` is the one this command writes, which is how it tells its own entries from yours. A refresh rewrites just the url and the `x-litellm-api-key` credential, so anything else you added to the entry, such as Codex `enabled = false` or another header, stays, though comments between the settings of a refreshed Codex entry are not kept. A comment after the entry's last setting is kept and stays below the entry, so a setting you commented out there ends up below the entry's sub-tables. A run from your `lite login` keeps an entry at that url as it is when the entry holds a static key, which is an `x-litellm-api-key` header, or for Codex the same in `env_http_headers`, so a key you or an earlier `--api-key` run put there is never swapped for your login. The output names it, and removing the entry or rerunning with `--api-key` and `--gateway-url` (for Codex, on 0.149.0 or newer) changes it. A run with `--api-key` does not read the gateway of your `lite login`, so pass `--gateway-url` unless `lite config` or `LITELLM_PROXY_URL` sets it. Any run, with a login or with `--api-key`, also keeps an entry at that url as it is when it sends an `Authorization` of its own, which is an `Authorization` header, or for Codex the same in `env_http_headers` or a `bearer_token_env_var`. The gateway reads a key in `x-litellm-api-key` as yours and can pass an `Authorization` beside it on to the MCP server, so this command never adds its key header to an entry whose `Authorization` may be a gateway key. The output names that entry, and removing it lets the next run write it again. Any run also keeps an entry at that url as it is when it runs a headers helper other than the `lite auth print-token --mcp-headers` command this writes, so your own helper is never replaced, and the output names that entry too. An entry with the same name and any other URL, or none, is left exactly as it is and named in the output, and a server that an entry of another name already points at by its URL is not added again (for Codex, only an entry under a name the installed release loads counts). Nothing is ever removed, and an entry you remove with `claude mcp remove <name>` or `codex mcp remove <name>` comes back on the next run while the gateway still lists it for you. To keep a Codex entry off, set `enabled = false` on it instead, which reruns keep

A tool that is not installed (no executable on your `PATH` and no config directory) is skipped and named in the output. Codex is looked up by full path in each folder your `PATH` lists, with empty entries skipped, which finds the same `codex` that `lite codex` starts, and `codex --version` runs the file found there. So a `codex` that a repository keeps in its own folder is never run unless your `PATH` lists that folder, for example as `.`. Codex is also skipped unless `codex --version` reports a stable release that honors the entry: [0.148.0 or newer](https://github.com/openai/codex/releases/tag/rust-v0.148.0) for a login, since older versions ignore `http_headers_helper`, and [0.149.0 or newer](https://github.com/openai/codex/releases/tag/rust-v0.149.0) for a virtual key, since older versions also send an entry's static headers to the sign-in service of a server that signs you in with OAuth

Both tools' new settings are staged beside the real files before either file is replaced, so when one tool's settings cannot be staged, on a read-only or full directory for example, the run stops with neither tool changed. Each file is read again right before it is replaced, and one that changed since the run first read it, because Claude Code or Codex saved its own settings in between, is left as it is with a note to run the command again. A settings file that is a symlink is written through the link, and with `--api-key` the output reminds you that the key now lives in the linked file. When two servers are listed under one name, one entry is written for it and the output says the other server gets none, since the gateway routes that name to a single server

#### Routed model and savings in the status line

`lite configure claude`, `lite login --config-claude`, `lite up` and `lite autoroute start` also install a status line (`~/.litellm/statusline.py`, registered as `statusLine` in `~/.claude/settings.json` unless you already run one) that shows which model the auto-router actually served the last turn and, once the proxy has recorded the session, what the session cost against the router's savings baseline:

```
Routed to: claude-haiku-4-5  -63% vs Claude Opus 5
claude-auto   ████████░░░░░░░░░░░░░░░░  $0.14
Claude Opus 5 ████████████████████████  $0.38
```

After the first response, the status line uses the latest routed model recorded by `GET /auto_router/session?session_id=...`, so it can show the tier model even when the transcript contains the router alias. If no session record is available, it falls back to Claude Code's transcript. Session records and costs are cached for five seconds under a per-user `$TMPDIR/litellm-statusline-<uid>` directory. The gateway records turns asynchronously, so the display can briefly lag a completed turn. Any virtual key may read its own sessions. The baseline is the priciest model in the router's hardest tier, the same counterfactual the auto-router's savings reports use. `lite unconfigure claude` removes the `statusLine` entry only while it still points at that script

After upgrading the CLI, run `lite configure claude` to refresh `~/.litellm/statusline.py` using the saved setup. If your setup predates saved profiles, supply the original gateway, key and model once. Package upgrades alone do not refresh this installed copy

`lite codex` registers the same script as a Codex `Stop` hook for the launch, so after each turn Codex prints the same block as a system message. Codex asks once to trust the hook; the answer is remembered for later launches.

### QA Complexity-Based Auto-Routing Against Your Real Proxy

`lite autoroute` lets you try LiteLLM's complexity-based auto-routing -- picking a cheaper or more expensive model depending on how complex a prompt looks -- against models your key already has access to on your real, running proxy, without editing that proxy's `config.yaml` and without any real request ever bypassing it. It builds a second, throwaway proxy locally that forwards every request back to your real proxy, and points Claude Code at that local proxy for the duration of the session.

#### Install the CLI

`lite autoroute start` builds and runs a throwaway litellm proxy locally, so unlike the rest of this CLI it needs the proxy server runtime, not just the thin `litellm[cli]` client. Install `litellm[proxy]` (which ships the `lite` command too) with a single curl command -- no existing Python tooling required, `uv` is bootstrapped automatically if missing:

```bash
curl -fsSL https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/scripts/install.sh | sh
```

To QA an unreleased branch or commit instead of the latest PyPI release, set `LITELLM_CLI_REF`:

```bash
curl -fsSL https://raw.githubusercontent.com/BerriAI/litellm/<branch-or-commit>/litellm/scripts/install.sh | \
  LITELLM_CLI_REF=<branch-or-commit> sh
```

The thin `litellm/scripts/install-cli.sh` installs only `litellm[cli]`, which is enough for `lite login`, `lite claude`, and `lite up`, but not for `lite autoroute start`; running it against a `litellm[cli]` install fails fast with a message telling you to install the proxy runtime.

Point the CLI at your real proxy and key before running any `lite model-groups` or `lite autoroute` command -- like every other command in this CLI, they read `LITELLM_PROXY_URL`/`LITELLM_PROXY_API_KEY` (or `--base-url`/`--api-key`), no `lite login` required:

```bash
export LITELLM_PROXY_URL=http://localhost:4000
export LITELLM_PROXY_API_KEY=sk-...
```

#### List Your Accessible Model Groups

```bash
lite model-groups list [--format table|json]
```

Lists the model groups your key can reach on the proxy, via `/model_group/info`, along with each group's mode (`chat`, `embedding`, etc.) and per-token pricing. Note this route needs management access; `lite autoroute configure` instead discovers models through `/v1/models`, so it works with a key scoped to just the AI API routes

#### Configure the Auto-Router

```bash
lite autoroute configure
```

An interactive wizard. It runs the same model-group discovery as above, splits the results into chat-capable and embedding-capable pools, and asks you to assign one or more models from the chat pool to each of the four complexity tiers -- SIMPLE, MEDIUM, COMPLEX, REASONING. Each tier's picker is a type-to-filter fuzzy search (fzf-style) rather than a scrollable numbered list, so it stays usable even with hundreds of model groups: type a substring to narrow the list, tab to toggle a model into the selection, enter to confirm (assigning more than one model to a tier is exactly when this matters -- complexity_router picks randomly among a tier's pool per request, and adaptive mode specifically depends on having more than one candidate to choose from). From there it optionally offers: classifying prompt complexity with an LLM (again picked from your discovered pool) instead of the free built-in heuristic scorer, semantic keyword matching for tier assignment (needs an embedding model from the pool), and adaptive (bandit-based) selection layered on top of tiering.

The wizard writes the result to `~/.litellm/autorouter/config.yaml` with `0600` permissions, since the file embeds your real proxy API key. Every model referenced anywhere in that config -- tier targets, the classifier model, the embedding model -- becomes its own `litellm_proxy/<model-name>` deployment whose `api_base` and `api_key` point back at your real proxy. That is the trick that keeps your real proxy's config untouched: every actual network call this generates, whether it is the routed completion, an LLM-classifier call, or an embedding call, forwards transparently through your real, already-running proxy with your real key.

You do not need to tell Claude Code to request `autorouter` by name yourself: `lite autoroute start` also sets the top-level `model` and `ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL` and `ANTHROPIC_DEFAULT_FABLE_MODEL` to `autorouter` in `~/.claude/settings.json` (and `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY` to `1` when missing, like every other wiring), so every one of Claude Code's own model tiers requests it directly regardless of `/model` or whatever it defaults to otherwise. (A bare `model_name: "*"` deployment looks like the obvious way to catch any request instead, but litellm's Router looks up auto-router deployments by the literal requested model string with no wildcard resolution, so a `"*"` entry would never actually match real traffic -- these env var overrides are what makes it work.)

You must run `configure` at least once before `start`; running `start` first fails with a clear error telling you to configure first.

#### Launch the Ephemeral Auto-Router Proxy

```bash
lite autoroute start
```

Starts a local, throwaway litellm proxy on `127.0.0.1:5483` (override with `--port`), running the config `configure` generated, with a self-issued API key baked in (your real proxy key never leaves the generated config -- it only appears there, forwarding to your real proxy). Both the port and the key are stable across runs: the key is minted once, persisted inside the generated config, and reused by every later `start` (and carried forward when you re-run `configure`), so anything you configured against one session keeps working in the next. If the port is already taken, `start` refuses with a clear error instead of silently moving to another one. It waits for the ephemeral proxy to report healthy, then patches `~/.claude/settings.json` the same way `lite up` does, except with a static `ANTHROPIC_AUTH_TOKEN` env var instead of an `apiKeyHelper`, since this key is self-issued rather than something needing SSO refresh. Any `claude` session started afterward, from any terminal, routes through the ephemeral proxy.

`lite autoroute start` runs in the foreground and streams the ephemeral proxy's own log file into your terminal, so you can watch its routing decisions -- which tier and model got picked for each request -- as you use Claude Code normally. Press Ctrl-C (or send SIGTERM) to stop it; this kills the child proxy process and restores your original Claude Code settings, in that order.

#### Recover From an Unclean Shutdown

```bash
lite autoroute stop
```

If the `lite autoroute start` process dies uncleanly -- `kill -9`, a crash -- rather than being stopped with Ctrl-C, `stop` is the manual recovery path: it kills any leftover ephemeral proxy process found via a recorded pid file and restores Claude Code's settings from whatever backup is on disk.

#### Example

```bash
lite autoroute configure
lite autoroute start
# use Claude Code as normal in another terminal; routing decisions stream live
lite autoroute stop   # only needed if `start` was killed uncleanly instead of Ctrl-C'd
```

The previous names, `lite autoroute up` and `lite autoroute down`, still work as hidden aliases of `start` and `stop`: each prints a deprecation notice on stderr and will be removed in a future release

#### Caveats

Adaptive mode's learned state does not persist across `lite autoroute start` sessions -- there is no local database, so every session starts adaptive selection cold. A Claude Code session already running before `start` ran, or still running when it stops, keeps whatever settings it loaded at its own startup; like `lite up`, this is a one-time file patch and restore, not a live traffic interceptor. Only Claude Code is supported, for the same reason as `lite up`: no other supported agent (for example Cursor) has an equivalent hot-patchable config file.

A session that outlives `start` (or is still running the moment you stop it) keeps sending requests, master key included, to that now-freed loopback port until you restart it. Once the ephemeral proxy process exits, nothing stops another local account on the same machine from binding that same port and receiving those requests instead -- and since the port is a fixed, predictable default and the master key is a static value that persists across sessions (unlike `lite up`'s `apiKeyHelper`, which is re-resolved per request), whoever receives them gets a live-looking token along with the prompt content. Restart any Claude Code session before you consider the machine clean, run `lite autoroute stop` promptly rather than leaving a stopped session's settings patched, and do not run `lite autoroute start` on a shared or multi-tenant host. To rotate the persisted key, delete the `master_key` line from `~/.litellm/autorouter/config.yaml`; the next `start` mints a fresh one (deleting the whole file works too, but then `configure` must be re-run first).

Do not run `lite up` and `lite autoroute start` at the same time. Each patches `~/.claude/settings.json` and keeps its own separate backup, with no coordination between them: whichever one you stop or crash out of last is the one whose backup gets restored, which can silently leave the *other* mode's settings (a static master key and a now-dead loopback URL, or a stale `apiKeyHelper`) active. Run `lite down` or `lite autoroute stop` (whichever applies) before switching to the other mode.

## Environment Variables

The CLI respects the following environment variables:

- `LITELLM_PROXY_URL`: Base URL of the proxy server
- `LITELLM_PROXY_API_KEY`: API key for authentication
- `LITELLM_PROXY_TEAM`: Team id or alias `lite login` signs in to, same as `lite login --team`
- `LITELLM_PROXY_LOGIN_PKCE`: Set to `true` or `false` to make `lite login` use, or not use, the PKCE browser sign-in, same as `--pkce` / `--no-pkce`

`LITELLM_PROXY_URL` takes precedence over a `base_url` stored via `lite config set`, and the `--base-url` option overrides both. See the Configuration section for the full precedence order.

## Examples

1. List all models in table format:

```bash
lite models list
```

2. Add a new model with parameters:

```bash
lite models add gpt-6.3-astra -p model=openai/gpt-6.3-astra -p api_key="$OPENAI_API_KEY" -p max_tokens=2048
```

3. Get model information in JSON format:

```bash
lite models info --format json
```

4. Update model parameters:

```bash
lite models update model-123 -p temperature=0.7 -i description="Updated model"
```

5. List all credentials in table format:

```bash
lite credentials list
```

6. Create a new credential for Azure:

```bash
lite credentials create azure-prod \
  --info '{"custom_llm_provider": "azure"}' \
  --values '{"api_key": "sk-123", "api_base": "https://prod.azure.openai.com"}'
```

7. Make a custom HTTP request:

```bash
lite http request POST /chat/completions \
  -j '{"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]}' \
  -H "X-Custom-Header:value"
```

8. User management:

```bash
# List users
lite users list

# Get user info
lite users get --id u1

# Create a user
lite users create --email a@b.com --role internal_user --alias "Alice" --team team1 --max-budget 100.0

# Delete users
lite users delete u1 u2
```

9. Import models from a YAML file (with filters):

```bash
# Only import models where the model name contains 'gpt'
lite models import models.yaml --only-models-matching-regex gpt

# Only import models with access group containing 'beta'
lite models import models.yaml --only-access-groups-matching-regex beta

# Combine both filters
lite models import models.yaml --only-models-matching-regex gpt --only-access-groups-matching-regex beta
```

## Error Handling

The CLI will display appropriate error messages when:

- The proxy server is not accessible
- Authentication fails
- Invalid parameters are provided
- The requested model or credential doesn't exist
- Invalid JSON is provided for credential creation
- Any other operation fails

For detailed debugging, use the `--debug` flag with any command.
