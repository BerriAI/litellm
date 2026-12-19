# Auth v2

Authenticates a fine-grained personal access token (`sk-pat-`) into one `Authenticated` object that carries its owner and its grants, authorizes each request against a small catalog, and hands the pipeline after authentication the `UserAPIKeyAuth` it still reads. Virtual keys, JWTs, session tokens, and the Rust auth core do not go through here

- An `Authenticated` exists only for a caller that authenticated. `authenticate` in `authentication.py` is the only thing that builds one, with a witness the module keeps private, and every failure is a value of another type
- Authentication and authorization are separate steps. Who you are is a 401, what you may do is a 403
- Deny by default. A route `authorization.py` does not name is `Unsupported` and gets a 403, for every HTTP method. A new route a token may call is one catalog entry there, with its scope
- Grants gate operations. The owner's current row gates everything inside an operation (model access, budgets, and rate limits), so a request has to pass both
- `inference.invoke` is a model call and nothing more. A request whose body asks the gateway itself to run MCP tools is a 403, wherever the body names them, and the caller handed downstream carries the MCP layer's `no-mcp-servers` opt-out, so tools the gateway adds on its own (a stored prompt, a deployment default, a guardrail) reach no MCP server either, since they would run with the owner's authority
- A token is held to every limit the owner's personal key is. `bridge.py` calls the same host steps the Rust core runs for a personal key before it serves (the request's end user, the model the request resolves to, and the budgets), and the checks after authentication run on the caller it hands over. A step the key path gains has to be added there
- A token is created only where the caller could create a personal key, under the same hooks, defaults, and caps, and is refused when that key would carry a limit a token cannot, such as an IP allowlist the caller's key hands down
- The role handed downstream is always `internal_user`. It is never read from the owner, so an admin's token is not an admin
- A token is bound to its owner's row, not only its id. It stores the row's creation time when it is minted, deleting a user deletes their tokens in the same transaction, and `authenticate` refuses a token whose owner row is not the one it was minted for, so a user created again with the same id inherits none
- Each rule lives here once. Nothing here is copied into the Rust core, and nothing outside this package builds an `Authenticated`
- These rules live in Python only for now, so a gateway that serves requests natively has to hand `sk-pat-` credentials to the Python host until they are ported to the Rust auth core
- `bridge.py` is the only module that touches the legacy pipeline. An unknown token, and a store that cannot answer, return `None` there so the request continues on the virtual key path with that path's own errors and database outage policy
