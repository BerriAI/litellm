# Auth v2

Authenticates a fine-grained personal access token (`sk-pat-`) into one `Authenticated` object that carries its owner and its grants, authorizes each request against a small catalog, and hands the pipeline after authentication the `UserAPIKeyAuth` it still reads. Virtual keys, JWTs, session tokens, and the Rust auth core do not go through here

- An `Authenticated` exists only for a caller that authenticated. `authenticate` in `authentication.py` is the only thing that builds one, with a witness the module keeps private, and every failure is a value of another type
- Authentication and authorization are separate steps. Who you are is a 401, what you may do is a 403
- Deny by default. A route `authorization.py` does not name is `Unsupported` and gets a 403, for every HTTP method. A new route a token may call is one catalog entry there, with its scope
- Grants gate operations. The owner's current row gates everything inside an operation (model access, budgets, and rate limits), so a request has to pass both
- The role handed downstream is always `internal_user`. It is never read from the owner, so an admin's token is not an admin
- A token is bound to its owner's row, not only its id. It stores the row's creation time when it is minted, deleting a user deletes their tokens in the same transaction, and `authenticate` refuses a token whose owner row is not the one it was minted for, so a user created again with the same id inherits none
- Each rule lives here once. Nothing here is copied into the Rust core, and nothing outside this package builds an `Authenticated`
- These rules live in Python only for now, so a gateway that serves requests natively has to hand `sk-pat-` credentials to the Python host until they are ported to the Rust auth core
- `bridge.py` is the only module that touches the legacy pipeline. An unknown token, and a store that cannot answer, return `None` there so the request continues on the virtual key path with that path's own errors and database outage policy
