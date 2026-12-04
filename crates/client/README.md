# litellm-client

Typed Rust client for the LiteLLM gateway: the admin API (`/admin/v1`) and the data plane
(`/v1/models`, chat, sessions). It carries the gateway credentials in one place, refuses a
non-TLS remote, and returns the gateway's own error shapes.

The crate is built from the repository and is not published: publication waits for a ruling on
how `litellm-protocol` and `litellm-util` are released (see `docs/adrs/adr_045_client_publication_deferred.md`).

```rust
use litellm_client::{Auth, ClientBuilder};
use litellm_util::secret::SecretValue;

let client = ClientBuilder::new("https://gateway.example.com".parse()?)
    .auth(Auth::Bearer(SecretValue::new(key)))
    .build()?;
let models = client.data().models().await?;
```

Licensed under the MIT license.
