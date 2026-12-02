# Realtime gateway

WebSocket pass-through to a provider's own realtime API. A client speaks the provider's wire format to the gateway, which adds the provider's key and relays every frame both ways as sent

- Expose a mountable Axum router. Client authentication, allowlists and `admit` belong to `gateway`, so this crate never reads a caller's credential and never forwards one upstream
- A provider is data in `provider.rs`: its paths, upstream origin and path, the variable its key is read from and how the key is sent. A new provider adds a variant there and nothing else
- Never read, rewrite, reorder or drop a frame in `relay.rs`. What a provider's frames mean, usage included, is read beside the relay, never in it
- The upstream handshake finishes before the client's 101, so a provider's refusal reaches the client as an HTTP answer with the provider's status
- The provider's key and base URL are read from the environment on every session, never kept in a field
