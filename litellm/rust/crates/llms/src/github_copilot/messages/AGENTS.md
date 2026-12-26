# rules

- The base and token come from the host's login, never from the call: a caller's `api_base` would receive the Copilot token
- Copilot's Messages route takes no text document source, so `documents.rs` sends each as a text block. A citation counts documents, so one that would point at the wrong document is refused or, with `drop_params`, no longer asked for
- `anthropic-beta` is never filtered: Copilot has no column in the beta header config, and an empty column would drop every beta
- The messages proxy headers replace the caller's own, since Copilot routes the call by them
- Python keeps per-user and GitHub App logins, whose session it attaches and refreshes before the call

# docs

- https://docs.github.com/en/copilot
