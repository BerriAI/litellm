# Tokenizer golden fixtures

Copied verbatim from `REF/rs/token-counter-fast/tests/fixtures/{o200k,cl100k}/texts.jsonl`
(`litellm-rust/crates/token-counter-fast/tests/fixtures/`), reference commit `a713ed6bab`.

Each line is `{"text", "tokens", "pieces"}`. `tokens` was produced by Python tiktoken as
`tiktoken.get_encoding(name).encode(text, disallowed_special=()).__len__()` (see that
directory's `generate.py`), i.e. special-token spellings are counted as ordinary text.
Only `text` and `tokens` are used here.
