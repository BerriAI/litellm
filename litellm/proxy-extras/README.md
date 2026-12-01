Additional files for the proxy. Reduces the size of the main litellm package.

This package ships the proxy’s PostgreSQL migrations. The proxy applies them with LiteLLM’s Rust migration engine, which connects to PostgreSQL itself.

To install, run:

```bash
uv add litellm-proxy-extras
```
OR 

```bash
uv tool install 'litellm[proxy]' # installs litellm-proxy-extras and other proxy dependencies
```

To use the migrations, run:

```bash
litellm --use_prisma_migrate
```
