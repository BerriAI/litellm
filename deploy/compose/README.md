# LiteLLM local trial stack

This stack runs the gateway with PostgreSQL and Redis on one machine so you can try it. It is not a production setup. PostgreSQL is a single node and the gateway is configured with `postgres.durability = "single_node_dev"`, so it does not give the synchronous durability guarantee the design requires (adr_013). Anything stored here can be lost. For a real deployment use the Helm chart in `deploy/helm/litellm` or one of the Terraform modules in `deploy/terraform`.

## Start

Generate the secret files. There are no default secrets and none is checked in (`secrets/` is git-ignored). Run this once in `deploy/compose`:

```sh
mkdir -m 700 secrets
openssl rand -base64 36 > secrets/litellm_master_key   # at least 32 characters
openssl rand -base64 32 > secrets/litellm_kek_k1       # base64 of 32 bytes; back it up, losing it loses every credential it wraps
openssl rand -hex 16 > secrets/litellm_drain_token     # at least 16 characters
openssl rand -hex 24 > secrets/postgres_password       # letters and digits only, it goes inside a URL
printf 'postgres://litellm:%s@postgres:5432/litellm\n' "$(cat secrets/postgres_password)" > secrets/litellm_pg_url
chmod 444 secrets/*
```

`docker compose` refuses to start while a secret file is missing, and the gateway exits at startup when one is empty.

`compose.yaml` names every image directly with an exact tag and reads nothing from the environment or an env file. The gateway image is `litellm-server:0.1.0`, the workspace version; build it from the repository root with `docker build --file deploy/docker/Dockerfile --tag litellm-server:0.1.0 .` (the Dockerfile takes its base image digests as build arguments). To run another gateway build, or digest-pinned third-party images, put the image references in an override file and pass both files:

```yaml
# override.yaml
services:
  db-init:
    image: registry.example.com/litellm-server@sha256:<digest>
  server:
    image: registry.example.com/litellm-server@sha256:<digest>
```

```sh
docker compose -f compose.yaml -f override.yaml up -d
```

Without an override:

```sh
docker compose up -d
docker compose ps
```

The `db-init` service runs once to create the schema and exits. The `server` service waits for it to finish successfully. Running `docker compose up` again is safe, because `db-init` finds the database already initialized and exits 0 without running any statement.

The gateway listens on `127.0.0.1:4000`. It is the only published port. PostgreSQL and Redis are reachable only from inside the compose network. To reach the gateway from another machine, change the `ports` entry in `compose.yaml` and put a TLS terminator in front of it.

## Security settings

The `db-init` and `server` containers run as user 65532 with a read-only root filesystem, a `tmpfs` at `/tmp`, all capabilities dropped and `no-new-privileges`. No secret reaches a container as an environment variable, so `docker inspect` does not show one. Docker mounts each file read-only at `/run/secrets/<name>` and only into the services that list it: the gateway reads `litellm_pg_url`, `litellm_kek_k1`, `litellm_master_key` and `litellm_drain_token` through `secret://file/run/secrets/<name>` references in its bootstrap configuration, and PostgreSQL reads `postgres_password` through `POSTGRES_PASSWORD_FILE`. The files are mode 0444 so the non-root gateway user and the PostgreSQL user can read them; the `secrets/` directory is mode 0700 so other users on this host cannot. `litellm_pg_url` holds the database password inside the connection URL, which is why the password must stay alphanumeric and why both files must change together.

The images for PostgreSQL (`postgres:16.6`), Redis (`redis:7.4.1`) and the collector (`otel/opentelemetry-collector:0.114.0`) are pinned to exact tags. For anything beyond a trial, pin them by digest in an override file as shown above.

## Shutdown

`stop_grace_period` is 150 seconds. With the default settings the gateway needs up to 100 seconds to stop (130 with drain enabled), and Docker's own default of 10 seconds would kill it in the middle of a graceful stop.

## Observability profile

```sh
docker compose --profile observability up -d
```

This adds an OpenTelemetry collector that accepts OTLP on ports 4317 and 4318 inside the network and prints what it receives. The current bootstrap configuration has no `[telemetry.otlp]` section yet, so the gateway does not send anything to it until that lands.

## Stop

```sh
docker compose down
```

Add `-v` to also delete the PostgreSQL volume.
