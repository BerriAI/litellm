# LiteLLM local trial stack

This stack runs the gateway with PostgreSQL and Redis on one machine so you can try it. It is not a production setup. PostgreSQL is a single node and the gateway is configured with `postgres.durability = "single_node_dev"`, so it does not give the synchronous durability guarantee the design requires (adr_013). Anything stored here can be lost. For a real deployment use the Helm chart in `deploy/helm/litellm` or one of the Terraform modules in `deploy/terraform`.

## Start

```sh
cp .env.example .env
```

Fill every value in `.env` using the commands in the comments. There are no default secrets, and `docker compose` stops with a message naming the first empty one. `LITELLM_IMAGE` must be a digest-pinned `litellm-server` image.

```sh
docker compose up -d
docker compose ps
```

The `db-init` service runs once to create the schema and exits. The `server` service waits for it to finish successfully. Running `docker compose up` again is safe, because `db-init` finds the database already initialized and exits 0 without running any statement.

The gateway listens on `127.0.0.1:4000`. It is the only published port. PostgreSQL and Redis are reachable only from inside the compose network. To reach the gateway from another machine, change the `ports` entry in `compose.yaml` and put a TLS terminator in front of it.

## Security settings

The `db-init` and `server` containers run as user 65532 with a read-only root filesystem, a `tmpfs` at `/tmp`, all capabilities dropped and `no-new-privileges`. The secrets reach the containers as environment variables, so anyone who can run `docker inspect` on this host can read them. The stack passes the database password inside a connection URL, which is why `POSTGRES_PASSWORD` must stay alphanumeric.

The images for PostgreSQL, Redis and the collector default to major version tags. For anything beyond a trial, set `POSTGRES_IMAGE`, `REDIS_IMAGE` and `OTEL_COLLECTOR_IMAGE` in `.env` to digest-pinned references.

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
