# Database settings to a pool endpoint

The crate has two layers, like `redis-resolve`

- `interpret` is the layer both hosts share: the final url a host connects with in, a `litellm_db::ConnectOptions` out, under the `Overlay` the host sets on top. It asks the server about TLS where it has to. The Python host calls it through `DatabaseEndpoint.resolve` in python-bridge, with the url Prisma connects with and the Rust share of the connection budget, so no endpoint rule lives in Python
- `resolve` is the gateway's own layer, one call like `redis-resolve`'s. It turns `general_settings` and the `DATABASE_*` variables into the writer and read replica locations and runs each through the same code as `interpret`. The Python host assembles its url in `litellm/proxy/db/db_url_settings.py` for Prisma, so only a Rust host calls this layer
- `resolve` takes the host's `SecretResolver`, the one type that reads the environment, the secret manager and OIDC. Python reads every `DATABASE_*` variable and both token auth toggles straight from `os.environ`, so they are read from `secrets.environment()`, which on the gateway is the process environment under the config's `environment_variables`. A name Python reads with `get_secret` goes through `secrets.get_secret`. Never read the environment by iterating it, because a secret manager cannot be listed
- An `Overlay` says, per limit, whether the host's value replaces what the url pins (`Rule::OverUrl`) or is only the default (`Rule::UnderUrl`). The gateway's writer puts the configured pool size, pool timeout, connect timeout and socket timeout over the url and its replica puts them under. The Python host puts only its connection share over the url. A connect timeout nothing sets is Prisma's 5s on both hosts, `PRISMA_CONNECT_TIMEOUT_SECONDS`

- The writer comes from `general_settings.database_url`, then `DATABASE_URL`, then `DATABASE_HOST`, `DATABASE_PORT`, `DATABASE_USER` or `DATABASE_USERNAME`, `DATABASE_PASSWORD`, `DATABASE_NAME` and `DATABASE_SCHEMA`. The read replica comes from `DATABASE_URL_READ_REPLICA`, then `DATABASE_HOST_READ_REPLICA` with each `*_READ_REPLICA` field falling back to the writer's variable. No writer means no database, which is `Ok(None)`
- No setting name is spelled twice. The `fields!` macro in `src/location.rs` declares `Fields` and asks for each field by name, `DATABASE_<FIELD>` for the writer and `DATABASE_<FIELD>_READ_REPLICA` for the replica, so a field is its variable and only the exact upper case name is read, like the proxy. An empty variable is unset. `Key` in `src/source/query.rs` is every url query key the crate reads, so a variant is its parameter, and `Query` holds the pairs a url wrote and reads a key as its last value that is not empty. The `general_settings` keys are typed fields of `litellm_config::GeneralSettings`. An error or an ignored setting takes its name from the field or the variant
- An `os.environ/` reference in the config is already resolved by `config-load` before this crate sees it, so nothing here strips the prefix
- Precedence follows `proxy_cli.py`. On the writer the configured pool size, pool timeout, connect timeout and socket timeout replace what the URL pins. On the replica what the URL pins wins. `max_idle_connection_lifetime` on a URL wins on both
- TLS is read in both dialects. libpq's `verify-full` and `sslrootcert` mean the same as Prisma's `sslmode=require` with `sslaccept=strict` and `sslcert`. libpq's `verify-ca` checks the chain without the hostname. Prisma has no such mode, so the Python host's rewrite for Prisma keeps it as `libpq_sslmode=verify-ca`, which Prisma discards and this crate reads. `sslmode=prefer` with strict verification asks the server once with a Postgres `SSLRequest` and pins `verify-full` or `disable`, and a server that cannot be reached counts as offering TLS
- The Prisma boundary hands Rust the url as the operator wrote it, with the `Setting` it came from. `quaint::connect_options` reads the parsed `DatabaseUrl`, keeps duplicate TLS keys, and returns each CA path with the server to pin it against before rendering. Text `DatabaseUrl::parse` refuses is returned as written by the bridge, so the client that reads it reports what is wrong
- Prisma's pool settings reach its url through `quaint::Overlay`, applied to the parsed url before the TLS rewrite: each pair is `Rule::OverUrl` or `Rule::UnderUrl`, and the server timeouts join `options` unless the url pins them in any spelling Postgres accepts. The CLI boot and `DatabaseURLSettings.apply_to_env` hand their params to it instead of editing the url
- Every url this crate writes goes through `render::write_url` from typed fields: lowercased host, IPv6 in brackets, credentials, database and query values encoded with one set (`NOT_UNRESERVED`), and no fragment
- The psycopg boundary hands Rust the url Prisma connects with and renders `libpq::ConnectOptions(&DatabaseUrl, Settled)`, which keeps the keys `Key::class` gives libpq and writes `sslmode` and `sslrootcert` again from the TLS the url settles on, through the same probe as the pool, so psycopg verifies what Prisma and the pool verify. Verification without a file is `sslrootcert=system`. Text that is a url the pool cannot read raises a message that carries none of it, since libpq echoes such a url, password included. proxy-extras without litellm, as in the standalone SQL work budget job, passes a url with no query through and refuses any other
- PgBouncer's server TLS is `pgbouncer::ConnectOptions`, built from a parsed `DatabaseUrl` with its own `Mode` reader, since PgBouncer's rule is not the shared one: it reads `sslcert` only, writes the CA line even without verification, passes `allow` through, and refuses a mode it does not know
- `pgbouncer::Plan` takes the parsed `DatabaseUrl` and writes the ini, the pooled url, and the auth file. The `[databases]` line reads the database, user and password from `Authority` and refuses a url without a database. The pooled url keeps the keys `Key::kept_on_pooled_url` names and unknown ones, and the bridge refuses text the pool cannot read
- libpq's `sslmode=require` with an `sslrootcert` checks only the chain, as `verify-ca` does. This crate checks the chain and the host there, a narrowing kept on purpose, because the Prisma rewrite gives quaint the same url as `sslaccept=strict`, which checks both, and every client must verify the same server the same way
- libpq's `sslmode=allow` (plaintext first, TLS if the server insists) reads as `prefer` on purpose. sqlx 0.9 connects `PgSslMode::Allow` in plaintext and never moves to TLS (`// FIXME: Implement ALLOW` in sqlx-postgres `src/connection/tls.rs`), so a pool given `Allow` is refused by a server that only accepts TLS, which Prisma and psycopg reach. `prefer` reaches every server `allow` reaches. Pass `Allow` once sqlx implements it
- A chain-only check takes a CA file. Verification against system roots includes the host. libpq spells those roots `sslrootcert=system`; quaint can name a file `system` with `sslcert`.
- Both dialects are read into one `Requested` at parse time. The last sslaccept verifies unless it says accept_invalid_certs, including a blank last value. A pinned Prisma key wins over its libpq counterpart. An unknown mode such as `allow` means `prefer` unless it asks for verification, in which case it requires TLS
- Only quaint's `sslmode=prefer&sslaccept=strict` and equivalent inputs such as a bare `sslrootcert` need a server answer. `probe::settle` sends one SSLRequest on TCP and treats an unreachable server as offering TLS. When Prisma retires, require verified TLS for these inputs and remove the probe
- `DatabaseUrl::parse` is the one read of a url's text and `settle(&DatabaseUrl)` the one way to a `Settled`. Every consumer projects from those two and names its source with a `Setting`, whose `Display` is the variable's name
- The pool projects its options from settled `Tls`. Any `?host=` is currently read as a Unix socket and settles as offered without asking, including a TCP override until the host fix
- An error names the setting it came from and never the URL, because the URL carries the password
- A setting the pool cannot carry is returned in `Database::ignored` for the host to log. Only a malformed value, a non-PostgreSQL scheme or a token auth toggle fails

## Which program defines what DATABASE_URL means

| Who reads DATABASE_URL | Program whose reading is the truth | How a match is proven |
| --- | --- | --- |
| Prisma (Python host) | quaint, which parses with the `url` crate | Read the rewritten url back with `Url::query_pairs` in a Rust test |
| Native pool (both hosts) | The same database, user and TLS Prisma reads from the same url | The same `url` crate parse, compared field by field |
| psycopg migrations | libpq `PQconninfoParse` | psycopg `conninfo_to_dict` on the rewritten url |
| PgBouncer | libpq for the upstream connection, PgBouncer for the ini | Parse the generated ini and the pooled url |
| The `options` value | The Postgres server (`pg_split_opts`, `ParseLongOption`) | Unit tests that cite the Postgres source |

Python's `urlsplit` is not in the table on purpose. It can be the old leg of a port PR's comparison, never the definition of a url's meaning.

When readers disagree, an operator's url is accepted only when every program that reads it in that deployment accepts it. The Python host always runs Prisma, so a url Prisma refuses (for example `postgresql://u@/db?host=/run/postgresql`, a socket url with no host, which libpq accepts) is refused there. The gateway follows the same rule, so it never accepts a config the Python proxy cannot boot with.

## Differences between the two hosts on purpose

| Setting | Python host | Rust gateway |
| --- | --- | --- |
| `IAM_TOKEN_DB_AUTH`, `AZURE_POSTGRESQL_AUTH` | Mints a token and refreshes it | `Error::TokenAuth`, since nothing in Rust mints one yet. The gateway logs it and runs without a pool |
| `sslidentity`, `sslpassword` | Read in Python and passed as `Overlay::client_identity`, PEM | The gateway passes none, so they are ignored with a warning and no client certificate is sent |
| `sslrootcert` holding several roots | Pinned down to the server's root, since Prisma takes one certificate | Passed as it is, since rustls trusts every certificate in the file |
| Configured statement, lock and idle-in-transaction timeouts | Appended to the `options` text unless a regex finds the setting there | Added unless the parsed `options` already set it, so a quoted setting still wins and an unreadable `options` still gets the timeouts |
| `DATABASE_DISABLE_PREPARED_STATEMENTS` with `pgbouncer=false` on the URL | The URL wins | Statements stay unnamed |
| `database_extra_connection_params`, `DATABASE_MAX_IDLE_CONNECTION_LIFETIME` | Read | Not read |
| A replica `connection_limit` that is not a positive integer | Left for Prisma to judge | `Error::Invalid` |
