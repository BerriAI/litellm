# Database URL TLS keywords

The references are [PostgreSQL 18 libpq](https://www.postgresql.org/docs/18/libpq-connect.html#LIBPQ-PARAMKEYWORDS) and [quaint in the Prisma 5.4.2 engine](https://github.com/prisma/prisma-engines/blob/ac9d7041ed77bcc8a8dbd2ab6616b39013829574/quaint/src/connector/postgres.rs#L361-L399).

| Keyword | Reader and boundary behavior |
| --- | --- |
| `sslmode` | Both dialects. The pool reads disable, prefer, require, verify-ca, and verify-full. It uses prefer for unverified allow. Prisma narrows chain-only verification to hostname verification. |
| `sslrootcert` | libpq CA file or system roots. A bare root requests verification if TLS is offered. With require it checks the hostname. PgBouncer needs a file for verification. |
| `sslaccept` | quaint. The final value wins. Only accept_invalid_certs disables verification. |
| `sslcert` | A quaint CA or libpq client certificate. An explicit key identifies libpq identity. Without a key, a libpq-only TLS option such as sslsni and no quaint-specific evidence identifies the client certificate. Shared settings and historical paired CA overrides retain their quaint meaning. |
| `sslkey` | libpq client key. psycopg receives it. The pool, Prisma, and PgBouncer cannot load this identity. |
| `sslidentity`, `sslpassword` | quaint PKCS#12 path and password. Python loads the identity for its pool. PgBouncer refuses the identity and the Rust gateway reports it as ignored. libpq uses sslpassword for its private key. |
| `channel_binding` | psycopg receives it. The pool and PgBouncer refuse a final recognized require. quaint also reads it and passes it to its PostgreSQL client. |
| `sslcrl`, `sslcrldir`, `sslsni`, `ssl_min_protocol_version`, `ssl_max_protocol_version`, `sslcompression`, `sslnegotiation`, `sslcertmode`, `requirepeer` | libpq keywords preserved for psycopg. No corresponding field in the pool, quaint, or PgBouncer TLS projection. |
| `requiressl`, `sslkeylogfile` | Unrepresented. The first is a deprecated alias. The second allows writing session keys to a file. |
| `host` | A path is a Unix socket directory and anything else is one TCP host on the url's port, as libpq reads it. Postgres offers no TLS on a socket, so a check only if TLS is offered connects without TLS there, and an explicit require stays required. The pool refuses a host list. |
| `gssencmode` | Passed to psycopg. GSS encryption is independent of TLS. The TLS model does not represent it. |

The cases in `tests/tls_contract.rs` use a missing rendering or pool mode for a refused request. Verification without a CA file uses system trust and checks the hostname. The reader remains after the temporary writers retire. Remove the corresponding round-trip checks with each writer.
