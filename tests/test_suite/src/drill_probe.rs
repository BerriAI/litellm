//! The measuring side of the disaster-recovery drills (design §13.1, ADR-029). `timeline` polls
//! `/health/ready` and one billed canary request at a fixed interval and writes a timeline the
//! RTO is computed from (`xtask::drill::rto_from_timeline`); `ledger-check` reads the ledger of the
//! recovered database and reports every way the RPO promise can be broken. The ledger check only
//! reads, and its target must pass `xtask::drill::check_target`. No secret is ever printed.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::header::{AUTHORIZATION, CONTENT_TYPE};
use http::{Method, Request};
use ipnet::IpNet;
use litellm_infra_http::{HttpClients, HttpConfig, OutboundClient, PoolKey, TlsProfile, UrlPolicy};
use litellm_infra_postgres::ids::to_uuid;
use rust_decimal::Decimal;
use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use ulid::Ulid;
use url::{Host, Url};
use uuid::Uuid;
use xtask::drill::{TimelineRow, check_target};

use crate::SupportError;
use crate::browser::exchange;

pub const USAGE: &str = "usage: drill_probe timeline --gateway <url> --duration <dur> --out <tsv> \
--canary-body <file> --canary-key-file <file> [--interval <dur>] [--acked-out <tsv>] [--canary-path <path>]\n       \
drill_probe ledger-check --db-url <url> --attestation <file> --confirm <database> --acked <tsv> \
[--expected-uncertain <tsv>]";

/// Polling interval of `timeline` when `--interval` is not given.
pub const DEFAULT_INTERVAL: Duration = Duration::from_millis(100);
/// Path of the billed canary request when `--canary-path` is not given.
pub const DEFAULT_CANARY_PATH: &str = "/v1/chat/completions";
/// Longest one probe request may take; a hung gateway is a failed sample, not a hung probe.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_ID_PREFIX: &str = "req_";

fn usage() -> SupportError {
    SupportError::Fixture(USAGE.to_owned())
}

/// Splits `flags` into `--name value` pairs; only `allowed` names, each at most once.
fn flag_map(flags: &[String], allowed: &[&str]) -> Result<BTreeMap<String, String>, SupportError> {
    let mut map = BTreeMap::new();
    let mut iter = flags.iter();
    while let Some(flag) = iter.next() {
        let value = iter.next().ok_or_else(usage)?;
        if !allowed.contains(&flag.as_str()) || map.insert(flag.clone(), value.clone()).is_some() {
            return Err(usage());
        }
    }
    Ok(map)
}

fn parse_duration(value: &str) -> Result<Duration, SupportError> {
    humantime::parse_duration(value)
        .ok()
        .filter(|duration| !duration.is_zero())
        .ok_or_else(usage)
}

/// Parsed command line of `drill_probe timeline`.
#[derive(Clone)]
pub struct TimelineArgs {
    pub gateway: Url,
    pub duration: Duration,
    pub interval: Duration,
    pub out: PathBuf,
    pub acked_out: Option<PathBuf>,
    pub canary_body: PathBuf,
    pub canary_key_file: PathBuf,
    pub canary_path: String,
}

impl TimelineArgs {
    pub fn parse(flags: &[String]) -> Result<TimelineArgs, SupportError> {
        let mut map = flag_map(
            flags,
            &[
                "--gateway",
                "--duration",
                "--interval",
                "--out",
                "--acked-out",
                "--canary-body",
                "--canary-key-file",
                "--canary-path",
            ],
        )?;
        let mut take = |name: &str| map.remove(name);
        let required = |value: Option<String>| value.ok_or_else(usage);
        Ok(TimelineArgs {
            gateway: Url::parse(&required(take("--gateway"))?)?,
            duration: parse_duration(&required(take("--duration"))?)?,
            interval: take("--interval")
                .map(|value| parse_duration(&value))
                .transpose()?
                .unwrap_or(DEFAULT_INTERVAL),
            out: required(take("--out"))?.into(),
            acked_out: take("--acked-out").map(PathBuf::from),
            canary_body: required(take("--canary-body"))?.into(),
            canary_key_file: required(take("--canary-key-file"))?.into(),
            canary_path: take("--canary-path").unwrap_or_else(|| DEFAULT_CANARY_PATH.to_owned()),
        })
    }
}

/// One round of both probes. A transport failure is status `0`.
async fn sample(
    client: &OutboundClient,
    args: &TimelineArgs,
    body: &str,
    key: &str,
) -> Result<(u16, u16, Option<String>), SupportError> {
    let ready_url = args.gateway.join("health/ready")?;
    let canary_url = args
        .gateway
        .join(args.canary_path.trim_start_matches('/'))?;
    let ready = request(Method::GET, &ready_url, None, Bytes::new())?;
    let canary = request(
        Method::POST,
        &canary_url,
        Some(key),
        Bytes::from(body.to_owned()),
    )?;
    let (ready, canary) = tokio::join!(exchange(client, ready), exchange(client, canary));
    let ready = ready.map_or(0, |(status, _, _)| status.as_u16());
    // The body is read to the end by `exchange`: a billed stream is acknowledged only when it
    // finished, so a body that breaks off is a failed sample.
    let (canary_status, request_id) = match canary {
        Ok((status, headers, _)) => {
            let id = headers
                .get("x-request-id")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            (status.as_u16(), id)
        }
        Err(_) => (0, None),
    };
    Ok((ready, canary_status, request_id))
}

/// One probe request; a canary carries the key as a bearer token and a JSON body.
fn request(
    method: Method,
    url: &Url,
    bearer: Option<&str>,
    body: Bytes,
) -> Result<Request<Bytes>, SupportError> {
    let mut builder = Request::builder().method(method).uri(url.as_str());
    if let Some(key) = bearer {
        builder = builder
            .header(AUTHORIZATION, format!("Bearer {key}"))
            .header(CONTENT_TYPE, "application/json");
    }
    builder
        .body(body)
        .map_err(|error| SupportError::Command(format!("probe request: {error}")))
}

/// The probe talks to the gateway under test, which runs on this host or at the address its URL
/// names; no other internal network is reachable through it.
fn gateway_policy(gateway: &Url) -> UrlPolicy {
    let mut nets = vec![
        IpNet::from(IpAddr::V4(Ipv4Addr::LOCALHOST)),
        IpNet::from(IpAddr::V6(Ipv6Addr::LOCALHOST)),
    ];
    match gateway.host() {
        Some(Host::Ipv4(ip)) => nets.push(IpNet::from(IpAddr::V4(ip))),
        Some(Host::Ipv6(ip)) => nets.push(IpNet::from(IpAddr::V6(ip))),
        Some(Host::Domain(_)) | None => {}
    }
    UrlPolicy::with_allowed(nets)
}

/// Polls until `duration` has passed and writes one timeline row per round to `args.out`. A
/// canary that succeeded with an `x-request-id` is an acknowledged billed request, written to
/// `args.acked_out` for `ledger-check`. Returns the number of rounds.
pub async fn run_timeline(args: &TimelineArgs) -> Result<u64, SupportError> {
    let body = std::fs::read_to_string(&args.canary_body)?;
    let key = std::fs::read_to_string(&args.canary_key_file)?;
    let key = key.trim();
    let clients = HttpClients::new(HttpConfig {
        request_timeout: PROBE_TIMEOUT,
        ..HttpConfig::default()
    })?;
    let origin = PoolKey::origin_of(&args.gateway)
        .ok_or_else(|| SupportError::Command("the gateway url has no host or port".to_owned()))?;
    let client = clients.client(
        PoolKey {
            purpose: "drill-probe".to_owned(),
            origin,
            tls: TlsProfile::Default,
            credential: None,
        },
        gateway_policy(&args.gateway),
    )?;
    let mut out = std::fs::File::create(&args.out)?;
    let mut acked = args
        .acked_out
        .as_deref()
        .map(std::fs::File::create)
        .transpose()?;
    let started = Instant::now();
    let mut tick = tokio::time::interval(args.interval);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut rounds = 0u64;
    while started.elapsed() < args.duration {
        tick.tick().await;
        let at = started.elapsed();
        let (ready, canary, request_id) = sample(&client, args, &body, key).await?;
        let row = TimelineRow {
            at_ms: u64::try_from(at.as_millis()).unwrap_or(u64::MAX),
            ready,
            canary,
        };
        writeln!(out, "{}", row.to_line())?;
        if let (Some(file), Some(id), true) = (acked.as_mut(), request_id, row.healthy()) {
            writeln!(file, "{id}")?;
        }
        rounds += 1;
    }
    Ok(rounds)
}

/// Parses the request ids a client acknowledged: one `req_<ULID>` per line, blank lines ignored.
pub fn parse_request_ids(text: &str) -> Result<Vec<Uuid>, SupportError> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| {
            line.strip_prefix(REQUEST_ID_PREFIX)
                .and_then(|ulid| Ulid::from_str(ulid).ok())
                .map(to_uuid)
                .ok_or_else(|| SupportError::Fixture(format!("`{line}` is not a request id")))
        })
        .collect()
}

/// One way the ledger of a recovered database breaks the RPO or the reservation promises.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerFinding {
    /// A request the client saw succeed has no operation in the ledger.
    AckedWithoutOperation { request_id: Uuid },
    /// A request the client saw succeed has no settled, uncertain or async-pending operation, or
    /// still has an operation that was never settled.
    AckedNotSettled {
        request_id: Uuid,
        states: Vec<String>,
    },
    /// More than one usage event for one operation.
    DoubleSettlement { operation_id: Uuid, events: i64 },
    /// `budget_accounts.reserved` differs from the sum of its held reservations.
    ReservedMismatch {
        account_id: Uuid,
        account_reserved: Decimal,
        held: Decimal,
    },
    /// A reservation is still held for a settled or cancelled operation.
    HeldOnTerminalOperation { operation_id: Uuid, state: String },
    /// An `uncertain` operation the drill did not expect.
    UnexpectedUncertain {
        operation_id: Uuid,
        request_id: Uuid,
    },
}

impl fmt::Display for LedgerFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AckedWithoutOperation { request_id } => {
                write!(f, "acked_without_operation request_id={request_id}")
            }
            Self::AckedNotSettled { request_id, states } => write!(
                f,
                "acked_not_settled request_id={request_id} states={}",
                states.join(",")
            ),
            Self::DoubleSettlement {
                operation_id,
                events,
            } => write!(
                f,
                "double_settlement operation_id={operation_id} events={events}"
            ),
            Self::ReservedMismatch {
                account_id,
                account_reserved,
                held,
            } => write!(
                f,
                "reserved_mismatch account_id={account_id} reserved={account_reserved} held={held}"
            ),
            Self::HeldOnTerminalOperation {
                operation_id,
                state,
            } => write!(
                f,
                "held_on_terminal_operation operation_id={operation_id} state={state}"
            ),
            Self::UnexpectedUncertain {
                operation_id,
                request_id,
            } => write!(
                f,
                "unexpected_uncertain operation_id={operation_id} request_id={request_id}"
            ),
        }
    }
}

/// States of an acknowledged request that are an acceptable outcome.
const SETTLED_OUTCOMES: [&str; 3] = ["settled", "uncertain", "async_pending"];
/// States an operation must have left once recovery ran.
const OPEN_STATES: [&str; 2] = ["reserved", "dispatched"];

async fn acked_findings(pool: &PgPool, acked: &[Uuid]) -> Result<Vec<LedgerFinding>, SupportError> {
    let rows = sqlx::query!(
        r#"SELECT r.request_id AS "request_id!", o.state AS "state?", a.final_state AS "final_state?"
             FROM unnest($1::uuid[]) AS r(request_id)
             LEFT JOIN billing_operations o ON o.request_id = r.request_id
             LEFT JOIN billing_operations_archive a ON a.request_id = r.request_id"#,
        acked
    )
    .fetch_all(pool)
    .await?;
    let mut states: BTreeMap<Uuid, BTreeSet<String>> = BTreeMap::new();
    for row in rows {
        let entry = states.entry(row.request_id).or_default();
        entry.extend(row.state);
        entry.extend(row.final_state);
    }
    let mut findings = Vec::new();
    for request_id in acked.iter().copied().collect::<BTreeSet<_>>() {
        let seen = states.remove(&request_id).unwrap_or_default();
        if seen.is_empty() {
            findings.push(LedgerFinding::AckedWithoutOperation { request_id });
            continue;
        }
        let settled = seen.iter().any(|s| SETTLED_OUTCOMES.contains(&s.as_str()));
        let open = seen.iter().any(|s| OPEN_STATES.contains(&s.as_str()));
        if !settled || open {
            findings.push(LedgerFinding::AckedNotSettled {
                request_id,
                states: seen.into_iter().collect(),
            });
        }
    }
    Ok(findings)
}

/// Every finding of the ledger in `pool`: each acknowledged request has an operation and a
/// settled, uncertain or async-pending outcome, no operation has two usage events, every budget
/// account's reserved total equals its held reservations and no reservation is held for a
/// terminal operation. An `uncertain` operation whose request is not in `expected_uncertain` is a
/// finding too.
pub async fn ledger_check(
    pool: &PgPool,
    acked: &[Uuid],
    expected_uncertain: &[Uuid],
) -> Result<Vec<LedgerFinding>, SupportError> {
    let mut findings = acked_findings(pool, acked).await?;
    let doubles = sqlx::query!(
        r#"SELECT operation_id AS "operation_id!", count(*) AS "events!"
             FROM spend_events WHERE kind = 'usage'
            GROUP BY operation_id HAVING count(*) > 1
            ORDER BY operation_id"#
    )
    .fetch_all(pool)
    .await?;
    findings.extend(
        doubles
            .into_iter()
            .map(|row| LedgerFinding::DoubleSettlement {
                operation_id: row.operation_id,
                events: row.events,
            }),
    );
    let mismatches = sqlx::query!(
        r#"SELECT a.id AS "account_id!", a.reserved AS "account_reserved!", COALESCE(h.held, 0) AS "held!"
             FROM budget_accounts a
             LEFT JOIN (SELECT account_id, sum(amount) AS held
                          FROM budget_reservations WHERE state = 'held'
                         GROUP BY account_id) h ON h.account_id = a.id
            WHERE a.reserved <> COALESCE(h.held, 0)
            ORDER BY a.id"#
    )
    .fetch_all(pool)
    .await?;
    findings.extend(
        mismatches
            .into_iter()
            .map(|row| LedgerFinding::ReservedMismatch {
                account_id: row.account_id,
                account_reserved: row.account_reserved,
                held: row.held,
            }),
    );
    let held_on_terminal = sqlx::query!(
        r#"SELECT o.id AS "operation_id!", o.state AS "state!"
             FROM budget_reservations r JOIN billing_operations o ON o.id = r.operation_id
            WHERE r.state = 'held' AND o.state IN ('settled', 'cancelled')
            GROUP BY o.id, o.state ORDER BY o.id"#
    )
    .fetch_all(pool)
    .await?;
    findings.extend(held_on_terminal.into_iter().map(|row| {
        LedgerFinding::HeldOnTerminalOperation {
            operation_id: row.operation_id,
            state: row.state,
        }
    }));
    let uncertain = sqlx::query!(
        r#"SELECT id AS "operation_id!", request_id AS "request_id!"
             FROM billing_operations WHERE state = 'uncertain' ORDER BY id"#
    )
    .fetch_all(pool)
    .await?;
    findings.extend(
        uncertain
            .into_iter()
            .filter(|row| !expected_uncertain.contains(&row.request_id))
            .map(|row| LedgerFinding::UnexpectedUncertain {
                operation_id: row.operation_id,
                request_id: row.request_id,
            }),
    );
    Ok(findings)
}

/// Parsed command line of `drill_probe ledger-check`.
#[derive(Clone)]
pub struct LedgerCheckArgs {
    pub db_url: Url,
    pub attestation: PathBuf,
    pub confirm: String,
    pub acked: PathBuf,
    pub expected_uncertain: Option<PathBuf>,
}

impl LedgerCheckArgs {
    pub fn parse(flags: &[String]) -> Result<LedgerCheckArgs, SupportError> {
        let mut map = flag_map(
            flags,
            &[
                "--db-url",
                "--attestation",
                "--confirm",
                "--acked",
                "--expected-uncertain",
            ],
        )?;
        let mut take = |name: &str| map.remove(name);
        let required = |value: Option<String>| value.ok_or_else(usage);
        Ok(LedgerCheckArgs {
            db_url: Url::parse(&required(take("--db-url"))?)?,
            attestation: required(take("--attestation"))?.into(),
            confirm: required(take("--confirm"))?,
            acked: required(take("--acked"))?.into(),
            expected_uncertain: take("--expected-uncertain").map(PathBuf::from),
        })
    }
}

fn read_ids(path: &Path) -> Result<Vec<Uuid>, SupportError> {
    parse_request_ids(&std::fs::read_to_string(path)?)
}

/// Runs `ledger-check` against the database of `args` once its target policy passed.
pub async fn run_ledger_check(args: &LedgerCheckArgs) -> Result<Vec<LedgerFinding>, SupportError> {
    check_target(&args.db_url, &args.attestation, &args.confirm)?;
    let acked = read_ids(&args.acked)?;
    let expected = args
        .expected_uncertain
        .as_deref()
        .map(read_ids)
        .transpose()?
        .unwrap_or_default();
    let pool = PgPoolOptions::new()
        .max_connections(2)
        .connect(args.db_url.as_str())
        .await?;
    let result = ledger_check(&pool, &acked, &expected).await;
    pool.close().await;
    result
}
