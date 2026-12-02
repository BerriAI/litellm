//! The adr_007 §4 synthetic tenant dataset, shared by the G3 driver `bench_hot_account` and the
//! seeder `bench_seed`. The tenants are synthetic (no real tenant data) and exist only in benchmark
//! databases.

use std::collections::BTreeMap;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::keys::{parse_key, render_key};
use litellm_infra_postgres::ids::to_uuid;
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use ulid::Ulid;
use url::Url;
use xtask::bench_outbox::{TargetPolicy, check_target};

use crate::SupportError;
use crate::sql_checks::parse_policy;
use crate::tenant::{FixtureOrg, FixtureTeam, TenantFixture};

/// adr_007 §4 dataset: organizations, teams per organization, keys per team.
pub const ORGS: usize = 1000;
pub const TEAMS_PER_ORG: usize = 5;
pub const KEYS_PER_TEAM: usize = 4;
/// Every tenth key has a hard budget (10% of keys, adr_007 §4).
pub const KEY_BUDGET_EVERY: usize = 10;
/// adr_007 §4: 20 model groups with 2 deployments each.
pub const MODEL_GROUPS: usize = 20;
pub const DEPLOYMENTS_PER_GROUP: usize = 2;

/// Random bytes drawn per key for the prefix and for the secret; rejection sampling keeps 31 of
/// every 32 bytes, so 128 bytes fall short of the 32 characters needed only with negligible odds.
const KEY_ENTROPY_BYTES: usize = 128;
/// Millisecond timestamp part of generated ULIDs (the ids only need to be unique and stable).
const ULID_EPOCH_MS: u64 = 1_700_000_000_000;
/// Random part of a ULID is 80 bits.
const ULID_RANDOM_MASK: u128 = (1 << 80) - 1;

#[derive(Debug)]
pub struct Key {
    pub id: Ulid,
    pub budget: bool,
}

#[derive(Debug)]
pub struct Team {
    pub id: Ulid,
    pub keys: Vec<Key>,
}

#[derive(Debug)]
pub struct Org {
    pub id: Ulid,
    pub teams: Vec<Team>,
}

/// The adr_007 §4 tenant dataset; `orgs[0]` is the hot organization.
#[derive(Debug)]
pub struct Dataset {
    pub orgs: Vec<Org>,
    pub groups: Vec<(ModelGroupId, Vec<DeploymentId>)>,
    /// Cumulative Zipf (s = 1.0) weights of `orgs[1..]` by rank.
    pub zipf: Vec<f64>,
}

/// A key's secret as the client presents it. Holds a bearer credential, so no `Debug`.
pub struct IssuedKey {
    pub key: Ulid,
    pub secret: String,
}

fn next_ulid(rng: &mut StdRng) -> Ulid {
    let random = (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64());
    Ulid::from_parts(ULID_EPOCH_MS, random & ULID_RANDOM_MASK)
}

/// Builds the dataset; the same `seed` gives the same ids.
pub fn build(seed: u64) -> Dataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut key_index = 0usize;
    let orgs = (0..ORGS)
        .map(|_| Org {
            id: next_ulid(&mut rng),
            teams: (0..TEAMS_PER_ORG)
                .map(|_| Team {
                    id: next_ulid(&mut rng),
                    keys: (0..KEYS_PER_TEAM)
                        .map(|_| {
                            key_index += 1;
                            Key {
                                id: next_ulid(&mut rng),
                                budget: key_index.is_multiple_of(KEY_BUDGET_EVERY),
                            }
                        })
                        .collect(),
                })
                .collect(),
        })
        .collect();
    let groups = (0..MODEL_GROUPS)
        .map(|_| {
            let deployments = (0..DEPLOYMENTS_PER_GROUP)
                .map(|_| DeploymentId::new(next_ulid(&mut rng)))
                .collect();
            (ModelGroupId::new(next_ulid(&mut rng)), deployments)
        })
        .collect();
    let mut total = 0.0;
    let zipf = (1..ORGS)
        .map(|rank| {
            total += 1.0 / rank as f64;
            total
        })
        .collect();
    Dataset { orgs, groups, zipf }
}

impl Dataset {
    /// Index of a background organization (1..ORGS), Zipf by rank.
    pub fn background_org(&self, rng: &mut StdRng) -> usize {
        let total = self.zipf.last().copied().unwrap_or(0.0);
        let u = rng.gen_range(0.0..total.max(f64::MIN_POSITIVE));
        let rank = self.zipf.partition_point(|w| *w <= u);
        (rank + 1).min(self.orgs.len().saturating_sub(1))
    }

    /// Every key id of the hot organization.
    pub fn hot_key_ids(&self) -> Vec<Ulid> {
        self.orgs
            .first()
            .map(|org| org_key_ids(org).collect())
            .unwrap_or_default()
    }

    /// `len` key ids of the background organizations, weighted by repetition: the organization
    /// of rank `r` (1-based among the background organizations) appears in proportion to `1/r`
    /// (Zipf, s = 1.0, largest-remainder rounding), its own keys uniformly. Organizations whose
    /// share rounds to zero do not appear, so a short list truncates the tail.
    pub fn background_key_ids(&self, len: usize) -> Vec<Ulid> {
        let counts = zipf_counts(self.orgs.len().saturating_sub(1), len);
        let passes = counts.iter().copied().max().unwrap_or(0);
        let mut out = Vec::with_capacity(len);
        for pass in 0..passes {
            for (org, count) in self.orgs.iter().skip(1).zip(&counts) {
                if *count <= pass {
                    continue;
                }
                let keys = org_key_ids(org).count();
                let picked = pass
                    .checked_rem(keys)
                    .and_then(|slot| org_key_ids(org).nth(slot));
                out.extend(picked);
            }
        }
        out
    }
}

fn org_key_ids(org: &Org) -> impl Iterator<Item = Ulid> + '_ {
    org.teams
        .iter()
        .flat_map(|team| team.keys.iter().map(|key| key.id))
}

/// Entries per rank for `ranks` Zipf (s = 1.0) ranks over `len` slots; the counts sum to `len`.
fn zipf_counts(ranks: usize, len: usize) -> Vec<usize> {
    let total: f64 = (1..=ranks).map(|rank| 1.0 / rank as f64).sum();
    if total <= 0.0 {
        return Vec::new();
    }
    let exact: Vec<f64> = (1..=ranks)
        .map(|rank| len as f64 / (rank as f64 * total))
        .collect();
    let mut counts: Vec<usize> = exact.iter().map(|e| e.floor() as usize).collect();
    let assigned: usize = counts.iter().sum();
    let mut by_remainder: Vec<usize> = (0..ranks).collect();
    by_remainder.sort_by(|a, b| {
        let frac = |i: &usize| exact.get(*i).map_or(0.0, |e| e - e.floor());
        frac(b).total_cmp(&frac(a)).then(a.cmp(b))
    });
    for index in by_remainder.into_iter().take(len.saturating_sub(assigned)) {
        if let Some(count) = counts.get_mut(index) {
            *count += 1;
        }
    }
    counts
}

/// Inserts the dataset's organizations, teams and keys through the shared tenant fixture (D37).
pub async fn seed_tenants(pool: &PgPool, data: &Dataset) -> Result<(), SupportError> {
    let orgs: Vec<FixtureOrg> = data
        .orgs
        .iter()
        .enumerate()
        .map(|(i, org)| FixtureOrg {
            id: org.id,
            name: format!("bench-org-{i}"),
            teams: org
                .teams
                .iter()
                .enumerate()
                .map(|(j, team)| FixtureTeam {
                    id: team.id,
                    name: format!("bench-team-{i}-{j}"),
                    keys: team.keys.iter().map(|key| key.id).collect(),
                })
                .collect(),
        })
        .collect();
    TenantFixture::insert_tenants(pool, &orgs).await?;
    Ok(())
}

/// Draws a well-formed `sk-<8>-<32>` secret for every key of the dataset, from the operating
/// system's entropy.
pub fn issue_secrets(data: &Dataset) -> Result<Vec<IssuedKey>, SupportError> {
    let mut rng = rand::thread_rng();
    data.orgs
        .iter()
        .flat_map(org_key_ids)
        .map(|key| {
            let mut prefix = [0u8; KEY_ENTROPY_BYTES];
            let mut secret = [0u8; KEY_ENTROPY_BYTES];
            rng.fill_bytes(&mut prefix);
            rng.fill_bytes(&mut secret);
            let (rendered, _) = render_key(&prefix, &secret)
                .map_err(|error| SupportError::Fixture(format!("key secret: {error}")))?;
            Ok(IssuedKey {
                key,
                secret: rendered.expose().to_owned(),
            })
        })
        .collect()
}

/// Replaces the stand-in hash and prefix of every seeded key with those of its issued secret, so
/// the secret authenticates against a gateway started over the database.
pub async fn store_secrets(pool: &PgPool, issued: &[IssuedKey]) -> Result<(), SupportError> {
    let mut ids = Vec::with_capacity(issued.len());
    let mut hashes = Vec::with_capacity(issued.len());
    let mut prefixes = Vec::with_capacity(issued.len());
    for item in issued {
        let parsed = parse_key(&item.secret)
            .map_err(|error| SupportError::Fixture(format!("issued key: {error}")))?;
        ids.push(to_uuid(item.key));
        hashes.push(parsed.hash.0.to_vec());
        prefixes.push(parsed.prefix.to_string());
    }
    let mut tx = pool.begin().await?;
    sqlx::query!(
        "UPDATE api_keys SET key_hash = k.hash, key_prefix = k.prefix
           FROM unnest($1::uuid[], $2::bytea[], $3::text[]) AS k(id, hash, prefix)
          WHERE api_keys.id = k.id",
        &ids,
        &hashes,
        &prefixes
    )
    .execute(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(())
}

/// Number of organizations already in the database.
pub async fn organization_count(pool: &PgPool) -> Result<i64, SupportError> {
    let count = sqlx::query_scalar!(r#"SELECT count(*) AS "count!" FROM organizations"#)
        .fetch_one(pool)
        .await?;
    Ok(count)
}

pub const SEED_USAGE: &str = "usage: bench_seed --db-url <url> --keys-out <dir> [--seed <n>] \
                              [--background-list-len <n>] [--policy bench|owned-test-case]";
/// Seed of the dataset ids when `--seed` is not given.
pub const DEFAULT_SEED: u64 = 1;
/// Entries of the Zipf-weighted background key list. One environment string stays below the
/// 128 KiB single-argument limit of Linux at about 45 characters per key.
pub const DEFAULT_BACKGROUND_LIST_LEN: usize = 2_000;
/// File of the hot organization's keys (the k6 `HOT_API_KEYS`), comma separated.
pub const HOT_KEYS_FILE: &str = "hot_api_keys.txt";
/// File of the background keys (the k6 `BACKGROUND_API_KEYS`), comma separated.
pub const BACKGROUND_KEYS_FILE: &str = "background_api_keys.txt";

/// Parsed command line of `bench_seed`. Holds a database URL, so no `Debug`.
#[derive(Clone)]
pub struct SeedArgs {
    pub db_url: Url,
    pub keys_out: PathBuf,
    pub seed: u64,
    pub background_list_len: usize,
    pub policy: TargetPolicy,
}

impl SeedArgs {
    pub fn parse(flags: &[String]) -> Result<SeedArgs, SupportError> {
        let usage = || SupportError::Fixture(SEED_USAGE.to_owned());
        let mut db_url = None;
        let mut keys_out = None;
        let mut seed = DEFAULT_SEED;
        let mut background_list_len = DEFAULT_BACKGROUND_LIST_LEN;
        let mut policy = TargetPolicy::BenchDatabase;
        let mut iter = flags.iter();
        while let Some(flag) = iter.next() {
            let value = iter.next().ok_or_else(usage)?;
            match flag.as_str() {
                "--db-url" => db_url = Some(Url::parse(value)?),
                "--keys-out" => keys_out = Some(PathBuf::from(value)),
                "--seed" => seed = value.parse().map_err(|_| usage())?,
                "--background-list-len" => {
                    background_list_len = value.parse().map_err(|_| usage())?;
                }
                "--policy" => policy = parse_policy(value).ok_or_else(usage)?,
                _ => return Err(usage()),
            }
        }
        Ok(SeedArgs {
            db_url: db_url.ok_or_else(usage)?,
            keys_out: keys_out.ok_or_else(usage)?,
            seed,
            background_list_len,
            policy,
        })
    }
}

/// What a seeding run wrote. Carries counts only: never a connection string or a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedReport {
    pub organizations: usize,
    pub teams: usize,
    pub keys: usize,
    pub hot_keys: usize,
    pub background_entries: usize,
}

impl SeedReport {
    pub fn to_toml(self) -> String {
        format!(
            "organizations = {}\nteams = {}\nkeys = {}\nhot_keys = {}\nbackground_entries = {}\n",
            self.organizations, self.teams, self.keys, self.hot_keys, self.background_entries
        )
    }
}

/// Seeds an empty benchmark database with the adr_007 §4 dataset and writes the k6 key lists.
/// The target must pass the policy check and hold no organization yet.
pub async fn run_seed(args: &SeedArgs) -> Result<SeedReport, SupportError> {
    check_target(&args.db_url, args.policy)?;
    let pool = PgPoolOptions::new()
        .max_connections(2)
        .connect(args.db_url.as_str())
        .await?;
    let result = seed_empty_database(&pool, args).await;
    pool.close().await;
    result
}

async fn seed_empty_database(pool: &PgPool, args: &SeedArgs) -> Result<SeedReport, SupportError> {
    if organization_count(pool).await? != 0 {
        return Err(SupportError::Fixture(
            "the target database already has organizations; the seeder only fills an empty one"
                .to_owned(),
        ));
    }
    let data = build(args.seed);
    let issued = issue_secrets(&data)?;
    seed_tenants(pool, &data).await?;
    store_secrets(pool, &issued).await?;
    let secrets: BTreeMap<Ulid, &str> = issued
        .iter()
        .map(|item| (item.key, item.secret.as_str()))
        .collect();
    let hot = data.hot_key_ids();
    let background = data.background_key_ids(args.background_list_len);
    std::fs::create_dir_all(&args.keys_out)?;
    write_key_list(&args.keys_out.join(HOT_KEYS_FILE), &hot, &secrets)?;
    write_key_list(
        &args.keys_out.join(BACKGROUND_KEYS_FILE),
        &background,
        &secrets,
    )?;
    Ok(SeedReport {
        organizations: data.orgs.len(),
        teams: data.orgs.iter().map(|org| org.teams.len()).sum(),
        keys: issued.len(),
        hot_keys: hot.len(),
        background_entries: background.len(),
    })
}

/// Writes the secrets of `ids`, comma separated on one line, readable by the owner only.
fn write_key_list(
    path: &Path,
    ids: &[Ulid],
    secrets: &BTreeMap<Ulid, &str>,
) -> Result<(), SupportError> {
    let joined = ids
        .iter()
        .map(|id| {
            secrets
                .get(id)
                .copied()
                .ok_or_else(|| SupportError::Fixture(format!("no secret issued for key {id}")))
        })
        .collect::<Result<Vec<&str>, SupportError>>()?
        .join(",");
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(joined.as_bytes())?;
    Ok(())
}
