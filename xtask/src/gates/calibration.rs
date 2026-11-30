use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::XtaskError;

pub const ENVELOPE: Calibration = Calibration {
    net: Primitive {
        p50_ms: 0.25,
        p99_ms: 0.80,
    },
    redis: Primitive {
        p50_ms: 0.30,
        p99_ms: 1.00,
    },
    statement: Primitive {
        p50_ms: 0.40,
        p99_ms: 1.20,
    },
    commit: Primitive {
        p50_ms: 1.50,
        p99_ms: 4.00,
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Primitive {
    pub p50_ms: f64,
    pub p99_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    #[serde(rename = "R")]
    pub net: Primitive,
    #[serde(rename = "r")]
    pub redis: Primitive,
    #[serde(rename = "p")]
    pub statement: Primitive,
    #[serde(rename = "C")]
    pub commit: Primitive,
}

impl Calibration {
    pub fn load(path: &Path) -> Result<Calibration, XtaskError> {
        let c: Calibration = toml::from_str(&std::fs::read_to_string(path)?)
            .map_err(|err| XtaskError::Bench(format!("calibration file: {err}")))?;
        let all = [c.net, c.redis, c.statement, c.commit];
        if all.iter().any(|p| {
            !(p.p50_ms.is_finite() && p.p99_ms.is_finite() && p.p50_ms > 0.0) || p.p99_ms < p.p50_ms
        }) {
            return Err(XtaskError::Bench(
                "calibration values must be finite, positive and p99 ≥ p50".to_owned(),
            ));
        }
        Ok(c)
    }

    pub fn within_envelope(&self) -> bool {
        let pairs = [
            (self.net, ENVELOPE.net),
            (self.redis, ENVELOPE.redis),
            (self.statement, ENVELOPE.statement),
            (self.commit, ENVELOPE.commit),
        ];
        pairs
            .iter()
            .all(|(m, e)| m.p50_ms <= e.p50_ms && m.p99_ms <= e.p99_ms)
    }

    pub fn h_adm_ms(&self) -> f64 {
        2.0 * self.statement.p50_ms + self.commit.p50_ms
    }

    pub fn h_set_ms(&self) -> f64 {
        3.0 * self.statement.p50_ms + self.commit.p50_ms
    }

    pub fn theta_max_rps(&self) -> f64 {
        1000.0 / (self.h_adm_ms() + self.h_set_ms())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Host {
    pub count: u32,
    pub vcpu: u32,
    pub memory_gib: u32,
    pub instance_type: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkFacts {
    pub single_availability_zone: bool,
    pub single_subnet: bool,
    pub bandwidth_gbps: u32,
    pub arch: String,
    pub os: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatewayFacts {
    pub host: Host,
    pub tokio_worker_threads: u32,
    pub cargo_profile: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PgBouncerFacts {
    pub host: Host,
    pub version: String,
    pub pool_mode: String,
    pub default_pool_size: u32,
    pub max_client_conn: u32,
    pub max_prepared_statements: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostgresFacts {
    pub primary: Host,
    pub standby: Host,
    pub version: String,
    pub pg_test_fsync_fdatasync_8k_avg_ms: f64,
    pub synchronous_commit: String,
    pub synchronous_standby_names: String,
    pub fsync: String,
    pub full_page_writes: String,
    pub wal_sync_method: String,
    pub wal_level: String,
    pub commit_delay: u32,
    pub wal_buffers: String,
    pub shared_buffers: String,
    pub max_wal_size: String,
    pub checkpoint_timeout: String,
    pub checkpoint_completion_target: f64,
    pub wal_compression: String,
    pub max_connections: u32,
    pub autovacuum: String,
    pub standby_hot_standby: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RedisFacts {
    pub host: Host,
    pub version: String,
    pub primaries: u32,
    pub replicas: u32,
    pub cluster_mode: bool,
    pub appendonly: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attestation {
    pub attested_by: String,
    pub attested_at: String,
    pub network: NetworkFacts,
    pub gateway: GatewayFacts,
    pub pgbouncer: PgBouncerFacts,
    pub postgres: PostgresFacts,
    pub redis: RedisFacts,
    pub mock_upstream: Host,
    pub load_generator: Host,
}

impl Attestation {
    pub fn load(path: &Path) -> Result<Attestation, XtaskError> {
        toml::from_str(&std::fs::read_to_string(path)?)
            .map_err(|err| XtaskError::Bench(format!("environment attestation file: {err}")))
    }
}
