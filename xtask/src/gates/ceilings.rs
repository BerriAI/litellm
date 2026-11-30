use serde::{Deserialize, Serialize};

use super::calibration::{Calibration, Primitive};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantile {
    P50,
    P99,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    CallNonStream,
    CallStream,
    AsyncJobCreate,
    ResourceCreate,
    BackgroundCreate,
    PollOrResourceGet,
}

pub const G5_MIN_PER_INSTANCE_MINUTE: u64 = 12_000;
pub const G6A_P50_MS: f64 = 50.0;
pub const G6A_P99_MS: f64 = 150.0;
pub const G6B_MIN_EVENTS_PER_S: u64 = 40_000;
pub const G6C_P50_MS: f64 = 250.0;
pub const G6C_P99_MS: f64 = 1_000.0;
pub const G7_MAX_RSS_BYTES: u64 = 150_000_000;
pub const G8_MAX_STARTUP_S: f64 = 2.0;
pub const G9_MAX_AGE_S: u64 = 600;

const L_POLL_MS: f64 = 100.0;
const G5_POLLS_IN_FLIGHT: f64 = 64.0;

fn at(primitive: Primitive, q: Quantile) -> f64 {
    match q {
        Quantile::P50 => primitive.p50_ms,
        Quantile::P99 => primitive.p99_ms,
    }
}

fn processing_ms(q: Quantile) -> f64 {
    match q {
        Quantile::P50 => 1.0,
        Quantile::P99 => 5.0,
    }
}

fn first_byte_processing_ms(q: Quantile) -> f64 {
    match q {
        Quantile::P50 => 0.8,
        Quantile::P99 => 4.0,
    }
}

fn session_local_ms(q: Quantile) -> f64 {
    match q {
        Quantile::P50 => 0.3,
        Quantile::P99 => 1.0,
    }
}

struct Terms {
    network: f64,
    redis: f64,
    statements: f64,
    commits: f64,
}

fn terms(shape: Shape) -> Terms {
    let (network, redis, statements, commits) = match shape {
        Shape::CallNonStream => (2.0, 2.0, 13.0, 3.0),
        Shape::CallStream => (1.0, 2.0, 13.0, 3.0),
        Shape::AsyncJobCreate => (2.0, 2.0, 11.0, 3.0),
        Shape::ResourceCreate => (2.0, 2.0, 4.0, 2.0),
        Shape::BackgroundCreate => (1.0, 2.0, 6.0, 1.0),
        Shape::PollOrResourceGet => (1.0, 1.0, 1.0, 0.0),
    };
    Terms {
        network,
        redis,
        statements,
        commits,
    }
}

pub fn g1_ceiling_ms(shape: Shape, q: Quantile, c: &Calibration) -> f64 {
    let t = terms(shape);
    t.network * at(c.net, q)
        + t.redis * at(c.redis, q)
        + t.statements * at(c.statement, q)
        + t.commits * at(c.commit, q)
        + processing_ms(q)
}

pub fn g2_ceiling_ms(q: Quantile, c: &Calibration) -> f64 {
    at(c.net, q)
        + 2.0 * at(c.redis, q)
        + 7.0 * at(c.statement, q)
        + 2.0 * at(c.commit, q)
        + first_byte_processing_ms(q)
}

pub fn g3_bounds_ms(shape: Shape, c: &Calibration) -> Option<(f64, f64)> {
    match shape {
        Shape::CallNonStream | Shape::CallStream => {
            let hold = c.h_adm_ms() + c.h_set_ms();
            Some((
                g1_ceiling_ms(shape, Quantile::P50, c) + 2.0 * hold,
                g1_ceiling_ms(shape, Quantile::P99, c) + 8.0 * hold,
            ))
        }
        Shape::AsyncJobCreate
        | Shape::ResourceCreate
        | Shape::BackgroundCreate
        | Shape::PollOrResourceGet => None,
    }
}

pub fn g4_ceiling_ms(q: Quantile, c: &Calibration) -> f64 {
    10.0 * at(c.statement, q) + at(c.commit, q) + session_local_ms(q)
}

pub fn g5_model_per_minute(c: &Calibration) -> f64 {
    let cycle_ms = L_POLL_MS + 2.0 * c.statement.p50_ms + c.commit.p50_ms;
    60.0 * G5_POLLS_IN_FLIGHT / (cycle_ms / 1000.0)
}
