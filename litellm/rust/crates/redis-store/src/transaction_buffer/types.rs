//! Tuple layouts consumed by the Python gateway request accumulator.

pub type GatewayCount = (String, String, String, Option<i32>, i64, i64);
