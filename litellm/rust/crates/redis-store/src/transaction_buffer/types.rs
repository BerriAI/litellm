//! Tuple layouts consumed by the Python gateway and request-error accumulators.

pub type GatewayCount = (String, String, String, Option<i32>, i64, i64);
pub type RequestErrorCount = (String, String, String, String, String, i32, i64);
