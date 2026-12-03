//! End-to-end paths through the gateway process (plan Task 32).

mod drills;
pub(crate) mod ollama;
mod p4_batches_live;
mod p4_exit;
mod p4_jobs_live;
mod p4_media_live;
mod p4_native_live;
mod p4_openai_live;
mod p4_passthrough_usage_live;
mod p4_passthrough_ws_live;
mod p4_realtime_live;
mod p4_responses_live;
mod p4_sdk_live;
mod p5_device_live;
mod p5_oci_live;
mod p5_token_live;
mod p8_exit;
mod p8_stream_rows;
mod record_plan;
pub(crate) mod recorded;
pub(crate) mod replay_all;
