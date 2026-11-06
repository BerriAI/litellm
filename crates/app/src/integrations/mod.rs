//! Integration delivery pipeline (design §8.19.3).

mod sequencer;

pub use sequencer::{BATCH_LIMIT, DEPTH_REPORT_PERIOD, EMPTY_POLL, OutboxSequencer};
