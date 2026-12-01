mod hook;
mod jobs;
mod policy;
mod queue;

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use jiff::Timestamp;
use litellm_domain::ids::RequestId;
use litellm_domain::request_log::{Outcome, RequestLogRecord, RouteFamily, Surface};
use litellm_ports::request_log::{DropReason, RequestLogMetrics};
use ulid::Ulid;

/// Counts what the log reports about itself.
#[derive(Default)]
pub(super) struct CountingMetrics {
    pub queue_full: AtomicU64,
    pub write_failed: AtomicU64,
    pub shutdown: AtomicU64,
    pub written: AtomicU64,
    pub over_bound: AtomicU64,
    pub depths: Mutex<Vec<usize>>,
}

impl RequestLogMetrics for CountingMetrics {
    fn dropped(&self, reason: DropReason, records: u64) {
        let counter = match reason {
            DropReason::QueueFull => &self.queue_full,
            DropReason::WriteFailed => &self.write_failed,
            DropReason::Shutdown => &self.shutdown,
        };
        counter.fetch_add(records, Ordering::SeqCst);
    }

    fn written(&self, rows: u64) {
        self.written.fetch_add(rows, Ordering::SeqCst);
    }

    fn queue_depth(&self, depth: usize) {
        self.depths.lock().expect("depths").push(depth);
    }

    fn stream_body_over_bound(&self) {
        self.over_bound.fetch_add(1, Ordering::SeqCst);
    }
}

pub(super) fn record(outcome: Outcome, status: u16) -> RequestLogRecord {
    let now = Timestamp::now();
    RequestLogRecord {
        request_id: RequestId::from_ulid(Ulid::new()),
        started_at: now,
        ended_at: now,
        ttft_ms: None,
        instance_id: None,
        surface: Surface::Inference,
        route_family: RouteFamily::new("chat").expect("family"),
        http_status: status,
        outcome,
        error_code: None,
        error_message: None,
        upstream_status: None,
        key_id: None,
        key_prefix: None,
        org_id: None,
        team_id: None,
        project_id: None,
        user_id: None,
        service_account_id: None,
        end_user_id: None,
        agent_id: None,
        client_ip: None,
        user_agent: None,
        session_id: None,
        tags: vec![],
        requested_model: None,
        requested_group_id: None,
        served_group_id: None,
        deployment_id: None,
        provider: None,
        attempts: 1,
        fallback_used: false,
        cache_hit: false,
        stream: false,
        usage_summary: None,
        cost_display: None,
        trace_id: None,
        mcp_server_id: None,
        tool_name: None,
        guardrails: vec![],
        body_stored: false,
        sample_weight: 1,
    }
}
