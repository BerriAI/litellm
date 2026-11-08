//! What a provider's status literal means to the gateway. A literal outside the tables keeps the
//! job running: settlement waits for a status it recognises.

use litellm_ports::provider::{JobPoll, JobTerminal};
use litellm_protocol::{batches, fine_tuning, video};

fn poll<S>(job: S, status: &str, terminal: &[(&str, JobTerminal)]) -> JobPoll<S> {
    match terminal.iter().find(|(literal, _)| *literal == status) {
        Some((_, end)) => JobPoll::Terminal(job, *end),
        None => JobPoll::Running(job),
    }
}

pub(crate) fn batch(job: batches::Batch) -> JobPoll<batches::Batch> {
    let status = job.status.clone();
    poll(
        job,
        &status,
        &[
            ("completed", JobTerminal::Completed),
            ("failed", JobTerminal::Failed),
            ("expired", JobTerminal::Expired),
            ("cancelled", JobTerminal::Cancelled),
        ],
    )
}

pub(crate) fn fine_tuning(job: fine_tuning::FineTuningJob) -> JobPoll<fine_tuning::FineTuningJob> {
    let status = job.status.clone();
    poll(
        job,
        &status,
        &[
            ("succeeded", JobTerminal::Completed),
            ("failed", JobTerminal::Failed),
            ("cancelled", JobTerminal::Cancelled),
        ],
    )
}

pub(crate) fn video(job: video::Video) -> JobPoll<video::Video> {
    let status = job.status.clone();
    poll(
        job,
        &status,
        &[
            ("completed", JobTerminal::Completed),
            ("failed", JobTerminal::Failed),
        ],
    )
}
