//! Effective-license selection (§8.17.6, §8.17.8): one license wins, features are never merged.

use std::collections::BTreeMap;

use jiff::Timestamp;
use uuid::Uuid;

use super::document::{ParsedLicense, ParsedSrl};
use crate::ids::LicenseId;
use crate::state::license::{LicenseFacts, LicenseInput, LicenseInvalidity};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub id: LicenseId,
    pub parsed: ParsedLicense,
    pub signature_ok: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateStatus {
    Effective,
    Superseded,
    Revoked,
    InstallMismatch,
    PendingSrl,
    NotYetValid,
    Invalid,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub effective: Option<LicenseId>,
    pub statuses: BTreeMap<LicenseId, CandidateStatus>,
}

/// Revocation takes effect at `max(revoked_at, import time)`; an imported SRL is already
/// in the past, so a revocation applies once `t_eval` reaches `revoked_at`.
fn revoked(parsed: &ParsedLicense, srl: Option<&ParsedSrl>, t_eval: Timestamp) -> bool {
    srl.is_some_and(|s| {
        s.revoked
            .iter()
            .any(|r| r.license_id == parsed.license_id && r.revoked_at <= t_eval)
    })
}

/// Status before ranking; `None` means eligible to be the effective license.
fn exclusion(
    cand: &Candidate,
    srl: Option<&ParsedSrl>,
    install_id: Uuid,
    t_eval: Timestamp,
) -> Option<CandidateStatus> {
    let p = &cand.parsed;
    if !cand.signature_ok {
        return Some(CandidateStatus::Invalid);
    }
    if revoked(p, srl, t_eval) {
        return Some(CandidateStatus::Revoked);
    }
    if p.install_id.is_some_and(|id| id != install_id) {
        return Some(CandidateStatus::InstallMismatch);
    }
    let srl_sequence = srl.map(|s| s.sequence);
    if p.min_srl_sequence
        .is_some_and(|min| srl_sequence.is_none_or(|seq| seq < min))
    {
        return Some(CandidateStatus::PendingSrl);
    }
    if p.not_before > t_eval {
        return Some(CandidateStatus::NotYetValid);
    }
    None
}

/// Newest `issued_at` wins; equal `issued_at` falls back to the larger (later) license id.
fn newest<'a>(cands: impl Iterator<Item = &'a Candidate>) -> Option<&'a Candidate> {
    cands.max_by_key(|c| (c.parsed.issued_at, c.id))
}

pub fn select_effective(
    cands: &[Candidate],
    srl: Option<&ParsedSrl>,
    install_id: Uuid,
    t_eval: Timestamp,
) -> Selection {
    let excluded: BTreeMap<LicenseId, Option<CandidateStatus>> = cands
        .iter()
        .map(|c| (c.id, exclusion(c, srl, install_id, t_eval)))
        .collect();
    let effective = newest(
        cands
            .iter()
            .filter(|c| excluded.get(&c.id).is_some_and(Option::is_none)),
    )
    .map(|c| c.id);
    let statuses = excluded
        .into_iter()
        .map(|(id, ex)| {
            let status = ex.unwrap_or(if Some(id) == effective {
                CandidateStatus::Effective
            } else {
                CandidateStatus::Superseded
            });
            (id, status)
        })
        .collect();
    Selection {
        effective,
        statuses,
    }
}

fn facts(
    parsed: &ParsedLicense,
    over_limit_since: Option<Timestamp>,
    srl_pending: bool,
) -> LicenseFacts {
    LicenseFacts {
        not_before: parsed.not_before,
        expires_at: parsed.expires_at,
        grace_days: parsed.grace_days,
        over_limit_since,
        srl_pending,
    }
}

pub fn license_input(
    sel: &Selection,
    cands: &[Candidate],
    over_limit_since: Option<Timestamp>,
) -> LicenseInput {
    let with_status = |wanted: &[CandidateStatus]| {
        newest(
            cands
                .iter()
                .filter(|c| sel.statuses.get(&c.id).is_some_and(|s| wanted.contains(s))),
        )
    };
    if let Some(c) = with_status(&[CandidateStatus::Effective]) {
        return LicenseInput::Present(facts(&c.parsed, over_limit_since, false));
    }
    if let Some(c) = with_status(&[CandidateStatus::PendingSrl, CandidateStatus::NotYetValid]) {
        let srl_pending = sel.statuses.get(&c.id) == Some(&CandidateStatus::PendingSrl);
        return LicenseInput::Present(facts(&c.parsed, over_limit_since, srl_pending));
    }
    let any = |s: CandidateStatus| sel.statuses.values().any(|v| *v == s);
    if any(CandidateStatus::Revoked) {
        LicenseInput::Invalid(LicenseInvalidity::Revoked)
    } else if any(CandidateStatus::InstallMismatch) {
        LicenseInput::Invalid(LicenseInvalidity::InstallIdMismatch)
    } else if any(CandidateStatus::Invalid) {
        LicenseInput::Invalid(LicenseInvalidity::SignatureInvalid)
    } else {
        LicenseInput::Absent
    }
}
