//! Effective-license selection (§8.17.6, §8.17.8): one license wins, features are never merged.

use std::collections::BTreeMap;

use jiff::Timestamp;
use uuid::Uuid;

use super::document::{ParsedLicense, ParsedSrl};
use crate::ids::LicenseId;
use crate::state::license::{LicenseFacts, LicenseInput, LicenseInvalidity};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub parsed: ParsedLicense,
    pub signature_ok: bool,
}

impl Candidate {
    pub fn id(&self) -> LicenseId {
        self.parsed.license_id
    }
}

/// Declaration order is the preference used when several candidates share one id, so a
/// verified license is never reported under the status of an invalid duplicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CandidateStatus {
    Effective,
    Superseded,
    PendingSrl,
    NotYetValid,
    InstallMismatch,
    Revoked,
    Invalid,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub effective: Option<ParsedLicense>,
    pub statuses: BTreeMap<LicenseId, CandidateStatus>,
    input: LicenseInput,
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

type Judged<'a> = (&'a Candidate, Option<CandidateStatus>);

/// Newest `issued_at` wins; equal `issued_at` falls back to the larger (later) license id.
fn newest<'a, 'b>(judged: impl Iterator<Item = &'b Judged<'a>>) -> Option<&'b Judged<'a>>
where
    'a: 'b,
{
    judged.max_by_key(|(c, _)| (c.parsed.issued_at, c.id()))
}

fn facts(parsed: &ParsedLicense, srl_pending: bool) -> LicenseFacts {
    LicenseFacts {
        not_before: parsed.not_before,
        expires_at: parsed.expires_at,
        grace_days: parsed.grace_days,
        over_limit_since: None,
        srl_pending,
    }
}

fn input_for(judged: &[Judged<'_>], effective: Option<&Candidate>) -> LicenseInput {
    if let Some(c) = effective {
        return LicenseInput::Present(facts(&c.parsed, false));
    }
    let waiting = newest(judged.iter().filter(|(_, ex)| {
        matches!(
            ex,
            Some(CandidateStatus::PendingSrl | CandidateStatus::NotYetValid)
        )
    }));
    if let Some((c, ex)) = waiting {
        let srl_pending = *ex == Some(CandidateStatus::PendingSrl);
        return LicenseInput::Present(facts(&c.parsed, srl_pending));
    }
    let any = |s: CandidateStatus| judged.iter().any(|(_, ex)| *ex == Some(s));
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

/// Every candidate is judged on its own; nothing is looked up by id, so a duplicate id
/// can neither lend its eligibility to nor take it from another candidate.
pub fn select_effective(
    cands: &[Candidate],
    srl: Option<&ParsedSrl>,
    install_id: Uuid,
    t_eval: Timestamp,
) -> Selection {
    let judged: Vec<Judged<'_>> = cands
        .iter()
        .map(|c| (c, exclusion(c, srl, install_id, t_eval)))
        .collect();
    let effective = newest(judged.iter().filter(|(_, ex)| ex.is_none())).map(|(c, _)| *c);
    let status_of = |c: &Candidate, ex: Option<CandidateStatus>| {
        ex.unwrap_or(if effective.is_some_and(|e| std::ptr::eq(e, c)) {
            CandidateStatus::Effective
        } else {
            CandidateStatus::Superseded
        })
    };
    let statuses = judged
        .iter()
        .fold(BTreeMap::new(), |mut statuses, (c, ex)| {
            let status = status_of(c, *ex);
            statuses
                .entry(c.id())
                .and_modify(|s: &mut CandidateStatus| *s = (*s).min(status))
                .or_insert(status);
            statuses
        });
    Selection {
        input: input_for(&judged, effective),
        effective: effective.map(|c| c.parsed.clone()),
        statuses,
    }
}

pub fn license_input(sel: &Selection, over_limit_since: Option<Timestamp>) -> LicenseInput {
    match &sel.input {
        LicenseInput::Present(f) => LicenseInput::Present(LicenseFacts {
            over_limit_since,
            ..f.clone()
        }),
        other => other.clone(),
    }
}
