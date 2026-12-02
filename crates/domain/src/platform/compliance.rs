//! Regulatory checks over the guardrail records of one request (design §8.23.22). The rules are the
//! reference's, branch by branch, including its conservative mode judgement and its two intervention
//! statuses (`failed`, `blocked`) that the log vocabulary never produces.

use serde_json::Value;

const NOT_RUN: &str = "not_run";
const PRE_CALL: &str = "pre_call";
const SUCCESS: &str = "success";
/// The statuses that count as an intervention. The log vocabulary is
/// `success | guardrail_flagged | guardrail_intervened | guardrail_failed_to_respond | not_run`,
/// so `failed` and `blocked` never match; they stay because the reference lists them.
const INTERVENED: [&str; 3] = ["guardrail_intervened", "failed", "blocked"];

/// One guardrail record of the request: the log's status word and the configured mode as the log
/// holds it (a string, a list, or `{default, tags}`); a record without a mode ran in `pre_call`.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardrailRecord {
    pub status: Option<String>,
    pub mode: Option<Value>,
}

/// What the checks read: the request's audit fields and its guardrail records.
#[derive(Debug, Clone, PartialEq)]
pub struct ComplianceInput {
    pub user_id: Option<String>,
    pub model: Option<String>,
    pub timestamp: Option<String>,
    pub guardrails: Vec<GuardrailRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckResult {
    pub check_name: &'static str,
    pub article: &'static str,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplianceReport {
    pub compliant: bool,
    pub regulation: &'static str,
    pub checks: Vec<CheckResult>,
}

/// The two regulations a check can be run for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Regulation {
    EuAiAct,
    Gdpr,
}

impl Regulation {
    /// The path segment that names the regulation.
    pub fn parse(segment: &str) -> Option<Regulation> {
        match segment {
            "eu-ai-act" => Some(Regulation::EuAiAct),
            "gdpr" => Some(Regulation::Gdpr),
            _ => None,
        }
    }

    pub fn check(self, input: &ComplianceInput) -> ComplianceReport {
        match self {
            Regulation::EuAiAct => eu_ai_act(input),
            Regulation::Gdpr => gdpr(input),
        }
    }
}

fn is_mode(value: &Value, mode: &str) -> bool {
    value.as_str() == Some(mode)
}

/// Whether every entry of a list names `mode`; an empty list guarantees nothing.
fn all_in_mode(list: &[Value], mode: &str) -> bool {
    !list.is_empty() && list.iter().all(|entry| is_mode(entry, mode))
}

fn branch_runs_in(branch: &Value, mode: &str) -> bool {
    match branch {
        Value::String(name) => name == mode,
        Value::Array(list) => all_in_mode(list, mode),
        _ => false,
    }
}

/// Whether a record with the logged `mode` is guaranteed to have run in `target`. The log keeps
/// the configured mode, not the hook that fired, so a mode counts only when every configured
/// branch runs in it: a missing `default`, a divergent tag branch, or a list over several modes
/// counts for no mode.
pub fn ran_in_mode(mode: Option<&Value>, target: &str) -> bool {
    match mode {
        None | Some(Value::Null) => target == PRE_CALL,
        Some(Value::String(name)) => name == target,
        Some(Value::Array(list)) => all_in_mode(list, target),
        Some(Value::Object(object)) => {
            let default = match object.get("default") {
                None | Some(Value::Null) => return false,
                Some(default) => default,
            };
            let tags = match object.get("tags") {
                Some(Value::Object(tags)) => tags.values().collect::<Vec<_>>(),
                _ => Vec::new(),
            };
            std::iter::once(default)
                .chain(tags)
                .all(|branch| branch_runs_in(branch, target))
        }
        Some(_) => false,
    }
}

/// Whether the record ran in `pre_call` (the reference's `_get_guardrails_by_mode("pre_call")`).
pub fn ran_in_pre_call(mode: Option<&Value>) -> bool {
    ran_in_mode(mode, PRE_CALL)
}

fn status_is(record: &GuardrailRecord, one_of: &[&str]) -> bool {
    record
        .status
        .as_deref()
        .is_some_and(|status| one_of.contains(&status))
}

struct Evidence<'a> {
    input: &'a ComplianceInput,
    ran: Vec<&'a GuardrailRecord>,
    pre_call: Vec<&'a GuardrailRecord>,
}

impl<'a> Evidence<'a> {
    fn of(input: &'a ComplianceInput) -> Evidence<'a> {
        let ran: Vec<&GuardrailRecord> = input
            .guardrails
            .iter()
            .filter(|record| record.status.as_deref() != Some(NOT_RUN))
            .collect();
        let pre_call = ran
            .iter()
            .copied()
            .filter(|record| ran_in_pre_call(record.mode.as_ref()))
            .collect();
        Evidence {
            input,
            ran,
            pre_call,
        }
    }

    fn guardrails_applied(&self) -> CheckResult {
        let count = self.ran.len();
        CheckResult {
            check_name: "Guardrails applied",
            article: "Art. 9",
            passed: count > 0,
            detail: if count > 0 {
                format!("{count} guardrail(s) applied")
            } else {
                "No guardrails applied".to_owned()
            },
        }
    }

    fn content_screened(&self) -> CheckResult {
        let count = self.pre_call.len();
        CheckResult {
            check_name: "Content screened before LLM",
            article: "Art. 5",
            passed: count > 0,
            detail: if count > 0 {
                format!("{count} pre-call guardrail(s) screened content")
            } else {
                "No pre-call screening applied".to_owned()
            },
        }
    }

    fn audit_complete(&self, article: &'static str) -> CheckResult {
        let present =
            |field: &Option<String>| field.as_deref().is_some_and(|text| !text.is_empty());
        let fields = [
            ("user_id", present(&self.input.user_id)),
            ("model", present(&self.input.model)),
            ("timestamp", present(&self.input.timestamp)),
            ("guardrail_results", !self.ran.is_empty()),
        ];
        let missing: Vec<&str> = fields
            .iter()
            .filter(|(_, held)| !held)
            .map(|(name, _)| *name)
            .collect();
        CheckResult {
            check_name: "Audit record complete",
            article,
            passed: missing.is_empty(),
            detail: if missing.is_empty() {
                "All required audit fields present".to_owned()
            } else {
                format!("Missing: {}", missing.join(", "))
            },
        }
    }

    fn data_protection(&self) -> CheckResult {
        let count = self.pre_call.len();
        CheckResult {
            check_name: "Data protection applied",
            article: "Art. 32",
            passed: count > 0,
            detail: if count > 0 {
                format!("{count} pre-call guardrail(s) protect data")
            } else {
                "No pre-call data protection applied".to_owned()
            },
        }
    }

    fn sensitive_data_protected(&self) -> CheckResult {
        let intervened = self
            .pre_call
            .iter()
            .any(|record| status_is(record, &INTERVENED));
        let all_passed = !self.pre_call.is_empty()
            && self
                .pre_call
                .iter()
                .all(|record| status_is(record, &[SUCCESS]));
        let detail = if intervened {
            "Guardrail intervened to protect sensitive data"
        } else if all_passed {
            "No sensitive data detected"
        } else {
            "No pre-call guardrails to protect sensitive data"
        };
        CheckResult {
            check_name: "Sensitive data protected",
            article: "Art. 5(1)(c)",
            passed: intervened || all_passed,
            detail: detail.to_owned(),
        }
    }
}

fn report(regulation: &'static str, checks: Vec<CheckResult>) -> ComplianceReport {
    ComplianceReport {
        compliant: checks.iter().all(|check| check.passed),
        regulation,
        checks,
    }
}

/// The three EU AI Act checks, in order: Art. 9, Art. 5, Art. 12.
pub fn eu_ai_act(input: &ComplianceInput) -> ComplianceReport {
    let evidence = Evidence::of(input);
    report(
        "EU AI Act",
        vec![
            evidence.guardrails_applied(),
            evidence.content_screened(),
            evidence.audit_complete("Art. 12"),
        ],
    )
}

/// The three GDPR checks, in order: Art. 32, Art. 5(1)(c), Art. 30.
pub fn gdpr(input: &ComplianceInput) -> ComplianceReport {
    let evidence = Evidence::of(input);
    report(
        "GDPR",
        vec![
            evidence.data_protection(),
            evidence.sensitive_data_protected(),
            evidence.audit_complete("Art. 30"),
        ],
    )
}
