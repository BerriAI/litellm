use std::collections::BTreeSet;

use cel_parser::Parser;
use cel_parser::ast::{Expr, IdedExpr};
use regex::RegexBuilder;
use serde_json::{Map, Value};

use super::matcher::MatchCtx;
use crate::guardrails::cel_cost::children;

pub const CEL_MAX_SOURCE_BYTES: usize = 4096;
pub const CEL_MAX_NODES: usize = 500;
pub const CEL_MAX_DEPTH: usize = 16;
pub const CEL_MAX_COST: u64 = 100_000;
/// The longest list a condition ranges over: tags and the metadata values are bounded at the edge.
pub const CEL_LIST_BOUND: u64 = 64;
const PARSE_STACK_BYTES: usize = 16 * 1024 * 1024;
const REGEX_SIZE_LIMIT: usize = 1 << 20;
const VARIABLES: [&str; 7] = ["model", "tags", "team", "key", "org", "route", "request"];
const FUNCTIONS: [&str; 9] = [
    "size",
    "contains",
    "startsWith",
    "endsWith",
    "matches",
    "int",
    "string",
    "exists",
    "all",
];

/// A policy's condition: the model must match one of `model` (exact, else a regular expression that
/// matches the whole name), and the CEL expression, when given, must hold.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Condition {
    pub model: Option<Vec<String>>,
    pub cel: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConditionInvalid {
    #[error("a model pattern uses a construct only Python's `re` supports ({0})")]
    PythonOnlyRegex(&'static str),
    #[error("the CEL expression is too large")]
    CelTooLarge,
    #[error("the CEL expression does not parse")]
    CelParse,
    #[error("the CEL expression uses `{0}`, which a condition does not offer")]
    CelUnknownName(String),
    #[error("the CEL expression is too deep")]
    CelTooDeep,
    #[error("the CEL expression costs {cost}, more than the {max} a condition may")]
    CelCost { cost: u64, max: u64 },
}

/// Why a CEL condition gave no verdict. The caller treats that as the policy not being resolvable,
/// never as the condition being false.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CelFailure {
    #[error("no CEL evaluator is available")]
    Unavailable,
    #[error("the expression does not parse")]
    Parse,
    #[error("the expression failed while running")]
    Execution,
    #[error("the expression ran over its time or memory limit")]
    OverLimit,
    #[error("the expression did not give true or false")]
    NotBoolean,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a policy condition could not be evaluated")]
pub struct ConditionError(pub CelFailure);

/// The variables a condition's CEL expression sees.
pub struct CelVars<'a> {
    pub model: Option<&'a str>,
    pub tags: &'a [String],
    pub team: Option<&'a str>,
    pub key: Option<&'a str>,
    pub org: Option<&'a str>,
    pub route: Option<&'a str>,
    pub metadata: &'a Map<String, Value>,
}

/// Runs an admitted CEL expression within time and memory limits.
pub trait CelRunner: Send + Sync {
    fn eval(&self, program: &str, vars: &CelVars<'_>) -> Result<bool, CelFailure>;
}

/// The runner of a gateway that has none: a CEL condition cannot be decided.
pub struct NoCel;

impl CelRunner for NoCel {
    fn eval(&self, _: &str, _: &CelVars<'_>) -> Result<bool, CelFailure> {
        Err(CelFailure::Unavailable)
    }
}

fn fullmatch(pattern: &str, value: &str) -> bool {
    RegexBuilder::new(&format!(r"\A(?:{pattern})\z"))
        .size_limit(REGEX_SIZE_LIMIT)
        .build()
        .is_ok_and(|regex| regex.is_match(value))
}

fn model_matches(pattern: &str, model: &str) -> bool {
    pattern == model || fullmatch(pattern, model)
}

pub struct ConditionEvaluator;

impl ConditionEvaluator {
    /// Whether the condition holds for `ctx`. A model condition on a request with no model is
    /// false; an invalid regular expression is the literal text it spells.
    pub fn eval(
        condition: &Condition,
        ctx: &MatchCtx,
        cel: &dyn CelRunner,
    ) -> Result<bool, ConditionError> {
        if let Some(patterns) = &condition.model {
            let holds = ctx
                .model
                .as_deref()
                .is_some_and(|model| patterns.iter().any(|pattern| model_matches(pattern, model)));
            if !holds {
                return Ok(false);
            }
        }
        match &condition.cel {
            None => Ok(true),
            Some(program) => cel
                .eval(
                    program,
                    &CelVars {
                        model: ctx.model.as_deref(),
                        tags: &ctx.tags,
                        team: ctx.team_alias.as_deref(),
                        key: ctx.key_alias.as_deref(),
                        org: ctx.org.as_deref(),
                        route: ctx.route.as_deref(),
                        metadata: &ctx.metadata,
                    },
                )
                .map_err(ConditionError),
        }
    }
}

/// The first Python-only construct a pattern uses: a look-around, a named or numbered
/// back-reference. Escaped backslashes and escaped parentheses are skipped.
fn python_only(pattern: &str) -> Option<&'static str> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut at = 0;
    while let Some(&current) = chars.get(at) {
        match current {
            '\\' => {
                if chars
                    .get(at + 1)
                    .is_some_and(|next| matches!(next, '1'..='9'))
                {
                    return Some("back-reference");
                }
                if chars.get(at + 1) == Some(&'g') {
                    return Some("back-reference");
                }
                at += 2;
            }
            '(' if chars.get(at + 1) == Some(&'?') => {
                let rest: String = chars
                    .get(at + 2..)
                    .unwrap_or_default()
                    .iter()
                    .take(3)
                    .collect();
                if rest.starts_with('=') || rest.starts_with('!') {
                    return Some("look-ahead");
                }
                if rest.starts_with("<=") || rest.starts_with("<!") {
                    return Some("look-behind");
                }
                if rest.starts_with("P=") {
                    return Some("back-reference");
                }
                at += 1;
            }
            _ => at += 1,
        }
    }
    None
}

/// Checks a condition when it is written: no regular expression that only Python's `re` reads, and
/// a CEL expression that parses, names only what a condition offers, stays small and costs less
/// than the budget.
pub fn validate_condition(condition: &Condition) -> Result<(), ConditionInvalid> {
    for pattern in condition.model.iter().flatten() {
        if let Some(construct) = python_only(pattern) {
            return Err(ConditionInvalid::PythonOnlyRegex(construct));
        }
    }
    condition.cel.as_deref().map_or(Ok(()), validate_cel)
}

fn validate_cel(source: &str) -> Result<(), ConditionInvalid> {
    if source.len() > CEL_MAX_SOURCE_BYTES {
        return Err(ConditionInvalid::CelTooLarge);
    }
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .stack_size(PARSE_STACK_BYTES)
            .spawn_scoped(scope, || analyse(source))
            .map_err(|_| ConditionInvalid::CelParse)?;
        handle.join().unwrap_or(Err(ConditionInvalid::CelParse))
    })
}

fn analyse(source: &str) -> Result<(), ConditionInvalid> {
    let ast = Parser::new()
        .parse(source)
        .map_err(|_| ConditionInvalid::CelParse)?;
    let mut nodes = 0;
    let mut scope = BTreeSet::new();
    let cost = walk(&ast, 1, &mut nodes, &mut scope)?;
    if cost > CEL_MAX_COST {
        return Err(ConditionInvalid::CelCost {
            cost,
            max: CEL_MAX_COST,
        });
    }
    Ok(())
}

/// The cost of `e`: one per node, and a comprehension runs its body once per element of the longest
/// list a condition can range over.
fn walk(
    e: &IdedExpr,
    depth: usize,
    nodes: &mut usize,
    scope: &mut BTreeSet<String>,
) -> Result<u64, ConditionInvalid> {
    *nodes += 1;
    if *nodes > CEL_MAX_NODES || depth > CEL_MAX_DEPTH {
        return Err(ConditionInvalid::CelTooDeep);
    }
    match &e.expr {
        Expr::Ident(name) => {
            let known = VARIABLES.contains(&name.as_str()) || scope.contains(name.as_str());
            if known {
                Ok(1)
            } else {
                Err(ConditionInvalid::CelUnknownName(name.clone()))
            }
        }
        Expr::Call(call) => {
            let operator = call.func_name.starts_with(['_', '@', '!']) || call.func_name == "-_";
            if !operator && !FUNCTIONS.contains(&call.func_name.as_str()) {
                return Err(ConditionInvalid::CelUnknownName(call.func_name.clone()));
            }
            sum(children(&e.expr), depth, nodes, scope)
        }
        Expr::Comprehension(c) => {
            let range = walk(&c.iter_range, depth + 1, nodes, scope)?;
            let added: Vec<String> = [&c.iter_var, &c.accu_var]
                .into_iter()
                .filter(|name| scope.insert((*name).clone()))
                .cloned()
                .collect();
            let body = [&c.accu_init, &c.loop_cond, &c.loop_step, &c.result]
                .into_iter()
                .map(|part| walk(part, depth + 1, nodes, scope))
                .sum::<Result<u64, _>>();
            for name in added {
                scope.remove(&name);
            }
            Ok(range.saturating_add(body?.saturating_mul(CEL_LIST_BOUND)))
        }
        _ => sum(children(&e.expr), depth, nodes, scope),
    }
}

fn sum(
    parts: Vec<&IdedExpr>,
    depth: usize,
    nodes: &mut usize,
    scope: &mut BTreeSet<String>,
) -> Result<u64, ConditionInvalid> {
    parts
        .into_iter()
        .map(|part| walk(part, depth + 1, nodes, scope))
        .sum::<Result<u64, _>>()
        .map(|cost| cost.saturating_add(1))
}
