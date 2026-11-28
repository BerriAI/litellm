use std::collections::{BTreeMap, BTreeSet};

use super::condition::{CelRunner, Condition, ConditionError, ConditionEvaluator};
use super::matcher::MatchCtx;

/// A policy as inheritance sees it: its parent, the guardrails it adds and removes, and the
/// condition under which its own layer applies.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PolicyNode {
    pub inherit: Option<String>,
    pub add: Vec<String>,
    pub remove: Vec<String>,
    pub condition: Option<Condition>,
}

pub type InheritanceGraph = BTreeMap<String, PolicyNode>;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("policy `{0}` inherits from itself")]
pub struct CycleError(pub String);

/// The chain from the root ancestor to `name`. A missing policy ends the chain, and a cycle gives
/// an empty chain.
pub fn resolve_chain(graph: &InheritanceGraph, name: &str) -> Vec<String> {
    let mut chain = Vec::new();
    let mut seen = BTreeSet::new();
    let mut next = Some(name.to_owned());
    while let Some(current) = next {
        let Some(node) = graph.get(&current) else {
            break;
        };
        if !seen.insert(current.clone()) {
            return Vec::new();
        }
        next = node.inherit.clone();
        chain.push(current);
    }
    chain.reverse();
    chain
}

/// Refuses, when a policy is written, an inheritance that comes back to a policy it already named.
pub fn ensure_acyclic(graph: &InheritanceGraph, name: &str) -> Result<(), CycleError> {
    let mut seen = BTreeSet::new();
    let mut next = Some(name);
    while let Some(current) = next {
        if !seen.insert(current) {
            return Err(CycleError(name.to_owned()));
        }
        next = graph.get(current).and_then(|node| node.inherit.as_deref());
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub chain: Vec<String>,
    pub guardrails: BTreeSet<String>,
}

/// The guardrails of `name`: from the root down, every layer whose own condition holds adds its
/// guardrails and then removes its removals.
pub fn resolve_guardrails(
    graph: &InheritanceGraph,
    name: &str,
    ctx: &MatchCtx,
    cel: &dyn CelRunner,
) -> Result<Resolved, ConditionError> {
    let chain = resolve_chain(graph, name);
    let mut guardrails = BTreeSet::new();
    for layer in &chain {
        let Some(node) = graph.get(layer) else {
            continue;
        };
        if let Some(condition) = &node.condition
            && !ConditionEvaluator::eval(condition, ctx, cel)?
        {
            continue;
        }
        guardrails.extend(node.add.iter().cloned());
        for removed in &node.remove {
            guardrails.remove(removed);
        }
    }
    Ok(Resolved { chain, guardrails })
}

/// Whether a policy applies to a request: some layer of its chain has no condition or one that
/// holds. A missing policy does not apply.
pub fn applies(
    graph: &InheritanceGraph,
    name: &str,
    ctx: &MatchCtx,
    cel: &dyn CelRunner,
) -> Result<bool, ConditionError> {
    for layer in resolve_chain(graph, name) {
        let holds = match graph.get(&layer).and_then(|node| node.condition.as_ref()) {
            None => true,
            Some(condition) => ConditionEvaluator::eval(condition, ctx, cel)?,
        };
        if holds {
            return Ok(true);
        }
    }
    Ok(false)
}
