//! Operator-defined scoring dimensions of the heuristic scorer (§8.24.3). A dimension is a
//! weighted set of keywords and regular expressions. The shape limits are checked when the profile
//! is written (`profile`), the regex budgets here: Rust's `regex` runs in linear time, but the
//! gateway keeps the reference system's write-time refusal of patterns whose structure is not a
//! bounded, simple one, so a profile means the same thing wherever it is read.

use std::collections::BTreeSet;

use regex::{Regex, RegexBuilder};
use regex_syntax::ast::parse::ParserBuilder;
use regex_syntax::ast::{Ast, ClassSet, ClassSetItem, RepetitionKind, RepetitionRange};

use super::DimensionScore;
use super::keywords::KeywordMatcher;
use crate::smart_routing::profile::{CustomDimension, ScoringMode};

/// Patterns are only run over the first this many characters of the prompt.
pub const SCAN_CHARS: usize = 2048;
pub const MAX_PATTERN_REPEAT: u64 = 64;
pub const MAX_PATTERN_WORK: u64 = 2048;
pub const MAX_TOTAL_WORK: u64 = 8192;
pub const MAX_PATTERN_DEPTH: usize = 16;

/// Why one pattern is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// Not a regular expression this engine accepts (this includes look-around and
    /// back-references, which `regex` does not implement).
    Invalid,
    /// A repeat that is unbounded, repeats more than 64 times, or repeats more than one atom.
    Repeat,
    /// Groups and alternations nest deeper than 16 levels.
    Depth,
    /// The estimated work of one pattern is above 2048 steps.
    PatternWork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimIssue {
    Pattern {
        dimension: usize,
        pattern: usize,
        refusal: Refusal,
    },
    /// The patterns of all dimensions together are above 8192 steps.
    TotalWork { work: u64 },
}

#[derive(Debug, Clone, Copy)]
struct Cost {
    paths: u64,
    steps: u64,
}

fn atom_steps(ast: &Ast) -> u64 {
    match ast {
        Ast::ClassBracketed(class) => {
            let members = match &class.kind {
                ClassSet::Item(ClassSetItem::Union(union)) => union.items.len() as u64,
                ClassSet::Item(_) => 1,
                ClassSet::BinaryOp(_) => 2,
            };
            1 + members
        }
        _ => 1,
    }
}

fn is_atom(ast: &Ast) -> bool {
    matches!(
        ast,
        Ast::Literal(_)
            | Ast::Dot(_)
            | Ast::ClassPerl(_)
            | Ast::ClassUnicode(_)
            | Ast::ClassBracketed(_)
    )
}

fn items_of(ast: &Ast) -> Vec<&Ast> {
    match ast {
        Ast::Concat(concat) => concat.asts.iter().collect(),
        Ast::Empty(_) => Vec::new(),
        other => vec![other],
    }
}

fn repeat_bounds(kind: &RepetitionKind) -> Option<(u64, u64)> {
    match kind {
        RepetitionKind::ZeroOrOne => Some((0, 1)),
        RepetitionKind::ZeroOrMore | RepetitionKind::OneOrMore => None,
        RepetitionKind::Range(RepetitionRange::Exactly(n)) => Some((u64::from(*n), u64::from(*n))),
        RepetitionKind::Range(RepetitionRange::Bounded(low, high)) => {
            Some((u64::from(*low), u64::from(*high)))
        }
        RepetitionKind::Range(RepetitionRange::AtLeast(_)) => None,
    }
}

fn node_cost(ast: &Ast, depth: usize) -> Result<Cost, Refusal> {
    match ast {
        Ast::Literal(_)
        | Ast::Dot(_)
        | Ast::ClassPerl(_)
        | Ast::ClassUnicode(_)
        | Ast::ClassBracketed(_) => Ok(Cost {
            paths: 1,
            steps: atom_steps(ast),
        }),
        Ast::Assertion(_) => Ok(Cost { paths: 1, steps: 1 }),
        Ast::Empty(_) | Ast::Flags(_) => Ok(Cost { paths: 1, steps: 0 }),
        Ast::Group(group) => sequence_cost(&items_of(&group.ast), depth + 1),
        Ast::Alternation(alternation) => {
            let mut paths = 0u64;
            let mut steps = alternation.asts.len() as u64;
            for branch in &alternation.asts {
                let cost = sequence_cost(&items_of(branch), depth + 1)?;
                paths = paths.saturating_add(cost.paths);
                steps = steps.saturating_add(cost.steps);
            }
            Ok(Cost { paths, steps })
        }
        Ast::Repetition(repetition) => {
            let (low, high) = repeat_bounds(&repetition.op.kind).ok_or(Refusal::Repeat)?;
            if high > MAX_PATTERN_REPEAT || !is_atom(&repetition.ast) {
                return Err(Refusal::Repeat);
            }
            let choices = high.saturating_sub(low).saturating_add(1);
            Ok(Cost {
                paths: choices,
                steps: 1u64
                    .saturating_add(high.saturating_mul(atom_steps(&repetition.ast)))
                    .saturating_add(choices),
            })
        }
        Ast::Concat(concat) => sequence_cost(&concat.asts.iter().collect::<Vec<_>>(), depth),
    }
}

fn sequence_cost(nodes: &[&Ast], depth: usize) -> Result<Cost, Refusal> {
    if depth > MAX_PATTERN_DEPTH {
        return Err(Refusal::Depth);
    }
    let mut paths_before = 1u64;
    let mut steps = 1u64;
    for node in nodes {
        let cost = node_cost(node, depth)?;
        steps = steps.saturating_add(cost.steps.saturating_mul(paths_before));
        paths_before = paths_before.saturating_mul(cost.paths);
    }
    if steps > MAX_PATTERN_WORK {
        return Err(Refusal::PatternWork);
    }
    Ok(Cost {
        paths: paths_before,
        steps,
    })
}

/// The estimated work of one pattern, or why it is refused.
pub fn pattern_work(pattern: &str) -> Result<u64, Refusal> {
    RegexBuilder::new(pattern)
        .case_insensitive(true)
        .build()
        .map_err(|_| Refusal::Invalid)?;
    let ast = ParserBuilder::new()
        .build()
        .parse(pattern)
        .map_err(|_| Refusal::Invalid)?;
    sequence_cost(&items_of(&ast), 0).map(|cost| cost.steps)
}

/// The write-time check of every pattern of every dimension and of the total budget; the first
/// refusal is reported.
pub fn validate(dimensions: &[CustomDimension]) -> Result<(), DimIssue> {
    let mut total = 0u64;
    for (dimension, definition) in dimensions.iter().enumerate() {
        for (pattern, source) in definition.patterns.iter().enumerate() {
            let work = pattern_work(source).map_err(|refusal| DimIssue::Pattern {
                dimension,
                pattern,
                refusal,
            })?;
            total = total.saturating_add(work);
        }
    }
    if total > MAX_TOTAL_WORK {
        return Err(DimIssue::TotalWork { work: total });
    }
    Ok(())
}

/// A dimension ready to score: distinct matchers and the number of hits that reaches 1.0.
#[derive(Debug, Clone)]
pub struct CompiledDimension {
    pub name: String,
    pub weight: f64,
    keywords: Vec<KeywordMatcher>,
    patterns: Vec<Regex>,
    saturation: usize,
}

/// Keywords are distinct case-insensitively, patterns by source; a keyword and a pattern are
/// always distinct from each other.
pub fn compile(dimensions: &[CustomDimension]) -> Result<Vec<CompiledDimension>, regex::Error> {
    dimensions
        .iter()
        .map(|dimension| {
            let mut seen = BTreeSet::new();
            let keywords = dimension
                .keywords
                .iter()
                .filter(|keyword| seen.insert(keyword.to_lowercase()))
                .map(|keyword| KeywordMatcher::new(keyword))
                .collect::<Result<Vec<_>, _>>()?;
            let mut seen = BTreeSet::new();
            let patterns = dimension
                .patterns
                .iter()
                .filter(|pattern| seen.insert(pattern.as_str()))
                .map(|pattern| RegexBuilder::new(pattern).case_insensitive(true).build())
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CompiledDimension {
                name: dimension.name.clone(),
                weight: dimension.weight,
                keywords,
                patterns,
                saturation: match dimension.scoring_mode {
                    ScoringMode::Binary => 1,
                    ScoringMode::MatchCount => 2,
                },
            })
        })
        .collect()
}

/// The dimensions that hit, each with its score (hits over saturation, at most 1) and weight.
/// Keywords look at the whole lowercased prompt, patterns at its first 2048 characters.
pub fn score(dimensions: &[CompiledDimension], prompt: &str) -> Vec<(DimensionScore, f64)> {
    if dimensions.is_empty() {
        return Vec::new();
    }
    let lowered = prompt.to_lowercase();
    let scanned: String = prompt.chars().take(SCAN_CHARS).collect();
    dimensions
        .iter()
        .filter_map(|dimension| {
            let keyword_hits = dimension
                .keywords
                .iter()
                .filter(|keyword| keyword.matches(&lowered))
                .count();
            let pattern_hits = dimension
                .patterns
                .iter()
                .filter(|pattern| pattern.is_match(&scanned))
                .count();
            let hits = (keyword_hits + pattern_hits).min(dimension.saturation);
            (hits > 0).then(|| {
                (
                    DimensionScore {
                        name: dimension.name.clone(),
                        score: hits as f64 / dimension.saturation as f64,
                        signal: Some(format!("custom ({})", dimension.name)),
                    },
                    dimension.weight,
                )
            })
        })
        .collect()
}
