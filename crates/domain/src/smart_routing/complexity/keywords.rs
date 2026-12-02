//! The keyword lists of the heuristic scorer and how a keyword matches (§8.24.3). Single words
//! match on word boundaries so `api` does not hit `capital`; phrases and keywords with CJK
//! characters match as plain substrings because CJK is written without spaces and `\b` never
//! fires between two of its characters. Text is lowercased by the caller.

use std::collections::BTreeSet;

use regex::Regex;

pub const DEFAULT_CODE_KEYWORDS: &[&str] = &[
    "function",
    "class",
    "def",
    "const",
    "let",
    "var",
    "import",
    "export",
    "return",
    "async",
    "await",
    "try",
    "catch",
    "exception",
    "error",
    "debug",
    "api",
    "endpoint",
    "request",
    "response",
    "database",
    "sql",
    "query",
    "schema",
    "algorithm",
    "implement",
    "refactor",
    "optimize",
    "python",
    "javascript",
    "typescript",
    "java",
    "rust",
    "golang",
    "react",
    "vue",
    "angular",
    "node",
    "docker",
    "kubernetes",
    "git",
    "commit",
    "merge",
    "branch",
    "pull request",
];

pub const DEFAULT_REASONING_KEYWORDS: &[&str] = &[
    "step by step",
    "think through",
    "let's think",
    "reason through",
    "analyze this",
    "break down",
    "explain your reasoning",
    "show your work",
    "chain of thought",
    "think carefully",
    "consider all",
    "evaluate",
    "pros and cons",
    "compare and contrast",
    "weigh the options",
    "logical",
    "deduce",
    "infer",
    "conclude",
];

pub const DEFAULT_TECHNICAL_KEYWORDS: &[&str] = &[
    "architecture",
    "distributed",
    "scalable",
    "microservice",
    "machine learning",
    "neural network",
    "deep learning",
    "encryption",
    "authentication",
    "authorization",
    "performance",
    "latency",
    "throughput",
    "benchmark",
    "concurrency",
    "parallel",
    "threading",
    "memory",
    "cpu",
    "gpu",
    "optimization",
    "protocol",
    "tcp",
    "http",
    "grpc",
    "websocket",
    "container",
    "orchestration",
];

pub const DEFAULT_SIMPLE_KEYWORDS: &[&str] = &[
    "what is",
    "what's",
    "define",
    "definition of",
    "who is",
    "who was",
    "when did",
    "when was",
    "where is",
    "where was",
    "how many",
    "how much",
    "yes or no",
    "true or false",
    "simple",
    "brief",
    "short",
    "quick",
    "hello",
    "hi",
    "hey",
    "thanks",
    "thank you",
    "goodbye",
    "bye",
    "okay",
];

pub const DEFAULT_ESCALATION_KEYWORDS: &[&str] = &["LITELLM ESCALATE"];

/// Which reference data the scorer ships with, recorded on the routing decision so a stored
/// decision can be tied to the lists that produced it.
pub const KEYWORD_LISTS_REVISION: &str = "reference-2026-10-31";

fn is_cjk(c: char) -> bool {
    matches!(
        u32::from(c),
        0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF66..=0xFF9D
            | 0x20000..=0x3FFFF
    )
}

#[derive(Debug, Clone)]
enum Kind {
    Substring,
    Word(Regex),
}

/// One keyword, lowercased, with the rule that applies to it.
#[derive(Debug, Clone)]
pub struct KeywordMatcher {
    keyword: String,
    kind: Kind,
}

impl KeywordMatcher {
    pub fn new(keyword: &str) -> Result<KeywordMatcher, regex::Error> {
        let keyword = keyword.to_lowercase();
        let kind = if keyword.contains(' ') || keyword.chars().any(is_cjk) {
            Kind::Substring
        } else {
            Kind::Word(Regex::new(&format!(r"\b{}\b", regex::escape(&keyword)))?)
        };
        Ok(KeywordMatcher { keyword, kind })
    }

    pub fn keyword(&self) -> &str {
        &self.keyword
    }

    /// `text` must already be lowercased.
    pub fn matches(&self, text: &str) -> bool {
        match &self.kind {
            Kind::Substring => text.contains(&self.keyword),
            Kind::Word(regex) => regex.is_match(text),
        }
    }
}

/// `base` followed by the `custom` keywords that are not in it (compared lowercased); among the
/// custom ones a later spelling of a duplicate replaces the earlier one in its position.
pub fn append_custom(base: &[String], custom: Option<&[String]>) -> Vec<String> {
    let Some(custom) = custom.filter(|list| !list.is_empty()) else {
        return base.to_vec();
    };
    let known: BTreeSet<String> = base.iter().map(|keyword| keyword.to_lowercase()).collect();
    let mut extra: Vec<(String, String)> = Vec::new();
    for keyword in custom {
        let folded = keyword.to_lowercase();
        if known.contains(&folded) {
            continue;
        }
        match extra.iter_mut().find(|(key, _)| *key == folded) {
            Some(slot) => slot.1 = keyword.clone(),
            None => extra.push((folded, keyword.clone())),
        }
    }
    base.iter()
        .cloned()
        .chain(extra.into_iter().map(|(_, keyword)| keyword))
        .collect()
}
