//! Fenced code block detection for `block_code_execution` and the CEL `code.*` functions.
//!
//! A declared tag counts at confidence 1.0 but is only a hint: every body is classified too,
//! and an untagged block's confidence grows with the number of distinctive tokens. An
//! unclosed fence runs to the end of the text so omitting the closing fence hides nothing.

use std::ops::Range;

use super::Normalized;

#[derive(Debug, Clone, PartialEq)]
pub struct CodeBlock {
    /// The language the fence declares, or the guess when it declares none.
    pub lang: Option<String>,
    pub confidence: f32,
    /// Every language the body has signature tokens of, best first. A body can mix languages,
    /// so a target language counts when it appears anywhere in this list.
    pub detected: Vec<(String, f32)>,
    pub range: Range<usize>,
}

const SIGNATURES: [(&str, &[&str]); 11] = [
    (
        "python",
        &[
            "def ", "elif ", "print(", "import ", "self.", "__init__", "None",
        ],
    ),
    (
        "bash",
        &[
            "#!/bin/bash",
            "#!/bin/sh",
            "sudo ",
            "echo ",
            "chmod ",
            "curl ",
            "export ",
            "$(",
        ],
    ),
    (
        "javascript",
        &[
            "function ",
            "const ",
            "console.log",
            "=>",
            "require(",
            "document.",
        ],
    ),
    (
        "typescript",
        &["interface ", ": string", ": number", "export type"],
    ),
    (
        "rust",
        &["fn ", "let mut", "impl ", "println!", "pub fn", "use std"],
    ),
    (
        "go",
        &["func ", "package main", "fmt.", ":=", "import (", "go func"],
    ),
    ("c", &["#include", "int main", "printf(", "malloc(", "->"]),
    (
        "cpp",
        &[
            "std::",
            "#include <iostream>",
            "cout",
            "template<",
            "nullptr",
        ],
    ),
    (
        "java",
        &[
            "public class",
            "System.out",
            "public static void main",
            "import java.",
            "@Override",
        ],
    ),
    (
        "sql",
        &[
            "SELECT ",
            "INSERT INTO",
            "CREATE TABLE",
            "DROP TABLE",
            "WHERE ",
            "FROM ",
        ],
    ),
    (
        "powershell",
        &["Get-", "Write-Host", "Invoke-", "param(", "$_"],
    ),
];

const ALIASES: [(&str, &str); 22] = [
    ("py", "python"),
    ("python3", "python"),
    ("js", "javascript"),
    ("node", "javascript"),
    ("jsx", "javascript"),
    ("mjs", "javascript"),
    ("ts", "typescript"),
    ("tsx", "typescript"),
    ("sh", "bash"),
    ("shell", "bash"),
    ("zsh", "bash"),
    ("console", "bash"),
    ("rs", "rust"),
    ("golang", "go"),
    ("c++", "cpp"),
    ("cc", "cpp"),
    ("cxx", "cpp"),
    ("cs", "csharp"),
    ("c#", "csharp"),
    ("ps1", "powershell"),
    ("pwsh", "powershell"),
    ("rb", "ruby"),
];

/// Lower-cased language name with common aliases folded to one spelling.
pub fn canonical_language(tag: &str) -> String {
    let tag = tag
        .trim_matches(|c: char| matches!(c, '{' | '}' | '.' | ' '))
        .to_ascii_lowercase();
    ALIASES
        .iter()
        .find(|(alias, _)| *alias == tag)
        .map_or(tag, |(_, canonical)| (*canonical).to_owned())
}

fn classify(body: &str) -> Vec<(String, f32)> {
    let mut hits: Vec<(&str, usize)> = SIGNATURES
        .iter()
        .map(|(lang, tokens)| (*lang, tokens.iter().filter(|t| body.contains(**t)).count()))
        .filter(|(_, n)| *n > 0)
        .collect();
    hits.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    hits.into_iter()
        .map(|(lang, n)| (lang.to_owned(), (1.0 - 1.0 / (n as f32 + 1.0)).min(0.9)))
        .collect()
}

struct Fence {
    marker: char,
    len: usize,
    info: String,
}

fn fence_of(line: &str) -> Option<Fence> {
    let line = line.trim();
    let marker = line.chars().next().filter(|c| matches!(c, '`' | '~'))?;
    let len = line.chars().take_while(|c| *c == marker).count();
    if len < 3 {
        return None;
    }
    let info = line.get(len..)?.trim().to_owned();
    (marker != '`' || !info.contains('`')).then_some(Fence { marker, len, info })
}

fn closes(line: &str, open: &Fence) -> bool {
    let line = line.trim();
    line.chars().count() >= open.len && line.chars().all(|c| c == open.marker)
}

pub fn fenced_blocks(text: &str) -> Vec<CodeBlock> {
    let normalized = Normalized::new(text, false);
    let body = normalized.text.as_ref();
    let mut blocks = Vec::new();
    let mut open: Option<(Fence, usize, usize)> = None;
    let mut offset = 0;
    for line in body.split_inclusive('\n') {
        let end = offset + line.len();
        match open.take() {
            None => {
                open = fence_of(line).map(|f| (f, offset, end));
            }
            Some((fence, start, body_start)) if closes(line, &fence) => {
                blocks.push(block(&normalized, &fence, start..end, body_start..offset));
            }
            Some(still_open) => open = Some(still_open),
        }
        offset = end;
    }
    if let Some((fence, start, body_start)) = open {
        blocks.push(block(
            &normalized,
            &fence,
            start..body.len(),
            body_start..body.len(),
        ));
    }
    blocks
}

fn block(
    normalized: &Normalized<'_>,
    fence: &Fence,
    whole: Range<usize>,
    body: Range<usize>,
) -> CodeBlock {
    let body = normalized.text.get(body).unwrap_or_default();
    let tag = fence.info.split_whitespace().next().unwrap_or_default();
    let detected = classify(body);
    let (lang, confidence) = if tag.is_empty() {
        detected
            .first()
            .map_or((None, 0.0), |(l, c)| (Some(l.clone()), *c))
    } else {
        (Some(canonical_language(tag)), 1.0)
    };
    CodeBlock {
        lang,
        confidence,
        detected,
        range: normalized.original(whole),
    }
}

/// Whether any fenced block is one of `langs` at `min_confidence` or better, by its declared
/// tag or by any language its body looks like: neither a false tag nor tokens of another
/// language mixed into the body can hide code.
pub fn contains_language(text: &str, langs: &[&str], min_confidence: f32) -> bool {
    let wanted: Vec<String> = langs.iter().map(|l| canonical_language(l)).collect();
    let wants = |lang: &str, confidence: f32| {
        confidence >= min_confidence && wanted.iter().any(|w| w == lang)
    };
    fenced_blocks(text).iter().any(|b| {
        b.lang.as_deref().is_some_and(|l| wants(l, b.confidence))
            || b.detected.iter().any(|(l, c)| wants(l, *c))
    })
}
