use crate::XtaskError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowStatus {
    NotStarted,
    InProgress,
    Accepted,
    NotApplicable,
    ToVerify,
    /// A row of a table without a status column (the section 11 scenario table). The design
    /// writes no status for it: the gate treats it as accepted exactly when the ledger names it,
    /// and that evidence then has to hold like the evidence of any 已验收 row; without evidence the
    /// row is open. No status cell parses to it.
    FromEvidence,
}

const STATUS_WORDS: [(&str, RowStatus); 5] = [
    ("未开始", RowStatus::NotStarted),
    ("实现中", RowStatus::InProgress),
    ("已验收", RowStatus::Accepted),
    ("不适用", RowStatus::NotApplicable),
    ("待核实", RowStatus::ToVerify),
];

impl RowStatus {
    pub fn parse(cell: &str) -> Result<(RowStatus, Option<String>), XtaskError> {
        let cell = cell.trim();
        let (status, rest) = STATUS_WORDS
            .iter()
            .find_map(|(word, status)| cell.strip_prefix(*word).map(|rest| (*status, rest)))
            .ok_or_else(|| XtaskError::Parity(format!("unknown status cell `{cell}`")))?;
        Ok((status, parenthetical(rest.trim_start())))
    }
}

fn parenthetical(rest: &str) -> Option<String> {
    let mut chars = rest.chars();
    let first = chars.next()?;
    if first != '（' && first != '(' {
        return None;
    }
    let mut depth = 1usize;
    let mut reason = String::new();
    for c in chars {
        match c {
            '（' | '(' => depth += 1,
            '）' | ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(reason.trim().to_owned());
                }
            }
            _ => {}
        }
        reason.push(c);
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RowId(pub String);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub id: RowId,
    pub status: (RowStatus, Option<String>),
    pub reason_cell: Option<String>,
    pub enterprise: bool,
    pub credentials_ready: Option<bool>,
    pub marker: bool,
    /// Native endpoint abbreviations of an appendix A.1 provider row; empty for every other row.
    pub endpoints: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inventory {
    pub rows: Vec<Row>,
    /// The number of providers appendix A.1 says it lists (`其中 N 个 provider 逐行列出`).
    pub a1_stated_count: usize,
    pub a2_domain_counts: Vec<(u8, usize)>,
    pub baseline_commit: String,
}

struct Table<'a> {
    header: Vec<&'a str>,
    rows: Vec<Vec<&'a str>>,
}

fn split_cells(line: &str) -> Option<Vec<&str>> {
    let inner = line.trim().strip_prefix('|')?.strip_suffix('|')?;
    let mut cells = Vec::new();
    let mut start = 0usize;
    let mut previous = '\0';
    for (at, c) in inner.char_indices() {
        if c == '|' && previous != '\\' {
            cells.push(inner.get(start..at).unwrap_or_default().trim());
            start = at + 1;
        }
        previous = c;
    }
    cells.push(inner.get(start..).unwrap_or_default().trim());
    Some(cells)
}

fn is_separator(cells: &[&str]) -> bool {
    cells
        .iter()
        .all(|cell| !cell.is_empty() && cell.chars().all(|c| c == '-' || c == ':'))
}

fn tables<'a>(lines: &[&'a str]) -> Result<Vec<Table<'a>>, XtaskError> {
    let mut out: Vec<Table<'a>> = Vec::new();
    let mut open = false;
    let mut awaiting_separator = false;
    for &line in lines {
        let Some(cells) = split_cells(line) else {
            open = false;
            awaiting_separator = false;
            continue;
        };
        if !open {
            out.push(Table {
                header: cells,
                rows: Vec::new(),
            });
            open = true;
            awaiting_separator = true;
        } else if awaiting_separator {
            if !is_separator(&cells) {
                return Err(XtaskError::Parity(format!(
                    "table header is not followed by a separator line: `{line}`"
                )));
            }
            awaiting_separator = false;
        } else if let Some(table) = out.last_mut() {
            if cells.len() != table.header.len() {
                return Err(XtaskError::Parity(format!(
                    "table row has {} cells but its header `{}` has {}: `{line}`",
                    cells.len(),
                    table.header.join(" | "),
                    table.header.len()
                )));
            }
            table.rows.push(cells);
        }
    }
    Ok(out)
}

fn section<'a>(text: &'a str, start: &str, end: &str) -> Result<Vec<&'a str>, XtaskError> {
    let body: Vec<&str> = text
        .lines()
        .skip_while(|line| !line.starts_with(start))
        .skip(1)
        .take_while(|line| !line.starts_with(end))
        .collect();
    if body.is_empty() {
        return Err(XtaskError::Parity(format!(
            "design section `{start}` is missing or empty"
        )));
    }
    Ok(body)
}

fn heading_count(heading: &str) -> Option<usize> {
    heading.split('（').skip(1).find_map(|segment| {
        let digits: String = segment.chars().take_while(char::is_ascii_digit).collect();
        let rest = segment.get(digits.len()..)?;
        if digits.is_empty() || !rest.starts_with(" 条") {
            return None;
        }
        digits.parse().ok()
    })
}

fn build_row(
    id: String,
    status_cell: &str,
    enterprise: bool,
    credentials_ready: Option<bool>,
) -> Result<Row, XtaskError> {
    let status = RowStatus::parse(status_cell)?;
    let reason_cell = (status.0 == RowStatus::NotApplicable).then(|| status_cell.to_owned());
    let marker = status_cell.contains("[设计方决定") || status_cell.contains("[用户决定");
    Ok(Row {
        id: RowId(id),
        status,
        reason_cell,
        enterprise,
        credentials_ready,
        marker,
        endpoints: Vec::new(),
    })
}

/// The provider count the A.1 preamble states: the number right before ` 个 provider 逐行列出`. A
/// section without that statement is an error, so the count check cannot be skipped.
fn a1_stated_count(lines: &[&str]) -> Result<usize, XtaskError> {
    lines
        .iter()
        .find_map(|line| {
            let (head, _) = line.split_once(A1_COUNT_SUFFIX)?;
            let digits: String = head
                .chars()
                .rev()
                .take_while(char::is_ascii_digit)
                .collect();
            digits.chars().rev().collect::<String>().parse().ok()
        })
        .ok_or_else(|| {
            XtaskError::Parity(format!(
                "appendix A.1 does not state how many providers it lists (`N{A1_COUNT_SUFFIX}`)"
            ))
        })
}

fn a1_rows(lines: &[&str]) -> Result<Vec<Row>, XtaskError> {
    let table = tables(lines)?
        .into_iter()
        .find(|table| table.header.first() == Some(&"provider"))
        .ok_or_else(|| XtaskError::Parity("appendix A.1 provider table is missing".to_owned()))?;
    table
        .rows
        .iter()
        .map(|cells| {
            let [
                provider,
                _family,
                endpoints,
                _auth,
                _diff,
                _krate,
                credentials,
                status,
            ] = cells.as_slice()
            else {
                return Err(XtaskError::Parity(format!(
                    "appendix A.1 row has {} cells instead of 8",
                    cells.len()
                )));
            };
            let credentials_ready = match *credentials {
                "是" => true,
                "否" => false,
                other => {
                    return Err(XtaskError::Parity(format!(
                        "appendix A.1 credentials cell `{other}` is neither 是 nor 否"
                    )));
                }
            };
            let mut row = build_row(
                format!("A1:{}", provider.trim_matches('`')),
                status,
                false,
                Some(credentials_ready),
            )?;
            row.endpoints = endpoint_abbreviations(endpoints);
            Ok(row)
        })
        .collect()
}

fn a2_domain_chunks<'a>(lines: &[&'a str]) -> Vec<(&'a str, Vec<&'a str>)> {
    let mut chunks: Vec<(&str, Vec<&str>)> = Vec::new();
    for &line in lines {
        if let Some(heading) = line.strip_prefix("#### ") {
            chunks.push((heading, Vec::new()));
        } else if let Some((_, body)) = chunks.last_mut() {
            body.push(line);
        }
    }
    chunks
}

type DomainCounts = Vec<(u8, usize)>;

fn a2_rows(lines: &[&str]) -> Result<(Vec<Row>, DomainCounts), XtaskError> {
    let mut rows = Vec::new();
    let mut counts = Vec::new();
    for (heading, body) in a2_domain_chunks(lines) {
        let Some(count) = heading_count(heading) else {
            continue;
        };
        if heading.contains("不计入总数") {
            continue;
        }
        let number = u8::try_from(counts.len() + 1)
            .map_err(|_| XtaskError::Parity("appendix A.2 has more than 255 domains".to_owned()))?;
        counts.push((number, count));
        for table in tables(&body)? {
            if table.header.first() != Some(&"方法") {
                return Err(XtaskError::Parity(format!(
                    "appendix A.2 domain `{heading}` has a table that is not a route table"
                )));
            }
            for cells in &table.rows {
                let [method, path, _source, enterprise, status] = cells.as_slice() else {
                    return Err(XtaskError::Parity(format!(
                        "appendix A.2 row in `{heading}` has {} cells instead of 5",
                        cells.len()
                    )));
                };
                rows.push(build_row(
                    format!("A2-g{number:02}:{method} {}", path.trim_matches('`')),
                    status,
                    *enterprise == "ENT",
                    None,
                )?);
            }
        }
    }
    Ok((rows, counts))
}

pub fn extract_a1_a2(design: &str) -> Result<Inventory, XtaskError> {
    let a1_lines = section(design, "### A.1 ", "### A.2 ")?;
    let mut rows = a1_rows(&a1_lines)?;
    let a1_stated_count = a1_stated_count(&a1_lines)?;
    let a2_lines = section(design, "### A.2 ", "### A.3 ")?;
    let (a2, a2_domain_counts) = a2_rows(&a2_lines)?;
    rows.extend(a2);
    let baseline_commit = a2_lines
        .iter()
        .find_map(|line| {
            line.split_once("提交 `")
                .and_then(|(_, rest)| rest.split_once('`'))
                .map(|(commit, _)| commit.to_owned())
        })
        .ok_or_else(|| {
            XtaskError::Parity("appendix A.2 does not name a baseline commit".to_owned())
        })?;
    Ok(Inventory {
        rows,
        a1_stated_count,
        a2_domain_counts,
        baseline_commit,
    })
}

const STATUS_HEADER: &str = "状态";
const ENTERPRISE_SUFFIX: &str = " [ENT]";
const S11_ANCHOR: &str = "**集成与故障注入**";
const A1_COUNT_SUFFIX: &str = " 个 provider 逐行列出";

/// The key of a row: the first cell with backticks removed and a trailing ` [ENT]` cut. Whether the
/// row is an enterprise item is read from the raw cell (any `[ENT` marker).
fn row_key(cell: &str) -> (String, bool) {
    let enterprise = cell.contains("[ENT");
    let plain = cell.replace('`', "");
    let plain = plain.trim();
    let key = plain.strip_suffix(ENTERPRISE_SUFFIX).unwrap_or(plain);
    (key.to_owned(), enterprise)
}

struct Chunk<'a> {
    token: String,
    lines: Vec<&'a str>,
}

/// Splits `lines` at headings. A heading whose first word starts with `token_prefix` (for example
/// `A.3.`) opens a chunk named by that word; any other heading closes the current chunk. `lead`
/// names the chunk that holds the lines before the first heading.
fn chunks<'a>(lines: &[&'a str], token_prefix: &str, lead: Option<&str>) -> Vec<Chunk<'a>> {
    let mut out: Vec<Chunk<'a>> = Vec::new();
    if let Some(token) = lead {
        out.push(Chunk {
            token: token.to_owned(),
            lines: Vec::new(),
        });
    }
    for &line in lines {
        if line.starts_with('#') {
            let word = line
                .trim_start_matches('#')
                .split_whitespace()
                .next()
                .unwrap_or_default();
            let token = if word.starts_with(token_prefix) {
                word.to_owned()
            } else {
                String::new()
            };
            out.push(Chunk {
                token,
                lines: Vec::new(),
            });
        } else if let Some(chunk) = out.last_mut() {
            chunk.lines.push(line);
        }
    }
    out.retain(|chunk| !chunk.token.is_empty());
    out
}

/// `A.3.13.1` becomes `A3.13.1`, `A.4` becomes `A4`, `A.4.1` becomes `A41`.
fn id_prefix(token: &str) -> String {
    match token {
        "A.4.1" => "A41".to_owned(),
        other => other.replacen("A.", "A", 1),
    }
}

fn status_rows(prefix: &str, body: &[&str]) -> Result<Vec<Row>, XtaskError> {
    let mut rows: Vec<Row> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for table in tables(body)? {
        let Some(status_col) = table.header.iter().position(|cell| *cell == STATUS_HEADER) else {
            continue;
        };
        for cells in &table.rows {
            let (key, enterprise) = row_key(cells.first().copied().unwrap_or_default());
            if key.is_empty() {
                return Err(XtaskError::Parity(format!(
                    "{prefix}: a table row has an empty key cell"
                )));
            }
            if !seen.insert(key.clone()) {
                return Err(XtaskError::Parity(format!(
                    "{prefix}: duplicate key `{key}`"
                )));
            }
            let status_cell = cells.get(status_col).copied().unwrap_or_default();
            rows.push(build_row(
                format!("{prefix}:{key}"),
                status_cell,
                enterprise,
                None,
            )?);
        }
    }
    Ok(rows)
}

fn extract_chunks(chunks: &[Chunk<'_>]) -> Result<Vec<Row>, XtaskError> {
    let mut rows = Vec::new();
    for chunk in chunks {
        let own = status_rows(&id_prefix(&chunk.token), &chunk.lines)?;
        let child_prefix = format!("{}.", chunk.token);
        let has_children = chunks
            .iter()
            .any(|other| other.token.starts_with(&child_prefix));
        if own.is_empty() && !has_children {
            return Err(XtaskError::Parity(format!(
                "design section {} has no table with a `{STATUS_HEADER}` column",
                chunk.token
            )));
        }
        rows.extend(own);
    }
    Ok(rows)
}

/// Rows of appendix A.3 (`A3.<section>:<key>`), A.4 (`A4:<key>`) and A.4.1 (`A41:<key>`). Every
/// section holds a table whose header has a `状态` column (or has subsections that do). A table
/// without that column is descriptive and skipped; a malformed table, a duplicate key within a
/// section and an unknown status word are errors.
pub fn extract_a3_a4(design: &str) -> Result<Vec<Row>, XtaskError> {
    let a3 = section(design, "### A.3 ", "### A.4 ")?;
    let mut rows = extract_chunks(&chunks(&a3, "A.3.", None))?;
    let a4 = section(design, "### A.4 ", "## ")?;
    rows.extend(extract_chunks(&chunks(&a4, "A.4.", Some("A.4")))?);
    Ok(rows)
}

/// Rows of the section 11 integration and fault-injection table (`S11:<scenario>`). The table has
/// no status column, so every row is [`RowStatus::FromEvidence`]: the gate reads the ledger
/// evidence to decide whether it is accepted or open.
pub fn extract_s11(design: &str) -> Result<Vec<Row>, XtaskError> {
    let body: Vec<&str> = design
        .lines()
        .skip_while(|line| !line.starts_with(S11_ANCHOR))
        .skip(1)
        .take_while(|line| !line.starts_with("## "))
        .collect();
    let table = tables(&body)?
        .into_iter()
        .next()
        .ok_or_else(|| XtaskError::Parity("section 11 scenario table is missing".to_owned()))?;
    if table.header.first() != Some(&"场景") {
        return Err(XtaskError::Parity(format!(
            "section 11 first table starts with `{}` instead of `场景`",
            table.header.first().copied().unwrap_or_default()
        )));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut rows = Vec::new();
    for cells in &table.rows {
        let (key, enterprise) = row_key(cells.first().copied().unwrap_or_default());
        if !seen.insert(key.clone()) {
            return Err(XtaskError::Parity(format!(
                "S11: duplicate scenario `{key}`"
            )));
        }
        rows.push(Row {
            id: RowId(format!("S11:{key}")),
            status: (RowStatus::FromEvidence, None),
            reason_cell: None,
            enterprise,
            credentials_ready: None,
            marker: false,
            endpoints: Vec::new(),
        });
    }
    Ok(rows)
}

/// The endpoint abbreviations of an A.1 `原生端点` cell: parenthetical remarks are dropped and the
/// rest is split at commas.
fn endpoint_abbreviations(cell: &str) -> Vec<String> {
    let mut depth = 0usize;
    let mut plain = String::new();
    for c in cell.chars() {
        match c {
            '（' | '(' => depth += 1,
            '）' | ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => plain.push(c),
            _ => {}
        }
    }
    plain
        .split([',', '，', '、'])
        .map(|part| part.trim().trim_matches('`').to_owned())
        .filter(|part| !part.is_empty())
        .collect()
}

/// Every gate row of the design: appendix A.1, A.2, A.3, A.4, A.4.1 and the section 11 scenario
/// table, with the A.2 domain counts and the baseline commit of [`extract_a1_a2`].
pub fn extract_all(design: &str) -> Result<Inventory, XtaskError> {
    let mut inventory = extract_a1_a2(design)?;
    inventory.rows.extend(extract_a3_a4(design)?);
    inventory.rows.extend(extract_s11(design)?);
    Ok(inventory)
}

/// The rows of an older design revision for the ratchet. A revision from before the keyed A.3
/// tables has no A.3, A.4 or A.4.1 rows, so those are empty for it; A.1, A.2 and section 11 must
/// parse.
pub fn extract_base_rows(design: &str) -> Result<Vec<Row>, XtaskError> {
    let mut rows = extract_a1_a2(design)?.rows;
    rows.extend(extract_a3_a4(design).unwrap_or_default());
    rows.extend(extract_s11(design)?);
    Ok(rows)
}
