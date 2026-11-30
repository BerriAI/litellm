use crate::XtaskError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowStatus {
    NotStarted,
    InProgress,
    Accepted,
    NotApplicable,
    ToVerify,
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inventory {
    pub rows: Vec<Row>,
    pub a2_domain_counts: Vec<(u8, usize)>,
    pub baseline_commit: String,
}

struct Table<'a> {
    header: Vec<&'a str>,
    rows: Vec<Vec<&'a str>>,
}

fn split_cells(line: &str) -> Option<Vec<&str>> {
    let inner = line.trim().strip_prefix('|')?.strip_suffix('|')?;
    Some(inner.split('|').map(str::trim).collect())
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
    })
}

fn a1_rows(design: &str) -> Result<Vec<Row>, XtaskError> {
    let lines = section(design, "### A.1 ", "### A.2 ")?;
    let table = tables(&lines)?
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
                _endpoints,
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
            build_row(
                format!("A1:{}", provider.trim_matches('`')),
                status,
                false,
                Some(credentials_ready),
            )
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
    let mut rows = a1_rows(design)?;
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
        a2_domain_counts,
        baseline_commit,
    })
}
