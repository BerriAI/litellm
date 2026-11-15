use std::collections::{BTreeMap, BTreeSet};

use ::xtask::parity::rows::{Inventory, RowStatus, extract_a1_a2};
use litellm_test_suite::workspace_root;

fn design() -> String {
    std::fs::read_to_string(
        workspace_root().join("docs/superpowers/specs/2026-10-31-rust-rewrite-design.md"),
    )
    .unwrap()
}

fn inventory() -> Inventory {
    extract_a1_a2(&design()).unwrap()
}

fn section_lines<'a>(text: &'a str, start: &str, end: &str) -> Vec<&'a str> {
    text.lines()
        .skip_while(|line| !line.starts_with(start))
        .skip(1)
        .take_while(|line| !line.starts_with(end))
        .collect()
}

fn number_after(text: &str, prefix: &str) -> usize {
    let (_, rest) = text.split_once(prefix).unwrap();
    rest.chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap()
}

fn number_before(text: &str, suffix: &str) -> usize {
    let (head, _) = text.split_once(suffix).unwrap();
    let digits: String = head.chars().rev().take_while(char::is_ascii_digit).collect();
    digits.chars().rev().collect::<String>().parse().unwrap()
}

fn cells(line: &str) -> Vec<&str> {
    line.trim()
        .strip_prefix('|')
        .and_then(|inner| inner.strip_suffix('|'))
        .map(|inner| inner.split('|').map(str::trim).collect())
        .unwrap_or_default()
}

fn a1_text(design: &str) -> String {
    section_lines(design, "### A.1 ", "### A.2 ").join("\n")
}

fn a2_lines(design: &str) -> Vec<&str> {
    section_lines(design, "### A.2 ", "### A.3 ")
}

fn domain_headings<'a>(lines: &[&'a str]) -> Vec<&'a str> {
    lines
        .iter()
        .filter_map(|line| line.strip_prefix("#### "))
        .filter(|heading| heading.contains(" 条") && !heading.contains("不计入总数"))
        .collect()
}

fn heading_number(heading: &str) -> usize {
    let (_, tail) = heading.rsplit_once('（').unwrap();
    tail.chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap()
}

fn a2_rows_of<'a>(inv: &'a Inventory) -> Vec<&'a ::xtask::parity::rows::Row> {
    inv.rows.iter().filter(|row| row.id.0.starts_with("A2-")).collect()
}

#[test]
fn a1_rows_equal_the_table_rows_and_family_counts_equal_the_design_statement() {
    let design = design();
    let text = a1_text(&design);
    let inv = extract_a1_a2(&design).unwrap();
    let a1: Vec<_> = inv.rows.iter().filter(|r| r.id.0.starts_with("A1:")).collect();
    assert_eq!(a1.len(), number_before(&text, " 个 provider 逐行列出"));

    let statement = text
        .split_once("家族统计：")
        .and_then(|(_, rest)| rest.split_once('。'))
        .map(|(families, _)| families)
        .unwrap();
    let stated: BTreeMap<String, usize> = statement
        .split('，')
        .map(|part| {
            let (name, count) = part.rsplit_once(' ').unwrap();
            (name.trim().to_owned(), count.parse().unwrap())
        })
        .collect();
    assert_eq!(stated.values().sum::<usize>(), a1.len());

    let mut tabled: BTreeMap<String, usize> = BTreeMap::new();
    for line in text.lines().filter(|l| l.starts_with("| `")) {
        let parts = cells(line);
        if parts.len() == 8 {
            *tabled.entry(parts[1].to_owned()).or_default() += 1;
        }
    }
    assert_eq!(tabled, stated);
    assert!(a1.iter().all(|r| r.credentials_ready.is_some() && !r.enterprise));
}

#[test]
fn a1_non_provider_entries_are_not_counted_as_providers() {
    let design = design();
    let text = a1_text(&design);
    let inv = extract_a1_a2(&design).unwrap();
    let ids: BTreeSet<&str> = inv.rows.iter().map(|r| r.id.0.as_str()).collect();
    let (_, tail) = text.split_once("**非 provider 条目**").unwrap();
    let names: Vec<String> = tail
        .lines()
        .map(cells)
        .filter(|parts| parts.len() == 2 && parts[0].starts_with('`'))
        .map(|parts| parts[0].trim_matches('`').to_owned())
        .collect();
    assert_eq!(names.len(), number_before(&text, " 个非 provider 条目"));
    for name in names {
        assert!(!ids.contains(format!("A1:{name}").as_str()), "{name}");
    }
}

#[test]
fn a2_domains_are_the_headings_that_state_a_count_and_do_not_say_not_counted() {
    let design = design();
    let lines = a2_lines(&design);
    let inv = extract_a1_a2(&design).unwrap();
    let headings = domain_headings(&lines);
    let preamble = lines.join("\n");
    assert_eq!(inv.a2_domain_counts.len(), headings.len());
    assert_eq!(inv.a2_domain_counts.len(), number_after(&preamble, "分为 "));
    for ((_, count), heading) in inv.a2_domain_counts.iter().zip(&headings) {
        assert_eq!(*count, heading_number(heading), "{heading}");
    }
}

#[test]
fn a2_each_domain_row_count_equals_its_heading_count_and_the_sum_equals_the_a2_preamble() {
    let design = design();
    let lines = a2_lines(&design);
    let inv = extract_a1_a2(&design).unwrap();
    let preamble = lines.join("\n");
    for (number, count) in &inv.a2_domain_counts {
        let prefix = format!("A2-g{number:02}:");
        let rows = inv.rows.iter().filter(|r| r.id.0.starts_with(&prefix)).count();
        assert_eq!(rows, *count, "domain {number}");
    }
    let sum: usize = inv.a2_domain_counts.iter().map(|(_, count)| count).sum();
    assert_eq!(sum, number_after(&preamble, "共 **"));
    assert_eq!(a2_rows_of(&inv).len(), sum);
}

#[test]
fn a2_row_ids_are_unique() {
    let inv = inventory();
    let ids: BTreeSet<&str> = inv.rows.iter().map(|r| r.id.0.as_str()).collect();
    assert_eq!(ids.len(), inv.rows.len());
}

#[test]
fn a2_first_domain_is_chat_and_last_is_health_and_numbers_follow_heading_order() {
    let design = design();
    let lines = a2_lines(&design);
    let inv = extract_a1_a2(&design).unwrap();
    let headings = domain_headings(&lines);
    assert!(headings.first().unwrap().starts_with("Chat"));
    assert!(headings.last().unwrap().starts_with("Health"));
    let numbers: Vec<usize> = inv.a2_domain_counts.iter().map(|(n, _)| usize::from(*n)).collect();
    assert_eq!(numbers, (1..=headings.len()).collect::<Vec<_>>());
    let first = format!("A2-g{:02}:", 1);
    let last = format!("A2-g{:02}:", headings.len());
    assert!(inv.rows.iter().any(|r| r.id.0.starts_with(&first) && r.id.0.contains("chat/completions")));
    assert!(inv.rows.iter().any(|r| r.id.0.starts_with(&last) && r.id.0.contains("health")));
}

#[test]
fn a2_enterprise_rows_equal_the_preamble_statement() {
    let design = design();
    let lines = a2_lines(&design);
    let inv = extract_a1_a2(&design).unwrap();
    let preamble = lines.join("\n");
    let enterprise = a2_rows_of(&inv).iter().filter(|r| r.enterprise).count();
    assert_eq!(enterprise, number_after(&preamble, "其中 `[ENT]` "));
}

#[test]
fn a2_trailing_sections_are_excluded_from_the_domain_rows() {
    let design = design();
    let lines = a2_lines(&design);
    let inv = extract_a1_a2(&design).unwrap();
    let joined = lines.join("\n");
    let (_, tail) = joined.split_once("#### 源码中定义但未接入 app 的路由").unwrap();
    let unattached: BTreeSet<String> = tail
        .lines()
        .take_while(|line| !line.starts_with("#### 多处定义"))
        .map(cells)
        .filter(|parts| parts.len() == 5 && parts[3].contains("ROI calculator"))
        .map(|parts| format!("{} {}", parts[0], parts[1].trim_matches('`')))
        .collect();
    assert!(!unattached.is_empty());
    for row in a2_rows_of(&inv) {
        let (_, key) = row.id.0.split_once(':').unwrap();
        assert!(!unattached.contains(key), "{key}");
    }
}

#[test]
fn status_parse_takes_the_leading_word_and_the_reason_in_parentheses() {
    assert_eq!(RowStatus::parse("未开始").unwrap(), (RowStatus::NotStarted, None));
    assert_eq!(RowStatus::parse(" 已验收 ").unwrap(), (RowStatus::Accepted, None));
    assert_eq!(RowStatus::parse("待核实").unwrap(), (RowStatus::ToVerify, None));
    assert_eq!(
        RowStatus::parse("实现中（P3，D15：范围 a）").unwrap(),
        (RowStatus::InProgress, Some("P3，D15：范围 a".to_owned()))
    );
    assert_eq!(
        RowStatus::parse("不适用（旧系统未挂载（见 `x.py`）同路径另有实现）[设计方决定]").unwrap(),
        (RowStatus::NotApplicable, Some("旧系统未挂载（见 `x.py`）同路径另有实现".to_owned()))
    );
    assert_eq!(
        RowStatus::parse("未开始 [设计方决定]").unwrap(),
        (RowStatus::NotStarted, None)
    );
    assert!(RowStatus::parse("完成").is_err());
    assert!(RowStatus::parse("").is_err());
}

#[test]
fn baseline_commit_is_the_one_the_design_names() {
    let design = design();
    let inv = extract_a1_a2(&design).unwrap();
    let named = design
        .split_once("取自参考仓库 `main` 的 `")
        .and_then(|(_, rest)| rest.split_once('`'))
        .map(|(commit, _)| commit.to_owned())
        .unwrap();
    assert_eq!(inv.baseline_commit, named);
    assert!(inv.baseline_commit.chars().all(|c| c.is_ascii_hexdigit()));
}

#[test]
fn reason_cell_is_present_exactly_for_not_applicable_rows() {
    let inv = inventory();
    for row in &inv.rows {
        let not_applicable = row.status.0 == RowStatus::NotApplicable;
        assert_eq!(row.reason_cell.is_some(), not_applicable, "{}", row.id.0);
    }
}

fn inventory_ids() -> BTreeSet<String> {
    inventory().rows.into_iter().map(|row| row.id.0).collect()
}

fn ledger_with(evidence: &str) -> ::xtask::parity::ledger::Ledger {
    ::xtask::parity::ledger::Ledger::parse(&format!(
        "[meta]\nbaseline = \"a713ed6bab\"\n{evidence}"
    ))
    .unwrap()
}

const REPLAY_EVIDENCE: &str = "[[evidence]]\nid = \"e1\"\nrows = [\"A1:openai\"]\ntests = [\"e2e::replay::openai\"]\nkind = \"replay\"\nfresh = \"hours72\"\n";

#[test]
fn ledger_rejects_unknown_row_ids() {
    let ledger = ledger_with(
        "[[evidence]]\nid = \"e1\"\nrows = [\"A1:no_such_provider\"]\ntests = [\"t::a\"]\nkind = \"local\"\nfresh = \"hours72\"\n",
    );
    let err = ledger.expand(&inventory_ids()).unwrap_err().to_string();
    assert!(err.contains("A1:no_such_provider"), "{err}");
}

#[test]
fn ledger_accepts_a_known_row_and_maps_it_to_its_evidence() {
    let ledger = ledger_with(REPLAY_EVIDENCE);
    let expanded = ledger.expand(&inventory_ids()).unwrap();
    assert_eq!(expanded.len(), 1);
    assert_eq!(expanded["A1:openai"][0].id, "e1");
}

#[test]
fn selector_without_reviewer_is_rejected() {
    let ledger = ledger_with(
        "[[evidence]]\nid = \"e1\"\nrows = [\"A2-g01:*\"]\ntests = [\"t::a\"]\nkind = \"local\"\nfresh = \"hours72\"\nnote = \"covers the domain\"\n",
    );
    assert!(ledger.expand(&inventory_ids()).is_err());
    let no_note = ledger_with(
        "[[evidence]]\nid = \"e1\"\nrows = [\"A2-g01:*\"]\ntests = [\"t::a\"]\nkind = \"local\"\nfresh = \"hours72\"\nreviewer = \"r\"\n",
    );
    assert!(no_note.expand(&inventory_ids()).is_err());
}

#[test]
fn selector_expands_to_every_row_of_the_domain() {
    let inv = inventory();
    let ledger = ledger_with(
        "[[evidence]]\nid = \"e1\"\nrows = [\"A2-g01:*\"]\ntests = [\"t::a\"]\nkind = \"local\"\nfresh = \"hours72\"\nreviewer = \"r\"\nnote = \"covers the domain\"\n",
    );
    let ids: BTreeSet<String> = inv.rows.iter().map(|row| row.id.0.clone()).collect();
    let expanded = ledger.expand(&ids).unwrap();
    let domain_rows = ids.iter().filter(|id| id.starts_with("A2-g01:")).count();
    assert_eq!(domain_rows, inv.a2_domain_counts[0].1);
    assert_eq!(expanded.len(), domain_rows);
    assert!(expanded.keys().all(|id| id.starts_with("A2-g01:")));
}

#[test]
fn selector_that_matches_no_row_is_rejected() {
    let ledger = ledger_with(
        "[[evidence]]\nid = \"e1\"\nrows = [\"A2-g99:*\"]\ntests = [\"t::a\"]\nkind = \"local\"\nfresh = \"hours72\"\nreviewer = \"r\"\nnote = \"n\"\n",
    );
    assert!(ledger.expand(&inventory_ids()).is_err());
}

#[test]
fn bench_evidence_requires_an_artifact_and_replay_evidence_requires_tests() {
    use ::xtask::parity::ledger::Ledger;
    let head = "[meta]\nbaseline = \"a713ed6bab\"\n[[evidence]]\nid = \"e1\"\nrows = [\"A1:openai\"]\nfresh = \"days7\"\n";
    assert!(Ledger::parse(&format!("{head}kind = \"bench\"\n")).is_err());
    assert!(Ledger::parse(&format!("{head}kind = \"bench\"\nartifact = \"docs/bench/results/x/verdict.toml\"\n")).is_ok());
    assert!(Ledger::parse(&format!("{head}kind = \"drill\"\nartifact = \" \"\n")).is_err());
    assert!(Ledger::parse(&format!("{head}kind = \"rehearsal\"\nartifact = \"docs/release/rehearsals/x.toml\"\n")).is_ok());
    assert!(Ledger::parse(&format!("{head}kind = \"replay\"\n")).is_err());
    assert!(Ledger::parse(&format!("{head}kind = \"live\"\ntests = []\n")).is_err());
    assert!(Ledger::parse(&format!("{head}kind = \"sdk\"\ntests = [\"sdk::a\"]\n")).is_ok());
}

#[test]
fn duplicate_evidence_ids_are_rejected() {
    let text = format!("[meta]\nbaseline = \"a713ed6bab\"\n{REPLAY_EVIDENCE}{REPLAY_EVIDENCE}");
    let err = ::xtask::parity::ledger::Ledger::parse(&text).unwrap_err().to_string();
    assert!(err.contains("duplicate"), "{err}");
}

#[test]
fn ledger_rejects_unknown_fields_and_unknown_kinds() {
    use ::xtask::parity::ledger::Ledger;
    let head = "[meta]\nbaseline = \"a713ed6bab\"\n[[evidence]]\nid = \"e1\"\nrows = [\"A1:openai\"]\ntests = [\"t\"]\nfresh = \"days7\"\n";
    assert!(Ledger::parse(&format!("{head}kind = \"local\"\nstatus = \"已验收\"\n")).is_err());
    assert!(Ledger::parse(&format!("{head}kind = \"manual\"\n")).is_err());
    assert!(Ledger::parse("[meta]\nbaseline = \"\"\n").is_err());
}

#[test]
fn waiver_with_equal_proposer_and_approver_is_rejected() {
    use ::xtask::parity::ledger::parse_waivers;
    let waiver = |proposer: &str, approver: &str| {
        format!("[[waiver]]\nrow = \"A1:vllm\"\nreason = \"in-process mode\"\nproposer = \"{proposer}\"\napprover = \"{approver}\"\nanchor = \"A1:vllm\"\n")
    };
    assert!(parse_waivers(&waiver("p", "p")).is_err());
    let parsed = parse_waivers(&waiver("p", "q")).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].approver, "q");
    assert!(parse_waivers("waiver = []\n").unwrap().is_empty());
}

#[test]
fn empty_approvers_fail_closed_in_strict_mode_only() {
    use ::xtask::parity::ledger::{load_approvers, parse_approvers};
    assert!(parse_approvers("approvers = []\n", true).is_err());
    assert!(parse_approvers("", true).is_err());
    assert!(parse_approvers("approvers = []\n", false).unwrap().0.is_empty());
    assert_eq!(parse_approvers("approvers = [\"a\", \"b\"]\n", true).unwrap().0, ["a", "b"]);
    assert!(parse_approvers("approvers = [\"a\", \"a\"]\n", false).is_err());
    assert!(parse_approvers("approvers = [\" \"]\n", false).is_err());
    let dir = litellm_test_suite::dist_dir("parity_approvers_missing").unwrap();
    assert!(load_approvers(&dir.join("absent.toml"), false).is_err());
}

#[test]
fn shipped_parity_files_load_and_the_ledger_baseline_is_the_design_baseline() {
    use ::xtask::parity::ledger::{Ledger, load_approvers, load_waivers};
    let root = workspace_root().join("docs/parity");
    let ledger = Ledger::load(&root.join("ledger.toml")).unwrap();
    load_waivers(&root.join("waivers.toml")).unwrap();
    load_approvers(&root.join("approvers.toml"), false).unwrap();
    assert_eq!(ledger.meta_baseline, inventory().baseline_commit);
}
