use std::collections::{BTreeMap, BTreeSet};

use ::xtask::parity::rows::{
    Inventory, RowStatus, extract_a1_a2, extract_a3_a4, extract_all, extract_base_rows, extract_s11,
};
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
    let digits: String = head
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect();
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

fn a2_rows_of(inv: &Inventory) -> Vec<&::xtask::parity::rows::Row> {
    inv.rows
        .iter()
        .filter(|row| row.id.0.starts_with("A2-"))
        .collect()
}

#[test]
fn a1_rows_equal_the_table_rows_and_family_counts_equal_the_design_statement() {
    let design = design();
    let text = a1_text(&design);
    let inv = extract_a1_a2(&design).unwrap();
    let a1: Vec<_> = inv
        .rows
        .iter()
        .filter(|r| r.id.0.starts_with("A1:"))
        .collect();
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
    assert!(
        a1.iter()
            .all(|r| r.credentials_ready.is_some() && !r.enterprise)
    );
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
        let rows = inv
            .rows
            .iter()
            .filter(|r| r.id.0.starts_with(&prefix))
            .count();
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
    let numbers: Vec<usize> = inv
        .a2_domain_counts
        .iter()
        .map(|(n, _)| usize::from(*n))
        .collect();
    assert_eq!(numbers, (1..=headings.len()).collect::<Vec<_>>());
    let first = format!("A2-g{:02}:", 1);
    let last = format!("A2-g{:02}:", headings.len());
    assert!(
        inv.rows
            .iter()
            .any(|r| r.id.0.starts_with(&first) && r.id.0.contains("chat/completions"))
    );
    assert!(
        inv.rows
            .iter()
            .any(|r| r.id.0.starts_with(&last) && r.id.0.contains("health"))
    );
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
    let (_, tail) = joined
        .split_once("#### 源码中定义但未接入 app 的路由")
        .unwrap();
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
    assert_eq!(
        RowStatus::parse("未开始").unwrap(),
        (RowStatus::NotStarted, None)
    );
    assert_eq!(
        RowStatus::parse(" 已验收 ").unwrap(),
        (RowStatus::Accepted, None)
    );
    assert_eq!(
        RowStatus::parse("待核实").unwrap(),
        (RowStatus::ToVerify, None)
    );
    assert_eq!(
        RowStatus::parse("实现中（P3，D15：范围 a）").unwrap(),
        (RowStatus::InProgress, Some("P3，D15：范围 a".to_owned()))
    );
    assert_eq!(
        RowStatus::parse("不适用（旧系统未挂载（见 `x.py`）同路径另有实现）[设计方决定]").unwrap(),
        (
            RowStatus::NotApplicable,
            Some("旧系统未挂载（见 `x.py`）同路径另有实现".to_owned())
        )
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
    assert!(
        Ledger::parse(&format!(
            "{head}kind = \"bench\"\nartifact = \"docs/bench/results/x/verdict.toml\"\n"
        ))
        .is_ok()
    );
    assert!(Ledger::parse(&format!("{head}kind = \"drill\"\nartifact = \" \"\n")).is_err());
    assert!(
        Ledger::parse(&format!(
            "{head}kind = \"rehearsal\"\nartifact = \"docs/release/rehearsals/x.toml\"\n"
        ))
        .is_ok()
    );
    assert!(Ledger::parse(&format!("{head}kind = \"replay\"\n")).is_err());
    assert!(Ledger::parse(&format!("{head}kind = \"live\"\ntests = []\n")).is_err());
    assert!(Ledger::parse(&format!("{head}kind = \"sdk\"\ntests = [\"sdk::a\"]\n")).is_ok());
}

#[test]
fn duplicate_evidence_ids_are_rejected() {
    let text = format!("[meta]\nbaseline = \"a713ed6bab\"\n{REPLAY_EVIDENCE}{REPLAY_EVIDENCE}");
    let err = ::xtask::parity::ledger::Ledger::parse(&text)
        .unwrap_err()
        .to_string();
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
    use ::xtask::parity::ledger::{Approvers, parse_waivers};
    let two = Approvers(vec!["p".to_owned(), "q".to_owned()]);
    let waiver = |proposer: &str, approver: &str| {
        format!(
            "[[waiver]]\nrow = \"A1:vllm\"\nreason = \"in-process mode\"\nproposer = \"{proposer}\"\napprover = \"{approver}\"\nanchor = \"A1:vllm\"\n"
        )
    };
    assert!(parse_waivers(&waiver("p", "p"), &two).is_err());
    let parsed = parse_waivers(&waiver("p", "q"), &two).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].approver, "q");
    assert!(parse_waivers("waiver = []\n", &two).unwrap().is_empty());
}

#[test]
fn waiver_of_the_sole_approver_parses_and_a_self_approved_waiver_of_anyone_else_is_rejected() {
    use ::xtask::parity::ledger::{Approvers, parse_waivers};
    let waiver = |person: &str| {
        format!(
            "[[waiver]]\nrow = \"A1:vllm\"\nreason = \"in-process mode\"\nproposer = \"{person}\"\napprover = \"{person}\"\nanchor = \"A1:vllm\"\n"
        )
    };
    let sole = Approvers(vec!["owner".to_owned()]);
    assert_eq!(parse_waivers(&waiver("owner"), &sole).unwrap().len(), 1);
    assert!(parse_waivers(&waiver("stranger"), &sole).is_err());
    assert!(parse_waivers(&waiver("owner"), &Approvers(Vec::new())).is_err());
    let two = Approvers(vec!["owner".to_owned(), "second".to_owned()]);
    assert!(parse_waivers(&waiver("owner"), &two).is_err());
}

#[test]
fn empty_approvers_fail_closed_in_strict_mode_only() {
    use ::xtask::parity::ledger::{load_approvers, parse_approvers};
    assert!(parse_approvers("approvers = []\n", true).is_err());
    assert!(parse_approvers("", true).is_err());
    assert!(
        parse_approvers("approvers = []\n", false)
            .unwrap()
            .0
            .is_empty()
    );
    assert_eq!(
        parse_approvers("approvers = [\"a\", \"b\"]\n", true)
            .unwrap()
            .0,
        ["a", "b"]
    );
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
    let approvers = load_approvers(&root.join("approvers.toml"), true).unwrap();
    load_waivers(&root.join("waivers.toml"), &approvers).unwrap();
    assert_eq!(ledger.meta_baseline, inventory().baseline_commit);
}

fn minimal_design(a1_status: &str, a2_status: &str) -> String {
    format!(
        "### A.1 Provider\n\n其中 1 个 provider 逐行列出。\n\n| provider | 家族 | 端点 | 鉴权 | 差异 | crate | 凭证 | 状态 |\n|---|---|---|---|---|---|---|---|\n| `acme` | f | chat | Bearer | none | infra | 是 | {a1_status} |\n\n### A.2 HTTP\n\n共 **1** 条，提交 `abc123`。\n\n#### Chat（1 条）\n\n| 方法 | 旧路径 | 来源 | 企业 | 状态 |\n|---|---|---|---|---|\n| POST | `/v1/chat` | `P/x.py` |  | {a2_status} |\n\n### A.3 Next\n"
    )
}

#[test]
fn a_status_cell_with_a_decision_marker_is_flagged_and_one_without_is_not() {
    let marked = extract_a1_a2(&minimal_design(
        "未开始 [设计方决定]",
        "不适用（旧系统未挂载）[用户决定]",
    ))
    .unwrap();
    assert!(
        marked.rows.iter().all(|row| row.marker),
        "{:?}",
        marked.rows
    );

    let plain = extract_a1_a2(&minimal_design("未开始", "实现中（P3）")).unwrap();
    assert!(plain.rows.iter().all(|row| !row.marker), "{:?}", plain.rows);

    let mixed = extract_a1_a2(&minimal_design("未开始 [用户决定]", "未开始")).unwrap();
    let flags: Vec<bool> = mixed.rows.iter().map(|row| row.marker).collect();
    assert_eq!(flags, [true, false]);
    assert_eq!(mixed.baseline_commit, "abc123");
}

#[test]
fn a1_stated_provider_count_is_read_from_the_design_and_a_section_without_it_is_an_error() {
    let design = design();
    let inv = extract_a1_a2(&design).unwrap();
    assert_eq!(
        inv.a1_stated_count,
        number_before(&a1_text(&design), " 个 provider 逐行列出")
    );
    assert_eq!(
        inv.a1_stated_count,
        inv.rows
            .iter()
            .filter(|r| r.id.0.starts_with("A1:"))
            .count()
    );
    assert_eq!(
        extract_a1_a2(&minimal_design("未开始", "未开始"))
            .unwrap()
            .a1_stated_count,
        1
    );
    let unstated = minimal_design("未开始", "未开始").replace("其中 1 个 provider 逐行列出。", "");
    assert!(extract_a1_a2(&unstated).is_err());
}

#[test]
fn a_not_applicable_row_keeps_its_raw_status_cell_as_the_reason_cell() {
    let inv = extract_a1_a2(&minimal_design(
        "未开始",
        "不适用（旧系统未挂载）[设计方决定]",
    ))
    .unwrap();
    let a2 = inv
        .rows
        .iter()
        .find(|row| row.id.0.starts_with("A2-"))
        .unwrap();
    assert_eq!(a2.id.0, "A2-g01:POST /v1/chat");
    assert_eq!(
        a2.reason_cell.as_deref(),
        Some("不适用（旧系统未挂载）[设计方决定]")
    );
    assert!(
        inv.rows
            .iter()
            .find(|row| row.id.0 == "A1:acme")
            .unwrap()
            .reason_cell
            .is_none()
    );
}

#[test]
fn a_domain_table_with_a_foreign_header_is_an_error_not_a_silent_skip() {
    let design = minimal_design("未开始", "未开始").replace("| 方法 | 旧路径", "| verb | 旧路径");
    assert!(extract_a1_a2(&design).is_err());
}

#[test]
fn a_provider_row_carries_its_credentials_readiness() {
    let inv = extract_a1_a2(&minimal_design("未开始", "未开始")).unwrap();
    let ready = inv.rows.iter().find(|row| row.id.0 == "A1:acme").unwrap();
    assert_eq!(ready.credentials_ready, Some(true));
    let missing =
        extract_a1_a2(&minimal_design("未开始", "未开始").replace("| 是 |", "| 否 |")).unwrap();
    let row = missing
        .rows
        .iter()
        .find(|row| row.id.0 == "A1:acme")
        .unwrap();
    assert_eq!(row.credentials_ready, Some(false));
    let bad = minimal_design("未开始", "未开始").replace("| 是 |", "| 也许 |");
    assert!(extract_a1_a2(&bad).is_err());
}

#[test]
fn an_enterprise_route_is_flagged_and_a_plain_one_is_not() {
    let design = minimal_design("未开始", "未开始")
        .replace("|  | 未开始 |\n\n### A.3", "| ENT | 未开始 |\n\n### A.3");
    assert_ne!(design, minimal_design("未开始", "未开始"));
    let inv = extract_a1_a2(&design).unwrap();
    let route = inv
        .rows
        .iter()
        .find(|row| row.id.0.starts_with("A2-"))
        .unwrap();
    assert!(route.enterprise);
    let plain = extract_a1_a2(&minimal_design("未开始", "未开始")).unwrap();
    assert!(!plain.rows.iter().any(|row| row.enterprise));
}

mod results_parsing {
    use ::xtask::parity::results::{SkipRow, TestOutcome, parse_list, parse_run, parse_skipped};

    const FIXTURE_HINT: &str = "capture it as fixtures/xtask/CAPTURE.md says";

    fn captured(name: &str) -> String {
        let path = litellm_test_suite::fixture_path(&format!("xtask/{name}"));
        std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("{}: {err}; {FIXTURE_HINT}", path.display()))
    }

    #[test]
    fn the_captured_list_output_names_every_harness_test() {
        let text = captured("libtest_list.txt");
        let listed = parse_list(&text);
        let test_lines = text.lines().filter(|line| line.ends_with(": test")).count();
        assert!(!listed.is_empty());
        assert_eq!(listed.len(), test_lines);
        assert!(
            listed.iter().all(|id| id.starts_with("harness::")),
            "{listed:?}"
        );
    }

    #[test]
    fn the_captured_run_output_accounts_for_the_listed_tests() {
        let listed = parse_list(&captured("libtest_list.txt"));
        let outcomes = parse_run(&captured("libtest_run.txt")).unwrap();
        assert!(!outcomes.is_empty());
        assert!(
            outcomes.keys().all(|id| listed.contains(id)),
            "a test ran that the list does not name"
        );
        assert!(
            listed.iter().all(|id| outcomes.contains_key(id)),
            "a listed test has no result line, so the run was filtered or cut short"
        );
    }

    #[test]
    fn list_parser_reads_only_test_entries() {
        let listed = parse_list(
            "harness::a::first: test\nharness::b::second: test\nharness::c::bench: benchmark\n\n2 tests, 0 benchmarks\n",
        );
        assert_eq!(
            listed.into_iter().collect::<Vec<_>>(),
            ["harness::a::first", "harness::b::second"]
        );
    }

    #[test]
    fn run_parser_maps_ok_failed_and_ignored() {
        let outcomes = parse_run(
            "running 3 tests\ntest a::passes ... ok\ntest a::breaks ... FAILED\ntest a::later ... ignored\ntest a::why ... ignored, needs a vendor\n\nfailures:\n\nfailures:\n    a::breaks\n\ntest result: FAILED. 1 passed; 1 failed; 2 ignored; 0 measured; 5 filtered out\n",
        )
        .unwrap();
        assert_eq!(outcomes["a::passes"], TestOutcome::Ok);
        assert_eq!(outcomes["a::breaks"], TestOutcome::Failed);
        assert_eq!(outcomes["a::later"], TestOutcome::Ignored);
        assert_eq!(outcomes["a::why"], TestOutcome::Ignored);
        assert_eq!(outcomes.len(), 4);
    }

    #[test]
    fn slow_test_notice_lines_are_informational_and_the_final_ok_still_counts() {
        let outcomes = parse_run(
            "running 1 test\ntest live::slow has been running for over 60 seconds\ntest live::slow ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n",
        )
        .unwrap();
        assert_eq!(outcomes["live::slow"], TestOutcome::Ok);
        assert_eq!(outcomes.len(), 1);
    }

    #[test]
    fn slow_test_notice_alone_is_not_a_result() {
        let outcomes = parse_run("test live::slow has been running for over 60 seconds\n").unwrap();
        assert!(outcomes.is_empty());
    }

    #[test]
    fn a_truly_unrecognised_test_line_is_an_error() {
        assert!(parse_run("test a::b went sideways\n").is_err());
        assert!(parse_run("test a::b ... maybe\n").is_err());
    }

    #[test]
    fn failure_output_inside_the_failures_block_is_not_parsed() {
        let outcomes = parse_run(
            "test a::breaks ... FAILED\n\nfailures:\n\n---- a::breaks stdout ----\ntest inner line that is not a result\nthread panicked\n\nfailures:\n    a::breaks\n\ntest result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n",
        )
        .unwrap();
        assert_eq!(outcomes.len(), 1);
    }

    #[test]
    fn filtered_out_tests_are_absent_from_the_outcomes() {
        let text = "running 1 test\ntest a::selected ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out\n";
        let outcomes = parse_run(text).unwrap();
        assert!(!outcomes.contains_key("a::other"));
        assert!(outcomes.contains_key("a::selected"));
    }

    #[test]
    fn skipped_parser_splits_test_and_reason_on_the_first_tab() {
        let rows = parse_skipped("a::live\tno credential\twith a tab\nb::live\tno host\n").unwrap();
        assert_eq!(
            rows,
            [
                SkipRow {
                    test: "a::live".into(),
                    reason: "no credential\twith a tab".into()
                },
                SkipRow {
                    test: "b::live".into(),
                    reason: "no host".into()
                }
            ]
        );
    }

    #[test]
    fn skipped_parser_rejects_rows_without_a_tab_or_a_reason() {
        assert!(parse_skipped("a::live no tab\n").is_err());
        assert!(parse_skipped("a::live\t\n").is_err());
        assert!(parse_skipped("\treason\n").is_err());
    }

    #[test]
    fn load_treats_a_missing_skipped_file_as_no_skips() {
        let dir = litellm_test_suite::workspace_root().join("dist/test_suite/results_load");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("list.txt"), "a::one: test\n").unwrap();
        std::fs::write(dir.join("run.txt"), "test a::one ... ok\n").unwrap();
        let run = ::xtask::parity::results::load(&dir.join("list.txt"), &dir.join("run.txt"), None)
            .unwrap();
        assert!(run.skipped.is_empty());
        assert!(run.listed.contains("a::one"));
        assert_eq!(run.outcomes["a::one"], TestOutcome::Ok);
        assert!(
            ::xtask::parity::results::load(
                &dir.join("list.txt"),
                &dir.join("run.txt"),
                Some(&dir.join("absent.tsv"))
            )
            .is_err()
        );
    }
}

mod gate_rules {
    use ::xtask::parity::cli::parse_args;
    use ::xtask::parity::gate::{
        Evaluation, ParityFinding, ParityRule, Profile, Report, RunArtifact, check_counts, evaluate,
    };
    use ::xtask::parity::ledger::{Approvers, Ledger, Waiver};
    use ::xtask::parity::ratchet::{compare, compare_waivers};
    use ::xtask::parity::results::{Run, SkipRow, TestOutcome};
    use ::xtask::parity::rows::{Inventory, Row, RowId, RowStatus};
    use jiff::Timestamp;

    const NOW: i64 = 1_800_000_000;

    fn row(id: &str, status: RowStatus, reason: Option<&str>) -> Row {
        Row {
            id: RowId(id.to_owned()),
            status: (status, reason.map(str::to_owned)),
            reason_cell: None,
            enterprise: false,
            credentials_ready: None,
            marker: false,
            endpoints: Vec::new(),
        }
    }

    fn ledger(evidence: &str) -> Ledger {
        Ledger::parse(&format!("[meta]\nbaseline = \"abc\"\n{evidence}")).unwrap()
    }

    fn replay_evidence(rows: &str, tests: &str) -> String {
        format!(
            "[[evidence]]\nid = \"e1\"\nrows = [{rows}]\ntests = [{tests}]\nkind = \"replay\"\nfresh = \"hours72\"\n"
        )
    }

    fn passing_run(tests: &[&str], hours_ago: i64, tip_valid: bool) -> RunArtifact {
        RunArtifact {
            run: Run {
                listed: tests.iter().map(|t| (*t).to_owned()).collect(),
                outcomes: tests
                    .iter()
                    .map(|t| ((*t).to_owned(), TestOutcome::Ok))
                    .collect(),
                skipped: Vec::new(),
            },
            started_at: Timestamp::from_second(NOW - hours_ago * 3600).unwrap(),
            source_tip: "tip".to_owned(),
            tip_valid,
        }
    }

    fn evaluate_with(
        rows: &[Row],
        ledger: &Ledger,
        waivers: &[Waiver],
        runs: &[RunArtifact],
        profile: Profile,
    ) -> Report {
        let approvers = Approvers(vec!["lead".to_owned()]);
        evaluate(
            rows,
            &Evaluation {
                ledger,
                waivers,
                approvers: &approvers,
                runs,
                profile,
                as_of: Timestamp::from_second(NOW).unwrap(),
                artifact_ok: &|_| true,
            },
        )
    }

    fn rules(report: &Report) -> Vec<ParityRule> {
        report.findings.iter().map(|f| f.rule).collect()
    }

    #[test]
    fn accepted_row_without_evidence_fails() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let report = evaluate_with(&rows, &ledger(""), &[], &[], Profile::Rc);
        assert_eq!(rules(&report), [ParityRule::R3EvidenceMissing]);
        assert!(report.blocking());
    }

    #[test]
    fn accepted_row_with_a_passing_listed_test_passes() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let ledger = ledger(&replay_evidence("\"A1:x\"", "\"t::one\""));
        let report = evaluate_with(
            &rows,
            &ledger,
            &[],
            &[passing_run(&["t::one"], 1, true)],
            Profile::Cutover,
        );
        assert!(report.findings.is_empty());
        assert_eq!(report.accepted, 1);
    }

    #[test]
    fn accepted_row_whose_test_is_missing_from_the_list_fails() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let ledger = ledger(&replay_evidence("\"A1:x\"", "\"t::one\""));
        let mut run = passing_run(&["t::one"], 1, true);
        run.run.listed.clear();
        let report = evaluate_with(&rows, &ledger, &[], &[run], Profile::Rc);
        assert_eq!(rules(&report), [ParityRule::R3TestNotPassed]);
    }

    #[test]
    fn accepted_row_whose_test_is_in_skipped_fails_even_when_outcome_is_ok() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let ledger = ledger(&replay_evidence("\"A1:x\"", "\"t::one\""));
        let mut run = passing_run(&["t::one"], 1, true);
        run.run.skipped.push(SkipRow {
            test: "t::one".into(),
            reason: "no credential".into(),
        });
        let report = evaluate_with(&rows, &ledger, &[], &[run], Profile::Rc);
        assert_eq!(rules(&report), [ParityRule::R3TestNotPassed]);
    }

    #[test]
    fn failed_or_ignored_outcomes_are_not_passes() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let ledger = ledger(&replay_evidence("\"A1:x\"", "\"t::one\""));
        for outcome in [TestOutcome::Failed, TestOutcome::Ignored] {
            let mut run = passing_run(&["t::one"], 1, true);
            run.run.outcomes.insert("t::one".into(), outcome);
            let report = evaluate_with(&rows, &ledger, &[], &[run], Profile::Rc);
            assert_eq!(rules(&report), [ParityRule::R3TestNotPassed]);
        }
    }

    #[test]
    fn run_evidence_is_stale_at_73_hours_and_valid_at_71() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let ledger = ledger(&replay_evidence("\"A1:x\"", "\"t::one\""));
        let stale = evaluate_with(
            &rows,
            &ledger,
            &[],
            &[passing_run(&["t::one"], 73, true)],
            Profile::Rc,
        );
        assert_eq!(rules(&stale), [ParityRule::R6Stale]);
        let fresh = evaluate_with(
            &rows,
            &ledger,
            &[],
            &[passing_run(&["t::one"], 71, true)],
            Profile::Rc,
        );
        assert!(fresh.findings.is_empty());
    }

    #[test]
    fn seven_day_evidence_is_valid_at_six_days_and_stale_at_eight() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let ledger = ledger(&replay_evidence("\"A1:x\"", "\"t::one\"").replace("hours72", "days7"));
        let six = evaluate_with(
            &rows,
            &ledger,
            &[],
            &[passing_run(&["t::one"], 144, true)],
            Profile::Rc,
        );
        assert!(six.findings.is_empty());
        let eight = evaluate_with(
            &rows,
            &ledger,
            &[],
            &[passing_run(&["t::one"], 192, true)],
            Profile::Rc,
        );
        assert_eq!(rules(&eight), [ParityRule::R6Stale]);
    }

    #[test]
    fn run_with_an_invalid_source_tip_is_not_evidence() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let ledger = ledger(&replay_evidence("\"A1:x\"", "\"t::one\""));
        let report = evaluate_with(
            &rows,
            &ledger,
            &[],
            &[passing_run(&["t::one"], 1, false)],
            Profile::Rc,
        );
        assert_eq!(rules(&report), [ParityRule::R3TestNotPassed]);
    }

    #[test]
    fn not_applicable_with_an_empty_or_placeholder_reason_fails() {
        let mut empty = row("A1:x", RowStatus::NotApplicable, None);
        empty.marker = true;
        let mut placeholder = row("A1:y", RowStatus::NotApplicable, Some("附理由"));
        placeholder.marker = true;
        let report = evaluate_with(&[empty, placeholder], &ledger(""), &[], &[], Profile::Rc);
        assert_eq!(
            rules(&report),
            [ParityRule::R4ReasonMissing, ParityRule::R4ReasonPlaceholder]
        );
    }

    #[test]
    fn not_applicable_without_waiver_or_design_marker_fails_even_from_not_started() {
        let rows = [row(
            "A1:x",
            RowStatus::NotApplicable,
            Some("vendor has no such endpoint"),
        )];
        let report = evaluate_with(&rows, &ledger(""), &[], &[], Profile::Rc);
        assert_eq!(rules(&report), [ParityRule::R4NoWaiver]);
    }

    fn waiver(row: &str, proposer: &str, approver: &str) -> Waiver {
        Waiver {
            row: row.to_owned(),
            reason: "r".into(),
            proposer: proposer.into(),
            approver: approver.into(),
            anchor: "a".into(),
        }
    }

    #[test]
    fn not_applicable_with_a_valid_waiver_or_marker_passes() {
        let rows = [row(
            "A1:x",
            RowStatus::NotApplicable,
            Some("vendor has no such endpoint"),
        )];
        let waived = evaluate_with(
            &rows,
            &ledger(""),
            &[waiver("A1:x", "dev", "lead")],
            &[],
            Profile::Rc,
        );
        assert!(waived.findings.is_empty());
        let mut marked = row(
            "A1:x",
            RowStatus::NotApplicable,
            Some("vendor has no such endpoint"),
        );
        marked.marker = true;
        assert!(
            evaluate_with(&[marked], &ledger(""), &[], &[], Profile::Rc)
                .findings
                .is_empty()
        );
    }

    #[test]
    fn waiver_from_an_unlisted_approver_does_not_count() {
        let rows = [row(
            "A1:x",
            RowStatus::NotApplicable,
            Some("vendor has no such endpoint"),
        )];
        let report = evaluate_with(
            &rows,
            &ledger(""),
            &[waiver("A1:x", "dev", "stranger")],
            &[],
            Profile::Rc,
        );
        assert_eq!(rules(&report), [ParityRule::R4NoWaiver]);
    }

    fn evaluate_with_approvers(rows: &[Row], waivers: &[Waiver], approvers: &[&str]) -> Report {
        let approvers = Approvers(approvers.iter().map(|name| (*name).to_owned()).collect());
        evaluate(
            rows,
            &Evaluation {
                ledger: &ledger(""),
                waivers,
                approvers: &approvers,
                runs: &[],
                profile: Profile::Cutover,
                as_of: Timestamp::from_second(NOW).unwrap(),
                artifact_ok: &|_| true,
            },
        )
    }

    #[test]
    fn single_named_approver_holding_every_role_is_accepted_and_two_approvers_stay_distinct() {
        let rows = [row(
            "A1:x",
            RowStatus::NotApplicable,
            Some("vendor has no such endpoint"),
        )];
        let own = [waiver("A1:x", "lead", "lead")];
        assert!(
            evaluate_with_approvers(&rows, &own, &["lead"])
                .findings
                .is_empty()
        );
        assert_eq!(
            rules(&evaluate_with_approvers(&rows, &own, &["lead", "second"])),
            [ParityRule::R4NoWaiver]
        );
        assert_eq!(
            rules(&evaluate_with_approvers(
                &rows,
                &[waiver("A1:x", "stranger", "stranger")],
                &["lead"]
            )),
            [ParityRule::R4NoWaiver]
        );
    }

    #[test]
    fn rc_reports_open_rows_without_failing_and_cutover_fails() {
        let rows = [
            row("A1:a", RowStatus::NotStarted, None),
            row("A1:b", RowStatus::InProgress, None),
            row("A1:c", RowStatus::ToVerify, None),
        ];
        let rc = evaluate_with(&rows, &ledger(""), &[], &[], Profile::Rc);
        assert!(!rc.blocking());
        assert_eq!(rc.open.len(), 3);
        let cutover = evaluate_with(&rows, &ledger(""), &[], &[], Profile::Cutover);
        assert!(cutover.blocking());
    }

    #[test]
    fn a1_accepted_row_with_credentials_not_ready_fails() {
        let mut provider = row("A1:x", RowStatus::Accepted, None);
        provider.credentials_ready = Some(false);
        let ledger = ledger(&replay_evidence("\"A1:x\"", "\"t::one\""));
        let report = evaluate_with(
            &[provider],
            &ledger,
            &[],
            &[passing_run(&["t::one"], 1, true)],
            Profile::Rc,
        );
        assert_eq!(rules(&report), [ParityRule::R7CredentialsNotReady]);
    }

    #[test]
    fn enterprise_row_needs_a_license_gate_evidence() {
        let mut ent = row("A2-g01:GET /x", RowStatus::Accepted, None);
        ent.enterprise = true;
        let run = passing_run(&["t::one"], 1, true);
        let without = ledger(&replay_evidence("\"A2-g01:GET /x\"", "\"t::one\""));
        let report = evaluate_with(
            std::slice::from_ref(&ent),
            &without,
            &[],
            std::slice::from_ref(&run),
            Profile::Rc,
        );
        assert_eq!(rules(&report), [ParityRule::R10EnterpriseGate]);
        let with = ledger(&format!(
            "{}license_gate = true\n",
            replay_evidence("\"A2-g01:GET /x\"", "\"t::one\"")
        ));
        assert!(
            evaluate_with(&[ent], &with, &[], &[run], Profile::Rc)
                .findings
                .is_empty()
        );
    }

    fn selector_ledger() -> Ledger {
        ledger(&format!(
            "{}reviewer = \"rev\"\nnote = \"whole domain\"\n",
            replay_evidence("\"A2-g01:*\"", "\"t::one\"")
        ))
    }

    #[test]
    fn selector_for_an_a2_row_is_refused_in_cutover_and_allowed_in_rc() {
        let rows = [row("A2-g01:GET /x", RowStatus::Accepted, None)];
        let runs = [passing_run(&["t::one"], 1, true)];
        let cutover = evaluate_with(&rows, &selector_ledger(), &[], &runs, Profile::Cutover);
        assert_eq!(rules(&cutover), [ParityRule::R11SelectorNotAllowed]);
        let rc = evaluate_with(&rows, &selector_ledger(), &[], &runs, Profile::Rc);
        assert!(rc.findings.is_empty());
    }

    #[test]
    fn report_lists_coarse_selector_rows() {
        let rows = [
            row("A2-g01:GET /x", RowStatus::Accepted, None),
            row("A2-g01:GET /y", RowStatus::Accepted, None),
            row("A2-g02:GET /z", RowStatus::NotStarted, None),
        ];
        let report = evaluate_with(
            &rows,
            &selector_ledger(),
            &[],
            &[passing_run(&["t::one"], 1, true)],
            Profile::Rc,
        );
        assert_eq!(report.coarse_rows, ["A2-g01:GET /x", "A2-g01:GET /y"]);
    }

    #[test]
    fn evidence_naming_an_unknown_row_is_an_orphan() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let ledger = ledger(&replay_evidence("\"A1:gone\"", "\"t::one\""));
        let report = evaluate_with(&rows, &ledger, &[], &[], Profile::Rc);
        assert_eq!(rules(&report), [ParityRule::R5Orphan]);
    }

    #[test]
    fn counts_check_flags_domain_mismatch_and_baseline_drift() {
        let inventory = Inventory {
            rows: vec![row("A2-g01:GET /x", RowStatus::NotStarted, None)],
            a1_stated_count: 0,
            a2_domain_counts: vec![(1, 2)],
            baseline_commit: "other".to_owned(),
        };
        let findings = check_counts(&inventory, &ledger(""));
        assert_eq!(findings.len(), 2);
        assert!(findings.iter().all(|f| f.rule == ParityRule::R9Counts));
    }

    #[test]
    fn counts_check_flags_an_a1_row_count_that_differs_from_the_design_statement() {
        let counted = |stated: usize| {
            check_counts(
                &Inventory {
                    rows: vec![
                        row("A1:a", RowStatus::InProgress, None),
                        row("A1:b", RowStatus::InProgress, None),
                    ],
                    a1_stated_count: stated,
                    a2_domain_counts: Vec::new(),
                    baseline_commit: "abc".to_owned(),
                },
                &ledger(""),
            )
        };
        assert!(counted(2).is_empty());
        for stated in [1, 3] {
            let findings = counted(stated);
            assert_eq!(rules_of(&findings), [ParityRule::R9Counts]);
            assert!(findings[0].blocking);
        }
    }

    #[test]
    fn real_design_and_ledger_pass_every_count_check() {
        let inventory = ::xtask::parity::rows::extract_all(&super::design()).unwrap();
        let ledger =
            Ledger::load(&super::workspace_root().join("docs/parity/ledger.toml")).unwrap();
        let findings = check_counts(&inventory, &ledger);
        assert!(findings.is_empty(), "{findings:?}");
    }

    fn rules_of(findings: &[ParityFinding]) -> Vec<ParityRule> {
        findings.iter().map(|f| f.rule).collect()
    }

    fn s11_row(scenario: &str) -> Row {
        Row {
            id: RowId(format!("S11:{scenario}")),
            status: (RowStatus::FromEvidence, None),
            reason_cell: None,
            enterprise: false,
            credentials_ready: None,
            marker: false,
            endpoints: Vec::new(),
        }
    }

    #[test]
    fn s11_rows_need_evidence_like_any_other_row() {
        let rows = [s11_row("x")];
        let rc = evaluate_with(&rows, &ledger(""), &[], &[], Profile::Rc);
        assert_eq!(rc.open, ["S11:x"]);
        assert_eq!(rc.accepted, 0);
        assert_eq!(rules(&rc), [ParityRule::R2NotAccepted]);
        assert!(!rc.blocking());
        let cutover = evaluate_with(&rows, &ledger(""), &[], &[], Profile::Cutover);
        assert_eq!(cutover.open, ["S11:x"]);
        assert!(cutover.blocking());

        let evidenced = ledger(&replay_evidence("\"S11:x\"", "\"t::one\""));
        for profile in [Profile::Rc, Profile::Cutover] {
            let passing = evaluate_with(
                &rows,
                &evidenced,
                &[],
                &[passing_run(&["t::one"], 1, true)],
                profile,
            );
            assert!(passing.open.is_empty(), "{:?}", passing.open);
            assert_eq!(passing.accepted, 1);
            assert!(passing.findings.is_empty(), "{:?}", passing.findings);
        }
    }

    #[test]
    fn s11_evidence_never_passes_a_row_by_its_text_alone() {
        let rows = [s11_row("x")];
        let evidenced = ledger(&replay_evidence("\"S11:x\"", "\"t::one\""));
        for profile in [Profile::Rc, Profile::Cutover] {
            let cases: [(Vec<RunArtifact>, ParityRule); 5] = [
                (Vec::new(), ParityRule::R3TestNotPassed),
                (
                    vec![passing_run(&["t::other"], 1, true)],
                    ParityRule::R3TestNotPassed,
                ),
                (
                    vec![passing_run(&["t::one"], 1, false)],
                    ParityRule::R3TestNotPassed,
                ),
                (
                    vec![{
                        let mut run = passing_run(&["t::one"], 1, true);
                        run.run
                            .outcomes
                            .insert("t::one".to_owned(), TestOutcome::Failed);
                        run
                    }],
                    ParityRule::R3TestNotPassed,
                ),
                (
                    vec![passing_run(&["t::one"], 73, true)],
                    ParityRule::R6Stale,
                ),
            ];
            for (runs, expected) in cases {
                let report = evaluate_with(&rows, &evidenced, &[], &runs, profile);
                assert_eq!(rules(&report), [expected]);
                assert!(report.blocking());
                assert!(report.open.is_empty());
            }
        }
    }

    #[test]
    fn s11_drill_evidence_with_an_invalid_artifact_fails() {
        let rows = [s11_row("x")];
        let drill = ledger(
            "[[evidence]]\nid = \"d1\"\nrows = [\"S11:x\"]\nartifact = \"docs/release/drills/x.json\"\nkind = \"drill\"\nfresh = \"days7\"\n",
        );
        let approvers = Approvers(vec!["lead".to_owned()]);
        let evaluate_artifact = |ok: bool| {
            evaluate(
                &rows,
                &Evaluation {
                    ledger: &drill,
                    waivers: &[],
                    approvers: &approvers,
                    runs: &[],
                    profile: Profile::Cutover,
                    as_of: Timestamp::from_second(NOW).unwrap(),
                    artifact_ok: &|_| ok,
                },
            )
        };
        assert_eq!(
            rules(&evaluate_artifact(false)),
            [ParityRule::R3TestNotPassed]
        );
        let valid = evaluate_artifact(true);
        assert!(valid.findings.is_empty(), "{:?}", valid.findings);
        assert_eq!(valid.accepted, 1);
    }

    #[test]
    fn enterprise_s11_row_needs_a_license_gate_evidence() {
        let mut ent = s11_row("x");
        ent.enterprise = true;
        let evidenced = ledger(&replay_evidence("\"S11:x\"", "\"t::one\""));
        let report = evaluate_with(
            &[ent],
            &evidenced,
            &[],
            &[passing_run(&["t::one"], 1, true)],
            Profile::Cutover,
        );
        assert_eq!(rules(&report), [ParityRule::R10EnterpriseGate]);
    }

    #[test]
    fn s11_row_that_loses_its_evidence_or_a_test_fails_the_ratchet_and_gaining_evidence_does_not() {
        let rows = [s11_row("x")];
        let two = ledger(&replay_evidence("\"S11:x\"", "\"t::one\", \"t::two\""));
        let one = ledger(&replay_evidence("\"S11:x\"", "\"t::one\""));
        let none = ledger("");
        let lost = compare(&two, &none, &rows, &rows);
        assert_eq!(rules_of(&lost), [ParityRule::R8Ratchet]);
        let shrunk = compare(&two, &one, &rows, &rows);
        assert_eq!(rules_of(&shrunk), [ParityRule::R8Ratchet]);
        assert_eq!(
            rules_of(&compare(&two, &two, &rows, &[])),
            [ParityRule::R8Ratchet]
        );
        assert!(compare(&none, &one, &rows, &rows).is_empty());
        assert!(compare(&one, &two, &rows, &rows).is_empty());
        assert!(compare(&none, &none, &rows, &rows).is_empty());
    }

    #[test]
    fn s11_drill_evidence_removed_since_the_baseline_fails_the_ratchet() {
        let rows = [s11_row("x")];
        let drill = ledger(
            "[[evidence]]\nid = \"d1\"\nrows = [\"S11:x\"]\nartifact = \"docs/release/drills/x.json\"\nkind = \"drill\"\nfresh = \"days7\"\n",
        );
        assert_eq!(
            rules_of(&compare(&drill, &ledger(""), &rows, &rows)),
            [ParityRule::R8Ratchet]
        );
        assert!(compare(&drill, &drill, &rows, &rows).is_empty());
    }

    #[test]
    fn empty_ledger_on_the_real_design_reports_every_non_accepted_row_open() {
        let inventory = ::xtask::parity::rows::extract_all(&super::design()).unwrap();
        let expected: Vec<&str> = inventory
            .rows
            .iter()
            .filter(|row| !matches!(row.status.0, RowStatus::Accepted | RowStatus::NotApplicable))
            .map(|row| row.id.0.as_str())
            .collect();
        let s11: Vec<&str> = inventory
            .rows
            .iter()
            .filter(|row| row.id.0.starts_with("S11:"))
            .map(|row| row.id.0.as_str())
            .collect();
        assert!(!s11.is_empty());
        assert!(s11.iter().all(|id| expected.contains(id)));
        let report = evaluate_with(&inventory.rows, &ledger(""), &[], &[], Profile::Cutover);
        assert_eq!(report.open, expected);
        assert!(report.blocking());
        let rc = evaluate_with(&inventory.rows, &ledger(""), &[], &[], Profile::Rc);
        assert_eq!(rc.open, expected);
        assert!(
            rc.findings
                .iter()
                .filter(|f| f.rule == ParityRule::R2NotAccepted)
                .all(|f| !f.blocking)
        );
    }

    #[test]
    fn every_s11_row_has_an_evidence_entry_or_is_reported_open() {
        let inventory = ::xtask::parity::rows::extract_all(&super::design()).unwrap();
        let shipped =
            Ledger::load(&super::workspace_root().join("docs/parity/ledger.toml")).unwrap();
        let ids: std::collections::BTreeSet<String> =
            inventory.rows.iter().map(|row| row.id.0.clone()).collect();
        let expanded = shipped.expand(&ids).unwrap();
        let approvers = Approvers(vec!["lead".to_owned()]);
        let report = evaluate(
            &inventory.rows,
            &Evaluation {
                ledger: &shipped,
                waivers: &[],
                approvers: &approvers,
                runs: &[],
                profile: Profile::Rc,
                as_of: Timestamp::from_second(NOW).unwrap(),
                artifact_ok: &|_| false,
            },
        );
        let mut open = Vec::new();
        let mut evidenced = 0usize;
        for row in inventory.rows.iter().filter(|r| r.id.0.starts_with("S11:")) {
            let id = row.id.0.as_str();
            let row_rules: Vec<ParityRule> = report
                .findings
                .iter()
                .filter(|f| f.row.as_deref() == Some(id))
                .map(|f| f.rule)
                .collect();
            if expanded.contains_key(id) {
                evidenced += 1;
                assert!(!report.open.iter().any(|o| o == id), "{id}");
                assert!(!row_rules.contains(&ParityRule::R2NotAccepted), "{id}");
                assert!(
                    row_rules.contains(&ParityRule::R3TestNotPassed),
                    "evidence of {id} passed without a run: {row_rules:?}"
                );
            } else {
                assert!(report.open.iter().any(|o| o == id), "{id}");
                assert_eq!(row_rules, [ParityRule::R2NotAccepted], "{id}");
                open.push(id);
            }
        }
        eprintln!(
            "section 11: {evidenced} rows with evidence, {} reported open:\n{}",
            open.len(),
            open.join("\n")
        );
    }

    #[test]
    fn shrunk_evidence_against_the_baseline_fails_and_added_evidence_does_not() {
        let rows = [row("A1:x", RowStatus::Accepted, None)];
        let two = ledger(&replay_evidence("\"A1:x\"", "\"t::one\", \"t::two\""));
        let one = ledger(&replay_evidence("\"A1:x\"", "\"t::one\""));
        let shrunk = compare(&two, &one, &rows, &rows);
        assert_eq!(shrunk.len(), 1);
        assert_eq!(shrunk[0].rule, ParityRule::R8Ratchet);
        assert!(compare(&one, &two, &rows, &rows).is_empty());
    }

    #[test]
    fn accepted_row_removed_from_the_design_fails_the_ratchet() {
        let base_rows = [row("A1:x", RowStatus::Accepted, None)];
        let one = ledger(&replay_evidence("\"A1:x\"", "\"t::one\""));
        let findings = compare(&one, &ledger(""), &base_rows, &[]);
        assert_eq!(findings.len(), 1);
    }

    #[test]
    fn removed_waiver_entry_fails_the_ratchet() {
        let base = [waiver("A1:x", "dev", "lead")];
        assert_eq!(compare_waivers(&base, &[]).len(), 1);
        assert!(compare_waivers(&base, &base).is_empty());
    }

    fn args(extra: &[&str]) -> Vec<String> {
        ["--design", "d.md", "--ledger", "l.toml"]
            .iter()
            .chain(extra)
            .map(|s| (*s).to_owned())
            .collect()
    }

    #[test]
    fn cutover_requires_an_rc_report_and_refuses_against() {
        assert!(parse_args(&args(&["--profile", "cutover"])).is_err());
        assert!(
            parse_args(&args(&[
                "--profile",
                "cutover",
                "--rc-report",
                "r.json",
                "--against",
                "HEAD"
            ]))
            .is_err()
        );
        assert!(parse_args(&args(&["--profile", "cutover", "--rc-report", "r.json"])).is_ok());
        assert!(parse_args(&args(&["--profile", "rc", "--against", "HEAD"])).is_ok());
        assert!(parse_args(&args(&["--profile", "weird"])).is_err());
    }
}

mod git_rules {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use ::xtask::parity::ratchet::{introducing_author, is_ancestor, load_at};
    use ::xtask::repo::{artifact_only_diff, source_tip};

    fn git(dir: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args([
                "-c",
                "user.name=alice",
                "-c",
                "user.email=a@example.invalid",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap().trim().to_owned()
    }

    fn commit(dir: &Path, rel: &str, body: &str, author: &str) -> String {
        let path = dir.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        git(dir, &["add", rel]);
        git(
            dir,
            &[
                "-c",
                &format!("user.name={author}"),
                "commit",
                "-q",
                "-m",
                rel,
            ],
        );
        git(dir, &["rev-parse", "HEAD"])
    }

    fn repo(name: &str) -> PathBuf {
        let dir = litellm_test_suite::workspace_root()
            .join("dist/test_suite")
            .join(name);
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        git(&dir, &["init", "-q"]);
        dir
    }

    #[test]
    fn artifact_tip_is_valid_when_only_artifact_paths_changed_since() {
        let dir = repo("parity_tip_valid");
        let tip = commit(&dir, "crates/a/src/lib.rs", "one", "alice");
        let head = commit(&dir, "docs/parity/ledger.toml", "x", "alice");
        assert_eq!(source_tip(&dir).unwrap(), tip);
        assert!(artifact_only_diff(&dir, &tip, &head).unwrap());
    }

    #[test]
    fn artifact_tip_is_invalid_when_a_crate_file_changed() {
        let dir = repo("parity_tip_invalid");
        let tip = commit(&dir, "crates/a/src/lib.rs", "one", "alice");
        let head = commit(&dir, "crates/a/src/lib.rs", "two", "alice");
        assert_eq!(source_tip(&dir).unwrap(), head);
        assert!(!artifact_only_diff(&dir, &tip, &head).unwrap());
    }

    #[test]
    fn replay_fixtures_do_not_move_the_source_tip() {
        let dir = repo("parity_tip_fixtures");
        let tip = commit(&dir, "crates/a/src/lib.rs", "one", "alice");
        commit(
            &dir,
            "tests/test_suite/fixtures/replay/x.json",
            "{}",
            "alice",
        );
        assert_eq!(source_tip(&dir).unwrap(), tip);
    }

    #[test]
    fn ratchet_git_helpers_read_the_baseline_author_and_ancestry() {
        let dir = repo("parity_ratchet_git");
        let first = commit(&dir, "docs/parity/waivers.toml", "# first\n", "alice");
        let second = commit(
            &dir,
            "docs/parity/waivers.toml",
            "# first\nrow = \"A1:x\"\n",
            "bob",
        );
        assert_eq!(
            load_at(&dir, &first, "docs/parity/waivers.toml").unwrap(),
            "# first\n"
        );
        assert_eq!(
            introducing_author(&dir, "docs/parity/waivers.toml", "A1:x").unwrap(),
            "bob"
        );
        assert!(introducing_author(&dir, "docs/parity/waivers.toml", "A1:missing").is_err());
        assert!(is_ancestor(&dir, &first, &second).unwrap());
        assert!(!is_ancestor(&dir, &second, &first).unwrap());
    }

    #[test]
    fn waiver_introduced_by_its_proposer_passes_only_when_the_proposer_is_the_single_approver() {
        use ::xtask::parity::ledger::{Approvers, Waiver};
        use ::xtask::parity::ratchet::waiver_findings;
        const WAIVERS: &str = "docs/parity/waivers.toml";
        let dir = repo("parity_sole_approver_introduces");
        commit(&dir, WAIVERS, "row = \"A1:x\"\n", "lead");
        let own = Waiver {
            row: "A1:x".to_owned(),
            reason: "r".to_owned(),
            proposer: "lead".to_owned(),
            approver: "lead".to_owned(),
            anchor: "a".to_owned(),
        };
        let sole = Approvers(vec!["lead".to_owned()]);
        assert!(
            waiver_findings(&dir, WAIVERS, std::slice::from_ref(&own), &sole)
                .unwrap()
                .is_empty()
        );
        let distinct = Waiver {
            approver: "second".to_owned(),
            ..own
        };
        let two = Approvers(vec!["lead".to_owned(), "second".to_owned()]);
        let findings = waiver_findings(&dir, WAIVERS, &[distinct], &two).unwrap();
        assert_eq!(findings.len(), 1);
        assert!(
            findings[0].detail.contains("introduced by its proposer"),
            "{findings:?}"
        );
    }

    use ::xtask::parity::cli::{parse_args, run};
    use ::xtask::parity::gate::{ParityRule, Report};
    use ::xtask::parity::rows::{RowStatus, extract_all};

    fn accepted_row_id() -> String {
        extract_all(&super::design())
            .unwrap()
            .rows
            .into_iter()
            .find(|row| row.status.0 == RowStatus::Accepted)
            .unwrap()
            .id
            .0
    }

    fn ledger_text(row: &str, tests: &str) -> String {
        format!(
            "[meta]\nbaseline = \"a713ed6bab\"\n[[evidence]]\nid = \"e1\"\nrows = [\"{row}\"]\ntests = [{tests}]\nkind = \"local\"\nfresh = \"hours72\"\n"
        )
    }

    const LEDGER: &str = "docs/parity/ledger.toml";

    /// A repository with the design, an approver and a ledger giving `row` two tests. Returns the
    /// repository and the commit holding that ledger.
    fn baseline_repo(name: &str, row: &str) -> (PathBuf, String) {
        let dir = repo(name);
        commit(&dir, "docs/design.md", &super::design(), "alice");
        commit(&dir, "docs/parity/waivers.toml", "waiver = []\n", "alice");
        commit(
            &dir,
            "docs/parity/approvers.toml",
            "approvers = [\"lead\"]\n",
            "alice",
        );
        let baseline = commit(
            &dir,
            LEDGER,
            &ledger_text(row, "\"t::one\", \"t::two\""),
            "alice",
        );
        (dir, baseline)
    }

    fn rc_report(dir: &Path, head: &str) -> PathBuf {
        let path = dir.join("rc.json");
        std::fs::write(
            &path,
            format!("{{\"source_tip\":\"x\",\"head_at_report\":\"{head}\"}}"),
        )
        .unwrap();
        path
    }

    fn parity(dir: &Path, flags: &[&str]) -> Result<Report, ::xtask::XtaskError> {
        let mut all = vec![
            "--design".to_owned(),
            dir.join("docs/design.md").to_string_lossy().into_owned(),
            "--ledger".to_owned(),
            dir.join(LEDGER).to_string_lossy().into_owned(),
        ];
        all.extend(flags.iter().map(|s| (*s).to_owned()));
        run(dir, &parse_args(&all)?, jiff::Timestamp::now())
    }

    fn ratchet_findings(report: &Report) -> usize {
        report
            .findings
            .iter()
            .filter(|finding| finding.rule == ParityRule::R8Ratchet)
            .count()
    }

    #[test]
    fn cutover_has_no_against_argument_and_uses_the_rc_report_head() {
        let row = accepted_row_id();
        let (dir, rc_head) = baseline_repo("parity_cutover_rc_head", &row);
        commit(&dir, LEDGER, &ledger_text(&row, "\"t::one\""), "alice");
        let report = rc_report(&dir, &rc_head);
        let flags = [
            "--profile",
            "cutover",
            "--rc-report",
            report.to_str().unwrap(),
        ];
        let shrunk = parity(&dir, &flags).unwrap();
        assert_eq!(ratchet_findings(&shrunk), 1, "{:?}", shrunk.findings);
        let mut with_against = flags.to_vec();
        with_against.extend(["--against", "HEAD"]);
        assert!(parity(&dir, &with_against).is_err());
    }

    #[test]
    fn rc_report_head_that_is_not_an_ancestor_of_head_fails() {
        let row = accepted_row_id();
        let (dir, _) = baseline_repo("parity_rc_head_not_ancestor", &row);
        let later = commit(&dir, "docs/notes.md", "later", "alice");
        git(&dir, &["reset", "-q", "--hard", "HEAD~1"]);
        let report = rc_report(&dir, &later);
        let err = parity(
            &dir,
            &[
                "--profile",
                "cutover",
                "--rc-report",
                report.to_str().unwrap(),
            ],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("not an ancestor"), "{err}");
    }

    #[test]
    fn against_head_in_rc_is_a_noop_and_never_accepted_in_cutover() {
        let row = accepted_row_id();
        let (dir, rc_head) = baseline_repo("parity_against_head", &row);
        commit(&dir, LEDGER, &ledger_text(&row, "\"t::one\""), "alice");
        let noop = parity(&dir, &["--profile", "rc", "--against", "HEAD"]).unwrap();
        assert_eq!(ratchet_findings(&noop), 0, "{:?}", noop.findings);
        let real = parity(&dir, &["--profile", "rc", "--against", &rc_head]).unwrap();
        assert_eq!(ratchet_findings(&real), 1, "{:?}", real.findings);
        let report = rc_report(&dir, &rc_head);
        assert!(
            parity(
                &dir,
                &[
                    "--profile",
                    "cutover",
                    "--rc-report",
                    report.to_str().unwrap(),
                    "--against",
                    "HEAD"
                ],
            )
            .is_err()
        );
    }
}

mod a3_a4_tables {
    use super::*;
    use ::xtask::parity::rows::Row;

    struct Section {
        token: String,
        body: Vec<String>,
    }

    fn split_sections(lines: Vec<&str>, prefix: &str, lead: Option<&str>) -> Vec<Section> {
        let mut out: Vec<Section> = lead
            .map(|token| Section {
                token: token.to_owned(),
                body: Vec::new(),
            })
            .into_iter()
            .collect();
        for line in lines {
            if line.starts_with('#') {
                let word = line
                    .trim_start_matches('#')
                    .split_whitespace()
                    .next()
                    .unwrap();
                let token = if word.starts_with(prefix) { word } else { "" };
                out.push(Section {
                    token: token.to_owned(),
                    body: Vec::new(),
                });
            } else if let Some(section) = out.last_mut() {
                section.body.push(line.to_owned());
            }
        }
        out.retain(|section| !section.token.is_empty());
        out
    }

    fn sections(design: &str) -> Vec<Section> {
        let mut out = split_sections(section_lines(design, "### A.3 ", "### A.4 "), "A.3.", None);
        let a4: Vec<&str> = design
            .lines()
            .skip_while(|line| !line.starts_with("### A.4 "))
            .skip(1)
            .collect();
        out.extend(split_sections(a4, "A.4.", Some("A.4")));
        out
    }

    fn id_prefix(token: &str) -> String {
        match token {
            "A.4.1" => "A41:".to_owned(),
            other => format!("{}:", other.replacen("A.", "A", 1)),
        }
    }

    fn own_rows<'a>(rows: &'a [Row], token: &str) -> Vec<&'a Row> {
        let prefix = id_prefix(token);
        rows.iter()
            .filter(|row| row.id.0.starts_with(&prefix))
            .collect()
    }

    fn stated_count(body: &[String]) -> Option<usize> {
        body.iter().find_map(|line| {
            let (_, rest) = line.split_once("共 ")?;
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            rest.get(digits.len()..)?
                .starts_with(" 项")
                .then(|| digits.parse().ok())?
        })
    }

    /// (header, rows) of every table of `body`.
    fn tables_of(body: &[String]) -> Vec<(Vec<String>, Vec<Vec<String>>)> {
        let mut out: Vec<(Vec<String>, Vec<Vec<String>>)> = Vec::new();
        let mut open = false;
        for line in body {
            if !line.starts_with('|') {
                open = false;
                continue;
            }
            let row: Vec<String> = cells(line).into_iter().map(str::to_owned).collect();
            if !open {
                out.push((row, Vec::new()));
                open = true;
            } else if let Some((_, rows)) = out.last_mut() {
                rows.push(row);
            }
        }
        for (_, rows) in &mut out {
            rows.remove(0);
        }
        out
    }

    fn column(body: &[String], name: &str) -> Vec<String> {
        let mut values = Vec::new();
        for (header, rows) in tables_of(body) {
            if let Some(at) = header.iter().position(|cell| cell == name) {
                values.extend(rows.iter().filter_map(|row| row.get(at).cloned()));
            }
        }
        values
    }

    fn body_of<'a>(sections: &'a [Section], token: &str) -> &'a [String] {
        &sections.iter().find(|s| s.token == token).unwrap().body
    }

    fn mini(a3: &str) -> String {
        format!("### A.3 x\n\n{a3}\n### A.4 y\n\n| k | 状态 |\n|---|---|\n| a | 未开始 |\n")
    }

    #[test]
    fn every_a3_section_is_a_table_with_a_unique_key_column_and_a_status_column() {
        let design = design();
        let rows = extract_a3_a4(&design).unwrap();
        let sections = sections(&design);
        assert!(sections.len() >= 25, "{} sections", sections.len());
        for section in &sections {
            let has_children = sections
                .iter()
                .any(|other| other.token.starts_with(&format!("{}.", section.token)));
            assert!(
                !own_rows(&rows, &section.token).is_empty() || has_children,
                "{} has no status table",
                section.token
            );
        }
        for section in sections.iter().filter(|s| s.token.starts_with("A.3.")) {
            let own = own_rows(&rows, &section.token);
            let keys: BTreeSet<&str> = own.iter().map(|row| row.id.0.as_str()).collect();
            assert_eq!(keys.len(), own.len(), "{} repeats a key", section.token);
        }
    }

    #[test]
    fn every_a3_section_states_its_item_count_and_the_table_has_that_many_rows() {
        let design = design();
        let rows = extract_a3_a4(&design).unwrap();
        let sections = sections(&design);
        for section in &sections {
            let own = own_rows(&rows, &section.token);
            if own.is_empty() {
                continue;
            }
            let stated = stated_count(&section.body)
                .unwrap_or_else(|| panic!("{} states no item count", section.token));
            assert_eq!(stated, own.len(), "{}", section.token);
        }
    }

    #[test]
    fn a3_section_row_counts_equal_the_counts_each_section_states() {
        let design = design();
        let rows = extract_a3_a4(&design).unwrap();
        let stated: usize = sections(&design)
            .iter()
            .filter(|s| s.token.starts_with("A.3."))
            .filter_map(|s| stated_count(&s.body))
            .sum();
        let a3 = rows
            .iter()
            .filter(|row| row.id.0.starts_with("A3."))
            .count();
        assert_eq!(a3, stated);
    }

    #[test]
    fn a4_1_rows_have_a_status() {
        let design = design();
        let rows = extract_a3_a4(&design).unwrap();
        let a41: Vec<&Row> = rows.iter().filter(|r| r.id.0.starts_with("A41:")).collect();
        assert!(a41.len() > 10);
        for row in a41 {
            assert_eq!(
                row.reason_cell.is_some(),
                row.status.0 == RowStatus::NotApplicable,
                "{}",
                row.id.0
            );
        }
    }

    #[test]
    fn no_a3_section_is_prose_or_a_grid() {
        let design = design();
        let sections = sections(&design);
        for section in sections.iter().filter(|s| s.token.starts_with("A.3.")) {
            for (header, _) in tables_of(&section.body) {
                let distinct: BTreeSet<&String> = header.iter().collect();
                assert_eq!(distinct.len(), header.len(), "{} has a grid", section.token);
                if !header.iter().any(|cell| cell == "状态") {
                    assert_eq!(
                        section.token, "A.3.3.1",
                        "status-less table in {}",
                        section.token
                    );
                }
            }
        }
        let a31 = body_of(&sections, "A.3.1");
        let literal = column(a31, "来源")
            .iter()
            .filter(|c| *c == "Literal")
            .count();
        assert_eq!(literal, number_after(&a31.join("\n"), "可注册名称（"));
        let a32 = body_of(&sections, "A.3.2");
        let registered = column(a32, "类别")
            .iter()
            .filter(|c| *c == "可注册名称")
            .count();
        assert_eq!(registered, number_before(&a32.join("\n"), " 个可注册名称"));
        let a38 = body_of(&sections, "A.3.8");
        let text = a38.join("\n");
        let categories = column(a38, "类别");
        assert_eq!(
            categories.iter().filter(|c| *c == "旧系统告警类型").count(),
            number_after(&text, "旧系统告警类型 ")
        );
        assert_eq!(
            categories
                .iter()
                .filter(|c| c.starts_with("运维告警"))
                .count(),
            number_after(&text, "`ops_*` 组 ")
        );
    }

    #[test]
    fn a3_3_1_cases_carry_status_from_the_design() {
        let rows = extract_a3_a4(&design()).unwrap();
        let status = |key: &str| {
            rows.iter()
                .find(|row| row.id.0 == format!("A3.3.1:{key}"))
                .unwrap_or_else(|| panic!("{key} missing"))
                .status
                .0
        };
        assert_eq!(status("D-W1"), RowStatus::Accepted);
        assert_eq!(status("D-S1"), RowStatus::Accepted);
        assert_eq!(status("D-BT1"), RowStatus::Accepted);
    }

    #[test]
    fn a4_and_a4_1_rows_are_extracted_with_their_status_cells() {
        let design = design();
        let rows = extract_a3_a4(&design).unwrap();
        let a4: Vec<&Row> = rows.iter().filter(|r| r.id.0.starts_with("A4:")).collect();
        assert_eq!(
            a4.len(),
            stated_count(body_of(&sections(&design), "A.4")).unwrap()
        );
        let sdk = a4
            .iter()
            .find(|row| row.id.0.starts_with("A4:Python SDK"))
            .unwrap();
        assert_eq!(sdk.status.0, RowStatus::NotApplicable);
        assert!(sdk.reason_cell.is_some());
        let tokenizer = rows
            .iter()
            .find(|row| row.id.0.starts_with("A41:create_pretrained_tokenizer"))
            .unwrap();
        assert_eq!(tokenizer.status.0, RowStatus::NotApplicable);
        assert!(tokenizer.marker);
    }

    #[test]
    fn s11_table_rows_are_extracted_and_ids_are_unique() {
        let design = design();
        let rows = extract_s11(&design).unwrap();
        let table_lines = design
            .lines()
            .skip_while(|line| !line.starts_with("**集成与故障注入**"))
            .skip(1)
            .skip_while(|line| !line.starts_with('|'))
            .take_while(|line| line.starts_with('|'))
            .count();
        assert_eq!(rows.len(), table_lines - 2);
        let ids: BTreeSet<&str> = rows.iter().map(|row| row.id.0.as_str()).collect();
        assert_eq!(ids.len(), rows.len());
        assert!(
            rows.iter()
                .all(|row| row.status.0 == RowStatus::FromEvidence)
        );
    }

    #[test]
    fn every_extracted_id_has_a_known_prefix() {
        let design = design();
        let mut rows = extract_a3_a4(&design).unwrap();
        rows.extend(extract_s11(&design).unwrap());
        for row in &rows {
            assert!(
                ["A3.", "A4:", "A41:", "S11:"]
                    .iter()
                    .any(|prefix| row.id.0.starts_with(prefix)),
                "{}",
                row.id.0
            );
        }
    }

    #[test]
    fn a3_row_ids_are_unique_across_sections() {
        let rows = extract_a3_a4(&design()).unwrap();
        let ids: BTreeSet<&str> = rows.iter().map(|row| row.id.0.as_str()).collect();
        assert_eq!(ids.len(), rows.len());
    }

    #[test]
    fn a_malformed_table_fails_instead_of_being_skipped() {
        let text = mini("#### A.3.1 s\n\n| k | 状态 |\n|---|---|\n| a | 未开始 | extra |\n");
        assert!(extract_a3_a4(&text).is_err());
    }

    #[test]
    fn a_duplicate_key_within_a_section_fails() {
        let text =
            mini("#### A.3.1 s\n\n| k | 状态 |\n|---|---|\n| a | 未开始 |\n| `a` | 实现中 |\n");
        assert!(extract_a3_a4(&text).is_err());
    }

    #[test]
    fn a_section_without_a_status_table_fails() {
        let text = mini("#### A.3.1 s\n\n| k | v |\n|---|---|\n| a | b |\n");
        assert!(extract_a3_a4(&text).is_err());
    }

    #[test]
    fn an_unknown_status_word_fails() {
        let text = mini("#### A.3.1 s\n\n| k | 状态 |\n|---|---|\n| a | 归 P4 |\n");
        assert!(extract_a3_a4(&text).is_err());
    }

    #[test]
    fn a_parent_section_needs_no_table_when_its_subsections_have_one() {
        let text = mini(
            "#### A.3.13 p\n\ntext\n\n##### A.3.13.1 c\n\n| k | 状态 |\n|---|---|\n| a | 未开始 |\n",
        );
        let rows = extract_a3_a4(&text).unwrap();
        assert!(rows.iter().any(|row| row.id.0 == "A3.13.1:a"));
    }

    #[test]
    fn the_enterprise_marker_is_cut_from_the_key_and_recorded_and_pipes_can_be_escaped() {
        let text = mini(
            "#### A.3.1 s\n\n| k | 状态 |\n|---|---|\n| `pagerduty` [ENT] | 未开始 |\n| a\\|b | 不适用（x）**[设计方决定]** |\n",
        );
        let rows = extract_a3_a4(&text).unwrap();
        let pagerduty = rows.iter().find(|r| r.id.0 == "A3.1:pagerduty").unwrap();
        assert!(pagerduty.enterprise);
        let escaped = rows.iter().find(|r| r.id.0 == "A3.1:a\\|b").unwrap();
        assert_eq!(escaped.status.0, RowStatus::NotApplicable);
        assert!(escaped.marker);
    }

    #[test]
    fn extract_all_is_the_union_of_the_extractors_and_keeps_the_a2_counts() {
        let design = design();
        let all = extract_all(&design).unwrap();
        let a1a2 = extract_a1_a2(&design).unwrap();
        let expected = a1a2.rows.len()
            + extract_a3_a4(&design).unwrap().len()
            + extract_s11(&design).unwrap().len();
        assert_eq!(all.rows.len(), expected);
        assert_eq!(all.a2_domain_counts, a1a2.a2_domain_counts);
        assert_eq!(all.baseline_commit, a1a2.baseline_commit);
        let ids: BTreeSet<&str> = all.rows.iter().map(|row| row.id.0.as_str()).collect();
        assert_eq!(ids.len(), all.rows.len());
    }

    #[test]
    fn a_base_revision_without_keyed_a3_tables_yields_no_a3_rows_but_must_parse_the_rest() {
        let design = design();
        let old = design.replacen("| 名称 | 来源 | 状态 |", "| 名称 | 来源 | 备注 |", 1);
        assert!(extract_a3_a4(&old).is_err());
        let rows = extract_base_rows(&old).unwrap();
        assert!(rows.iter().all(|row| !row.id.0.starts_with("A3.")));
        assert!(rows.iter().any(|row| row.id.0.starts_with("A1:")));
        assert!(rows.iter().any(|row| row.id.0.starts_with("S11:")));
    }
}
