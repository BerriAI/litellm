use super::read_text;

const ADR: &str = "docs/adrs/adr_043_single_crypto_provider.md";

fn section<'a>(text: &'a str, heading_prefix: &str) -> Option<&'a str> {
    let start = text
        .lines()
        .scan(0usize, |offset, line| {
            let at = *offset;
            *offset += line.len() + 1;
            Some((at, line))
        })
        .find(|(_, line)| line.starts_with("## ") && line[3..].starts_with(heading_prefix))
        .map(|(at, line)| at + line.len() + 1)?;
    let rest = text.get(start..)?;
    let end = rest.find("\n## ").unwrap_or(rest.len());
    rest.get(..end)
}

#[test]
fn adr_records_provider_decision_and_cli_graph_has_no_aws_lc() {
    let text = read_text(ADR);
    for heading in ["证据", "问题 1", "问题 2", "问题 3", "决定"] {
        let body = section(&text, heading)
            .unwrap_or_else(|| panic!("ADR 043 has no `## {heading}` section"));
        assert!(!body.trim().is_empty(), "`## {heading}` is empty");
    }
    let decision = section(&text, "决定").unwrap();
    assert!(
        decision.contains("ring"),
        "the decision names the provider the CLI is limited to"
    );
    let cli_constraint = section(&text, "问题 3").unwrap();
    assert!(
        cli_constraint.contains("aws-lc"),
        "the CLI constraint names aws-lc"
    );
}
