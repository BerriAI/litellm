use litellm_infra_prompt_sources::{EngineLimits, MiniJinjaEngine};
use litellm_ports::platform::{TemplateEngine, TemplateError};
use serde_json::json;

fn render(src: &str, vars: serde_json::Value) -> Result<String, TemplateError> {
    let engine = MiniJinjaEngine::default();
    engine.render(&engine.compile(src)?, &vars)
}

#[test]
fn import_include_and_file_access_are_rejected_at_compile() {
    let engine = MiniJinjaEngine::default();
    for src in [
        "{% include \"/etc/passwd\" %}",
        "{% import \"x\" as y %}",
        "{% from \"x\" import y %}",
        "{% extends \"base\" %}",
    ] {
        assert!(
            matches!(engine.compile(src), Err(TemplateError::Syntax { .. })),
            "{src}"
        );
    }
    assert!(matches!(
        render("{{ open('/etc/passwd') }}", json!({})),
        Err(TemplateError::Failed)
    ));
}

#[test]
fn a_syntax_error_is_reported_at_compile_with_its_line_and_no_template_text() {
    let engine = MiniJinjaEngine::default();
    let Err(error) = engine.compile("line one\nline {{ two ") else {
        panic!("compiled");
    };
    assert_eq!(error, TemplateError::Syntax { line: Some(2) });
    assert!(!error.to_string().contains("line"));
}

#[test]
fn fuel_limit_stops_an_unbounded_loop() {
    let src = "{% for a in range(100000) %}{% for b in range(100000) %}x{% endfor %}{% endfor %}";
    assert_eq!(
        render(src, json!({})),
        Err(TemplateError::TooManyInstructions)
    );
    let tight = MiniJinjaEngine::new(EngineLimits {
        max_instructions: 50,
        ..EngineLimits::default()
    });
    let template = tight
        .compile("{% for a in range(1000) %}{{ a }}{% endfor %}")
        .unwrap();
    assert_eq!(
        tight.render(&template, &json!({})),
        Err(TemplateError::TooManyInstructions)
    );
}

#[test]
fn output_over_limit_is_an_error_not_truncated() {
    let small = MiniJinjaEngine::new(EngineLimits {
        max_output_bytes: 100,
        ..EngineLimits::default()
    });
    let template = small.compile("{{ text }}").unwrap();
    let exact = "a".repeat(100);
    assert_eq!(
        small.render(&template, &json!({ "text": exact })),
        Ok(exact.clone())
    );
    assert_eq!(
        small.render(&template, &json!({ "text": format!("{exact}a") })),
        Err(TemplateError::OutputTooLong)
    );
}

#[test]
fn missing_variable_is_a_render_error() {
    assert_eq!(
        render("hello {{ name }}", json!({})),
        Err(TemplateError::MissingVariable)
    );
    assert_eq!(
        render("hello {{ user.name }}", json!({"user": {}})),
        Err(TemplateError::MissingVariable)
    );
    assert_eq!(
        render("hello {{ name }}", json!({"name": "Ana"})),
        Ok("hello Ana".to_owned())
    );
}

#[test]
fn render_is_deterministic_for_equal_inputs() {
    let src = "{% for item in items %}{{ loop.index }}:{{ item.name | upper }};{% endfor %}";
    let vars = json!({"items": [{"name": "a"}, {"name": "b"}]});
    let first = render(src, vars.clone()).unwrap();
    assert_eq!(first, "1:A;2:B;");
    for _ in 0..5 {
        assert_eq!(render(src, vars.clone()).unwrap(), first);
    }
}

#[test]
fn template_cannot_read_process_environment() {
    for src in [
        "{{ env }}",
        "{{ environ }}",
        "{{ ENV.HOME }}",
        "{{ getenv('HOME') }}",
    ] {
        assert!(render(src, json!({})).is_err(), "{src}");
    }
}

#[test]
fn values_are_inserted_verbatim_without_escaping() {
    assert_eq!(
        render("{{ q }}", json!({"q": "<b>a & \"b\"</b>"})),
        Ok("<b>a & \"b\"</b>".to_owned())
    );
}

fn repeated(line: &str, times: usize) -> String {
    line.repeat(times)
}

fn is_bounded_failure(result: &Result<String, TemplateError>) -> bool {
    matches!(
        result,
        Err(TemplateError::TooManyInstructions | TemplateError::OutputTooLong)
    )
}

fn within_seconds(
    limit: u64,
    work: impl FnOnce() -> Result<String, TemplateError>,
) -> Result<String, TemplateError> {
    let started = std::time::Instant::now();
    let result = work();
    assert!(
        started.elapsed() < std::time::Duration::from_secs(limit),
        "took {:?}",
        started.elapsed()
    );
    result
}

#[test]
fn doubling_a_string_stops_before_it_allocates() {
    let plus = format!(
        "{{% set a = \"xxxxxxxx\" %}}{}{{{{ a | length }}}}",
        repeated("{% set a = a + a %}", 28)
    );
    assert!(is_bounded_failure(&within_seconds(5, || render(
        &plus,
        json!({})
    ))));
}

#[test]
fn doubling_through_captured_blocks_and_macros_stops() {
    let blocks = format!(
        "{{% set a %}}xxxxxxxx{{% endset %}}{}{{{{ a | length }}}}",
        repeated("{% set a %}{{ a }}{{ a }}{% endset %}", 28)
    );
    assert!(is_bounded_failure(&within_seconds(5, || render(
        &blocks,
        json!({})
    ))));
    let recursion = "{% macro f(n) %}{% if n > 0 %}{{ f(n - 1) }}{{ f(n - 1) }}{% else %}xxxxxxxx{% endif %}{% endmacro %}{{ f(40) | length }}";
    assert!(is_bounded_failure(&within_seconds(5, || render(
        recursion,
        json!({})
    ))));
    let repeat = "{{ \"xxxxxxxx\" * 100000000 }}";
    assert!(within_seconds(5, || render(repeat, json!({}))).is_err());
}

#[test]
fn a_tilde_anywhere_in_the_template_is_refused_with_its_line() {
    let engine = MiniJinjaEngine::default();
    for src in [
        "{{ a ~ a }}",
        "first line\nsecond ~ line",
        "{% set a = \"x\" ~ b %}",
        "plain text with a ~ in it",
    ] {
        assert!(
            matches!(engine.compile(src), Err(TemplateError::Syntax { .. })),
            "{src}"
        );
    }
    assert_eq!(
        engine.compile("ok\nnot ok ~").err(),
        Some(TemplateError::Syntax { line: Some(2) })
    );
}

#[test]
fn a_value_that_shares_itself_is_never_expanded_into_text() {
    let nested = format!(
        "{{% set a = [1] %}}{}",
        repeated("{% set a = [a, a] %}", 40)
    );
    for tail in [
        "{{ a }}",
        "{{ a | tojson }}",
        "{{ a | string }}",
        "{{ a | pprint }}",
        "{{ a | join(',') }}",
        "{{ a | upper }}",
        "{{ a | replace('1', 'x') }}",
        "{{ a | safe }}",
        "{{ a | indent(2) }}",
        "{{ a | list | length }}",
    ] {
        let result = within_seconds(5, || render(&format!("{nested}{tail}"), json!({})));
        assert!(result.is_err(), "{tail}: {result:?}");
    }
    assert_eq!(
        render(&format!("{nested}{{{{ a | length }}}}"), json!({})),
        Ok("2".to_owned())
    );
}

#[test]
fn only_the_listed_filters_exist() {
    for name in [
        "string",
        "pprint",
        "safe",
        "escape",
        "replace",
        "indent",
        "format",
        "urlencode",
        "split",
        "lines",
        "items",
        "dictsort",
        "map",
        "select",
        "sort",
        "list",
        "batch",
        "slice",
        "chain",
        "zip",
        "unique",
        "reverse",
        "sum",
        "min",
        "max",
        "attr",
        "groupby",
        "round",
        "abs",
        "bool",
    ] {
        let result = render(&format!("{{{{ x | {name} }}}}"), json!({"x": "abc"}));
        assert!(result.is_err(), "{name}: {result:?}");
    }
    for call in [
        "upper",
        "lower",
        "trim",
        "capitalize",
        "title",
        "length",
        "first",
        "last",
        "tojson",
    ] {
        let result = render(&format!("{{{{ x | {call} }}}}"), json!({"x": "abc"}));
        assert!(result.is_ok(), "{call}: {result:?}");
    }
}

#[test]
fn string_filters_refuse_what_is_not_a_string_and_join_refuses_nested_values() {
    let vars =
        json!({"n": 3, "items": [1, "b", true], "nested": [[1], [2]], "text": "  hello wORLD  "});
    assert!(render("{{ n | upper }}", vars.clone()).is_err());
    assert!(render("{{ items | upper }}", vars.clone()).is_err());
    assert!(render("{{ nested | join(',') }}", vars.clone()).is_err());
    assert_eq!(
        render("{{ items | join(',') }}", vars.clone()),
        Ok("1,b,True".to_owned())
    );
    assert_eq!(
        render("{{ text | trim | title }}", vars.clone()),
        Ok("Hello World".to_owned())
    );
    assert_eq!(
        render("{{ text | trim | capitalize }}", vars),
        Ok("Hello world".to_owned())
    );
}

#[test]
fn join_and_tojson_stop_at_the_output_limit() {
    let small = MiniJinjaEngine::new(EngineLimits {
        max_output_bytes: 100,
        ..EngineLimits::default()
    });
    for src in [
        "{{ range(1000) | join('yyyyyyyyyy') | length }}",
        "{{ items | tojson | length }}",
    ] {
        let template = small.compile(src).unwrap();
        let vars = json!({"items": (0..1000).collect::<Vec<_>>()});
        assert_eq!(
            small.render(&template, &vars),
            Err(TemplateError::OutputTooLong),
            "{src}"
        );
    }
}

#[test]
fn a_template_within_its_budget_still_renders() {
    let src = "{% for item in items %}{{ loop.index }}. {{ item.name | upper }}{% if not loop.last %}, {% endif %}{% endfor %}\n{% for item in items %}{{ item.name }}{% if not loop.last %} / {% endif %}{% endfor %}\n{{ missing | default('none') }} {{ user | default('x') | title }} {{ items | length }} {{ (items | first).name }} {{ (items | last).name }} {{ n | int }} {{ f | float }}\n{{ obj | tojson }}\n{% if user is defined and user is string %}hi {{ user }}{% endif %}";
    let vars = json!({
        "items": [{"name": "a"}, {"name": "b"}],
        "user": "ana", "n": "42", "f": "1.5", "obj": {"k": [1, 2]}
    });
    assert_eq!(
        render(src, vars),
        Ok("1. A, 2. B\na / b\nnone Ana 2 a b 42 1.5\n{\"k\":[1,2]}\nhi ana".to_owned())
    );
}

#[test]
fn numbers_booleans_and_nulls_in_variables_keep_their_types() {
    let vars = json!({"n": 2, "big": 18446744073709551615u64, "f": 1.5, "t": true, "z": null});
    assert_eq!(
        render(
            "{{ n + 1 }} {{ big }} {{ f }} {{ t }} {{ z is none }}",
            vars.clone()
        ),
        Ok("3 18446744073709551615 1.5 True True".to_owned())
    );
    assert_eq!(
        render("{% if n is number and t %}yes{% endif %}", vars),
        Ok("yes".to_owned())
    );
}
