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
        Err(TemplateError::Syntax { .. })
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
    work: impl FnOnce() -> Result<String, TemplateError> + Send + 'static,
) -> Result<String, TemplateError> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        sender.send(work()).ok();
    });
    receiver
        .recv_timeout(std::time::Duration::from_secs(limit))
        .unwrap_or_else(|_| panic!("did not finish within {limit} s"))
}

#[test]
fn doubling_a_string_stops_before_it_allocates() {
    let plus = format!(
        "{{% set a = \"xxxxxxxx\" %}}{}{{{{ a | length }}}}",
        repeated("{% set a = a + a %}", 28)
    );
    assert!(is_bounded_failure(&within_seconds(5, move || render(
        &plus,
        json!({})
    ))));
}

#[test]
fn captured_output_and_macros_are_refused_at_compile() {
    let deep = format!(
        "{{% set a = [1] %}}{}",
        repeated("{% set a = [a, a] %}", 24)
    );
    let engine = MiniJinjaEngine::default();
    for src in [
        format!("{deep}{{% set x %}}{{{{ a }}}}{{% endset %}}{{{{ x | length }}}}"),
        format!("{deep}{{% set x | upper %}}{{{{ a }}}}{{% endset %}}"),
        format!("{deep}{{% filter upper %}}{{{{ a }}}}{{% endfilter %}}"),
        format!("{deep}{{% macro m() %}}{{{{ a }}}}{{% endmacro %}}{{{{ m() | length }}}}"),
        "{% macro f(n) %}{{ f(n) }}{% endmacro %}{{ f(1) }}".to_owned(),
        "{% macro m() %}{{ caller() }}{% endmacro %}{% call m() %}x{% endcall %}".to_owned(),
    ] {
        let started = std::time::Instant::now();
        let result = engine.compile(&src).err();
        assert!(
            matches!(result, Some(TemplateError::Syntax { .. })),
            "{src}: {result:?}"
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
    }
}

#[test]
fn repeating_a_string_beyond_the_limit_stops() {
    let repeat = "{{ \"xxxxxxxx\" * 100000000 }}".to_owned();
    assert!(within_seconds(5, move || render(&repeat, json!({}))).is_err());
}

#[test]
fn the_concatenation_operator_is_refused_with_its_line_and_a_tilde_in_text_is_fine() {
    let engine = MiniJinjaEngine::default();
    for src in [
        "{{ a ~ a }}",
        "first line\n{{ x ~ y }}",
        "{% set a = \"x\" ~ b %}",
        "{% if (1 ~ 2) %}x{% endif %}",
        "{% for i in [1 ~ 2] %}{% endfor %}",
        "{% macro m() %}{{ a ~ b }}{% endmacro %}",
        "{% set x %}{{ a ~ b }}{% endset %}",
    ] {
        assert!(
            matches!(engine.compile(src), Err(TemplateError::Syntax { .. })),
            "{src}"
        );
    }
    assert_eq!(
        engine.compile("ok\n{{ a ~ b }}").err(),
        Some(TemplateError::Syntax { line: Some(2) })
    );
    assert_eq!(
        render("about ~5 minutes {{ \"~\" }} {{ '~' | length }}", json!({})),
        Ok("about ~5 minutes ~ 1".to_owned())
    );
}

fn deep_pair(depth: usize) -> String {
    format!(
        "{{% set a = [1] %}}{{% set b = [1] %}}{}",
        repeated("{% set a = [a, a] %}{% set b = [b, b] %}", depth)
    )
}

#[test]
fn comparing_two_values_that_are_not_literals_is_refused_before_it_can_run() {
    let deep = deep_pair(24);
    for tail in [
        "{{ a == b }}",
        "{{ a != b }}",
        "{{ a < b }}",
        "{{ a >= b }}",
        "{{ a in [b] }}",
        "{{ [a] == [b] }}",
        "{{ 1 < a < b }}",
        "{% if a == b %}x{% endif %}",
        "{{ 'y' if a == b else 'n' }}",
        "{% for x in [1] %}{{ x == a }}{% endfor %}",
        "{{ a == b and true }}",
    ] {
        let src = format!("{deep}{tail}");
        let result = within_seconds(2, move || render(&src, json!({})));
        assert!(
            matches!(result, Err(TemplateError::Syntax { .. })),
            "{tail}: {result:?}"
        );
    }
}

#[test]
fn comparing_with_a_literal_stays_allowed() {
    let src = "{% if role == 'admin' %}A{% endif %}{% if role != 'x' %}B{% endif %}{{ 'user' in roles }} {{ role in ['admin', 'user'] }} {{ n > 3 }} {{ n < 10 and n >= 1 }} {{ 1 < n < 10 }} {{ 'a' not in roles }}";
    let vars = json!({"role": "admin", "roles": ["user", "x"], "n": 5});
    assert_eq!(
        render(src, vars),
        Ok("ABTrue True True True True True".to_owned())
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
        "{{ [a, a, a] }}",
        "{{ {'k': a} }}",
    ] {
        let src = format!("{nested}{tail}");
        let result = within_seconds(5, move || render(&src, json!({})));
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

fn refused_on_deep_values(tails: &[&str]) {
    let deep = deep_pair(24);
    for tail in tails {
        let src = format!("{deep}{tail}");
        let result = within_seconds(2, move || render(&src, json!({})));
        assert!(
            matches!(result, Err(TemplateError::Syntax { .. })),
            "{tail}: {result:?}"
        );
    }
}

#[test]
fn a_map_literal_with_keys_that_are_not_literals_is_refused() {
    refused_on_deep_values(&[
        "{{ {a: 1, b: 2} | length }}",
        "{{ {a: 1} | length }}",
        "{% set m = {b: 1, a: 2} %}{{ m | length }}",
    ]);
    assert_eq!(
        render("{{ {'k': 1, 'j': [1, 2]} | tojson }}", json!({})),
        Ok("{\"j\":[1,2],\"k\":1}".to_owned())
    );
}

#[test]
fn no_call_but_range_is_allowed() {
    refused_on_deep_values(&[
        "{% for i in range(2) %}{{ loop.changed(a) }}{% endfor %}",
        "{% for i in range(2) %}{{ loop.cycle(a, b) }}{% endfor %}",
        "{{ namespace(x=a) }}",
        "{{ dict(x=a) }}",
        "{{ a.items() }}",
        "{{ debug() }}",
        "{% for x in [a] recursive %}{{ loop(x) }}{% endfor %}",
    ]);
    assert_eq!(
        render("{% for i in range(3) %}{{ i }}{% endfor %}", json!({})),
        Ok("012".to_owned())
    );
}

#[test]
fn a_string_haystack_never_turns_a_non_literal_needle_into_text() {
    refused_on_deep_values(&[
        "{{ a in 'abc' }}",
        "{{ a not in 'abc' }}",
        "{{ b in 'x' ~ 'y' }}",
    ]);
    assert_eq!(
        render("{{ 'a' in 'abc' }} {{ 'z' not in 'abc' }}", json!({})),
        Ok("True True".to_owned())
    );
}

#[test]
fn statements_outside_the_allowed_shapes_are_refused() {
    let engine = MiniJinjaEngine::default();
    for src in [
        "{% autoescape false %}x{% endautoescape %}",
        "{% do range(1) %}",
        "{% set x %}y{% endset %}",
        "{% filter upper %}y{% endfilter %}",
        "{% macro m() %}y{% endmacro %}",
    ] {
        assert!(
            matches!(engine.compile(src), Err(TemplateError::Syntax { .. })),
            "{src}"
        );
    }
}

#[test]
fn indexing_with_a_non_literal_stays_cheap_on_deep_values() {
    for tail in [
        "{{ {'k': 1}[a] }}",
        "{{ [1, 2][a] }}",
        "{{ (a | length) + 0 }}",
    ] {
        let src = format!("{}{tail}", deep_pair(24));
        let started = std::time::Instant::now();
        let result = within_seconds(5, move || render(&src, json!({})));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "{tail}: {result:?}"
        );
    }
}
