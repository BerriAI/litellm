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
