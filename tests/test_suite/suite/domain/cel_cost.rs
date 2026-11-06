use litellm_domain::guardrails::cel_cost::{
    ALLOWED_FUNCTIONS, CelLimits, CelRejection, STANDARD_BUILTINS, check_program,
};

fn check(src: &str) -> Result<u64, CelRejection> {
    check_program(src, &CelLimits::default()).map(|info| info.cost)
}

fn cost_under(src: &str, limits: &CelLimits) -> u64 {
    let unbounded = CelLimits {
        max_cost: u64::MAX,
        ..limits.clone()
    };
    check_program(src, &unbounded).unwrap().cost
}

#[test]
fn table_accepts_the_documented_good_programs() {
    let good = [
        r#"input.texts.exists(t, text.contains_any(t, ["password", "secret"]))"#,
        r#"input.texts.exists(t, re.match("[0-9]{16}", t))"#,
        r#"direction == "request" && request.model.startsWith("gpt")"#,
        r#"input.tool_calls.exists(c, c.name == "shell")"#,
        r#"{"action": "block", "reason": "forbidden"}"#,
        r#"code.contains_language(input.texts[0], ["rust"], 0.8)"#,
        r#"input.texts.map(t, text.lower(t)).size() > 0"#,
        r#"has(request.metadata.tier) && request.metadata.tier == "free""#,
        r#"input.structured_messages.exists(m, m.role == "user" && text.word_count(m.content) > 5000)"#,
        r#"url.extract(input.texts[0]).size() > 3 ? {"action": "flag", "reason": "links"} : {"action": "allow", "reason": ""}"#,
        r#"["a", "b"].exists(w, text.contains_any(input.texts[0], [w]))"#,
        r#"json.schema_valid("{\"type\": \"object\"}", json.parse(input.tool_calls[0].arguments))"#,
    ];
    for src in good {
        let info =
            check_program(src, &CelLimits::default()).unwrap_or_else(|e| panic!("{src}: {e}"));
        assert!(info.cost > 0 && info.nodes > 0 && info.depth > 0, "{src}");
    }
}

#[test]
fn every_allowed_function_has_an_accepted_form() {
    let samples = [
        ("re.match", r#"re.match("a+", input.texts[0])"#),
        ("re.find_all", r#"re.find_all("a+", input.texts[0])"#),
        ("re.replace", r#"re.replace("a+", input.texts[0], "x")"#),
        ("json.parse", r#"json.parse(input.texts[0])"#),
        ("json.stringify", r#"json.stringify(request.metadata)"#),
        (
            "json.schema_valid",
            r#"json.schema_valid("{}", request.metadata)"#,
        ),
        ("url.extract", r#"url.extract(input.texts[0])"#),
        ("url.is_valid", r#"url.is_valid(input.texts[0])"#),
        ("url.domain", r#"url.domain(input.texts[0])"#),
        ("code.detect", r#"code.detect(input.texts[0])"#),
        ("code.languages", r#"code.languages(input.texts[0])"#),
        (
            "code.contains_language",
            r#"code.contains_language(input.texts[0], ["rust"])"#,
        ),
        (
            "text.contains_any",
            r#"text.contains_any(input.texts[0], ["a"])"#,
        ),
        (
            "text.contains_all",
            r#"text.contains_all(input.texts[0], ["a"])"#,
        ),
        ("text.word_count", r#"text.word_count(input.texts[0])"#),
        ("text.char_count", r#"text.char_count(input.texts[0])"#),
        ("text.lower", r#"text.lower(input.texts[0])"#),
        ("text.upper", r#"text.upper(input.texts[0])"#),
        ("text.trim", r#"text.trim(input.texts[0])"#),
    ];
    assert_eq!(samples.len(), ALLOWED_FUNCTIONS.len());
    for (name, src) in samples {
        assert!(ALLOWED_FUNCTIONS.contains(&name), "{name}");
        assert!(check(src).is_ok(), "{src}: {:?}", check(src));
    }
    for builtin in STANDARD_BUILTINS {
        assert!(!ALLOWED_FUNCTIONS.contains(&builtin));
    }
}

#[test]
fn rejects_oversized_source_nodes_and_depth() {
    let limits = CelLimits::default();
    let room = limits.max_source_bytes - "true".len();
    let one_over = format!("true{}", " ".repeat(room + 1));
    assert_eq!(check(&one_over), Err(CelRejection::TooLarge));
    assert!(check(&format!("true{}", " ".repeat(room))).is_ok());

    let elements = vec!["1"; limits.max_nodes + 100].join(",");
    assert_eq!(
        check(&format!("[{elements}]")),
        Err(CelRejection::TooManyNodes)
    );

    let nested = format!("{}1{}", "size(".repeat(40), ")".repeat(40));
    assert_eq!(check(&nested), Err(CelRejection::TooDeep));

    let shallow = format!("{}1{}", "size(".repeat(5), ")".repeat(5));
    assert!(check(&shallow).is_ok(), "{:?}", check(&shallow));

    let chain = vec!["1"; 3_000].join("+");
    assert!(matches!(
        check(&chain),
        Err(CelRejection::TooDeep | CelRejection::TooManyNodes)
    ));
}

#[test]
fn rejects_nested_comprehensions_beyond_two() {
    let two = r#"input.texts.exists(a, input.tool_calls.exists(b, b.name == "x"))"#;
    let small = CelLimits {
        list_len: 10,
        ..CelLimits::default()
    };
    assert!(
        check_program(two, &small).is_ok(),
        "{:?}",
        check_program(two, &small)
    );
    let three = r#"input.texts.exists(a, input.tool_calls.exists(b, input.images.exists(c, b.name == "x")))"#;
    assert_eq!(check(three), Err(CelRejection::NestedComprehension));
}

#[test]
fn rejects_quadratic_comprehension_over_derived_list() {
    let derived = r#"input.texts.map(a, a).exists(b, b == "x")"#;
    assert_eq!(
        check(derived),
        Err(CelRejection::ComprehensionOverDerivedList)
    );
    let from_call = r#"json.parse(input.texts[0]).exists(b, b == "x")"#;
    assert_eq!(
        check(from_call),
        Err(CelRejection::ComprehensionOverDerivedList)
    );
    let from_filter = r#"input.texts.filter(a, a != "").all(b, b != "x")"#;
    assert_eq!(
        check(from_filter),
        Err(CelRejection::ComprehensionOverDerivedList)
    );

    let quadratic = "input.texts.map(a, input.texts.map(b, a + b))";
    assert!(matches!(
        check(quadratic),
        Err(CelRejection::CostExceeded { .. })
    ));
}

#[test]
fn rejects_dynamic_regex_argument() {
    for src in [
        "input.texts.exists(t, re.match(t, t))",
        r#"re.find_all(request.model, input.texts[0]).size() > 0"#,
        r#"re.replace("a" + "b", input.texts[0], "x")"#,
        "input.texts.exists(t, t.matches(t))",
        r#"input.texts[0].matches(request.model)"#,
    ] {
        assert_eq!(check(src), Err(CelRejection::DynamicRegex), "{src}");
    }
    assert!(check(r#"input.texts[0].matches("^a+$")"#).is_ok());
    assert_eq!(
        check(r#"json.schema_valid(request.model, request.metadata)"#),
        Err(CelRejection::DynamicSchema)
    );
    assert_eq!(
        check(r#"re.match("(unclosed", input.texts[0])"#),
        Err(CelRejection::Parse)
    );
    assert_eq!(
        check(r#"json.schema_valid("{not json", request.metadata)"#),
        Err(CelRejection::Parse)
    );
}

#[test]
fn rejects_http_functions() {
    for src in [
        r#"http.get("https://example.com")"#,
        r#"http.post("https://example.com", "body")"#,
        r#"http_get("https://example.com")"#,
        r#"net.fetch("https://example.com")"#,
        r#"re.compile("a")"#,
        r#"text.shell("ls")"#,
        r#"input.texts[0].replace("a", "b")"#,
        "unknown_variable == 1",
        "1 +",
    ] {
        assert_eq!(check(src), Err(CelRejection::Parse), "{src}");
    }
}

#[test]
fn cost_scales_with_input_bounds() {
    let programs = [
        r#"input.texts[0] + input.texts[0] == "x""#,
        r#"re.match("[a-z]+@[a-z]+", input.texts[0])"#,
        r#"input.texts.exists(t, text.contains_any(t, ["a", "b"]))"#,
        r#"input.texts.map(t, text.upper(t)).size() > 0"#,
        r#"json.parse(input.texts[0]).a == "x""#,
    ];
    let base = CelLimits::default();
    let doubled = CelLimits {
        texts_total_bytes: base.texts_total_bytes * 2,
        list_len: base.list_len * 2,
        json_arg_bytes: base.json_arg_bytes * 2,
        ..base.clone()
    };
    for src in programs {
        let small = cost_under(src, &base);
        let large = cost_under(src, &doubled);
        assert!(large > small, "{src}: {small} -> {large}");
    }
}

#[test]
fn concatenation_cost_accumulates_the_operand_lengths() {
    let base = CelLimits::default();
    let single = cost_under(r#"input.texts[0] == "x""#, &base);
    let doubled = cost_under(r#"input.texts[0] + input.texts[0] == "x""#, &base);
    let tripled = cost_under(
        r#"input.texts[0] + input.texts[0] + input.texts[0] == "x""#,
        &base,
    );
    assert!(
        doubled >= single + base.texts_total_bytes,
        "{single} {doubled}"
    );
    assert!(
        tripled >= doubled + base.texts_total_bytes,
        "{doubled} {tripled}"
    );
}

#[test]
fn concatenation_alone_costs_the_joined_length() {
    let base = CelLimits::default();
    let single = cost_under("size(input.texts[0]) > 0", &base);
    let joined = cost_under("size(input.texts[0] + input.texts[0]) > 0", &base);
    assert!(
        joined >= single + 2 * base.texts_total_bytes,
        "{single} {joined}"
    );
    let lists = cost_under("size(input.texts + input.texts) > 0", &base);
    assert!(lists >= single + 2 * base.list_len, "{single} {lists}");
}

#[test]
fn cost_above_max_is_rejected_with_numbers() {
    let src = r#"re.match("[a-z]+@[a-z]+", input.texts[0])"#;
    let base = CelLimits::default();
    let cost = cost_under(src, &base);
    assert!(cost > 1);

    let exact = CelLimits {
        max_cost: cost,
        ..base.clone()
    };
    assert_eq!(check_program(src, &exact).unwrap().cost, cost);
    let below = CelLimits {
        max_cost: cost - 1,
        ..base
    };
    assert_eq!(
        check_program(src, &below),
        Err(CelRejection::CostExceeded {
            cost,
            max: cost - 1
        })
    );
}

#[test]
fn regex_cost_follows_the_pattern_size() {
    let short = cost_under(r#"re.match("a", input.texts[0])"#, &CelLimits::default());
    let long = cost_under(
        r#"re.match("a[a-z]+b[0-9]+c", input.texts[0])"#,
        &CelLimits::default(),
    );
    assert!(long > short);
    let heavy = format!(r#"re.match("{}", input.texts[0])"#, "a?".repeat(40));
    assert!(matches!(
        check(&heavy),
        Err(CelRejection::CostExceeded { .. })
    ));
}
