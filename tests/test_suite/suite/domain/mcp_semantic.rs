use litellm_domain::mcp::semantic::{
    SemanticFilterOverride, SemanticFilterSettings, SettingsInvalid, cosine, select_top_k,
};

fn platform() -> SemanticFilterSettings {
    SemanticFilterSettings {
        enabled: true,
        embedding_model_group: Some("embeddings".to_owned()),
        top_k: 10,
        similarity_threshold: 0.3,
        min_tools: 20,
    }
}

fn candidates() -> Vec<(String, Vec<f32>)> {
    vec![
        ("near".to_owned(), vec![1.0, 0.1]),
        ("same".to_owned(), vec![1.0, 0.0]),
        ("far".to_owned(), vec![0.0, 1.0]),
        ("wrong_len".to_owned(), vec![1.0]),
        ("zero".to_owned(), vec![0.0, 0.0]),
    ]
}

#[test]
fn cosine_of_comparable_vectors_and_none_for_the_rest() {
    assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]).unwrap() - 1.0).abs() < 1e-6);
    assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).unwrap().abs() < 1e-6);
    assert!((cosine(&[1.0, 0.0], &[-1.0, 0.0]).unwrap() + 1.0).abs() < 1e-6);
    assert_eq!(cosine(&[1.0], &[1.0, 0.0]), None);
    assert_eq!(cosine(&[], &[]), None);
    assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), None);
    assert_eq!(cosine(&[f32::NAN, 1.0], &[1.0, 0.0]), None);
}

#[test]
fn top_k_is_best_first_bounded_by_k_and_by_the_threshold() {
    let query = [1.0, 0.0];
    assert_eq!(
        select_top_k(&query, &candidates(), 10, 0.3),
        ["same", "near"]
    );
    assert_eq!(select_top_k(&query, &candidates(), 1, 0.3), ["same"]);
    assert_eq!(
        select_top_k(&query, &candidates(), 10, 0.0),
        ["same", "near", "far"]
    );
    assert!(select_top_k(&query, &candidates(), 10, 1.1).is_empty());
    assert!(select_top_k(&query, &candidates(), 0, 0.0).is_empty());
}

#[test]
fn equal_scores_are_ordered_by_name() {
    let tied = vec![
        ("b".to_owned(), vec![1.0, 0.0]),
        ("a".to_owned(), vec![1.0, 0.0]),
    ];
    assert_eq!(select_top_k(&[1.0, 0.0], &tied, 2, 0.0), ["a", "b"]);
}

#[test]
fn settings_ranges_and_the_model_group_requirement_are_enforced() {
    assert_eq!(platform().validate(), Ok(()));
    let bad = |edit: fn(&mut SemanticFilterSettings)| {
        let mut settings = platform();
        edit(&mut settings);
        settings.validate()
    };
    assert_eq!(bad(|s| s.top_k = 0), Err(SettingsInvalid::TopK));
    assert_eq!(bad(|s| s.top_k = 101), Err(SettingsInvalid::TopK));
    assert_eq!(
        bad(|s| s.similarity_threshold = 1.5),
        Err(SettingsInvalid::Threshold)
    );
    assert_eq!(
        bad(|s| s.similarity_threshold = f32::NAN),
        Err(SettingsInvalid::Threshold)
    );
    assert_eq!(bad(|s| s.min_tools = 0), Err(SettingsInvalid::MinTools));
    assert_eq!(
        bad(|s| s.embedding_model_group = Some("  ".to_owned())),
        Err(SettingsInvalid::ModelGroup)
    );
    assert_eq!(
        bad(|s| s.embedding_model_group = None),
        Err(SettingsInvalid::EnabledWithoutModelGroup)
    );
    assert_eq!(SemanticFilterSettings::default().validate(), Ok(()));
}

#[test]
fn an_override_may_narrow_but_never_widen() {
    let narrowed = platform()
        .narrowed_by(&SemanticFilterOverride {
            enabled: Some(true),
            top_k: Some(5),
            similarity_threshold: Some(0.5),
            min_tools: Some(30),
        })
        .unwrap();
    assert_eq!(
        (
            narrowed.top_k,
            narrowed.similarity_threshold,
            narrowed.min_tools
        ),
        (5, 0.5, 30)
    );
    assert_eq!(
        narrowed.embedding_model_group.as_deref(),
        Some("embeddings")
    );
    assert!(
        platform()
            .narrowed_by(&SemanticFilterOverride {
                enabled: Some(false),
                ..Default::default()
            })
            .is_ok()
    );
    let widening = |over: SemanticFilterOverride| platform().narrowed_by(&over);
    assert_eq!(
        widening(SemanticFilterOverride {
            top_k: Some(11),
            ..Default::default()
        }),
        Err(SettingsInvalid::WidensGlobal("top_k"))
    );
    assert_eq!(
        widening(SemanticFilterOverride {
            similarity_threshold: Some(0.1),
            ..Default::default()
        }),
        Err(SettingsInvalid::WidensGlobal("similarity_threshold"))
    );
    assert_eq!(
        widening(SemanticFilterOverride {
            min_tools: Some(5),
            ..Default::default()
        }),
        Err(SettingsInvalid::WidensGlobal("min_tools"))
    );
    let disabled = SemanticFilterSettings {
        enabled: false,
        ..platform()
    };
    assert_eq!(
        disabled.narrowed_by(&SemanticFilterOverride {
            enabled: Some(true),
            ..Default::default()
        }),
        Err(SettingsInvalid::WidensGlobal("enabled"))
    );
}

#[test]
fn a_later_platform_change_clamps_an_older_override() {
    let over = SemanticFilterOverride {
        enabled: None,
        top_k: Some(8),
        similarity_threshold: Some(0.4),
        min_tools: Some(25),
    };
    let tighter = SemanticFilterSettings {
        top_k: 3,
        similarity_threshold: 0.6,
        min_tools: 40,
        ..platform()
    };
    let clamped = tighter.clamped_by(&over);
    assert_eq!(
        (
            clamped.top_k,
            clamped.similarity_threshold,
            clamped.min_tools
        ),
        (3, 0.6, 40)
    );
    assert!(clamped.enabled);
    let off = SemanticFilterSettings {
        enabled: false,
        ..platform()
    };
    assert!(!off.clamped_by(&over).enabled);
    assert!(
        !platform()
            .clamped_by(&SemanticFilterOverride {
                enabled: Some(false),
                ..Default::default()
            })
            .enabled
    );
}
