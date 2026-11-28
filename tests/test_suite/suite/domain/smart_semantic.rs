use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::semantic::{
    DEFAULT_SCORE_THRESHOLD, DEFAULT_TOP_K, Decision, RouteVectors, decide,
};

fn routes(a: Option<f32>, b: Option<f32>) -> Vec<RouteVectors> {
    vec![
        RouteVectors {
            name: "A".to_owned(),
            vectors: vec![vec![1.0, 0.0]],
            score_threshold: a,
        },
        RouteVectors {
            name: "B".to_owned(),
            vectors: vec![vec![0.0, 1.0]],
            score_threshold: b,
        },
    ]
}

/// Thresholds of route A and B per configuration, hand-picked against the cosines below.
const CONFIGS: [(Option<f32>, Option<f32>); 12] = [
    (None, None),
    (Some(0.5), Some(0.5)),
    (Some(0.7), Some(0.7)),
    (Some(0.9), Some(0.9)),
    (Some(0.6), Some(0.8)),
    (Some(0.8), Some(0.6)),
    (Some(1.0), Some(1.0)),
    (None, Some(0.9)),
    (Some(0.9), None),
    (Some(0.2), Some(0.95)),
    (Some(0.95), Some(0.2)),
    (Some(0.3), Some(0.3)),
];

/// Query (1,0): A scores 1.0, B 0. Best is A at 1.0, so it clears every threshold up to 1.0.
const Q1: [&str; 12] = ["A"; 12];
/// Query (0,1): B scores 1.0, A 0.
const Q2: [&str; 12] = ["B"; 12];
/// Query (3,4): A scores 0.6, B 0.8. Best is B at 0.8, hit when B's threshold is at most 0.8.
const Q3: [&str; 12] = ["B", "B", "B", "d", "B", "B", "d", "d", "B", "d", "B", "B"];
/// Query (4,3): A scores 0.8, B 0.6. Best is A at 0.8, hit when A's threshold is at most 0.8.
const Q4: [&str; 12] = ["A", "A", "A", "d", "A", "A", "d", "A", "d", "A", "d", "A"];
/// Query (1,1): both score 0.70710677, a tie that goes to the route named first.
const Q5: [&str; 12] = ["A", "A", "A", "d", "A", "d", "d", "A", "d", "A", "d", "A"];

#[test]
fn decision_table_covers_mean_aggregation_top_k_and_threshold_edges() {
    let queries: [([f32; 2], [&str; 12]); 5] = [
        ([1.0, 0.0], Q1),
        ([0.0, 1.0], Q2),
        ([3.0, 4.0], Q3),
        ([4.0, 3.0], Q4),
        ([1.0, 1.0], Q5),
    ];
    for (query, expected) in queries {
        for (config, want) in CONFIGS.iter().zip(expected) {
            let got = decide(&query, &routes(config.0, config.1), "d", DEFAULT_TOP_K);
            assert_eq!(got.target, want, "query {query:?} thresholds {config:?}");
            let cause = if want == "d" {
                Cause::SemanticNoMatch
            } else {
                Cause::SemanticMatch
            };
            assert_eq!(got.cause, cause, "query {query:?} thresholds {config:?}");
        }
    }
}

#[test]
fn a_score_exactly_at_the_threshold_matches_and_one_step_above_does_not() {
    let at = decide(&[4.0, 3.0], &routes(Some(0.8), None), "d", DEFAULT_TOP_K);
    assert_eq!(at.target, "A");
    let above = decide(
        &[4.0, 3.0],
        &routes(Some(0.800001), None),
        "d",
        DEFAULT_TOP_K,
    );
    assert_eq!(above.target, "d");
    assert_eq!(above.cause, Cause::SemanticNoMatch);
}

#[test]
fn unset_threshold_uses_0_3() {
    assert_eq!(DEFAULT_SCORE_THRESHOLD, 0.3);
    let weak = [0.29_f32, (1.0_f32 - 0.29 * 0.29).sqrt()];
    let strong = [0.31_f32, (1.0_f32 - 0.31 * 0.31).sqrt()];
    let one = |v: [f32; 2]| {
        decide(
            &[1.0, 0.0],
            &[RouteVectors {
                name: "A".to_owned(),
                vectors: vec![v.to_vec()],
                score_threshold: None,
            }],
            "d",
            DEFAULT_TOP_K,
        )
    };
    assert_eq!(one(weak).target, "d");
    assert_eq!(one(strong).target, "A");
}

#[test]
fn route_score_is_the_mean_of_its_retrieved_utterances() {
    let mixed = vec![
        RouteVectors {
            name: "A".to_owned(),
            vectors: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            score_threshold: Some(0.0),
        },
        RouteVectors {
            name: "B".to_owned(),
            vectors: vec![vec![3.0, 4.0]],
            score_threshold: Some(0.0),
        },
    ];
    let both = decide(&[1.0, 0.0], &mixed, "d", 5);
    assert_eq!((both.target.as_str(), both.score), ("B", Some(0.6)));
    let best_only = decide(&[1.0, 0.0], &mixed, "d", 1);
    assert_eq!(
        (best_only.target.as_str(), best_only.score),
        ("A", Some(1.0))
    );
}

#[test]
fn top_k_is_global_not_per_route() {
    let world = vec![
        RouteVectors {
            name: "A".to_owned(),
            vectors: vec![vec![3.0, 4.0], vec![0.0, -1.0]],
            score_threshold: Some(0.0),
        },
        RouteVectors {
            name: "B".to_owned(),
            vectors: vec![vec![4.0, 3.0]],
            score_threshold: Some(0.0),
        },
    ];
    assert_eq!(decide(&[3.0, 4.0], &world, "d", 1).target, "A");
    assert_eq!(decide(&[3.0, 4.0], &world, "d", 2).target, "A");
    assert_eq!(decide(&[3.0, 4.0], &world, "d", 3).target, "B");
}

#[test]
fn k_larger_than_the_utterance_count_uses_every_utterance() {
    let found = decide(&[1.0, 0.0], &routes(None, None), "d", 100);
    assert_eq!(found.target, "A");
}

#[test]
fn equal_route_scores_go_to_the_route_name_in_ascending_order() {
    let tied = vec![
        RouteVectors {
            name: "zeta".to_owned(),
            vectors: vec![vec![1.0, 0.0]],
            score_threshold: None,
        },
        RouteVectors {
            name: "alpha".to_owned(),
            vectors: vec![vec![1.0, 0.0]],
            score_threshold: None,
        },
    ];
    assert_eq!(decide(&[1.0, 0.0], &tied, "d", 5).target, "alpha");
}

#[test]
fn vectors_are_l2_normalised_and_zero_vector_is_a_semantic_error() {
    let scaled = decide(&[300.0, 400.0], &routes(Some(0.8), None), "d", 5);
    assert_eq!(scaled.target, "B");
    let tiny = decide(&[0.0003, 0.0004], &routes(Some(0.8), None), "d", 5);
    assert_eq!(tiny.target, "B");

    let zero = decide(&[0.0, 0.0], &routes(None, None), "d", 5);
    assert_eq!(
        zero,
        Decision {
            target: "d".to_owned(),
            cause: Cause::SemanticError,
            score: None
        }
    );
    assert_eq!(
        decide(&[], &routes(None, None), "d", 5).cause,
        Cause::SemanticError
    );
    assert_eq!(
        decide(&[f32::NAN, 1.0], &routes(None, None), "d", 5).cause,
        Cause::SemanticError
    );
}

#[test]
fn vectors_of_another_dimension_are_an_error_not_a_miss() {
    let got = decide(&[1.0, 0.0, 0.0], &routes(None, None), "d", 5);
    assert_eq!(
        (got.target.as_str(), got.cause),
        ("d", Cause::SemanticError)
    );
}

#[test]
fn no_routes_or_no_utterances_is_no_match() {
    assert_eq!(
        decide(&[1.0, 0.0], &[], "d", 5).cause,
        Cause::SemanticNoMatch
    );
    let empty = vec![RouteVectors {
        name: "A".to_owned(),
        vectors: Vec::new(),
        score_threshold: None,
    }];
    assert_eq!(
        decide(&[1.0, 0.0], &empty, "d", 5).cause,
        Cause::SemanticNoMatch
    );
}

#[test]
fn the_same_query_always_gives_the_same_decision() {
    let world = routes(Some(0.5), Some(0.5));
    let first = decide(&[2.0, 5.0], &world, "d", 5);
    for _ in 0..50 {
        assert_eq!(decide(&[2.0, 5.0], &world, "d", 5), first);
    }
}
