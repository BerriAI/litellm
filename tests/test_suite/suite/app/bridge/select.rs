//! R1–R4 target selection (§7.5.1) and the bridge matrix (§7.5.2).

use litellm_app::bridge::{Bridge, select_target};
use litellm_ports::provider::{Protocol, ProtocolSet};

use Protocol::{
    A2a, Chat, Embeddings, GenerateContent, Interactions, Messages, Responses, TextCompletion,
};

fn set(protocols: &[Protocol]) -> ProtocolSet {
    protocols.iter().copied().collect()
}

/// §7.5.1 R4, one row per source protocol: the preference order left to right.
const R4: [&[Protocol]; 7] = [
    &[Chat, Responses, Messages],
    &[Messages, Responses, Chat],
    &[Responses, Messages, Chat],
    &[TextCompletion, Chat, Responses, Messages],
    &[GenerateContent, Chat, Messages, Responses],
    &[Interactions, Responses, Messages, Chat],
    &[A2a, Chat, Messages, Responses],
];

/// With the protocols from rank `i` on available, rank `i` wins; rank 0 is the source (R1).
#[test]
fn r4_preferences() {
    for row in R4 {
        let source = row[0];
        assert_eq!(
            select_target(source, set(&Protocol::ALL)),
            Some((source, None))
        );
        for rank in 0..row.len() {
            let target = row[rank];
            let bridge = (rank > 0).then(|| Bridge::between(source, target).unwrap());
            assert_eq!(
                select_target(source, set(&row[rank..])),
                Some((target, bridge)),
                "{source:?} at rank {rank}"
            );
        }
    }
}

#[test]
fn r4_records_the_bridge_used() {
    assert_eq!(
        select_target(Chat, set(&[Messages])),
        Some((Messages, Some(Bridge::B1)))
    );
    assert_eq!(
        select_target(Chat, set(&[Responses])),
        Some((Responses, Some(Bridge::B2)))
    );
    assert_eq!(
        select_target(Messages, set(&[Chat])),
        Some((Chat, Some(Bridge::B3)))
    );
    assert_eq!(
        select_target(Messages, set(&[Responses, Chat])),
        Some((Responses, Some(Bridge::B4)))
    );
    assert_eq!(
        select_target(Responses, set(&[Chat])),
        Some((Chat, Some(Bridge::B5)))
    );
    assert_eq!(
        select_target(Responses, set(&[Messages, Chat])),
        Some((Messages, Some(Bridge::B6)))
    );
    assert_eq!(
        select_target(TextCompletion, set(&[Messages])),
        Some((Messages, Some(Bridge::B7b)))
    );
    assert_eq!(
        select_target(GenerateContent, set(&[Responses])),
        Some((Responses, Some(Bridge::B8c)))
    );
    assert_eq!(
        select_target(Interactions, set(&[Chat])),
        Some((Chat, Some(Bridge::B9a)))
    );
    assert_eq!(
        select_target(A2a, set(&[Messages, Responses])),
        Some((Messages, Some(Bridge::B10b)))
    );
}

#[test]
fn bridge_labels_name_the_matrix_cell() {
    let cells = [
        (Chat, Messages, "b1"),
        (Chat, Responses, "b2"),
        (Messages, Chat, "b3"),
        (Messages, Responses, "b4"),
        (Responses, Chat, "b5"),
        (Responses, Messages, "b6"),
        (TextCompletion, Chat, "b7a"),
        (TextCompletion, Messages, "b7b"),
        (TextCompletion, Responses, "b7c"),
        (GenerateContent, Chat, "b8a"),
        (GenerateContent, Messages, "b8b"),
        (GenerateContent, Responses, "b8c"),
        (Interactions, Chat, "b9a"),
        (Interactions, Messages, "b9b"),
        (Interactions, Responses, "b9c"),
        (A2a, Chat, "b10a"),
        (A2a, Messages, "b10b"),
        (A2a, Responses, "b10c"),
    ];
    for (source, target, label) in cells {
        assert_eq!(
            Bridge::between(source, target).map(Bridge::name),
            Some(label)
        );
    }
}

#[test]
fn r2_peripheral_never_target() {
    let peripheral = [TextCompletion, GenerateContent, Interactions, A2a];
    for source in [
        Chat,
        Messages,
        Responses,
        TextCompletion,
        GenerateContent,
        Interactions,
        A2a,
    ] {
        for target in peripheral
            .iter()
            .copied()
            .filter(|target| *target != source)
        {
            assert_eq!(
                Bridge::between(source, target),
                None,
                "{source:?} -> {target:?}"
            );
            assert_eq!(
                select_target(source, set(&[target])),
                None,
                "{source:?} -> {target:?}"
            );
        }
    }
    assert_eq!(select_target(Chat, set(&peripheral)), None);
}

#[test]
fn single_hop_or_none() {
    // generateContent reaches a responses-only deployment in one hop (B8c), never via chat.
    assert_eq!(
        select_target(GenerateContent, set(&[Responses])),
        Some((Responses, Some(Bridge::B8c)))
    );
    // A deployment whose only protocols are other peripheral ones needs two hops: not routable.
    assert_eq!(
        select_target(GenerateContent, set(&[TextCompletion, A2a])),
        None
    );
    assert_eq!(select_target(GenerateContent, ProtocolSet::EMPTY), None);
    assert_eq!(
        select_target(Embeddings, set(&[Chat, Messages, Responses])),
        None
    );
    assert_eq!(select_target(Chat, set(&[Embeddings])), None);
    for source in Protocol::ALL {
        assert_eq!(
            Bridge::between(source, source),
            None,
            "{source:?} is native"
        );
    }
}
