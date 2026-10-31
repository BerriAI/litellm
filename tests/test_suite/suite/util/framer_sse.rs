use std::io;

use crate::support::{body_cause, cut_at, encode_all, every, input, runtime};
use bytes::Bytes;
use futures_util::{StreamExt, TryStreamExt, stream};
use litellm_util::framer::{
    SseError, frames,
    sse::{SseBlock, SseBlockCodec, SseCodec, SseEvent, decode_all},
};
use proptest::prelude::*;
use rstest::rstest;

async fn collect(pieces: Vec<Bytes>) -> Result<Vec<SseEvent>, SseError> {
    frames(input(pieces), SseCodec::default())
        .try_collect()
        .await
}

fn event(name: Option<&str>, data: &str) -> SseEvent {
    SseEvent {
        event: name.map(str::to_owned),
        data: data.to_owned(),
        id: None,
        retry: None,
    }
}

fn sse_event() -> impl Strategy<Value = SseEvent> {
    (
        proptest::option::of("[^\r\n\0]{0,8}"),
        "[^\r\0]{0,16}",
        proptest::option::of("[^\r\n\0]{0,8}"),
        proptest::option::of(any::<u64>()),
    )
        .prop_map(|(event, data, id, retry)| SseEvent {
            event,
            data,
            id,
            retry,
        })
}

fn terminators() -> impl Strategy<Value = &'static [u8]> {
    prop_oneof![Just(&b"\n"[..]), Just(&b"\r\n"[..]), Just(&b"\r"[..])]
}

proptest! {
    #[test]
    fn any_events_survive_a_round_trip_through_any_terminator_and_any_cuts(
        events in proptest::collection::vec(sse_event(), 1..4),
        terminator in terminators(),
        cuts in proptest::collection::vec(0_usize..256, 0..4),
        bom in any::<bool>(),
    ) {
        let lf_wire = encode_all(SseCodec::default(), events.clone());
        let body: Vec<u8> = lf_wire
            .iter()
            .flat_map(|byte| if *byte == b'\n' { terminator.to_vec() } else { vec![*byte] })
            .collect();
        let wire = if bom { [&b"\xEF\xBB\xBF"[..], &body].concat() } else { body };
        let decoded = runtime().block_on(collect(cut_at(&wire, cuts))).unwrap();
        prop_assert_eq!(decoded, events);
    }
}

#[rstest]
#[case::comment(b":ping\ndata: x\n\n")]
#[case::unknown_field(b"vendor: 1\ndata: x\n\n")]
#[case::field_without_colon(b"garbage\ndata: x\n\n")]
#[case::retry_with_non_digits(b"retry: soon\ndata: x\n\n")]
#[case::retry_with_a_sign(b"retry: +5\ndata: x\n\n")]
#[case::retry_without_a_value(b"retry:\ndata: x\n\n")]
#[case::id_with_nul(b"id: a\0b\ndata: x\n\n")]
#[tokio::test]
async fn lines_the_spec_ignores_do_not_change_the_event(#[case] wire: &[u8]) {
    assert_eq!(
        collect(every(wire, 1)).await.unwrap(),
        vec![event(None, "x")]
    );
}

#[rstest]
#[case::no_data_at_all(b"event: ping\nid: 1\n\ndata: x\n\n", vec![event(None, "x")])]
#[case::empty_data_field(b"data:\n\n", vec![event(None, "")])]
#[case::one_leading_space_stripped(b"data:  x\n\n", vec![event(None, " x")])]
#[case::multiline_data(b"data: a\ndata: b\ndata:\n\n", vec![event(None, "a\nb\n")])]
#[case::last_event_name_wins(b"event: a\nevent: b\ndata: x\n\n", vec![event(Some("b"), "x")])]
#[case::last_retry_wins(b"retry: 1\nretry: 2\ndata: x\n\n", vec![SseEvent { retry: Some(2), ..event(None, "x") }])]
#[case::split_utf8_across_lines_is_not_joined(b"data: \xe2\x82\xac\ndata: \xe2\x82\xac\n\n", vec![event(None, "€\n€")])]
#[tokio::test]
async fn dispatch_follows_the_data_buffer(#[case] wire: &[u8], #[case] expected: Vec<SseEvent>) {
    assert_eq!(collect(every(wire, 1)).await.unwrap(), expected);
}

#[rstest]
#[case::lone_cr_terminates_at_eof(b"data: x\r\r", vec![event(None, "x")])]
#[case::trailing_blank_lines(b"data: x\n\n\n", vec![event(None, "x")])]
#[case::trailing_comment(b"data: x\n\n: bye\n\n", vec![event(None, "x")])]
#[tokio::test]
async fn eof_between_events_ends_the_stream_cleanly(
    #[case] wire: &[u8],
    #[case] expected: Vec<SseEvent>,
) {
    assert_eq!(
        collect(vec![Bytes::copy_from_slice(wire)]).await.unwrap(),
        expected
    );
}

#[rstest]
#[case::unterminated_single(b"data: partial\n", vec![])]
#[case::unterminated_tail_after_complete(b"data: complete\n\ndata: unfinished\n", vec![event(None, "complete")])]
#[case::lone_cr_line_then_eof(b"data: x\r", vec![])]
#[case::partial_bom(b"\xEF\xBB", vec![])]
#[tokio::test]
async fn eof_inside_an_event_drops_it_after_the_terminated_events(
    #[case] wire: &[u8],
    #[case] expected: Vec<SseEvent>,
) {
    assert_eq!(collect(every(wire, 1)).await.unwrap(), expected);
}

#[rstest]
#[case::inside_the_first_line(vec![&b"data: a\r"[..], &b"\ndata: b\r\n\r\n"[..]])]
#[case::inside_the_blank_line(vec![&b"data: a\r\ndata: b\r\n\r"[..], &b"\n"[..]])]
#[tokio::test]
async fn a_crlf_split_across_chunks_is_one_terminator(#[case] pieces: Vec<&[u8]>) {
    let pieces = pieces.into_iter().map(Bytes::copy_from_slice).collect();
    assert_eq!(collect(pieces).await.unwrap(), vec![event(None, "a\nb")]);
}

#[tokio::test]
async fn a_bom_is_stripped_only_at_the_start_of_the_stream() {
    let wire = b"\xEF\xBB\xBFdata: a\n\n\xEF\xBB\xBFdata: b\ndata: c\n\n";
    let decoded = collect(every(wire, 2)).await.unwrap();
    assert_eq!(decoded, vec![event(None, "a"), event(None, "c")]);
}

#[tokio::test]
async fn invalid_utf8_in_a_field_fails_after_earlier_events_and_terminates() {
    let mut events = Box::pin(frames(
        input(every(b"data: ok\n\ndata: \xff\n\n", 3)),
        SseCodec::default(),
    ));

    assert_eq!(events.next().await.unwrap().unwrap(), event(None, "ok"));
    assert!(matches!(
        events.next().await,
        Some(Err(SseError::InvalidUtf8(_)))
    ));
    assert!(events.next().await.is_none());
}

#[rstest]
#[case(io::ErrorKind::ConnectionReset)]
#[case(io::ErrorKind::UnexpectedEof)]
#[tokio::test]
async fn a_body_error_keeps_earlier_events_and_its_cause_then_terminates(
    #[case] kind: io::ErrorKind,
) {
    let mut events = Box::pin(frames(
        stream::iter([
            Ok(&b"data: first\n\ndata: partial"[..]),
            Err(io::Error::new(kind, "reset")),
            Ok(&b"\n\n"[..]),
        ]),
        SseCodec::default(),
    ));

    assert_eq!(events.next().await.unwrap().unwrap(), event(None, "first"));
    let Some(Err(SseError::Body(body))) = events.next().await else {
        panic!("the body error surfaces");
    };
    assert_eq!(body_cause::<io::Error>(&body).unwrap().kind(), kind);
    assert!(events.next().await.is_none());
    assert!(events.next().await.is_none());
}

fn pieces(wire: &[u8], size: usize) -> Vec<Bytes> {
    wire.chunks(size).map(Bytes::copy_from_slice).collect()
}

async fn blocks(wire: &[u8], size: usize) -> Result<Vec<SseBlock>, SseError> {
    frames(
        stream::iter(pieces(wire, size).into_iter().map(Ok::<_, std::io::Error>)),
        SseBlockCodec::default(),
    )
    .try_collect()
    .await
}

#[rstest]
#[case::lf(
    b": keepalive\n\nevent: delta\ndata: a\ndata: b\n\n",
    b"event: delta\ndata: a\ndata: b\n\n"
)]
#[case::crlf(
    b": keepalive\r\n\r\nevent: delta\r\ndata: a\r\ndata: b\r\n\r\n",
    b"event: delta\r\ndata: a\r\ndata: b\r\n\r\n"
)]
#[case::cr(
    b": keepalive\r\revent: delta\rdata: a\rdata: b\r\r",
    b"event: delta\rdata: a\rdata: b\r\r"
)]
#[case::bom(b"\xEF\xBB\xBFdata: \xe2\x82\xac\n\n", b"data: \xe2\x82\xac\n\n")]
#[case::empty_data(b"event: ignored\n\ndata:\n\n", b"data:\n\n")]
#[case::extensions(
    b"id: 1\nretry: 10\nvendor: x\ndata: a\n\n",
    b"id: 1\nretry: 10\nvendor: x\ndata: a\n\n"
)]
#[tokio::test]
async fn blocks_carry_the_wire_bytes_and_the_event_they_dispatch(
    #[case] wire: &[u8],
    #[case] expected: &[u8],
    #[values(1, 3, 4096)] size: usize,
) {
    let blocks = blocks(wire, size).await.unwrap();
    let expected_events = decode_all(expected).unwrap();
    assert_eq!(expected_events.len(), 1);
    assert_eq!(
        blocks,
        vec![SseBlock {
            bytes: Bytes::copy_from_slice(expected),
            event: expected_events[0].clone(),
        }]
    );
    assert_eq!(expected_events, decode_all(wire).unwrap());
}

#[rstest]
#[case::empty(b"", vec![])]
#[case::unterminated(b"data: partial\n", vec![])]
#[case::partial_tail(b"data: complete\n\ndata: partial\n", vec![&b"data: complete\n\n"[..]])]
#[case::multiple(b"data: first\n\ndata: second\n\n", vec![&b"data: first\n\n"[..], &b"data: second\n\n"[..]])]
#[case::trailing_comment(b"data: first\n\n: bye\n\n", vec![&b"data: first\n\n"[..]])]
#[tokio::test]
async fn blocks_dispatch_complete_events_and_drop_a_cut_tail(
    #[case] wire: &[u8],
    #[case] expected: Vec<&[u8]>,
) {
    let mut blocks = Box::pin(frames(
        stream::iter(pieces(wire, 1).into_iter().map(Ok::<_, std::io::Error>)),
        SseBlockCodec::default(),
    ));
    for expected in expected {
        assert_eq!(blocks.next().await.unwrap().unwrap().bytes, expected);
    }
    assert!(blocks.next().await.is_none());
}

#[rstest]
fn bulk_decode_preserves_every_field() {
    let events = decode_all(b"id: 1\nretry: 20\nevent: delta\ndata: a\ndata: b\n\n").unwrap();
    assert_eq!(
        events,
        vec![SseEvent {
            event: Some("delta".into()),
            data: "a\nb".into(),
            id: Some("1".into()),
            retry: Some(20),
        }]
    );
}

#[rstest]
#[case::only_a_tail(b"data: partial\n", vec![])]
#[case::tail_after_an_event(b"data: complete\n\ndata: partial\n", vec!["complete"])]
#[case::no_terminator_at_all(b"data: partial", vec![])]
fn bulk_decode_drops_the_event_a_stream_ends_inside(
    #[case] wire: &[u8],
    #[case] expected: Vec<&str>,
) {
    let data: Vec<String> = decode_all(wire)
        .unwrap()
        .into_iter()
        .map(|e| e.data)
        .collect();
    assert_eq!(data, expected);
}

#[rstest]
#[case::trailing_blank_lines(b"data: x\n\n\n\n")]
#[case::trailing_comment(b"data: x\n\n: bye\n\n")]
#[case::lone_cr_at_eof(b"data: x\r\r")]
fn bulk_decode_accepts_a_stream_that_ends_between_events(#[case] wire: &[u8]) {
    assert_eq!(decode_all(wire).unwrap().len(), 1);
}

#[rstest]
fn bulk_decode_rejects_invalid_utf8() {
    assert!(matches!(
        decode_all(b"data: \xff\n\n"),
        Err(SseError::InvalidUtf8(_))
    ));
}

#[rstest]
#[tokio::test]
async fn block_framing_preserves_transport_errors() {
    let input = stream::iter([
        Ok(Bytes::from_static(b"data: first\n\n")),
        Err(std::io::Error::new(
            std::io::ErrorKind::ConnectionReset,
            "reset",
        )),
    ]);
    let mut blocks = Box::pin(frames(input, SseBlockCodec::default()));
    assert_eq!(
        blocks.next().await.unwrap().unwrap().bytes,
        Bytes::from_static(b"data: first\n\n")
    );
    let Some(Err(SseError::Body(error))) = blocks.next().await else {
        panic!("expected body error");
    };
    let cause = error
        .get_ref()
        .unwrap()
        .downcast_ref::<std::io::Error>()
        .unwrap();
    assert_eq!(cause.kind(), std::io::ErrorKind::ConnectionReset);
    assert!(blocks.next().await.is_none());
}

#[rstest]
#[tokio::test]
async fn invalid_utf8_stops_block_framing_after_prior_events() {
    let mut blocks = Box::pin(frames(
        stream::iter(
            pieces(b"data: first\n\ndata: \xff\n\n", 1)
                .into_iter()
                .map(Ok::<_, std::io::Error>),
        ),
        SseBlockCodec::default(),
    ));
    assert_eq!(
        blocks.next().await.unwrap().unwrap().bytes,
        Bytes::from_static(b"data: first\n\n")
    );
    assert!(matches!(
        blocks.next().await,
        Some(Err(SseError::InvalidUtf8(_)))
    ));
    assert!(blocks.next().await.is_none());
}

#[tokio::test]
async fn an_oversize_unterminated_block_is_rejected() {
    let mut wire = b"data: ".to_vec();
    wire.resize(16 * 1024 * 1024 + 1, b'a');
    let mut events = Box::pin(frames(input(every(&wire, 1 << 20)), SseCodec::default()));
    assert!(matches!(
        events.next().await,
        Some(Err(SseError::BlockTooLarge(_)))
    ));
    assert!(events.next().await.is_none());

    let mut blocks = Box::pin(frames(
        input(every(&wire, 1 << 20)),
        SseBlockCodec::default(),
    ));
    assert!(matches!(
        blocks.next().await,
        Some(Err(SseError::BlockTooLarge(_)))
    ));
}

#[tokio::test]
async fn a_stream_fed_one_byte_at_a_time_decodes_like_the_whole_wire() {
    let wire =
        b"\xEF\xBB\xBF: hi\r\nevent: a\r\ndata: x\r\ndata: y\r\n\r\ndata: z\r\rid: 3\ndata: w\n\n";
    let whole = decode_all(wire).unwrap();
    assert_eq!(whole.len(), 3);
    assert_eq!(collect(every(wire, 1)).await.unwrap(), whole);
}

#[tokio::test]
async fn a_block_with_many_data_lines_decodes_in_order() {
    let lines = 20_000;
    let wire: Vec<u8> = (0..lines)
        .flat_map(|i| format!("data: line{i}\n").into_bytes())
        .chain(*b"\n")
        .collect();
    let decoded = collect(every(&wire, 4096)).await.unwrap();
    let expected = (0..lines)
        .map(|i| format!("line{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(decoded, vec![event(None, &expected)]);
}

#[rstest]
#[case::event_lf(SseEvent { event: Some("a\nb".into()), ..event(None, "x") })]
#[case::event_cr(SseEvent { event: Some("a\rb".into()), ..event(None, "x") })]
#[case::id_lf(SseEvent { id: Some("a\nb".into()), ..event(None, "x") })]
#[case::id_cr(SseEvent { id: Some("a\rb".into()), ..event(None, "x") })]
#[case::id_nul(SseEvent { id: Some("a\0b".into()), ..event(None, "x") })]
fn the_encoder_rejects_field_injection(#[case] injected: SseEvent) {
    let mut dst = bytes::BytesMut::new();
    assert!(matches!(
        tokio_util::codec::Encoder::encode(&mut SseCodec::default(), injected, &mut dst),
        Err(SseError::ForbiddenCharacter(_))
    ));
    assert!(dst.is_empty());
}

#[tokio::test]
async fn data_with_any_line_break_is_split_into_data_lines() {
    let wire = encode_all(SseCodec::default(), [event(None, "a\r\nb\rc\nd")]);
    assert_eq!(wire, b"data: a\ndata: b\ndata: c\ndata: d\n\n");
    assert_eq!(
        collect(every(&wire, 3)).await.unwrap(),
        vec![event(None, "a\nb\nc\nd")]
    );
}

#[tokio::test]
async fn a_long_unterminated_line_fed_in_small_chunks_trips_the_cap() {
    let mut wire = b"data: ".to_vec();
    wire.resize(16 * 1024 * 1024 + 1, b'a');
    let mut events = Box::pin(frames(input(every(&wire, 1024)), SseCodec::default()));
    assert!(matches!(
        events.next().await,
        Some(Err(SseError::BlockTooLarge(_)))
    ));
    assert!(events.next().await.is_none());
}

#[tokio::test]
async fn a_long_terminated_line_fed_in_small_chunks_decodes_like_the_whole_wire() {
    let mut wire = b"data: ".to_vec();
    wire.resize(200_000, b'a');
    wire.extend_from_slice(b"\r\n\r\ndata: tail\r\n\r\n");
    let whole = decode_all(&wire).unwrap();
    assert_eq!(whole.len(), 2);
    for size in [1, 7, 1024] {
        assert_eq!(collect(every(&wire, size)).await.unwrap(), whole);
    }
}

#[tokio::test]
async fn data_lines_totalling_more_than_the_cap_are_rejected() {
    let wire = b"data: x\n".repeat(16 * 1024 * 1024 / 8 + 1);
    let mut events = Box::pin(frames(input(every(&wire, 1 << 20)), SseCodec::default()));
    assert!(matches!(
        events.next().await,
        Some(Err(SseError::BlockTooLarge(_)))
    ));
}
