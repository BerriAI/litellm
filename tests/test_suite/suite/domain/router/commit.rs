use litellm_domain::router::commit::{CommitAction, CommitBuffer, EventKind};

const ALL: [EventKind; 5] = [
    EventKind::Meta,
    EventKind::Content,
    EventKind::Usage,
    EventKind::Error,
    EventKind::Terminal,
];

fn closed(b: &mut CommitBuffer) {
    for kind in ALL {
        assert_eq!(b.push(kind), CommitAction::Drop, "{kind:?} after close");
    }
}

#[test]
fn meta_buffered_until_content() {
    let mut b = CommitBuffer::default();
    assert!(!b.committed());
    for kind in [EventKind::Meta, EventKind::Usage, EventKind::Meta] {
        assert_eq!(b.push(kind), CommitAction::Buffer);
        assert!(!b.committed());
    }
    assert_eq!(b.push(EventKind::Content), CommitAction::FlushAndEmit);
    assert!(b.committed());
    for kind in [EventKind::Meta, EventKind::Content, EventKind::Usage] {
        assert_eq!(b.push(kind), CommitAction::Emit);
    }
    assert_eq!(b.push(EventKind::Terminal), CommitAction::Emit);
    assert!(b.committed());
    closed(&mut b);
    assert!(b.committed());
}

#[test]
fn content_first_commits_immediately() {
    let mut b = CommitBuffer::default();
    assert_eq!(b.push(EventKind::Content), CommitAction::FlushAndEmit);
    assert!(b.committed());
}

#[test]
fn terminal_without_content_flushes() {
    let mut b = CommitBuffer::default();
    assert_eq!(b.push(EventKind::Meta), CommitAction::Buffer);
    assert_eq!(b.push(EventKind::Terminal), CommitAction::FlushAndEmit);
    assert!(b.committed());
    closed(&mut b);
}

#[test]
fn error_before_commit_is_retryable() {
    for prefix in [&[][..], &[EventKind::Meta, EventKind::Usage][..]] {
        let mut b = CommitBuffer::default();
        for kind in prefix {
            assert_eq!(b.push(*kind), CommitAction::Buffer);
        }
        assert_eq!(b.push(EventKind::Error), CommitAction::Drop);
        assert!(!b.committed());
        closed(&mut b);
        assert!(!b.committed());
    }
}

#[test]
fn error_after_commit_emits() {
    let mut b = CommitBuffer::default();
    assert_eq!(b.push(EventKind::Meta), CommitAction::Buffer);
    assert_eq!(b.push(EventKind::Content), CommitAction::FlushAndEmit);
    assert_eq!(b.push(EventKind::Error), CommitAction::Emit);
    assert!(b.committed());
    closed(&mut b);
}
