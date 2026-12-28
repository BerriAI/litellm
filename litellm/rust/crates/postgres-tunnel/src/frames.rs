//! Follows the message boundaries of a Postgres connection as its bytes pass, and keeps only the few short messages the
//! tunnel needs to know about.

const HEADER: usize = 5;
const LONGEST_KEPT: usize = 8 * 1024;

#[derive(Debug, PartialEq)]
pub struct Frame {
    pub tag: u8,
    /// Empty for a message whose content isn't kept, and cut short for a very long one.
    pub body: Vec<u8>,
}

pub struct Frames {
    keeps: &'static [u8],
    header: [u8; HEADER],
    header_read: usize,
    body_left: usize,
    kept: Vec<u8>,
}

impl Frames {
    /// Keeps the content of messages with these tags.
    pub fn keeping(keeps: &'static [u8]) -> Self {
        Self {
            keeps,
            header: [0; HEADER],
            header_read: 0,
            body_left: 0,
            kept: Vec::new(),
        }
    }

    /// The messages that end in `bytes`, which are the next ones on the connection. `None` when they can't be Postgres.
    pub fn read(&mut self, mut bytes: &[u8]) -> Option<Vec<Frame>> {
        let mut ended = Vec::new();
        while !bytes.is_empty() {
            if self.header_read < HEADER {
                let taken = bytes.len().min(HEADER - self.header_read);
                self.header[self.header_read..][..taken].copy_from_slice(&bytes[..taken]);
                self.header_read += taken;
                bytes = &bytes[taken..];
                if self.header_read < HEADER {
                    break;
                }
                let [_, length @ ..] = self.header;
                self.body_left = (u32::from_be_bytes(length) as usize).checked_sub(4)?;
            }
            let taken = bytes.len().min(self.body_left);
            if self.keeps.contains(&self.header[0]) {
                let room = LONGEST_KEPT - self.kept.len();
                self.kept.extend_from_slice(&bytes[..taken.min(room)]);
            }
            self.body_left -= taken;
            bytes = &bytes[taken..];
            if self.body_left == 0 {
                self.header_read = 0;
                ended.push(Frame {
                    tag: self.header[0],
                    body: std::mem::take(&mut self.kept),
                });
            }
        }
        Some(ended)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{Frame, Frames, LONGEST_KEPT};

    fn message(tag: u8, body: &[u8]) -> Vec<u8> {
        let length = (body.len() as u32 + 4).to_be_bytes();
        [&[tag], &length[..], body].concat()
    }

    #[rstest]
    #[case::whole(1000)]
    #[case::one_byte_at_a_time(1)]
    #[case::across_a_header(3)]
    #[case::across_a_body(7)]
    fn messages_are_found_however_the_bytes_are_cut(#[case] chunk: usize) {
        let sent = [
            message(b'D', b"C\0\0\0\x08row"),
            message(b'C', b"SELECT 1\0"),
            message(b'Z', b"I"),
            message(b'n', b""),
        ]
        .concat();
        let mut frames = Frames::keeping(b"C");

        let found: Vec<_> = sent
            .chunks(chunk)
            .flat_map(|bytes| frames.read(bytes).expect("it is Postgres"))
            .collect();

        let frame = |tag, body: &[u8]| Frame {
            tag,
            body: body.to_vec(),
        };
        assert_eq!(
            found,
            [
                frame(b'D', b""),
                frame(b'C', b"SELECT 1\0"),
                frame(b'Z', b""),
                frame(b'n', b""),
            ]
        );
    }

    #[test]
    fn a_long_message_is_cut_short_and_the_next_one_is_still_found() {
        let mut frames = Frames::keeping(b"E");
        let sent = [
            message(b'E', &vec![b'x'; LONGEST_KEPT * 3]),
            message(b'E', b"y"),
        ]
        .concat();

        let found = frames.read(&sent).expect("it is Postgres");

        assert_eq!(found[0].body.len(), LONGEST_KEPT);
        assert_eq!(found[1].body, b"y");
    }

    #[test]
    fn a_length_that_no_message_has_is_refused() {
        assert_eq!(Frames::keeping(b"").read(&[b'Q', 0, 0, 0, 3]), None);
    }
}
