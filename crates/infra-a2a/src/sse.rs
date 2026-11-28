use litellm_ports::a2a::{A2aError, SseEvent};

pub(crate) struct Parsed {
    pub events: Vec<SseEvent>,
    pub error: Option<A2aError>,
}

pub(crate) struct SseParser {
    buffer: Vec<u8>,
    max_event: usize,
}

impl SseParser {
    pub(crate) fn new(max_event: usize) -> SseParser {
        SseParser {
            buffer: Vec::new(),
            max_event,
        }
    }

    pub(crate) fn push(&mut self, chunk: &[u8]) -> Parsed {
        let scan_from = self.buffer.len().saturating_sub(3);
        self.buffer.extend_from_slice(chunk);
        let mut events = Vec::new();
        let mut start = 0;
        let mut from = scan_from;
        while let Some((end, boundary)) = find_boundary(&self.buffer, from) {
            if end - start > self.max_event {
                return Parsed {
                    events,
                    error: Some(A2aError::TooLarge),
                };
            }
            let block = self.buffer.get(start..end).unwrap_or_default();
            match parse_block(block) {
                Ok(Some(event)) => events.push(event),
                Ok(None) => {}
                Err(error) => {
                    return Parsed {
                        events,
                        error: Some(error),
                    };
                }
            }
            start = end + boundary;
            from = start;
        }
        self.buffer.drain(..start);
        let error = (self.buffer.len() > self.max_event).then_some(A2aError::TooLarge);
        Parsed { events, error }
    }
}

fn find_boundary(buffer: &[u8], from: usize) -> Option<(usize, usize)> {
    (from..buffer.len()).find_map(|i| {
        let rest = buffer.get(i..)?;
        if rest.starts_with(b"\r\n\r\n") {
            Some((i, 4))
        } else if rest.starts_with(b"\n\n") || rest.starts_with(b"\r\r") {
            Some((i, 2))
        } else {
            None
        }
    })
}

fn parse_block(block: &[u8]) -> Result<Option<SseEvent>, A2aError> {
    let text = std::str::from_utf8(block).map_err(|_| A2aError::Malformed)?;
    let mut event = None;
    let mut data: Vec<&str> = Vec::new();
    for line in text.split(['\n', '\r']).filter(|line| !line.is_empty()) {
        if line.starts_with(':') {
            continue;
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "data" => data.push(value),
            "event" => event = Some(value.to_owned()),
            _ => {}
        }
    }
    if data.is_empty() {
        return Ok(None);
    }
    Ok(Some(SseEvent {
        event,
        data: data.join("\n"),
    }))
}
