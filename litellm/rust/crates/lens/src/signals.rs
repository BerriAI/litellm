use serde_json::Value;

const MAX_SCANNED_BYTES: usize = 8 * 1024;
const SYSTEM_REMINDER: &str = "<system-reminder>";

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Signals<'a> {
    pub user_text: Option<&'a str>,
    pub tool_names: Vec<&'a str>,
    pub tool_arguments: Vec<&'a str>,
    pub tool_results: Vec<&'a str>,
    pub flagged_tool_errors: usize,
    pub text_bytes: usize,
}

impl<'a> Signals<'a> {
    pub fn extract(request: &'a Value) -> Option<Self> {
        let messages = request.get("messages")?.as_array()?;
        if messages.is_empty() {
            return None;
        }
        let mut signals = Self::default();
        for message in messages {
            signals.read_message(message);
        }
        Some(signals)
    }

    fn read_message(&mut self, message: &'a Value) {
        let role = message.get("role").and_then(Value::as_str);
        match message.get("content") {
            Some(Value::String(text)) if role == Some("tool") => self.push_result(text),
            Some(Value::String(text)) => self.push_text(role, text),
            Some(Value::Array(blocks)) if role == Some("tool") => {
                blocks
                    .iter()
                    .filter_map(block_text)
                    .for_each(|text| self.push_result(text));
            }
            Some(Value::Array(blocks)) => {
                blocks.iter().for_each(|block| self.read_block(role, block))
            }
            _ => {}
        }
        message
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|call| call.get("function"))
            .for_each(|function| {
                self.push_tool(function.get("name"));
                if let Some(Value::String(arguments)) = function.get("arguments") {
                    self.push_argument(arguments);
                }
            });
    }

    fn read_block(&mut self, role: Option<&str>, block: &'a Value) {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(text) = block_text(block) {
                    self.push_text(role, text);
                }
            }
            Some("tool_use") => {
                self.push_tool(block.get("name"));
                if let Some(input) = block.get("input") {
                    self.push_leaves(input);
                }
            }
            Some("tool_result") => {
                if block.get("is_error").and_then(Value::as_bool) == Some(true) {
                    self.flagged_tool_errors += 1;
                }
                match block.get("content") {
                    Some(Value::String(text)) => self.push_result(text),
                    Some(Value::Array(parts)) => parts
                        .iter()
                        .filter_map(block_text)
                        .for_each(|text| self.push_result(text)),
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn push_text(&mut self, role: Option<&str>, text: &'a str) {
        self.text_bytes += text.len();
        if role == Some("user")
            && !text.trim_start().starts_with(SYSTEM_REMINDER)
            && !text.trim().is_empty()
        {
            self.user_text = Some(head(text));
        }
    }

    fn push_tool(&mut self, name: Option<&'a Value>) {
        if let Some(name) = name.and_then(Value::as_str) {
            self.tool_names.push(name);
        }
    }

    fn push_argument(&mut self, text: &'a str) {
        self.text_bytes += text.len();
        self.tool_arguments.push(head(text));
    }

    fn push_leaves(&mut self, value: &'a Value) {
        match value {
            Value::String(text) => self.push_argument(text),
            Value::Array(items) => items.iter().for_each(|item| self.push_leaves(item)),
            Value::Object(fields) => fields.values().for_each(|field| self.push_leaves(field)),
            _ => {}
        }
    }

    fn push_result(&mut self, text: &'a str) {
        self.text_bytes += text.len();
        self.tool_results.push(tail(text));
    }
}

fn block_text(block: &Value) -> Option<&str> {
    block.get("text").and_then(Value::as_str)
}

fn head(text: &str) -> &str {
    if text.len() <= MAX_SCANNED_BYTES {
        return text;
    }
    let end = (0..=MAX_SCANNED_BYTES)
        .rev()
        .find(|&index| text.is_char_boundary(index))
        .unwrap_or(0);
    &text[..end]
}

fn tail(text: &str) -> &str {
    if text.len() <= MAX_SCANNED_BYTES {
        return text;
    }
    let floor = text.len() - MAX_SCANNED_BYTES;
    let start = (floor..text.len())
        .find(|&index| text.is_char_boundary(index))
        .unwrap_or(text.len());
    &text[start..]
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;
    use serde_json::json;

    #[rstest]
    #[case::openai(json!({"messages": [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "run the tests"},
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"pytest\"}"}}
        ]},
        {"role": "tool", "tool_call_id": "1", "content": "1 failed"}
    ]}), Signals {
        user_text: Some("run the tests"),
        tool_names: vec!["bash"],
        tool_arguments: vec!["{\"cmd\":\"pytest\"}"],
        tool_results: vec!["1 failed"],
        flagged_tool_errors: 0,
        text_bytes: 8 + 13 + 16 + 8,
    })]
    #[case::anthropic(json!({"messages": [
        {"role": "user", "content": [{"type": "text", "text": "fix it"}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "1", "name": "Bash", "input": {"command": "cargo test", "flags": ["-q"]}}
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "1", "is_error": true, "content": [{"type": "text", "text": "panicked"}]},
            {"type": "text", "text": "<system-reminder>ignore</system-reminder>"}
        ]}
    ]}), Signals {
        user_text: Some("fix it"),
        tool_names: vec!["Bash"],
        tool_arguments: vec!["cargo test", "-q"],
        tool_results: vec!["panicked"],
        flagged_tool_errors: 1,
        text_bytes: 6 + 10 + 2 + 8 + 41,
    })]
    fn extracts_signals_from_both_shapes(
        #[case] request: Value,
        #[case] expected: Signals<'static>,
    ) {
        assert_eq!(Signals::extract(&request), Some(expected));
    }

    #[rstest]
    #[case::no_messages(json!({"input": "hi"}))]
    #[case::empty_messages(json!({"messages": []}))]
    #[case::messages_not_a_list(json!({"messages": "hi"}))]
    fn declines_requests_without_messages(#[case] request: Value) {
        assert_eq!(Signals::extract(&request), None);
    }

    #[rstest]
    fn bounds_scanned_text_and_keeps_the_end_of_tool_results() {
        let long = format!("{}é{}", "a".repeat(MAX_SCANNED_BYTES - 1), "Traceback");
        let request = json!({"messages": [
            {"role": "user", "content": long},
            {"role": "tool", "content": long},
        ]});
        let signals = Signals::extract(&request).unwrap();

        assert!(signals.user_text.unwrap().len() <= MAX_SCANNED_BYTES);
        assert!(signals.user_text.unwrap().starts_with('a'));
        assert!(signals.tool_results[0].len() <= MAX_SCANNED_BYTES);
        assert!(signals.tool_results[0].ends_with("Traceback"));
        assert_eq!(signals.text_bytes, 2 * long.len());
    }
}
