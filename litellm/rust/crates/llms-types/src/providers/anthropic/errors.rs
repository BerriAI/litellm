pub fn is_anthropic_thinking_binding_mismatch_error(error_text: &str) -> bool {
    error_text
        .to_lowercase()
        .contains("bound to a different conversation")
}
