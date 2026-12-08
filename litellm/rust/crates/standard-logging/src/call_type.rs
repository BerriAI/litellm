/// The route a call came in on, each named as Python's `call_type` for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum CallType {
    AnthropicMessages,
    Aocr,
    #[strum(serialize = "adecisions")]
    Adecisions,
    #[strum(serialize = "asystemone")]
    Asystemone,
}
