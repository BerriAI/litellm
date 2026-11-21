use serde_json::{Map, Value};

pub type Params = Map<String, Value>;

#[derive(Debug, Clone, PartialEq)]
pub struct TemplateParts {
    pub messages: Vec<Value>,
    pub model: Option<String>,
    pub params: Params,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClientParts {
    pub model: String,
    pub messages: Vec<Value>,
    pub params: Params,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MergeFlags {
    pub ignore_prompt_manager_model: bool,
    pub ignore_prompt_manager_optional_params: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Merged {
    pub model: String,
    pub messages: Vec<Value>,
    pub params: Params,
}

/// Template messages come first. The template's parameters override the client's unless
/// `ignore_prompt_manager_optional_params`, and its model replaces the requested one unless
/// `ignore_prompt_manager_model` (the reference `post_compile_prompt_processing`).
pub fn merge(template: TemplateParts, client: ClientParts, flags: MergeFlags) -> Merged {
    let messages = template
        .messages
        .into_iter()
        .chain(client.messages)
        .collect();
    let template_params = if flags.ignore_prompt_manager_optional_params {
        Params::new()
    } else {
        template.params
    };
    let params = client.params.into_iter().chain(template_params).collect();
    let model = match template.model {
        Some(model) if !flags.ignore_prompt_manager_model => model,
        _ => client.model,
    };
    Merged {
        model,
        messages,
        params,
    }
}
