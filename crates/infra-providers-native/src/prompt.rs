//! Renders chat messages into one prompt for the upstreams that only take a prompt (design
//! §7.5.1 R2), by the deployment's `prompt_template`. The rendering is the reference's
//! `custom_prompt` (`litellm_core_utils/prompt_templates/factory.py`) with two differences: a
//! content part that is not text, a tool call and a tool result are refused, where the reference
//! drops them.

use litellm_domain::router::policy::PromptTemplate;
use litellm_protocol::chat::{self, Content, ContentPart};

/// A message the template cannot render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Unrenderable;

const ASSISTANT: &str = "assistant";
const OPENS_PROMPT: [&str; 2] = ["system", "human"];
const NOT_RENDERABLE_ROLES: [&str; 2] = ["tool", "function"];

pub(crate) fn render(
    template: &PromptTemplate,
    messages: &[chat::Message],
) -> Result<String, Unrenderable> {
    let mut prompt = format!("{}{}", template.bos_token, template.initial_prompt_value);
    let mut bos_open = true;
    for message in messages {
        let role = message.role.as_str();
        if NOT_RENDERABLE_ROLES.contains(&role) || message.tool_calls.is_some() {
            return Err(Unrenderable);
        }
        if OPENS_PROMPT.contains(&role) && !bos_open {
            prompt.push_str(&template.bos_token);
            bos_open = true;
        }
        let affixes = template.roles.get(role);
        prompt.push_str(affixes.map_or("", |a| a.pre_message.as_str()));
        prompt.push_str(&text_of(message)?);
        prompt.push_str(affixes.map_or("", |a| a.post_message.as_str()));
        if role == ASSISTANT {
            prompt.push_str(&template.eos_token);
            bos_open = false;
        }
    }
    prompt.push_str(&template.final_prompt_value);
    Ok(prompt)
}

pub(crate) fn text_of(message: &chat::Message) -> Result<String, Unrenderable> {
    match message.parsed_content().map_err(|_| Unrenderable)? {
        None => Ok(String::new()),
        Some(Content::Text(text)) => Ok(text),
        Some(Content::Parts(parts)) => {
            parts.into_iter().try_fold(String::new(), |mut text, part| {
                match part {
                    ContentPart::Text { text: piece, .. } => text.push_str(&piece),
                    _ => return Err(Unrenderable),
                }
                Ok(text)
            })
        }
    }
}
