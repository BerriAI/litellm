use std::io;

use litellm_ports::platform::{TemplateEngine, TemplateError};
use minijinja::value::Serde;
use minijinja::{Environment, ErrorKind, UndefinedBehavior};

const TEMPLATE_NAME: &str = "prompt";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineLimits {
    pub max_instructions: u64,
    pub max_output_bytes: usize,
}

impl Default for EngineLimits {
    fn default() -> Self {
        EngineLimits {
            max_instructions: 100_000,
            max_output_bytes: 256 * 1024,
        }
    }
}

/// minijinja with no loader and without the multi-template feature, so `import`, `include` and
/// `extends` do not exist, and with no function that reads a file or the process environment.
/// A missing variable is an error, the work of one render is bounded by fuel and the size of its
/// output.
#[derive(Debug, Clone, Copy, Default)]
pub struct MiniJinjaEngine {
    limits: EngineLimits,
}

impl MiniJinjaEngine {
    pub fn new(limits: EngineLimits) -> MiniJinjaEngine {
        MiniJinjaEngine { limits }
    }
}

pub struct CompiledTemplate {
    env: Environment<'static>,
    max_output_bytes: usize,
}

struct Capped {
    bytes: Vec<u8>,
    max: usize,
}

impl io::Write for Capped {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.bytes.len().saturating_add(buf.len()) > self.max {
            return Err(io::Error::other("output over the limit"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn error(error: &minijinja::Error) -> TemplateError {
    match error.kind() {
        ErrorKind::SyntaxError | ErrorKind::BadEscape | ErrorKind::InvalidDelimiter => {
            TemplateError::Syntax { line: error.line() }
        }
        ErrorKind::UndefinedError => TemplateError::MissingVariable,
        ErrorKind::OutOfFuel => TemplateError::TooManyInstructions,
        ErrorKind::WriteFailure => TemplateError::OutputTooLong,
        _ => TemplateError::Failed,
    }
}

impl TemplateEngine for MiniJinjaEngine {
    type Compiled = CompiledTemplate;

    fn compile(&self, src: &str) -> Result<CompiledTemplate, TemplateError> {
        let mut env = Environment::new();
        env.set_undefined_behavior(UndefinedBehavior::Strict);
        env.set_fuel(Some(self.limits.max_instructions));
        env.add_template_owned(TEMPLATE_NAME, src.to_owned())
            .map_err(|failure| error(&failure))?;
        Ok(CompiledTemplate {
            env,
            max_output_bytes: self.limits.max_output_bytes,
        })
    }

    fn render(
        &self,
        template: &CompiledTemplate,
        vars: &serde_json::Value,
    ) -> Result<String, TemplateError> {
        let compiled = template
            .env
            .get_template(TEMPLATE_NAME)
            .map_err(|failure| error(&failure))?;
        let mut out = Capped {
            bytes: Vec::new(),
            max: template.max_output_bytes,
        };
        compiled
            .render_captured_to(Serde(vars), &mut out)
            .map_err(|failure| error(&failure))?;
        String::from_utf8(out.bytes).map_err(|_| TemplateError::Failed)
    }
}
