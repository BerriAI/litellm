pub const STEP_NAME_MAX_CHARS: usize = 128;
pub const STEPS_MAX: usize = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineMode {
    PreCall,
    PostCall,
}

persisted_names!(PipelineMode, as_str, {
    PreCall => "pre_call",
    PostCall => "post_call",
});

/// What a step does with an outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Next,
    Allow,
    Block,
    ModifyResponse,
}

persisted_names!(Action, as_str, {
    Next => "next",
    Allow => "allow",
    Block => "block",
    ModifyResponse => "modify_response",
});

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    pub guardrail: String,
    pub on_pass: Action,
    pub on_fail: Action,
    /// What a technical failure does; the failure action when absent.
    pub on_error: Option<Action>,
    pub pass_data: bool,
    pub modify_response_message: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pipeline {
    pub mode: PipelineMode,
    pub steps: Vec<Step>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PipelineInvalid {
    #[error("a pipeline needs at least one step")]
    NoSteps,
    #[error("a pipeline has too many steps")]
    TooManySteps,
    #[error("a step names no guardrail or a name that is too long")]
    GuardrailName,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    Pass,
    Fail,
    Error,
    Skip,
}

/// Where the pipeline goes after a step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Flow {
    Next,
    Allow,
    Block,
    /// Answer with this text; `None` takes the message of the failure that led here.
    ModifyResponse(Option<String>),
}

pub fn validate(pipeline: &Pipeline) -> Result<(), PipelineInvalid> {
    if pipeline.steps.is_empty() {
        return Err(PipelineInvalid::NoSteps);
    }
    if pipeline.steps.len() > STEPS_MAX {
        return Err(PipelineInvalid::TooManySteps);
    }
    let named = |step: &Step| {
        !step.guardrail.trim().is_empty() && step.guardrail.chars().count() <= STEP_NAME_MAX_CHARS
    };
    if pipeline.steps.iter().all(named) {
        Ok(())
    } else {
        Err(PipelineInvalid::GuardrailName)
    }
}

/// Whether a step forwards the data it rewrote to the next step: when it says so, and always in a
/// post-call pipeline.
pub fn forwards_data(step: &Step, mode: PipelineMode) -> bool {
    step.pass_data || mode == PipelineMode::PostCall
}

fn flow_of(action: Action, step: &Step) -> Flow {
    match action {
        Action::Next => Flow::Next,
        Action::Allow => Flow::Allow,
        Action::Block => Flow::Block,
        Action::ModifyResponse => Flow::ModifyResponse(step.modify_response_message.clone()),
    }
}

/// What a step does with `outcome`: a skip moves on, a pass takes `on_pass`, a failure `on_fail`,
/// and an error `on_error`, else `on_fail`.
pub fn next(step: &Step, outcome: StepOutcome) -> Flow {
    let action = match outcome {
        StepOutcome::Skip => Action::Next,
        StepOutcome::Pass => step.on_pass,
        StepOutcome::Fail => step.on_fail,
        StepOutcome::Error => step.on_error.unwrap_or(step.on_fail),
    };
    flow_of(action, step)
}

/// The verdict of a run of steps: the first step that does not go on decides; steps that all go on
/// mean allow.
pub fn fold(steps: &[Step], outcomes: &[StepOutcome]) -> Flow {
    steps
        .iter()
        .zip(outcomes)
        .map(|(step, outcome)| next(step, *outcome))
        .find(|flow| *flow != Flow::Next)
        .unwrap_or(Flow::Allow)
}
