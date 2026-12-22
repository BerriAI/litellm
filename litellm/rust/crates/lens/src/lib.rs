mod rules;
mod signals;

pub use rules::Rules;
pub use signals::Signals;

use serde_json::Value;

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    strum::Display,
    strum::EnumString,
    strum::IntoStaticStr,
    strum::VariantArray,
)]
pub enum Task {
    #[strum(serialize = "feature")]
    Feature,
    #[strum(serialize = "debugging")]
    Debugging,
    #[strum(serialize = "incident")]
    Incident,
    #[strum(serialize = "code_review")]
    CodeReview,
    #[strum(serialize = "testing")]
    Testing,
    #[strum(serialize = "refactor")]
    Refactor,
    #[strum(serialize = "infra")]
    Infra,
    #[strum(serialize = "research")]
    Research,
    #[strum(serialize = "data")]
    Data,
    #[strum(serialize = "docs")]
    Docs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label {
    pub task: Task,
    pub difficulty: u8,
}

pub trait Classifier {
    fn classify(&self, signals: &Signals<'_>) -> Option<Label>;
}

pub fn label(request: &Value) -> Option<Label> {
    Rules.classify(&Signals::extract(request)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::feature(Task::Feature, "feature")]
    #[case::debugging(Task::Debugging, "debugging")]
    #[case::incident(Task::Incident, "incident")]
    #[case::code_review(Task::CodeReview, "code_review")]
    #[case::testing(Task::Testing, "testing")]
    #[case::refactor(Task::Refactor, "refactor")]
    #[case::infra(Task::Infra, "infra")]
    #[case::research(Task::Research, "research")]
    #[case::data(Task::Data, "data")]
    #[case::docs(Task::Docs, "docs")]
    fn task_slugs_round_trip(#[case] task: Task, #[case] slug: &str) {
        assert_eq!(<&'static str>::from(task), slug);
        assert_eq!(slug.parse::<Task>(), Ok(task));
    }
}
