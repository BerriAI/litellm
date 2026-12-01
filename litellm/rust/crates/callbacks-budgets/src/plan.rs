use litellm_callbacks::{BudgetPlan, BudgetPlanCounter};
use litellm_redis_store::spend_counters::{NotASpendCounter, SpendCounter};

#[derive(Clone, Debug, PartialEq)]
pub struct PlannedCounter {
    pub counter_key: String,
    pub max_budget: f64,
    pub fallback_spend: f64,
    pub entity_type: String,
    pub entity_id: String,
    pub spend_log_entity_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub counters: Vec<PlannedCounter>,
    pub reservation_cost: f64,
    pub input_cost: f64,
    pub input_tokens: Option<i64>,
    pub throttle_counter: Option<String>,
    pub fail_closed: bool,
    pub status_code: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MissingMember(pub &'static str);

impl std::fmt::Display for MissingMember {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the budget plan has no {}", self.0)
    }
}

fn require_member<T>(value: Option<T>, member: &'static str) -> Result<T, MissingMember> {
    value.ok_or(MissingMember(member))
}

impl TryFrom<BudgetPlanCounter> for PlannedCounter {
    type Error = MissingMember;

    fn try_from(counter: BudgetPlanCounter) -> Result<Self, Self::Error> {
        Ok(Self {
            counter_key: require_member(counter.counter_key, "counters[].counter_key")?,
            max_budget: require_member(counter.max_budget, "counters[].max_budget")?,
            fallback_spend: require_member(counter.fallback_spend, "counters[].fallback_spend")?,
            entity_type: require_member(counter.entity_type, "counters[].entity_type")?,
            entity_id: require_member(counter.entity_id, "counters[].entity_id")?,
            spend_log_entity_id: counter.spend_log_entity_id,
        })
    }
}

impl From<&PlannedCounter> for BudgetPlanCounter {
    fn from(counter: &PlannedCounter) -> Self {
        Self {
            counter_key: Some(counter.counter_key.clone()),
            max_budget: Some(counter.max_budget),
            fallback_spend: Some(counter.fallback_spend),
            entity_type: Some(counter.entity_type.clone()),
            entity_id: Some(counter.entity_id.clone()),
            spend_log_entity_id: counter.spend_log_entity_id.clone(),
        }
    }
}

impl TryFrom<BudgetPlan> for Plan {
    type Error = MissingMember;

    fn try_from(plan: BudgetPlan) -> Result<Self, Self::Error> {
        Ok(Self {
            counters: require_member(plan.counters, "counters")?
                .into_iter()
                .map(PlannedCounter::try_from)
                .collect::<Result<_, _>>()?,
            reservation_cost: require_member(plan.reservation_cost, "reservation_cost")?,
            input_cost: require_member(plan.input_cost, "input_cost")?,
            input_tokens: plan.input_tokens,
            throttle_counter: plan.throttle_counter,
            fail_closed: plan.fail_closed.unwrap_or_default(),
            status_code: require_member(plan.status_code, "status_code")?,
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Counter {
    pub planned: PlannedCounter,
    pub counter: SpendCounter,
}

impl Counter {
    pub fn key(&self) -> &str {
        &self.planned.counter_key
    }
}

impl Plan {
    pub(crate) fn counters(&self) -> Result<Vec<Counter>, NotASpendCounter> {
        self.counters
            .iter()
            .map(|planned| {
                Ok(Counter {
                    counter: SpendCounter::parse(&planned.counter_key)?,
                    planned: planned.clone(),
                })
            })
            .collect()
    }
}

pub(crate) fn entity_type_value(entity_type: &str) -> Option<&'static str> {
    match entity_type {
        "Key" => Some("key"),
        "Team" => Some("team"),
        "TeamMember" => Some("team_member"),
        "User" => Some("user"),
        "EndUser" => Some("end_user"),
        "Tag" => Some("tag"),
        "Model access group" => Some("model_access_group"),
        "Organization" => Some("organization"),
        "Project" => Some("project"),
        "customer_org" => Some("customer_org"),
        "customer_team" => Some("customer_team"),
        "customer_member" => Some("customer_member"),
        _ => None,
    }
}
