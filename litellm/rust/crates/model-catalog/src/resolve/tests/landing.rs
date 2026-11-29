//! The catalog lookup and registration landing over the bundled catalog, checked against Python's answers in
//! `landing_cases.json`. The file is generated: it was captured once from `get_model_info_helper(catalog_only=True)`
//! and `registration_base` with `LITELLM_LOCAL_MODEL_COST_MAP=True`, with every `get_llm_provider` and provider cost
//! key answer those calls read recorded beside them. Recapture it only when main's rule changes on purpose

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use indexmap::IndexMap;
use rstest::rstest;
use serde::Deserialize;
use serde_json::Value;

use crate::Catalog;
use crate::resolve::{
    CatalogSource, InferredProvider, ModelInfoOf, Refusal, model_info_of, registration_base,
};

#[derive(Deserialize)]
struct Fixture {
    model_info_of: Vec<ModelInfoCase>,
    landing: Vec<LandingCase>,
    providers: BTreeSet<String>,
    inferred_provider: BTreeMap<String, Option<(String, String)>>,
    provider_cost_keys: BTreeMap<String, Option<String>>,
    azure_renames: BTreeMap<String, String>,
    vertex: VertexModels,
}

#[derive(Deserialize)]
struct VertexModels {
    llama3: BTreeSet<String>,
    mistral: BTreeSet<String>,
    ai21: BTreeSet<String>,
}

#[derive(Deserialize)]
struct ModelInfoCase {
    model: String,
    provider: Option<String>,
    outcome: String,
    key: Option<String>,
    #[serde(default)]
    fields: Vec<(String, Value)>,
}

#[derive(Deserialize)]
struct LandingCase {
    key: String,
    registration: IndexMap<String, Value>,
    custom_llm_provider: Option<String>,
    landing_key: String,
    matched_builtin: bool,
    base: Vec<(String, Value)>,
}

static FIXTURE: LazyLock<Fixture> = LazyLock::new(|| {
    serde_json::from_str(include_str!("landing_cases.json")).expect("the fixture parses")
});
static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    Catalog::bundled()
        .expect("the bundled registry parses")
        .value
});

/// The bundled catalog as Python publishes it, answering what only Python knows from the fixture
struct Bundled;

impl CatalogSource<Value> for Bundled {
    type Error = Refusal;

    fn find_key(&self, name: &str) -> Result<Option<String>, Refusal> {
        if CATALOG.get(name).is_some() {
            return Ok(Some(name.to_owned()));
        }
        Ok(CATALOG
            .lookup(name)
            .map(|found| found.matched_key.to_owned()))
    }

    fn row(&self, key: &str) -> Result<Option<IndexMap<String, Value>>, Refusal> {
        Ok(CATALOG
            .get(key)
            .map(|fields| fields.clone().into_iter().collect()))
    }

    fn capability_fields(&self, name: &str) -> Result<Option<IndexMap<String, Value>>, Refusal> {
        Ok(CATALOG
            .capability_rules()
            .matching(name)
            .map(|fields| fields.into_iter().collect()))
    }

    fn filling_fields(
        &self,
        key: &str,
        provider: &str,
    ) -> Result<IndexMap<String, Value>, Refusal> {
        Ok(CATALOG
            .capability_rules()
            .filling(key, provider)
            .into_iter()
            .collect())
    }

    fn is_provider(&self, name: &str) -> Result<bool, Refusal> {
        Ok(FIXTURE.providers.contains(name))
    }

    fn provider_cost_key(&self, model: &str, provider: &str) -> Result<Option<String>, Refusal> {
        Ok(FIXTURE
            .provider_cost_keys
            .get(&format!("{provider}\t{model}"))
            .cloned()
            .flatten())
    }

    fn inferred_provider(&self, model: &str) -> Result<Option<InferredProvider>, Refusal> {
        let inferred = FIXTURE
            .inferred_provider
            .get(model)
            .unwrap_or_else(|| panic!("Python never inferred a provider for {model}"));
        Ok(inferred
            .clone()
            .map(|(split_model, provider)| InferredProvider {
                split_model,
                provider,
            }))
    }

    fn renamed_model(
        &self,
        model: &str,
        provider: Option<&str>,
    ) -> Result<Option<String>, Refusal> {
        let renamed = FIXTURE
            .azure_renames
            .get(model)
            .map_or(model, String::as_str);
        let vertex = &FIXTURE.vertex;
        let renamed = match provider {
            Some("vertex_ai") if vertex.llama3.contains(&format!("meta/{renamed}")) => {
                format!("meta/{renamed}")
            }
            Some("vertex_ai")
                if vertex.mistral.contains(&format!("{renamed}@latest"))
                    || vertex.ai21.contains(&format!("{renamed}@latest")) =>
            {
                format!("{renamed}@latest")
            }
            _ => renamed.to_owned(),
        };
        Ok((renamed != model).then_some(renamed))
    }

    fn refused(&self, refusal: Refusal) -> Refusal {
        refusal
    }

    fn text_of(&self, value: &Value) -> Result<String, Refusal> {
        Ok(value
            .as_str()
            .map_or_else(|| value.to_string(), str::to_owned))
    }

    fn new_none(&self) -> Value {
        Value::Null
    }

    fn new_text(&self, text: &str) -> Value {
        Value::String(text.to_owned())
    }

    fn new_bool(&self, flag: bool) -> Value {
        Value::Bool(flag)
    }

    fn new_int(&self, number: i64) -> Value {
        Value::from(number)
    }

    fn new_map(&self, fields: IndexMap<String, Value>) -> Value {
        Value::Object(fields.into_iter().collect())
    }

    fn new_list(&self, items: Vec<Value>) -> Value {
        Value::Array(items)
    }
}

fn model_info_case(index: usize) -> &'static ModelInfoCase {
    &FIXTURE.model_info_of[index]
}

fn landing_case(index: usize) -> &'static LandingCase {
    &FIXTURE.landing[index]
}

#[test]
fn the_fixture_has_the_cases_these_tests_name() {
    assert_eq!(
        (FIXTURE.model_info_of.len(), FIXTURE.landing.len()),
        (38, 30)
    );
}

#[rstest]
fn the_catalog_lookup_answers_as_python_does(
    #[values(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37
    )]
    index: usize,
) {
    let case = model_info_case(index);
    let found = model_info_of(&case.model, case.provider.as_deref(), &Bundled)
        .expect("the lookup refuses no fixture model");
    let answer = match found {
        ModelInfoOf::Row(info) => (
            "row",
            Some(info.key),
            info.fields.into_iter().collect::<Vec<_>>(),
        ),
        ModelInfoOf::Generalized(info) => (
            "generalized",
            Some(info.key),
            info.fields.into_iter().collect(),
        ),
        ModelInfoOf::Unmapped => ("unmapped", None, Vec::new()),
    };
    assert_eq!(
        answer,
        (case.outcome.as_str(), case.key.clone(), case.fields.clone()),
        "{} through {:?}",
        case.model,
        case.provider
    );
}

#[rstest]
fn a_registration_lands_where_python_lands_it(
    #[values(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29
    )]
    index: usize,
) {
    let case = landing_case(index);
    let landing = registration_base(
        &case.key,
        &case.registration,
        case.custom_llm_provider.as_deref(),
        &Bundled,
    )
    .expect("the landing refuses no fixture key");
    assert_eq!(
        (
            landing.key,
            landing.matched_builtin,
            landing.base.into_iter().collect::<Vec<_>>()
        ),
        (
            case.landing_key.clone(),
            case.matched_builtin,
            case.base.clone()
        ),
        "{} with {:?}",
        case.key,
        case.registration
    );
}

#[rstest]
#[case::bare("bedrock/us")]
#[case::global("bedrock/global")]
#[case::converse_routed("bedrock/converse/eu")]
fn a_bedrock_key_naming_only_a_cross_region_prefix_is_refused(#[case] key: &str) {
    let refused = registration_base(key, &IndexMap::new(), Some("bedrock"), &Bundled);
    assert_eq!(
        refused,
        Err(Refusal::RegionOnlyBedrockModel {
            model: key.to_owned()
        })
    );
}
