package resources

var teamSpec = &Spec{
	TypeName:    "team",
	Description: "A team of an organization. `blocked = true` blocks the team (replaces the block action).",
	Path:        "/teams",
	Update:      UpdatePatch,
	Gone:        deletedView,
	Attrs: []Attr{
		text("name", required, mutable),
		text("org_id", required),
		list("allowed_models", mutable),
		object("limit_policy_json", writeOnly, wire("limit_policy")),
		list("allowed_harnesses", mutable, noCreate),
		list("allowed_plugins", mutable, noCreate),
		list("allowed_prompts", mutable, noCreate),
		list("allowed_search_tools", mutable, noCreate),
		list("allowed_tags", mutable, noCreate),
		list("default_tags", mutable, noCreate),
		list("end_user_sources", mutable, noCreate),
		list("policies", mutable, noCreate),
		flag("blocked", mutable, noCreate),
		flag("joinable", mutable, noCreate),
		object("model_aliases_json", mutable, noCreate, wire("model_aliases")),
		text("priority_class", mutable, noCreate),
		text("ptu_share", mutable, noCreate),
		object("store_policy_json", mutable, noCreate, wire("store_policy")),
	},
}
