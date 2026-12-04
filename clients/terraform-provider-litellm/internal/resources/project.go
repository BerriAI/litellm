package resources

var projectSpec = &Spec{
	TypeName:    "project",
	Description: "A project of a team.",
	Path:        "/projects",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("name", required, mutable),
		text("team_id", required),
		text("org_id", stable),
		list("allowed_harnesses", mutable, noCreate),
		list("allowed_models", mutable, noCreate),
		list("allowed_plugins", mutable, noCreate),
		list("allowed_prompts", mutable, noCreate),
		list("allowed_search_tools", mutable, noCreate),
		list("policies", mutable, noCreate),
		text("priority_class", mutable, noCreate),
	},
}
