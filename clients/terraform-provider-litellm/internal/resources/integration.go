package resources

var integrationSpec = &Spec{
	TypeName:    "integration",
	Description: "An integration (export or notification target). The credential is referenced by credential_id.",
	Path:        "/integrations",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("kind", required),
		text("name", required, mutable),
		object("scope_json", required, wire("scope")),
		object("config_json", mutable, sensitive, noInlineCred, wire("config")),
		text("content", mutable),
		text("credential_id", mutable),
		list("event_kinds", mutable),
		flag("suppress_inherited", mutable),
		flag("enabled", readOnly),
	},
}
