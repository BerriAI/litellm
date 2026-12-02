package resources

var policySpec = &Spec{
	TypeName:    "policy",
	Description: "A guardrail policy.",
	Path:        "/policies",
	IDPath:      "policy.id",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("name", required),
		text("description", mutable),
		text("inherit", mutable),
		object("condition_json", mutable, wire("condition")),
		object("pipeline_json", mutable, wire("pipeline")),
		list("guardrails_add", mutable),
		list("guardrails_remove", mutable),
		text("owner_org_id"),
		text("status", readOnly),
	},
}
