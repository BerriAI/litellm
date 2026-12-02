package resources

var limitPolicyTemplateSpec = &Spec{
	TypeName:    "limit_policy_template",
	Description: "A reusable limit policy.",
	Path:        "/limit-policy-templates",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("name", required, mutable),
		text("owner_org_id"),
		object("policy_json", required, mutable, wire("policy")),
	},
}
