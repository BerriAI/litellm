package resources

var tagSpec = &Spec{
	TypeName:    "tag",
	Description: "A tag of an organization.",
	Path:        "/tags",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("name", required, mutable),
		text("org_id", required),
		object("policy_json", writeOnly, wire("policy")),
	},
}
