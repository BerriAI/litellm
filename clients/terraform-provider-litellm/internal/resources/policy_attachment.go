package resources

var policyAttachmentSpec = &Spec{
	TypeName:    "policy_attachment",
	Description: "The attachment of a policy to keys, teams, tags or models.",
	Path:        "/policy-attachments",
	Update:      UpdatePut,
	Attrs: []Attr{
		text("policy", required, mutable),
		flag("is_default", mutable),
		list("keys", mutable),
		list("models", mutable),
		list("tags", mutable),
		list("teams", mutable),
		list("scope_org_ids", mutable),
		number("priority", mutable),
		text("scope", mutable),
		number("days", mutable, writeOnly),
		text("owner_org_id", mutable),
	},
}
