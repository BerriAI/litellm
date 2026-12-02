package resources

var grantSpec = &Spec{
	TypeName:    "grant",
	Description: "A grant of a model group to an organization, team or project.",
	Path:        "/grants",
	Attrs: []Attr{
		text("model_group_id", required, view("resource_id")),
		text("grantee_kind", required, view("grantee.kind")),
		text("grantee_id", required, view("grantee.id")),
	},
}
