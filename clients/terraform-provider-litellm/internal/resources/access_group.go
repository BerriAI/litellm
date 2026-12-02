package resources

// The members route of an access group is a separate PUT with its own version: not managed here.
var accessGroupSpec = &Spec{
	TypeName:    "access_group",
	Description: "An access group.",
	Path:        "/access-groups",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("name", required, mutable),
		text("description", mutable),
		text("owner_org_id"),
	},
}
