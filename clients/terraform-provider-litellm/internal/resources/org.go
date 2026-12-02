package resources

var organizationSpec = &Spec{
	TypeName:    "organization",
	Description: "An organization of the gateway.",
	Path:        "/organizations",
	Update:      UpdatePatch,
	Gone:        deletedView,
	Attrs: []Attr{
		text("name", required, mutable),
		list("allowed_models", mutable, noCreate),
		flag("end_user_auto_create", mutable, noCreate),
		number("end_user_cap", mutable, noCreate),
		object("end_user_default_policy_json", mutable, noCreate, writeOnly, wire("end_user_default_policy")),
	},
}
