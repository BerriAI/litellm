package resources

var userSpec = &Spec{
	TypeName:    "user",
	Description: "A user of the gateway.",
	Path:        "/users",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("email", required, mutable),
		text("platform_role", mutable),
		text("display_name", mutable, noCreate),
		text("status", readOnly),
	},
}
