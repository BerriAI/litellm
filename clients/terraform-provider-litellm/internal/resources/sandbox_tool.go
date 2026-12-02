package resources

var sandboxToolSpec = &Spec{
	TypeName:    "sandbox_tool",
	Description: "A tool run in a sandbox profile.",
	Path:        "/sandbox-tools",
	Update:      UpdatePut,
	Attrs: []Attr{
		text("name", required),
		text("backend", required),
		text("profile_id", required),
		text("owner_org_id"),
		object("config_json", mutable, sensitive, noInlineCred, wire("config")),
		flag("enabled", mutable),
	},
}
