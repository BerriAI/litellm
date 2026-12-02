package resources

var searchToolSpec = &Spec{
	TypeName:    "search_tool",
	Description: "A search tool. The provider credential is referenced by credential_id.",
	Path:        "/search-tools",
	Update:      UpdatePut,
	Attrs: []Attr{
		text("name", required),
		text("provider", required, mutable),
		text("credential_id", mutable),
		object("info_json", mutable, wire("info")),
		object("params_json", mutable, sensitive, noInlineCred, wire("params")),
		text("owner_org_id"),
	},
}
