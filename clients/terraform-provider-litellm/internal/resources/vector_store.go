package resources

// A vector store has no create route in the admin API (feature/vector-prompts: list, read, delete),
// so it is a data source only: the spec is not in Specs().
var vectorStoreSpec = &Spec{
	TypeName: "vector_store",
	Path:     "/vector-stores",
	Attrs: []Attr{
		text("name", readOnly),
		text("state", readOnly),
		text("org_id", readOnly),
		text("team_id", readOnly),
		text("owner_user_id", readOnly),
		text("owner_service_account_id", readOnly),
		list("placement", readOnly),
		number("bytes", readOnly),
		text("created_at", readOnly),
		text("expires_at", readOnly),
	},
}

// DataOnlySpecs are the read-only views that have a data source and no resource.
func DataOnlySpecs() []*Spec { return []*Spec{vectorStoreSpec} }
