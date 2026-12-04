package resources

// A deployment names its credential by id only; the JSON attributes refuse credential fields.
var deploymentSpec = &Spec{
	TypeName:    "deployment",
	Description: "An upstream deployment of a model group. The credential is referenced by credential_id; plaintext is refused.",
	Path:        "/deployments",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("group_id", required, view("model_group_id")),
		text("provider", required, mutable),
		text("upstream_model", required, mutable),
		object("endpoint_json", required, mutable, noInlineCred, wire("endpoint")),
		text("credential_id", mutable),
		object("params_json", mutable, sensitive, noInlineCred, wire("params")),
		text("protocol", mutable),
		text("region", mutable),
		number("rpm", mutable),
		number("tpm", mutable),
		number("weight", mutable),
		number("ptu_count", mutable),
		text("cost_per_ptu_per_hour", mutable),
		list("tags", mutable),
		text("state", readOnly),
	},
}
