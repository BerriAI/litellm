package resources

var agentSpec = &Spec{
	TypeName:    "agent",
	Description: "An A2A agent. The credential is referenced by credential_id.",
	Path:        "/agents",
	Update:      UpdatePut,
	Attrs: []Attr{
		text("name", required, mutable),
		text("backend_kind", required, mutable),
		text("backend_url", mutable),
		object("bridge_config_json", mutable, sensitive, noInlineCred, wire("bridge_config")),
		object("card_json", required, mutable, wire("card")),
		text("card_version", mutable),
		text("credential_id", mutable, writeOnly),
		flag("enabled", mutable),
		text("execution_mode", mutable),
		list("guardrails", mutable),
		object("kill_switch_json", mutable, wire("kill_switch")),
		object("limit_policy_json", mutable, wire("limit_policy")),
		text("owner_org_id", mutable),
		list("passthrough_headers", mutable),
		object("price_json", mutable, wire("price")),
		flag("require_trace_id", mutable),
		object("static_headers_json", mutable, secretValue, wire("static_headers")),
	},
}
