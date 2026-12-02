package resources

var guardrailSpec = &Spec{
	TypeName:    "guardrail",
	Description: "A guardrail. The provider credential is referenced by credential_id.",
	Path:        "/guardrails",
	Update:      UpdatePatch,
	Attrs: []Attr{
		text("name", required, mutable),
		text("driver", required, mutable),
		list("modes", required, mutable),
		text("credential_id", mutable),
		flag("default_on", mutable),
		flag("enforced", mutable),
		text("group_name", mutable),
		number("num_retries", mutable),
		text("on_error", mutable),
		text("on_unreachable", mutable),
		object("params_json", mutable, sensitive, noInlineCred, wire("params")),
		number("priority", mutable),
		flag("run_in_parallel", mutable),
		flag("scan_raw_request", mutable),
		text("stream_policy", mutable),
		number("timeout_ms", mutable),
		number("weight", mutable),
		text("owner_org"),
		text("status", readOnly),
	},
}
