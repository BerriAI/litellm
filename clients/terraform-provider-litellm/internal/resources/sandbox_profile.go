package resources

var sandboxProfileSpec = &Spec{
	TypeName:    "sandbox_profile",
	Description: "A sandbox profile.",
	Path:        "/sandbox-profiles",
	Update:      UpdatePut,
	Attrs: []Attr{
		text("name", required),
		text("owner_org_id"),
		text("parent_profile_id"),
		list("allowed_harnesses", mutable),
		text("backend", mutable),
		text("cpu", mutable),
		number("disk_mib", mutable),
		object("egress_policy_json", mutable, wire("egress_policy")),
		text("image", mutable),
		number("max_session_seconds", mutable),
		number("max_turn_seconds", mutable),
		number("memory_mib", mutable),
		number("pids", mutable),
		text("price_per_second", required, mutable),
		text("price_per_session", required, mutable),
	},
}
