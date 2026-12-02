package resources

// The plaintext key is in the create answer only: it is stored once in `secret` (sensitive) and
// never read back. A key has no delete route: destroy revokes it.
var keySpec = &Spec{
	TypeName:    "key",
	Description: "An API key. `secret` is shown by the gateway once, at creation; destroy revokes the key; `blocked = true` blocks it (replaces the block action).",
	Path:        "/keys",
	IDPath:      "key_id",
	Update:      UpdatePatch,
	DeleteVia:   "/revoke",
	SecretAttr:  "secret",
	Toggle:      &Toggle{Attr: "blocked", OnSuffix: "/block", OffSuffix: "/unblock"},
	Gone: func(view map[string]any) bool {
		state, _ := view["state"].(string)
		return deletedView(view) || state == "revoked"
	},
	Attrs: []Attr{
		text("team_id", required),
		text("project_id"),
		text("owner_user_id", wire("owner.user_id"), view("owner_user_id")),
		text("owner_service_account_id", wire("owner.service_account_id"), view("owner_service_account_id")),
		text("name", required, mutable),
		list("scopes", required),
		list("allowed_models", mutable),
		list("allowed_prompts", mutable, writeOnly),
		list("allowed_search_tools", mutable, writeOnly),
		list("policies", mutable, writeOnly),
		list("allowed_tags", mutable),
		list("default_tags", mutable),
		object("limit_policy_json", writeOnly, wire("limit_policy")),
		text("expires_at", writeOnly),
		number("rotation_interval_seconds", writeOnly),
		list("allowed_cidrs", writeOnly, nullableList),
		list("allowed_routes", writeOnly, nullableList),
		flag("blocked", mutable, noBody, derive(stateIs("state", "blocked"))),
		text("secret", stable, writeOnly, sensitive, desc("The key itself, set once at creation and never read back.")),
		text("state", readOnly),
		text("prefix", stable),
	},
}
